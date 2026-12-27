import os
import sys
import time
import tempfile
from pathlib import Path

CODEBASE = Path(r"D:\desk\Under Review\DBM-ZJ\0.DBM_V2\04_codebase")
sys.path.insert(0, str(CODEBASE / "ultralytics_dbm"))

import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel, SegmentationModel, yaml_model_load
from ultralytics.utils.torch_utils import get_flops, get_num_params

print("Ultralytics loaded from:", ultralytics.__file__)
print("CUDA:", torch.cuda.get_device_name(0))

CFG_DIR = CODEBASE / "configs"
Y12S_PT = CODEBASE / "pretrained" / "yolo12s.pt"

models_to_check = [
    ("YOLOv12-s (base)", str(CODEBASE / "ultralytics_dbm/ultralytics/cfg/models/12/yolo12.yaml"), "s", False),
    ("YOLOv12-s-DAF",    str(CFG_DIR / "yolo12s-DAF.yaml"),     "s", False),
    ("YOLOv12-s-P2",     str(CFG_DIR / "yolo12s-P2.yaml"),      "s", False),
    ("YOLOv12-s-P2Dy",   str(CFG_DIR / "yolo12s-P2Dy.yaml"),    "s", False),
    ("YOLOv12-s-FaPN",   str(CFG_DIR / "yolo12s-FaPN.yaml"),    "s", False),
    ("DBM-s (ours)",     str(CFG_DIR / "yolo12s-DBM.yaml"),     "s", False),
    ("YOLOv12-s-seg",    str(CODEBASE / "ultralytics_dbm/ultralytics/cfg/models/12/yolo12-seg.yaml"), "s", True),
    ("DBM-s-seg (ours)", str(CFG_DIR / "yolo12s-DBM-seg.yaml"), "s", True),
]

ckpt = torch.load(Y12S_PT, map_location="cpu", weights_only=False)

for label, ypath, scale, is_seg in models_to_check:
    d = yaml_model_load(ypath)
    d["scale"] = scale
    m = SegmentationModel(d, ch=3, nc=5, verbose=False) if is_seg else DetectionModel(d, ch=3, nc=5, verbose=False)
    if not is_seg:
        m.load(ckpt, verbose=True)
    m = m.cuda()
    params = get_num_params(m) / 1e6
    flops = get_flops(m, imgsz=640)

    # Check inference + training forward & loss + backward at bs=16
    m.train()
    from types import SimpleNamespace
    m.args = SimpleNamespace(
        task="segment" if is_seg else "detect",
        box=7.5, cls=0.5, dfl=1.5, overlap_mask=True,
        dbm_loss_mode="scale_nwd", dbm_scale_lam=0.8, dbm_scale_tau=0.02,
        dbm_nwd_eta=0.35, dbm_nwd_tau=0.01, dbm_consist_beta=0.15,
    )
    m.criterion = None

    bs = 16
    torch.cuda.reset_peak_memory_stats()
    img = torch.rand(bs, 3, 640, 640, device="cuda")
    # Build realistic synthetic batch (mix of tiny and medium targets)
    n_obj = bs * 3
    batch = {
        "img": img,
        "batch_idx": torch.arange(bs, device="cuda").repeat_interleave(3).float(),
        "cls": torch.randint(0, 5, (n_obj, 1), device="cuda").float(),
        "bboxes": torch.cat([
            torch.rand(n_obj, 2, device="cuda") * 0.6 + 0.2,
            torch.cat([torch.full((bs, 2), 0.015, device="cuda"), torch.rand(n_obj - bs, 2, device="cuda") * 0.2 + 0.04], dim=0),
        ], dim=1),
    }
    if is_seg:
        batch["masks"] = torch.randint(0, 2, (bs, 160, 160), device="cuda").float()

    with torch.amp.autocast("cuda"):
        loss, items = m.loss(batch)
    loss.sum().backward()

    # Step 1 optimizer tick (realistic AdamW + grad clip) to verify zero-init identity layers unlock cleanly
    torch.nn.utils.clip_grad_norm_(m.parameters(), max_norm=10.0)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=5e-4)
    opt.step()
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda"):
        loss_s1, _ = m.loss(batch)
    loss_s1.sum().backward()

    # Verify Step 1 gradients on DAF and DyHeadBlock when present
    zero_grad_modules = []
    for pname, p in m.named_parameters():
        if ("offset_" in pname or "dy_blocks" in pname) and p.grad is not None:
            if float(p.grad.abs().max()) == 0.0:
                zero_grad_modules.append(pname)

    # Benchmark 5 steady steps
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(5):
        m.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            loss, _ = m.loss(batch)
        loss.sum().backward()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / 5
    vram = torch.cuda.max_memory_allocated() / (1024 ** 3)

    extra = ""
    if is_seg:
        m.eval()
        with torch.no_grad():
            preds = m.predict(img[:2])
            proto_shape = tuple(preds[1][2].shape) if isinstance(preds, tuple) else None
            extra = f" | proto={proto_shape}"
        m.train()

    print(
        f"{label:18s} | params={params:5.2f}M | GFLOPs={flops:5.1f} | bs=16 VRAM={vram:5.2f}GB | {bs/dt:5.1f} img/s | zero_grad={len(zero_grad_modules)}{extra}"
    )
    if zero_grad_modules:
        print("  -> zero_grad params:", zero_grad_modules)

    # Extra test on DBM-s-seg with frozen DBM-s teacher L_consist
    if label == "DBM-s (ours)":
        tmp_teacher = Path(tempfile.gettempdir()) / "tmp_dbm_teacher.pt"
        torch.save({"model": m.half().cpu(), "train_args": {"task": "detect"}}, tmp_teacher)
        m_det_path = tmp_teacher
    if label == "DBM-s-seg (ours)":
        from ultralytics.nn.tasks import load_checkpoint
        teacher, _ = load_checkpoint(str(m_det_path), device="cuda", inplace=True)
        teacher = teacher.float().eval()
        teacher.model[-1].capture_neck_feats = True
        with torch.no_grad():
            teacher(img)
            batch["_det_teacher_feats"] = [f.detach() for f in teacher.model[-1]._last_neck_feats]
            teacher.model[-1]._last_neck_feats = None
        m.model[-1].capture_neck_feats = True
        m.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            loss_c, _ = m.loss(batch)
        loss_c.sum().backward()
        assert torch.isfinite(loss_c.sum()), "L_consist produced non-finite loss!"
        assert m.model[-1]._last_neck_feats is None, "_last_neck_feats not cleared after loss!"
        # Also verify deepcopy works after training step (needed for ModelEMA & save_model)
        from copy import deepcopy
        _ = deepcopy(m)
        print(f"  -> L_consist teacher hook + deepcopy OK: base_loss={float(loss.sum()):.4f}, with_L_consist={float(loss_c.sum()):.4f}")
        del teacher
        if m_det_path.exists():
            m_det_path.unlink()

    del m
    torch.cuda.empty_cache()
