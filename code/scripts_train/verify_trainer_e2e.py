"""End-to-end 1-epoch trainer integration smoke test using temporary 8-image copies of real data."""

import shutil
import sys
import tempfile
from pathlib import Path
import yaml

CODEBASE = Path(r"D:\desk\Under Review\DBM-ZJ\0.DBM_V2\04_codebase")
V2_ROOT = CODEBASE.parent
sys.path.insert(0, str(CODEBASE / "ultralytics_dbm"))

import ultralytics
from ultralytics import YOLO
from ultralytics.nn.tasks import yaml_model_load
from ultralytics.utils.torch_utils import get_num_params

DS_ROOT = V2_ROOT / "02_datasets_clean"
CFG_DIR = CODEBASE / "configs"
PT_Y12S = CODEBASE / "pretrained" / "yolo12s.pt"


def build_mini_dataset(src_ds: Path, dst_ds: Path, max_train: int = 8, max_val: int = 4):
    cfg = yaml.safe_load((src_ds / "data.yaml").read_text(encoding="utf-8"))
    for sp, lim in (("train", max_train), ("val", max_val)):
        img_out = dst_ds / sp / "images"
        lbl_out = dst_ds / sp / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        imgs = sorted((src_ds / sp / "images").glob("*"))[:lim]
        for im in imgs:
            lbl = src_ds / sp / "labels" / f"{im.stem}.txt"
            if lbl.exists():
                shutil.copy2(im, img_out / im.name)
                shutil.copy2(lbl, lbl_out / lbl.name)
    out_cfg = {
        "path": str(dst_ds),
        "train": "train/images",
        "val": "val/images",
        "nc": cfg["nc"],
        "names": cfg["names"],
    }
    yaml_path = dst_ds / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(out_cfg, sort_keys=False), encoding="utf-8")
    return yaml_path


def main():
    print("Ultralytics loaded from:", ultralytics.__file__)
    tmp_root = Path(tempfile.mkdtemp(prefix="dbm_e2e_"))
    try:
        det_yaml = build_mini_dataset(DS_ROOT / "DBM-Stl", tmp_root / "mini_stl")
        seg_yaml = build_mini_dataset(DS_ROOT / "DBM-Stlseg", tmp_root / "mini_stlseg")

        # 1) Detection E2E 1-epoch train + val
        det_model = YOLO(str(CFG_DIR / "yolo12s-DBM.yaml"))
        assert get_num_params(det_model.model) > 8_000_000, "DBM-s not s-scale!"
        det_model.load(str(PT_Y12S))
        det_model.train(
            data=str(det_yaml),
            epochs=1,
            batch=4,
            imgsz=640,
            workers=0,
            device=0,
            seed=42,
            optimizer="AdamW",
            lr0=0.001,
            momentum=0.9,
            weight_decay=0.0005,
            cos_lr=True,
            warmup_bias_lr=0.0,
            dbm_loss_mode="scale_nwd",
            dbm_scale_lam=0.8,
            dbm_scale_tau=0.02,
            dbm_nwd_eta=0.35,
            dbm_nwd_tau=0.01,
            project=str(tmp_root / "runs"),
            name="det_e2e",
            exist_ok=True,
            plots=False,
            verbose=False,
        )
        det_best = tmp_root / "runs" / "det_e2e" / "weights" / "best.pt"
        if not det_best.exists():
            det_best = tmp_root / "runs" / "det_e2e" / "weights" / "last.pt"
        assert det_best.exists(), "Detection E2E did not save weights!"
        assert (tmp_root / "runs" / "det_e2e" / "results.csv").exists(), "Detection E2E missing results.csv!"
        print(f"[PASS] Detection E2E trainer + EMA + validator OK: {det_best.name}")

        # 2) Segmentation E2E 1-epoch train + DetInit + L_consist teacher + val
        seg_model = YOLO(str(CFG_DIR / "yolo12s-DBM-seg.yaml"))
        assert get_num_params(seg_model.model) > 8_000_000, "DBM-s-seg not s-scale!"
        seg_model.load(str(det_best))
        seg_model.train(
            data=str(seg_yaml),
            epochs=1,
            batch=4,
            imgsz=640,
            workers=0,
            device=0,
            seed=42,
            optimizer="AdamW",
            lr0=0.001,
            momentum=0.9,
            weight_decay=0.0005,
            cos_lr=True,
            warmup_bias_lr=0.0,
            dbm_loss_mode="scale_nwd",
            dbm_scale_lam=0.8,
            dbm_scale_tau=0.02,
            dbm_nwd_eta=0.35,
            dbm_nwd_tau=0.01,
            dbm_teacher_det=str(det_best),
            dbm_consist_beta=0.15,
            project=str(tmp_root / "runs"),
            name="seg_e2e",
            exist_ok=True,
            plots=False,
            verbose=False,
        )
        seg_best = tmp_root / "runs" / "seg_e2e" / "weights" / "best.pt"
        if not seg_best.exists():
            seg_best = tmp_root / "runs" / "seg_e2e" / "weights" / "last.pt"
        assert seg_best.exists(), "Segmentation E2E did not save weights!"
        assert (tmp_root / "runs" / "seg_e2e" / "results.csv").exists(), "Segmentation E2E missing results.csv!"
        print(f"[PASS] Segmentation E2E trainer + DetInit + L_consist + EMA + validator OK: {seg_best.name}")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
        print(f"[CLEAN] Removed temp dir {tmp_root}")


if __name__ == "__main__":
    main()
