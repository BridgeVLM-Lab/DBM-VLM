"""Round-1 Stage-2B Queue: Comprehensive Table-9 Ablations & Segmentation DetInit Controls.

Uses the exact same s-scale, seed=42, AdamW + cos_lr protocol and subprocess-per-job isolation
as Stage-1 and Stage-2A. Covers every reviewer-requested ablation (R1 #6-#8, R2 #4, R3 #3-#5):

  Group 1 (DBM-Stl, bs=16, 100ep):
    - abl_a1_daf        : YOLOv12 + DAF (none loss)           -> isolates DAF alone
    - abl_a2_p2         : YOLOv12 + P2 (none loss)            -> isolates P2 & FLOPs/Params delta
    - abl_a3_p2dy       : YOLOv12 + P2 + DyHead (none loss)   -> isolates DyHeadBlock
    - abl_a4_arch_ciou  : Full DBM arch (none/CIoU loss)      -> isolates Scale-NWD vs A5 (dbms_ours)
    - abl_a4_old_linear : Full DBM arch (old_linear 2-r_i)    -> compares legacy linear loss (R3 #4)
    - abl_a4_nwd_only   : Full DBM arch (nwd_only 0.5+0.5)    -> compares pure NWD blend (R1 #7)
    - abl_fapn          : YOLOv12 + FaPN + P2 + Dy + ScaleNWD -> compares DAF vs FaPN (R1 #6, R3 #3)

  Group 2 (DBM-Stlseg, bs=16, 100ep):
    - yolov12s_detinit  : YOLOv12-s-seg initialized from DBM-Stl/yolov12s_base (fair in-domain baseline)
    - dbms_detinit_nolc : DBM-s-seg initialized from DBM-Stl/dbms_ours WITHOUT L_consist (isolates L_consist)

  Group 3 (DBM-Comp, bs=16, 100ep):
    - Exact 7 ablation runs (abl_a1_daf .. abl_fapn) on small-component benchmark (R1 #6, R3 #5)

  Group 4 (DBM-Conseg, bs=8, 100ep):
    - yolov12s_detinit  : YOLOv12-s-seg initialized from DBM-Con/yolov12s_base (fair in-domain control, bs=8)
"""

import argparse
import csv
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

CODEBASE = Path(r"D:\desk\Under Review\DBM-ZJ\0.DBM_V2\04_codebase")
V2_ROOT = CODEBASE.parent
sys.path.insert(0, str(CODEBASE / "ultralytics_dbm"))

import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.nn.tasks import yaml_model_load
from ultralytics.utils.torch_utils import get_flops, get_num_params

DS_ROOT = V2_ROOT / "02_datasets_clean"
CFG_DIR = CODEBASE / "configs"
PT_Y12S = CODEBASE / "pretrained" / "yolo12s.pt"
Y12_DET_YAML = CODEBASE / "ultralytics_dbm/ultralytics/cfg/models/12/yolo12.yaml"
Y12_SEG_YAML = CODEBASE / "ultralytics_dbm/ultralytics/cfg/models/12/yolo12-seg.yaml"
OUT_ROOT = V2_ROOT / "05_runs_and_weights" / "round1_seed42"
STATUS_TXT = OUT_ROOT / "PROGRESS_STATUS_STAGE2B_ABL.txt"
SUMMARY_CSV = OUT_ROOT / "round1_stage2b_ablations_val_summary.csv"

SCALE_NWD_KWARGS = {
    "dbm_loss_mode": "scale_nwd",
    "dbm_scale_lam": 0.50,
    "dbm_scale_tau": 0.015,
    "dbm_nwd_eta": 0.15,
    "dbm_nwd_tau": 0.005,
}


def log_status(msg: str) -> None:
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with open(STATUS_TXT, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def parse_args():
    p = argparse.ArgumentParser(description="Round-1 Stage-2B comprehensive ablations & DetInit controls")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--worker-job", type=str, default="")
    return p.parse_args()


def common_train_kwargs(args, project_dir: Path, run_name: str, data_yaml: Path, batch: int):
    return dict(
        data=str(data_yaml),
        epochs=args.epochs,
        patience=args.patience,
        imgsz=640,
        batch=batch,
        device=0,
        workers=args.workers,
        cache=False,
        seed=args.seed,
        deterministic=True,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        momentum=0.9,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_bias_lr=0.0,
        cos_lr=True,
        amp=True,
        mosaic=1.0,
        mixup=0.0,
        fliplr=0.5,
        close_mosaic=10,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
        plots=True,
        val=True,
    )


def ensure_scale_yaml(src_yaml: Path, tag: str, scale: str = "s") -> Path:
    cache_dir = OUT_ROOT / "_yamls"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / f"yolo12{scale}-{tag}.yaml"
    data = yaml_model_load(str(src_yaml))
    data["scale"] = scale
    with open(dst, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    return dst


def execute_single_job(spec_path: Path) -> None:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    subset_name = spec["subset_name"]
    run_name = spec["run_name"]
    model_yaml = Path(spec["model_yaml"])
    init_ckpt = Path(spec["init_ckpt"])
    train_kwargs = spec["train_kwargs"]

    project_dir = OUT_ROOT / subset_name
    run_dir = project_dir / run_name
    done_flag = run_dir / "_DONE.json"
    last_pt = run_dir / "weights" / "last.pt"
    best_pt = run_dir / "weights" / "best.pt"
    job_id = f"{subset_name}/{run_name}"

    if done_flag.exists() and best_pt.exists():
        res = json.loads(done_flag.read_text(encoding="utf-8"))
        log_status(f"[SKIP] {job_id} already completed -> mAP50={res['Box_mAP50']:.2f}%")
        return

    resumed_done = False
    if last_pt.exists():
        ckpt_meta = torch.load(last_pt, map_location="cpu", weights_only=False)
        ep = int(ckpt_meta.get("epoch", -1))
        del ckpt_meta
        if ep >= 0:
            log_status(f"[RESUME] {job_id} from {last_pt} (last finished epoch={ep + 1})")
            model = YOLO(str(last_pt))
            model.train(
                resume=True,
                batch=train_kwargs["batch"],
                workers=train_kwargs["workers"],
                patience=train_kwargs["patience"],
            )
            del model
            resumed_done = True
        else:
            log_status(f"[RE-VAL] {job_id} checkpoint finished epoch=-1, evaluating existing best.pt")
            resumed_done = True

    if not resumed_done:
        log_status(
            f"[START] {job_id} | cfg={model_yaml.name} | init={init_ckpt.name} | "
            f"loss={train_kwargs.get('dbm_loss_mode', 'none')} | bs={train_kwargs['batch']}"
        )
        scaled_yaml = ensure_scale_yaml(model_yaml, f"{subset_name}_{run_name}", scale="s")
        model = YOLO(str(scaled_yaml))
        assert get_num_params(model.model) > 8_000_000, f"Scale error for {job_id}"
        model.load(str(init_ckpt))
        model.train(**train_kwargs)
        del model

    eval_ckpt = best_pt if best_pt.exists() else last_pt
    assert eval_ckpt.exists(), f"Missing trained weights for {job_id}!"
    eval_model = YOLO(str(eval_ckpt))
    metrics = eval_model.val(
        data=train_kwargs["data"],
        split="val",
        imgsz=640,
        batch=train_kwargs["batch"],
        workers=train_kwargs["workers"],
        plots=True,
        verbose=False,
    )
    n_params = round(get_num_params(eval_model.model) / 1e6, 2)
    gflops = round(get_flops(eval_model.model, imgsz=640), 1)
    del eval_model

    has_seg = hasattr(metrics, "seg") and metrics.seg is not None
    res = {
        "Job": job_id,
        "Subset": subset_name,
        "Model": run_name,
        "Params_M": n_params,
        "GFLOPs": gflops,
        "Box_P": round(float(metrics.box.mp) * 100, 2),
        "Box_R": round(float(metrics.box.mr) * 100, 2),
        "Box_mAP50": round(float(metrics.box.map50) * 100, 2),
        "Box_mAP50_95": round(float(metrics.box.map) * 100, 2),
        "Mask_mAP50": round(float(metrics.seg.map50) * 100, 2) if has_seg else "",
        "Mask_mAP50_95": round(float(metrics.seg.map) * 100, 2) if has_seg else "",
        "Best_Weights": str(eval_ckpt),
    }
    done_flag.write_text(json.dumps(res, indent=2), encoding="utf-8")
    log_status(
        f"[DONE ] {job_id} | Box mAP50={res['Box_mAP50']:.2f}% (50-95={res['Box_mAP50_95']:.2f}%)"
        + (f" | Mask mAP50={res['Mask_mAP50']:.2f}% (50-95={res['Mask_mAP50_95']:.2f}%)" if has_seg else "")
    )


def run_job(subset_name: str, run_name: str, model_yaml: Path, init_ckpt: Path, train_kwargs: dict) -> dict:
    run_dir = OUT_ROOT / subset_name / run_name
    done_flag = run_dir / "_DONE.json"
    best_pt = run_dir / "weights" / "best.pt"
    job_id = f"{subset_name}/{run_name}"

    if done_flag.exists() and best_pt.exists():
        res = json.loads(done_flag.read_text(encoding="utf-8"))
        log_status(f"[SKIP] {job_id} already completed -> mAP50={res['Box_mAP50']:.2f}%")
        return res

    jobs_dir = OUT_ROOT / "_jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    spec_path = jobs_dir / f"{subset_name}_{run_name}.json"
    spec_path.write_text(
        json.dumps(
            {
                "subset_name": subset_name,
                "run_name": run_name,
                "model_yaml": str(model_yaml),
                "init_ckpt": str(init_ckpt),
                "train_kwargs": train_kwargs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    proc = subprocess.run([sys.executable, __file__, "--worker-job", str(spec_path)], check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Subprocess failed for {job_id} with exit code {proc.returncode}")
    return json.loads(done_flag.read_text(encoding="utf-8"))


def save_summary(rows: list[dict]):
    if not rows:
        return
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_det_ablations(args, subset_name: str, data_yaml: Path, batch: int) -> list[tuple[str, str, Path, Path, dict]]:
    def kw(loss_kwargs: dict):
        return {**common_train_kwargs(args, OUT_ROOT / subset_name, "", data_yaml, batch), **loss_kwargs}

    jobs = []
    specs = [
        ("abl_a1_daf",        CFG_DIR / "yolo12s-DAF.yaml",  {"dbm_loss_mode": "none"}),
        ("abl_a2_p2",         CFG_DIR / "yolo12s-P2.yaml",   {"dbm_loss_mode": "none"}),
        ("abl_a3_p2dy",       CFG_DIR / "yolo12s-P2Dy.yaml", {"dbm_loss_mode": "none"}),
        ("abl_a4_arch_ciou",  CFG_DIR / "yolo12s-DBM.yaml",  {"dbm_loss_mode": "none"}),
        ("abl_a4_old_linear", CFG_DIR / "yolo12s-DBM.yaml",  {"dbm_loss_mode": "old_linear"}),
        ("abl_a4_nwd_only",   CFG_DIR / "yolo12s-DBM.yaml",  {"dbm_loss_mode": "nwd_only"}),
        ("abl_fapn",          CFG_DIR / "yolo12s-FaPN.yaml", SCALE_NWD_KWARGS),
    ]
    for name, yml, lkw in specs:
        k = common_train_kwargs(args, OUT_ROOT / subset_name, name, data_yaml, batch)
        k.update(lkw)
        jobs.append((subset_name, name, yml, PT_Y12S, k))
    return jobs


def main():
    args = parse_args()
    if args.worker_job:
        execute_single_job(Path(args.worker_job))
        return

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    log_status(
        f"=== Stage-2B Ablations Start | Ultralytics={ultralytics.__file__} | "
        f"GPU={torch.cuda.get_device_name(0)} | workers={args.workers} ==="
    )

    stl_det_base = OUT_ROOT / "DBM-Stl" / "yolov12s_base" / "weights" / "best.pt"
    stl_det_dbm = OUT_ROOT / "DBM-Stl" / "dbms_ours" / "weights" / "best.pt"
    con_det_base = OUT_ROOT / "DBM-Con" / "yolov12s_base" / "weights" / "best.pt"

    job_queue = []
    # Group 1: DBM-Stl (7 fast detection ablations -> completes ~3.5-4h, ideal before 11 AM)
    job_queue.extend(build_det_ablations(args, "DBM-Stl", DS_ROOT / "DBM-Stl" / "data.yaml", batch=16))

    # Group 2: DBM-Stlseg fair-init & L_consist isolation controls (2 fast seg runs -> ~1.5h)
    stlseg_yaml = DS_ROOT / "DBM-Stlseg" / "data.yaml"
    job_queue.append((
        "DBM-Stlseg", "yolov12s_detinit", Y12_SEG_YAML, stl_det_base,
        {
            **common_train_kwargs(args, OUT_ROOT / "DBM-Stlseg", "yolov12s_detinit", stlseg_yaml, batch=16),
            "dbm_loss_mode": "none", "dbm_teacher_det": "", "dbm_consist_beta": 0.0,
        },
    ))
    job_queue.append((
        "DBM-Stlseg", "dbms_detinit_nolc", CFG_DIR / "yolo12s-DBM-seg.yaml", stl_det_dbm,
        {
            **common_train_kwargs(args, OUT_ROOT / "DBM-Stlseg", "dbms_detinit_nolc", stlseg_yaml, batch=16),
            **SCALE_NWD_KWARGS, "dbm_teacher_det": "", "dbm_consist_beta": 0.0,
        },
    ))

    # Group 3: DBM-Comp small-component ablations (batch=8 to stay strictly within 15.89 GiB physical VRAM; nbs=64 identical)
    # Defer DBM-Comp/abl_fapn until FaPNAlign NaN issue is fixed cleanly after Stage-2B
    job_queue.extend(
        j for j in build_det_ablations(args, "DBM-Comp", DS_ROOT / "DBM-Comp" / "data.yaml", batch=8)
        if j[1] != "abl_fapn"
    )

    # Group 4: DBM-Conseg fair DetInit baseline control at matched batch=8 (~5h)
    conseg_yaml = DS_ROOT / "DBM-Conseg" / "data.yaml"
    job_queue.append((
        "DBM-Conseg", "yolov12s_detinit", Y12_SEG_YAML, con_det_base,
        {
            **common_train_kwargs(args, OUT_ROOT / "DBM-Conseg", "yolov12s_detinit", conseg_yaml, batch=8),
            "dbm_loss_mode": "none", "dbm_teacher_det": "", "dbm_consist_beta": 0.0,
        },
    ))

    if args.dry_run:
        seen_paths = set()
        for subset_name, run_name, yml, ckpt, kw in job_queue:
            for p in (yml, ckpt, Path(kw["data"])):
                if p not in seen_paths:
                    assert p.exists(), f"Missing {p} for {subset_name}/{run_name}"
                    seen_paths.add(p)
        log_status(f"[DRY-RUN OK] All {len(job_queue)} Stage-2B ablation job configs & init checkpoints verified.")
        return

    rows = []
    # Preload already-completed baseline & full DBM reference rows into Stage-2B summary CSV
    ref_jobs = [
        ("DBM-Stl", "yolov12s_base"), ("DBM-Stl", "dbms_ours"),
        ("DBM-Stlseg", "yolov12s_base"), ("DBM-Stlseg", "dbms_coco"), ("DBM-Stlseg", "dbms_ours"),
        ("DBM-Comp", "yolov12s_base"), ("DBM-Comp", "dbms_ours"),
        ("DBM-Conseg", "yolov12s_base"), ("DBM-Conseg", "dbms_coco"), ("DBM-Conseg", "dbms_ours"),
    ]
    for sub, nm in ref_jobs:
        djson = OUT_ROOT / sub / nm / "_DONE.json"
        if djson.exists():
            rows.append(json.loads(djson.read_text(encoding="utf-8")))
    save_summary(rows)

    for subset_name, run_name, yml, ckpt, kw in job_queue:
        rows.append(run_job(subset_name, run_name, yml, ckpt, kw))
        save_summary(rows)

    log_status(f"=== Stage-2B Ablations Complete! {len(job_queue)} ablation runs + {len(ref_jobs)} reference rows saved. ===")


if __name__ == "__main__":
    main()
