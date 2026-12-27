"""Step 4 Val Gate Check: Fast s-scale validation-only check (DBM-Stl, DBM-Comp, DBM-Stlseg).

Strictly evaluates `val` split only (never touches `test` split) to verify positive gains over
YOLOv12-s before locking hyperparameters for full Step 5 multi-subset / multi-seed / baseline runs.
"""

import argparse
import csv
import os
import sys
from pathlib import Path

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
OUT_ROOT = V2_ROOT / "05_runs_and_weights" / "step4_gate"


def parse_args():
    p = argparse.ArgumentParser(description="Step 4 Val Gate Check on DBM-Stl, DBM-Comp, DBM-Stlseg")
    p.add_argument("--epochs-stl", type=int, default=120)
    p.add_argument("--epochs-comp", type=int, default=120)
    p.add_argument("--epochs-stlseg", type=int, default=120)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--skip-existing", action="store_true", default=True)
    return p.parse_args()


def common_train_kwargs(args, run_name: str, data_yaml: Path, epochs: int, is_comp: bool = False):
    return dict(
        data=str(data_yaml),
        epochs=epochs,
        patience=30,
        imgsz=640,
        batch=args.batch,
        device=0,
        workers=args.workers,
        seed=args.seed,
        deterministic=True,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        momentum=0.9,  # AdamW beta1=0.9, beta2=0.999
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_bias_lr=0.0,
        cos_lr=True,
        amp=True,
        mosaic=1.0,
        mixup=0.1 if is_comp else 0.0,
        fliplr=0.5,
        close_mosaic=10,
        project=str(OUT_ROOT),
        name=run_name,
        exist_ok=True,
        plots=True,
        val=True,
    )


def ensure_scale_yaml(src_yaml: Path, name: str, scale: str = "s") -> Path:
    """Create a cached s-scale YAML with `yolo12s` prefix and explicit `scale: s`."""
    cache_dir = OUT_ROOT / "_yamls"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / f"yolo12{scale}-{name}.yaml"
    import yaml
    data = yaml_model_load(str(src_yaml))
    data["scale"] = scale
    with open(dst, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    return dst


def run_one(job_name: str, model_yaml: Path, init_ckpt: Path, train_kwargs: dict, skip_existing: bool):
    run_dir = OUT_ROOT / job_name
    best_pt = run_dir / "weights" / "best.pt"
    results_csv = run_dir / "results.csv"

    if skip_existing and best_pt.exists() and results_csv.exists():
        print(f"[SKIP] {job_name}: found existing {best_pt}")
    else:
        print(f"\n{'='*72}\n[RUN ] {job_name} | init={init_ckpt.name}\n{'='*72}")
        scaled_yaml = ensure_scale_yaml(model_yaml, job_name, scale="s")
        model = YOLO(str(scaled_yaml))
        assert get_num_params(model.model) > 8_000_000, f"Expected s-scale (~9-11M), got {get_num_params(model.model)}"
        model.load(str(init_ckpt))
        model.train(**train_kwargs)

    # Read val metrics from best model on val split
    eval_model = YOLO(str(best_pt))
    metrics = eval_model.val(data=train_kwargs["data"], split="val", imgsz=640, batch=train_kwargs["batch"], plots=False, verbose=False)
    n_params = round(get_num_params(eval_model.model) / 1e6, 2)
    gflops = round(get_flops(eval_model.model, imgsz=640), 1)

    res = {
        "Run": job_name,
        "Params_M": n_params,
        "GFLOPs": gflops,
        "Box_P": round(float(metrics.box.mp) * 100, 2),
        "Box_R": round(float(metrics.box.mr) * 100, 2),
        "Box_mAP50": round(float(metrics.box.map50) * 100, 2),
        "Box_mAP50_95": round(float(metrics.box.map) * 100, 2),
        "Mask_mAP50": round(float(metrics.seg.map50) * 100, 2) if hasattr(metrics, "seg") and metrics.seg is not None else "",
        "Mask_mAP50_95": round(float(metrics.seg.map) * 100, 2) if hasattr(metrics, "seg") and metrics.seg is not None else "",
        "Best_Weights": str(best_pt),
    }
    print(f"[VAL ] {res}")
    return res


def main():
    args = parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"Ultralytics: {ultralytics.__file__}")
    print(f"GPU: {torch.cuda.get_device_name(0)} | Seed={args.seed}")

    rows = []

    # 1. DBM-Stl Detection Gate
    stl_yaml = DS_ROOT / "DBM-Stl" / "data.yaml"
    rows.append(run_one(
        "stl_yolov12s_base", Y12_DET_YAML, PT_Y12S,
        {**common_train_kwargs(args, "stl_yolov12s_base", stl_yaml, args.epochs_stl), "dbm_loss_mode": "none"},
        args.skip_existing,
    ))
    rows.append(run_one(
        "stl_dbms_ours", CFG_DIR / "yolo12s-DBM.yaml", PT_Y12S,
        {
            **common_train_kwargs(args, "stl_dbms_ours", stl_yaml, args.epochs_stl),
            "dbm_loss_mode": "scale_nwd", "dbm_scale_lam": 0.8, "dbm_scale_tau": 0.02,
            "dbm_nwd_eta": 0.35, "dbm_nwd_tau": 0.01,
        },
        args.skip_existing,
    ))
    dbm_stl_best = Path(rows[-1]["Best_Weights"])

    # 2. DBM-Comp Small-Object Detection Gate
    comp_yaml = DS_ROOT / "DBM-Comp" / "data.yaml"
    rows.append(run_one(
        "comp_yolov12s_base", Y12_DET_YAML, PT_Y12S,
        {**common_train_kwargs(args, "comp_yolov12s_base", comp_yaml, args.epochs_comp, is_comp=True), "dbm_loss_mode": "none"},
        args.skip_existing,
    ))
    rows.append(run_one(
        "comp_dbms_ours", CFG_DIR / "yolo12s-DBM.yaml", PT_Y12S,
        {
            **common_train_kwargs(args, "comp_dbms_ours", comp_yaml, args.epochs_comp, is_comp=True),
            "dbm_loss_mode": "scale_nwd", "dbm_scale_lam": 0.8, "dbm_scale_tau": 0.02,
            "dbm_nwd_eta": 0.35, "dbm_nwd_tau": 0.01,
        },
        args.skip_existing,
    ))

    # 3. DBM-Stlseg Segmentation Gate (COCO baseline vs DBM COCO-init vs DBM DetInit + L_consist)
    stlseg_yaml = DS_ROOT / "DBM-Stlseg" / "data.yaml"
    rows.append(run_one(
        "stlseg_yolov12s_base", Y12_SEG_YAML, PT_Y12S,
        {**common_train_kwargs(args, "stlseg_yolov12s_base", stlseg_yaml, args.epochs_stlseg), "dbm_loss_mode": "none", "dbm_teacher_det": ""},
        args.skip_existing,
    ))
    rows.append(run_one(
        "stlseg_dbms_coco", CFG_DIR / "yolo12s-DBM-seg.yaml", PT_Y12S,
        {
            **common_train_kwargs(args, "stlseg_dbms_coco", stlseg_yaml, args.epochs_stlseg),
            "dbm_loss_mode": "scale_nwd", "dbm_scale_lam": 0.8, "dbm_scale_tau": 0.02,
            "dbm_nwd_eta": 0.35, "dbm_nwd_tau": 0.01,
            "dbm_teacher_det": "", "dbm_consist_beta": 0.0,
        },
        args.skip_existing,
    ))
    rows.append(run_one(
        "stlseg_dbms_ours", CFG_DIR / "yolo12s-DBM-seg.yaml", dbm_stl_best,
        {
            **common_train_kwargs(args, "stlseg_dbms_ours", stlseg_yaml, args.epochs_stlseg),
            "dbm_loss_mode": "scale_nwd", "dbm_scale_lam": 0.8, "dbm_scale_tau": 0.02,
            "dbm_nwd_eta": 0.35, "dbm_nwd_tau": 0.01,
            "dbm_teacher_det": str(dbm_stl_best), "dbm_consist_beta": 0.15,
        },
        args.skip_existing,
    ))

    summary_csv = OUT_ROOT / "step4_gate_val_summary.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 72)
    print(f"Step 4 Val Gate Check Summary saved to: {summary_csv}")
    for r in rows:
        print(f"  {r['Run']:22s} | Box mAP50={r['Box_mAP50']:6.2f}% | mAP50-95={r['Box_mAP50_95']:6.2f}% | Mask mAP50={str(r['Mask_mAP50']):>6s}")


if __name__ == "__main__":
    main()
