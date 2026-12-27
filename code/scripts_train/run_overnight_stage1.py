"""Overnight Round-1 Stage-1 Queue (seed=42, s-scale, RTX 5080 16GB safe batch=16, workers=2).

Each job executes in its own fresh subprocess (--worker-job) so Windows virtual commit memory,
DataLoader worker processes, and CUDA allocations are 100% reclaimed between jobs.

Phase 1 (Step 4 Val Gate + Formal Results):
  - DBM-Stl    : YOLOv12-s (base) vs DBM-s (ours)
  - DBM-Comp   : YOLOv12-s (base) vs DBM-s (ours)
  - DBM-Stlseg : YOLOv12-s-seg (base) vs DBM-s-seg (COCO) vs DBM-s-seg (DetInit + L_consist)

Auto-Gate Verification:
  Verifies val-split gains before automatically continuing to Phase 2.

Phase 2 (Overnight Relay on DBM-Conseg):
  - DBM-Conseg : YOLOv12-s-seg (base) vs DBM-s-seg (COCO)

Supports safe mid-run pause and exact-epoch resume via _DONE.json + weights/last.pt.
"""

import argparse
import csv
import datetime
import json
import os
import subprocess
import sys
import traceback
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
STATUS_TXT = OUT_ROOT / "PROGRESS_STATUS.txt"
SUMMARY_CSV = OUT_ROOT / "round1_stage1_val_summary.csv"


def log_status(msg: str) -> None:
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with open(STATUS_TXT, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def parse_args():
    p = argparse.ArgumentParser(description="Overnight Stage-1 formal training queue (seed=42, s-scale)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-gate-check", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--worker-job", type=str, default="", help="Internal worker mode: JSON job spec file")
    return p.parse_args()


def common_train_kwargs(args, project_dir: Path, run_name: str, data_yaml: Path, epochs: int):
    return dict(
        data=str(data_yaml),
        epochs=epochs,
        patience=args.patience,
        imgsz=640,
        batch=args.batch,
        device=0,
        workers=args.workers,
        cache=False,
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
    """Execute one training + val evaluation inside an isolated OS process."""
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
            log_status(f"[RE-VAL] {job_id} checkpoint shows finished epoch=-1, evaluating existing best.pt")
            resumed_done = True

    if not resumed_done:
        log_status(f"[START] {job_id} | init={init_ckpt.name} | epochs={train_kwargs['epochs']} | bs={train_kwargs['batch']} | workers={train_kwargs['workers']}")
        scaled_yaml = ensure_scale_yaml(model_yaml, f"{subset_name}_{run_name}", scale="s")
        model = YOLO(str(scaled_yaml))
        assert get_num_params(model.model) > 8_000_000, f"Scale error for {job_id}: params={get_num_params(model.model)}"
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


def check_gate(rows: list[dict]) -> tuple[bool, str]:
    by_job = {r["Job"]: r for r in rows}
    stl_b = by_job["DBM-Stl/yolov12s_base"]
    stl_o = by_job["DBM-Stl/dbms_ours"]
    cmp_b = by_job["DBM-Comp/yolov12s_base"]
    cmp_o = by_job["DBM-Comp/dbms_ours"]
    seg_b = by_job["DBM-Stlseg/yolov12s_base"]
    seg_o = by_job["DBM-Stlseg/dbms_ours"]

    stl_ok = (stl_o["Box_mAP50"] >= stl_b["Box_mAP50"] - 0.5) or (stl_o["Box_mAP50_95"] >= stl_b["Box_mAP50_95"])
    comp_ok = (cmp_o["Box_mAP50"] > cmp_b["Box_mAP50"]) or (cmp_o["Box_mAP50_95"] > cmp_b["Box_mAP50_95"])
    seg_ok = (seg_o["Mask_mAP50"] > seg_b["Mask_mAP50"]) or (seg_o["Mask_mAP50_95"] > seg_b["Mask_mAP50_95"])

    detail = (
        f"Gate Metrics (val):\n"
        f"  DBM-Stl   : Base {stl_b['Box_mAP50']:.2f}% / {stl_b['Box_mAP50_95']:.2f}% vs DBM {stl_o['Box_mAP50']:.2f}% / {stl_o['Box_mAP50_95']:.2f}% (pass={stl_ok})\n"
        f"  DBM-Comp  : Base {cmp_b['Box_mAP50']:.2f}% / {cmp_b['Box_mAP50_95']:.2f}% vs DBM {cmp_o['Box_mAP50']:.2f}% / {cmp_o['Box_mAP50_95']:.2f}% (pass={comp_ok})\n"
        f"  DBM-Stlseg: Base Mask {seg_b['Mask_mAP50']:.2f}% / {seg_b['Mask_mAP50_95']:.2f}% vs DBM Mask {seg_o['Mask_mAP50']:.2f}% / {seg_o['Mask_mAP50_95']:.2f}% (pass={seg_ok})"
    )
    return (stl_ok and comp_ok and seg_ok), detail


def main():
    args = parse_args()
    if args.worker_job:
        execute_single_job(Path(args.worker_job))
        return

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    log_status(f"=== Overnight Stage-1 Start (Subprocess Isolated) | GPU={torch.cuda.get_device_name(0)} | bs={args.batch} workers={args.workers} ===")

    if args.dry_run:
        for p in (PT_Y12S, Y12_DET_YAML, Y12_SEG_YAML, CFG_DIR / "yolo12s-DBM.yaml", CFG_DIR / "yolo12s-DBM-seg.yaml",
                  DS_ROOT / "DBM-Stl/data.yaml", DS_ROOT / "DBM-Comp/data.yaml", DS_ROOT / "DBM-Stlseg/data.yaml", DS_ROOT / "DBM-Conseg/data.yaml"):
            assert p.exists(), f"Missing {p}"
        log_status("[DRY-RUN OK] All paths verified cleanly.")
        return

    rows = []
    # ---------------- PHASE 1: Step 4 Val Gate + Formal Results ----------------
    stl_yaml = DS_ROOT / "DBM-Stl" / "data.yaml"
    rows.append(run_job(
        "DBM-Stl", "yolov12s_base", Y12_DET_YAML, PT_Y12S,
        {**common_train_kwargs(args, OUT_ROOT / "DBM-Stl", "yolov12s_base", stl_yaml, args.epochs), "dbm_loss_mode": "none"},
    ))
    save_summary(rows)

    rows.append(run_job(
        "DBM-Stl", "dbms_ours", CFG_DIR / "yolo12s-DBM.yaml", PT_Y12S,
        {
            **common_train_kwargs(args, OUT_ROOT / "DBM-Stl", "dbms_ours", stl_yaml, args.epochs),
            "dbm_loss_mode": "scale_nwd", "dbm_scale_lam": 0.50, "dbm_scale_tau": 0.015,
            "dbm_nwd_eta": 0.15, "dbm_nwd_tau": 0.005,
        },
    ))
    save_summary(rows)
    dbm_stl_best = Path(rows[-1]["Best_Weights"])

    comp_yaml = DS_ROOT / "DBM-Comp" / "data.yaml"
    rows.append(run_job(
        "DBM-Comp", "yolov12s_base", Y12_DET_YAML, PT_Y12S,
        {**common_train_kwargs(args, OUT_ROOT / "DBM-Comp", "yolov12s_base", comp_yaml, args.epochs), "dbm_loss_mode": "none"},
    ))
    save_summary(rows)

    rows.append(run_job(
        "DBM-Comp", "dbms_ours", CFG_DIR / "yolo12s-DBM.yaml", PT_Y12S,
        {
            **common_train_kwargs(args, OUT_ROOT / "DBM-Comp", "dbms_ours", comp_yaml, args.epochs),
            "dbm_loss_mode": "scale_nwd", "dbm_scale_lam": 0.50, "dbm_scale_tau": 0.015,
            "dbm_nwd_eta": 0.15, "dbm_nwd_tau": 0.005,
        },
    ))
    save_summary(rows)

    stlseg_yaml = DS_ROOT / "DBM-Stlseg" / "data.yaml"
    rows.append(run_job(
        "DBM-Stlseg", "yolov12s_base", Y12_SEG_YAML, PT_Y12S,
        {**common_train_kwargs(args, OUT_ROOT / "DBM-Stlseg", "yolov12s_base", stlseg_yaml, args.epochs), "dbm_loss_mode": "none", "dbm_teacher_det": ""},
    ))
    save_summary(rows)

    rows.append(run_job(
        "DBM-Stlseg", "dbms_coco", CFG_DIR / "yolo12s-DBM-seg.yaml", PT_Y12S,
        {
            **common_train_kwargs(args, OUT_ROOT / "DBM-Stlseg", "dbms_coco", stlseg_yaml, args.epochs),
            "dbm_loss_mode": "scale_nwd", "dbm_scale_lam": 0.50, "dbm_scale_tau": 0.015,
            "dbm_nwd_eta": 0.15, "dbm_nwd_tau": 0.005,
            "dbm_teacher_det": "", "dbm_consist_beta": 0.0,
        },
    ))
    save_summary(rows)

    rows.append(run_job(
        "DBM-Stlseg", "dbms_ours", CFG_DIR / "yolo12s-DBM-seg.yaml", dbm_stl_best,
        {
            **common_train_kwargs(args, OUT_ROOT / "DBM-Stlseg", "dbms_ours", stlseg_yaml, args.epochs),
            "dbm_loss_mode": "scale_nwd", "dbm_scale_lam": 0.50, "dbm_scale_tau": 0.015,
            "dbm_nwd_eta": 0.15, "dbm_nwd_tau": 0.005,
            "dbm_teacher_det": str(dbm_stl_best), "dbm_consist_beta": 0.15,
        },
    ))
    save_summary(rows)

    passed, detail = check_gate(rows)
    log_status(detail)
    if not passed and not args.skip_gate_check:
        log_status("[GATE HALT] Val gate did not pass cleanly. Stopping before Phase 2 so no GPU hours are wasted.")
        return

    # ---------------- PHASE 2: Overnight Relay on DBM-Conseg (no teacher needed) ----------------
    log_status("[GATE PASS] Auto-continuing to Phase 2: DBM-Conseg baseline & DBM-s-seg (COCO init)...")
    conseg_yaml = DS_ROOT / "DBM-Conseg" / "data.yaml"
    rows.append(run_job(
        "DBM-Conseg", "yolov12s_base", Y12_SEG_YAML, PT_Y12S,
        {**common_train_kwargs(args, OUT_ROOT / "DBM-Conseg", "yolov12s_base", conseg_yaml, args.epochs), "dbm_loss_mode": "none", "dbm_teacher_det": ""},
    ))
    save_summary(rows)

    rows.append(run_job(
        "DBM-Conseg", "dbms_coco", CFG_DIR / "yolo12s-DBM-seg.yaml", PT_Y12S,
        {
            **common_train_kwargs(args, OUT_ROOT / "DBM-Conseg", "dbms_coco", conseg_yaml, args.epochs),
            "batch": 8,  # Keep DBM-s-seg train/val strictly within 15.89 GiB physical VRAM (avoids shared-RAM commit spill)
            "dbm_loss_mode": "scale_nwd", "dbm_scale_lam": 0.50, "dbm_scale_tau": 0.015,
            "dbm_nwd_eta": 0.15, "dbm_nwd_tau": 0.005,
            "dbm_teacher_det": "", "dbm_consist_beta": 0.0,
        },
    ))
    save_summary(rows)
    log_status("=== Overnight Stage-1 Complete! All Phase 1 + Phase 2 jobs finished cleanly. ===")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log_status(f"[ERROR]\n{traceback.format_exc()}")
        raise
