"""Stage-2B Fix + Stage-2C Part 1 Queue:
  1. Re-run fixed FaPNAlign (bounded tanh offset + FP32 BN) on DBM-Stl (bs=16) and DBM-Comp (bs=8).
  2. Cross-architecture s-scale YOLO baselines (seed=42, identical AdamW + cos_lr protocol):
     - DBM-Stl    (bs=16): yolov9s, yolov10s, yolo11s
     - DBM-Comp   (bs=8) : yolov9s, yolov10s, yolo11s
     - DBM-Stlseg (bs=16): yolo11s_seg
     - DBM-Conseg (bs=8) : yolo11s_seg

Each job runs in a fresh subprocess (--worker-job) with _DONE.json + last.pt resume safety.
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
PT_DIR = CODEBASE / "pretrained"
OUT_ROOT = V2_ROOT / "05_runs_and_weights" / "round1_seed42"
STATUS_TXT = OUT_ROOT / "PROGRESS_STATUS_STAGE2C_YOLO.txt"
SUMMARY_CSV = OUT_ROOT / "round1_stage2c_fapn_yolo_val_summary.csv"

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
    p = argparse.ArgumentParser(description="Stage-2B FaPN fix + Stage-2C YOLO s-scale cross-architecture queue")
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
    model_yaml = Path(spec["model_yaml"]) if spec["model_yaml"] else None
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
        src_label = model_yaml.name if model_yaml else init_ckpt.name
        log_status(f"[START] {job_id} | model={src_label} | init={init_ckpt.name} | bs={train_kwargs['batch']}")
        if model_yaml is not None:
            scaled_yaml = ensure_scale_yaml(model_yaml, f"{subset_name}_{run_name}", scale="s")
            model = YOLO(str(scaled_yaml))
            model.load(str(init_ckpt))
        else:
            model = YOLO(str(init_ckpt))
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
        f"[DONE ] {job_id} | Params={n_params:.2f}M {gflops:.1f}G | "
        f"Box mAP50={res['Box_mAP50']:.2f}% (50-95={res['Box_mAP50_95']:.2f}%)"
        + (f" | Mask mAP50={res['Mask_mAP50']:.2f}% (50-95={res['Mask_mAP50_95']:.2f}%)" if has_seg else "")
    )


def run_job(subset_name: str, run_name: str, model_yaml: Path | None, init_ckpt: Path, train_kwargs: dict) -> dict:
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
                "model_yaml": str(model_yaml) if model_yaml else "",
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


def main():
    args = parse_args()
    if args.worker_job:
        execute_single_job(Path(args.worker_job))
        return

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    log_status(
        f"=== Stage-2C FaPN-v2 + YOLO Cross-Arch Start | Ultralytics={ultralytics.__file__} | "
        f"GPU={torch.cuda.get_device_name(0)} | workers={args.workers} ==="
    )

    stl_yaml = DS_ROOT / "DBM-Stl" / "data.yaml"
    comp_yaml = DS_ROOT / "DBM-Comp" / "data.yaml"
    stlseg_yaml = DS_ROOT / "DBM-Stlseg" / "data.yaml"
    conseg_yaml = DS_ROOT / "DBM-Conseg" / "data.yaml"

    pt_y12s = PT_DIR / "yolo12s.pt"
    pt_y9s = PT_DIR / "yolov9s.pt"
    pt_y10s = PT_DIR / "yolov10s.pt"
    pt_y11s = PT_DIR / "yolo11s.pt"
    pt_y11s_seg = PT_DIR / "yolo11s-seg.pt"
    fapn_yaml = CFG_DIR / "yolo12s-FaPN.yaml"

    job_queue = [
        # 1. Fixed FaPNAlign ablations (bounded tanh offset + FP32 BN)
        ("DBM-Stl",  "abl_fapn_v2", fapn_yaml, pt_y12s, {**common_train_kwargs(args, OUT_ROOT / "DBM-Stl",  "abl_fapn_v2", stl_yaml,  batch=16), **SCALE_NWD_KWARGS}),
        ("DBM-Comp", "abl_fapn_v2", fapn_yaml, pt_y12s, {**common_train_kwargs(args, OUT_ROOT / "DBM-Comp", "abl_fapn_v2", comp_yaml, batch=8),  **SCALE_NWD_KWARGS}),
        # 2. Cross-architecture s-scale YOLO baselines on DBM-Stl (bs=16)
        ("DBM-Stl",  "yolov9s",     None, pt_y9s,  {**common_train_kwargs(args, OUT_ROOT / "DBM-Stl",  "yolov9s",  stl_yaml,  batch=16), "dbm_loss_mode": "none"}),
        ("DBM-Stl",  "yolov10s",    None, pt_y10s, {**common_train_kwargs(args, OUT_ROOT / "DBM-Stl",  "yolov10s", stl_yaml,  batch=16), "dbm_loss_mode": "none"}),
        ("DBM-Stl",  "yolo11s",     None, pt_y11s, {**common_train_kwargs(args, OUT_ROOT / "DBM-Stl",  "yolo11s",  stl_yaml,  batch=16), "dbm_loss_mode": "none"}),
        # 3. Cross-architecture s-scale YOLO baselines on DBM-Comp (bs=8 safe VRAM)
        ("DBM-Comp", "yolov9s",     None, pt_y9s,  {**common_train_kwargs(args, OUT_ROOT / "DBM-Comp", "yolov9s",  comp_yaml, batch=8),  "dbm_loss_mode": "none"}),
        ("DBM-Comp", "yolov10s",    None, pt_y10s, {**common_train_kwargs(args, OUT_ROOT / "DBM-Comp", "yolov10s", comp_yaml, batch=8),  "dbm_loss_mode": "none"}),
        ("DBM-Comp", "yolo11s",     None, pt_y11s, {**common_train_kwargs(args, OUT_ROOT / "DBM-Comp", "yolo11s",  comp_yaml, batch=8),  "dbm_loss_mode": "none"}),
        # 4. Segmentation cross-architecture YOLO11-s-seg baselines
        ("DBM-Stlseg", "yolo11s_seg", None, pt_y11s_seg, {**common_train_kwargs(args, OUT_ROOT / "DBM-Stlseg", "yolo11s_seg", stlseg_yaml, batch=16), "dbm_loss_mode": "none", "dbm_teacher_det": ""}),
        ("DBM-Conseg", "yolo11s_seg", None, pt_y11s_seg, {**common_train_kwargs(args, OUT_ROOT / "DBM-Conseg", "yolo11s_seg", conseg_yaml, batch=8),  "dbm_loss_mode": "none", "dbm_teacher_det": ""}),
    ]

    if args.dry_run:
        checked = set()
        for sub, nm, yml, ckpt, kw in job_queue:
            for p in ([yml] if yml else []) + [ckpt, Path(kw["data"])]:
                if p not in checked:
                    assert p.exists(), f"Missing {p} for {sub}/{nm}"
                    checked.add(p)
        log_status(f"[DRY-RUN OK] All {len(job_queue)} Stage-2C FaPN-v2 + YOLO job configs & weights verified.")
        return

    rows = []
    for sub, nm in [
        ("DBM-Stl", "yolov12s_base"), ("DBM-Stl", "dbms_ours"),
        ("DBM-Comp", "yolov12s_base"), ("DBM-Comp", "dbms_ours"),
        ("DBM-Stlseg", "yolov12s_base"), ("DBM-Stlseg", "dbms_ours"),
        ("DBM-Conseg", "yolov12s_base"), ("DBM-Conseg", "dbms_coco"), ("DBM-Conseg", "dbms_ours"),
    ]:
        dj = OUT_ROOT / sub / nm / "_DONE.json"
        if dj.exists():
            rows.append(json.loads(dj.read_text(encoding="utf-8")))
    save_summary(rows)

    for sub, nm, yml, ckpt, kw in job_queue:
        rows.append(run_job(sub, nm, yml, ckpt, kw))
        save_summary(rows)

    log_status(f"=== Stage-2C FaPN-v2 + YOLO Complete! {len(job_queue)} jobs finished cleanly. ===")


if __name__ == "__main__":
    main()
