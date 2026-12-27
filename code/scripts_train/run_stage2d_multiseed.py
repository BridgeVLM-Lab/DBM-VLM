"""Stage-2D Queue: 3-Seed Robustness Runs (seeds 2026 & 2027; paired with existing round1_seed42).

Runs YOLOv12-s baseline vs DBM-s (ours) across the 4 subsets requested by reviewers (R1, R3):
  Per seed in [2026, 2027]:
    1. DBM-Stl    (bs=16): yolov12s_base, dbms_ours
    2. DBM-Stlseg (bs=16): yolov12s_base, dbms_ours (end-to-end init/teacher from same-seed DBM-Stl/dbms_ours)
    3. DBM-Comp   (bs=8) : yolov12s_base, dbms_ours (safe VRAM, identical nbs=64)
    4. DBM-Conseg (bs=8) : yolov12s_base, dbms_ours (seg seed varied; init/teacher reuses seed=42 DBM-Con/dbms_ours)

Outputs saved cleanly under:
  05_runs_and_weights/multiseed/seed_{seed}/{subset}/{model}
without modifying round1_seed42. Uses subprocess-per-job isolation and _DONE.json + last.pt resume.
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
R1_ROOT = V2_ROOT / "05_runs_and_weights" / "round1_seed42"
OUT_ROOT = V2_ROOT / "05_runs_and_weights" / "multiseed"
STATUS_TXT = OUT_ROOT / "PROGRESS_STATUS_STAGE2D_MULTISEED.txt"
SUMMARY_CSV = OUT_ROOT / "multiseed_3seed_val_summary.csv"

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
    p = argparse.ArgumentParser(description="Stage-2D multi-seed queue (seeds 2026 & 2027)")
    p.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--worker-job", type=str, default="")
    return p.parse_args()


def common_train_kwargs(args, seed: int, project_dir: Path, run_name: str, data_yaml: Path, batch: int):
    return dict(
        data=str(data_yaml),
        epochs=args.epochs,
        patience=args.patience,
        imgsz=640,
        batch=batch,
        device=0,
        workers=args.workers,
        cache=False,
        seed=seed,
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
    seed = int(spec["seed"])
    subset_name = spec["subset_name"]
    run_name = spec["run_name"]
    model_yaml = Path(spec["model_yaml"])
    init_ckpt = Path(spec["init_ckpt"])
    train_kwargs = spec["train_kwargs"]

    project_dir = OUT_ROOT / f"seed_{seed}" / subset_name
    run_dir = project_dir / run_name
    done_flag = run_dir / "_DONE.json"
    last_pt = run_dir / "weights" / "last.pt"
    best_pt = run_dir / "weights" / "best.pt"
    job_id = f"seed_{seed}/{subset_name}/{run_name}"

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
            log_status(f"[RE-VAL] {job_id} finished epoch=-1, evaluating existing best.pt")
            resumed_done = True

    if not resumed_done:
        log_status(f"[START] {job_id} | cfg={model_yaml.name} | init={init_ckpt.name} | bs={train_kwargs['batch']}")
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
        "Seed": seed,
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


def run_job(seed: int, subset_name: str, run_name: str, model_yaml: Path, init_ckpt: Path, train_kwargs: dict) -> dict:
    run_dir = OUT_ROOT / f"seed_{seed}" / subset_name / run_name
    done_flag = run_dir / "_DONE.json"
    best_pt = run_dir / "weights" / "best.pt"
    job_id = f"seed_{seed}/{subset_name}/{run_name}"

    if done_flag.exists() and best_pt.exists():
        res = json.loads(done_flag.read_text(encoding="utf-8"))
        log_status(f"[SKIP] {job_id} already completed -> mAP50={res['Box_mAP50']:.2f}%")
        return res

    jobs_dir = OUT_ROOT / "_jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    spec_path = jobs_dir / f"seed{seed}_{subset_name}_{run_name}.json"
    spec_path.write_text(
        json.dumps(
            {
                "seed": seed,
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


def main():
    args = parse_args()
    if args.worker_job:
        execute_single_job(Path(args.worker_job))
        return

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    con_dbm_best = R1_ROOT / "DBM-Con" / "dbms_ours" / "weights" / "best.pt"
    stl_yaml = DS_ROOT / "DBM-Stl" / "data.yaml"
    comp_yaml = DS_ROOT / "DBM-Comp" / "data.yaml"
    stlseg_yaml = DS_ROOT / "DBM-Stlseg" / "data.yaml"
    conseg_yaml = DS_ROOT / "DBM-Conseg" / "data.yaml"
    dbm_det_yaml = CFG_DIR / "yolo12s-DBM.yaml"
    dbm_seg_yaml = CFG_DIR / "yolo12s-DBM-seg.yaml"

    if args.dry_run:
        for p in (PT_Y12S, Y12_DET_YAML, Y12_SEG_YAML, dbm_det_yaml, dbm_seg_yaml,
                  con_dbm_best, stl_yaml, comp_yaml, stlseg_yaml, conseg_yaml):
            assert p.exists(), f"Missing {p}"
        for sub in ("DBM-Stl", "DBM-Comp", "DBM-Stlseg", "DBM-Conseg"):
            for nm in ("yolov12s_base", "dbms_ours"):
                assert (R1_ROOT / sub / nm / "_DONE.json").exists(), f"Missing seed=42 ref {sub}/{nm}"
        log_status(f"[DRY-RUN OK] All paths & seed=42 refs verified cleanly (seeds={args.seeds}, {len(args.seeds)*8} new jobs).")
        return

    log_status(f"=== Stage-2D Multi-Seed Start | seeds={args.seeds} | Ultralytics={ultralytics.__file__} | GPU={torch.cuda.get_device_name(0)} ===")

    rows = []
    # Preload seed=42 reference rows
    for sub in ("DBM-Stl", "DBM-Comp", "DBM-Stlseg", "DBM-Conseg"):
        for nm in ("yolov12s_base", "dbms_ours"):
            d = json.loads((R1_ROOT / sub / nm / "_DONE.json").read_text(encoding="utf-8"))
            rows.append({"Seed": 42, **d})
    save_summary(rows)

    for seed in args.seeds:
        p_seed = OUT_ROOT / f"seed_{seed}"
        # 1. DBM-Stl (bs=16)
        rows.append(run_job(seed, "DBM-Stl", "yolov12s_base", Y12_DET_YAML, PT_Y12S,
                            {**common_train_kwargs(args, seed, p_seed / "DBM-Stl", "yolov12s_base", stl_yaml, batch=16), "dbm_loss_mode": "none"}))
        save_summary(rows)

        stl_dbm_res = run_job(seed, "DBM-Stl", "dbms_ours", dbm_det_yaml, PT_Y12S,
                              {**common_train_kwargs(args, seed, p_seed / "DBM-Stl", "dbms_ours", stl_yaml, batch=16), **SCALE_NWD_KWARGS})
        rows.append(stl_dbm_res)
        save_summary(rows)
        stl_dbm_best_seed = Path(stl_dbm_res["Best_Weights"])

        # 2. DBM-Stlseg (bs=16, paired with same-seed DBM-Stl/dbms_ours teacher/init)
        rows.append(run_job(seed, "DBM-Stlseg", "yolov12s_base", Y12_SEG_YAML, PT_Y12S,
                            {**common_train_kwargs(args, seed, p_seed / "DBM-Stlseg", "yolov12s_base", stlseg_yaml, batch=16),
                             "dbm_loss_mode": "none", "dbm_teacher_det": ""}))
        save_summary(rows)

        rows.append(run_job(seed, "DBM-Stlseg", "dbms_ours", dbm_seg_yaml, stl_dbm_best_seed,
                            {**common_train_kwargs(args, seed, p_seed / "DBM-Stlseg", "dbms_ours", stlseg_yaml, batch=16),
                             **SCALE_NWD_KWARGS, "dbm_teacher_det": str(stl_dbm_best_seed), "dbm_consist_beta": 0.15}))
        save_summary(rows)

        # 3. DBM-Comp (bs=8 safe VRAM, identical nbs=64)
        rows.append(run_job(seed, "DBM-Comp", "yolov12s_base", Y12_DET_YAML, PT_Y12S,
                            {**common_train_kwargs(args, seed, p_seed / "DBM-Comp", "yolov12s_base", comp_yaml, batch=8), "dbm_loss_mode": "none"}))
        save_summary(rows)

        rows.append(run_job(seed, "DBM-Comp", "dbms_ours", dbm_det_yaml, PT_Y12S,
                            {**common_train_kwargs(args, seed, p_seed / "DBM-Comp", "dbms_ours", comp_yaml, batch=8), **SCALE_NWD_KWARGS}))
        save_summary(rows)

        # 4. DBM-Conseg (bs=8 safe VRAM; seg seed varied, det init/teacher reuses seed=42 DBM-Con/dbms_ours)
        rows.append(run_job(seed, "DBM-Conseg", "yolov12s_base", Y12_SEG_YAML, PT_Y12S,
                            {**common_train_kwargs(args, seed, p_seed / "DBM-Conseg", "yolov12s_base", conseg_yaml, batch=8),
                             "dbm_loss_mode": "none", "dbm_teacher_det": ""}))
        save_summary(rows)

        rows.append(run_job(seed, "DBM-Conseg", "dbms_ours", dbm_seg_yaml, con_dbm_best,
                            {**common_train_kwargs(args, seed, p_seed / "DBM-Conseg", "dbms_ours", conseg_yaml, batch=8),
                             **SCALE_NWD_KWARGS, "dbm_teacher_det": str(con_dbm_best), "dbm_consist_beta": 0.15}))
        save_summary(rows)

    log_status(f"=== Stage-2D Multi-Seed Complete! {len(args.seeds)*8} new runs + 8 seed=42 refs saved. ===")


if __name__ == "__main__":
    main()
