"""Unified RTX 5080 FP16 speed/cost benchmark + Nanjing 4th Bridge quantitative field evaluation.

Part A: Speed / Memory Benchmark (FP16, batch=1, imgsz=640, warmup=20, timed=100, CUDA events)
  - Isolates with-P2 vs without-P2 (yolov12s_base, abl_a1_daf, abl_a2_p2, abl_a3_p2dy, abl_fapn_v2, dbms_ours)
  - Includes YOLO baselines (v9s/v10s/11s/11s-seg) and non-YOLO Transformers (dfine_s/rtdetrv2_r18vd/mask2former_swin_t)

Part B: Nanjing 4th Bridge Quantitative Field Evaluation (03_field_eval_nj4/)
  - 7 inspector-labeled DJI UAV images (139 mapped GT instances across Comp/Stl/Con classes)
  - Evaluates yolov12s_base vs dbms_ours at conf=0.25 and conf=0.15 (IoU=0.50):
    Precision, Recall, F1, TP, FP, FN, FP per image (overall & per class)
  - Generates LabelMe JSON pre-annotations + preview JPGs for the 22 truly new unlabeled images
    inside extra_24_unlabeled/ (excluding the 2 overlapping filenames with the 7 labeled images)

Outputs under: D:\\desk\\Under Review\\DBM-ZJ\\0.DBM_V2\\06_paper_assets\\test_eval\\
  - speed_benchmark_rtx5080_fp16.csv
  - nj4_field_eval_metrics.csv
  - nj4_field_eval_per_class.csv
  - 03_field_eval_nj4/pre_annotations_22/ (JSON + preview PNGs)
"""

import csv
import datetime
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

V2_ROOT = Path(r"D:\desk\Under Review\DBM-ZJ\0.DBM_V2")
CODEBASE = V2_ROOT / "04_codebase"
sys.path.insert(0, str(CODEBASE / "ultralytics_dbm"))

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from transformers import (
    DFineForObjectDetection,
    Mask2FormerForUniversalSegmentation,
    RTDetrV2ForObjectDetection,
)
from ultralytics import YOLO
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.torch_utils import get_flops, get_num_params

R1_ROOT = V2_ROOT / "05_runs_and_weights" / "round1_seed42"
DS_ROOT = V2_ROOT / "02_datasets_clean"
NJ4_ROOT = V2_ROOT / "03_field_eval_nj4"
OUT_DIR = V2_ROOT / "06_paper_assets" / "test_eval"

SNAP_DFINE = Path(r"D:\Cache\huggingface\hub\models--ustc-community--dfine-small-coco\snapshots\f79e65b5fbb33ceb9d3ebba042955d7410c608f8")
SNAP_RTDETR = Path(r"D:\Cache\huggingface\hub\models--PekingU--rtdetr_v2_r18vd\snapshots\5650961749fa93567c0d46fc7f43ea4f9e914107")
SNAP_M2F = Path(r"D:\Cache\huggingface\hub\models--facebook--mask2former-swin-tiny-coco-instance\snapshots\22c4a2f15dc88149b8b8d9f4d42c54431fbd66f6")


def log(msg: str) -> None:
    print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def bench_model(name: str, subset: str, arch_kind: str, weights: Path, nc: int, device, warmup: int = 20, iters: int = 100) -> dict:
    id2label = {i: f"c{i}" for i in range(nc)}
    label2id = {v: k for k, v in id2label.items()}

    x = torch.rand(1, 3, 640, 640, device=device, dtype=torch.float16 if arch_kind == "yolo" else torch.float32)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    if arch_kind == "yolo":
        model = YOLO(str(weights)).model.to(device)
        model.fuse()
        model.eval()
        params_m = round(get_num_params(model) / 1e6, 2)
        try:
            gflops = round(float(get_flops(model, imgsz=640)), 2)
        except Exception:
            gflops = ""
        model.half()
        fwd = lambda: model(x)
        amp_ctx = lambda: torch.amp.autocast("cuda", dtype=torch.float16)
    else:
        if arch_kind == "dfine_s":
            model = DFineForObjectDetection.from_pretrained(str(SNAP_DFINE), num_labels=nc, id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True)
        elif arch_kind == "rtdetrv2_r18vd":
            model = RTDetrV2ForObjectDetection.from_pretrained(str(SNAP_RTDETR), num_labels=nc, id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True)
        else:
            model = Mask2FormerForUniversalSegmentation.from_pretrained(str(SNAP_M2F), num_labels=nc, id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True)
        ck = torch.load(str(weights), map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state"] if "model_state" in ck else ck, strict=True)
        model.to(device).eval()
        params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
        gflops = ""
        fwd = lambda: model(pixel_values=x)
        amp_ctx = lambda: torch.amp.autocast("cuda", dtype=torch.float16)

    with torch.no_grad():
        for _ in range(warmup):
            with amp_ctx():
                _ = fwd()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            starts[i].record()
            with amp_ctx():
                _ = fwd()
            ends[i].record()
        torch.cuda.synchronize(device)
        times = [s.elapsed_time(e) for s, e in zip(starts, ends)]
        peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)

    med_ms = float(np.median(times))
    mean_ms = float(np.mean(times))
    fps = 1000.0 / max(med_ms, 1e-6)
    del model
    torch.cuda.empty_cache()
    return {
        "Subset": subset,
        "Model": name,
        "Arch": arch_kind,
        "Params_M": params_m,
        "GFLOPs": gflops,
        "Latency_Median_ms": round(med_ms, 2),
        "Latency_Mean_ms": round(mean_ms, 2),
        "FPS_FP16_bs1": round(fps, 1),
        "Peak_VRAM_MB": peak_mb,
        "Notes": "with_P2" if name in ("abl_a2_p2", "abl_a3_p2dy", "dbms_ours", "abl_fapn_v2") else "no_P2",
    }


def run_speed_benchmark(device) -> None:
    log("=== Part A: RTX 5080 FP16 batch=1 Speed & Memory Benchmark ===")
    specs = [
        # DBM-Stl (nc=3): isolates P2 / DyHead / DAF / FaPN / YOLO / DETR
        ("DBM-Stl", "yolov12s_base", "yolo", R1_ROOT / "DBM-Stl/yolov12s_base/weights/best.pt", 3),
        ("DBM-Stl", "abl_a1_daf", "yolo", R1_ROOT / "DBM-Stl/abl_a1_daf/weights/best.pt", 3),
        ("DBM-Stl", "abl_a2_p2", "yolo", R1_ROOT / "DBM-Stl/abl_a2_p2/weights/best.pt", 3),
        ("DBM-Stl", "abl_a3_p2dy", "yolo", R1_ROOT / "DBM-Stl/abl_a3_p2dy/weights/best.pt", 3),
        ("DBM-Stl", "abl_fapn_v2", "yolo", R1_ROOT / "DBM-Stl/abl_fapn_v2/weights/best.pt", 3),
        ("DBM-Stl", "dbms_ours", "yolo", R1_ROOT / "DBM-Stl/dbms_ours/weights/best.pt", 3),
        ("DBM-Stl", "yolov9s", "yolo", R1_ROOT / "DBM-Stl/yolov9s/weights/best.pt", 3),
        ("DBM-Stl", "yolov10s", "yolo", R1_ROOT / "DBM-Stl/yolov10s/weights/best.pt", 3),
        ("DBM-Stl", "yolo11s", "yolo", R1_ROOT / "DBM-Stl/yolo11s/weights/best.pt", 3),
        ("DBM-Stl", "dfine_s", "dfine_s", R1_ROOT / "DBM-Stl/dfine_s/best.pt", 3),
        ("DBM-Stl", "rtdetrv2_r18vd", "rtdetrv2_r18vd", R1_ROOT / "DBM-Stl/rtdetrv2_r18vd/best.pt", 3),
        # DBM-Comp (nc=5) & DBM-Con (nc=4)
        ("DBM-Comp", "yolov12s_base", "yolo", R1_ROOT / "DBM-Comp/yolov12s_base/weights/best.pt", 5),
        ("DBM-Comp", "dbms_ours", "yolo", R1_ROOT / "DBM-Comp/dbms_ours/weights/best.pt", 5),
        ("DBM-Con", "yolov12s_base", "yolo", R1_ROOT / "DBM-Con/yolov12s_base/weights/best.pt", 4),
        ("DBM-Con", "dbms_ours", "yolo", R1_ROOT / "DBM-Con/dbms_ours/weights/best.pt", 4),
        # Segmentation: DBM-Conseg (nc=5) & DBM-Stlseg (nc=3)
        ("DBM-Conseg", "yolov12s_base", "yolo", R1_ROOT / "DBM-Conseg/yolov12s_base/weights/best.pt", 5),
        ("DBM-Conseg", "yolo11s_seg", "yolo", R1_ROOT / "DBM-Conseg/yolo11s_seg/weights/best.pt", 5),
        ("DBM-Conseg", "dbms_ours", "yolo", R1_ROOT / "DBM-Conseg/dbms_ours/weights/best.pt", 5),
        ("DBM-Conseg", "mask2former_swin_t", "mask2former_swin_t", R1_ROOT / "DBM-Conseg/mask2former_swin_t/best.pt", 5),
        ("DBM-Stlseg", "yolov12s_base", "yolo", R1_ROOT / "DBM-Stlseg/yolov12s_base/weights/best.pt", 3),
        ("DBM-Stlseg", "yolo11s_seg", "yolo", R1_ROOT / "DBM-Stlseg/yolo11s_seg/weights/best.pt", 3),
        ("DBM-Stlseg", "dbms_ours", "yolo", R1_ROOT / "DBM-Stlseg/dbms_ours/weights/best.pt", 3),
        ("DBM-Stlseg", "mask2former_swin_t", "mask2former_swin_t", R1_ROOT / "DBM-Stlseg/mask2former_swin_t/best.pt", 3),
    ]
    rows = []
    for subset, name, arch, w, nc in specs:
        if not w.exists():
            log(f"  [MISSING] {w}")
            continue
        r = bench_model(name, subset, arch, w, nc, device)
        rows.append(r)
        log(f"  {subset:10s} | {name:18s} | {r['Params_M']:5.2f}M | {str(r['GFLOPs']):>6s}G | {r['Latency_Median_ms']:5.2f} ms | {r['FPS_FP16_bs1']:5.1f} FPS | {r['Peak_VRAM_MB']:6.1f} MB")
    write_csv(OUT_DIR / "speed_benchmark_rtx5080_fp16.csv", rows)


def letterbox_with_inv(img: np.ndarray, imgsz: int = 640):
    h, w = img.shape[:2]
    r = min(imgsz / h, imgsz / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (imgsz - nw) / 2.0, (imgsz - nh) / 2.0
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, r, left, top


@torch.no_grad()
def predict_yolo_orig(model, img_rgb: np.ndarray, conf_thr: float, device):
    h, w = img_rgb.shape[:2]
    padded, r, pad_l, pad_t = letterbox_with_inv(img_rgb, 640)
    x = torch.from_numpy(np.ascontiguousarray(padded)).permute(2, 0, 1).unsqueeze(0).to(device).half() / 255.0
    out = model(x)
    preds = out[0] if isinstance(out, (list, tuple)) else out
    det = non_max_suppression(preds, conf_thres=conf_thr, iou_thres=0.5, max_det=300)[0]
    if det.shape[0] == 0:
        return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,), dtype=int)
    boxes = det[:, :4].float().cpu().numpy()
    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - pad_l) / r, 0, w)
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - pad_t) / r, 0, h)
    confs = det[:, 4].float().cpu().numpy()
    clss = det[:, 5].long().cpu().numpy()
    return boxes, confs, clss


def run_nj4_field_eval(device) -> None:
    log("=== Part B: Nanjing 4th Bridge Quantitative Field Evaluation ===")
    # Mapping from NJ4 classes.txt (0..10) -> (subset, target_class_id, class_name)
    nj4_map = {
        "DBM-Comp": {0: (0, "Normal"), 1: (1, "Loose"), 2: (3, "Rust"), 4: (4, "Broken cable")},
        "DBM-Stl": {6: (0, "Failure"), 7: (1, "Peeling"), 3: (2, "Corrosion"), 9: (2, "Corrosion")},
        "DBM-Con": {10: (0, "Crack"), 5: (1, "Peeling"), 8: (3, "Hole")},
    }
    subset_names = {
        "DBM-Comp": {0: "Normal", 1: "Loose", 2: "Missing", 3: "Rust", 4: "Broken cable"},
        "DBM-Stl": {0: "Failure", 1: "Peeling", 2: "Corrosion"},
        "DBM-Con": {0: "Crack", 1: "Peeling", 2: "Corrosion", 3: "Hole"},
    }

    labeled_imgs = sorted(p for p in NJ4_ROOT.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    txt_dir = NJ4_ROOT / "label" / "txt"

    overall_rows = []
    pc_rows = []
    for subset in ("DBM-Comp", "DBM-Stl", "DBM-Con"):
        cmap = nj4_map[subset]
        id2name = subset_names[subset]
        for model_name in ("yolov12s_base", "dbms_ours"):
            w = R1_ROOT / subset / model_name / "weights" / "best.pt"
            model = YOLO(str(w)).model.to(device)
            model.fuse()
            model.eval().half()
            for conf_thr in (0.15, 0.25):
                tp_tot = fp_tot = fn_tot = gt_tot = 0
                cls_stat = defaultdict(lambda: [0, 0, 0, 0])  # tp, fp, fn, gt
                for ip in labeled_imgs:
                    img = np.array(Image.open(ip).convert("RGB"))
                    ih, iw = img.shape[:2]
                    # Load GT mapped to this subset
                    gt_boxes, gt_cls = [], []
                    tp_path = txt_dir / f"{ip.stem}.txt"
                    if tp_path.exists():
                        for line in tp_path.read_text(encoding="utf-8").splitlines():
                            parts = line.strip().split()
                            if len(parts) < 5:
                                continue
                            c_raw = int(parts[0])
                            if c_raw not in cmap:
                                continue
                            tc, _ = cmap[c_raw]
                            cx, cy, bw, bh = map(float, parts[1:5])
                            x1, y1 = (cx - 0.5 * bw) * iw, (cy - 0.5 * bh) * ih
                            x2, y2 = (cx + 0.5 * bw) * iw, (cy + 0.5 * bh) * ih
                            gt_boxes.append([x1, y1, x2, y2])
                            gt_cls.append(tc)
                    gt_boxes = np.array(gt_boxes, dtype=np.float32).reshape(-1, 4)
                    gt_cls = np.array(gt_cls, dtype=int)

                    pb, pc, pcl = predict_yolo_orig(model, img, conf_thr=conf_thr, device=device)
                    # Evaluate strictly on classes represented in the GT label schema for this image set
                    valid_gt_cls = set(v[0] for v in cmap.values())
                    gt_tot += len(gt_cls)
                    for c in gt_cls:
                        cls_stat[int(c)][3] += 1

                    keep = np.isin(pcl, list(valid_gt_cls))
                    pb, pc, pcl = pb[keep], pc[keep], pcl[keep]
                    order = np.argsort(-pc)
                    pb, pc, pcl = pb[order], pc[order], pcl[order]

                    matched_gt = set()
                    if len(pb) > 0 and len(gt_boxes) > 0:
                        iou = box_iou(torch.from_numpy(gt_boxes), torch.from_numpy(pb.astype(np.float32))).numpy()
                        for j in range(len(pb)):
                            c_pred = int(pcl[j])
                            best_iou, best_gi = 0.0, -1
                            for gi in range(len(gt_boxes)):
                                if gi in matched_gt or int(gt_cls[gi]) != c_pred:
                                    continue
                                if iou[gi, j] > best_iou:
                                    best_iou = iou[gi, j]
                                    best_gi = gi
                            if best_gi >= 0 and best_iou >= 0.50:
                                matched_gt.add(best_gi)
                                tp_tot += 1
                                cls_stat[c_pred][0] += 1
                            else:
                                fp_tot += 1
                                cls_stat[c_pred][1] += 1
                    else:
                        fp_tot += len(pb)
                        for c_pred in pcl:
                            cls_stat[int(c_pred)][1] += 1

                    for gi in range(len(gt_boxes)):
                        if gi not in matched_gt:
                            fn_tot += 1
                            cls_stat[int(gt_cls[gi])][2] += 1

                prec = tp_tot / max(tp_tot + fp_tot, 1)
                rec = tp_tot / max(gt_tot, 1)
                f1 = 2 * prec * rec / max(prec + rec, 1e-8)
                fp_per_img = fp_tot / max(len(labeled_imgs), 1)
                overall_rows.append({
                    "Subset": subset,
                    "Model": model_name,
                    "Conf_Thr": conf_thr,
                    "IoU_Thr": 0.50,
                    "Images": len(labeled_imgs),
                    "GT_Instances": gt_tot,
                    "TP": tp_tot,
                    "FP": fp_tot,
                    "FN": fn_tot,
                    "Precision_pct": round(prec * 100, 2),
                    "Recall_pct": round(rec * 100, 2),
                    "F1_pct": round(f1 * 100, 2),
                    "FP_per_Image": round(fp_per_img, 2),
                })
                log(f"  NJ4 {subset:8s} | {model_name:13s} | conf={conf_thr:.2f} | GT={gt_tot:2d} TP={tp_tot:2d} FP={fp_tot:2d} FN={fn_tot:2d} | P={prec*100:.1f}% R={rec*100:.1f}% F1={f1*100:.1f}% FP/img={fp_per_img:.2f}")
                for c in sorted(valid_gt_cls):
                    tp_c, fp_c, fn_c, gt_c = cls_stat[c]
                    pc_rows.append({
                        "Subset": subset,
                        "Model": model_name,
                        "Conf_Thr": conf_thr,
                        "Class": id2name[c],
                        "GT": gt_c,
                        "TP": tp_c,
                        "FP": fp_c,
                        "FN": fn_c,
                        "Precision_pct": round(tp_c / max(tp_c + fp_c, 1) * 100, 2),
                        "Recall_pct": round(tp_c / max(gt_c, 1) * 100, 2),
                    })
            del model
            torch.cuda.empty_cache()

    write_csv(OUT_DIR / "nj4_field_eval_metrics.csv", overall_rows)
    write_csv(OUT_DIR / "nj4_field_eval_per_class.csv", pc_rows)

    # Pre-annotate the 22 truly new images inside extra_24_unlabeled/
    extra_dir = NJ4_ROOT / "extra_24_unlabeled"
    pre_dir = NJ4_ROOT / "pre_annotations_22"
    pre_dir.mkdir(parents=True, exist_ok=True)
    labeled_names = {p.name for p in labeled_imgs}
    new_imgs = sorted(p for p in extra_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.name not in labeled_names)
    log(f"Generating LabelMe pre-annotations for {len(new_imgs)} new unlabeled NJ4 images -> {pre_dir}")

    models_ours = {}
    for subset in ("DBM-Comp", "DBM-Stl", "DBM-Con"):
        w = R1_ROOT / subset / "dbms_ours" / "weights" / "best.pt"
        m = YOLO(str(w)).model.to(device)
        m.fuse()
        m.eval().half()
        models_ours[subset] = m

    colors = {"DBM-Comp": (0, 200, 0), "DBM-Stl": (0, 140, 255), "DBM-Con": (255, 60, 60)}
    total_shapes = 0
    for ip in new_imgs:
        img = np.array(Image.open(ip).convert("RGB"))
        ih, iw = img.shape[:2]
        vis = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        shapes = []
        for subset in ("DBM-Comp", "DBM-Stl", "DBM-Con"):
            pb, pc, pcl = predict_yolo_orig(models_ours[subset], img, conf_thr=0.25, device=device)
            id2name = subset_names[subset]
            col = colors[subset]
            for box, conf, cid in zip(pb, pc, pcl):
                x1, y1, x2, y2 = [float(v) for v in box]
                lbl = f"{subset}:{id2name[int(cid)]}"
                shapes.append({
                    "label": lbl,
                    "points": [[round(x1, 1), round(y1, 1)], [round(x2, 1), round(y2, 1)]],
                    "group_id": None,
                    "shape_type": "rectangle",
                    "flags": {"score": round(float(conf), 3)},
                })
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), col, 4)
                cv2.putText(vis, f"{id2name[int(cid)]} {conf:.2f}", (int(x1), max(30, int(y1) - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, 3)
        total_shapes += len(shapes)
        lm = {
            "version": "5.4.1",
            "flags": {},
            "shapes": shapes,
            "imagePath": f"../extra_24_unlabeled/{ip.name}",
            "imageData": None,
            "imageHeight": ih,
            "imageWidth": iw,
        }
        (pre_dir / f"{ip.stem}.json").write_text(json.dumps(lm, ensure_ascii=False, indent=2), encoding="utf-8")
        # Save resized preview (max 1600px wide) to keep disk tidy
        scale = min(1.0, 1600.0 / iw)
        prev = cv2.resize(vis, (int(iw * scale), int(ih * scale)))
        cv2.imwrite(str(pre_dir / f"{ip.stem}_preview.jpg"), prev, [cv2.IMWRITE_JPEG_QUALITY, 88])

    for m in models_ours.values():
        del m
    torch.cuda.empty_cache()
    log(f"Pre-annotated {len(new_imgs)} images with {total_shapes} draft boxes saved in {pre_dir}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    run_speed_benchmark(device)
    run_nj4_field_eval(device)
    log("=== Speed Benchmark + NJ4 Field Evaluation Complete ===")


if __name__ == "__main__":
    main()
