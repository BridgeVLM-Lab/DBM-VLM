"""Unified leak-free TEST-split evaluation for ALL 59 DBM-65k v2 checkpoints.

Computes in one consistent pass per checkpoint (640x640, conf=0.001, iou=0.7, max_det=300):
  1. Overall Box P / R / mAP@0.50 / mAP@0.50-95 (+ Mask mAP@0.50 / mAP@0.50-95 for seg)
  2. Per-class P / R / AP@0.50 / AP@0.50-95 + exact test image & instance counts (R2, R3)
  3. Dual small-object AP (COCO-style area-filtered AP, R1 #7, R3):
       - Relative area ratio at 640x640: <1% (<4096 px^2), 1%-5%, >=5%
       - COCO absolute pixels at 640x640: Small (<32^2=1024), Medium (32^2-96^2), Large (>=96^2)
  4. Semantic segmentation topology metrics (DBM-Conseg, DBM-Stlseg, R1 #10):
       - Per-class & macro semantic IoU (mIoU), Dice, and clDice (Shit et al., CVPR 2021)
         using binary morphological skeletonization on 320x320 union class masks
  5. Statistical rigor (R1 #3, R3 #5):
       - 3-seed mean +/- SD & paired t-test (seeds {42, 2026, 2027}) on Stl, Comp, Stlseg, Conseg
       - 1000-iter image-level Paired Bootstrap 95% CI & p-value on DBM-Con (3332 test imgs),
         plus DBM-Comp and DBM-Conseg (seed=42)

Outputs under: D:\\desk\\Under Review\\DBM-ZJ\\0.DBM_V2\\06_paper_assets\\test_eval\\
  - test_eval_all_models.csv
  - test_eval_per_class.csv
  - test_eval_size_buckets.csv
  - test_eval_seg_topology.csv
  - test_eval_3seed_stats.csv
  - test_eval_bootstrap_ci.csv
  - test_eval_summary.json
"""

import argparse
import csv
import datetime
import glob
import json
import math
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
import torch.nn.functional as F
import yaml
from PIL import Image
from scipy import stats as scipy_stats
from skimage.morphology import skeletonize
from torch.utils.data import DataLoader, Dataset
from transformers import (
    DFineForObjectDetection,
    Mask2FormerForUniversalSegmentation,
    RTDetrV2ForObjectDetection,
)
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class, box_iou, mask_iou
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import process_mask, scale_boxes

DS_ROOT = V2_ROOT / "02_datasets_clean"
RUNS_ROOT = V2_ROOT / "05_runs_and_weights"
OUT_DIR = V2_ROOT / "06_paper_assets" / "test_eval"
CACHE_DIR = OUT_DIR / "_cache"
BOOT_DIR = OUT_DIR / "_bootstrap_arrays"

SNAP_DFINE = Path(r"D:\Cache\huggingface\hub\models--ustc-community--dfine-small-coco\snapshots\f79e65b5fbb33ceb9d3ebba042955d7410c608f8")
SNAP_RTDETR = Path(r"D:\Cache\huggingface\hub\models--PekingU--rtdetr_v2_r18vd\snapshots\5650961749fa93567c0d46fc7f43ea4f9e914107")
SNAP_M2F = Path(r"D:\Cache\huggingface\hub\models--facebook--mask2former-swin-tiny-coco-instance\snapshots\22c4a2f15dc88149b8b8d9f4d42c54431fbd66f6")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG"}
SEG_SUBSETS = {"DBM-Conseg", "DBM-Stlseg"}

# Size buckets defined on 640x640 input pixel area (409600 px^2 total)
SIZE_BUCKETS_REL = [
    ("rel_lt1pct", 0.0, 0.01 * 640 * 640),
    ("rel_1to5pct", 0.01 * 640 * 640, 0.05 * 640 * 640),
    ("rel_ge5pct", 0.05 * 640 * 640, float("inf")),
]
SIZE_BUCKETS_COCO = [
    ("coco_small_lt32sq", 0.0, 32.0 * 32.0),
    ("coco_med_32to96sq", 32.0 * 32.0, 96.0 * 96.0),
    ("coco_large_ge96sq", 96.0 * 96.0, float("inf")),
]


def log(msg: str) -> None:
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def load_data_yaml(subset: str) -> tuple[Path, dict[int, str]]:
    cfg = yaml.safe_load((DS_ROOT / subset / "data.yaml").read_text(encoding="utf-8"))
    names = cfg["names"]
    id2label = {int(k): str(v) for k, v in (names.items() if isinstance(names, dict) else enumerate(names))}
    return Path(cfg["path"]), id2label


def list_images(img_dir: Path) -> list[Path]:
    return sorted(p for p in img_dir.iterdir() if p.suffix in IMG_EXTS and p.is_file())


def letterbox_rgb(img: np.ndarray, new_shape: int = 640) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Standard Ultralytics letterbox resize to (new_shape, new_shape) with gray=114 pad."""
    h, w = img.shape[:2]
    r = min(new_shape / h, new_shape / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw, dh = (new_shape - new_unpad[0]) / 2.0, (new_shape - new_unpad[1]) / 2.0
    if (w, h) != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return img, r, (left, top)


class YoloEvalDataset(Dataset):
    """Unified test loader. For YOLO/DBM uses Ultralytics letterbox; for Transformers uses direct 640x640 resize."""

    def __init__(self, root: Path, split: str, is_seg: bool, mode: str = "yolo", imgsz: int = 640):
        self.img_paths = list_images(root / split / "images")
        self.lbl_dir = root / split / "labels"
        self.is_seg = is_seg
        self.mode = mode  # "yolo" | "detr" | "m2f"
        self.imgsz = imgsz

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int):
        ip = self.img_paths[idx]
        img = np.array(Image.open(ip).convert("RGB"))
        orig_h, orig_w = img.shape[:2]
        lbl_path = self.lbl_dir / f"{ip.stem}.txt"

        if self.mode == "yolo":
            img_in, r, (pad_l, pad_t) = letterbox_rgb(img, self.imgsz)
            pix = torch.from_numpy(np.ascontiguousarray(img_in)).permute(2, 0, 1).float() / 255.0
            sx, sy = r * orig_w, r * orig_h
            ox, oy = float(pad_l), float(pad_t)
        else:
            img_in = cv2.resize(img, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
            if self.mode == "m2f":
                img_f = (img_in.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
                pix = torch.from_numpy(img_f).permute(2, 0, 1).contiguous()
            else:
                pix = torch.from_numpy(np.ascontiguousarray(img_in)).permute(2, 0, 1).float() / 255.0
            sx, sy = float(self.imgsz), float(self.imgsz)
            ox, oy = 0.0, 0.0

        cls_list, box_list, mask_list = [], [], []
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if not parts:
                    continue
                c = int(float(parts[0]))
                if self.is_seg and len(parts) >= 7:
                    coords = np.array(list(map(float, parts[1:])), dtype=np.float32)
                    if coords.size % 2 != 0 or coords.size < 6:
                        continue
                    pts = coords.reshape(-1, 2)
                    pts[:, 0] = np.clip(pts[:, 0] * sx + ox, 0.0, self.imgsz)
                    pts[:, 1] = np.clip(pts[:, 1] * sy + oy, 0.0, self.imgsz)
                    poly = pts.astype(np.int32)
                    m = np.zeros((self.imgsz, self.imgsz), dtype=np.uint8)
                    cv2.fillPoly(m, [poly], 1)
                    if m.sum() >= 4:
                        x1, y1 = float(pts[:, 0].min()), float(pts[:, 1].min())
                        x2, y2 = float(pts[:, 0].max()), float(pts[:, 1].max())
                        cls_list.append(c)
                        box_list.append([x1, y1, x2, y2])
                        m160 = cv2.resize(m, (160, 160))
                        mask_list.append(m160)
                elif (not self.is_seg) and len(parts) >= 5:
                    cx, cy, bw, bh = map(float, parts[1:5])
                    if bw <= 1e-4 or bh <= 1e-4:
                        continue
                    x1 = max(0.0, min(float(self.imgsz), (cx - 0.5 * bw) * sx + ox))
                    y1 = max(0.0, min(float(self.imgsz), (cy - 0.5 * bh) * sy + oy))
                    x2 = max(0.0, min(float(self.imgsz), (cx + 0.5 * bw) * sx + ox))
                    y2 = max(0.0, min(float(self.imgsz), (cy + 0.5 * bh) * sy + oy))
                    if (x2 - x1) >= 1.0 and (y2 - y1) >= 1.0:
                        cls_list.append(c)
                        box_list.append([x1, y1, x2, y2])

        target = {
            "img_id": idx,
            "stem": ip.stem,
            "class_labels": torch.tensor(cls_list, dtype=torch.long),
            "boxes": torch.tensor(box_list, dtype=torch.float32).reshape(-1, 4),
            "masks": torch.from_numpy(np.stack(mask_list, axis=0)).bool()
            if mask_list
            else torch.zeros((0, 160, 160), dtype=torch.bool),
        }
        return pix, target


def collate_eval(batch):
    return torch.stack([b[0] for b in batch], dim=0), [b[1] for b in batch]


def match_predictions_np(pred_classes: torch.Tensor, true_classes: torch.Tensor, iou: torch.Tensor, iouv: torch.Tensor) -> np.ndarray:
    correct = np.zeros((pred_classes.shape[0], iouv.shape[0]), dtype=bool)
    if pred_classes.numel() == 0 or true_classes.numel() == 0:
        return correct
    correct_class = true_classes[:, None] == pred_classes[None, :]
    iou_masked = (iou * correct_class).cpu().numpy()
    iouv_np = iouv.cpu().numpy()
    for i, thr in enumerate(iouv_np):
        matches = np.nonzero(iou_masked >= thr)
        matches = np.array(matches).T
        if matches.shape[0]:
            if matches.shape[0] > 1:
                matches = matches[iou_masked[matches[:, 0], matches[:, 1]].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
            correct[matches[:, 1].astype(int), i] = True
    return correct


def morph_skeleton_cv2(mask_u8: np.ndarray, max_iters: int = 40) -> np.ndarray:
    """Exact binary skeletonization via scikit-image for clDice topology evaluation."""
    if mask_u8.sum() == 0:
        return mask_u8
    return skeletonize(mask_u8 > 0).astype(np.uint8)


def compute_area_filtered_ap(
    per_img_records: list[dict],
    lo: float,
    hi: float,
    iouv_np: np.ndarray,
) -> dict:
    """COCO-style area-bucketed AP: keeps GT in [lo, hi) and predictions that either matched a bucket GT
    (at IoU=0.50) OR are unmatched with prediction area in [lo, hi). Ignores predictions matched to out-of-bucket GTs.
    """
    tp_list, conf_list, pcls_list, tcls_list = [], [], [], []
    n_gt_total = 0
    for rec in per_img_records:
        t_cls = rec["t_cls"]
        t_area = rec["t_area"]
        p_cls = rec["p_cls"]
        p_conf = rec["p_conf"]
        p_area = rec["p_area"]
        tp = rec["tp_b"]
        matched_gt_idx = rec["matched_gt_idx50"]  # -1 if unmatched pred, else GT index matched at IoU>=0.50

        gt_in = (t_area >= lo) & (t_area < hi)
        if gt_in.any():
            tcls_list.append(t_cls[gt_in])
            n_gt_total += int(gt_in.sum())

        if p_cls.size == 0:
            continue
        keep_p = np.zeros(p_cls.size, dtype=bool)
        for j in range(p_cls.size):
            mg = matched_gt_idx[j]
            if mg >= 0:
                if gt_in[mg]:
                    keep_p[j] = True
            else:
                if lo <= p_area[j] < hi:
                    keep_p[j] = True
        if keep_p.any():
            tp_list.append(tp[keep_p])
            conf_list.append(p_conf[keep_p])
            pcls_list.append(p_cls[keep_p])

    if n_gt_total == 0 or not tp_list:
        return {"gt_count": n_gt_total, "AP50": 0.0, "AP50_95": 0.0}
    tp_all = np.concatenate(tp_list, axis=0)
    conf_all = np.concatenate(conf_list, axis=0)
    pcls_all = np.concatenate(pcls_list, axis=0)
    tcls_all = np.concatenate(tcls_list, axis=0)
    _, _, _, _, _, ap, *_ = ap_per_class(tp_all, conf_all, pcls_all, tcls_all, plot=False)
    return {
        "gt_count": n_gt_total,
        "AP50": round(float(ap[:, 0].mean()) * 100.0, 2),
        "AP50_95": round(float(ap.mean()) * 100.0, 2),
    }


def compute_matched_gt50(p_cls: torch.Tensor, t_cls: torch.Tensor, iou: torch.Tensor) -> np.ndarray:
    """Returns array of shape (len(p_cls),) with matched GT index at IoU>=0.50 or -1."""
    out = np.full(p_cls.shape[0], -1, dtype=np.int32)
    if p_cls.numel() == 0 or t_cls.numel() == 0:
        return out
    iou_masked = (iou * (t_cls[:, None] == p_cls[None, :])).cpu().numpy()
    matches = np.nonzero(iou_masked >= 0.5)
    matches = np.array(matches).T
    if matches.shape[0]:
        if matches.shape[0] > 1:
            matches = matches[iou_masked[matches[:, 0], matches[:, 1]].argsort()[::-1]]
            matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
            matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
        out[matches[:, 1].astype(int)] = matches[:, 0].astype(int)
    return out


def discover_checkpoints() -> list[dict]:
    """Collects all 59 valid unique checkpoints (excluding broken abl_fapn v1)."""
    seen = {}
    for p in sorted(glob.glob(str(RUNS_ROOT / "**" / "*summary*.csv"), recursive=True)):
        with open(p, "r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                w = r.get("Best_Weights", "").strip()
                subset = r.get("Subset", "").strip()
                model = r.get("Model", "").strip()
                seed = r.get("Seed", "42").strip() or "42"
                params_m = r.get("Params_M", "").strip()
                gflops = r.get("GFLOPs", "").strip()
                if not w or not os.path.exists(w):
                    continue
                if model == "abl_fapn" or "\\abl_fapn\\" in w or "/abl_fapn/" in w:
                    continue
                key = (subset, model, seed)
                if key not in seen:
                    arch_kind = (
                        "dfine_s" if model == "dfine_s"
                        else "rtdetrv2_r18vd" if model == "rtdetrv2_r18vd"
                        else "mask2former_swin_t" if model == "mask2former_swin_t"
                        else "yolo"
                    )
                    seen[key] = {
                        "job_key": f"{subset}__{model}__s{seed}",
                        "subset": subset,
                        "model": model,
                        "seed": int(seed),
                        "arch_kind": arch_kind,
                        "weights": w,
                        "params_m": params_m,
                        "gflops": gflops,
                        "is_seg": subset in SEG_SUBSETS,
                    }
    return sorted(seen.values(), key=lambda x: (x["subset"], x["model"], x["seed"]))


def build_transformer_model(arch: str, ckpt_path: str, nc: int, id2label: dict[int, str], device):
    label2id = {v: k for k, v in id2label.items()}
    if arch == "dfine_s":
        model = DFineForObjectDetection.from_pretrained(
            str(SNAP_DFINE), num_labels=nc, id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True
        )
    elif arch == "rtdetrv2_r18vd":
        model = RTDetrV2ForObjectDetection.from_pretrained(
            str(SNAP_RTDETR), num_labels=nc, id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True
        )
    else:
        model = Mask2FormerForUniversalSegmentation.from_pretrained(
            str(SNAP_M2F), num_labels=nc, id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True
        )
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ck["model_state"] if "model_state" in ck else ck
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


def masks_to_xyxy(masks: torch.Tensor) -> torch.Tensor:
    n = masks.shape[0]
    boxes = torch.zeros((n, 4), dtype=torch.float32, device=masks.device)
    for i in range(n):
        ys, xs = torch.where(masks[i] > 0)
        if xs.numel() > 0:
            boxes[i, 0] = xs.min()
            boxes[i, 1] = ys.min()
            boxes[i, 2] = xs.max() + 1.0
            boxes[i, 3] = ys.max() + 1.0
    return boxes


@torch.no_grad()
def evaluate_single_checkpoint(entry: dict, device, save_boot_arrays: bool = False) -> dict:
    subset = entry["subset"]
    is_seg = entry["is_seg"]
    arch_kind = entry["arch_kind"]
    ds_root, id2label = load_data_yaml(subset)
    nc = len(id2label)
    iouv = torch.linspace(0.5, 0.95, 10, device=device)
    iouv_np = iouv.cpu().numpy()

    loader_mode = "yolo" if arch_kind == "yolo" else ("m2f" if arch_kind == "mask2former_swin_t" else "detr")
    bs = 16 if subset != "DBM-Con" else 16
    if arch_kind == "mask2former_swin_t":
        bs = 8
    ds = YoloEvalDataset(ds_root, "test", is_seg=is_seg, mode=loader_mode, imgsz=640)
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_eval)

    # Load model
    is_end2end = False
    if arch_kind == "yolo":
        model = YOLO(entry["weights"]).model.to(device)
        model.fuse()
        model.eval().half()
        is_end2end = bool(getattr(model, "end2end", False) or (hasattr(model, "model") and getattr(model.model[-1], "end2end", False)))
    else:
        model = build_transformer_model(arch_kind, entry["weights"], nc, id2label, device)

    tp_b_all, tp_m_all, conf_all, pcls_all, tcls_all = [], [], [], [], []
    per_img_records = []
    boot_records = []  # lightweight list for bootstrap
    cls_img_seen = defaultdict(int)
    cls_inst_count = defaultdict(int)

    # Semantic topology accumulators (320x320 binary union masks per class, conf>=0.25)
    topo_size = 320
    sem_inter = np.zeros(nc, dtype=np.float64)
    sem_union = np.zeros(nc, dtype=np.float64)
    sem_pred_sum = np.zeros(nc, dtype=np.float64)
    sem_gt_sum = np.zeros(nc, dtype=np.float64)
    tprec_list = [[] for _ in range(nc)]
    tsens_list = [[] for _ in range(nc)]

    eval_size = 160  # matches YOLO proto mask resolution for Mask mAP parity

    for pix, targets in loader:
        pix = pix.to(device, non_blocking=True)
        if arch_kind == "yolo":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(pix.half())
            if is_seg:
                preds_raw, protos = out[0], out[1]
                if isinstance(protos, (list, tuple)):
                    protos = protos[-1]
                if isinstance(protos, dict):
                    protos = protos["proto"]
                det_out = non_max_suppression(preds_raw, conf_thres=0.001, iou_thres=0.7, nc=nc, multi_label=True, max_det=300, end2end=is_end2end)
            else:
                preds_raw = out[0] if isinstance(out, (list, tuple)) else out
                det_out = non_max_suppression(preds_raw, conf_thres=0.001, iou_thres=0.7, nc=0, multi_label=True, max_det=300, end2end=is_end2end)
                protos = None
        elif arch_kind in ("dfine_s", "rtdetrv2_r18vd"):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(pixel_values=pix)
            logits = outputs.logits.float().sigmoid()
            pboxes_norm = outputs.pred_boxes.float()
        else:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(pixel_values=pix)
            cls_logits = outputs.class_queries_logits.float()
            mask_logits = outputs.masks_queries_logits.float()
            q_probs = F.softmax(cls_logits, dim=-1)[..., :nc]
            q_scores_all, q_labels_all = q_probs.max(dim=-1)

        for bi, tgt in enumerate(targets):
            t_cls = tgt["class_labels"].to(device)
            t_box = tgt["boxes"].to(device)
            t_masks_full = tgt["masks"].to(device) if is_seg else None

            if t_cls.numel() > 0:
                t_cls_np = t_cls.cpu().numpy()
                tcls_all.append(t_cls_np)
                for c in np.unique(t_cls_np):
                    cls_img_seen[int(c)] += 1
                for c in t_cls_np:
                    cls_inst_count[int(c)] += 1
                t_area_np = ((t_box[:, 2] - t_box[:, 0]) * (t_box[:, 3] - t_box[:, 1])).cpu().numpy()
            else:
                t_cls_np = np.zeros((0,), dtype=np.int64)
                t_area_np = np.zeros((0,), dtype=np.float32)

            if is_seg:
                if t_cls.numel() > 0:
                    t_masks_eval = t_masks_full
                    t_masks_topo = F.interpolate(t_masks_full.float().unsqueeze(1), size=(topo_size, topo_size), mode="nearest").squeeze(1) > 0.5
                else:
                    t_masks_eval = torch.zeros((0, eval_size, eval_size), dtype=torch.bool, device=device)
                    t_masks_topo = torch.zeros((0, topo_size, topo_size), dtype=torch.bool, device=device)

            # Extract predictions (p_box in 640x640, p_conf, p_cls, optional p_masks_eval/p_masks_topo)
            p_masks_eval = None
            p_masks_topo = None
            if arch_kind == "yolo":
                pred = det_out[bi]
                if pred.shape[0] == 0:
                    p_box = torch.zeros((0, 4), device=device)
                    p_conf = torch.zeros((0,), device=device)
                    p_cls = torch.zeros((0,), dtype=torch.long, device=device)
                else:
                    p_box = pred[:, :4].float().clamp(0, 640)
                    p_conf = pred[:, 4].float()
                    p_cls = pred[:, 5].long()
                    if is_seg and pred.shape[1] > 6:
                        coeffs = pred[:, 6:].float()
                        proto = protos[bi].float()
                        # Generate masks at eval_size (160x160 = proto size) and upsample top-conf for topology
                        m_eval = process_mask(proto, coeffs, p_box, (640, 640), upsample=False)
                        if m_eval.shape[-2:] != (eval_size, eval_size):
                            m_eval = F.interpolate(m_eval.float().unsqueeze(1), size=(eval_size, eval_size), mode="nearest").squeeze(1)
                        p_masks_eval = m_eval > 0.5
                        # Semantic topology uses conf>=0.25 predictions only
                        hi_idx = torch.where(p_conf >= 0.25)[0]
                        if hi_idx.numel() > 0:
                            p_masks_topo = F.interpolate(
                                p_masks_eval[hi_idx].float().unsqueeze(1), size=(topo_size, topo_size), mode="nearest"
                            ).squeeze(1) > 0.5
                            p_cls_topo = p_cls[hi_idx].cpu().numpy()
                        else:
                            p_masks_topo = None
            elif arch_kind in ("dfine_s", "rtdetrv2_r18vd"):
                scores_flat = logits[bi].reshape(-1)
                k = min(300, scores_flat.numel())
                top_s, top_i = torch.topk(scores_flat, k)
                keep = top_s >= 0.001
                top_s = top_s[keep]
                top_i = top_i[keep]
                q_i = top_i // nc
                p_cls = top_i % nc
                cx, cy, bw, bh = pboxes_norm[bi][q_i].unbind(-1)
                p_box = (torch.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], dim=-1) * 640.0).clamp(0, 640)
                p_conf = top_s
            else:
                # Mask2Former
                keep = q_scores_all[bi] >= 0.05
                scores = q_scores_all[bi][keep]
                p_cls = q_labels_all[bi][keep]
                if scores.numel() == 0:
                    p_box = torch.zeros((0, 4), device=device)
                    p_conf = torch.zeros((0,), device=device)
                    p_cls = torch.zeros((0,), dtype=torch.long, device=device)
                    p_masks_eval = torch.zeros((0, eval_size, eval_size), dtype=torch.bool, device=device)
                else:
                    order = torch.argsort(scores, descending=True)[:100]
                    scores = scores[order]
                    p_cls = p_cls[order]
                    m_up = F.interpolate(
                        mask_logits[bi][keep][order].unsqueeze(1), size=(eval_size, eval_size), mode="bilinear", align_corners=False
                    ).squeeze(1)
                    m_prob = m_up.sigmoid()
                    p_masks = m_prob > 0.5
                    mask_area = p_masks.float().sum((1, 2))
                    valid = mask_area >= 1.0
                    if valid.sum() == 0:
                        p_box = torch.zeros((0, 4), device=device)
                        p_conf = torch.zeros((0,), device=device)
                        p_cls = torch.zeros((0,), dtype=torch.long, device=device)
                        p_masks_eval = torch.zeros((0, eval_size, eval_size), dtype=torch.bool, device=device)
                    else:
                        p_masks_eval = p_masks[valid]
                        m_prob_v = m_prob[valid]
                        p_conf = scores[valid] * ((m_prob_v * p_masks_eval.float()).sum((1, 2)) / mask_area[valid].clamp(min=1.0))
                        p_cls = p_cls[valid]
                        p_box = masks_to_xyxy(p_masks_eval) * (640.0 / eval_size)
                        hi_idx = torch.where(p_conf >= 0.25)[0]
                        if hi_idx.numel() > 0:
                            p_masks_topo = F.interpolate(
                                p_masks_eval[hi_idx].float().unsqueeze(1), size=(topo_size, topo_size), mode="nearest"
                            ).squeeze(1) > 0.5
                            p_cls_topo = p_cls[hi_idx].cpu().numpy()

            # Compute box & mask TP matrices
            p_area_np = ((p_box[:, 2] - p_box[:, 0]) * (p_box[:, 3] - p_box[:, 1])).cpu().numpy() if p_cls.numel() > 0 else np.zeros((0,), dtype=np.float32)
            p_cls_np = p_cls.cpu().numpy()
            p_conf_np = p_conf.cpu().numpy()

            if p_cls.numel() > 0:
                if t_cls.numel() > 0:
                    iou_b = box_iou(t_box, p_box)
                    tp_b = match_predictions_np(p_cls, t_cls, iou_b, iouv)
                    mg50 = compute_matched_gt50(p_cls, t_cls, iou_b)
                    if is_seg and p_masks_eval is not None and p_masks_eval.shape[0] > 0:
                        iou_m = mask_iou(t_masks_eval.float().flatten(1), p_masks_eval.float().flatten(1))
                        tp_m = match_predictions_np(p_cls, t_cls, iou_m, iouv)
                    else:
                        tp_m = np.zeros((p_cls.shape[0], iouv.shape[0]), dtype=bool)
                else:
                    tp_b = np.zeros((p_cls.shape[0], iouv.shape[0]), dtype=bool)
                    tp_m = np.zeros((p_cls.shape[0], iouv.shape[0]), dtype=bool)
                    mg50 = np.full(p_cls.shape[0], -1, dtype=np.int32)

                tp_b_all.append(tp_b)
                conf_all.append(p_conf_np)
                pcls_all.append(p_cls_np)
                if is_seg:
                    tp_m_all.append(tp_m)
            else:
                tp_b = np.zeros((0, iouv.shape[0]), dtype=bool)
                tp_m = np.zeros((0, iouv.shape[0]), dtype=bool)
                mg50 = np.zeros((0,), dtype=np.int32)

            per_img_records.append({
                "t_cls": t_cls_np,
                "t_area": t_area_np,
                "p_cls": p_cls_np,
                "p_conf": p_conf_np,
                "p_area": p_area_np,
                "tp_b": tp_b,
                "matched_gt_idx50": mg50,
            })

            if save_boot_arrays:
                boot_records.append({
                    "t_cls": t_cls_np.astype(np.int16),
                    "p_cls": p_cls_np.astype(np.int16),
                    "p_conf": p_conf_np.astype(np.float32),
                    "tp_b": tp_b,
                    "tp_m": tp_m if is_seg else None,
                })

            # Semantic IoU / Dice / clDice accumulation (per-class union mask per image)
            if is_seg:
                t_topo_np = t_masks_topo.cpu().numpy() if t_cls.numel() > 0 else np.zeros((0, topo_size, topo_size), dtype=bool)
                p_topo_np = p_masks_topo.cpu().numpy() if p_masks_topo is not None else np.zeros((0, topo_size, topo_size), dtype=bool)
                for c in range(nc):
                    gt_c = t_topo_np[t_cls_np == c].any(axis=0) if (t_cls_np == c).any() else None
                    pr_c = p_topo_np[p_cls_topo == c].any(axis=0) if (p_masks_topo is not None and (p_cls_topo == c).any()) else None
                    if gt_c is None and pr_c is None:
                        continue
                    g = gt_c.astype(np.uint8) if gt_c is not None else np.zeros((topo_size, topo_size), dtype=np.uint8)
                    p = pr_c.astype(np.uint8) if pr_c is not None else np.zeros((topo_size, topo_size), dtype=np.uint8)
                    inter = float((g & p).sum())
                    union = float((g | p).sum())
                    gs = float(g.sum())
                    ps = float(p.sum())
                    sem_inter[c] += inter
                    sem_union[c] += union
                    sem_gt_sum[c] += gs
                    sem_pred_sum[c] += ps
                    if gs > 0 and ps > 0:
                        sk_g = morph_skeleton_cv2(g)
                        sk_p = morph_skeleton_cv2(p)
                        tprec = float((sk_p & g).sum()) / max(float(sk_p.sum()), 1.0)
                        tsens = float((sk_g & p).sum()) / max(float(sk_g.sum()), 1.0)
                        tprec_list[c].append(tprec)
                        tsens_list[c].append(tsens)
                    elif gs > 0:
                        tprec_list[c].append(0.0)
                        tsens_list[c].append(0.0)

    # Aggregate standard AP
    tcls_np = np.concatenate(tcls_all, axis=0)
    conf_np = np.concatenate(conf_all, axis=0) if conf_all else np.zeros((0,))
    pcls_np = np.concatenate(pcls_all, axis=0) if pcls_all else np.zeros((0,), dtype=np.int64)
    tpb_np = np.concatenate(tp_b_all, axis=0) if tp_b_all else np.zeros((0, 10), dtype=bool)
    _, _, pb, rb, _, apb, unique_cls_b, *_ = ap_per_class(tpb_np, conf_np, pcls_np, tcls_np, plot=False)

    res = {
        "job_key": entry["job_key"],
        "subset": subset,
        "model": entry["model"],
        "seed": entry["seed"],
        "arch_kind": arch_kind,
        "params_m": entry["params_m"],
        "gflops": entry["gflops"],
        "test_images": len(ds),
        "test_instances": int(tcls_np.size),
        "Box_P": round(float(pb.mean()) * 100.0, 2),
        "Box_R": round(float(rb.mean()) * 100.0, 2),
        "Box_mAP50": round(float(apb[:, 0].mean()) * 100.0, 2),
        "Box_mAP50_95": round(float(apb.mean()) * 100.0, 2),
        "Mask_P": "",
        "Mask_R": "",
        "Mask_mAP50": "",
        "Mask_mAP50_95": "",
        "mIoU": "",
        "mDice": "",
        "mclDice": "",
        "weights": entry["weights"],
    }

    per_class = []
    apm = None
    pm = rm = None
    if is_seg and tp_m_all:
        tpm_np = np.concatenate(tp_m_all, axis=0)
        _, _, pm, rm, _, apm, unique_cls_m, *_ = ap_per_class(tpm_np, conf_np, pcls_np, tcls_np, plot=False)
        res["Mask_P"] = round(float(pm.mean()) * 100.0, 2)
        res["Mask_R"] = round(float(rm.mean()) * 100.0, 2)
        res["Mask_mAP50"] = round(float(apm[:, 0].mean()) * 100.0, 2)
        res["Mask_mAP50_95"] = round(float(apm.mean()) * 100.0, 2)

    for idx_c, cid in enumerate(unique_cls_b):
        cid = int(cid)
        row = {
            "job_key": entry["job_key"],
            "subset": subset,
            "model": entry["model"],
            "seed": entry["seed"],
            "class_id": cid,
            "class_name": id2label.get(cid, str(cid)),
            "test_images_with_cls": cls_img_seen.get(cid, 0),
            "test_instances": cls_inst_count.get(cid, 0),
            "Box_P": round(float(pb[idx_c]) * 100.0, 2),
            "Box_R": round(float(rb[idx_c]) * 100.0, 2),
            "Box_AP50": round(float(apb[idx_c, 0]) * 100.0, 2),
            "Box_AP50_95": round(float(apb[idx_c].mean()) * 100.0, 2),
            "Mask_AP50": round(float(apm[idx_c, 0]) * 100.0, 2) if apm is not None else "",
            "Mask_AP50_95": round(float(apm[idx_c].mean()) * 100.0, 2) if apm is not None else "",
        }
        per_class.append(row)

    # Size-bucketed AP
    size_buckets = []
    for scheme, bdefs in [("relative_640", SIZE_BUCKETS_REL), ("coco_abs_640", SIZE_BUCKETS_COCO)]:
        for bname, lo, hi in bdefs:
            sr = compute_area_filtered_ap(per_img_records, lo, hi, iouv_np)
            size_buckets.append({
                "job_key": entry["job_key"],
                "subset": subset,
                "model": entry["model"],
                "seed": entry["seed"],
                "scheme": scheme,
                "bucket": bname,
                "gt_count": sr["gt_count"],
                "Box_AP50": sr["AP50"],
                "Box_AP50_95": sr["AP50_95"],
            })

    # Semantic topology metrics
    seg_topo = []
    if is_seg:
        ious, dices, cldices = [], [], []
        for c in range(nc):
            iou_c = sem_inter[c] / max(sem_union[c], 1.0)
            dice_c = 2.0 * sem_inter[c] / max(sem_gt_sum[c] + sem_pred_sum[c], 1.0)
            tp_mean = float(np.mean(tprec_list[c])) if tprec_list[c] else 0.0
            ts_mean = float(np.mean(tsens_list[c])) if tsens_list[c] else 0.0
            cldice_c = (2.0 * tp_mean * ts_mean) / max(tp_mean + ts_mean, 1e-8)
            ious.append(iou_c * 100.0)
            dices.append(dice_c * 100.0)
            cldices.append(cldice_c * 100.0)
            seg_topo.append({
                "job_key": entry["job_key"],
                "subset": subset,
                "model": entry["model"],
                "seed": entry["seed"],
                "class_id": c,
                "class_name": id2label.get(c, str(c)),
                "IoU": round(iou_c * 100.0, 2),
                "Dice": round(dice_c * 100.0, 2),
                "Tprec": round(tp_mean * 100.0, 2),
                "Tsens": round(ts_mean * 100.0, 2),
                "clDice": round(cldice_c * 100.0, 2),
            })
        res["mIoU"] = round(float(np.mean(ious)), 2)
        res["mDice"] = round(float(np.mean(dices)), 2)
        res["mclDice"] = round(float(np.mean(cldices)), 2)

    if save_boot_arrays:
        BOOT_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(boot_records, BOOT_DIR / f"{entry['job_key']}.pt")

    del model
    torch.cuda.empty_cache()

    return {
        "overall": res,
        "per_class": per_class,
        "size_buckets": size_buckets,
        "seg_topo": seg_topo,
    }


def paired_bootstrap_map(path_base: Path, path_ours: Path, is_seg: bool = False, n_boot: int = 1000, seed: int = 42) -> list[dict]:
    """1000-iter image-level Paired Bootstrap CI & two-sided p-value."""
    rng = np.random.default_rng(seed)
    rec_a = torch.load(path_base, map_location="cpu", weights_only=False)
    rec_b = torch.load(path_ours, map_location="cpu", weights_only=False)
    n_img = len(rec_a)
    assert n_img == len(rec_b), f"Mismatch n_img: {n_img} vs {len(rec_b)}"

    def eval_sample(recs, idxs, use_mask=False):
        tcls, pcls, conf, tp = [], [], [], []
        for i in idxs:
            r = recs[i]
            if r["t_cls"].size > 0:
                tcls.append(r["t_cls"])
            if r["p_cls"].size > 0:
                pcls.append(r["p_cls"])
                conf.append(r["p_conf"])
                tp.append(r["tp_m"] if use_mask else r["tp_b"])
        if not tcls or not tp:
            return 0.0, 0.0
        _, _, _, _, _, ap, *_ = ap_per_class(
            np.concatenate(tp, 0), np.concatenate(conf, 0), np.concatenate(pcls, 0), np.concatenate(tcls, 0), plot=False
        )
        return float(ap[:, 0].mean()) * 100.0, float(ap.mean()) * 100.0

    # For speed on DBM-Con (3332 imgs), precompute per-image index slices on concatenated arrays
    def fast_boot(recs, boot_indices, use_mask=False):
        # Vectorized image-weighted bootstrap via fast sorted-array binning per iteration is much faster
        vals50, vals95 = [], []
        # Build flat arrays + image ids
        t_lens = [r["t_cls"].size for r in recs]
        p_lens = [r["p_cls"].size for r in recs]
        t_cls_flat = np.concatenate([r["t_cls"] for r in recs if r["t_cls"].size > 0])
        p_cls_flat = np.concatenate([r["p_cls"] for r in recs if r["p_cls"].size > 0])
        conf_flat = np.concatenate([r["p_conf"] for r in recs if r["p_cls"].size > 0])
        tp_flat = np.concatenate([(r["tp_m"] if use_mask else r["tp_b"]) for r in recs if r["p_cls"].size > 0])
        t_img_flat = np.repeat(np.arange(n_img, dtype=np.int32), t_lens)
        p_img_flat = np.repeat(np.arange(n_img, dtype=np.int32), p_lens)
        # Sort predictions ONCE by descending confidence!
        order = np.argsort(-conf_flat)
        p_cls_s = p_cls_flat[order]
        tp_s = tp_flat[order]
        p_img_s = p_img_flat[order]
        uniq_classes = np.unique(t_cls_flat)
        # Pre-filter indices per class
        cls_p_idx = {c: np.where(p_cls_s == c)[0] for c in uniq_classes}
        cls_t_img = {c: t_img_flat[t_cls_flat == c] for c in uniq_classes}
        # Point estimate
        pt50, pt95 = eval_sample(recs, np.arange(n_img), use_mask=use_mask)

        # Exact weighted-AP calculation (equivalent to duplicating resampled images with multiplicity w[i])!
        for b in range(boot_indices.shape[0]):
            w_img = np.bincount(boot_indices[b], minlength=n_img).astype(np.float64)
            ap50_c, ap95_c = [], []
            for c in uniq_classes:
                n_gt = float(w_img[cls_t_img[c]].sum())
                if n_gt <= 0:
                    continue
                idx = cls_p_idx[c]
                wp = w_img[p_img_s[idx]]
                nz = wp > 0
                if not nz.any():
                    ap50_c.append(0.0)
                    ap95_c.append(0.0)
                    continue
                wp = wp[nz]
                tpc = tp_s[idx[nz]]  # (M, 10)
                tpc_cum = np.cumsum(tpc * wp[:, None], axis=0)
                fpc_cum = np.cumsum((1.0 - tpc) * wp[:, None], axis=0)
                rec = tpc_cum / n_gt
                prec = tpc_cum / np.maximum(tpc_cum + fpc_cum, 1e-12)
                # 101-point COCO/Ultralytics AP interpolation
                x = np.linspace(0, 1, 101)
                aps = []
                for k in range(10):
                    mrec = np.concatenate(([0.0], rec[:, k], [1.0]))
                    mpre = np.concatenate(([1.0], prec[:, k], [0.0]))
                    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
                    aps.append(float(np.trapezoid(np.interp(x, mrec, mpre), x)))
                ap50_c.append(aps[0] * 100.0)
                ap95_c.append(float(np.mean(aps)) * 100.0)
            vals50.append(float(np.mean(ap50_c)))
            vals95.append(float(np.mean(ap95_c)))
        return pt50, pt95, np.array(vals50), np.array(vals95)

    boot_idx = rng.integers(0, n_img, size=(n_boot, n_img), dtype=np.int32)
    out = []
    for use_mask, label in ([(False, "Box"), (True, "Mask")] if is_seg else [(False, "Box")]):
        pt50_a, pt95_a, v50_a, v95_a = fast_boot(rec_a, boot_idx, use_mask=use_mask)
        pt50_b, pt95_b, v50_b, v95_b = fast_boot(rec_b, boot_idx, use_mask=use_mask)
        for metric, pta, ptb, va, vb in [
            (f"{label}_mAP50", pt50_a, pt50_b, v50_a, v50_b),
            (f"{label}_mAP50_95", pt95_a, pt95_b, v95_a, v95_b),
        ]:
            diff = vb - va
            ci_lo, ci_hi = np.percentile(diff, [2.5, 97.5])
            p_two = 2.0 * min(float(np.mean(diff <= 0.0)), float(np.mean(diff >= 0.0)))
            p_two = min(1.0, max(p_two, 1.0 / (n_boot + 1)))
            out.append({
                "metric": metric,
                "n_test_images": n_img,
                "n_boot": n_boot,
                "base_point": round(pta, 2),
                "ours_point": round(ptb, 2),
                "diff_ours_minus_base": round(ptb - pta, 2),
                "ci95_lo": round(float(ci_lo), 2),
                "ci95_hi": round(float(ci_hi), 2),
                "p_value_two_sided": round(p_two, 4),
            })
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    p.add_argument("--filter", type=str, default="", help="Optional substring filter on job_key")
    args = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    entries = discover_checkpoints()
    if args.filter:
        entries = [e for e in entries if args.filter in e["job_key"]]
    log(f"=== Unified TEST-split Eval Start | {len(entries)} checkpoints | GPU={torch.cuda.get_device_name(0)} ===")

    boot_targets = {
        "DBM-Con__yolov12s_base__s42",
        "DBM-Con__dbms_ours__s42",
        "DBM-Comp__yolov12s_base__s42",
        "DBM-Comp__dbms_ours__s42",
        "DBM-Conseg__yolov12s_base__s42",
        "DBM-Conseg__dbms_ours__s42",
    }

    t0 = time.time()
    all_overall, all_pc, all_sb, all_topo = [], [], [], []
    for idx, e in enumerate(entries, 1):
        cpath = CACHE_DIR / f"{e['job_key']}.json"
        bpath = BOOT_DIR / f"{e['job_key']}.pt"
        need_boot = (e["job_key"] in boot_targets) and (not bpath.exists())
        if cpath.exists() and (not args.force) and (not need_boot):
            data = json.loads(cpath.read_text(encoding="utf-8"))
            log(f"[{idx:02d}/{len(entries)}] [CACHE] {e['job_key']} | Box={data['overall']['Box_mAP50']}/{data['overall']['Box_mAP50_95']}")
        else:
            ts = time.time()
            data = evaluate_single_checkpoint(e, device, save_boot_arrays=(e["job_key"] in boot_targets))
            cpath.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            ov = data["overall"]
            extra = f" | Mask={ov['Mask_mAP50']}/{ov['Mask_mAP50_95']} mIoU={ov['mIoU']} clDice={ov['mclDice']}" if e["is_seg"] else ""
            log(f"[{idx:02d}/{len(entries)}] [DONE ] {e['job_key']} | Box={ov['Box_mAP50']}/{ov['Box_mAP50_95']}{extra} | {time.time()-ts:.1f}s")
        all_overall.append(data["overall"])
        all_pc.extend(data["per_class"])
        all_sb.extend(data["size_buckets"])
        all_topo.extend(data["seg_topo"])

    write_csv(OUT_DIR / "test_eval_all_models.csv", all_overall)
    write_csv(OUT_DIR / "test_eval_per_class.csv", all_pc)
    write_csv(OUT_DIR / "test_eval_size_buckets.csv", all_sb)
    write_csv(OUT_DIR / "test_eval_seg_topology.csv", all_topo)

    # 3-seed paired t-tests
    by_sm = defaultdict(dict)
    for r in all_overall:
        if r["model"] in ("yolov12s_base", "dbms_ours") and r["seed"] in (42, 2026, 2027):
            by_sm[(r["subset"], r["model"])][r["seed"]] = r
    t_rows = []
    for subset in ["DBM-Stl", "DBM-Comp", "DBM-Stlseg", "DBM-Conseg"]:
        metrics = ["Box_mAP50", "Box_mAP50_95"] + (["Mask_mAP50", "Mask_mAP50_95", "mIoU", "mclDice"] if subset in SEG_SUBSETS else [])
        for m in metrics:
            a = [float(by_sm[(subset, "yolov12s_base")][s][m]) for s in (42, 2026, 2027) if s in by_sm[(subset, "yolov12s_base")]]
            b = [float(by_sm[(subset, "dbms_ours")][s][m]) for s in (42, 2026, 2027) if s in by_sm[(subset, "dbms_ours")]]
            if len(a) == 3 and len(b) == 3:
                t_stat, p_val = scipy_stats.ttest_rel(b, a)
                t_rows.append({
                    "subset": subset,
                    "metric": m,
                    "base_seeds": str([round(x, 2) for x in a]),
                    "ours_seeds": str([round(x, 2) for x in b]),
                    "base_mean": round(float(np.mean(a)), 2),
                    "base_sd": round(float(np.std(a, ddof=1)), 2),
                    "ours_mean": round(float(np.mean(b)), 2),
                    "ours_sd": round(float(np.std(b, ddof=1)), 2),
                    "diff_mean": round(float(np.mean(b) - np.mean(a)), 2),
                    "t_stat": round(float(t_stat), 3) if np.isfinite(t_stat) else "",
                    "p_value_paired_t": round(float(p_val), 4) if np.isfinite(p_val) else "",
                })
    write_csv(OUT_DIR / "test_eval_3seed_stats.csv", t_rows)

    # 1000-iter Paired Bootstrap CI
    boot_rows = []
    for subset, is_seg in [("DBM-Con", False), ("DBM-Comp", False), ("DBM-Conseg", True)]:
        pa = BOOT_DIR / f"{subset}__yolov12s_base__s42.pt"
        pb = BOOT_DIR / f"{subset}__dbms_ours__s42.pt"
        if pa.exists() and pb.exists():
            log(f"Running 1000-iter Paired Bootstrap for {subset} ...")
            res_b = paired_bootstrap_map(pa, pb, is_seg=is_seg, n_boot=1000, seed=42)
            for row in res_b:
                row["subset"] = subset
            boot_rows.extend(res_b)
    if boot_rows:
        cols = ["subset"] + [k for k in boot_rows[0].keys() if k != "subset"]
        boot_rows = [{k: r[k] for k in cols} for r in boot_rows]
        write_csv(OUT_DIR / "test_eval_bootstrap_ci.csv", boot_rows)

    summary = {
        "generated_at": datetime.datetime.now().isoformat(),
        "total_checkpoints": len(all_overall),
        "elapsed_sec": round(time.time() - t0, 1),
        "n_3seed_tests": len(t_rows),
        "n_bootstrap_tests": len(boot_rows),
    }
    (OUT_DIR / "test_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"=== ALL TEST EVAL DONE in {time.time()-t0:.1f}s -> {OUT_DIR} ===")


if __name__ == "__main__":
    main()
