"""Stage-2C Part 2 Queue: Non-YOLO Cross-Architecture Baselines (seed=42, 640x640, BF16 AMP).

Uses local HuggingFace snapshots (zero runtime downloads) and subprocess-per-job isolation.
Evaluation reuses Ultralytics box_iou/mask_iou + ap_per_class for strictly apples-to-apples AP.

Jobs (all 640x640, seed=42, eff_batch=16, AdamW + cosine LR + 3-epoch warmup):
  1. DBM-Stl    / dfine_s             (10.31M, 1:1 matched to DBM-s 10.47M, 80 ep, bs=8x2)
  2. DBM-Stl    / rtdetrv2_r18vd      (20.17M, smallest official RT-DETRv2, 80 ep, bs=8x2)
  3. DBM-Comp   / dfine_s             (10.31M, 80 ep, bs=8x2)
  4. DBM-Comp   / rtdetrv2_r18vd      (20.17M, 80 ep, bs=8x2)
  5. DBM-Stlseg / mask2former_swin_t  (47.42M, smallest official Mask2Former instance seg, 60 ep, bs=4x4)
  6. DBM-Conseg / mask2former_swin_t  (47.42M, 60 ep, bs=4x4)
"""

import argparse
import csv
import datetime
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

CODEBASE = Path(r"D:\desk\Under Review\DBM-ZJ\0.DBM_V2\04_codebase")
V2_ROOT = CODEBASE.parent
sys.path.insert(0, str(CODEBASE / "ultralytics_dbm"))

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import (
    DFineForObjectDetection,
    Mask2FormerForUniversalSegmentation,
    RTDetrV2ForObjectDetection,
)
from ultralytics.utils.metrics import ap_per_class, box_iou, mask_iou

DS_ROOT = V2_ROOT / "02_datasets_clean"
R1_ROOT = V2_ROOT / "05_runs_and_weights" / "round1_seed42"
OUT_ROOT = R1_ROOT
STATUS_TXT = OUT_ROOT / "PROGRESS_STATUS_STAGE2C_TRANS.txt"
SUMMARY_CSV = OUT_ROOT / "round1_stage2c_transformers_val_summary.csv"

SNAP_DFINE = Path(r"D:\Cache\huggingface\hub\models--ustc-community--dfine-small-coco\snapshots\f79e65b5fbb33ceb9d3ebba042955d7410c608f8")
SNAP_RTDETR = Path(r"D:\Cache\huggingface\hub\models--PekingU--rtdetr_v2_r18vd\snapshots\5650961749fa93567c0d46fc7f43ea4f9e914107")
SNAP_M2F = Path(r"D:\Cache\huggingface\hub\models--facebook--mask2former-swin-tiny-coco-instance\snapshots\22c4a2f15dc88149b8b8d9f4d42c54431fbd66f6")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG"}


def log_status(msg: str) -> None:
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with open(STATUS_TXT, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_data_yaml(yaml_path: Path) -> tuple[Path, dict[int, str]]:
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    root = Path(cfg["path"])
    names = cfg["names"]
    id2label = {int(k): str(v) for k, v in (names.items() if isinstance(names, dict) else enumerate(names))}
    return root, id2label


def list_images(img_dir: Path) -> list[Path]:
    return sorted(p for p in img_dir.iterdir() if p.suffix in IMG_EXTS and p.is_file())


def jitter_rgb(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Lightweight brightness/contrast/saturation jitter matching fair augmentation."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-7.0, 7.0)) % 180.0
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.7, 1.3), 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * rng.uniform(0.7, 1.3), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


class YoloDetDataset(Dataset):
    """Loads YOLO detection images/boxes as normalized cxcywh [0,1] for D-FINE & RT-DETRv2."""

    def __init__(self, root: Path, split: str, imgsz: int = 640, train: bool = False):
        self.img_paths = list_images(root / split / "images")
        self.lbl_dir = root / split / "labels"
        self.imgsz = imgsz
        self.train = train

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int):
        ip = self.img_paths[idx]
        img = np.array(Image.open(ip).convert("RGB"))
        img = cv2.resize(img, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)

        lbl_path = self.lbl_dir / f"{ip.stem}.txt"
        cls_list, box_list = [], []
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                c = int(float(parts[0]))
                cx, cy, bw, bh = map(float, parts[1:5])
                if bw <= 1e-4 or bh <= 1e-4:
                    continue
                cx = max(0.0, min(1.0, cx))
                cy = max(0.0, min(1.0, cy))
                bw = max(1e-4, min(1.0, bw))
                bh = max(1e-4, min(1.0, bh))
                cls_list.append(c)
                box_list.append([cx, cy, bw, bh])

        if self.train:
            if random.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1, :])
                box_list = [[1.0 - cx, cy, bw, bh] for cx, cy, bw, bh in box_list]
            if random.random() < 0.5:
                img = jitter_rgb(img, random)

        # D-FINE and RT-DETRv2 both expect do_rescale=True, do_normalize=False -> [0, 1] float RGB
        pix = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        target = {
            "class_labels": torch.tensor(cls_list, dtype=torch.long),
            "boxes": torch.tensor(box_list, dtype=torch.float32).reshape(-1, 4),
        }
        return pix, target


class YoloSegDataset(Dataset):
    """Loads YOLO polygon instance segmentation labels at 640x640 for Mask2Former."""

    def __init__(self, root: Path, split: str, imgsz: int = 640, train: bool = False):
        self.img_paths = list_images(root / split / "images")
        self.lbl_dir = root / split / "labels"
        self.imgsz = imgsz
        self.train = train

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int):
        ip = self.img_paths[idx]
        img = np.array(Image.open(ip).convert("RGB"))
        img = cv2.resize(img, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)

        lbl_path = self.lbl_dir / f"{ip.stem}.txt"
        masks, cls_list = [], []
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 7:
                    continue
                c = int(float(parts[0]))
                coords = np.array(list(map(float, parts[1:])), dtype=np.float32)
                if coords.size % 2 != 0 or coords.size < 6:
                    continue
                pts = coords.reshape(-1, 2)
                pts[:, 0] = np.clip(pts[:, 0], 0.0, 1.0) * self.imgsz
                pts[:, 1] = np.clip(pts[:, 1], 0.0, 1.0) * self.imgsz
                poly = np.round(pts).astype(np.int32)
                m = np.zeros((self.imgsz, self.imgsz), dtype=np.uint8)
                cv2.fillPoly(m, [poly], 1)
                if m.sum() >= 4:
                    masks.append(m)
                    cls_list.append(c)

        if self.train:
            if random.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1, :])
                masks = [np.ascontiguousarray(m[:, ::-1]) for m in masks]
            if random.random() < 0.5:
                img = jitter_rgb(img, random)

        img_f = img.astype(np.float32) / 255.0
        img_f = (img_f - IMAGENET_MEAN) / IMAGENET_STD
        pix = torch.from_numpy(img_f).permute(2, 0, 1).contiguous()
        if masks:
            mask_t = torch.from_numpy(np.stack(masks, axis=0)).float()
            cls_t = torch.tensor(cls_list, dtype=torch.long)
        else:
            mask_t = torch.zeros((0, self.imgsz, self.imgsz), dtype=torch.float32)
            cls_t = torch.zeros((0,), dtype=torch.long)
        return pix, mask_t, cls_t


def collate_det(batch):
    pix = torch.stack([b[0] for b in batch], dim=0)
    labels = [b[1] for b in batch]
    return pix, labels


def collate_seg(batch):
    pix = torch.stack([b[0] for b in batch], dim=0)
    masks = [b[1] for b in batch]
    clss = [b[2] for b in batch]
    return pix, masks, clss


def cxcywh_to_xyxy(boxes: torch.Tensor, size: int = 640) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1) * size


def match_predictions_np(pred_classes: torch.Tensor, true_classes: torch.Tensor, iou: torch.Tensor, iouv: torch.Tensor) -> np.ndarray:
    """Exact greedy matching equivalent to Ultralytics BaseValidator.match_predictions."""
    correct = np.zeros((pred_classes.shape[0], iouv.shape[0]), dtype=bool)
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


@torch.no_grad()
def evaluate_det(model, loader, device, imgsz: int = 640, max_det: int = 300) -> dict:
    model.eval()
    iouv = torch.linspace(0.5, 0.95, 10, device=device)
    stats_tp, stats_conf, stats_pcls, stats_tcls = [], [], [], []
    for pix, labels in loader:
        pix = pix.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(pixel_values=pix)
        logits = outputs.logits.float()            # (B, Q, nc)
        pred_boxes = outputs.pred_boxes.float()    # (B, Q, 4) normalized cxcywh
        probs = logits.sigmoid()
        for bi in range(pix.shape[0]):
            t_cls = labels[bi]["class_labels"].to(device)
            t_box = cxcywh_to_xyxy(labels[bi]["boxes"].to(device), imgsz)
            # Top-K over flattened (Q * nc) matching DETR / D-FINE multi-label focal evaluation
            q, nc = probs[bi].shape
            scores_flat = probs[bi].reshape(-1)
            k = min(max_det, scores_flat.numel())
            top_scores, top_idx = torch.topk(scores_flat, k)
            keep = top_scores >= 0.001
            top_scores = top_scores[keep]
            top_idx = top_idx[keep]
            q_idx = top_idx // nc
            p_cls = top_idx % nc
            p_box = cxcywh_to_xyxy(pred_boxes[bi][q_idx], imgsz).clamp(0, imgsz)

            if t_cls.numel() > 0:
                stats_tcls.append(t_cls.cpu().numpy())
            if p_cls.numel() == 0:
                continue
            if t_cls.numel() == 0:
                tp = np.zeros((p_cls.shape[0], iouv.shape[0]), dtype=bool)
            else:
                iou = box_iou(t_box, p_box)
                tp = match_predictions_np(p_cls, t_cls, iou, iouv)
            stats_tp.append(tp)
            stats_conf.append(top_scores.cpu().numpy())
            stats_pcls.append(p_cls.cpu().numpy())

    if not stats_tcls or not stats_tp:
        return {"Box_P": 0.0, "Box_R": 0.0, "Box_mAP50": 0.0, "Box_mAP50_95": 0.0}
    tp_all = np.concatenate(stats_tp, axis=0)
    conf_all = np.concatenate(stats_conf, axis=0)
    pcls_all = np.concatenate(stats_pcls, axis=0)
    tcls_all = np.concatenate(stats_tcls, axis=0)
    _, _, p, r, _, ap, *_ = ap_per_class(tp_all, conf_all, pcls_all, tcls_all, plot=False)
    return {
        "Box_P": round(float(p.mean()) * 100, 2),
        "Box_R": round(float(r.mean()) * 100, 2),
        "Box_mAP50": round(float(ap[:, 0].mean()) * 100, 2),
        "Box_mAP50_95": round(float(ap.mean()) * 100, 2),
    }


def masks_to_xyxy(masks: torch.Tensor) -> torch.Tensor:
    """Computes tight [x1, y1, x2, y2] boxes from binary masks (N, H, W)."""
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
def evaluate_m2f(model, loader, device, nc: int, eval_size: int = 160) -> dict:
    """Evaluates Mask2Former instance queries using Ultralytics exact box_iou/mask_iou + ap_per_class.
    Resizes predicted & GT binary masks identically to eval_size (160x160 = YOLO proto res) for fast exact parity.
    """
    model.eval()
    iouv = torch.linspace(0.5, 0.95, 10, device=device)
    tp_b_all, tp_m_all, conf_all, pcls_all, tcls_all = [], [], [], [], []
    for pix, masks_list, clss_list in loader:
        pix = pix.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(pixel_values=pix)
        cls_logits = outputs.class_queries_logits.float()     # (B, Q, nc+1)
        mask_logits = outputs.masks_queries_logits.float()    # (B, Q, h, w)
        probs = F.softmax(cls_logits, dim=-1)[..., :nc]       # exclude no-object class at index nc
        q_scores, q_labels = probs.max(dim=-1)                # (B, Q)

        for bi in range(pix.shape[0]):
            t_cls = clss_list[bi].to(device)
            if t_cls.numel() > 0:
                tcls_all.append(t_cls.cpu().numpy())
                t_masks = F.interpolate(masks_list[bi].to(device).unsqueeze(1), size=(eval_size, eval_size), mode="nearest").squeeze(1) > 0.5
                t_boxes = masks_to_xyxy(t_masks)
            else:
                t_masks = torch.zeros((0, eval_size, eval_size), dtype=torch.bool, device=device)
                t_boxes = torch.zeros((0, 4), dtype=torch.float32, device=device)

            keep = q_scores[bi] >= 0.05
            scores = q_scores[bi][keep]
            p_cls = q_labels[bi][keep]
            if scores.numel() == 0:
                continue
            order = torch.argsort(scores, descending=True)[:100]
            scores = scores[order]
            p_cls = p_cls[order]
            m_up = F.interpolate(mask_logits[bi][keep][order].unsqueeze(1), size=(eval_size, eval_size), mode="bilinear", align_corners=False).squeeze(1)
            m_prob = m_up.sigmoid()
            p_masks = m_prob > 0.5
            # Weight confidence by mask quality (standard Mask2Former instance scoring)
            mask_area = p_masks.float().sum((1, 2))
            valid = mask_area >= 1.0
            if valid.sum() == 0:
                continue
            p_masks = p_masks[valid]
            m_prob = m_prob[valid]
            scores = scores[valid] * ((m_prob * p_masks.float()).sum((1, 2)) / mask_area[valid].clamp(min=1.0))
            p_cls = p_cls[valid]

            if t_cls.numel() == 0:
                tp_b = np.zeros((p_cls.shape[0], iouv.shape[0]), dtype=bool)
                tp_m = np.zeros((p_cls.shape[0], iouv.shape[0]), dtype=bool)
            else:
                p_boxes = masks_to_xyxy(p_masks)
                iou_b = box_iou(t_boxes, p_boxes)
                iou_m = mask_iou(t_masks.float().flatten(1), p_masks.float().flatten(1))
                tp_b = match_predictions_np(p_cls, t_cls, iou_b, iouv)
                tp_m = match_predictions_np(p_cls, t_cls, iou_m, iouv)

            tp_b_all.append(tp_b)
            tp_m_all.append(tp_m)
            conf_all.append(scores.cpu().numpy())
            pcls_all.append(p_cls.cpu().numpy())

    if not tcls_all or not tp_b_all:
        return {"Box_P": 0.0, "Box_R": 0.0, "Box_mAP50": 0.0, "Box_mAP50_95": 0.0, "Mask_mAP50": 0.0, "Mask_mAP50_95": 0.0}
    tcls_np = np.concatenate(tcls_all, axis=0)
    conf_np = np.concatenate(conf_all, axis=0)
    pcls_np = np.concatenate(pcls_all, axis=0)
    tpb_np = np.concatenate(tp_b_all, axis=0)
    tpm_np = np.concatenate(tp_m_all, axis=0)
    _, _, pb, rb, _, apb, *_ = ap_per_class(tpb_np, conf_np, pcls_np, tcls_np, plot=False)
    _, _, _, _, _, apm, *_ = ap_per_class(tpm_np, conf_np, pcls_np, tcls_np, plot=False)
    return {
        "Box_P": round(float(pb.mean()) * 100, 2),
        "Box_R": round(float(rb.mean()) * 100, 2),
        "Box_mAP50": round(float(apb[:, 0].mean()) * 100, 2),
        "Box_mAP50_95": round(float(apb.mean()) * 100, 2),
        "Mask_mAP50": round(float(apm[:, 0].mean()) * 100, 2),
        "Mask_mAP50_95": round(float(apm.mean()) * 100, 2),
    }


def make_optimizer(model, lr: float, wd: float, backbone_key: str):
    bb_params, head_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if backbone_key in n:
            bb_params.append(p)
        else:
            head_params.append(p)
    return torch.optim.AdamW(
        [{"params": bb_params, "lr": lr * 0.1}, {"params": head_params, "lr": lr}],
        weight_decay=wd,
    )


def set_lr(opt, base_lr: float, step_frac: float, warmup_frac: float) -> None:
    if step_frac < warmup_frac:
        mult = max(0.05, step_frac / max(warmup_frac, 1e-6))
    else:
        prog = (step_frac - warmup_frac) / max(1.0 - warmup_frac, 1e-6)
        mult = 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    opt.param_groups[0]["lr"] = base_lr * 0.1 * mult
    opt.param_groups[1]["lr"] = base_lr * mult


def execute_single_job(spec_path: Path) -> None:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    subset_name = spec["subset_name"]
    run_name = spec["run_name"]
    arch = spec["arch"]             # dfine_s | rtdetrv2_r18vd | mask2former_swin_t
    repo_dir = Path(spec["repo_dir"])
    data_yaml = Path(spec["data_yaml"])
    epochs = int(spec["epochs"])
    patience = int(spec["patience"])
    batch = int(spec["batch"])
    accum = int(spec["accum"])
    lr = float(spec["lr"])
    wd = float(spec["wd"])
    seed = int(spec["seed"])
    eval_every = int(spec["eval_every"])
    job_id = f"{subset_name}/{run_name}"

    run_dir = OUT_ROOT / subset_name / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    done_flag = run_dir / "_DONE.json"
    best_pt = run_dir / "best.pt"
    last_ckpt = run_dir / "last_ckpt.pt"
    csv_path = run_dir / "results.csv"

    if done_flag.exists() and best_pt.exists():
        res = json.loads(done_flag.read_text(encoding="utf-8"))
        log_status(f"[SKIP] {job_id} already completed -> Box mAP50={res['Box_mAP50']:.2f}%")
        return

    seed_everything(seed)
    device = torch.device("cuda:0")
    ds_root, id2label = load_data_yaml(data_yaml)
    label2id = {v: k for k, v in id2label.items()}
    nc = len(id2label)
    is_seg = arch == "mask2former_swin_t"

    if is_seg:
        model = Mask2FormerForUniversalSegmentation.from_pretrained(
            str(repo_dir), num_labels=nc, id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True
        )
        bb_key = "pixel_level_module.encoder"
        train_ds = YoloSegDataset(ds_root, "train", imgsz=640, train=True)
        val_ds = YoloSegDataset(ds_root, "val", imgsz=640, train=False)
        collate_fn = collate_seg
    elif arch == "dfine_s":
        model = DFineForObjectDetection.from_pretrained(
            str(repo_dir), num_labels=nc, id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True
        )
        bb_key = "model.backbone"
        train_ds = YoloDetDataset(ds_root, "train", imgsz=640, train=True)
        val_ds = YoloDetDataset(ds_root, "val", imgsz=640, train=False)
        collate_fn = collate_det
    else:
        model = RTDetrV2ForObjectDetection.from_pretrained(
            str(repo_dir), num_labels=nc, id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True
        )
        bb_key = "model.backbone"
        train_ds = YoloDetDataset(ds_root, "train", imgsz=640, train=True)
        val_ds = YoloDetDataset(ds_root, "val", imgsz=640, train=False)
        collate_fn = collate_det

    n_params = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
    model.to(device)
    optimizer = make_optimizer(model, lr=lr, wd=wd, backbone_key=bb_key)

    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=2, pin_memory=True, collate_fn=collate_fn, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=max(batch, 4), shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_fn)

    start_ep = 1
    best_fitness = -1.0
    best_metrics = {}
    no_improve = 0
    if last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state"])
        optimizer.load_state_dict(ck["opt_state"])
        start_ep = int(ck["epoch"]) + 1
        best_fitness = float(ck["best_fitness"])
        best_metrics = dict(ck["best_metrics"])
        no_improve = int(ck["no_improve"])
        log_status(f"[RESUME] {job_id} from epoch {start_ep}/{epochs} (best_fit={best_fitness:.4f})")
        del ck
    else:
        log_status(f"[START] {job_id} | arch={arch} | Params={n_params:.2f}M | ep={epochs} bs={batch}x{accum} lr={lr}")

    if not csv_path.exists():
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            cols = ["epoch", "time_s", "train_loss", "Box_P", "Box_R", "Box_mAP50", "Box_mAP50_95"]
            if is_seg:
                cols += ["Mask_mAP50", "Mask_mAP50_95"]
            csv.writer(f).writerow(cols)

    total_steps = max(epochs * math.ceil(len(train_loader) / accum), 1)
    warmup_frac = min(3.0 / max(epochs, 1), 0.15)
    global_opt_step = (start_ep - 1) * math.ceil(len(train_loader) / accum)
    t_start = time.time()

    for ep in range(start_ep, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        n_batches = 0

        for bi, batch_data in enumerate(train_loader):
            if (bi % accum) == 0:
                set_lr(optimizer, lr, global_opt_step / total_steps, warmup_frac)

            if is_seg:
                pix, masks_list, clss_list = batch_data
                pix = pix.to(device, non_blocking=True)
                ml = [m.to(device, non_blocking=True) for m in masks_list]
                cl = [c.to(device, non_blocking=True) for c in clss_list]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(pixel_values=pix, mask_labels=ml, class_labels=cl)
                    loss = out.loss
            else:
                pix, labels = batch_data
                pix = pix.to(device, non_blocking=True)
                lbls = [{"class_labels": l["class_labels"].to(device), "boxes": l["boxes"].to(device)} for l in labels]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(pixel_values=pix, labels=lbls)
                    loss = out.loss

            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue

            (loss / accum).backward()
            loss_sum += float(loss.detach().item())
            n_batches += 1

            if ((bi + 1) % accum == 0) or (bi + 1 == len(train_loader)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1

        avg_loss = loss_sum / max(n_batches, 1)
        do_eval = (ep == 1) or (ep % eval_every == 0) or (ep >= epochs - 5) or (ep == epochs)
        if do_eval:
            m = evaluate_m2f(model, val_loader, device, nc=nc) if is_seg else evaluate_det(model, val_loader, device, imgsz=640)
            fitness = (0.1 * m["Box_mAP50"] + 0.9 * m["Box_mAP50_95"] + 0.1 * m["Mask_mAP50"] + 0.9 * m["Mask_mAP50_95"]) if is_seg else (0.1 * m["Box_mAP50"] + 0.9 * m["Box_mAP50_95"])
            if fitness > best_fitness:
                best_fitness = fitness
                best_metrics = m
                no_improve = 0
                torch.save(
                    {"model_state": model.state_dict(), "arch": arch, "repo_dir": str(repo_dir), "nc": nc, "id2label": id2label, "imgsz": 640, "epoch": ep, "metrics": m},
                    best_pt,
                )
            else:
                no_improve += eval_every

            row = [ep, round(time.time() - t_start, 1), round(avg_loss, 4), m["Box_P"], m["Box_R"], m["Box_mAP50"], m["Box_mAP50_95"]]
            if is_seg:
                row += [m["Mask_mAP50"], m["Mask_mAP50_95"]]
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(row)
            extra = f" | Mask={m['Mask_mAP50']:.2f}/{m['Mask_mAP50_95']:.2f}" if is_seg else ""
            print(f"[{job_id}] ep {ep:02d}/{epochs} | loss={avg_loss:.4f} | Box={m['Box_mAP50']:.2f}/{m['Box_mAP50_95']:.2f}{extra} | best={best_fitness:.2f} | t={time.time()-t_start:.0f}s", flush=True)

        torch.save(
            {"model_state": model.state_dict(), "opt_state": optimizer.state_dict(), "epoch": ep, "best_fitness": best_fitness, "best_metrics": best_metrics, "no_improve": no_improve},
            last_ckpt,
        )
        if do_eval and no_improve >= patience:
            log_status(f"[EARLY-STOP] {job_id} stopped at epoch {ep}/{epochs} (patience={patience})")
            break

    res = {
        "Job": job_id,
        "Subset": subset_name,
        "Model": run_name,
        "Params_M": n_params,
        "GFLOPs": "",
        "Box_P": best_metrics.get("Box_P", 0.0),
        "Box_R": best_metrics.get("Box_R", 0.0),
        "Box_mAP50": best_metrics.get("Box_mAP50", 0.0),
        "Box_mAP50_95": best_metrics.get("Box_mAP50_95", 0.0),
        "Mask_mAP50": best_metrics.get("Mask_mAP50", "") if is_seg else "",
        "Mask_mAP50_95": best_metrics.get("Mask_mAP50_95", "") if is_seg else "",
        "Best_Weights": str(best_pt),
    }
    done_flag.write_text(json.dumps(res, indent=2), encoding="utf-8")
    extra_log = f" | Mask mAP50={res['Mask_mAP50']:.2f}% (50-95={res['Mask_mAP50_95']:.2f}%)" if is_seg else ""
    log_status(f"[DONE ] {job_id} | Params={n_params:.2f}M | Box mAP50={res['Box_mAP50']:.2f}% (50-95={res['Box_mAP50_95']:.2f}%){extra_log}")


def run_job(spec: dict) -> dict:
    job_id = f"{spec['subset_name']}/{spec['run_name']}"
    run_dir = OUT_ROOT / spec["subset_name"] / spec["run_name"]
    done_flag = run_dir / "_DONE.json"
    best_pt = run_dir / "best.pt"
    if done_flag.exists() and best_pt.exists():
        res = json.loads(done_flag.read_text(encoding="utf-8"))
        log_status(f"[SKIP] {job_id} already completed -> Box mAP50={res['Box_mAP50']:.2f}%")
        return res

    jobs_dir = OUT_ROOT / "_jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    spec_path = jobs_dir / f"{spec['subset_name']}_{spec['run_name']}.json"
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    proc = subprocess.run([sys.executable, __file__, "--worker-job", str(spec_path)], check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Subprocess failed for {job_id} with exit code {proc.returncode}")
    return json.loads(done_flag.read_text(encoding="utf-8"))


def save_summary(rows: list[dict]) -> None:
    if not rows:
        return
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--worker-job", type=str, default="")
    args = p.parse_args()

    if args.worker_job:
        execute_single_job(Path(args.worker_job))
        return

    jobs = [
        {"subset_name": "DBM-Stl",    "run_name": "dfine_s",            "arch": "dfine_s",            "repo_dir": str(SNAP_DFINE),  "data_yaml": str(DS_ROOT / "DBM-Stl/data.yaml"),    "epochs": 80, "patience": 25, "batch": 8, "accum": 2, "lr": 2e-4, "wd": 1e-4, "seed": args.seed, "eval_every": 2},
        {"subset_name": "DBM-Stl",    "run_name": "rtdetrv2_r18vd",     "arch": "rtdetrv2_r18vd",     "repo_dir": str(SNAP_RTDETR), "data_yaml": str(DS_ROOT / "DBM-Stl/data.yaml"),    "epochs": 80, "patience": 25, "batch": 8, "accum": 2, "lr": 1e-4, "wd": 1e-4, "seed": args.seed, "eval_every": 2},
        {"subset_name": "DBM-Comp",   "run_name": "dfine_s",            "arch": "dfine_s",            "repo_dir": str(SNAP_DFINE),  "data_yaml": str(DS_ROOT / "DBM-Comp/data.yaml"),   "epochs": 80, "patience": 25, "batch": 8, "accum": 2, "lr": 2e-4, "wd": 1e-4, "seed": args.seed, "eval_every": 2},
        {"subset_name": "DBM-Comp",   "run_name": "rtdetrv2_r18vd",     "arch": "rtdetrv2_r18vd",     "repo_dir": str(SNAP_RTDETR), "data_yaml": str(DS_ROOT / "DBM-Comp/data.yaml"),   "epochs": 80, "patience": 25, "batch": 8, "accum": 2, "lr": 1e-4, "wd": 1e-4, "seed": args.seed, "eval_every": 2},
        {"subset_name": "DBM-Stlseg", "run_name": "mask2former_swin_t", "arch": "mask2former_swin_t", "repo_dir": str(SNAP_M2F),    "data_yaml": str(DS_ROOT / "DBM-Stlseg/data.yaml"), "epochs": 60, "patience": 25, "batch": 4, "accum": 4, "lr": 1e-4, "wd": 0.05, "seed": args.seed, "eval_every": 2},
        {"subset_name": "DBM-Conseg", "run_name": "mask2former_swin_t", "arch": "mask2former_swin_t", "repo_dir": str(SNAP_M2F),    "data_yaml": str(DS_ROOT / "DBM-Conseg/data.yaml"), "epochs": 60, "patience": 25, "batch": 4, "accum": 4, "lr": 1e-4, "wd": 0.05, "seed": args.seed, "eval_every": 3},
    ]

    if args.dry_run:
        for j in jobs:
            assert Path(j["repo_dir"]).exists(), f"Missing repo {j['repo_dir']}"
            assert Path(j["data_yaml"]).exists(), f"Missing data {j['data_yaml']}"
            root, id2label = load_data_yaml(Path(j["data_yaml"]))
            ds = YoloSegDataset(root, "val", train=False) if j["arch"] == "mask2former_swin_t" else YoloDetDataset(root, "val", train=False)
            assert len(ds) > 0, f"Empty val set for {j['subset_name']}"
            _ = ds[0]
        log_status(f"[DRY-RUN OK] All {len(jobs)} Stage-2C Part-2 Transformer jobs & datasets verified cleanly (offline mode).")
        return

    log_status(f"=== Stage-2C Part-2 Transformers Start | GPU={torch.cuda.get_device_name(0)} | {len(jobs)} jobs ===")
    rows = []
    for j in jobs:
        rows.append(run_job(j))
        save_summary(rows)
    log_status(f"=== Stage-2C Part-2 Transformers Complete! {len(jobs)} jobs saved to {SUMMARY_CSV.name} ===")


if __name__ == "__main__":
    main()
