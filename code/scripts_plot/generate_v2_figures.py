"""Generate publication-quality 600 DPI PNG figures (Fig. 9 - Fig. 15) for DBM-65k v2.

Matches paper_style.py (Times New Roman, STIX math, muted plum/rose/coral/navy palette).
All qualitative panels include explicit unified class names, color legends, model labels,
and heatmap computation notes to directly address Reviewer 1-3 comments.
"""

import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

V2_ROOT = Path(r"D:\desk\Under Review\DBM-ZJ\0.DBM_V2")
CODEBASE = V2_ROOT / "04_codebase"
sys.path.insert(0, str(CODEBASE / "ultralytics_dbm"))
sys.path.insert(0, str(CODEBASE / "scripts_plot"))

import cv2
import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class, box_iou
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import process_mask

from paper_style import DBM_PALETTE, apply_paper_style, panel_label, save_paper_figure, style_axes

DS_ROOT = V2_ROOT / "02_datasets_clean"
R1_ROOT = V2_ROOT / "05_runs_and_weights" / "round1_seed42"
NJ4_ROOT = V2_ROOT / "03_field_eval_nj4"
EVAL_DIR = V2_ROOT / "06_paper_assets" / "test_eval"
FIG_DIR = V2_ROOT / "06_paper_assets" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CLASS_COLORS_HEX = [
    "#D94F4F",  # 0 red
    "#2B8CBE",  # 1 blue
    "#E69F00",  # 2 amber
    "#2CA02C",  # 3 green
    "#8B5FBF",  # 4 purple
]
CLASS_COLORS_RGB = [tuple(int(h[i:i+2], 16) for i in (1, 3, 5)) for h in CLASS_COLORS_HEX]


def load_names(subset: str) -> dict[int, str]:
    cfg = yaml.safe_load((DS_ROOT / subset / "data.yaml").read_text(encoding="utf-8"))
    names = cfg["names"]
    return {int(k): str(v) for k, v in (names.items() if isinstance(names, dict) else enumerate(names))}


def letterbox_rgb(img: np.ndarray, imgsz: int = 640):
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
def predict_det_orig(model, img_rgb: np.ndarray, conf: float = 0.25, iou: float = 0.5):
    h, w = img_rgb.shape[:2]
    padded, r, pad_l, pad_t = letterbox_rgb(img_rgb, 640)
    x = torch.from_numpy(np.ascontiguousarray(padded)).permute(2, 0, 1).unsqueeze(0).cuda().half() / 255.0
    out = model(x)
    preds = out[0] if isinstance(out, (list, tuple)) else out
    det = non_max_suppression(preds, conf_thres=conf, iou_thres=iou, max_det=300)[0]
    if det.shape[0] == 0:
        return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,), dtype=int)
    boxes = det[:, :4].float().cpu().numpy()
    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - pad_l) / r, 0, w)
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - pad_t) / r, 0, h)
    return boxes, det[:, 4].float().cpu().numpy(), det[:, 5].long().cpu().numpy()


def draw_boxes_rgb(img: np.ndarray, boxes, clss, names, scores=None, lw: int = 3) -> np.ndarray:
    canvas = img.copy()
    h, w = canvas.shape[:2]
    thick = max(lw, int(round(min(h, w) / 220)))
    fscale = max(0.48, min(h, w) / 900.0)
    for i, (box, cid) in enumerate(zip(boxes, clss)):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        col = CLASS_COLORS_RGB[int(cid) % len(CLASS_COLORS_RGB)]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, thick)
        txt = names.get(int(cid), str(cid))
        if scores is not None:
            txt = f"{txt} {scores[i]:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fscale, max(1, thick - 1))
        ty = max(th + 4, y1 - 2)
        cv2.rectangle(canvas, (x1, ty - th - 4), (x1 + tw + 4, ty + 2), col, -1)
        cv2.putText(canvas, txt, (x1 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, fscale, (255, 255, 255), max(1, thick - 1))
    return canvas


def load_gt_boxes(lbl_path: Path, w: int, h: int):
    boxes, clss = [], []
    if lbl_path.exists():
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            p = line.strip().split()
            if len(p) >= 5:
                c = int(float(p[0]))
                cx, cy, bw, bh = map(float, p[1:5])
                boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
                clss.append(c)
    return np.array(boxes, dtype=np.float32).reshape(-1, 4), np.array(clss, dtype=int)


def load_gt_polys(lbl_path: Path, w: int, h: int):
    polys, clss = [], []
    if lbl_path.exists():
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            p = line.strip().split()
            if len(p) >= 7:
                c = int(float(p[0]))
                pts = np.array(list(map(float, p[1:])), dtype=np.float32).reshape(-1, 2)
                pts[:, 0] *= w
                pts[:, 1] *= h
                polys.append(pts.astype(np.int32))
                clss.append(c)
    return polys, np.array(clss, dtype=int)


def overlay_masks_rgb(img: np.ndarray, masks_bool, clss, alpha: float = 0.45) -> np.ndarray:
    out = img.astype(np.float32)
    for m, cid in zip(masks_bool, clss):
        col = np.array(CLASS_COLORS_RGB[int(cid) % len(CLASS_COLORS_RGB)], dtype=np.float32)
        mask = m.astype(bool)
        if mask.any():
            out[mask] = out[mask] * (1.0 - alpha) + col * alpha
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, tuple(int(c) for c in col), max(1, int(min(img.shape[:2]) / 260)))
    return np.clip(out, 0, 255).astype(np.uint8)


# -------------------------------------------------------------------------
# Fig. 10: Clean v2 Training & Validation Loss + mAP Convergence Curves
# -------------------------------------------------------------------------
def plot_fig10_convergence():
    apply_paper_style(8.5)
    subsets = [
        ("DBM-Con", "DBM-Con (60 ep, 26.7k train)"),
        ("DBM-Stl", "DBM-Stl (100 ep, 1.1k train)"),
        ("DBM-Comp", "DBM-Comp (100 ep, 3.5k train)"),
        ("DBM-Conseg", "DBM-Conseg (100 ep, 4.3k train)"),
        ("DBM-Stlseg", "DBM-Stlseg (100 ep, 0.8k train)"),
    ]
    fig, axes = plt.subplots(2, 5, figsize=(15.5, 5.4))
    for col, (sub, label) in enumerate(subsets):
        csv_p = R1_ROOT / sub / "dbms_ours" / "results.csv"
        with open(csv_p, "r", encoding="utf-8") as f:
            rows = [{k.strip(): float(v.strip()) for k, v in r.items()} for r in csv.DictReader(f)]
        ep = np.array([r["epoch"] for r in rows])
        is_seg = sub in ("DBM-Conseg", "DBM-Stlseg")

        ax1 = axes[0, col]
        style_axes(ax1)
        ax1.plot(ep, [r["train/box_loss"] for r in rows], color=DBM_PALETTE["accent"], label="Train Box Loss", lw=1.4)
        ax1.plot(ep, [r["val/box_loss"] for r in rows], color=DBM_PALETTE["stl"], linestyle="--", label="Val Box Loss", lw=1.4)
        if is_seg:
            ax1.plot(ep, [r["train/seg_loss"] for r in rows], color=DBM_PALETTE["con"], label="Train Seg Loss", lw=1.2, alpha=0.85)
            ax1.plot(ep, [r["val/seg_loss"] for r in rows], color=DBM_PALETTE["comp"], linestyle=":", label="Val Seg Loss", lw=1.3)
        panel_label(ax1, f"({chr(97 + col)}) {sub}", y=1.03, size=9.5)
        if col == 0:
            ax1.set_ylabel("Loss")
        ax1.legend(loc="upper right", fontsize=6.5, framealpha=0.85)

        ax2 = axes[1, col]
        style_axes(ax2)
        ax2.plot(ep, np.array([r["metrics/mAP50(B)"] for r in rows]) * 100.0, color=DBM_PALETTE["accent"], label="Box mAP@0.50", lw=1.4)
        ax2.plot(ep, np.array([r["metrics/mAP50-95(B)"] for r in rows]) * 100.0, color=DBM_PALETTE["accent"], linestyle="--", label="Box mAP@0.50–95", lw=1.15)
        if is_seg:
            ax2.plot(ep, np.array([r["metrics/mAP50(M)"] for r in rows]) * 100.0, color=DBM_PALETTE["stl"], label="Mask mAP@0.50", lw=1.4)
            ax2.plot(ep, np.array([r["metrics/mAP50-95(M)"] for r in rows]) * 100.0, color=DBM_PALETTE["stl"], linestyle="--", label="Mask mAP@0.50–95", lw=1.15)
        ax2.set_xlabel("Epoch")
        if col == 0:
            ax2.set_ylabel("Validation AP (%)")
        ax2.legend(loc="lower right", fontsize=6.2, framealpha=0.85)

    plt.tight_layout(w_pad=1.0, h_pad=1.2)
    save_paper_figure(fig, "Fig.10_Loss_Conv_v2", FIG_DIR, formats=("png",), dpi=600)
    plt.close(fig)
    print("[OK] Saved Fig.10_Loss_Conv_v2.png")


# -------------------------------------------------------------------------
# Fig. 9: Clean v2 TEST-split PR Curves & Normalized Confusion Matrices
# -------------------------------------------------------------------------
def compute_pr_and_cm(subset: str, is_seg: bool = False):
    """Computes clean test-split PR curves + normalized confusion matrix (conf=0.25, IoU=0.50)."""
    w = R1_ROOT / subset / "dbms_ours" / "weights" / "best.pt"
    model = YOLO(str(w)).model.cuda()
    model.fuse()
    model.eval().half()
    names = load_names(subset)
    nc = len(names)
    img_dir = DS_ROOT / subset / "test" / "images"
    lbl_dir = DS_ROOT / subset / "test" / "labels"
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))

    cm = np.zeros((nc + 1, nc + 1), dtype=np.float64)  # rows=pred, cols=gt (Ultralytics convention: last=bg)
    tp_all, conf_all, pcls_all, tcls_all = [], [], [], []
    iouv = torch.linspace(0.5, 0.95, 10, device="cuda")

    with torch.no_grad():
        for ip in imgs:
            im = np.array(Image.open(ip).convert("RGB"))
            h, w_im = im.shape[:2]
            padded, r, pl, pt = letterbox_rgb(im, 640)
            x = torch.from_numpy(np.ascontiguousarray(padded)).permute(2, 0, 1).unsqueeze(0).cuda().half() / 255.0
            out = model(x)
            preds_raw = out[0] if isinstance(out, (list, tuple)) else out
            det = non_max_suppression(preds_raw, conf_thres=0.001, iou_thres=0.7, nc=nc if is_seg else 0, multi_label=True, max_det=300)[0]

            # GT boxes in 640 letterbox coords
            lbl_p = lbl_dir / f"{ip.stem}.txt"
            gb, gc = [], []
            if lbl_p.exists():
                for line in lbl_p.read_text(encoding="utf-8").splitlines():
                    ps = line.strip().split()
                    if not ps:
                        continue
                    c = int(float(ps[0]))
                    if is_seg and len(ps) >= 7:
                        pts = np.array(list(map(float, ps[1:])), dtype=np.float32).reshape(-1, 2)
                        pts[:, 0] = np.clip(pts[:, 0] * r * w_im + pl, 0, 640)
                        pts[:, 1] = np.clip(pts[:, 1] * r * h + pt, 0, 640)
                        gb.append([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()])
                        gc.append(c)
                    elif (not is_seg) and len(ps) >= 5:
                        cx, cy, bw, bh = map(float, ps[1:5])
                        gb.append([
                            max(0, (cx - bw / 2) * r * w_im + pl),
                            max(0, (cy - bh / 2) * r * h + pt),
                            min(640, (cx + bw / 2) * r * w_im + pl),
                            min(640, (cy + bh / 2) * r * h + pt),
                        ])
                        gc.append(c)
            gb_t = torch.tensor(gb, dtype=torch.float32, device="cuda").reshape(-1, 4)
            gc_t = torch.tensor(gc, dtype=torch.long, device="cuda")
            if gc_t.numel() > 0:
                tcls_all.append(gc_t.cpu().numpy())

            if det.shape[0] > 0:
                pb_t = det[:, :4].float().clamp(0, 640)
                pc_t = det[:, 4].float()
                pcl_t = det[:, 5].long()
                tp = np.zeros((pcl_t.shape[0], 10), dtype=bool)
                if gc_t.numel() > 0:
                    iou = box_iou(gb_t, pb_t)
                    cc = gc_t[:, None] == pcl_t[None, :]
                    iou_m = (iou * cc).cpu().numpy()
                    for k, thr in enumerate(iouv.cpu().numpy()):
                        ms = np.array(np.nonzero(iou_m >= thr)).T
                        if ms.shape[0]:
                            if ms.shape[0] > 1:
                                ms = ms[iou_m[ms[:, 0], ms[:, 1]].argsort()[::-1]]
                                ms = ms[np.unique(ms[:, 1], return_index=True)[1]]
                                ms = ms[np.unique(ms[:, 0], return_index=True)[1]]
                            tp[ms[:, 1].astype(int), k] = True
                tp_all.append(tp)
                conf_all.append(pc_t.cpu().numpy())
                pcls_all.append(pcl_t.cpu().numpy())

                # Confusion matrix at conf>=0.25, IoU>=0.45 (class-agnostic matching like Ultralytics CM)
                keep = pc_t >= 0.25
                pb_c = pb_t[keep]
                pcl_c = pcl_t[keep].cpu().numpy()
                gc_np = gc_t.cpu().numpy()
                if gc_t.numel() == 0:
                    for c in pcl_c:
                        cm[int(c), nc] += 1
                elif pb_c.shape[0] == 0:
                    for c in gc_np:
                        cm[nc, int(c)] += 1
                else:
                    iou_cm = box_iou(gb_t, pb_c).cpu().numpy()
                    ms = np.array(np.nonzero(iou_cm >= 0.45)).T
                    matched_g, matched_p = set(), set()
                    if ms.shape[0]:
                        ms = ms[iou_cm[ms[:, 0], ms[:, 1]].argsort()[::-1]]
                        ms = ms[np.unique(ms[:, 1], return_index=True)[1]]
                        ms = ms[np.unique(ms[:, 0], return_index=True)[1]]
                        for gi, pi in ms:
                            cm[int(pcl_c[pi]), int(gc_np[gi])] += 1
                            matched_g.add(int(gi))
                            matched_p.add(int(pi))
                    for gi in range(len(gc_np)):
                        if gi not in matched_g:
                            cm[nc, int(gc_np[gi])] += 1
                    for pi in range(len(pcl_c)):
                        if pi not in matched_p:
                            cm[int(pcl_c[pi]), nc] += 1
            else:
                for c in gc_t.cpu().numpy():
                    cm[nc, int(c)] += 1

    del model
    torch.cuda.empty_cache()

    _, _, _, _, _, ap, ucls, p_curve, r_curve, _, px, _ = ap_per_class(
        np.concatenate(tp_all, 0), np.concatenate(conf_all, 0), np.concatenate(pcls_all, 0), np.concatenate(tcls_all, 0), plot=False
    )
    # Use standard Ultralytics prec_values -> exact P-R per class
    p_cls_curves = {}
    for idx_c, cid in enumerate(ucls):
        p_cls_curves[int(cid)] = (px, p_curve[idx_c], r_curve[idx_c], float(ap[idx_c, 0]))
    # Compute true monotonic PR curves per class from sorted arrays
    tcls_np = np.concatenate(tcls_all, 0)
    conf_np = np.concatenate(conf_all, 0)
    pcls_np = np.concatenate(pcls_all, 0)
    tp50_np = np.concatenate(tp_all, 0)[:, 0].astype(np.float64)
    order = np.argsort(-conf_np)
    pcls_s, tp50_s = pcls_np[order], tp50_np[order]
    pr_exact = {}
    for idx_c, cid in enumerate(ucls):
        cid = int(cid)
        n_gt = float((tcls_np == cid).sum())
        msk = pcls_s == cid
        if msk.any() and n_gt > 0:
            tpc = np.cumsum(tp50_s[msk])
            fpc = np.cumsum(1.0 - tp50_s[msk])
            rec = tpc / n_gt
            prec = tpc / np.maximum(tpc + fpc, 1e-12)
            pr_exact[cid] = (rec, prec, float(ap[idx_c, 0]) * 100.0)
        else:
            pr_exact[cid] = (np.array([0, 1]), np.array([0, 0]), 0.0)
    # Normalize CM by column (true class)
    cm_norm = cm / np.maximum(cm.sum(axis=0, keepdims=True), 1.0)
    return names, pr_exact, cm_norm


def plot_fig9_pr_and_cm():
    apply_paper_style(8.0)
    subsets = [
        ("DBM-Con", False),
        ("DBM-Stl", False),
        ("DBM-Comp", False),
        ("DBM-Conseg", True),
        ("DBM-Stlseg", True),
    ]
    fig, axes = plt.subplots(2, 5, figsize=(16.5, 6.2))
    for col, (sub, is_seg) in enumerate(subsets):
        print(f"  computing PR & CM for {sub} ...")
        names, pr_exact, cm_norm = compute_pr_and_cm(sub, is_seg=is_seg)
        nc = len(names)

        # Row 0: PR Curve
        ax_pr = axes[0, col]
        style_axes(ax_pr)
        all_ap = []
        for cid in sorted(pr_exact.keys()):
            rec, prec, ap50 = pr_exact[cid]
            all_ap.append(ap50)
            ax_pr.plot(rec, prec, color=CLASS_COLORS_HEX[cid % len(CLASS_COLORS_HEX)], lw=1.45,
                       label=f"{names[cid]} ({ap50:.1f}%)")
        ax_pr.set_xlim(0, 1)
        ax_pr.set_ylim(0, 1.02)
        ax_pr.set_xlabel("Recall")
        if col == 0:
            ax_pr.set_ylabel("Precision")
        panel_label(ax_pr, f"({chr(97 + col)}) {sub} PR (mAP={np.mean(all_ap):.1f}%)", y=1.03, size=8.6)
        ax_pr.legend(loc="lower left", fontsize=6.0, framealpha=0.88)

        # Row 1: Normalized Confusion Matrix
        ax_cm = axes[1, col]
        labels = [names[i] if len(names[i]) <= 9 else names[i][:8] + "." for i in range(nc)] + ["BG"]
        im = ax_cm.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
        ax_cm.set_xticks(range(nc + 1))
        ax_cm.set_yticks(range(nc + 1))
        ax_cm.set_xticklabels(labels, rotation=40, ha="right", fontsize=6.2)
        ax_cm.set_yticklabels(labels, fontsize=6.2)
        ax_cm.set_xlabel("True Class")
        if col == 0:
            ax_cm.set_ylabel("Predicted Class")
        for r_i in range(nc + 1):
            for c_i in range(nc + 1):
                val = cm_norm[r_i, c_i]
                if val >= 0.01:
                    ax_cm.text(c_i, r_i, f"{val:.2f}", ha="center", va="center",
                               color="white" if val > 0.55 else "#222222", fontsize=5.8)
        panel_label(ax_cm, f"({chr(102 + col)}) {sub} CM", y=1.03, size=8.6)

    plt.tight_layout(w_pad=0.9, h_pad=1.6)
    save_paper_figure(fig, "Fig.9_PR_CM_v2", FIG_DIR, formats=("png",), dpi=600)
    plt.close(fig)
    print("[OK] Saved Fig.9_PR_CM_v2.png")


# -------------------------------------------------------------------------
# Fig. 11 & Fig. 12: Qualitative Detection Comparisons (GT | YOLOv12-s | DBM-s)
# -------------------------------------------------------------------------
def pick_qual_images(subset: str, mode: str, n: int = 3):
    """Deterministic selection criterion (addresses R3 comment on sample selection):
    - 'small': images with >=3 GT instances and median normalized box area < 0.01
    - 'complex': images with >=2 distinct classes and >=4 GT instances (cluttered scene)
    """
    img_dir = DS_ROOT / subset / "test" / "images"
    lbl_dir = DS_ROOT / subset / "test" / "labels"
    cands = []
    for ip in sorted(img_dir.iterdir()):
        if ip.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        lp = lbl_dir / f"{ip.stem}.txt"
        if not lp.exists():
            continue
        areas, clss = [], []
        for line in lp.read_text(encoding="utf-8").splitlines():
            ps = line.strip().split()
            if len(ps) >= 5:
                clss.append(int(float(ps[0])))
                areas.append(float(ps[3]) * float(ps[4]))
        if not areas:
            continue
        if mode == "small" and len(areas) >= 3 and np.median(areas) < 0.01:
            cands.append((len(set(clss)), len(areas), ip))
        elif mode == "complex" and len(set(clss)) >= 2 and len(areas) >= 4:
            cands.append((len(set(clss)), len(areas), ip))
    # Sort deterministically by class diversity then moderate count (pick evenly spaced)
    cands.sort(key=lambda x: (-x[0], abs(x[1] - 8), x[2].name))
    if len(cands) <= n:
        return [c[2] for c in cands]
    step = max(1, len(cands) // (n + 1))
    return [cands[min(len(cands) - 1, i * step)][2] for i in range(n)]


def plot_qual_det_grid(stem: str, rows_spec: list[tuple[str, Path]]):
    apply_paper_style(8.5)
    n_rows = len(rows_spec)
    fig, axes = plt.subplots(n_rows, 3, figsize=(11.5, 3.0 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]
    models_cache = {}
    for ri, (sub, ip) in enumerate(rows_spec):
        if sub not in models_cache:
            m_b = YOLO(str(R1_ROOT / sub / "yolov12s_base" / "weights" / "best.pt")).model.cuda().fuse().eval().half()
            m_o = YOLO(str(R1_ROOT / sub / "dbms_ours" / "weights" / "best.pt")).model.cuda().fuse().eval().half()
            models_cache[sub] = (m_b, m_o, load_names(sub))
        m_b, m_o, names = models_cache[sub]
        img = np.array(Image.open(ip).convert("RGB"))
        h, w = img.shape[:2]
        gb, gc = load_gt_boxes(DS_ROOT / sub / "test" / "labels" / f"{ip.stem}.txt", w, h)
        bb, bc, bcl = predict_det_orig(m_b, img, conf=0.25)
        ob, oc, ocl = predict_det_orig(m_o, img, conf=0.25)
        panels = [
            (draw_boxes_rgb(img, gb, gc, names), f"{sub} — Ground Truth ({ip.name})"),
            (draw_boxes_rgb(img, bb, bcl, names, scores=bc), f"YOLOv12-s ({len(bb)} det, conf≥0.25)"),
            (draw_boxes_rgb(img, ob, ocl, names, scores=oc), f"DBM-s ({len(ob)} det, conf≥0.25)"),
        ]
        for ci, (vis, title) in enumerate(panels):
            ax = axes[ri, ci]
            ax.imshow(vis)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(title, fontsize=8.0, fontweight="bold" if ci == 2 else "normal", pad=3)

    for mb, mo, _ in models_cache.values():
        del mb, mo
    torch.cuda.empty_cache()
    plt.tight_layout(w_pad=0.35, h_pad=0.6)
    save_paper_figure(fig, stem, FIG_DIR, formats=("png",), dpi=600)
    plt.close(fig)
    print(f"[OK] Saved {stem}.png")


# -------------------------------------------------------------------------
# Fig. 13: Segmentation Qualitative + L2 Feature Activation Heatmap + Legend
# -------------------------------------------------------------------------
def plot_fig13_seg_vis():
    apply_paper_style(8.5)
    rows_spec = []
    for sub in ("DBM-Conseg", "DBM-Stlseg"):
        img_dir = DS_ROOT / sub / "test" / "images"
        lbl_dir = DS_ROOT / sub / "test" / "labels"
        cands = []
        for ip in sorted(img_dir.iterdir()):
            if ip.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            lp = lbl_dir / f"{ip.stem}.txt"
            if not lp.exists():
                continue
            clss = [int(float(l.split()[0])) for l in lp.read_text(encoding="utf-8").splitlines() if len(l.split()) >= 7]
            if len(clss) >= 2:
                cands.append((len(set(clss)), len(clss), ip))
        cands.sort(key=lambda x: (-x[0], abs(x[1] - 5), x[2].name))
        for k in range(min(2, len(cands))):
            rows_spec.append((sub, cands[k * max(1, len(cands) // 4)][2]))

    fig, axes = plt.subplots(len(rows_spec), 4, figsize=(13.8, 2.9 * len(rows_spec)))
    models_cache = {}
    for ri, (sub, ip) in enumerate(rows_spec):
        if sub not in models_cache:
            m_b = YOLO(str(R1_ROOT / sub / "yolov12s_base" / "weights" / "best.pt")).model.cuda().fuse().eval().half()
            m_o = YOLO(str(R1_ROOT / sub / "dbms_ours" / "weights" / "best.pt")).model.cuda().fuse().eval().half()
            models_cache[sub] = (m_b, m_o, load_names(sub))
        m_b, m_o, names = models_cache[sub]
        img = np.array(Image.open(ip).convert("RGB"))
        h, w = img.shape[:2]
        polys, gcls = load_gt_polys(DS_ROOT / sub / "test" / "labels" / f"{ip.stem}.txt", w, h)
        gt_masks = []
        for poly in polys:
            m = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(m, [poly], 1)
            gt_masks.append(m.astype(bool))
        gt_vis = overlay_masks_rgb(img, gt_masks, gcls)

        padded, r, pl, pt = letterbox_rgb(img, 640)
        x = torch.from_numpy(np.ascontiguousarray(padded)).permute(2, 0, 1).unsqueeze(0).cuda().half() / 255.0

        def run_seg(mdl):
            # Capture pre-head proto feature map for clean interpretable activation heatmap
            with torch.no_grad():
                out = mdl(x)
            preds_raw, protos = out[0], out[1]
            if isinstance(protos, (list, tuple)):
                protos = protos[-1]
            if isinstance(protos, dict):
                protos = protos["proto"]
            det = non_max_suppression(preds_raw, conf_thres=0.25, iou_thres=0.5, nc=len(names), max_det=100)[0]
            if det.shape[0] == 0:
                return img.copy(), np.zeros((h, w), dtype=np.float32)
            p_box = det[:, :4].float().clamp(0, 640)
            p_cls = det[:, 5].long().cpu().numpy()
            coeffs = det[:, 6:].float()
            proto = protos[0].float()
            m_up = process_mask(proto, coeffs, p_box, (640, 640), upsample=True).float().cpu().numpy()
            # Crop pad back to orig (h, w)
            nw, nh = int(round(w * r)), int(round(h * r))
            unpad = [cv2.resize(mm[pt:pt+nh, pl:pl+nw], (w, h), interpolation=cv2.INTER_NEAREST) > 0.5 for mm in m_up]
            vis = overlay_masks_rgb(img, unpad, p_cls)
            # L2-norm activation map of prototype tensor (32, 160, 160) -> transparent reproducible heatmap
            act = torch.linalg.vector_norm(proto, ord=2, dim=0).cpu().numpy()
            act = act[int(pt/4):int((pt+nh)/4), int(pl/4):int((pl+nw)/4)]
            act = cv2.resize(act, (w, h), interpolation=cv2.INTER_LINEAR)
            act = (act - act.min()) / max(act.max() - act.min(), 1e-6)
            return vis, act

        vis_b, _ = run_seg(m_b)
        vis_o, act_o = run_seg(m_o)
        hm_bgr = cv2.applyColorMap((act_o * 255).astype(np.uint8), cv2.COLORMAP_JET)
        hm_rgb = cv2.cvtColor(hm_bgr, cv2.COLOR_BGR2RGB)
        hm_overlay = np.clip(img.astype(np.float32) * 0.5 + hm_rgb.astype(np.float32) * 0.5, 0, 255).astype(np.uint8)

        row_imgs = [
            (gt_vis, f"{sub} — GT ({ip.name})"),
            (vis_b, "YOLOv12-s-seg (conf≥0.25)"),
            (vis_o, "DBM-s-seg (conf≥0.25)"),
            (hm_overlay, "DBM-s-seg Proto L2 Heatmap"),
        ]
        for ci, (vi, ti) in enumerate(row_imgs):
            ax = axes[ri, ci]
            ax.imshow(vi)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(ti, fontsize=7.8, fontweight="bold" if ci == 2 else "normal", pad=3)

    # Add explicit class color legend strip at bottom (addresses R3!)
    leg_patches = []
    for sub, prefix in [("DBM-Conseg", "Con"), ("DBM-Stlseg", "Stl")]:
        nm = load_names(sub)
        for cid, cname in nm.items():
            leg_patches.append(patches.Patch(color=CLASS_COLORS_HEX[cid % len(CLASS_COLORS_HEX)], label=f"{prefix}: {cname}"))
    fig.legend(handles=leg_patches, loc="lower center", ncol=4, fontsize=7.5, frameon=True, bbox_to_anchor=(0.5, -0.02))

    for mb, mo, _ in models_cache.values():
        del mb, mo
    torch.cuda.empty_cache()
    plt.tight_layout(rect=(0, 0.05, 1, 1), w_pad=0.3, h_pad=0.55)
    save_paper_figure(fig, "Fig.13_Seg_Vis_v2", FIG_DIR, formats=("png",), dpi=600)
    plt.close(fig)
    print("[OK] Saved Fig.13_Seg_Vis_v2.png")


# -------------------------------------------------------------------------
# Fig. 14: Nanjing 4th Bridge Quantitative + Qualitative Field Evaluation
# -------------------------------------------------------------------------
def plot_fig14_nj4():
    apply_paper_style(8.5)
    # Show 2 representative NJ4 images (Comp/Stl/Con) + quantitative P/R/F1 bar chart!
    nj4_map = {
        "DBM-Comp": {0: (0, "Normal"), 1: (1, "Loose"), 2: (3, "Rust"), 4: (4, "Broken cable")},
        "DBM-Stl": {6: (0, "Failure"), 7: (1, "Peeling"), 3: (2, "Corrosion"), 9: (2, "Corrosion")},
        "DBM-Con": {10: (0, "Crack"), 5: (1, "Peeling"), 8: (3, "Hole")},
    }
    examples = [
        ("DBM-Comp", NJ4_ROOT / "DJI_20260401114139_0431_V.JPG"),
        ("DBM-Stl", NJ4_ROOT / "DJI_20260401114909_0495_V.JPG"),
    ]
    fig = plt.figure(figsize=(12.8, 6.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.05], height_ratios=[1, 1], wspace=0.14, hspace=0.22)

    for ri, (sub, ip) in enumerate(examples):
        names = load_names(sub)
        m_b = YOLO(str(R1_ROOT / sub / "yolov12s_base" / "weights" / "best.pt")).model.cuda().fuse().eval().half()
        m_o = YOLO(str(R1_ROOT / sub / "dbms_ours" / "weights" / "best.pt")).model.cuda().fuse().eval().half()
        img = np.array(Image.open(ip).convert("RGB"))
        h, w = img.shape[:2]
        # Downscale cleanly for display speed
        bb, bc, bcl = predict_det_orig(m_b, img, conf=0.25)
        ob, oc, ocl = predict_det_orig(m_o, img, conf=0.25)
        # Filter GT to mapped subset classes
        gb, gc = [], []
        tp_p = NJ4_ROOT / "label" / "txt" / f"{ip.stem}.txt"
        for line in tp_p.read_text(encoding="utf-8").splitlines():
            ps = line.strip().split()
            if len(ps) >= 5 and int(ps[0]) in nj4_map[sub]:
                tc, _ = nj4_map[sub][int(ps[0])]
                cx, cy, bw, bh = map(float, ps[1:5])
                gb.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
                gc.append(tc)
        gb = np.array(gb, dtype=np.float32).reshape(-1, 4)
        gc = np.array(gc, dtype=int)

        vis_gt = cv2.resize(draw_boxes_rgb(img, gb, gc, names, lw=6), (960, int(960 * h / w)))
        vis_b = cv2.resize(draw_boxes_rgb(img, bb, bcl, names, scores=bc, lw=6), (960, int(960 * h / w)))
        vis_o = cv2.resize(draw_boxes_rgb(img, ob, ocl, names, scores=oc, lw=6), (960, int(960 * h / w)))

        # Use left two cols for YOLOv12-s vs DBM-s (show GT count in label)
        for ci, (vi, ti) in enumerate([
            (vis_b, f"({chr(97 + ri*2)}) {sub}: YOLOv12-s ({len(bb)} det, GT={len(gb)})"),
            (vis_o, f"({chr(98 + ri*2)}) {sub}: DBM-s ({len(ob)} det, GT={len(gb)})"),
        ]):
            ax = fig.add_subplot(gs[ri, ci])
            ax.imshow(vi)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(ti, fontsize=8.0, fontweight="bold" if ci == 1 else "normal", pad=3)
        del m_b, m_o
        torch.cuda.empty_cache()

    # Right column: quantitative bar chart from nj4_field_eval_metrics.csv (conf=0.25)
    ax_q = fig.add_subplot(gs[:, 2])
    style_axes(ax_q)
    rows = list(csv.DictReader(open(EVAL_DIR / "nj4_field_eval_metrics.csv", "r", encoding="utf-8-sig")))
    sub_order = ["DBM-Comp", "DBM-Stl", "DBM-Con"]
    f1_base, f1_ours, r_base, r_ours = [], [], [], []
    for s in sub_order:
        rb = [r for r in rows if r["Subset"] == s and r["Model"] == "yolov12s_base" and float(r["Conf_Thr"]) == 0.25][0]
        ro = [r for r in rows if r["Subset"] == s and r["Model"] == "dbms_ours" and float(r["Conf_Thr"]) == 0.25][0]
        f1_base.append(float(rb["F1_pct"]))
        f1_ours.append(float(ro["F1_pct"]))
        r_base.append(float(rb["Recall_pct"]))
        r_ours.append(float(ro["Recall_pct"]))
    x = np.arange(len(sub_order))
    bw = 0.20
    ax_q.bar(x - 1.5*bw, f1_base, bw, color="#9AA5B1", label="YOLOv12-s F1")
    ax_q.bar(x - 0.5*bw, f1_ours, bw, color=DBM_PALETTE["accent"], label="DBM-s F1")
    ax_q.bar(x + 0.5*bw, r_base, bw, color="#E2B4BD", label="YOLOv12-s Recall")
    ax_q.bar(x + 1.5*bw, r_ours, bw, color=DBM_PALETTE["stl"], label="DBM-s Recall")
    for xi, vals in enumerate(zip(f1_base, f1_ours, r_base, r_ours)):
        for offset, v in zip([-1.5*bw, -0.5*bw, 0.5*bw, 1.5*bw], vals):
            ax_q.text(xi + offset, v + 0.7, f"{v:.1f}", ha="center", va="bottom", fontsize=6.4)
    ax_q.set_xticks(x)
    ax_q.set_xticklabels(["DBM-Comp\n(GT=64)", "DBM-Stl\n(GT=67)", "DBM-Con\n(GT=13)"])
    ax_q.set_ylim(0, 44)
    ax_q.set_ylabel("Percentage (%)")
    panel_label(ax_q, "(e) NJ4 Field Quantitative (conf=0.25)", y=1.02, size=8.8)
    ax_q.legend(loc="upper right", fontsize=7.0)

    save_paper_figure(fig, "Fig.14_NJ4_Field_v2", FIG_DIR, formats=("png",), dpi=600)
    plt.close(fig)
    print("[OK] Saved Fig.14_NJ4_Field_v2.png")


# -------------------------------------------------------------------------
# Fig. 15: Efficiency Pareto (FPS vs mAP) & 3-Seed Robustness Summary
# -------------------------------------------------------------------------
def plot_fig15_pareto_and_seeds():
    apply_paper_style(8.5)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0))

    # Left: FPS vs Box mAP@0.50 on DBM-Comp (real-time Pareto)
    all_rows = list(csv.DictReader(open(EVAL_DIR / "test_eval_all_models.csv", "r", encoding="utf-8-sig")))
    spd_rows = list(csv.DictReader(open(EVAL_DIR / "speed_benchmark_rtx5080_fp16.csv", "r", encoding="utf-8-sig")))
    spd_stl = {r["Model"]: r for r in spd_rows if r["Subset"] == "DBM-Stl"}
    spd_comp = {r["Model"]: r for r in spd_rows if r["Subset"] == "DBM-Comp"}

    ax1 = axes[0]
    style_axes(ax1)
    comp_models = ["yolov12s_base", "yolov9s", "yolov10s", "yolo11s", "dfine_s", "rtdetrv2_r18vd", "abl_fapn_v2", "dbms_ours"]
    labels_pretty = {
        "yolov12s_base": "YOLOv12-s", "yolov9s": "YOLOv9-s", "yolov10s": "YOLOv10-s", "yolo11s": "YOLO11-s",
        "dfine_s": "D-FINE-S", "rtdetrv2_r18vd": "RT-DETRv2-R18vd", "abl_fapn_v2": "FaPN-v2", "dbms_ours": "DBM-s (Ours)"
    }
    for m in comp_models:
        row = [r for r in all_rows if r["subset"] == "DBM-Comp" and r["model"] == m and r["seed"] == "42"][0]
        sp = spd_comp.get(m, spd_stl.get(m))
        fps = float(sp["FPS_FP16_bs1"])
        ap = float(row["Box_mAP50"])
        pm = float(sp["Params_M"])
        is_ours = (m == "dbms_ours")
        ax1.scatter(fps, ap, s=pm * 24, color=DBM_PALETTE["stl"] if is_ours else DBM_PALETTE["accent"],
                    edgecolors="black" if is_ours else "white", linewidths=1.3 if is_ours else 0.7, zorder=4 if is_ours else 3, alpha=0.92)
        dy = 0.65 if m not in ("yolov12s_base", "yolov10s") else -1.1
        dx = -4 if m == "yolo11s" else 0
        ax1.text(fps + dx, ap + dy, f"{labels_pretty[m]}\n({pm:.1f}M)", ha="center", va="bottom" if dy > 0 else "top",
                 fontsize=6.5, fontweight="bold" if is_ours else "normal")
    ax1.set_xlabel("Inference Speed on RTX 5080 (FPS, FP16, batch=1)")
    ax1.set_ylabel("DBM-Comp Test Box mAP@0.50 (%)")
    ax1.set_ylim(46.0, 67.5)
    ax1.set_xlim(25, 155)
    panel_label(ax1, "(a) Accuracy–Speed Trade-off (DBM-Comp)", y=1.03, size=9.2)

    # Right: 3-seed mean +/- SD across 4 subsets (Box & Mask mAP@0.50)
    ax2 = axes[1]
    style_axes(ax2)
    t_rows = list(csv.DictReader(open(EVAL_DIR / "test_eval_3seed_stats.csv", "r", encoding="utf-8-sig")))
    cats = [
        ("DBM-Stl", "Box_mAP50", "Stl\nBox"),
        ("DBM-Comp", "Box_mAP50", "Comp\nBox"),
        ("DBM-Stlseg", "Mask_mAP50", "Stlseg\nMask"),
        ("DBM-Conseg", "Box_mAP50", "Conseg\nBox***"),
        ("DBM-Conseg", "Mask_mAP50", "Conseg\nMask"),
        ("DBM-Conseg", "mclDice", "Conseg\nclDice"),
    ]
    bm, bs, om, os_ = [], [], [], []
    for s, met, _ in cats:
        r = [x for x in t_rows if x["subset"] == s and x["metric"] == met][0]
        bm.append(float(r["base_mean"])); bs.append(float(r["base_sd"]))
        om.append(float(r["ours_mean"])); os_.append(float(r["ours_sd"]))
    x = np.arange(len(cats))
    bw = 0.34
    ax2.bar(x - bw/2, bm, bw, yerr=bs, capsize=2.8, color="#8D99AE", label="YOLOv12-s (3 seeds)")
    ax2.bar(x + bw/2, om, bw, yerr=os_, capsize=2.8, color=DBM_PALETTE["con"], label="DBM-s (3 seeds)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([c[2] for c in cats], fontsize=7.5)
    ax2.set_ylabel("Test Score (%)")
    ax2.set_ylim(0, 95)
    ax2.legend(loc="upper left", fontsize=7.5)
    panel_label(ax2, "(b) 3-Seed Mean ± SD (Test Split, *** p=0.0014)", y=1.03, size=9.2)

    plt.tight_layout(w_pad=1.6)
    save_paper_figure(fig, "Fig.15_Pareto_3Seed_v2", FIG_DIR, formats=("png",), dpi=600)
    plt.close(fig)
    print("[OK] Saved Fig.15_Pareto_3Seed_v2.png")


def main():
    print("=== Generating all 600 DPI v2 figures ===")
    plot_fig10_convergence()
    plot_fig9_pr_and_cm()
    small_rows = [("DBM-Comp", ip) for ip in pick_qual_images("DBM-Comp", "small", 2)] + [
        ("DBM-Stl", ip) for ip in pick_qual_images("DBM-Stl", "small", 1)
    ]
    plot_qual_det_grid("Fig.11_SmallObj_Vis_v2", small_rows)
    complex_rows = [("DBM-Con", ip) for ip in pick_qual_images("DBM-Con", "complex", 2)] + [
        ("DBM-Stl", ip) for ip in pick_qual_images("DBM-Stl", "complex", 1)
    ]
    plot_qual_det_grid("Fig.12_ComplexBg_Vis_v2", complex_rows)
    plot_fig13_seg_vis()
    plot_fig14_nj4()
    plot_fig15_pareto_and_seeds()
    print("=== ALL v2 FIGURES GENERATED SUCCESSFULLY ===")


if __name__ == "__main__":
    main()
