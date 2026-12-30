#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Browser click-fix workbench for missed watermarks (fix_missed_gui.py v2.0 - Web Workbench)

Zero-dependency local web UI built on Python stdlib (http.server) + HTML5 Canvas.
Opens automatically in your default browser and works standalone or mounted inside batch_web.py.

Core features:
  1. Lossless canvas with outer margin (default 120px so stamp centers can be dragged off-edge
     for clipped corner watermarks), cursor-anchored zoom (0.5x-8x), Space/middle-drag pan, HiDPI.
  2. Four tools: Stamp (1) / Brush (2) / Rect (3) / Pan (4); right-drag paints in Stamp mode.
  3. Queue mode (QUEUE): accumulate multiple stamps, strokes, and rects on a green mask overlay,
     then press Space to run a single batched LaMa inpaint pass.
  4. Sparse-core auto-fit & flat-patch variance guard: matches remove_watermark_batch.py v3+.
  5. Before/after compare: hold \\ or toggle split slider; + Crop Stamp extracts a transparent
     RGBA PNG directly from the original image into stamps/.
  6. 1:1 local crop with BORDER_REPLICATE padding, multi-step undo/redo (Z/Y), mask-only composite.
  7. Local-only security: binds to 127.0.0.1 with random X-Token CSRF protection; auto-enables
     --save-copy when targeting an input/ directory.

Dependencies: pip install opencv-python numpy pillow
Optional:     pip install "torch<=2.15.0" simple-lama-inpainting

Examples:
  # Open ./output and launch browser workbench (S overwrites in place)
  python fix_missed_gui.py

  # Fix a single image with a locked template
  python fix_missed_gui.py ./output/photo.png --stamp ./stamps/example_stamp.png

  # Save as *_fixed.png without overwriting originals
  python fix_missed_gui.py ./input/photo.jpg --stamp ./stamps/example_stamp.png --save-copy

  # Fast OpenCV Telea mode / custom port / no auto-open
  python fix_missed_gui.py --cleanup telea --port 8765 --no-browser
"""

from __future__ import annotations

import argparse
import base64
import gc
import json
import re
import secrets
import tempfile
import threading
import time
import urllib.parse
import webbrowser
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class StampTemplate:
    name: str
    path: Path
    mask: np.ndarray
    desc: str
    fill_ratio: float
    core_bbox: Optional[Tuple[int, int, int, int]] = None


# ---------------------------------------------------------------------------
# Basic I/O and image processing helpers
# ---------------------------------------------------------------------------

def imread_unicode(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, flags) if data.size > 0 else None
    except OSError:
        return None


def imwrite_unicode(path: str | Path, img: np.ndarray) -> bool:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".png"
    params: List[int] = []
    if ext in {".jpg", ".jpeg"}:
        params = [cv2.IMWRITE_JPEG_QUALITY, 95]
    elif ext == ".webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, 95]
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def encode_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("PNG encode failed")
    return buf.tobytes()


def encode_png_fast(img: np.ndarray) -> bytes:
    """Fast lossless PNG encoding (compression level 1) for local HTTP canvas previews."""
    ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError("PNG encode failed")
    return buf.tobytes()


def decode_mask_png(data: bytes, target_shape: Tuple[int, int]) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    m = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if m is None:
        return np.zeros(target_shape, dtype=np.uint8)
    if m.ndim == 3:
        m = m[:, :, 3] if m.shape[2] == 4 else cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
    H, W = target_shape
    if m.shape[:2] != (H, W):
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
    return ((m > 20).astype(np.uint8) * 255)


def clean_path_str(raw: str) -> str:
    s = raw.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in {'"', "'"}:
        s = s[1:-1].strip()
    return s


def rotate_expand(arr: np.ndarray, angle_deg: float) -> np.ndarray:
    if abs(angle_deg) < 1e-3:
        return arr
    h, w = arr.shape[:2]
    rad = np.deg2rad(angle_deg)
    cos_a, sin_a = abs(float(np.cos(rad))), abs(float(np.sin(rad)))
    nw = max(1, int(np.ceil(w * cos_a + h * sin_a)))
    nh = max(1, int(np.ceil(w * sin_a + h * cos_a)))
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -angle_deg, 1.0)
    M[0, 2] += nw / 2.0 - w / 2.0
    M[1, 2] += nh / 2.0 - h / 2.0
    return cv2.warpAffine(arr, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0.0)


def trim_nonzero(m: np.ndarray, thr: float = 0.14, pad: int = 2) -> np.ndarray:
    ys, xs = np.where(m > thr)
    if len(xs) == 0:
        return m
    y1, y2 = max(0, int(ys.min()) - pad), min(m.shape[0], int(ys.max()) + pad + 1)
    x1, x2 = max(0, int(xs.min()) - pad), min(m.shape[1], int(xs.max()) + pad + 1)
    return m[y1:y2, x1:x2]


def find_dense_core_bbox(m: np.ndarray, thr: float = 0.14, pad: int = 4) -> Optional[Tuple[int, int, int, int]]:
    b = (m > thr).astype(np.uint8)
    row_e = b.sum(axis=1)
    col_e = b.sum(axis=0)
    if int(row_e.max()) < 6 or int(col_e.max()) < 6:
        return None
    r_thr = max(5, int(round(row_e.max() * 0.25)))
    c_thr = max(5, int(round(col_e.max() * 0.25)))
    ys = np.where(row_e >= r_thr)[0]
    xs = np.where(col_e >= c_thr)[0]
    if len(ys) < 6 or len(xs) < 6:
        return None
    h, w = m.shape
    x1, y1 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
    x2, y2 = min(w, int(xs.max()) + pad + 1), min(h, int(ys.max()) + pad + 1)
    if (x2 - x1) * (y2 - y1) >= 0.45 * h * w:
        return None
    return (x1, y1, x2, y2)


def signed_highpass(gray: np.ndarray, sigma: float = 5.0) -> np.ndarray:
    g = gray.astype(np.float32)
    return g - cv2.GaussianBlur(g, (0, 0), sigma)


def build_padded_hp(m: np.ndarray, sigma: float) -> np.ndarray:
    p = max(8, int(round(sigma * 3.0)))
    mp = cv2.copyMakeBorder(m.astype(np.float32), p, p, p, p, cv2.BORDER_CONSTANT, value=0.0)
    hp = mp - cv2.GaussianBlur(mp, (0, 0), sigma)
    return hp[p:-p, p:-p]


def eval_template_safe(
    hp_img: np.ndarray,
    tpl: np.ndarray,
    sigma: float,
    min_patch_std: float = 2.0,
) -> Tuple[float, Tuple[int, int]]:
    tpl_hp = build_padded_hp(tpl, sigma=sigma)
    th, tw = tpl_hp.shape
    if th >= hp_img.shape[0] or tw >= hp_img.shape[1] or float(np.std(tpl_hp)) < 1e-5:
        return -1.0, (0, 0)
    res = cv2.matchTemplate(hp_img, tpl_hp, cv2.TM_CCOEFF_NORMED)
    k = (tw, th)
    mu = cv2.boxFilter(hp_img, cv2.CV_32F, k, anchor=(0, 0), normalize=True, borderType=cv2.BORDER_CONSTANT)
    mu2 = cv2.boxFilter(hp_img * hp_img, cv2.CV_32F, k, anchor=(0, 0), normalize=True, borderType=cv2.BORDER_CONSTANT)
    rh, rw = res.shape
    var = np.maximum(mu2[:rh, :rw] - mu[:rh, :rw] * mu[:rh, :rw], 0.0)
    res = np.where(var >= (min_patch_std * min_patch_std), res, -1.0)
    _, mx, _, loc = cv2.minMaxLoc(res)
    return float(mx), (int(loc[0]), int(loc[1]))


def load_stamp_template(stamp_path: Path) -> StampTemplate:
    raw = imread_unicode(stamp_path, flags=cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Unable to read watermark template: {stamp_path}")

    raw_shape = f"{raw.shape[1]}x{raw.shape[0]}"
    if raw.ndim == 3 and raw.shape[2] == 4:
        alpha = raw[:, :, 3].astype(np.float32) / 255.0
        if float(alpha.min()) < 0.90 and float(alpha.max()) > 0.15:
            m = np.clip(alpha, 0.0, 1.0)
            m[m < 0.08] = 0.0
            m = trim_nonzero(m, thr=0.12, pad=2)
            fill_r = float((m > 0.14).mean())
            cb = find_dense_core_bbox(m) if fill_r < 0.08 else None
            cb_desc = f", core={cb[2]-cb[0]}x{cb[3]-cb[1]}" if cb else ""
            return StampTemplate(stamp_path.stem, stamp_path, m, f"raw={raw_shape} (RGBA{cb_desc})", fill_r, cb)
        raw = raw[:, :, :3]

    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.float32) if raw.ndim == 3 else raw.astype(np.float32)
    k_size = max(7, int(round(min(gray.shape[:2]) * 0.28)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    bg_open = cv2.morphologyEx(gray.astype(np.uint8), cv2.MORPH_OPEN, kernel).astype(np.float32)
    diff_open = gray - bg_open
    diff_pct = gray - float(np.percentile(gray, 25))

    h, w = gray.shape
    border_mask = np.zeros((h, w), dtype=bool)
    b = max(1, min(3, h // 10, w // 10))
    border_mask[:b, :] = True
    border_mask[-b:, :] = True
    border_mask[:, :b] = True
    border_mask[:, -b:] = True

    def norm_diff(d: np.ndarray) -> np.ndarray:
        hi = float(np.percentile(d, 99.2))
        if hi < 12.0:
            return np.zeros_like(d)
        m = np.clip(d / hi, 0.0, 1.0)
        m[m < 0.14] = 0.0
        return m

    m_open = norm_diff(diff_open)
    m_pct = norm_diff(diff_pct)
    if float(m_open.max()) == 0.0 and float(m_pct.max()) == 0.0:
        raise ValueError(f"Template contrast is too low: {stamp_path.name}")

    noise_open = float(np.mean(m_open[border_mask]))
    noise_pct = float(np.mean(m_pct[border_mask]))
    if noise_open <= noise_pct + 0.02 and float(m_open.max()) > 0.5:
        m, mode = m_open, "morph-open"
    else:
        m, mode = m_pct, "percentile"

    bin_m = (m > 0.16).astype(np.uint8)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(bin_m)
    keep = np.zeros_like(bin_m, dtype=bool)
    for i in range(1, n_lbl):
        if stats[i, cv2.CC_STAT_AREA] >= 3:
            keep |= (labels == i)
    if np.any(keep):
        m = np.where(cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0, m, 0.0)

    m = trim_nonzero(m, thr=0.14, pad=2)
    if m.shape[0] < 6 or m.shape[1] < 6:
        raise ValueError(f"Extracted template region is too small: {stamp_path.name}")
    fill_r = float((m > 0.14).mean())
    cb = find_dense_core_bbox(m) if fill_r < 0.08 else None
    cb_desc = f", core={cb[2]-cb[0]}x{cb[3]-cb[1]}" if cb else ""
    return StampTemplate(stamp_path.stem, stamp_path, m, f"raw={raw_shape} ({mode}{cb_desc})", fill_r, cb)


def transform_stamp(stamp: np.ndarray, scale: float, angle_deg: float) -> np.ndarray:
    sh, sw = stamp.shape
    nw = max(8, int(round(sw * scale)))
    nh = max(8, int(round(sh * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    rs = cv2.resize(stamp, (nw, nh), interpolation=interp)
    if abs(angle_deg) >= 0.05:
        rs = trim_nonzero(rotate_expand(rs, angle_deg), thr=0.06, pad=2)
    return np.clip(rs, 0.0, 1.0)


def stamp_to_binary_mask(
    tpl: np.ndarray,
    dilate_px: int = 3,
    thr: float = 0.14,
    morph_close: bool = True,
) -> np.ndarray:
    m = (tpl > thr).astype(np.uint8) * 255
    if dilate_px > 0:
        pad = int(dilate_px) + 2
        m = cv2.copyMakeBorder(m, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        k = 2 * int(dilate_px) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        m = cv2.dilate(m, kernel, iterations=1)
    if morph_close:
        ck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ck)
    return m


def _masked_ncc(
    hp_img: np.ndarray,
    tpl: np.ndarray,
    tpl_hp: np.ndarray,
    x: int,
    y: int,
    min_overlap: float = 0.15,
) -> float:
    H, W = hp_img.shape
    th, tw = tpl.shape
    dx1, dy1 = max(0, x), max(0, y)
    dx2, dy2 = min(W, x + tw), min(H, y + th)
    if dx2 <= dx1 or dy2 <= dy1:
        return -1.0
    if ((dx2 - dx1) * (dy2 - dy1)) / float(max(tw * th, 1)) < min_overlap:
        return -1.0
    sx1, sy1 = dx1 - x, dy1 - y
    a = tpl_hp[sy1:sy1 + (dy2 - dy1), sx1:sx1 + (dx2 - dx1)]
    b = hp_img[dy1:dy2, dx1:dx2]
    a_z = a - float(a.mean())
    b_z = b - float(b.mean())
    den = float(np.linalg.norm(a_z) * np.linalg.norm(b_z))
    if den < 1e-5:
        return -1.0
    return float(np.sum(a_z * b_z) / den)


def snap_center_locally(
    img_gray: np.ndarray,
    tpl: np.ndarray,
    cx: int,
    cy: int,
    snap_radius: int = 12,
    min_ncc: float = 0.30,
    min_gain: float = 0.04,
) -> Tuple[int, int, bool, float, float]:
    H, W = img_gray.shape
    th, tw = tpl.shape
    sigma = float(np.clip(th * 0.14, 2.5, 10.0))
    margin = int(round(sigma * 3.0)) + snap_radius + 4
    base_x = int(round(cx - tw / 2.0))
    base_y = int(round(cy - th / 2.0))

    rx1 = max(0, base_x - margin)
    ry1 = max(0, base_y - margin)
    rx2 = min(W, base_x + tw + margin)
    ry2 = min(H, base_y + th + margin)
    if rx2 - rx1 < 8 or ry2 - ry1 < 8:
        return cx, cy, False, -1.0, -1.0

    roi_hp = signed_highpass(img_gray[ry1:ry2, rx1:rx2], sigma=sigma)
    tpl_hp = build_padded_hp(tpl, sigma=sigma)
    lx0, ly0 = base_x - rx1, base_y - ry1

    ncc_click = _masked_ncc(roi_hp, tpl, tpl_hp, lx0, ly0)
    best_sc, best_dx, best_dy = ncc_click, 0, 0

    for dy in range(-snap_radius, snap_radius + 1):
        for dx in range(-snap_radius, snap_radius + 1):
            if dx == 0 and dy == 0:
                continue
            sc = _masked_ncc(roi_hp, tpl, tpl_hp, lx0 + dx, ly0 + dy)
            if sc > best_sc:
                best_sc, best_dx, best_dy = sc, dx, dy

    accept = (best_sc >= min_ncc) and (
        (best_sc - ncc_click >= min_gain) or (ncc_click < min_ncc and best_sc >= min_ncc + 0.05)
    )
    if accept and (best_dx != 0 or best_dy != 0):
        return cx + best_dx, cy + best_dy, True, ncc_click, best_sc
    return cx, cy, False, ncc_click, best_sc


def auto_fit_scale_angle(
    img_gray: np.ndarray,
    stamp_obj: StampTemplate,
    min_scale: float = 0.35,
    max_scale: float = 2.50,
    angle_search: float = 14.0,
) -> Tuple[bool, float, float, float]:
    """Adaptively estimate best (scale, angle) using sparse-core matching and flat-patch variance filtering."""
    H, W = img_gray.shape
    if stamp_obj.core_bbox is not None:
        cx1, cy1, cx2, cy2 = stamp_obj.core_bbox
        match_src = stamp_obj.mask[cy1:cy2, cx1:cx2]
    else:
        match_src = stamp_obj.mask

    hp_cache: Dict[float, np.ndarray] = {}
    best_sc, best_s, best_a = -1.0, 1.0, 0.0

    def eval_one(s: float, a: float) -> float:
        tpl = transform_stamp(match_src, s, a)
        th, tw = tpl.shape
        if th >= H - 4 or tw >= W - 4 or tw < 20 or th < 14:
            return -1.0
        sigma = float(np.clip(th * 0.14, 2.5, 10.0))
        key = round(sigma * 2.0) / 2.0
        if key not in hp_cache:
            hp_cache[key] = signed_highpass(img_gray, sigma=key)
        sc, _ = eval_template_safe(hp_cache[key], tpl, sigma=sigma)
        return sc

    # Sweep all 28 log-spaced scales to avoid stopping at a suboptimal scale
    for s in np.geomspace(max(0.20, min_scale), max(min_scale + 0.05, max_scale), 28):
        sc = eval_one(float(s), 0.0)
        if sc > best_sc:
            best_sc, best_s, best_a = sc, float(s), 0.0

    if best_sc < 0.78 and angle_search > 0:
        for s in (best_s * 0.90, best_s, best_s * 1.10):
            for a in np.arange(-angle_search, angle_search + 0.1, 3.5):
                if abs(a) < 0.5:
                    continue
                sc = eval_one(float(s), float(a))
                if sc > best_sc:
                    best_sc, best_s, best_a = sc, float(s), float(a)

    # Fine refinement
    bs, ba = best_s, best_a
    for k in (0.94, 0.97, 1.00, 1.03, 1.06):
        s = float(np.clip(bs * k, min_scale, max_scale))
        for da in (-2.0, -1.0, 0.0, 1.0, 2.0):
            sc = eval_one(s, ba + da)
            if sc > best_sc:
                best_sc, best_s, best_a = sc, s, ba + da

    return (best_sc >= 0.40), best_s, best_a, best_sc


def paste_mask_at_center(mask_canvas: np.ndarray, patch_mask: np.ndarray, cx: int, cy: int) -> int:
    H, W = mask_canvas.shape
    ph, pw = patch_mask.shape
    x0 = int(round(cx - pw / 2.0))
    y0 = int(round(cy - ph / 2.0))
    dx1, dy1 = max(0, x0), max(0, y0)
    dx2, dy2 = min(W, x0 + pw), min(H, y0 + ph)
    if dx2 <= dx1 or dy2 <= dy1:
        return 0
    sx1, sy1 = dx1 - x0, dy1 - y0
    sub = patch_mask[sy1:sy1 + (dy2 - dy1), sx1:sx1 + (dx2 - dx1)]
    mask_canvas[dy1:dy2, dx1:dx2] = cv2.bitwise_or(mask_canvas[dy1:dy2, dx1:dx2], sub)
    return int(np.count_nonzero(sub))


def _resolve_lama_device(pref: str = "auto") -> str:
    raw = str(pref or "auto").strip().lower()
    if raw in ("", "auto"):
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
            if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                return "mps"
        except Exception:
            pass
        return "cpu"
    if raw == "cpu":
        return "cpu"
    if raw == "cuda" or raw.startswith("cuda:"):
        try:
            import torch
            if not torch.cuda.is_available():
                print(f"[Inpaint] CUDA requested ({raw}) but unavailable; falling back to cpu.")
                return "cpu"
            if ":" in raw:
                idx = int(raw.split(":", 1)[1])
                if idx < 0 or idx >= torch.cuda.device_count():
                    return "cuda:0"
                return f"cuda:{idx}"
            return "cuda"
        except Exception:
            return "cpu"
    if raw == "mps":
        try:
            import torch
            if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                return "mps"
        except Exception:
            pass
        return "cpu"
    return _resolve_lama_device("auto")


def _ensure_lama_loaded(lama_box: List[object], device_pref: str = "auto") -> object:
    import torch
    target = _resolve_lama_device(device_pref)
    cur = lama_box[0]
    if cur is not None:
        c = str(getattr(cur, "device", "")).lower()
        t = target.lower()
        if c == t or (c, t) in (("cuda", "cuda:0"), ("cuda:0", "cuda")):
            return cur
        old_dev = str(getattr(cur, "device", "unknown"))
        lama_box[0] = None
        del cur
        gc.collect()
        if torch.cuda.is_available():
            if old_dev.startswith("cuda:"):
                try:
                    with torch.cuda.device(int(old_dev.split(":", 1)[1])):
                        torch.cuda.empty_cache()
                except Exception:
                    torch.cuda.empty_cache()
            else:
                torch.cuda.empty_cache()
        print(f"[Inpaint] Switching SimpleLama device: {old_dev} -> {target}")
    from simple_lama_inpainting import SimpleLama
    inst = SimpleLama(device=torch.device(target))
    lama_box[0] = inst
    extra = ""
    if target.startswith("cuda") and torch.cuda.is_available():
        idx = int(target.split(":", 1)[1]) if ":" in target else 0
        extra = f" - {torch.cuda.get_device_name(idx)}"
    print(f"[Inpaint] Loaded SimpleLama on {target}{extra} (reused for subsequent clicks)")
    return inst


def inpaint_masked_crop(
    img_bgr: np.ndarray,
    mask_u8: np.ndarray,
    method: str,
    lama_box: List[object],
    context_pad: int = 192,
    min_crop: int = 512,
    edge_pad: int = 32,
    lama_device: str = "auto",
) -> Tuple[np.ndarray, str]:
    ys, xs = np.where(mask_u8 > 0)
    if len(xs) == 0:
        return img_bgr, "empty"

    H, W = img_bgr.shape[:2]
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    cx1 = max(0, x1 - context_pad)
    cy1 = max(0, y1 - context_pad)
    cx2 = min(W, x2 + context_pad)
    cy2 = min(H, y2 + context_pad)

    cw, ch = cx2 - cx1, cy2 - cy1
    if cw < min_crop and W > cw:
        target_w = min(min_crop, W)
        cx1 = max(0, min(W - target_w, cx1 - (target_w - cw) // 2))
        cx2 = cx1 + target_w
    if ch < min_crop and H > ch:
        target_h = min(min_crop, H)
        cy1 = max(0, min(H - target_h, cy1 - (target_h - ch) // 2))
        cy2 = cy1 + target_h

    crop_img = img_bgr[cy1:cy2, cx1:cx2]
    crop_mask = mask_u8[cy1:cy2, cx1:cx2]
    crop_h, crop_w = crop_img.shape[:2]

    pt = edge_pad if (cy1 == 0 and np.any(crop_mask[0, :] > 0)) else 0
    pb = edge_pad if (cy2 == H and np.any(crop_mask[-1, :] > 0)) else 0
    pl = edge_pad if (cx1 == 0 and np.any(crop_mask[:, 0] > 0)) else 0
    pr = edge_pad if (cx2 == W and np.any(crop_mask[:, -1] > 0)) else 0

    if pt or pb or pl or pr:
        work_img = cv2.copyMakeBorder(crop_img, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
        work_mask = cv2.copyMakeBorder(crop_mask, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
    else:
        work_img, work_mask = crop_img, crop_mask

    # Pad to a multiple of 8 to prevent SimpleLama from adding dark borders
    pad_h = (8 - (work_img.shape[0] % 8)) % 8
    pad_w = (8 - (work_img.shape[1] % 8)) % 8
    if pad_h or pad_w:
        work_img_8 = cv2.copyMakeBorder(work_img, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
        work_mask_8 = cv2.copyMakeBorder(work_mask, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
    else:
        work_img_8, work_mask_8 = work_img, work_mask

    used_backend = "telea"
    repaired_crop = None
    if method == "lama":
        try:
            lama = _ensure_lama_loaded(lama_box, lama_device)
            pil_i = Image.fromarray(cv2.cvtColor(work_img_8, cv2.COLOR_BGR2RGB))
            pil_m = Image.fromarray(work_mask_8).convert("L")
            out_arr = cv2.cvtColor(np.array(lama(pil_i, pil_m)), cv2.COLOR_RGB2BGR)
            repaired_crop = out_arr[pt:pt + crop_h, pl:pl + crop_w]
            used_backend = "lama"
        except Exception as e:
            print(f"[Info] LaMa unavailable ({e}); falling back to OpenCV Telea.")

    if repaired_crop is None:
        tmp_rep = cv2.inpaint(work_img, work_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
        repaired_crop = tmp_rep[pt:pt + crop_h, pl:pl + crop_w]

    out = img_bgr.copy()
    sub_out = out[cy1:cy2, cx1:cx2]
    m_bool = crop_mask > 0
    sub_out[m_bool] = repaired_crop[m_bool]
    return out, used_backend


# ---------------------------------------------------------------------------
# Thread-safe workbench state manager
# ---------------------------------------------------------------------------

def _extract_stamp_rgba_from_crop(crop_bgr: np.ndarray, thr: float = 0.14) -> np.ndarray:
    """Extract a transparent RGBA watermark template from a user-drawn crop rectangle."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    bm = np.zeros((h, w), dtype=bool)
    by = max(2, int(round(h * 0.14)))
    bx = max(2, int(round(w * 0.14)))
    bm[:by, :] = True
    bm[-by:, :] = True
    bm[:, :bx] = True
    bm[:, -bx:] = True
    bg_vals = gray[bm]
    bg_med = float(np.median(bg_vals))
    bg_std = float(np.std(bg_vals))
    hi = float(np.percentile(gray, 99.2))
    lo = min(hi - 18.0, bg_med + max(24.0, bg_std * 2.6))
    lo = max(bg_med + 10.0, lo)
    alpha = np.clip((gray - lo) / max(hi - lo, 12.0), 0.0, 1.0)
    mask_u8 = (alpha >= thr).astype(np.uint8)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    clean = np.zeros_like(alpha)
    for i in range(1, n_lbl):
        if int(stats[i, cv2.CC_STAT_AREA]) >= 4:
            clean[labels == i] = alpha[labels == i]
    ys, xs = np.where(clean > 0.02)
    if len(xs) > 0:
        x1 = max(0, int(xs.min()) - 2)
        y1 = max(0, int(ys.min()) - 2)
        x2 = min(w, int(xs.max()) + 3)
        y2 = min(h, int(ys.max()) + 3)
        clean = clean[y1:y2, x1:x2]
    rgba = np.full((clean.shape[0], clean.shape[1], 4), 255, dtype=np.uint8)
    rgba[:, :, 3] = np.round(np.clip(clean, 0.0, 1.0) * 255.0).astype(np.uint8)
    return rgba


class WorkbenchState:
    def __init__(
        self,
        images: List[Path],
        stamps: List[StampTemplate],
        args: argparse.Namespace,
        save_copy: bool,
        out_override: Optional[Path],
        base_input_dir: Optional[Path],
        shared_lama_box: Optional[List[object]] = None,
        stamps_dir: Optional[Path] = None,
        unmatched_file: Optional[Path] = None,
        preferred_name: Optional[str] = None,
    ):
        self.images = images
        self.stamps = stamps
        self.args = args
        self.save_copy = save_copy
        self.out_override = out_override
        self.base_input_dir = base_input_dir
        self.stamps_dir = stamps_dir or (Path.cwd() / "stamps")
        self.unmatched_file = unmatched_file
        self.token = secrets.token_hex(16)
        self.lock = threading.Lock()
        self.lama_box: List[object] = shared_lama_box if shared_lama_box is not None else [None]

        self.unmatched_set: set[str] = set()
        self.uploads_dir = Path(tempfile.gettempdir()) / "watermark_fix_uploads"
        self.uploaded_paths: set[str] = set()
        self._load_unmatched_locked()

        self.img_idx = 0
        self.orig_img: np.ndarray = np.full((64, 64, 3), 24, dtype=np.uint8)
        self.curr_img: np.ndarray = self.orig_img.copy()
        self.curr_gray: np.ndarray = cv2.cvtColor(self.orig_img, cv2.COLOR_BGR2GRAY)
        self.undo_stack: List[np.ndarray] = []
        self.redo_stack: List[np.ndarray] = []
        self.dirty_set: set[int] = set()
        self.saved_set: set[int] = set()
        self.version = 0
        self._curr_png_cache: Tuple[int, bytes, str] = (-1, b"", "image/png")
        self._orig_png_cache: Tuple[int, bytes, str] = (-1, b"", "image/png")
        self._curr_matches_orig = True
        self._mask_cache: Dict[Tuple[int, float, float, int, bool], Tuple[bytes, int, int]] = {}
        self._stamp_thumb_cache: Dict[int, str] = {}
        self._thumb_cache: Dict[int, bytes] = {}
        self._img_sigs: Dict[str, Tuple[float, int]] = {}
        self._img_revs: Dict[int, int] = {}
        self.thumb_rev = 1
        self.last_backend = args.cleanup
        self.shutdown_event = threading.Event()

        for i, p in enumerate(self.images):
            self._img_revs[i] = 1
            self._img_sigs[str(p.resolve())] = self._stat_sig(p)

        if self.images:
            init_idx = self._find_image_idx_locked(preferred_name) if preferred_name else 0
            self._load_image_locked(init_idx)

    @staticmethod
    def _stat_sig(p: Path) -> Tuple[float, int]:
        try:
            st = p.stat()
            return (st.st_mtime, st.st_size)
        except OSError:
            return (0.0, 0)

    def _load_unmatched_locked(self) -> None:
        self.unmatched_set.clear()
        candidates: List[Path] = []
        if self.unmatched_file is not None:
            candidates.append(self.unmatched_file)
        if self.base_input_dir is not None:
            candidates.append(self.base_input_dir.parent / "debug" / "_unmatched.txt")
            candidates.append(self.base_input_dir / "_unmatched.txt")
        for um_file in candidates:
            if um_file.exists():
                for line in um_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.strip():
                        self.unmatched_set.add(line.split("\t", 1)[0].strip().replace("\\", "/"))
                break

    def reload_files(
        self,
        images: List[Path],
        stamps: List[StampTemplate],
        base_input_dir: Optional[Path] = None,
        preferred_name: Optional[str] = None,
        unmatched_file: Optional[Path] = None,
    ) -> None:
        with self.lock:
            cur_name = preferred_name
            if not cur_name and self.images and 0 <= self.img_idx < len(self.images):
                cur_name = self._rel_name(self.images[self.img_idx])
            kept_uploads: List[Path] = []
            seen_res = {str(p.resolve()) for p in images}
            for old_p in self.images:
                rp = str(old_p.resolve())
                if rp in self.uploaded_paths and rp not in seen_res and old_p.is_file():
                    kept_uploads.append(old_p)
                    seen_res.add(rp)
            self.images = list(images) + kept_uploads
            self.stamps = stamps
            if base_input_dir is not None:
                self.base_input_dir = base_input_dir
            if unmatched_file is not None:
                self.unmatched_file = unmatched_file
            self._load_unmatched_locked()
            self._mask_cache.clear()
            self._stamp_thumb_cache.clear()
            self._thumb_cache.clear()
            self._img_sigs.clear()
            self._img_revs.clear()
            for i, p in enumerate(self.images):
                self._img_revs[i] = 1
                self._img_sigs[str(p.resolve())] = self._stat_sig(p)
            self.thumb_rev += 1
            self.dirty_set.clear()
            if not self.images:
                self.img_idx = 0
                self.orig_img = np.full((64, 64, 3), 24, dtype=np.uint8)
                self.curr_img = self.orig_img.copy()
                self.curr_gray = cv2.cvtColor(self.orig_img, cv2.COLOR_BGR2GRAY)
                self.undo_stack.clear()
                self.redo_stack.clear()
                self.version += 1
                self._curr_png_cache = (-1, b"", "image/png")
                self._orig_png_cache = (-1, b"", "image/png")
                self._curr_matches_orig = True
                return
            target_idx = self._find_image_idx_locked(cur_name)
            self._load_image_locked(target_idx)

    def _find_image_idx_locked(self, target_name: Optional[str]) -> int:
        if not target_name or not self.images:
            return 0
        cn_norm = target_name.replace("\\", "/")
        cn_stem = Path(cn_norm).stem
        stem_fallback = 0
        for i, p in enumerate(self.images):
            rn = self._rel_name(p)
            if rn == cn_norm or p.name == cn_norm:
                return i
            if p.stem == cn_stem and stem_fallback == 0:
                stem_fallback = i
        return stem_fallback

    def _rel_name(self, p: Path) -> str:
        if self.base_input_dir is not None:
            try:
                return str(p.resolve().relative_to(self.base_input_dir.resolve())).replace("\\", "/")
            except ValueError:
                pass
        return p.name

    def _get_save_path(self, img_path: Path) -> Path:
        if str(img_path.resolve()) in self.uploaded_paths:
            return img_path
        if self.out_override is not None:
            if len(self.images) == 1 and self.out_override.suffix.lower() in IMAGE_EXTS:
                return self.out_override
            if self.base_input_dir is not None:
                try:
                    rel = img_path.resolve().relative_to(self.base_input_dir.resolve())
                    return self.out_override / rel.parent / f"{rel.stem}.png"
                except ValueError:
                    pass
            return self.out_override / f"{img_path.stem}.png"
        if self.save_copy:
            return img_path.with_name(f"{img_path.stem}_fixed.png")
        return img_path

    def _load_image_locked(self, idx: int) -> None:
        idx = max(0, min(len(self.images) - 1, idx))
        p = self.images[idx]
        img = imread_unicode(p)
        if img is None:
            raise RuntimeError(f"Unable to read image: {p}")
        self.img_idx = idx
        self.orig_img = img
        self.curr_img = img.copy()
        self.curr_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.version += 1
        self._curr_png_cache = (-1, b"", "image/png")
        self._orig_png_cache = (-1, b"", "image/png")
        self._curr_matches_orig = True
        print(f"[{idx + 1}/{len(self.images)}] Open: {p} ({img.shape[1]}x{img.shape[0]})")

    def _stamp_thumb_b64(self, idx: int) -> str:
        if idx not in self._stamp_thumb_cache:
            m = self.stamps[idx].mask
            h, w = m.shape
            s = min(1.0, 96.0 / max(w, h, 1))
            nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
            rs = cv2.resize(m, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
            rgba = np.full((nh, nw, 4), 255, dtype=np.uint8)
            rgba[:, :, 3] = np.round(np.clip(rs, 0.0, 1.0) * 255.0).astype(np.uint8)
            self._stamp_thumb_cache[idx] = "data:image/png;base64," + base64.b64encode(encode_png(rgba)).decode("ascii")
        return self._stamp_thumb_cache[idx]

    def _stamps_info_locked(self) -> List[Dict[str, object]]:
        out: List[Dict[str, object]] = []
        for i, st in enumerate(self.stamps):
            out.append({
                "idx": i,
                "name": st.name,
                "desc": st.desc,
                "w": int(st.mask.shape[1]),
                "h": int(st.mask.shape[0]),
                "fill": round(st.fill_ratio, 4),
                "thumb": self._stamp_thumb_b64(i),
            })
        return out

    def save_stamp_from_rect(self, name: str, x1: int, y1: int, x2: int, y2: int) -> Dict[str, object]:
        import re as _re
        with self.lock:
            if not self.images:
                return {"ok": False, "error": "No image is currently open"}
            H, W = self.orig_img.shape[:2]
            rx1, rx2 = max(0, min(x1, x2)), min(W, max(x1, x2))
            ry1, ry2 = max(0, min(y1, y2)), min(H, max(y1, y2))
            if rx2 - rx1 < 16 or ry2 - ry1 < 12:
                return {"ok": False, "error": "Selection is too small; please drag a box around the full watermark"}
            crop = self.orig_img[ry1:ry2, rx1:rx2].copy()
            rgba = _extract_stamp_rgba_from_crop(crop, thr=0.14)
            fill = float((rgba[:, :, 3] > 35).mean())
            if rgba.shape[0] < 8 or rgba.shape[1] < 8 or int((rgba[:, :, 3] > 35).sum()) < 20:
                return {"ok": False, "error": "Could not extract a clear foreground (use Rect tool to erase directly or merge_stamps.py for noisy backgrounds)"}
            raw_name = _re.sub(r'[<>:"/\\|?*\x00-\x1f\s]+', "_", (name or "").strip()).strip("_")
            if not raw_name:
                raw_name = f"crop_{int(time.time())}"
            if raw_name.lower().endswith(".png"):
                raw_name = raw_name[:-4]
            self.stamps_dir.mkdir(parents=True, exist_ok=True)
            out_p = self.stamps_dir / f"{raw_name}.png"
            suf = 2
            while out_p.exists():
                out_p = self.stamps_dir / f"{raw_name}_{suf}.png"
                suf += 1
            imwrite_unicode(out_p, rgba)
            st = load_stamp_template(out_p)
            self.stamps.append(st)
            new_idx = len(self.stamps) - 1
            print(f"[New stamp] {out_p.name} ({rgba.shape[1]}x{rgba.shape[0]}, fill={fill:.1%})")
            return {
                "ok": True,
                "file": out_p.name,
                "new_idx": new_idx,
                "w": int(rgba.shape[1]),
                "h": int(rgba.shape[0]),
                "fill": round(fill, 4),
                "stamps": self._stamps_info_locked(),
            }

    def _image_info_item_locked(self, i: int, p: Path) -> Dict[str, object]:
        rel = self._rel_name(p)
        return {
            "idx": i,
            "name": rel,
            "stem": p.stem,
            "rev": self._img_revs.get(i, 1),
            "unmatched": rel in self.unmatched_set or p.name in self.unmatched_set,
            "uploaded": str(p.resolve()) in self.uploaded_paths,
            "saved": i in self.saved_set,
            "dirty": i in self.dirty_set,
        }

    def _images_info_locked(self) -> List[Dict[str, object]]:
        return [self._image_info_item_locked(i, p) for i, p in enumerate(self.images)]

    def sync_images(
        self,
        images: List[Path],
        unmatched_file: Optional[Path] = None,
    ) -> Dict[str, object]:
        """
        Lightweight incremental sync against output/:
        - Appends newly created images without shifting existing indices or touching undo/dirty state.
        - Detects externally modified images via (mtime, size) and invalidates ONLY those thumbnails.
        - Never overwrites an active dirty canvas.
        """
        with self.lock:
            old_unmatched = set(self.unmatched_set)
            if unmatched_file is not None:
                self.unmatched_file = unmatched_file
                self._load_unmatched_locked()
            unmatched_changed = (self.unmatched_set != old_unmatched)

            path_to_idx: Dict[str, int] = {str(p.resolve()): i for i, p in enumerate(self.images)}
            added: List[Dict[str, object]] = []
            updated: List[Dict[str, object]] = []
            curr_changed = False
            curr_dirty = (self.img_idx in self.dirty_set) if self.images else False

            for p in images:
                rp = str(p.resolve())
                sig = self._stat_sig(p)
                if rp not in path_to_idx:
                    new_idx = len(self.images)
                    self.images.append(p)
                    path_to_idx[rp] = new_idx
                    self._img_sigs[rp] = sig
                    self._img_revs[new_idx] = 1
                    added.append(self._image_info_item_locked(new_idx, p))
                else:
                    idx = path_to_idx[rp]
                    old_sig = self._img_sigs.get(rp)
                    if old_sig is None or old_sig != sig:
                        self._img_sigs[rp] = sig
                        self._img_revs[idx] = self._img_revs.get(idx, 1) + 1
                        self._thumb_cache.pop(idx, None)
                        updated.append(self._image_info_item_locked(idx, p))
                        if idx == self.img_idx:
                            curr_changed = True
                            if not curr_dirty:
                                self._load_image_locked(idx)

            return {
                "ok": True,
                "added": added,
                "updated": updated,
                "unmatched_changed": unmatched_changed,
                "unmatched_count": sum(
                    1 for p in self.images
                    if (self._rel_name(p) in self.unmatched_set or p.name in self.unmatched_set)
                ),
                "curr_changed": curr_changed,
                "curr_dirty": curr_dirty,
                "total": len(self.images),
                "thumb_rev": self.thumb_rev,
            }

    def upload_image(self, filename: str, data_b64: str) -> Dict[str, object]:
        if not data_b64:
            return {"ok": False, "error": "Empty image payload"}
        if "," in data_b64:
            data_b64 = data_b64.split(",", 1)[1]
        try:
            raw = base64.b64decode(data_b64)
        except Exception as e:
            return {"ok": False, "error": f"Invalid base64 image data: {e}"}
        base_name = Path(filename or "upload.png").name
        base_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", base_name).strip() or "upload.png"
        ext = Path(base_name).suffix.lower()
        if ext not in IMAGE_EXTS:
            return {"ok": False, "error": "Unsupported image format (.png/.jpg/.webp/.bmp/.tif)"}
        stem = Path(base_name).stem or "upload"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        out_p = self.uploads_dir / f"{stem}{ext}"
        suf = 2
        while out_p.exists():
            out_p = self.uploads_dir / f"{stem}_{suf}{ext}"
            suf += 1
        out_p.write_bytes(raw)
        test_img = imread_unicode(out_p)
        if test_img is None:
            try:
                out_p.unlink()
            except OSError:
                pass
            return {"ok": False, "error": "Unable to decode uploaded image"}
        with self.lock:
            rp = str(out_p.resolve())
            self.uploaded_paths.add(rp)
            self.images.append(out_p)
            new_idx = len(self.images) - 1
            self._img_sigs[rp] = self._stat_sig(out_p)
            self._img_revs[new_idx] = 1
            self._thumb_cache.pop(new_idx, None)
            self._load_image_locked(new_idx)
            print(f"[Upload] {out_p.name} ({test_img.shape[1]}x{test_img.shape[0]})")
            return {
                "ok": True,
                "idx": new_idx,
                "file": out_p.name,
                "images": self._images_info_locked(),
                "state": self._current_state_dict_locked(),
            }

    def get_download_image(self) -> Tuple[bytes, str, str]:
        data, ctype = self.get_curr_image()
        with self.lock:
            stem = self.images[self.img_idx].stem if (self.images and 0 <= self.img_idx < len(self.images)) else "image"
        ext = ".jpg" if ctype == "image/jpeg" else ".png"
        return data, ctype, f"{stem}_fixed{ext}"

    def get_init_payload(self) -> Dict[str, object]:
        with self.lock:
            items = self._images_info_locked()
            stamps_info = []
            for i, st in enumerate(self.stamps):
                stamps_info.append({
                    "idx": i,
                    "name": st.name,
                    "desc": st.desc,
                    "w": int(st.mask.shape[1]),
                    "h": int(st.mask.shape[0]),
                    "fill": round(st.fill_ratio, 4),
                    "thumb": self._stamp_thumb_b64(i),
                })
            return {
                "token": self.token,
                "thumb_rev": self.thumb_rev,
                "images": items,
                "stamps": stamps_info,
                "defaults": {
                    "scale": float(self.args.scale),
                    "angle": float(self.args.angle),
                    "dilate": int(self.args.dilate),
                    "close": not self.args.no_close,
                    "margin": int(self.args.margin),
                    "snap_radius": int(self.args.snap_radius),
                    "auto_snap": not self.args.no_snap,
                    "queue_mode": bool(self.args.queue),
                    "cleanup": self.args.cleanup,
                    "save_mode": "copy" if self.save_copy else ("override" if self.out_override else "inplace"),
                },
                "state": self._current_state_dict_locked(),
            }

    def _current_state_dict_locked(self) -> Dict[str, object]:
        H, W = self.curr_img.shape[:2]
        if not self.images:
            return {
                "idx": -1,
                "name": "(No images in folder)",
                "save_name": "",
                "w": int(W),
                "h": int(H),
                "version": self.version,
                "undo_count": 0,
                "redo_count": 0,
                "dirty": False,
                "saved": False,
                "backend": self.last_backend,
            }
        p = self.images[self.img_idx]
        save_p = self._get_save_path(p)
        return {
            "idx": self.img_idx,
            "name": self._rel_name(p),
            "save_name": save_p.name,
            "w": int(W),
            "h": int(H),
            "version": self.version,
            "undo_count": len(self.undo_stack),
            "redo_count": len(self.redo_stack),
            "dirty": self.img_idx in self.dirty_set,
            "saved": self.img_idx in self.saved_set,
            "backend": self.last_backend,
        }

    def _raw_image_bytes(self, p: Path) -> Optional[Tuple[bytes, str]]:
        ext = p.suffix.lower()
        if ext == ".png":
            ctype = "image/png"
        elif ext in {".jpg", ".jpeg"}:
            ctype = "image/jpeg"
        else:
            return None
        try:
            if p.is_file():
                return p.read_bytes(), ctype
        except OSError:
            return None
        return None

    def get_curr_image(self) -> Tuple[bytes, str]:
        with self.lock:
            if self._curr_png_cache[0] == self.version and self._curr_png_cache[1]:
                return self._curr_png_cache[1], self._curr_png_cache[2]
            ver = self.version
            idx = self.img_idx
            matches_orig = self._curr_matches_orig
            can_read_disk = bool(matches_orig and self.images and 0 <= idx < len(self.images) and idx not in self.saved_set)
            disk_path = self.images[idx] if can_read_disk else None
            arr_snap = None if can_read_disk else self.curr_img
        raw = self._raw_image_bytes(disk_path) if disk_path is not None else None
        if raw is not None:
            data, ctype = raw
        else:
            if arr_snap is None:
                with self.lock:
                    arr_snap = self.curr_img
            data, ctype = encode_png_fast(arr_snap), "image/png"
        with self.lock:
            if self.version == ver:
                self._curr_png_cache = (ver, data, ctype)
        return data, ctype

    def get_orig_image(self) -> Tuple[bytes, str]:
        with self.lock:
            if self._orig_png_cache[0] == self.img_idx and self._orig_png_cache[1]:
                return self._orig_png_cache[1], self._orig_png_cache[2]
            idx = self.img_idx
            can_read_disk = bool(self.images and 0 <= idx < len(self.images) and idx not in self.saved_set)
            disk_path = self.images[idx] if can_read_disk else None
            arr_snap = None if can_read_disk else self.orig_img
        raw = self._raw_image_bytes(disk_path) if disk_path is not None else None
        if raw is not None:
            data, ctype = raw
        else:
            if arr_snap is None:
                with self.lock:
                    arr_snap = self.orig_img
            data, ctype = encode_png_fast(arr_snap), "image/png"
        with self.lock:
            if self.img_idx == idx:
                self._orig_png_cache = (idx, data, ctype)
        return data, ctype

    def get_curr_png(self) -> bytes:
        data, _ = self.get_curr_image()
        return data

    def get_orig_png(self) -> bytes:
        data, _ = self.get_orig_image()
        return data

    def get_thumb_jpg(self, idx: int) -> bytes:
        with self.lock:
            if idx < 0 or idx >= len(self.images):
                return b""
            cached = self._thumb_cache.get(idx)
            if cached is not None:
                return cached
            path = self.images[idx]
            rev = self.thumb_rev
        # Decode & encode outside self.lock so parallel thumbnails never block canvas loading
        im = imread_unicode(path)
        if im is None:
            return b""
        h, w = im.shape[:2]
        s = min(1.0, 96.0 / max(w, h, 1))
        rs = cv2.resize(im, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", rs, [cv2.IMWRITE_JPEG_QUALITY, 78])
        data = buf.tobytes() if ok else b""
        if data:
            with self.lock:
                if self.thumb_rev == rev:
                    self._thumb_cache[idx] = data
        return data

    def get_stamp_mask_png(
        self,
        stamp_idx: int,
        scale: float,
        angle: float,
        dilate_px: int,
        morph_close: bool,
    ) -> Tuple[bytes, int, int]:
        key = (stamp_idx, round(scale, 3), round(angle, 1), int(dilate_px), bool(morph_close))
        with self.lock:
            if key not in self._mask_cache:
                if len(self._mask_cache) > 80:
                    self._mask_cache.clear()
                st = self.stamps[max(0, min(len(self.stamps) - 1, stamp_idx))]
                tpl = transform_stamp(st.mask, float(np.clip(scale, 0.15, 4.0)), float(angle))
                bmask = stamp_to_binary_mask(tpl, dilate_px=int(np.clip(dilate_px, 0, 6)), thr=0.14, morph_close=morph_close)
                mh, mw = bmask.shape
                # RGBA preview: translucent yellow fill + crisp yellow outline
                rgba = np.zeros((mh, mw, 4), dtype=np.uint8)
                fill = bmask > 0
                rgba[fill] = [0, 225, 255, 65]  # BGRA -> yellow-ish soft fill
                cnts, _ = cv2.findContours(bmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(rgba, cnts, -1, (0, 255, 255, 245), 1, cv2.LINE_AA)
                self._mask_cache[key] = (encode_png(rgba), mw, mh)
            return self._mask_cache[key]

    def load_image(self, idx: int) -> Dict[str, object]:
        with self.lock:
            self._load_image_locked(idx)
            return self._current_state_dict_locked()

    def auto_fit(self, stamp_idx: int) -> Dict[str, object]:
        with self.lock:
            st = self.stamps[max(0, min(len(self.stamps) - 1, stamp_idx))]
            t0 = time.perf_counter()
            ok, bs, ba, bsc = auto_fit_scale_angle(self.curr_gray, st)
            dt = (time.perf_counter() - t0) * 1000.0
            print(f"  [Auto-fit] {st.name}: ok={ok}, s={bs:.3f}, a={ba:+.1f}°, NCC={bsc:.3f} ({dt:.0f}ms)")
            return {"ok": ok, "scale": round(bs, 3), "angle": round(ba, 1), "ncc": round(bsc, 3), "ms": round(dt)}

    def _push_undo_locked(self) -> None:
        self.undo_stack.append(self.curr_img.copy())
        if len(self.undo_stack) > 30:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def _apply_repair_locked(self, mask_u8: np.ndarray) -> Tuple[int, str, float]:
        px = int(np.count_nonzero(mask_u8))
        if px == 0:
            return 0, self.last_backend, 0.0
        self._push_undo_locked()
        t0 = time.perf_counter()
        self.curr_img, used = inpaint_masked_crop(
            self.curr_img,
            mask_u8,
            self.args.cleanup,
            self.lama_box,
            lama_device=getattr(self.args, "lama_device", "auto"),
        )
        dt = (time.perf_counter() - t0) * 1000.0
        self.curr_gray = cv2.cvtColor(self.curr_img, cv2.COLOR_BGR2GRAY)
        self.dirty_set.add(self.img_idx)
        self.last_backend = used
        self.version += 1
        self._curr_png_cache = (-1, b"", "image/png")
        self._curr_matches_orig = False
        return px, used, dt

    def stamp_action(self, params: Dict[str, object], heal_now: bool) -> Dict[str, object]:
        with self.lock:
            st_idx = max(0, min(len(self.stamps) - 1, int(params.get("stamp_idx", 0))))
            scale = float(np.clip(float(params.get("scale", 1.0)), 0.15, 4.0))
            angle = float(params.get("angle", 0.0))
            dilate_px = int(np.clip(int(params.get("dilate", 3)), 0, 6))
            morph_close = bool(params.get("close", True))
            auto_snap = bool(params.get("auto_snap", True))
            ix = int(round(float(params.get("cx", 0))))
            iy = int(round(float(params.get("cy", 0))))

            st = self.stamps[st_idx]
            tpl = transform_stamp(st.mask, scale, angle)
            bmask = stamp_to_binary_mask(tpl, dilate_px=dilate_px, thr=0.14, morph_close=morph_close)

            tx, ty, snapped, n0, n1 = ix, iy, False, -1.0, -1.0
            if auto_snap:
                tx, ty, snapped, n0, n1 = snap_center_locally(
                    self.curr_gray, tpl, ix, iy, snap_radius=int(self.args.snap_radius)
                )

            tmp_mask = np.zeros(self.curr_img.shape[:2], dtype=np.uint8)
            cnt = paste_mask_at_center(tmp_mask, bmask, tx, ty)
            info: Dict[str, object] = {
                "tx": tx,
                "ty": ty,
                "dx": tx - ix,
                "dy": ty - iy,
                "snapped": snapped,
                "ncc0": round(n0, 3),
                "ncc1": round(n1, 3),
                "pixels": cnt,
            }
            if heal_now and cnt > 0:
                px, used, dt = self._apply_repair_locked(tmp_mask)
                info["backend"] = used
                info["ms"] = round(dt)
                print(
                    f"  [Stamp] {st.name} center=({tx},{ty}) snap=({tx-ix:+d},{ty-iy:+d}) "
                    f"s={scale:.2f} a={angle:+.1f} d={dilate_px} px={px} {used} {dt:.0f}ms"
                )
            info["state"] = self._current_state_dict_locked()
            return info

    def apply_mask_b64(self, mask_b64: str) -> Dict[str, object]:
        with self.lock:
            if "," in mask_b64:
                mask_b64 = mask_b64.split(",", 1)[1]
            data = base64.b64decode(mask_b64)
            mask = decode_mask_png(data, self.curr_img.shape[:2])
            px, used, dt = self._apply_repair_locked(mask)
            if px > 0:
                print(f"  [Mask] px={px} {used} {dt:.0f}ms")
            return {"pixels": px, "backend": used, "ms": round(dt), "state": self._current_state_dict_locked()}

    def undo(self) -> Dict[str, object]:
        with self.lock:
            if self.undo_stack:
                self.redo_stack.append(self.curr_img.copy())
                self.curr_img = self.undo_stack.pop()
                self.curr_gray = cv2.cvtColor(self.curr_img, cv2.COLOR_BGR2GRAY)
                if not self.undo_stack:
                    self.dirty_set.discard(self.img_idx)
                    self._curr_matches_orig = True
                self.version += 1
                self._curr_png_cache = (-1, b"", "image/png")
            return self._current_state_dict_locked()

    def redo(self) -> Dict[str, object]:
        with self.lock:
            if self.redo_stack:
                self.undo_stack.append(self.curr_img.copy())
                self.curr_img = self.redo_stack.pop()
                self.curr_gray = cv2.cvtColor(self.curr_img, cv2.COLOR_BGR2GRAY)
                self.dirty_set.add(self.img_idx)
                self._curr_matches_orig = False
                self.version += 1
                self._curr_png_cache = (-1, b"", "image/png")
            return self._current_state_dict_locked()

    def reset_curr(self) -> Dict[str, object]:
        with self.lock:
            if self.undo_stack or self.redo_stack or self.img_idx in self.dirty_set:
                self._push_undo_locked()
                self.curr_img = self.orig_img.copy()
                self.curr_gray = cv2.cvtColor(self.curr_img, cv2.COLOR_BGR2GRAY)
                self.dirty_set.discard(self.img_idx)
                self._curr_matches_orig = True
                self.version += 1
                self._curr_png_cache = (-1, b"", "image/png")
            return self._current_state_dict_locked()

    def save_curr(self) -> Dict[str, object]:
        with self.lock:
            p = self.images[self.img_idx]
            out_p = self._get_save_path(p)
            ok = imwrite_unicode(out_p, self.curr_img)
            if ok:
                self.dirty_set.discard(self.img_idx)
                self.saved_set.add(self.img_idx)
                self._img_sigs[str(out_p.resolve())] = self._stat_sig(out_p)
                self._img_revs[self.img_idx] = self._img_revs.get(self.img_idx, 1) + 1
                self._thumb_cache.pop(self.img_idx, None)
                print(f"  [Saved] {out_p}")
            else:
                print(f"  [Error] Failed to save: {out_p}")
            return {"ok": ok, "path": str(out_p), "state": self._current_state_dict_locked()}


# ---------------------------------------------------------------------------
# Single-file HTML/CSS/JS frontend workbench
# ---------------------------------------------------------------------------

WEB_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Watermark Fix Workbench v2.0</title>
<style>
  :root {
    --bg: #0c0f14;
    --panel: #12161f;
    --panel-2: #171d29;
    --border: #252e40;
    --text: #e9edf5;
    --muted: #8b96ad;
    --accent: #4f7cff;
    --accent-h: #3b68f0;
    --ok: #22c55e;
    --warn: #f59e0b;
    --danger: #ef4444;
    --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", "Inter", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif;
    --ease: cubic-bezier(0.22, 1, 0.36, 1);
    --ease-snappy: cubic-bezier(0.2, 0.8, 0.2, 1);
  }
  * { box-sizing: border-box; user-select: none; }
  html, body { margin: 0; padding: 0; height: 100%; background: var(--bg); color: var(--text); font: 13px/1.4 var(--font-sans); overflow: hidden; }
  .app {
    --left-w: 240px; --right-w: 278px;
    display: grid; grid-template-rows: 46px 1fr 28px;
    grid-template-columns: var(--left-w) 6px minmax(0, 1fr) 6px var(--right-w);
    height: 100vh;
  }
  .side-resizer {
    position: relative; background: var(--panel); cursor: col-resize;
    touch-action: none; user-select: none; transition: border-color .16s var(--ease);
  }
  .side-resizer.left { border-right: 1px solid var(--border); }
  .side-resizer.right { border-left: 1px solid var(--border); }
  .side-resizer::after {
    content: ""; position: absolute; top: 0; bottom: 0; left: 50%; width: 2px;
    transform: translateX(-50%); background: transparent; transition: background-color .16s var(--ease);
  }
  .side-resizer:hover::after, .side-resizer.dragging::after { background: var(--accent); }
  .side-resizer.left:hover, .side-resizer.left.dragging { border-right-color: var(--accent); }
  .side-resizer.right:hover, .side-resizer.right.dragging { border-left-color: var(--accent); }
  body.resizing-pane, body.resizing-pane * { cursor: col-resize !important; user-select: none !important; }

  /* Top bar */
  .topbar { grid-column: 1 / -1; display: flex; align-items: center; gap: 8px; padding: 0 12px; background: var(--panel); border-bottom: 1px solid var(--border); }
  .brand { font-weight: 700; letter-spacing: .2px; margin-right: 6px; white-space: nowrap; }
  .brand span { color: var(--accent); }
  .sep { width: 1px; height: 22px; background: var(--border); margin: 0 4px; }
  .tool-group { display: flex; gap: 3px; background: var(--bg); padding: 3px; border-radius: 8px; border: 1px solid var(--border); }
  .btn {
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 5px 10px; font-size: 12px; cursor: pointer;
    display: inline-flex; align-items: center; gap: 5px; white-space: nowrap;
    transition: background-color .15s var(--ease), border-color .15s var(--ease), color .15s var(--ease), transform .1s var(--ease-snappy), box-shadow .15s var(--ease);
  }
  .btn:hover:not(:disabled) { background: #292f3a; border-color: #3d4555; }
  .btn:active:not(:disabled) { transform: scale(0.96); }
  .btn:disabled { opacity: .45; cursor: not-allowed; }
  .btn.active { background: var(--accent); border-color: var(--accent); color: #fff; box-shadow: 0 2px 8px rgba(79, 124, 255, .28); }
  .btn.primary { background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600; }
  .btn.primary:hover:not(:disabled) { background: var(--accent-h); }
  .btn.ok { background: #15803d; border-color: #16a34a; color: #fff; font-weight: 600; }
  .btn.ok:hover:not(:disabled) { background: #16a34a; }
  .btn.warn { background: #b45309; border-color: #d97706; color: #fff; }
  .btn.tool { background: transparent; border-color: transparent; padding: 4px 9px; }
  .btn.tool.active { background: var(--accent); color: #fff; }
  .ui-icon { width: 15px; height: 15px; display: block; flex-shrink: 0; pointer-events: none; }
  .btn-icon { width: 28px; height: 28px; padding: 0; flex-shrink: 0; justify-content: center; gap: 0; }
  .btn-icon.btn-sm { width: 24px; height: 24px; }
  .btn-icon.btn-sm .ui-icon { width: 14px; height: 14px; }
  .btn-row .btn-icon { width: 100%; }
  .queue-actions { display: flex; align-items: center; gap: 6px; }
  .queue-actions #btnFlush { flex: 1; justify-content: center; min-width: 0; }
  .spacer { flex: 1; }
  .badge { font-size: 11px; padding: 2px 7px; border-radius: 99px; background: var(--panel-2); border: 1px solid var(--border); color: var(--muted); }
  .badge.save-copy { color: #fbbf24; border-color: #78350f; background: #451a03; }
  .badge.dirty { color: #fb923c; border-color: #7c2d12; background: #431407; }
  .badge.lama { color: #4ade80; border-color: #14532d; background: #052e16; }

  /* Left sidebar */
  .sidebar-left { background: var(--panel); display: flex; flex-direction: column; min-width: 0; min-height: 0; overflow-x: hidden; }
  .side-head { padding: 8px; border-bottom: 1px solid var(--border); display: flex; flex-direction: column; gap: 6px; }
  .search { width: 100%; background: var(--bg); border: 1px solid var(--border); border-radius: 6px; padding: 5px 8px; color: var(--text); font-size: 12px; outline: none; user-select: text; }
  .search:focus { border-color: var(--accent); }
  .filter-tabs { display: flex; gap: 4px; }
  .filter-tabs button { flex: 1; background: var(--bg); color: var(--muted); border: 1px solid var(--border); border-radius: 5px; padding: 3px 0; font-size: 11px; cursor: pointer; }
  .filter-tabs button.active { background: var(--panel-2); color: var(--text); border-color: var(--accent); }
  .img-list { flex: 1; overflow-y: auto; overflow-x: hidden; padding: 6px; display: flex; flex-direction: column; gap: 4px; }
  .img-item { display: grid; grid-template-columns: 38px minmax(0, 1fr); gap: 8px; align-items: center; padding: 5px; border-radius: 6px; border: 1px solid transparent; cursor: pointer; min-width: 0; }
  .img-item:hover { background: var(--panel-2); }
  .img-item.active { background: #1d2c44; border-color: var(--accent); }
  .img-item img { width: 38px; height: 38px; object-fit: cover; border-radius: 4px; background: #0b0d10; }
  .img-meta { min-width: 0; }
  .img-name { font-size: 11.5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .img-tags { display: flex; gap: 4px; margin-top: 2px; font-size: 10px; }
  .tag { padding: 0 5px; border-radius: 3px; background: #262b35; color: var(--muted); }
  .tag.saved { background: #14532d; color: #86efac; }
  .tag.dirty { background: #7c2d12; color: #fdba74; }
  .tag.um { background: #4c1d95; color: #ddd6fe; }
  .tag.up { background: rgba(79, 124, 255, .22); color: #93b4ff; }
  .upload-row { display: flex; gap: 6px; margin-bottom: 6px; }
  .upload-row .btn { flex: 1; justify-content: center; font-weight: 600; }
  .viewport.drop-active::after {
    content: attr(data-drop-hint);
    position: absolute; inset: 12px; z-index: 25;
    border: 2px dashed var(--accent); border-radius: 12px;
    background: rgba(12, 15, 20, .72); color: #dbeafe;
    display: flex; align-items: center; justify-content: center;
    font-size: 16px; font-weight: 600; pointer-events: none;
  }

  /* Center viewport */
  .viewport { position: relative; background: #0d0f13; overflow: hidden; min-width: 0; min-height: 0; }
  .viewport canvas { display: block; width: 100%; height: 100%; cursor: crosshair; }
  .busy-overlay {
    position: absolute; inset: 0; background: rgba(10, 12, 16, .35);
    display: flex; align-items: center; justify-content: center;
    opacity: 0; visibility: hidden; pointer-events: none;
    transition: opacity .18s var(--ease), visibility .18s var(--ease);
    backdrop-filter: blur(2px);
  }
  .busy-overlay.show { opacity: 1; visibility: visible; pointer-events: all; }
  .busy-pill { background: rgba(24, 27, 33, .95); border: 1px solid var(--border); padding: 9px 16px; border-radius: 99px; font-size: 12.5px; display: flex; align-items: center; gap: 8px; box-shadow: 0 8px 30px rgba(0,0,0,.45); transform: scale(0.96); transition: transform .2s var(--ease); }
  .busy-overlay.show .busy-pill { transform: scale(1); }
  .spinner { width: 14px; height: 14px; border: 2px solid #3d4555; border-top-color: var(--accent); border-radius: 50%; animation: spin .7s linear infinite; }
  @keyframes spin { to { transform: rotate(360deg); } }
  .toast {
    position: absolute; left: 50%; bottom: 16px; transform: translate(-50%, 10px);
    background: rgba(24, 27, 33, .96); border: 1px solid var(--border);
    padding: 6px 14px; border-radius: 8px; font-size: 12px; opacity: 0; pointer-events: none;
    transition: opacity .2s var(--ease), transform .24s var(--ease); box-shadow: 0 6px 24px rgba(0,0,0,.4);
  }
  .toast.show { opacity: 1; transform: translate(-50%, 0); }
  .ui-tooltip {
    position: fixed; z-index: 120; max-width: 260px; pointer-events: none;
    background: rgba(15, 20, 30, .96); color: #e2e8f0;
    border: 1px solid #36435c; border-radius: 7px;
    padding: 6px 9px; font-size: 11.5px; line-height: 1.45;
    white-space: pre-line; box-shadow: 0 8px 24px rgba(0,0,0,.5);
    backdrop-filter: blur(8px);
    opacity: 0; transform: translateY(4px) scale(0.97);
    transition: opacity .15s var(--ease), transform .16s var(--ease);
  }
  .ui-tooltip.show { opacity: 1; transform: translateY(0) scale(1); }
  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
      animation-duration: 0.01ms !important;
      animation-iteration-count: 1 !important;
      transition-duration: 0.01ms !important;
    }
  }
  .compare-label { position: absolute; top: 10px; left: 10px; background: rgba(0,0,0,.72); color: #fff; padding: 3px 9px; border-radius: 5px; font-size: 11px; display: none; pointer-events: none; }
  .compare-label.show { display: block; }

  /* Right inspector */
  .sidebar-right { background: var(--panel); padding: 10px; overflow-y: auto; overflow-x: hidden; display: flex; flex-direction: column; gap: 10px; min-width: 0; min-height: 0; }
  .card { background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; display: flex; flex-direction: column; min-width: 0; transition: border-color .18s var(--ease); }
  .card:hover { border-color: #36435c; }
  .card-title { font-size: 11px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: .5px; display: flex; justify-content: space-between; align-items: center; gap: 6px; flex-wrap: wrap; min-width: 0; min-height: 20px; cursor: pointer; user-select: none; transition: color .15s var(--ease); }
  .card-title:hover { color: #cbd5e1; }
  .card-title-main { display: inline-flex; align-items: center; gap: 5px; min-width: 0; }
  .card-title-actions { display: inline-flex; align-items: center; gap: 4px; flex-shrink: 0; }
  .card-collapse-btn {
    width: 22px; height: 22px; padding: 0; border-radius: 5px;
    background: transparent; border: 1px solid transparent; color: var(--muted);
    display: inline-flex; align-items: center; justify-content: center;
    cursor: pointer; flex-shrink: 0;
    transition: background-color .15s var(--ease), color .15s var(--ease), border-color .15s var(--ease);
  }
  .card-collapse-btn:hover { background: rgba(255,255,255,.06); color: var(--text); }
  .card-collapse-btn .ui-icon { width: 14px; height: 14px; transition: transform .22s var(--ease); }
  .card.collapsed .card-collapse-btn .ui-icon { transform: rotate(180deg); }
  .card-body-wrap { display: grid; grid-template-rows: 1fr; opacity: 1; transition: grid-template-rows .24s var(--ease), opacity .18s var(--ease); }
  .card.collapsed > .card-body-wrap { grid-template-rows: 0fr; opacity: 0; pointer-events: none; }
  .card-body { display: flex; flex-direction: column; gap: 8px; min-width: 0; min-height: 0; overflow: hidden; padding-top: 8px; transition: padding-top .24s var(--ease); }
  .card.collapsed > .card-body-wrap > .card-body { padding-top: 0; }
  .stamp-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(108px, 1fr)); gap: 6px; min-width: 0; }
  .stamp-card { background: var(--bg); border: 1px solid var(--border); border-radius: 6px; padding: 5px; cursor: pointer; display: flex; flex-direction: column; align-items: center; gap: 3px; min-width: 0; overflow: hidden; }
  .stamp-card.active { border-color: var(--accent); background: #19263a; }
  .stamp-card img { display: block; width: 100%; max-width: 100%; height: 44px; object-fit: contain; background: #0c0d10; border-radius: 3px; }
  .stamp-card span { font-size: 10.5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; width: 100%; max-width: 100%; text-align: center; }
  .row { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .row label { font-size: 12px; color: #cfd5e2; }
  .val-edit { display: inline-flex; align-items: center; gap: 3px; flex-shrink: 0; }
  .val-num {
    width: 60px; background: var(--bg); color: var(--accent); border: 1px solid var(--border);
    border-radius: 5px; padding: 1px 5px; font-size: 11.5px; text-align: right;
    font-variant-numeric: tabular-nums; font-family: inherit; outline: none;
    user-select: text; -webkit-user-select: text; transition: border-color .12s;
    -moz-appearance: textfield;
  }
  .val-num::-webkit-outer-spin-button, .val-num::-webkit-inner-spin-button { -webkit-appearance: none; margin: 0; }
  .val-num:focus { border-color: var(--accent); box-shadow: 0 0 0 2px rgba(79, 124, 255, .18); }
  .val-unit { font-size: 11px; color: var(--muted); min-width: 14px; text-align: left; }
  input[type=range] { width: 100%; accent-color: var(--accent); cursor: pointer; }
  .toggle-row { display: flex; align-items: center; justify-content: space-between; font-size: 12px; cursor: pointer; }
  .toggle-row input { accent-color: var(--accent); cursor: pointer; width: 15px; height: 15px; }
  .btn-row { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; }
  .btn-row-3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 5px; }
  .kbd { font-size: 10px; background: #0f1115; border: 1px solid #353b48; padding: 0 4px; border-radius: 3px; color: #aeb6c7; }
  .hints { display: block; font-size: 11px; color: var(--muted); line-height: 1.65; }

  /* Status bar */
  .statusbar { grid-column: 1 / -1; display: flex; align-items: center; gap: 14px; padding: 0 12px; background: var(--panel); border-top: 1px solid var(--border); font-size: 11.5px; color: var(--muted); font-variant-numeric: tabular-nums; }
  .statusbar b { color: var(--text); font-weight: 500; }

  /* Scrollbar */
  ::-webkit-scrollbar { width: 7px; height: 7px; }
  ::-webkit-scrollbar-thumb { background: #313744; border-radius: 4px; }
  ::-webkit-scrollbar-track { background: transparent; }
</style>
</head>
<body>
<div class="app">
  <header class="topbar">
    <div class="brand">Watermark <span>Click-Fix</span></div>
    <div class="tool-group">
      <button class="btn tool active" data-tool="stamp" data-i18n-title="tip_stamp" title="Left-click to stamp & repair (1)"><span data-i18n="t_stamp">Stamp</span> <span class="kbd">1</span></button>
      <button class="btn tool" data-tool="brush" data-i18n-title="tip_brush" title="Freehand round brush (2)"><span data-i18n="t_brush">Brush</span> <span class="kbd">2</span></button>
      <button class="btn tool" data-tool="eraser" data-i18n-title="tip_eraser" title="Erase queued mask strokes (3)"><span data-i18n="t_eraser">Eraser</span> <span class="kbd">3</span></button>
      <button class="btn tool" data-tool="rect" data-i18n-title="tip_rect" title="Rectangle box repair (4)"><span data-i18n="t_rect">Rect</span> <span class="kbd">4</span></button>
      <button class="btn tool" data-tool="pan" data-i18n-title="tip_pan" title="Pan canvas (5 / Space)"><span data-i18n="t_pan">Pan</span> <span class="kbd">5</span></button>
    </div>
    <div class="sep"></div>
    <button type="button" class="btn btn-icon" id="btnUndo" data-icon="undo" data-i18n-title="tip_undo" data-i18n-aria-label="tip_undo" title="Undo (Z)" aria-label="Undo (Z)"></button>
    <button type="button" class="btn btn-icon" id="btnRedo" data-icon="redo" data-i18n-title="tip_redo" data-i18n-aria-label="tip_redo" title="Redo (Y)" aria-label="Redo (Y)"></button>
    <button class="btn" id="btnReset" data-i18n-title="tip_reset" title="Reset to initial state (R)" data-i18n="reset">Reset</button>
    <div class="sep"></div>
    <button class="btn" id="btnCompare" data-i18n-title="tip_cmp" title="Toggle split compare, or hold \ to peek original"><span data-i18n="cmp">Split</span> <span class="kbd">\</span></button>
    <button class="btn" id="btnFit" data-i18n-title="tip_fit" title="Fit image to window (0)" data-i18n="fit">Fit</button>
    <div class="spacer"></div>
    <button class="btn" id="btnFixLang" style="min-width:50px;justify-content:center" title="Switch language / 切换语言">中文</button>
    <span class="badge" id="backendBadge">lama</span>
    <span class="badge" id="saveModeBadge">Overwrite in place</span>
    <span class="badge dirty" id="dirtyBadge" style="display:none" data-i18n="tag_dirty">Dirty</span>
    <button type="button" class="btn btn-icon" id="btnDownload" data-icon="download" data-i18n-title="tip_download" data-i18n-aria-label="tip_download" title="Download current repaired image" aria-label="Download current repaired image"></button>
    <button type="button" class="btn btn-icon" id="btnSave" data-icon="save" data-i18n-title="tip_save" data-i18n-aria-label="tip_save" title="Save current image (S)" aria-label="Save current image (S)"></button>
    <button class="btn ok" id="btnSaveNext" data-i18n-title="tip_save_next" title="Save and next image (Enter)"><span data-i18n="save_next">Save &amp; Next</span> <span class="kbd">Enter</span></button>
  </header>

  <aside class="sidebar-left">
    <div class="side-head">
      <div class="upload-row">
        <label class="btn primary" style="cursor:pointer" data-i18n-title="tip_upload_img" title="Upload a single image to retouch (or drag &amp; drop onto canvas)"><span data-i18n="btn_upload_img">+ Upload Photo</span><input type="file" id="fixUpload" accept="image/*" hidden /></label>
      </div>
      <input class="search" id="searchInput" type="text" data-i18n-ph="search_ph" placeholder="Search files..." />
      <div class="filter-tabs" id="filterTabs">
        <button class="active" data-filter="all" data-i18n="f_all">All</button>
        <button data-filter="dirty" data-i18n="f_dirty">Dirty</button>
        <button data-filter="unmatched" id="tabUnmatched" data-i18n="f_um">Unmatched</button>
      </div>
    </div>
    <div class="img-list" id="imgList"></div>
  </aside>
  <div class="side-resizer left" id="resizerLeft" data-i18n-title="tip_resize_left" title="Drag to resize left panel (double-click to reset)"></div>

  <main class="viewport" id="viewport">
    <canvas id="canvas"></canvas>
    <div class="compare-label" id="compareLabel" data-i18n="cmp_hold">Original (release \ to return)</div>
    <div class="busy-overlay" id="busy"><div class="busy-pill"><div class="spinner"></div><span id="busyText">Inpainting...</span></div></div>
    <div class="toast" id="toast"></div>
  </main>

  <div class="side-resizer right" id="resizerRight" data-i18n-title="tip_resize_right" title="Drag to resize right panel (double-click to reset)"></div>
  <aside class="sidebar-right">
    <div class="card" data-card-id="fix_stamps">
      <div class="card-title">
        <span class="card-title-main"><span data-i18n="sec_stamps">Templates</span></span>
        <span class="card-title-actions">
          <button class="btn" id="btnCropStamp" style="padding:2px 7px;font-size:11px" data-i18n-title="tip_crop_stamp" title="Drag a box on the image to extract a new watermark into stamps/" data-i18n="crop_stamp">+ Grab</button>
          <span style="color:#6d7588;font-size:10px">[ / ]</span>
          <button type="button" class="card-collapse-btn" data-icon="chevron-up" aria-expanded="true" title="Collapse" aria-label="Collapse"></button>
        </span>
      </div>
      <div class="card-body-wrap"><div class="card-body">
        <div class="stamp-grid" id="stampGrid"></div>
        <button class="btn primary" id="btnAutoFit"><span data-i18n="auto_fit">Auto-fit</span> <span class="kbd">F</span></button>
      </div></div>
    </div>

    <div class="card" data-card-id="fix_params">
      <div class="card-title">
        <span class="card-title-main"><span data-i18n="sec_params">Adjust</span></span>
        <button type="button" class="card-collapse-btn" data-icon="chevron-up" aria-expanded="true" title="Collapse" aria-label="Collapse"></button>
      </div>
      <div class="card-body-wrap"><div class="card-body">
        <div>
          <div class="row"><label data-i18n="l_scale" data-i18n-title="tip_scale">Scale</label><span class="val-edit"><input type="number" class="val-num" id="numScale" min="0.15" max="4.0" step="0.01" value="1.00" /><span class="val-unit">×</span></span></div>
          <input type="range" id="rngScale" min="0.15" max="4.0" step="0.01" value="1.0" />
        </div>
        <div>
          <div class="row"><label data-i18n="l_angle" data-i18n-title="tip_angle">Angle</label><span class="val-edit"><input type="number" class="val-num" id="numAngle" min="-45" max="45" step="0.5" value="0.0" /><span class="val-unit">°</span></span></div>
          <input type="range" id="rngAngle" min="-45" max="45" step="0.5" value="0" />
        </div>
        <div>
          <div class="row"><label data-i18n="l_dilate" data-i18n-title="tip_dilate">Expand</label><span class="val-edit"><input type="number" class="val-num" id="numDilate" min="0" max="6" step="1" value="3" /><span class="val-unit">px</span></span></div>
          <input type="range" id="rngDilate" min="0" max="6" step="1" value="3" />
        </div>
        <div>
          <div class="row"><label data-i18n="l_brush" data-i18n-title="tip_brush_sz">Brush</label><span class="val-edit"><input type="number" class="val-num" id="numBrush" min="3" max="80" step="1" value="12" /><span class="val-unit">px</span></span></div>
          <input type="range" id="rngBrush" min="3" max="80" step="1" value="12" />
        </div>
        <label class="toggle-row" data-i18n-title="tip_close"><span><span data-i18n="l_close">Fill gaps</span> <span class="kbd">C</span></span><input type="checkbox" id="chkClose" checked /></label>
        <label class="toggle-row" data-i18n-title="tip_snap"><span><span data-i18n="l_snap">Auto-snap</span> <span class="kbd">A</span></span><input type="checkbox" id="chkSnap" checked /></label>
      </div></div>
    </div>

    <div class="card" data-card-id="fix_mode">
      <div class="card-title">
        <span class="card-title-main"><span data-i18n="sec_mode">Mode</span></span>
        <button type="button" class="card-collapse-btn" data-icon="chevron-up" aria-expanded="true" title="Collapse" aria-label="Collapse"></button>
      </div>
      <div class="card-body-wrap"><div class="card-body">
        <label class="toggle-row" data-i18n-title="tip_queue"><span><span data-i18n="l_queue">Batch mask</span> <span class="kbd">M</span></span><input type="checkbox" id="chkQueue" /></label>
        <div class="queue-actions" id="queueActions" style="display:none">
          <button class="btn warn" id="btnFlush"><span data-i18n="flush">Apply</span> (<span id="queuePx">0</span> px) <span class="kbd">Space</span></button>
          <button type="button" class="btn btn-icon" id="btnClearQueue" data-icon="x" data-i18n-title="tip_clear_q" data-i18n-aria-label="tip_clear_q" title="Clear pending mask (does not delete files)" aria-label="Clear pending mask (does not delete files)"></button>
        </div>
      </div></div>
    </div>

    <div class="card" data-card-id="fix_nav">
      <div class="card-title">
        <span class="card-title-main"><span data-i18n="sec_nav">View</span></span>
        <button type="button" class="card-collapse-btn" data-icon="chevron-up" aria-expanded="true" title="Collapse" aria-label="Collapse"></button>
      </div>
      <div class="card-body-wrap"><div class="card-body">
        <div class="btn-row">
          <button type="button" class="btn btn-icon" id="btnPrev" data-icon="chevron-left" data-i18n-title="tip_prev" data-i18n-aria-label="tip_prev" title="Previous (P)" aria-label="Previous (P)"></button>
          <button type="button" class="btn btn-icon" id="btnNext" data-icon="chevron-right" data-i18n-title="tip_next" data-i18n-aria-label="tip_next" title="Next (N)" aria-label="Next (N)"></button>
        </div>
        <div class="btn-row-3">
          <button class="btn" id="btnZoomOut" data-i18n="z_out">-</button>
          <button class="btn" id="btnZoom1">100%</button>
          <button class="btn" id="btnZoomIn" data-i18n="z_in">+</button>
        </div>
        <button class="btn" id="btnShutdown" style="color:#f87171; border-color:#4c1d1d;" data-i18n="shutdown">Stop Server</button>
      </div></div>
    </div>

    <div class="card" data-card-id="fix_hints">
      <div class="card-title">
        <span class="card-title-main"><span data-i18n="sec_hints">Shortcuts</span></span>
        <button type="button" class="card-collapse-btn" data-icon="chevron-up" aria-expanded="false" title="Expand" aria-label="Expand"></button>
      </div>
      <div class="card-body-wrap"><div class="card-body hints" id="hintsCard" data-i18n-html="hints_html">
        • Wheel: zoom (<span class="kbd">Alt</span>+wheel scale, <span class="kbd">Shift</span>+wheel brush)<br/>
        • Middle-drag / hold <span class="kbd">Space</span>: pan<br/>
        • Stamp mode <b>right-drag</b>: quick brush/rect<br/>
        • <span class="kbd">Q</span>/<span class="kbd">E</span> rotate 1° (Shift: 5°)<br/>
        • Hold <span class="kbd">\</span> to peek original
      </div></div>
    </div>
  </aside>

  <footer class="statusbar">
    <span><span data-i18n="st_file">Image</span>: <b id="stFile">-</b></span>
    <span><span data-i18n="st_dim">Size</span>: <b id="stDim">-</b></span>
    <span><span data-i18n="st_coord">Cursor</span>: <b id="stCoord">-</b></span>
    <span><span data-i18n="st_zoom">Zoom</span>: <b id="stZoom">100%</b></span>
    <span style="flex:1"></span>
    <span id="stMsg" data-i18n="st_msg_init">Ready</span>
  </footer>
</div>
<div class="ui-tooltip" id="uiTooltip" role="tooltip"></div>

<script>
const TOKEN = __TOKEN__;
const API_BASE = __API_BASE__;
const apiUrl = (p) => API_BASE + p;

const ICON_ATTRS = 'class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"';
const ICONS = {
  "chevron-up":    '<path d="m18 15-6-6-6 6"/>',
  "chevron-left":  '<path d="m15 18-6-6 6-6"/>',
  "chevron-right": '<path d="m9 18 6-6-6-6"/>',
  "undo":          '<path d="M3 7v6h6"/><path d="M21 17a9 9 0 0 0-9-9 9 9 0 0 0-6 2.3L3 13"/>',
  "redo":          '<path d="M21 7v6h-6"/><path d="M3 17a9 9 0 0 1 9-9 9 9 0 0 1 6 2.3L21 13"/>',
  "save":          '<path d="M15.2 3a2 2 0 0 1 1.4.6l3.8 3.8a2 2 0 0 1 .6 1.4V19a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z"/><path d="M17 21v-7a1 1 0 0 0-1-1H8a1 1 0 0 0-1 1v7"/><path d="M7 3v4a1 1 0 0 0 1 1h7"/>',
  "download":      '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" x2="12" y1="15" y2="3"/>',
  "x":             '<path d="M18 6 6 18"/><path d="m6 6 12 12"/>',
};
function iconSvg(name) {
  const body = ICONS[name];
  return body ? `<svg ${ICON_ATTRS}>${body}</svg>` : "";
}
function hydrateIcons(root = document) {
  root.querySelectorAll("[data-icon]").forEach((el) => {
    const svg = iconSvg(el.dataset.icon);
    if (svg) el.innerHTML = svg;
  });
}
if (API_BASE) {
  const _sb = document.getElementById("btnShutdown");
  if (_sb) _sb.style.display = "none";
  const _lb = document.getElementById("btnFixLang");
  if (_lb) _lb.style.display = "none";
}
const FIX_I18N = {
  zh: {
    t_stamp: "盖章", t_brush: "笔刷", t_eraser: "橡皮", t_rect: "矩形", t_pan: "抓手",
    tip_stamp: "左键盖章对齐修补 (1)", tip_brush: "自由圆笔刷涂抹 (2)", tip_eraser: "擦除队列待修蒙版 (3，自动开启队列模式)", tip_rect: "矩形框选修补 (4)", tip_pan: "抓手平移画布 (5 / 空格)",
    undo: "撤销", redo: "重做", reset: "重置", cmp: "对比", fit: "适配",
    tip_undo: "撤销 (Z)", tip_redo: "重做 (Y)", tip_reset: "恢复到刚打开时的样子 (R)", tip_cmp: "点一下分屏对比，按住 \\ 看原图", tip_fit: "缩放至刚好放下 (0)",
    save: "保存", save_next: "保存并下一张", download: "下载", tip_download: "下载当前图片，不改动原目录", tip_save: "保存当前图 (S)", tip_save_next: "保存并跳到下一张 (Enter)", search_ph: "搜索...",
    btn_upload_img: "+ 上传图片", tip_upload_img: "上传单张图片进来修（也支持直接拖到画布上）", drop_hint: "松开上传",
    busy_upload: "正在上传...", msg_uploaded: "已上传", msg_upload_fail: "上传失败: ",
    f_all: "全部", f_dirty: "未保存", f_um: "未命中",
    tag_saved: "已存", tag_dirty: "未保存", tag_um: "未命中", tag_up: "上传",
    save_copy: "另存新图", save_override: "存至输出目录", save_inplace: "覆盖原图",
    cmp_hold: "原图（松开 \\ 返回）", cmp_orig: "原图", cmp_fixed: "修好",
    sec_stamps: "水印模板", crop_stamp: "+ 框选存", tip_crop_stamp: "在图上拉框抠出新水印并存进模板目录", auto_fit: "自动对齐",
    sec_params: "调整", l_scale: "缩放", l_angle: "旋转", l_dilate: "外扩", l_brush: "画笔",
    tip_scale: "调整模板大小 (Alt+滚轮)", tip_angle: "调整模板角度 (Q/E)", tip_dilate: "把擦除范围向外多扩几像素，避免留边", tip_brush_sz: "调整圆笔刷大小 (Shift+滚轮)",
    l_close: "自动补缝", tip_close: "填补水印笔画之间的细缝 (C)",
    l_snap: "自动吸附", tip_snap: "点击时自动微调到最贴合位置 (A)",
    sec_mode: "修补模式", l_queue: "攒着一起修", tip_queue: "先涂完多处再按空格一次性修补 (M)",
    flush: "开始修补", clear_q: "清空", tip_clear_q: "清空待修蒙版（不删除文件）",
    sec_nav: "浏览", prev: "上一张", next: "下一张", tip_prev: "上一张 (P)", tip_next: "下一张 (N)", z_out: "-", z_in: "+", shutdown: "停止服务",
    sec_collapse: "折叠", sec_expand: "展开",
    st_file: "文件", st_dim: "尺寸", st_coord: "位置", st_zoom: "缩放",
    sec_hints: "快捷键",
    hints_html: `• 滚轮缩放（<span class="kbd">Alt</span> 调大小，<span class="kbd">Shift</span> 调画笔）<br/>• 中键 / 按住 <span class="kbd">Space</span> 平移<br/>• 盖章时<b>右键拖拽</b>可快速涂抹<br/>• <span class="kbd">Q</span>/<span class="kbd">E</span> 旋转（加 Shift 每次 5°）<br/>• 按住 <span class="kbd">\\</span> 预览原图`,
    busy_repair: "正在修补...", busy_load: "加载图片...", busy_autofit: "自动匹配尺寸与角度...",
    busy_stamp: "盖章修补中...", busy_save: "保存中...", busy_crop: "提取水印模板...",
    lbl_fill: "占比", lbl_stamp: "模板", lbl_queue_batch: "队列批量", lbl_rect: "矩形框", lbl_brush: "画笔",
    confirm_switch: "当前图片还有未保存改动，确定直接切换吗？",
    st_opened: "已打开", msg_load_fail: "加载失败: ",
    msg_fit_ok: "匹配成功", msg_fit_low: "得分偏低", msg_fit_hint: "，请手动微调",
    msg_repaired: "已修补", msg_repair_fail: "修补失败: ", msg_queue_empty: "队列为空",
    lbl_snap: "吸附", msg_queued: "已加入队列", msg_stamp_done: "修补完成", msg_stamp_fail: "盖章失败: ",
    msg_cleared_q: "已清空待修蒙版", msg_undo_left: "已撤销（剩余", msg_undo_unit: "步）",
    msg_redo: "已重做", msg_reset: "已重置为打开时原图",
    msg_saved: "已保存", msg_save_fail: "保存失败",
    prompt_stamp_name: "输入新模板名称（将提取为透明 PNG 并存入 stamps/）：",
    msg_crop_fail: "提取失败", msg_save_stamp_fail: "保存模板失败: ",
    msg_queue_on: "已开启队列模式 (按 Space 执行)", msg_queue_off: "已切换为即时修补模式",
    msg_eraser_queue: "已自动开启队列模式：橡皮擦用于擦除待修蒙版",
    msg_crop_mode: "框选模式：在图上拖拉矩形框住新水印，松开即可提取并存入 stamps/",
    confirm_shutdown: "确定停止本地工作台服务吗？（未保存的改动会丢失）",
    msg_shutdown_done: "服务已关闭，可以关闭本标签页。",
    st_ready: "就绪：左键盖章 · 右键刷涂 · Space 平移 · 滚轮缩放",
    st_empty: "目录暂无图片，请先运行批处理或点顶部刷新",
    st_msg_init: "就绪",
    msg_not_found_fix: "在补刀列表中未找到该图片，请点顶部刷新",
    tip_resize_left: "左右拖拽调整左侧栏宽度（双击恢复默认）",
    tip_resize_right: "左右拖拽调整右侧栏宽度（双击恢复默认）",
  },
  en: {
    t_stamp: "Stamp", t_brush: "Brush", t_eraser: "Eraser", t_rect: "Rect", t_pan: "Pan",
    tip_stamp: "Left-click to stamp & repair (1)", tip_brush: "Freehand round brush (2)", tip_eraser: "Erase queued mask strokes (3, enables Queue mode)", tip_rect: "Rectangle box repair (4)", tip_pan: "Pan canvas (5 / Space)",
    undo: "Undo", redo: "Redo", reset: "Reset", cmp: "Split", fit: "Fit",
    tip_undo: "Undo (Z)", tip_redo: "Redo (Y)", tip_reset: "Reset to opened image (R)", tip_cmp: "Click for split compare, hold \\ to peek original", tip_fit: "Fit to window (0)",
    save: "Save", save_next: "Save & Next", download: "Download", tip_download: "Download edited image without modifying folders", tip_save: "Save (S)", tip_save_next: "Save and open next (Enter)", search_ph: "Search...",
    btn_upload_img: "+ Upload", tip_upload_img: "Upload a single image (or drop onto canvas)", drop_hint: "Drop to upload",
    busy_upload: "Uploading...", msg_uploaded: "Uploaded", msg_upload_fail: "Upload failed: ",
    f_all: "All", f_dirty: "Unsaved", f_um: "Miss",
    tag_saved: "Saved", tag_dirty: "Unsaved", tag_um: "Miss", tag_up: "Upload",
    save_copy: "Save copy", save_override: "Save to -o dir", save_inplace: "Overwrite",
    cmp_hold: "Before (release \\ to return)", cmp_orig: "Before", cmp_fixed: "After",
    sec_stamps: "Templates", crop_stamp: "+ Grab", tip_crop_stamp: "Drag a box to save a new watermark template", auto_fit: "Auto-fit",
    sec_params: "Adjust", l_scale: "Scale", l_angle: "Angle", l_dilate: "Expand", l_brush: "Brush",
    tip_scale: "Stamp scale (Alt+wheel)", tip_angle: "Stamp angle (Q/E)", tip_dilate: "Expand erased area by N px to avoid edges", tip_brush_sz: "Brush radius (Shift+wheel)",
    l_close: "Fill gaps", tip_close: "Close thin gaps between strokes (C)",
    l_snap: "Auto-snap", tip_snap: "Snap stamp to best match on click (A)",
    sec_mode: "Mode", l_queue: "Batch mask", tip_queue: "Paint multiple spots, then press Space to apply (M)",
    flush: "Apply", clear_q: "Clear", tip_clear_q: "Clear pending mask (does not delete files)",
    sec_nav: "View", prev: "Prev", next: "Next", tip_prev: "Previous (P)", tip_next: "Next (N)", z_out: "-", z_in: "+", shutdown: "Stop Server",
    sec_collapse: "Collapse", sec_expand: "Expand",
    st_file: "File", st_dim: "Size", st_coord: "Cursor", st_zoom: "Zoom",
    sec_hints: "Shortcuts",
    hints_html: `• Wheel: zoom (<span class="kbd">Alt</span> scale, <span class="kbd">Shift</span> brush)<br/>• Middle-drag / hold <span class="kbd">Space</span>: pan<br/>• Stamp mode <b>right-drag</b>: quick brush<br/>• <span class="kbd">Q</span>/<span class="kbd">E</span> rotate 1° (Shift: 5°)<br/>• Hold <span class="kbd">\\</span> to peek original`,
    busy_repair: "Inpainting...", busy_load: "Loading image...", busy_autofit: "Auto-fitting scale & angle...",
    busy_stamp: "Stamp inpainting...", busy_save: "Saving...", busy_crop: "Extracting template...",
    lbl_fill: "fill", lbl_stamp: "Template", lbl_queue_batch: "Queue", lbl_rect: "Rect", lbl_brush: "Brush",
    confirm_switch: "Current image has unsaved changes. Switch anyway?",
    st_opened: "Opened", msg_load_fail: "Load failed: ",
    msg_fit_ok: "Matched", msg_fit_low: "Low score", msg_fit_hint: "; adjust manually",
    msg_repaired: "Repaired", msg_repair_fail: "Inpaint failed: ", msg_queue_empty: "Queue is empty",
    lbl_snap: "Snap", msg_queued: "Queued", msg_stamp_done: "Done", msg_stamp_fail: "Stamp failed: ",
    msg_cleared_q: "Pending mask cleared", msg_undo_left: "Undone (", msg_undo_unit: " left)",
    msg_redo: "Redone", msg_reset: "Reset to initial image",
    msg_saved: "Saved", msg_save_fail: "Save failed",
    prompt_stamp_name: "New template name (saved as transparent PNG in stamps/):",
    msg_crop_fail: "Extraction failed", msg_save_stamp_fail: "Failed to save template: ",
    msg_queue_on: "Queue mode ON (press Space to apply)", msg_queue_off: "Instant repair mode ON",
    msg_eraser_queue: "Queue mode enabled: use Eraser to remove pending mask strokes",
    msg_crop_mode: "Crop mode: drag a box over the new watermark to extract & save into stamps/",
    confirm_shutdown: "Stop the local workbench server? (Unsaved changes will be lost)",
    msg_shutdown_done: "Server stopped. You can close this tab.",
    st_ready: "Ready: left-click stamp · right-drag brush · Space pan · wheel zoom",
    st_empty: "No images found. Run a batch first or click Refresh.",
    st_msg_init: "Ready",
    msg_not_found_fix: "Image not found in Fix Tool list. Click Refresh at the top.",
    tip_resize_left: "Drag to resize left panel (double-click to reset)",
    tip_resize_right: "Drag to resize right panel (double-click to reset)",
  },
};
let fixLang = localStorage.getItem("wm_lang") || "en";
let fixStateReady = false;
function ft(key) { return (FIX_I18N[fixLang] && FIX_I18N[fixLang][key]) || FIX_I18N.en[key] || key; }
function updateSaveModeBadge() {
  const sb = document.getElementById("saveModeBadge");
  if (!sb) return;
  sb.classList.remove("save-copy");
  if (state.saveMode === "copy") { sb.textContent = ft("save_copy"); sb.classList.add("save-copy"); }
  else if (state.saveMode === "override") { sb.textContent = ft("save_override"); sb.classList.add("save-copy"); }
  else { sb.textContent = ft("save_inplace"); }
}
function updateCardCollapseBtn(card) {
  const btn = card && card.querySelector(":scope > .card-title .card-collapse-btn");
  if (!btn) return;
  const expanded = !card.classList.contains("collapsed");
  const lbl = ft(expanded ? "sec_collapse" : "sec_expand");
  btn.setAttribute("aria-expanded", String(expanded));
  btn.setAttribute("aria-label", lbl);
  btn.title = lbl;
  btn.removeAttribute("data-tip");
}
function updateAllCardCollapseBtns() {
  document.querySelectorAll(".sidebar-right .card[data-card-id]").forEach(updateCardCollapseBtn);
}
function applyFixLang(nextLang) {
  fixLang = nextLang === "zh" ? "zh" : "en";
  document.documentElement.lang = fixLang === "en" ? "en" : "zh-CN";
  document.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = ft(el.dataset.i18n); });
  document.querySelectorAll("[data-i18n-title]").forEach((el) => { el.title = ft(el.dataset.i18nTitle); el.removeAttribute("data-tip"); });
  document.querySelectorAll("[data-i18n-aria-label]").forEach((el) => { el.setAttribute("aria-label", ft(el.dataset.i18nAriaLabel)); });
  document.querySelectorAll("[data-i18n-ph]").forEach((el) => { el.placeholder = ft(el.dataset.i18nPh); });
  document.querySelectorAll("[data-i18n-html]").forEach((el) => { el.innerHTML = ft(el.dataset.i18nHtml); });
  updateAllCardCollapseBtns();
  const lb = document.getElementById("btnFixLang");
  if (lb) lb.textContent = fixLang === "en" ? "中文" : "EN";
  const vpEl = document.getElementById("viewport");
  if (vpEl) vpEl.setAttribute("data-drop-hint", ft("drop_hint"));
  if (fixStateReady) {
    updateSaveModeBadge();
    renderImageList();
    renderStamps();
    if (state._statusUpdater) updateStatus(state._statusUpdater());
    if (state.curr) render();
  }
}
const _btnFixLang = document.getElementById("btnFixLang");
if (_btnFixLang) _btnFixLang.onclick = () => {
  const nl = fixLang === "en" ? "zh" : "en";
  localStorage.setItem("wm_lang", nl);
  applyFixLang(nl);
};
const state = {
  thumbRev: 1,
  images: [],
  stamps: [],
  curr: null,       // {idx, name, save_name, w, h, version, undo_count, redo_count, dirty, saved, backend}
  tool: "stamp",    // stamp | brush | rect | pan
  filter: "all",
  search: "",
  stampIdx: 0,
  scale: 1.0,
  angle: 0.0,
  dilate: 3,
  close: true,
  brushRadius: 12,
  autoSnap: true,
  queueMode: false,
  saveMode: "inplace",
  _statusUpdater: null,
  margin: 120,
  zoom: 1.0,
  cx: 0,
  cy: 0,
  cursorImg: null,
  currImgEl: null,
  origImgEl: null,
  currDispEl: null,
  origDispEl: null,
  stampMaskEl: null,
  stampMaskW: 0,
  stampMaskH: 0,
  stampMaskKey: "",
  // Pending mask (capped offscreen canvas scaled via maskScale for smooth drawing on huge images)
  maskCanvas: document.createElement("canvas"),
  maskCtx: null,
  maskScale: 1.0,
  hasMask: false,
  // Temp brush stroke for INSTANT mode
  tmpCanvas: document.createElement("canvas"),
  tmpCtx: null,
  // Interactions
  panning: false,
  spaceHeld: false,
  panStartX: 0,
  panStartY: 0,
  panStartCx: 0,
  panStartCy: 0,
  drawing: false,
  drawTool: "brush",
  lastPt: null,
  rectStart: null,
  rectEnd: null,
  // Compare
  holdCompare: false,
  splitCompare: false,
  splitPos: 0.5,
  draggingSplit: false,
  busy: false,
};
state.maskCtx = state.maskCanvas.getContext("2d");
state.tmpCtx = state.tmpCanvas.getContext("2d");

const $ = (id) => document.getElementById(id);
const canvas = $("canvas");
const ctx = canvas.getContext("2d");
const vp = $("viewport");

let toastTimer = null;
function toast(msg, ms = 2200) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), ms);
}
function setBusy(on, text = ft("busy_repair")) {
  state.busy = on;
  $("busyText").textContent = text;
  $("busy").classList.toggle("show", on);
}
async function apiPost(url, body = {}) {
  const res = await fetch(apiUrl(url), {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Token": TOKEN },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}
function loadImageEl(url) {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = reject;
    im.src = url;
  });
}

function resizeCanvas() {
  const dpr = window.devicePixelRatio || 1;
  const r = vp.getBoundingClientRect();
  canvas.width = Math.max(1, Math.round(r.width * dpr));
  canvas.height = Math.max(1, Math.round(r.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  render();
}
window.addEventListener("resize", resizeCanvas);

function fitView() {
  if (!state.curr) return;
  const r = vp.getBoundingClientRect();
  const tw = state.curr.w + state.margin * 2;
  const th = state.curr.h + state.margin * 2;
  state.zoom = Math.max(0.02, Math.min(2.0, (r.width - 20) / tw, (r.height - 20) / th));
  state.cx = state.curr.w / 2;
  state.cy = state.curr.h / 2;
  updateStatus();
  scheduleRender();
}
function setZoomCentered(newZ, anchorX = null, anchorY = null) {
  if (!state.curr) return;
  newZ = Math.max(0.02, Math.min(8.0, newZ));
  if (anchorX !== null && anchorY !== null) {
    const ratio = state.zoom / newZ;
    state.zoom = newZ;
    state.cx = anchorX + (state.cx - anchorX) * ratio;
    state.cy = anchorY + (state.cy - anchorY) * ratio;
  } else {
    state.zoom = newZ;
  }
  clampView();
  markInteracting();
  updateStatus();
  scheduleRender();
}
function clampView() {
  if (!state.curr) return;
  const m = state.margin + 80;
  state.cx = Math.max(-m, Math.min(state.curr.w + m, state.cx));
  state.cy = Math.max(-m, Math.min(state.curr.h + m, state.cy));
}

function screenToImg(clientX, clientY) {
  const r = vp.getBoundingClientRect();
  const sx = clientX - r.left;
  const sy = clientY - r.top;
  return {
    x: state.cx + (sx - r.width / 2) / state.zoom,
    y: state.cy + (sy - r.height / 2) / state.zoom,
    sx, sy, vw: r.width, vh: r.height,
  };
}
function imgToScreen(ix, iy) {
  const r = vp.getBoundingClientRect();
  return {
    x: (ix - state.cx) * state.zoom + r.width / 2,
    y: (iy - state.cy) * state.zoom + r.height / 2,
  };
}

let maskFetchTimer = null;
function scheduleStampMask() {
  clearTimeout(maskFetchTimer);
  maskFetchTimer = setTimeout(fetchStampMask, 40);
}
async function fetchStampMask() {
  if (!state.stamps.length) return;
  const key = `${state.stampIdx}_${state.scale.toFixed(3)}_${state.angle.toFixed(1)}_${state.dilate}_${state.close?1:0}`;
  if (key === state.stampMaskKey && state.stampMaskEl) return;
  const url = apiUrl(`/api/stamp_mask?stamp=${state.stampIdx}&scale=${state.scale.toFixed(3)}&angle=${state.angle.toFixed(1)}&dilate=${state.dilate}&close=${state.close?1:0}`);
  const res = await fetch(url);
  if (!res.ok) return;
  const mw = parseInt(res.headers.get("X-Mask-W") || "0", 10);
  const mh = parseInt(res.headers.get("X-Mask-H") || "0", 10);
  const blob = await res.blob();
  const objUrl = URL.createObjectURL(blob);
  const im = await loadImageEl(objUrl);
  if (state.stampMaskEl && state.stampMaskEl.dataset && state.stampMaskEl.dataset.url) {
    URL.revokeObjectURL(state.stampMaskEl.dataset.url);
  }
  im.dataset.url = objUrl;
  state.stampMaskEl = im;
  state.stampMaskW = mw || im.width;
  state.stampMaskH = mh || im.height;
  state.stampMaskKey = key;
  render();
}

const MAX_MASK_SIDE = 2560;
const MAX_DISP_SIDE = 2048;
let _renderRaf = 0;
let _sharpTimer = 0;
let _fastRender = false;
function markInteracting() {
  _fastRender = true;
  clearTimeout(_sharpTimer);
  _sharpTimer = setTimeout(() => {
    _fastRender = false;
    scheduleRender();
  }, 110);
}
function scheduleRender() {
  if (_renderRaf) return;
  _renderRaf = requestAnimationFrame(() => {
    _renderRaf = 0;
    render();
  });
}
function drawImageClipped(targetCtx, srcEl, imgW, imgH, vw, vh) {
  if (!srcEl) return;
  const swFull = srcEl.naturalWidth || srcEl.width || 0;
  const shFull = srcEl.naturalHeight || srcEl.height || 0;
  if (!swFull || !shFull || !imgW || !imgH) return;
  const ix1 = Math.max(0, state.cx - (vw / 2) / state.zoom);
  const iy1 = Math.max(0, state.cy - (vh / 2) / state.zoom);
  const ix2 = Math.min(imgW, state.cx + (vw / 2) / state.zoom);
  const iy2 = Math.min(imgH, state.cy + (vh / 2) / state.zoom);
  if (ix2 <= ix1 || iy2 <= iy1) return;
  const sx = (ix1 / imgW) * swFull;
  const sy = (iy1 / imgH) * shFull;
  const sw = ((ix2 - ix1) / imgW) * swFull;
  const sh = ((iy2 - iy1) / imgH) * shFull;
  const dx = (ix1 - state.cx) * state.zoom + vw / 2;
  const dy = (iy1 - state.cy) * state.zoom + vh / 2;
  const dw = (ix2 - ix1) * state.zoom;
  const dh = (iy2 - iy1) * state.zoom;
  targetCtx.drawImage(srcEl, sx, sy, sw, sh, dx, dy, dw, dh);
}
function resetMaskCanvases(w, h) {
  const maxDim = Math.max(w || 1, h || 1);
  const ms = Math.min(1.0, MAX_MASK_SIDE / maxDim);
  state.maskScale = ms;
  const mw = Math.max(1, Math.round((w || 1) * ms));
  const mh = Math.max(1, Math.round((h || 1) * ms));
  state.maskCanvas.width = mw;
  state.maskCanvas.height = mh;
  state.tmpCanvas.width = mw;
  state.tmpCanvas.height = mh;
  state.hasMask = false;
}
function buildDisplayProxy(imgEl, w, h) {
  if (!imgEl || Math.max(w || 0, h || 0) <= MAX_DISP_SIDE) return null;
  const s = MAX_DISP_SIDE / Math.max(w, h);
  const c = document.createElement("canvas");
  c.width = Math.max(1, Math.round(w * s));
  c.height = Math.max(1, Math.round(h * s));
  const cx = c.getContext("2d");
  if (!cx) return null;
  cx.imageSmoothingEnabled = true;
  cx.drawImage(imgEl, 0, 0, c.width, c.height);
  return c;
}

function clearPendingMask() {
  if (!state.curr) return;
  clearTimeout(_queueUiTimer); _queueUiTimer = 0;
  state.maskCtx.clearRect(0, 0, state.maskCanvas.width, state.maskCanvas.height);
  state.hasMask = false;
  updateQueueUI(0);
  scheduleRender();
}
const _pxCountCanvas = document.createElement("canvas");
const _pxCountCtx = _pxCountCanvas.getContext("2d", { willReadFrequently: true });
function countMaskPixels() {
  if (!state.hasMask || !state.curr || !_pxCountCtx) return 0;
  const mw = state.maskCanvas.width, mh = state.maskCanvas.height;
  const s = Math.min(1.0, 256 / Math.max(mw, mh, 1));
  const cw = Math.max(1, Math.round(mw * s));
  const ch = Math.max(1, Math.round(mh * s));
  if (_pxCountCanvas.width !== cw) _pxCountCanvas.width = cw;
  if (_pxCountCanvas.height !== ch) _pxCountCanvas.height = ch;
  _pxCountCtx.clearRect(0, 0, cw, ch);
  _pxCountCtx.drawImage(state.maskCanvas, 0, 0, cw, ch);
  const d = _pxCountCtx.getImageData(0, 0, cw, ch).data;
  let c = 0;
  for (let i = 3; i < d.length; i += 4) if (d[i] > 20) c++;
  if (c === 0) return 0;
  const fullScale = (state.maskScale || 1.0) * s;
  return Math.round(c / (fullScale * fullScale));
}
let _queueUiTimer = 0;
function scheduleUpdateQueueUI() {
  clearTimeout(_queueUiTimer);
  _queueUiTimer = setTimeout(() => {
    _queueUiTimer = 0;
    const est = state.hasMask ? countMaskPixels() : 0;
    if (state.hasMask && est === 0) state.hasMask = false;
    updateQueueUI(est);
  }, 60);
}
function updateQueueUI(precomputedPx = null) {
  const show = state.queueMode || state.hasMask;
  const qa = $("queueActions");
  if (qa) qa.style.display = show ? "flex" : "none";
  const px = precomputedPx !== null ? precomputedPx : (state.hasMask ? countMaskPixels() : 0);
  $("queuePx").textContent = px > 0 ? px.toLocaleString() : "0";
}

function render() {
  if (_renderRaf) { cancelAnimationFrame(_renderRaf); _renderRaf = 0; }
  const r = vp.getBoundingClientRect();
  const vw = r.width, vh = r.height;
  ctx.clearRect(0, 0, vw, vh);
  ctx.fillStyle = "#0d0f13";
  ctx.fillRect(0, 0, vw, vh);
  if (!state.curr || !state.currImgEl) return;

  const W = state.curr.w, H = state.curr.h;
  const tl = imgToScreen(0, 0);
  const drawW = W * state.zoom, drawH = H * state.zoom;
  const useDispProxy = Math.max(drawW, drawH) <= MAX_DISP_SIDE;

  // Outer margin guide box
  const m = state.margin;
  const mtl = imgToScreen(-m, -m);
  ctx.fillStyle = "#161920";
  ctx.fillRect(mtl.x, mtl.y, (W + 2 * m) * state.zoom, (H + 2 * m) * state.zoom);
  ctx.strokeStyle = "#262b35";
  ctx.lineWidth = 1;
  ctx.setLineDash([5, 5]);
  ctx.strokeRect(mtl.x, mtl.y, (W + 2 * m) * state.zoom, (H + 2 * m) * state.zoom);
  ctx.setLineDash([]);

  // Crisp image scaling when zoomed in
  ctx.imageSmoothingEnabled = state.zoom < 2.2;

  // Always clip source rect to the visible viewport; use <=2048px proxy while actively zooming/dragging/brushing
  const preferProxy = _fastRender || useDispProxy;
  const useOrigFull = state.holdCompare && state.origImgEl;
  const baseEl = useOrigFull
    ? ((preferProxy && state.origDispEl) || state.origImgEl)
    : ((preferProxy && state.currDispEl) || state.currImgEl);
  drawImageClipped(ctx, baseEl, W, H, vw, vh);

  // Split-screen compare mode
  if (state.splitCompare && !state.holdCompare && state.origImgEl) {
    const sx = vw * state.splitPos;
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, sx, vh);
    ctx.clip();
    const origEl = (preferProxy && state.origDispEl) || state.origImgEl;
    drawImageClipped(ctx, origEl, W, H, vw, vh);
    ctx.restore();
    ctx.strokeStyle = "#3b82f6";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(sx, 0); ctx.lineTo(sx, vh); ctx.stroke();
    ctx.fillStyle = "rgba(0,0,0,.68)";
    const lblOrig = ft("cmp_orig"), lblFix = ft("cmp_fixed");
    ctx.font = "11px sans-serif";
    const wO = Math.ceil(ctx.measureText(lblOrig).width) + 16;
    const wF = Math.ceil(ctx.measureText(lblFix).width) + 16;
    ctx.fillRect(sx - wO - 8, 12, wO, 20);
    ctx.fillRect(sx + 8, 12, wF, 20);
    ctx.fillStyle = "#fff";
    ctx.fillText(lblOrig, sx - wO, 26);
    ctx.fillText(lblFix, sx + 16, 26);
  }

  // Real image border frame
  ctx.strokeStyle = "#6a7385";
  ctx.lineWidth = 1;
  ctx.strokeRect(tl.x, tl.y, drawW, drawH);

  // Pending queue mask overlay (green)
  if (state.hasMask) {
    ctx.save();
    ctx.globalAlpha = 0.52;
    drawImageClipped(ctx, state.maskCanvas, W, H, vw, vh);
    ctx.restore();
  }
  // Active instant brush stroke overlay
  if (state.drawing && state.drawTool === "brush" && !state.queueMode) {
    ctx.save();
    ctx.globalAlpha = 0.55;
    drawImageClipped(ctx, state.tmpCanvas, W, H, vw, vh);
    ctx.restore();
  }
  // Active rect preview
  if (state.drawing && (state.drawTool === "rect" || state.drawTool === "crop_stamp") && state.rectStart && state.rectEnd) {
    const p1 = imgToScreen(state.rectStart.x, state.rectStart.y);
    const p2 = imgToScreen(state.rectEnd.x, state.rectEnd.y);
    const rx = Math.min(p1.x, p2.x), ry = Math.min(p1.y, p2.y);
    const rw = Math.abs(p2.x - p1.x), rh = Math.abs(p2.y - p1.y);
    const isCrop = state.drawTool === "crop_stamp";
    ctx.fillStyle = isCrop ? "rgba(245, 158, 11, 0.22)" : "rgba(34, 197, 94, 0.25)";
    ctx.fillRect(rx, ry, rw, rh);
    ctx.strokeStyle = isCrop ? "#f59e0b" : "#22c55e";
    ctx.lineWidth = 1.8;
    if (isCrop) ctx.setLineDash([6, 4]);
    ctx.strokeRect(rx, ry, rw, rh);
    ctx.setLineDash([]);
  }

  // Cursor overlays
  if (state.cursorImg && !state.panning && !state.spaceHeld && !state.draggingSplit) {
    const cp = state.cursorImg;
    if (state.tool === "stamp" && !state.drawing && state.stampMaskEl) {
      const mw = state.stampMaskW || state.stampMaskEl.width;
      const mh = state.stampMaskH || state.stampMaskEl.height;
      const ox = cp.x - mw / 2;
      const oy = cp.y - mh / 2;
      const stPos = imgToScreen(ox, oy);
      ctx.drawImage(state.stampMaskEl, stPos.x, stPos.y, mw * state.zoom, mh * state.zoom);
      const sc = imgToScreen(cp.x, cp.y);
      ctx.strokeStyle = "#ffff00";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(sc.x - 8, sc.y); ctx.lineTo(sc.x + 8, sc.y);
      ctx.moveTo(sc.x, sc.y - 8); ctx.lineTo(sc.x, sc.y + 8);
      ctx.stroke();
    } else if (state.tool === "brush" || state.tool === "eraser" || (state.drawing && (state.drawTool === "brush" || state.drawTool === "eraser"))) {
      const sc = imgToScreen(cp.x, cp.y);
      const isEr = state.tool === "eraser" || (state.drawing && state.drawTool === "eraser");
      ctx.save();
      ctx.strokeStyle = isEr ? "#fb7185" : "#4ade80";
      ctx.lineWidth = 1.5;
      if (isEr) ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.arc(sc.x, sc.y, state.brushRadius * state.zoom, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
  }
}

function updateStatus(msg = null) {
  if (state.curr) {
    $("stFile").textContent = `[${state.curr.idx + 1}/${state.images.length}] ${state.curr.name}`;
    $("stDim").textContent = `${state.curr.w}×${state.curr.h}`;
    $("dirtyBadge").style.display = state.curr.dirty ? "" : "none";
    $("btnUndo").disabled = state.curr.undo_count === 0;
    $("btnRedo").disabled = state.curr.redo_count === 0;
    $("backendBadge").textContent = state.curr.backend || "lama";
    $("backendBadge").classList.toggle("lama", state.curr.backend === "lama");
  }
  $("stZoom").textContent = `${Math.round(state.zoom * 100)}%`;
  if (msg !== null) $("stMsg").textContent = msg;
}
function setStatusFrom(fn) {
  state._statusUpdater = fn;
  updateStatus(fn());
}

function syncListItem(curr) {
  const item = state.images[curr.idx];
  if (item) {
    item.dirty = curr.dirty;
    item.saved = curr.saved;
  }
  renderImageList();
}

function itemMatchesFilter(it) {
  const q = state.search.trim().toLowerCase();
  if (state.filter === "dirty" && !it.dirty) return false;
  if (state.filter === "unmatched" && !it.unmatched) return false;
  if (q && !it.name.toLowerCase().includes(q)) return false;
  return true;
}

function thumbUrlForItem(it) {
  return apiUrl(`/api/thumb?idx=${it.idx}&v=${state.thumbRev}_${it.rev || 1}_${it.saved ? 2 : 1}`);
}

function renderTagsHtml(it) {
  return `
    ${it.uploaded ? `<span class="tag up">${ft("tag_up")}</span>` : ""}
    ${it.saved ? `<span class="tag saved">${ft("tag_saved")}</span>` : ""}
    ${it.dirty ? `<span class="tag dirty">${ft("tag_dirty")}</span>` : ""}
    ${it.unmatched ? `<span class="tag um">${ft("tag_um")}</span>` : ""}`;
}

function createImageItemEl(it) {
  const div = document.createElement("div");
  div.dataset.imgIdx = String(it.idx);
  div.className = "img-item" + (state.curr && state.curr.idx === it.idx ? " active" : "");
  div.innerHTML = `
    <img loading="lazy" src="${thumbUrlForItem(it)}" />
    <div class="img-meta">
      <div class="img-name" title="${it.name}">${it.idx + 1}. ${it.name}</div>
      <div class="img-tags">${renderTagsHtml(it)}</div>
    </div>`;
  div.onclick = () => switchImage(it.idx);
  return div;
}

function renderImageList() {
  const list = $("imgList");
  list.innerHTML = "";
  let unmatchedCount = 0;
  for (const it of state.images) if (it.unmatched) unmatchedCount++;
  $("tabUnmatched").textContent = unmatchedCount ? `${ft("f_um")}(${unmatchedCount})` : ft("f_um");

  for (const it of state.images) {
    if (!itemMatchesFilter(it)) continue;
    list.appendChild(createImageItemEl(it));
  }
}

let _syncInFlight = false;
async function runIncrementalSync() {
  if (!fixStateReady || _syncInFlight) return;
  _syncInFlight = true;
  try {
    const res = await fetch(apiUrl("/api/sync"));
    if (!res.ok) return;
    const data = await res.json();
    if (!data || !data.ok) return;
    const list = $("imgList");
    let countChanged = false;
    if (Array.isArray(data.added) && data.added.length > 0) {
      const frag = document.createDocumentFragment();
      for (const it of data.added) {
        if (it.idx >= state.images.length) state.images.push(it);
        else state.images[it.idx] = it;
        if (itemMatchesFilter(it)) frag.appendChild(createImageItemEl(it));
        countChanged = true;
      }
      if (frag.childNodes.length > 0) list.appendChild(frag);
    }
    if (Array.isArray(data.updated) && data.updated.length > 0) {
      for (const it of data.updated) {
        state.images[it.idx] = it;
        const el = list.querySelector(`.img-item[data-img-idx="${it.idx}"]`);
        if (el) {
          const imgEl = el.querySelector("img");
          if (imgEl) imgEl.src = thumbUrlForItem(it);
          const tagsEl = el.querySelector(".img-tags");
          if (tagsEl) tagsEl.innerHTML = renderTagsHtml(it);
        }
      }
    }
    if (countChanged || data.unmatched_changed) {
      let um = 0;
      for (const it of state.images) if (it.unmatched) um++;
      $("tabUnmatched").textContent = um ? `${ft("f_um")}(${um})` : ft("f_um");
    }
    if (data.curr_changed) {
      if (!data.curr_dirty) {
        await refreshCurrImages(true);
      } else {
        toast(fixLang === "en"
          ? "Current image updated externally (kept your unsaved edits)"
          : "当前图片已在外部更新（保留了你的未保存编辑）", 3200);
      }
    }
  } catch {
  } finally {
    _syncInFlight = false;
  }
}

function renderStamps() {
  const grid = $("stampGrid");
  grid.innerHTML = "";
  state.stamps.forEach((st, i) => {
    const d = document.createElement("div");
    d.className = "stamp-card" + (i === state.stampIdx ? " active" : "");
    d.title = `${st.name} (${st.desc}, ${ft("lbl_fill")} ${(st.fill * 100).toFixed(1)}%)`;
    d.innerHTML = `<img src="${st.thumb}" /><span>${st.name}</span>`;
    d.onclick = () => selectStamp(i);
    grid.appendChild(d);
  });
}

function selectStamp(i) {
  if (!state.stamps.length) return;
  state.stampIdx = (i + state.stamps.length) % state.stamps.length;
  renderStamps();
  scheduleStampMask();
  const name = state.stamps[state.stampIdx].name;
  setStatusFrom(() => `${ft("lbl_stamp")}: ${name}`);
}

function setTool(t) {
  if (t === "eraser" && !state.queueMode) {
    state.queueMode = true;
    syncControls();
    toast(ft("msg_eraser_queue"));
  }
  state.tool = t;
  document.querySelectorAll(".btn.tool").forEach((b) => b.classList.toggle("active", b.dataset.tool === t));
  if (t !== "crop_stamp" && $("btnCropStamp")) $("btnCropStamp").classList.remove("active");
  canvas.style.cursor = t === "pan" ? "grab" : ((t === "brush" || t === "eraser") ? "none" : "crosshair");
  render();
}

function syncControls() {
  $("rngScale").value = state.scale;
  if (document.activeElement !== $("numScale")) $("numScale").value = state.scale.toFixed(2);
  $("rngAngle").value = state.angle;
  if (document.activeElement !== $("numAngle")) $("numAngle").value = state.angle.toFixed(1);
  $("rngDilate").value = state.dilate;
  if (document.activeElement !== $("numDilate")) $("numDilate").value = String(state.dilate);
  $("rngBrush").value = state.brushRadius;
  if (document.activeElement !== $("numBrush")) $("numBrush").value = String(state.brushRadius);
  $("chkClose").checked = state.close;
  $("chkSnap").checked = state.autoSnap;
  $("chkQueue").checked = state.queueMode;
  updateQueueUI();
}

async function refreshCurrImages(resetOrig = false) {
  const v = state.curr.version;
  state.currImgEl = await loadImageEl(apiUrl(`/api/image/curr?v=${v}`));
  state.currDispEl = buildDisplayProxy(state.currImgEl, state.curr.w, state.curr.h);
  if (resetOrig || !state.origImgEl) {
    if (state.curr.undo_count === 0 && !state.curr.dirty) {
      // Unmodified image: reuse already-loaded currImgEl & display proxy
      state.origImgEl = state.currImgEl;
      state.origDispEl = state.currDispEl;
    } else {
      state.origImgEl = await loadImageEl(apiUrl(`/api/image/orig?idx=${state.curr.idx}&t=${Date.now()}`));
      state.origDispEl = buildDisplayProxy(state.origImgEl, state.curr.w, state.curr.h);
    }
  }
}

async function switchImage(idx) {
  if (state.busy) return;
  if (state.curr && state.curr.dirty && idx !== state.curr.idx) {
    if (!confirm(ft("confirm_switch"))) return;
  }
  setBusy(true, ft("busy_load"));
  try {
    state.curr = await apiPost("/api/load_image", { idx });
    resetMaskCanvases(state.curr.w, state.curr.h);
    clearPendingMask();
    await refreshCurrImages(true);
    fitView();
    syncListItem(state.curr);
    const openedName = state.curr.name;
    setStatusFrom(() => `${ft("st_opened")} ${openedName}`);
  } catch (e) {
    toast(ft("msg_load_fail") + e.message);
  } finally {
    setBusy(false);
  }
}

async function doAutoFit() {
  if (state.busy || !state.curr) return;
  setBusy(true, ft("busy_autofit"));
  try {
    const r = await apiPost("/api/auto_fit", { stamp_idx: state.stampIdx });
    if (r.ok) {
      state.scale = r.scale;
      state.angle = r.angle;
      syncControls();
      await fetchStampMask();
      const msgFn = () => `${ft("msg_fit_ok")}: scale=${r.scale.toFixed(2)}×, angle=${r.angle >= 0 ? "+" : ""}${r.angle.toFixed(1)}°, NCC=${r.ncc.toFixed(2)}`;
      toast(msgFn()); setStatusFrom(msgFn);
    } else {
      toast(`${ft("msg_fit_low")} (NCC=${r.ncc.toFixed(2)})${ft("msg_fit_hint")}`);
      state._statusUpdater = null;
      updateStatus(`Auto-fit NCC=${r.ncc.toFixed(2)}`);
    }
  } finally {
    setBusy(false);
  }
}

function drawBrushSegment(tCtx, p1, p2, erase = false) {
  const ms = state.maskScale || 1.0;
  tCtx.save();
  if (erase) tCtx.globalCompositeOperation = "destination-out";
  tCtx.strokeStyle = "#22c55e";
  tCtx.fillStyle = "#22c55e";
  tCtx.lineWidth = Math.max(2, state.brushRadius * 2 * ms);
  tCtx.lineCap = "round";
  tCtx.lineJoin = "round";
  tCtx.beginPath();
  tCtx.moveTo(p1.x * ms, p1.y * ms);
  tCtx.lineTo(p2.x * ms, p2.y * ms);
  tCtx.stroke();
  tCtx.restore();
}

function drawRectOnMask(tCtx, p1, p2) {
  const ms = state.maskScale || 1.0;
  const x1 = Math.max(0, Math.min(state.curr.w, Math.min(p1.x, p2.x))) * ms;
  const y1 = Math.max(0, Math.min(state.curr.h, Math.min(p1.y, p2.y))) * ms;
  const x2 = Math.max(0, Math.min(state.curr.w, Math.max(p1.x, p2.x))) * ms;
  const y2 = Math.max(0, Math.min(state.curr.h, Math.max(p1.y, p2.y))) * ms;
  if (x2 > x1 && y2 > y1) {
    tCtx.fillStyle = "#22c55e";
    tCtx.fillRect(x1, y1, x2 - x1, y2 - y1);
  }
}

async function applyMaskCanvas(mCanvas, label) {
  if (state.busy || !state.curr) return;
  setBusy(true, `${label} · ${ft("busy_repair")}`);
  try {
    const b64 = mCanvas.toDataURL("image/png");
    const r = await apiPost("/api/apply_mask", { mask_b64: b64 });
    state.curr = r.state;
    await refreshCurrImages(false);
    syncListItem(state.curr);
    setStatusFrom(() => `${ft("msg_repaired")} ${r.pixels} px (${r.backend}, ${r.ms}ms)`);
  } catch (e) {
    toast(ft("msg_repair_fail") + e.message);
  } finally {
    setBusy(false);
    render();
  }
}

async function flushQueue() {
  if (!state.hasMask) return toast(ft("msg_queue_empty"));
  await applyMaskCanvas(state.maskCanvas, ft("lbl_queue_batch"));
  clearPendingMask();
}

async function handleStampClick(ix, iy) {
  if (state.busy || !state.curr) return;
  if (state.queueMode) {
    const r = await apiPost("/api/stamp_action", {
      stamp_idx: state.stampIdx, cx: ix, cy: iy,
      scale: state.scale, angle: state.angle, dilate: state.dilate,
      close: state.close, auto_snap: state.autoSnap, heal: false,
    });
    if (state.stampMaskEl) {
      const ms = state.maskScale || 1.0;
      const mw = state.stampMaskW || state.stampMaskEl.width;
      const mh = state.stampMaskH || state.stampMaskEl.height;
      state.maskCtx.save();
      state.maskCtx.drawImage(state.stampMaskEl, (r.tx - mw / 2) * ms, (r.ty - mh / 2) * ms, mw * ms, mh * ms);
      state.maskCtx.restore();
      state.hasMask = true;
      updateQueueUI();
      render();
    }
    const snapFn = () => r.snapped ? `${ft("lbl_snap")}(${r.dx>=0?"+":""}${r.dx},${r.dy>=0?"+":""}${r.dy}) NCC ${r.ncc0}→${r.ncc1}` : `click NCC=${r.ncc0}`;
    setStatusFrom(() => `${ft("msg_queued")} (${r.tx},${r.ty}) · ${snapFn()}`);
    return;
  }

  setBusy(true, ft("busy_stamp"));
  try {
    const r = await apiPost("/api/stamp_action", {
      stamp_idx: state.stampIdx, cx: ix, cy: iy,
      scale: state.scale, angle: state.angle, dilate: state.dilate,
      close: state.close, auto_snap: state.autoSnap, heal: true,
    });
    state.curr = r.state;
    await refreshCurrImages(false);
    syncListItem(state.curr);
    const snapFn = () => r.snapped ? `${ft("lbl_snap")}(${r.dx>=0?"+":""}${r.dx},${r.dy>=0?"+":""}${r.dy}) NCC ${r.ncc0}→${r.ncc1}` : `NCC=${r.ncc0}`;
    setStatusFrom(() => `${ft("msg_stamp_done")} ${r.pixels}px (${r.backend||"-"}, ${r.ms||0}ms) · ${snapFn()}`);
  } catch (e) {
    toast(ft("msg_stamp_fail") + e.message);
  } finally {
    setBusy(false);
    render();
  }
}

async function doUndo() {
  if (state.hasMask) { clearPendingMask(); return toast(ft("msg_cleared_q")); }
  if (state.busy || !state.curr || state.curr.undo_count === 0) return;
  state.curr = await apiPost("/api/undo");
  await refreshCurrImages(false);
  syncListItem(state.curr);
  const left = state.curr.undo_count;
  setStatusFrom(() => `${ft("msg_undo_left")}${left}${ft("msg_undo_unit")}`);
  render();
}
async function doRedo() {
  if (state.busy || !state.curr || state.curr.redo_count === 0) return;
  state.curr = await apiPost("/api/redo");
  await refreshCurrImages(false);
  syncListItem(state.curr);
  setStatusFrom(() => ft("msg_redo"));
  render();
}
async function doReset() {
  if (state.busy || !state.curr) return;
  clearPendingMask();
  state.curr = await apiPost("/api/reset");
  await refreshCurrImages(false);
  syncListItem(state.curr);
  toast(ft("msg_reset"));
  render();
}
async function doSave(nextAfter = false) {
  if (state.busy || !state.curr) return;
  setBusy(true, ft("busy_save"));
  let ok = false;
  try {
    const r = await apiPost("/api/save");
    state.curr = r.state;
    ok = r.ok;
    syncListItem(state.curr);
    if (ok) {
      toast(`${ft("msg_saved")}: ${state.curr.save_name}`);
      setStatusFrom(() => `${ft("msg_saved")} ${r.path}`);
      if (API_BASE && window.parent && window.parent !== window) {
        window.parent.postMessage({ type: "fix_saved", name: state.curr.name }, "*");
      }
    }
    else toast(ft("msg_save_fail"));
  } finally {
    setBusy(false);
  }
  if (ok && nextAfter && state.curr.idx + 1 < state.images.length) {
    await switchImage(state.curr.idx + 1);
  }
}

// Mouse interactions
canvas.addEventListener("contextmenu", (e) => e.preventDefault());
canvas.addEventListener("mousedown", (e) => {
  if (!state.curr || state.busy) return;
  const pt = screenToImg(e.clientX, e.clientY);

  // Split compare divider drag
  if (state.splitCompare && Math.abs(pt.sx - pt.vw * state.splitPos) < 10 && e.button === 0) {
    state.draggingSplit = true;
    return;
  }

  // Pan: middle button, Space+left, or Pan tool
  if (e.button === 1 || state.tool === "pan" || (e.button === 0 && state.spaceHeld)) {
    state.panning = true;
    state.panStartX = e.clientX; state.panStartY = e.clientY;
    state.panStartCx = state.cx; state.panStartCy = state.cy;
    canvas.style.cursor = "grabbing";
    return;
  }

  // Right drag always draws (brush, eraser, or rect)
  const isRight = e.button === 2;
  if (isRight || (e.button === 0 && (state.tool === "brush" || state.tool === "eraser" || state.tool === "rect" || state.tool === "crop_stamp"))) {
    state.drawing = true;
    state.drawTool = (!isRight && state.tool === "crop_stamp")
      ? "crop_stamp"
      : ((!isRight && state.tool === "eraser") ? "eraser" : ((state.tool === "rect") ? "rect" : "brush"));
    const cpt = { x: Math.max(0, Math.min(state.curr.w - 1, pt.x)), y: Math.max(0, Math.min(state.curr.h - 1, pt.y)) };
    if (state.drawTool === "rect" || state.drawTool === "crop_stamp") {
      state.rectStart = cpt; state.rectEnd = cpt;
    } else if (state.drawTool === "eraser") {
      state.lastPt = cpt;
      if (state.hasMask) drawBrushSegment(state.maskCtx, cpt, cpt, true);
    } else {
      state.lastPt = cpt;
      if (!state.queueMode) {
        state.tmpCtx.clearRect(0, 0, state.tmpCanvas.width, state.tmpCanvas.height);
        drawBrushSegment(state.tmpCtx, cpt, cpt);
      } else {
        drawBrushSegment(state.maskCtx, cpt, cpt);
        state.hasMask = true;
      }
    }
    scheduleRender();
    return;
  }

  if (e.button === 0 && state.tool === "stamp") {
    handleStampClick(Math.round(pt.x), Math.round(pt.y));
  }
});

window.addEventListener("mousemove", (e) => {
  if (!state.curr) return;
  const pt = screenToImg(e.clientX, e.clientY);
  state.cursorImg = { x: pt.x, y: pt.y };
  $("stCoord").textContent = `${Math.round(pt.x)}, ${Math.round(pt.y)}`;

  if (state.draggingSplit) {
    state.splitPos = Math.max(0.05, Math.min(0.95, pt.sx / pt.vw));
    markInteracting();
    scheduleRender();
    return;
  }
  if (state.panning) {
    state.cx = state.panStartCx - (e.clientX - state.panStartX) / state.zoom;
    state.cy = state.panStartCy - (e.clientY - state.panStartY) / state.zoom;
    clampView();
    markInteracting();
    scheduleRender();
    return;
  }
  if (state.drawing) {
    markInteracting();
    const cpt = { x: Math.max(0, Math.min(state.curr.w - 1, pt.x)), y: Math.max(0, Math.min(state.curr.h - 1, pt.y)) };
    if (state.drawTool === "rect" || state.drawTool === "crop_stamp") {
      state.rectEnd = cpt;
    } else if (state.drawTool === "eraser") {
      if (state.hasMask) drawBrushSegment(state.maskCtx, state.lastPt || cpt, cpt, true);
      state.lastPt = cpt;
    } else {
      const targetCtx = state.queueMode ? state.maskCtx : state.tmpCtx;
      drawBrushSegment(targetCtx, state.lastPt || cpt, cpt);
      state.lastPt = cpt;
      if (state.queueMode) state.hasMask = true;
    }
    scheduleRender();
    return;
  }
  if (e.target !== canvas) return;
  scheduleRender();
});

window.addEventListener("mouseup", async () => {
  if (state.draggingSplit) { state.draggingSplit = false; return; }
  if (state.panning) {
    state.panning = false;
    canvas.style.cursor = state.tool === "pan" || state.spaceHeld ? "grab" : ((state.tool === "brush" || state.tool === "eraser") ? "none" : "crosshair");
    return;
  }
  if (!state.drawing) return;
  state.drawing = false;

  if (state.drawTool === "crop_stamp" && state.rectStart && state.rectEnd) {
    const p1 = state.rectStart, p2 = state.rectEnd;
    state.rectStart = null; state.rectEnd = null;
    $("btnCropStamp").classList.remove("active");
    const x1 = Math.round(Math.min(p1.x, p2.x)), y1 = Math.round(Math.min(p1.y, p2.y));
    const x2 = Math.round(Math.max(p1.x, p2.x)), y2 = Math.round(Math.max(p1.y, p2.y));
    if (x2 - x1 >= 16 && y2 - y1 >= 12) {
      const defName = `wm_${Date.now() % 100000}`;
      const nm = prompt(ft("prompt_stamp_name"), defName);
      if (nm !== null) {
        setBusy(true, ft("busy_crop"));
        try {
          const r = await apiPost("/api/save_stamp", { name: nm, x1, y1, x2, y2 });
          if (r.ok) {
            state.stamps = r.stamps;
            state.stampIdx = r.new_idx;
            state.stampMaskKey = "";
            renderStamps();
            setTool("stamp");
            await fetchStampMask();
            toast(fixLang === "en"
              ? `Saved ${r.file} (${r.w}x${r.h}, ${(r.fill*100).toFixed(1)}%) and selected as active stamp`
              : `已存模板 ${r.file}（${r.w}x${r.h}, ${(r.fill*100).toFixed(1)}%）并切换为当前盖章`, 3600);
            if (API_BASE && window.parent && window.parent !== window) {
              window.parent.postMessage({ type: "fix_stamp_added", file: r.file }, "*");
            }
          } else {
            toast(r.error || ft("msg_crop_fail"), 3800);
          }
        } catch (e) {
          toast(ft("msg_save_stamp_fail") + e.message, 3400);
        } finally {
          setBusy(false);
        }
      }
    }
    if (state.tool === "crop_stamp") setTool("stamp");
    render();
    return;
  }

  if (state.drawTool === "rect" && state.rectStart && state.rectEnd) {
    const p1 = state.rectStart, p2 = state.rectEnd;
    state.rectStart = null; state.rectEnd = null;
    if (state.queueMode) {
      drawRectOnMask(state.maskCtx, p1, p2);
      state.hasMask = true;
      updateQueueUI();
      render();
    } else {
      state.tmpCtx.clearRect(0, 0, state.tmpCanvas.width, state.tmpCanvas.height);
      drawRectOnMask(state.tmpCtx, p1, p2);
      await applyMaskCanvas(state.tmpCanvas, ft("lbl_rect"));
      state.tmpCtx.clearRect(0, 0, state.tmpCanvas.width, state.tmpCanvas.height);
    }
  } else if (state.drawTool === "eraser") {
    state.lastPt = null;
    scheduleUpdateQueueUI();
    scheduleRender();
  } else if (state.drawTool === "brush") {
    state.lastPt = null;
    if (state.queueMode) {
      scheduleUpdateQueueUI();
      scheduleRender();
    } else {
      await applyMaskCanvas(state.tmpCanvas, ft("lbl_brush"));
      state.tmpCtx.clearRect(0, 0, state.tmpCanvas.width, state.tmpCanvas.height);
    }
  }
});

canvas.addEventListener("mouseleave", () => { state.cursorImg = null; scheduleRender(); });

canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  if (!state.curr) return;
  const up = e.deltaY < 0;
  if (e.altKey) {
    const factor = e.ctrlKey ? (up ? 1.02 : 0.98) : (up ? 1.05 : 0.95);
    state.scale = Math.max(0.15, Math.min(4.0, +(state.scale * factor).toFixed(3)));
    syncControls(); scheduleStampMask();
  } else if (e.shiftKey) {
    state.brushRadius = Math.max(3, Math.min(80, state.brushRadius + (up ? 2 : -2)));
    syncControls(); render();
  } else {
    const pt = screenToImg(e.clientX, e.clientY);
    setZoomCentered(state.zoom * (up ? 1.18 : 0.85), pt.x, pt.y);
  }
}, { passive: false });

// Keyboard shortcuts
window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" && (e.target.type === "text" || e.target.type === "number")) return;
  const k = e.key;
  if (k === " " && !state.queueMode) {
    e.preventDefault();
    state.spaceHeld = true;
    canvas.style.cursor = "grab";
    return;
  }
  if (k === " " && state.queueMode) { e.preventDefault(); flushQueue(); return; }
  if (k === "\\") { state.holdCompare = true; $("compareLabel").classList.add("show"); render(); return; }
  if (k === "1") setTool("stamp");
  else if (k === "2") setTool("brush");
  else if (k === "3") setTool("eraser");
  else if (k === "4") setTool("rect");
  else if (k === "5") setTool("pan");
  else if (k === "0") fitView();
  else if (k === "z" || k === "Z") doUndo();
  else if (k === "y" || k === "Y") doRedo();
  else if (k === "r" || k === "R") doReset();
  else if (k === "s" || k === "S") { e.preventDefault(); doSave(false); }
  else if (k === "Enter") { e.preventDefault(); doSave(true); }
  else if (k === "f" || k === "F") doAutoFit();
  else if (k === "a" || k === "A") { state.autoSnap = !state.autoSnap; syncControls(); }
  else if (k === "c" || k === "C") { state.close = !state.close; syncControls(); scheduleStampMask(); }
  else if (k === "d" || k === "D") { state.dilate = (state.dilate + 1) % 7; syncControls(); scheduleStampMask(); }
  else if (k === "m" || k === "M") { state.queueMode = !state.queueMode; if (!state.queueMode) { clearPendingMask(); if (state.tool === "eraser") setTool("brush"); } syncControls(); toast(state.queueMode ? ft("msg_queue_on") : ft("msg_queue_off")); }
  else if (k === "q") { state.angle = Math.max(-45, state.angle - 1); syncControls(); scheduleStampMask(); }
  else if (k === "Q") { state.angle = Math.max(-45, state.angle - 5); syncControls(); scheduleStampMask(); }
  else if (k === "e") { state.angle = Math.min(45, state.angle + 1); syncControls(); scheduleStampMask(); }
  else if (k === "E") { state.angle = Math.min(45, state.angle + 5); syncControls(); scheduleStampMask(); }
  else if (k === "-" || k === "_") { state.scale = Math.max(0.15, +(state.scale * 0.95).toFixed(3)); syncControls(); scheduleStampMask(); }
  else if (k === "=" || k === "+") { state.scale = Math.min(4.0, +(state.scale * 1.05).toFixed(3)); syncControls(); scheduleStampMask(); }
  else if (k === "[") selectStamp(state.stampIdx - 1);
  else if (k === "]") selectStamp(state.stampIdx + 1);
  else if (k === "n" || k === "N") { if (state.curr && state.curr.idx + 1 < state.images.length) switchImage(state.curr.idx + 1); }
  else if (k === "p" || k === "P") { if (state.curr && state.curr.idx - 1 >= 0) switchImage(state.curr.idx - 1); }
});
window.addEventListener("keyup", (e) => {
  if (e.key === " ") {
    state.spaceHeld = false;
    if (!state.panning) canvas.style.cursor = state.tool === "pan" ? "grab" : (state.tool === "brush" ? "none" : "crosshair");
  }
  if (e.key === "\\") { state.holdCompare = false; $("compareLabel").classList.remove("show"); render(); }
});

// Wire controls
document.querySelectorAll(".btn.tool").forEach((b) => (b.onclick = () => setTool(b.dataset.tool)));
$("btnUndo").onclick = doUndo;
$("btnRedo").onclick = doRedo;
$("btnReset").onclick = doReset;
$("btnSave").onclick = () => doSave(false);
$("btnSaveNext").onclick = () => doSave(true);
if ($("btnDownload")) {
  $("btnDownload").onclick = () => {
    if (!state.curr || state.curr.idx < 0) return;
    const a = document.createElement("a");
    a.href = apiUrl(`/api/download?v=${state.curr.version}&t=${Date.now()}`);
    a.download = "";
    document.body.appendChild(a);
    a.click();
    a.remove();
  };
}
async function uploadImageFile(file) {
  if (!file || state.busy) return;
  if (state.curr && state.curr.dirty) {
    if (!confirm(ft("confirm_switch"))) return;
  }
  const reader = new FileReader();
  reader.onload = async () => {
    setBusy(true, ft("busy_upload"));
    try {
      const r = await apiPost("/api/upload_image", { file: file.name, data_b64: reader.result });
      if (!r.ok) {
        toast(ft("msg_upload_fail") + (r.error || "error"), 3600);
        return;
      }
      state.images = r.images || state.images;
      state.curr = r.state;
      resetMaskCanvases(state.curr.w, state.curr.h);
      clearPendingMask();
      await refreshCurrImages(true);
      fitView();
      renderImageList();
      toast(`${ft("msg_uploaded")}: ${r.file}`);
      setStatusFrom(() => `${ft("st_opened")} ${state.curr.name}`);
    } catch (e) {
      toast(ft("msg_upload_fail") + e.message, 3600);
    } finally {
      setBusy(false);
    }
  };
  reader.readAsDataURL(file);
}
if ($("fixUpload")) {
  $("fixUpload").onchange = (e) => {
    const f = e.target.files && e.target.files[0];
    if (f) uploadImageFile(f);
    e.target.value = "";
  };
}
(function wireViewportDrop() {
  let dragDepth = 0;
  vp.addEventListener("dragenter", (e) => {
    if (!e.dataTransfer || ![...(e.dataTransfer.types || [])].includes("Files")) return;
    e.preventDefault();
    dragDepth++;
    vp.classList.add("drop-active");
  });
  vp.addEventListener("dragover", (e) => {
    if (!e.dataTransfer || ![...(e.dataTransfer.types || [])].includes("Files")) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = "copy";
  });
  vp.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) vp.classList.remove("drop-active");
  });
  vp.addEventListener("drop", (e) => {
    e.preventDefault();
    dragDepth = 0;
    vp.classList.remove("drop-active");
    const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) uploadImageFile(f);
  });
})();
$("btnAutoFit").onclick = doAutoFit;
$("btnFlush").onclick = flushQueue;
$("btnClearQueue").onclick = clearPendingMask;
$("btnFit").onclick = fitView;
$("btnZoomIn").onclick = () => setZoomCentered(state.zoom * 1.25);
$("btnZoomOut").onclick = () => setZoomCentered(state.zoom * 0.8);
$("btnZoom1").onclick = () => setZoomCentered(1.0);
$("btnPrev").onclick = () => { if (state.curr && state.curr.idx > 0) switchImage(state.curr.idx - 1); };
$("btnNext").onclick = () => { if (state.curr && state.curr.idx + 1 < state.images.length) switchImage(state.curr.idx + 1); };
$("btnCropStamp").onclick = () => {
  if (state.tool === "crop_stamp") {
    $("btnCropStamp").classList.remove("active");
    setTool("stamp");
  } else {
    state.tool = "crop_stamp";
    document.querySelectorAll("[data-tool]").forEach((b) => b.classList.remove("active"));
    $("btnCropStamp").classList.add("active");
    canvas.style.cursor = "crosshair";
    setStatusFrom(() => ft("msg_crop_mode"));
  }
};
$("btnCompare").onclick = () => {
  state.splitCompare = !state.splitCompare;
  $("btnCompare").classList.toggle("active", state.splitCompare);
  render();
};
$("btnShutdown").onclick = async () => {
  if (!confirm(ft("confirm_shutdown"))) return;
  await apiPost("/api/shutdown").catch(() => {});
  document.body.innerHTML = `<div style="display:flex;height:100vh;align-items:center;justify-content:center;color:#9aa3b2;font-size:15px;">${ft("msg_shutdown_done")}</div>`;
};
$("searchInput").oninput = (e) => { state.search = e.target.value; renderImageList(); };
document.querySelectorAll("#filterTabs button").forEach((b) => {
  b.onclick = () => {
    state.filter = b.dataset.filter;
    document.querySelectorAll("#filterTabs button").forEach((x) => x.classList.toggle("active", x === b));
    renderImageList();
  };
});
function bindSliderPair(rngId, numId, min, max, isInt, setter, after) {
  const rng = $(rngId);
  const num = $(numId);
  rng.oninput = (e) => {
    const v = isInt ? parseInt(e.target.value, 10) : parseFloat(e.target.value);
    if (!Number.isFinite(v)) return;
    setter(v);
    syncControls();
    after();
  };
  const commit = (clampFinal) => {
    const raw = num.value.trim();
    if (raw === "" || raw === "-" || raw === ".") {
      if (clampFinal) syncControls();
      return;
    }
    let v = isInt ? parseInt(raw, 10) : parseFloat(raw);
    if (!Number.isFinite(v)) {
      if (clampFinal) syncControls();
      return;
    }
    if (clampFinal) {
      v = Math.max(min, Math.min(max, v));
      setter(v);
      syncControls();
      after();
    } else if (v >= min && v <= max) {
      setter(v);
      rng.value = v;
      after();
    }
  };
  num.addEventListener("input", () => commit(false));
  num.addEventListener("change", () => commit(true));
  num.addEventListener("blur", () => commit(true));
  num.addEventListener("keydown", (e) => {
    e.stopPropagation();
    if (e.key === "Enter") { e.preventDefault(); commit(true); num.blur(); }
    else if (e.key === "Escape") { e.preventDefault(); num.blur(); syncControls(); }
  });
}
bindSliderPair("rngScale", "numScale", 0.15, 4.0, false, (v) => { state.scale = v; }, scheduleStampMask);
bindSliderPair("rngAngle", "numAngle", -45, 45, false, (v) => { state.angle = v; }, scheduleStampMask);
bindSliderPair("rngDilate", "numDilate", 0, 6, true, (v) => { state.dilate = v; }, scheduleStampMask);
bindSliderPair("rngBrush", "numBrush", 3, 80, true, (v) => { state.brushRadius = v; }, render);

(function wireCollapsibleCards() {
  const KEY = "wm_fix_collapsed";
  let saved = null;
  try {
    const raw = localStorage.getItem(KEY);
    saved = raw ? (JSON.parse(raw) || {}) : null;
  } catch { saved = null; }
  if (!saved) saved = { fix_hints: 1 };
  document.querySelectorAll(".sidebar-right .card[data-card-id]").forEach((card) => {
    const id = card.dataset.cardId;
    const title = card.querySelector(":scope > .card-title");
    if (!title) return;
    if (saved[id]) card.classList.add("collapsed");
    updateCardCollapseBtn(card);
    title.addEventListener("click", (e) => {
      if (e.target.closest("button:not(.card-collapse-btn), label, input, select, a")) return;
      const col = card.classList.toggle("collapsed");
      updateCardCollapseBtn(card);
      if (col) saved[id] = 1;
      else delete saved[id];
      localStorage.setItem(KEY, JSON.stringify(saved));
    });
  });
})();

(function wireTooltips() {
  const tip = document.getElementById("uiTooltip");
  if (!tip) return;
  let activeEl = null, showTimer = null;
  function getTipText(el) {
    if (!el) return "";
    if (el.hasAttribute("title")) {
      const tv = el.getAttribute("title");
      if (tv) el.setAttribute("data-tip", tv);
      el.removeAttribute("title");
    }
    return el.getAttribute("data-tip") || "";
  }
  function findTipTarget(node) {
    let cur = node;
    while (cur && cur !== document.body) {
      if (cur.nodeType === 1 && (cur.hasAttribute("data-tip") || cur.hasAttribute("title"))) return cur;
      cur = cur.parentElement;
    }
    return null;
  }
  function place(el) {
    const r = el.getBoundingClientRect();
    const tw = tip.offsetWidth, th = tip.offsetHeight;
    const gap = 7;
    let left = r.left + (r.width - tw) / 2;
    let top = r.top - th - gap;
    if (top < 8) top = r.bottom + gap;
    left = Math.max(8, Math.min(window.innerWidth - tw - 8, left));
    top = Math.max(8, Math.min(window.innerHeight - th - 8, top));
    tip.style.left = `${Math.round(left)}px`;
    tip.style.top = `${Math.round(top)}px`;
  }
  function showFor(el) {
    const txt = getTipText(el);
    if (!txt) return;
    tip.textContent = txt;
    place(el);
    tip.classList.add("show");
  }
  function hide() {
    clearTimeout(showTimer);
    activeEl = null;
    tip.classList.remove("show");
  }
  document.addEventListener("pointerover", (e) => {
    const el = findTipTarget(e.target);
    if (!el || el === activeEl) return;
    clearTimeout(showTimer);
    activeEl = el;
    getTipText(el);
    showTimer = setTimeout(() => { if (activeEl === el) showFor(el); }, 140);
  });
  document.addEventListener("pointerout", (e) => {
    if (!activeEl) return;
    const next = findTipTarget(e.relatedTarget);
    if (next === activeEl) return;
    hide();
  });
  document.addEventListener("focusin", (e) => {
    const el = findTipTarget(e.target);
    if (!el) return;
    clearTimeout(showTimer);
    activeEl = el;
    getTipText(el);
    showTimer = setTimeout(() => { if (activeEl === el) showFor(el); }, 160);
  });
  document.addEventListener("focusout", hide);
  document.addEventListener("pointerdown", hide);
  window.addEventListener("scroll", hide, true);
  window.addEventListener("blur", hide);
})();
$("chkClose").onchange = (e) => { state.close = e.target.checked; scheduleStampMask(); };
$("chkSnap").onchange = (e) => { state.autoSnap = e.target.checked; };
$("chkQueue").onchange = (e) => { state.queueMode = e.target.checked; if (!state.queueMode) { clearPendingMask(); if (state.tool === "eraser") setTool("brush"); } syncControls(); };

// Init & reload support
async function bootInit(keepView = false) {
  const openQ = !keepView ? (new URLSearchParams(location.search).get("open") || "") : "";
  const initUrl = openQ ? `/api/init?open=${encodeURIComponent(openQ)}` : "/api/init";
  const data = await (await fetch(apiUrl(initUrl))).json();
  state.images = data.images;
  state.stamps = data.stamps;
  state.curr = data.state;
  state.thumbRev = data.thumb_rev || 1;
  state.stampMaskKey = "";
  if (state.stampIdx >= state.stamps.length) state.stampIdx = 0;
  const d = data.defaults;
  if (!keepView) {
    state.scale = d.scale; state.angle = d.angle; state.dilate = d.dilate;
    state.close = d.close; state.margin = d.margin;
    state.autoSnap = d.auto_snap; state.queueMode = d.queue_mode;
  }

  state.saveMode = d.save_mode || "inplace";
  fixStateReady = true;
  updateSaveModeBadge();

  syncControls();
  renderStamps();
  renderImageList();

  resetMaskCanvases(state.curr.w, state.curr.h);
  clearPendingMask();
  await Promise.all([refreshCurrImages(true), fetchStampMask()]);
  resizeCanvas();
  fitView();
  const hasImgs = state.images.length > 0;
  setStatusFrom(() => hasImgs ? ft("st_ready") : ft("st_empty"));
}

(function wireSideResizers() {
  const appEl = document.querySelector(".app");
  const leftBar = document.getElementById("resizerLeft");
  const rightBar = document.getElementById("resizerRight");
  if (!appEl) return;

  const DEF_L = 240, MIN_L = 180, MAX_L = 560;
  const DEF_R = 278, MIN_R = 220, MAX_R = 680;
  const MIN_CENTER = 240;

  let leftW = (() => {
    const v = Number(localStorage.getItem("wm_fix_left_w"));
    return Number.isFinite(v) && v >= MIN_L ? v : DEF_L;
  })();
  let rightW = (() => {
    const v = Number(localStorage.getItem("wm_fix_right_w"));
    return Number.isFinite(v) && v >= MIN_R ? v : DEF_R;
  })();

  function clampPair(lw, rw) {
    const vw = window.innerWidth || 1280;
    let l = Math.round(Math.max(MIN_L, Math.min(MAX_L, Math.floor(vw * 0.45), lw)));
    let r = Math.round(Math.max(MIN_R, Math.min(MAX_R, Math.floor(vw * 0.55), rw)));
    const avail = Math.max(MIN_L + MIN_R, vw - 12 - MIN_CENTER);
    if (l + r > avail) {
      const over = l + r - avail;
      const cutR = Math.min(over, Math.max(0, r - MIN_R));
      r -= cutR;
      const cutL = Math.min(over - cutR, Math.max(0, l - MIN_L));
      l -= cutL;
    }
    return [l, r];
  }

  function applyWidths(lw, rw, persist = false) {
    const [cl, cr] = clampPair(lw, rw);
    appEl.style.setProperty("--left-w", `${cl}px`);
    appEl.style.setProperty("--right-w", `${cr}px`);
    if (persist) {
      leftW = cl;
      rightW = cr;
      localStorage.setItem("wm_fix_left_w", String(leftW));
      localStorage.setItem("wm_fix_right_w", String(rightW));
    }
    if (typeof resizeCanvas === "function") resizeCanvas();
  }

  function bindResizer(bar, side) {
    if (!bar) return;
    let dragging = false, startX = 0, startL = leftW, startR = rightW, curL = leftW, curR = rightW;
    const onMove = (e) => {
      if (!dragging) return;
      const dx = e.clientX - startX;
      if (side === "left") {
        curL = startL + dx;
        curR = rightW;
      } else {
        curL = leftW;
        curR = startR - dx;
      }
      applyWidths(curL, curR, false);
    };
    const onUp = () => {
      if (!dragging) return;
      dragging = false;
      bar.classList.remove("dragging");
      document.body.classList.remove("resizing-pane");
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
      applyWidths(curL, curR, true);
    };
    bar.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      e.preventDefault();
      dragging = true;
      startX = e.clientX;
      const cs = getComputedStyle(appEl);
      startL = parseFloat(cs.getPropertyValue("--left-w")) || leftW;
      startR = parseFloat(cs.getPropertyValue("--right-w")) || rightW;
      curL = startL;
      curR = startR;
      bar.classList.add("dragging");
      document.body.classList.add("resizing-pane");
      window.addEventListener("pointermove", onMove);
      window.addEventListener("pointerup", onUp);
      window.addEventListener("pointercancel", onUp);
    });
    bar.addEventListener("dblclick", () => {
      if (side === "left") applyWidths(DEF_L, rightW, true);
      else applyWidths(leftW, DEF_R, true);
    });
  }

  applyWidths(leftW, rightW, false);
  bindResizer(leftBar, "left");
  bindResizer(rightBar, "right");
  window.addEventListener("resize", () => applyWidths(leftW, rightW, false));
})();

window.addEventListener("message", async (e) => {
  const msg = e.data || {};
  if (msg.type === "fix_reload") {
    await bootInit(true);
    if (msg.rel) {
      const target = String(msg.rel).replace(/\\/g, "/");
      const stem = target.replace(/^.*\//, "").replace(/\.[^.]+$/, "");
      let found = state.images.find((it) => it.name === target);
      if (!found) found = state.images.find((it) => it.stem === stem);
      if (found && state.curr && found.idx !== state.curr.idx) await switchImage(found.idx);
    }
  } else if (msg.type === "fix_sync") {
    await runIncrementalSync();
  } else if (msg.type === "fix_set_lang" && msg.lang) {
    applyFixLang(msg.lang);
  } else if (msg.type === "fix_open_rel" && msg.rel) {
    const target = String(msg.rel).replace(/\\/g, "/");
    const stem = target.replace(/^.*\//, "").replace(/\.[^.]+$/, "");
    let found = state.images.find((it) => it.name === target);
    if (!found) found = state.images.find((it) => it.stem === stem);
    if (found) await switchImage(found.idx);
    else toast(ft("msg_not_found_fix"));
  }
});

hydrateIcons();
applyFixLang(fixLang);
bootInit(false);
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# HTTP Server
# ---------------------------------------------------------------------------

def render_html(wb: WorkbenchState, api_base: str = "") -> str:
    return WEB_HTML.replace("__TOKEN__", json.dumps(wb.token)).replace("__API_BASE__", json.dumps(api_base))


def handle_fix_get(
    wb: WorkbenchState,
    path: str,
    qs: Dict[str, List[str]],
    send_bytes,
    send_json,
    api_base: str = "",
) -> bool:
    if path in ("/", "", "/index.html"):
        html = render_html(wb, api_base=api_base)
        send_bytes(HTTPStatus.OK, html.encode("utf-8"), "text/html; charset=utf-8")
        return True
    if path == "/api/init":
        open_rel = (qs.get("open", [""])[0] or "").strip()
        if open_rel:
            with wb.lock:
                if wb.images:
                    tidx = wb._find_image_idx_locked(open_rel)
                    if tidx != wb.img_idx:
                        wb._load_image_locked(tidx)
        send_json(HTTPStatus.OK, wb.get_init_payload())
        return True
    if path == "/api/sync":
        imgs = collect_images(wb.base_input_dir) if (wb.base_input_dir and wb.base_input_dir.is_dir()) else []
        send_json(HTTPStatus.OK, wb.sync_images(imgs, unmatched_file=wb.unmatched_file))
        return True
    if path == "/api/image/curr":
        data, ctype = wb.get_curr_image()
        send_bytes(HTTPStatus.OK, data, ctype)
        return True
    if path == "/api/image/orig":
        data, ctype = wb.get_orig_image()
        send_bytes(HTTPStatus.OK, data, ctype)
        return True
    if path == "/api/download":
        data, ctype, dl_name = wb.get_download_image()
        ascii_name = re.sub(r"[^A-Za-z0-9._-]", "_", dl_name) or "image_fixed.png"
        quoted_name = urllib.parse.quote(dl_name)
        send_bytes(
            HTTPStatus.OK,
            data,
            ctype,
            {"Content-Disposition": f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quoted_name}"},
        )
        return True
    if path == "/api/thumb":
        idx = int(qs.get("idx", ["0"])[0])
        data = wb.get_thumb_jpg(idx)
        if not data:
            send_bytes(HTTPStatus.NOT_FOUND, b"", "text/plain")
            return True
        send_bytes(HTTPStatus.OK, data, "image/jpeg", {"Cache-Control": "no-cache"})
        return True
    if path == "/api/stamp_mask":
        sidx = int(qs.get("stamp", ["0"])[0])
        sc = float(qs.get("scale", ["1.0"])[0])
        ang = float(qs.get("angle", ["0.0"])[0])
        dil = int(qs.get("dilate", ["3"])[0])
        cl = qs.get("close", ["1"])[0] != "0"
        data, mw, mh = wb.get_stamp_mask_png(sidx, sc, ang, dil, cl)
        send_bytes(HTTPStatus.OK, data, "image/png", {"X-Mask-W": str(mw), "X-Mask-H": str(mh)})
        return True
    return False


def handle_fix_post(
    wb: WorkbenchState,
    path: str,
    body: Dict[str, object],
    send_json,
    shutdown_cb=None,
) -> bool:
    if path == "/api/load_image":
        send_json(HTTPStatus.OK, wb.load_image(int(body.get("idx", 0))))
        return True
    if path == "/api/auto_fit":
        send_json(HTTPStatus.OK, wb.auto_fit(int(body.get("stamp_idx", 0))))
        return True
    if path == "/api/stamp_action":
        heal = bool(body.get("heal", True))
        send_json(HTTPStatus.OK, wb.stamp_action(body, heal_now=heal))
        return True
    if path == "/api/apply_mask":
        send_json(HTTPStatus.OK, wb.apply_mask_b64(str(body.get("mask_b64", ""))))
        return True
    if path == "/api/undo":
        send_json(HTTPStatus.OK, wb.undo())
        return True
    if path == "/api/redo":
        send_json(HTTPStatus.OK, wb.redo())
        return True
    if path == "/api/reset":
        send_json(HTTPStatus.OK, wb.reset_curr())
        return True
    if path == "/api/save":
        send_json(HTTPStatus.OK, wb.save_curr())
        return True
    if path == "/api/save_stamp":
        send_json(HTTPStatus.OK, wb.save_stamp_from_rect(
            str(body.get("name", "")),
            int(body.get("x1", 0)),
            int(body.get("y1", 0)),
            int(body.get("x2", 0)),
            int(body.get("y2", 0)),
        ))
        return True
    if path == "/api/upload_image":
        send_json(HTTPStatus.OK, wb.upload_image(
            str(body.get("file", "")),
            str(body.get("data_b64", "")),
        ))
        return True
    if path == "/api/shutdown":
        send_json(HTTPStatus.OK, {"ok": True})
        if shutdown_cb is not None:
            shutdown_cb()
        return True
    return False


def make_handler(wb: WorkbenchState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return  # Silence static request logs; print only repair/save events

        def _send_bytes(self, code: int, data: bytes, ctype: str, extra_headers: Optional[Dict[str, str]] = None) -> None:
            try:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return

        def _send_json(self, code: int, obj: object) -> None:
            self._send_bytes(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _read_json(self) -> Dict[str, object]:
            ln = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(ln) if ln > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if handle_fix_get(wb, parsed.path, qs, self._send_bytes, self._send_json, api_base=""):
                return
            self._send_bytes(HTTPStatus.NOT_FOUND, b"Not Found", "text/plain")

        def do_POST(self) -> None:
            if self.headers.get("X-Token") != wb.token:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid token"})
                return
            path = urllib.parse.urlparse(self.path).path
            try:
                body = self._read_json()
                def _stop():
                    threading.Thread(target=self.server.shutdown, daemon=True).start()
                    wb.shutdown_event.set()
                if handle_fix_post(wb, path, body, self._send_json, shutdown_cb=_stop):
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except Exception as e:
                print(f"[API Error] {path}: {e}")
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(e)})

    return Handler


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def collect_images(target: Path) -> List[Path]:
    import ctypes
    import functools
    import re as _re
    import sys as _sys
    if target.is_file():
        return [target]
    if target.is_dir():
        items = [p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        if _sys.platform == "win32":
            try:
                cmp_fn = ctypes.windll.shlwapi.StrCmpLogicalW
                cmp_fn.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p]
                cmp_fn.restype = ctypes.c_int
                def _cmp(a: Path, b: Path) -> int:
                    c = cmp_fn(str(a.parent), str(b.parent))
                    return c if c != 0 else cmp_fn(a.name, b.name)
                return sorted(items, key=functools.cmp_to_key(_cmp))
            except Exception:
                pass
        def _nat(p: Path):
            return [int(t) if t.isdigit() else t for t in _re.split(r"(\d+)", str(p).lower())]
        return sorted(items, key=_nat)
    return []


def collect_stamps(args: argparse.Namespace, base_dir: Path) -> List[StampTemplate]:
    paths: List[Path] = []
    if args.stamp:
        sp = Path(clean_path_str(args.stamp))
        if not sp.exists():
            raise FileNotFoundError(f"Template not found: {sp}")
        paths = [sp]
    else:
        sdir = Path(clean_path_str(args.stamps_dir)) if args.stamps_dir else (base_dir / "stamps")
        if sdir.is_dir():
            paths = sorted(p for p in sdir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

    stamps: List[StampTemplate] = []
    for p in paths:
        try:
            st = load_stamp_template(p)
            stamps.append(st)
            warn = "  [Note] High fill ratio; possible background bleed" if st.fill_ratio > 0.30 else ""
            print(f"[Stamp] {st.name}: {st.desc} -> {st.mask.shape[1]}x{st.mask.shape[0]} (fill={st.fill_ratio:.1%}){warn}")
        except Exception as e:
            print(f"[Skip stamp] {p.name}: {e}")
    return stamps


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Browser click-fix workbench v2.0 (HTML5 Canvas + outer margin + local LaMa)")
    p.add_argument("target", nargs="?", help="Image or directory to fix (default: ./output)")
    p.add_argument("--stamp", help="Lock a single watermark template (default: load all from ./stamps)")
    p.add_argument("--stamps-dir", help="Templates directory (default: ./stamps)")
    p.add_argument("-o", "--output", help="Custom output path (default: overwrite ./output in place; use --save-copy to keep originals)")
    p.add_argument("--save-copy", action="store_true", help="Save as *_fixed.png instead of overwriting")
    p.add_argument("--cleanup", choices=["lama", "telea"], default="lama", help="Inpainting backend (default: lama)")
    p.add_argument("--lama-device", default="auto", help="LaMa compute device: auto / cuda / cuda:0 / mps / cpu (default: auto)")
    p.add_argument("--scale", type=float, default=1.0, help="Initial template scale (default: 1.0)")
    p.add_argument("--angle", type=float, default=0.0, help="Initial extra rotation angle (default: 0.0)")
    p.add_argument("--dilate", type=int, default=3, choices=[0, 1, 2, 3, 4, 5, 6], help="Mask dilation pixels (default: 3)")
    p.add_argument("--no-close", action="store_true", help="Disable morphological closing on stamp masks")
    p.add_argument("--margin", type=int, default=120, help="Outer canvas margin in pixels (default: 120)")
    p.add_argument("--snap-radius", type=int, default=12, help="Auto-snap search radius on click (default: 12)")
    p.add_argument("--no-snap", action="store_true", help="Disable auto-snap on startup")
    p.add_argument("--queue", action="store_true", help="Start in QUEUE mode (batch mask applied with Space)")
    p.add_argument("--port", type=int, default=0, help="Local server port (default: 0 auto-select free port)")
    p.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    base_dir = Path.cwd()

    target = Path(clean_path_str(args.target)) if args.target else (base_dir / "output")
    if not target.exists():
        print(f"[Error] Path not found: {target}")
        return 1

    images = collect_images(target)
    if not images:
        print(f"[Error] No supported image files found in: {target}")
        return 1

    stamps = collect_stamps(args, base_dir)
    if not stamps:
        print("[Error] No watermark templates found; add a clean template to stamps/ or pass --stamp.")
        return 1

    out_override = Path(clean_path_str(args.output)) if args.output else None
    save_copy = bool(args.save_copy)
    if not save_copy and out_override is None and any(p.name.lower() == "input" for p in (target.resolve(), *target.resolve().parents[:2])):
        print("[Safety] Target is inside input/; auto-enabling --save-copy (*_fixed.png) to protect originals.")
        save_copy = True

    wb = WorkbenchState(
        images=images,
        stamps=stamps,
        args=args,
        save_copy=save_copy,
        out_override=out_override,
        base_input_dir=target if target.is_dir() else None,
        stamps_dir=Path(clean_path_str(args.stamps_dir)) if args.stamps_dir else (base_dir / "stamps"),
    )
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(wb))
    port = server.server_address[1]
    url = f"http://127.0.0.1:{port}/"
    print(f"\n[Workbench started] {url}  (Ctrl+C or click Stop Server to exit)\n")
    if not args.no_browser:
        threading.Timer(0.25, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Stopped] Exiting workbench.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
