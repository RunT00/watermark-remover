#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-template semi-transparent watermark batch remover (remove_watermark_batch.py v3.0)

Core features:
  1. Automatic directory isolation (zero-config):
       watermark_remover/
       ├── remove_watermark_batch.py
       ├── stamps/    # One clean dark-background screenshot or transparent RGBA PNG per watermark
       ├── input/     # Source watermarked images (subdirectories supported)
       ├── output/    # Cleaned images only
       └── debug/     # Debug bounding boxes, extracted stamps (--debug), _unmatched.txt, and _review.txt
  2. Multi-template auto-selection:
       Sweeps all templates in stamps/, shares a high-pass cache, caches recent scale/angle hints,
       and selects the best template per image; pass --multi-stamp when multiple watermarks overlap.
  3. Unmatched safety & logs:
       Images with no reliable template match are logged to debug/_unmatched.txt; optional
       -t / --texts "TextA,TextB" provides system-font fallback matching.
  4. Automatic resume:
       Existing finished files in output/ are skipped by default (use --overwrite to reprocess).
  5. Edge completion & LaMa stroke-level inpainting:
       Rigid lattice extrapolation and masked NCC edge scans; defaults to --mode inpaint --cleanup lama.

Dependencies: pip install opencv-python numpy pillow
Optional:     pip install "torch<=2.15.0" simple-lama-inpainting

Examples:
  # Zero-arg batch run (reads ./input and ./stamps, writes ./output, resumes automatically)
  python remove_watermark_batch.py

  # Output debug bounding boxes and extracted template previews to ./debug
  python remove_watermark_batch.py --debug

  # Remove multiple different templates from the same image
  python remove_watermark_batch.py --multi-stamp

  # Explicit paths and optional font-rendered text fallback
  python remove_watermark_batch.py ./input --stamps-dir ./stamps -o ./output -t "SampleA,SampleB"

  # Fast OpenCV Telea preview without loading LaMa
  python remove_watermark_batch.py --cleanup telea --debug
"""

from __future__ import annotations

import argparse
import base64
import ctypes
import functools
import gc
import glob
import json
import platform
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Collection, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
Hit = Tuple[float, int, int, np.ndarray, float, float, str]
BestInfo = Tuple[float, float, float, Tuple[int, int], Tuple[int, int]]


@dataclass
class StampTemplate:
    name: str
    path: Path
    mask: np.ndarray
    desc: str
    fill_ratio: float
    core_bbox: Optional[Tuple[int, int, int, int]] = None  # (x1, y1, x2, y2) for sparse templates
    hint_scale: Optional[float] = None
    hint_angle: float = 0.0


@dataclass
class MatchCandidate:
    label: str
    kind: str  # "stamp" or "text"
    hits: List[Hit]
    best_info: BestInfo
    rank_score: float
    stamp_obj: Optional[StampTemplate] = None


# ---------------------------------------------------------------------------
# Common helpers: Unicode image I/O, rotation, high-pass filtering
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
    params = [cv2.IMWRITE_JPEG_QUALITY, 95] if ext in {".jpg", ".jpeg"} else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def clean_path_str(raw: str) -> str:
    s = raw.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in {'"', "'"}:
        s = s[1:-1].strip()
    return s


def is_inside_dir(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def find_default_font() -> Optional[Tuple[str, int]]:
    sys_name = platform.system()
    if sys_name == "Windows":
        for p in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\Deng.ttf"):
            if Path(p).exists():
                return p, 0
    elif sys_name == "Darwin":
        for p in ("/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/STHeiti Medium.ttc"):
            if Path(p).exists():
                return p, 0
    else:
        for p in sorted(glob.glob("/usr/share/fonts/**/*NotoSansCJK-Regular*.ttc", recursive=True)):
            return p, 2
    return None


def rotate_expand(arr: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate clockwise (angle_deg > 0), expanding the canvas so corners are never clipped."""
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
    """Extract the dense core bbox of sparse templates (e.g. outer dashed lines, fill < 8%) to keep NCC high."""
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
    # Enable only when the core box is significantly smaller than the full template (< 45%)
    if (x2 - x1) * (y2 - y1) >= 0.45 * h * w:
        return None
    return (x1, y1, x2, y2)


def core_offset_in_full(stamp_obj: StampTemplate, scale: float, da: float) -> Tuple[float, float]:
    """Return center offset (rox, roy) of core relative to full template after scale + clockwise rotation da."""
    if stamp_obj.core_bbox is None:
        return 0.0, 0.0
    sh, sw = stamp_obj.mask.shape
    cx1, cy1, cx2, cy2 = stamp_obj.core_bbox
    ox = (cx1 + cx2) / 2.0 - sw / 2.0
    oy = (cy1 + cy2) / 2.0 - sh / 2.0
    sox, soy = ox * scale, oy * scale
    if abs(da) < 1e-3:
        return sox, soy
    rad = np.deg2rad(da)
    cos_a, sin_a = float(np.cos(rad)), float(np.sin(rad))
    return sox * cos_a - soy * sin_a, sox * sin_a + soy * cos_a


def signed_highpass(gray: np.ndarray, sigma: float = 5.0) -> np.ndarray:
    """Extract positive bright-text peaks while suppressing slowly varying background."""
    g = gray.astype(np.float32)
    return g - cv2.GaussianBlur(g, (0, 0), sigma)


def build_padded_hp(m: np.ndarray, sigma: float) -> np.ndarray:
    """Zero-pad before high-pass filtering so edge pixels do not lose correlation from reflection padding."""
    p = max(8, int(round(sigma * 3.0)))
    mp = cv2.copyMakeBorder(m.astype(np.float32), p, p, p, p, cv2.BORDER_CONSTANT, value=0.0)
    hp = mp - cv2.GaussianBlur(mp, (0, 0), sigma)
    return hp[p:-p, p:-p]


# ---------------------------------------------------------------------------
# Template loading and font-rendered text fallback
# ---------------------------------------------------------------------------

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
            return StampTemplate(
                name=stamp_path.stem,
                path=stamp_path,
                mask=m,
                desc=f"raw={raw_shape} (RGBA alpha{cb_desc})",
                fill_ratio=fill_r,
                core_bbox=cb,
            )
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
        raise ValueError(f"Template contrast is too low ({stamp_path.name}); crop a clearer sample on a dark background.")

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
        raise ValueError(f"Extracted template foreground is too small: {stamp_path.name}")
    fill_r = float((m > 0.14).mean())
    cb = find_dense_core_bbox(m) if fill_r < 0.08 else None
    cb_desc = f", core={cb[2]-cb[0]}x{cb[3]-cb[1]}" if cb else ""
    return StampTemplate(
        name=stamp_path.stem,
        path=stamp_path,
        mask=m,
        desc=f"raw={raw_shape} (BGR, {mode}{cb_desc})",
        fill_ratio=fill_r,
        core_bbox=cb,
    )


def render_rotated_template(text: str, font_path: str, font_idx: int, font_size: int, angle_deg: float) -> np.ndarray:
    font = ImageFont.truetype(font_path, font_size, index=font_idx)
    tmp = Image.new("L", (16, 16), 0)
    x0, y0, x1, y1 = ImageDraw.Draw(tmp).textbbox((0, 0), text, font=font)
    tw, th = max(1, x1 - x0), max(1, y1 - y0)
    pad = max(12, int(0.4 * max(tw, th)))
    canvas = Image.new("L", (tw + 2 * pad, th + 2 * pad), 0)
    ImageDraw.Draw(canvas).text((pad - x0, pad - y0), text, fill=255, font=font)
    arr = np.array(canvas, dtype=np.float32) / 255.0
    rot = rotate_expand(arr, angle_deg)
    return trim_nonzero(rot, thr=0.05, pad=2)


# ---------------------------------------------------------------------------
# Template matching and scoring
# ---------------------------------------------------------------------------

def nms_hits(hits: List[Hit], min_dist_ratio: float = 0.58) -> List[Hit]:
    hits.sort(key=lambda t: t[0], reverse=True)
    kept: List[Hit] = []
    for h in hits:
        _, x, y, tpl, _, _, _ = h
        th, tw = tpl.shape
        cx, cy = x + tw / 2.0, y + th / 2.0
        min_d = min_dist_ratio * max(tw, th)
        if all(np.hypot(cx - (kx + kt.shape[1] / 2.0), cy - (ky + kt.shape[0] / 2.0)) >= min_d
               for _, kx, ky, kt, _, _, _ in kept):
            kept.append(h)
    return kept


def compute_rank_score(hits: List[Hit], best_ncc: float) -> float:
    """Combine max NCC, top-3 mean NCC, and hit count so noise spikes cannot beat a real template."""
    if not hits:
        return best_ncc * 0.5
    top = sorted((h[0] for h in hits), reverse=True)
    top_ncc = top[0]
    mean_top3 = float(np.mean(top[: min(3, len(top))]))
    return top_ncc * 0.55 + mean_top3 * 0.35 + min(len(top) - 1, 6) * 0.06


def _eval_template(hp_img: np.ndarray, tpl: np.ndarray, sigma: float, min_patch_std: float = 2.0) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    tpl_hp = build_padded_hp(tpl, sigma=sigma)
    th, tw = tpl_hp.shape
    if th >= hp_img.shape[0] or tw >= hp_img.shape[1] or float(np.std(tpl_hp)) < 1e-5:
        return np.zeros((1, 1), dtype=np.float32), -1.0, (0, 0)
    res = cv2.matchTemplate(hp_img, tpl_hp, cv2.TM_CCOEFF_NORMED)
    # Guard flat/overexposed patches where float32 std ~ 0 causes TM_CCOEFF_NORMED to return fake 1.000
    k = (tw, th)
    mu = cv2.boxFilter(hp_img, cv2.CV_32F, k, anchor=(0, 0), normalize=True, borderType=cv2.BORDER_CONSTANT)
    mu2 = cv2.boxFilter(hp_img * hp_img, cv2.CV_32F, k, anchor=(0, 0), normalize=True, borderType=cv2.BORDER_CONSTANT)
    rh, rw = res.shape
    var = np.maximum(mu2[:rh, :rw] - mu[:rh, :rw] * mu[:rh, :rw], 0.0)
    res = np.where(var >= (min_patch_std * min_patch_std), res, -1.0)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    return res, float(max_val), (int(max_loc[0]), int(max_loc[1]))


def masked_ncc_single(
    hp_img: np.ndarray,
    tpl: np.ndarray,
    tpl_hp: np.ndarray,
    x: int,
    y: int,
    min_energy_frac: float = 0.22,
    min_overlap_frac: float = 0.28,
) -> Tuple[float, float, float]:
    H, W = hp_img.shape
    th, tw = tpl.shape
    dx1, dy1 = max(0, x), max(0, y)
    dx2, dy2 = min(W, x + tw), min(H, y + th)
    if dx2 <= dx1 or dy2 <= dy1:
        return -1.0, 0.0, 0.0
    sx1, sy1 = dx1 - x, dy1 - y
    sx2, sy2 = sx1 + (dx2 - dx1), sy1 + (dy2 - dy1)

    overlap_frac = ((dx2 - dx1) * (dy2 - dy1)) / float(tw * th)
    if overlap_frac < min_overlap_frac:
        return -1.0, overlap_frac, 0.0

    total_e = float(np.sum(tpl * tpl))
    sub_tpl = tpl[sy1:sy2, sx1:sx2]
    energy_frac = float(np.sum(sub_tpl * sub_tpl)) / max(total_e, 1e-6)
    if energy_frac < min_energy_frac:
        return -1.0, overlap_frac, energy_frac

    a = tpl_hp[sy1:sy2, sx1:sx2]
    b = hp_img[dy1:dy2, dx1:dx2]
    a_z = a - float(a.mean())
    b_z = b - float(b.mean())
    den = float(np.linalg.norm(a_z) * np.linalg.norm(b_z))
    if den < 1e-5:
        return -1.0, overlap_frac, energy_frac
    return float(np.sum(a_z * b_z) / den), overlap_frac, energy_frac


def compute_masked_ncc_map(
    hp_pad: np.ndarray,
    valid_mask: np.ndarray,
    tpl: np.ndarray,
    tpl_hp: np.ndarray,
    min_overlap_frac: float = 0.30,
    min_energy_frac: float = 0.25,
) -> np.ndarray:
    th, tw = tpl.shape
    ones = np.ones((th, tw), dtype=np.float32)
    t_sq = (tpl_hp * tpl_hp).astype(np.float32)
    t_energy = (tpl * tpl).astype(np.float32)

    n = cv2.matchTemplate(valid_mask, ones, cv2.TM_CCORR)
    sum_t = cv2.matchTemplate(valid_mask, tpl_hp, cv2.TM_CCORR)
    sum_t2 = cv2.matchTemplate(valid_mask, t_sq, cv2.TM_CCORR)
    sum_e = cv2.matchTemplate(valid_mask, t_energy, cv2.TM_CCORR)

    sum_i = cv2.matchTemplate(hp_pad, ones, cv2.TM_CCORR)
    sum_i2 = cv2.matchTemplate(hp_pad * hp_pad, ones, cv2.TM_CCORR)
    sum_it = cv2.matchTemplate(hp_pad, tpl_hp, cv2.TM_CCORR)

    n_safe = np.maximum(n, 1.0)
    cov = sum_it - (sum_i * sum_t) / n_safe
    var_i = np.maximum(sum_i2 - (sum_i * sum_i) / n_safe, 0.0)
    var_t = np.maximum(sum_t2 - (sum_t * sum_t) / n_safe, 0.0)
    denom = np.sqrt(var_i * var_t)

    min_n = float(tw * th) * min_overlap_frac
    min_e = float(np.sum(t_energy)) * min_energy_frac
    # Mask low-variance flat borders (std < 2.0) and clip float32 drift to [-1, 1]
    ok = (n >= min_n) & (sum_e >= min_e) & (var_i >= n_safe * 4.0) & (denom > 1e-4)

    ncc = np.full(n.shape, -1.0, dtype=np.float32)
    ncc[ok] = np.clip(cov[ok] / denom[ok], -1.0, 1.0)
    return ncc


def get_hp_cached(img_gray: np.ndarray, sigma: float, hp_cache: Dict[float, np.ndarray]) -> np.ndarray:
    key = round(sigma * 2.0) / 2.0
    if key not in hp_cache:
        hp_cache[key] = signed_highpass(img_gray, sigma=key)
    return hp_cache[key]


def find_watermarks_stamp(
    img_gray: np.ndarray,
    stamp_obj: StampTemplate,
    thresh: float,
    min_scale: float,
    max_scale: float,
    angle_search: float,
    hp_cache: Dict[float, np.ndarray],
) -> Tuple[List[Hit], BestInfo]:
    H, W = img_gray.shape
    stamp = stamp_obj.mask
    sh, sw = stamp.shape
    use_core = stamp_obj.core_bbox is not None
    if use_core:
        cx1, cy1, cx2, cy2 = stamp_obj.core_bbox  # type: ignore[misc]
        core_src = stamp[cy1:cy2, cx1:cx2]
    else:
        core_src = stamp

    # Keep relative size floor for sparse stamps to avoid lockscreen UI false hits; relax for dense block logos on 4K/5K photos
    if use_core:
        min_tpl_w = max(32, int(round(W * 0.045)))
        min_tpl_h = max(16, int(round(H * 0.015)))
    else:
        min_tpl_w = max(48, int(round(W * 0.015)))
        min_tpl_h = max(24, int(round(H * 0.008)))

    def make_match_tpl(scale: float, da: float) -> Optional[np.ndarray]:
        fnw, fnh = max(8, int(round(sw * scale))), max(8, int(round(sh * scale)))
        if fnw < min_tpl_w or fnh < min_tpl_h:
            return None
        if not use_core and (fnw >= W - 2 or fnh >= H - 2):
            return None
        nw = max(8, int(round(core_src.shape[1] * scale)))
        nh = max(8, int(round(core_src.shape[0] * scale)))
        if nw < 20 or nh < 14 or nw >= W - 2 or nh >= H - 2:
            return None
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        rs = cv2.resize(core_src, (nw, nh), interpolation=interp)
        if abs(da) >= 0.1:
            rs = rotate_expand(rs, da)
            if rs.shape[0] >= H - 2 or rs.shape[1] >= W - 2:
                return None
        return rs

    def make_full_tpl(scale: float, da: float) -> np.ndarray:
        fnw, fnh = max(8, int(round(sw * scale))), max(8, int(round(sh * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        rs = cv2.resize(stamp, (fnw, fnh), interpolation=interp)
        if abs(da) >= 0.1:
            rs = rotate_expand(rs, da)
        return rs

    def map_to_full_loc(mx: int, my: int, mtpl: np.ndarray, ftpl: np.ndarray, scale: float, da: float) -> Tuple[int, int]:
        if not use_core:
            return mx, my
        rox, roy = core_offset_in_full(stamp_obj, scale, da)
        fcx = mx + mtpl.shape[1] / 2.0 - rox
        fcy = my + mtpl.shape[0] / 2.0 - roy
        return int(round(fcx - ftpl.shape[1] / 2.0)), int(round(fcy - ftpl.shape[0] / 2.0))

    best_info: BestInfo = (-1.0, 1.0, 0.0, (0, 0), (sw, sh))
    early_stop = max(0.85, thresh)

    # 1) Fast cached hint check (skip global sweep only at very high confidence)
    if stamp_obj.hint_scale is not None:
        tpl_h = make_match_tpl(stamp_obj.hint_scale, stamp_obj.hint_angle)
        if tpl_h is not None:
            sigma = float(np.clip(tpl_h.shape[0] * 0.14, 2.5, 10.0))
            _, sc, loc = _eval_template(get_hp_cached(img_gray, sigma, hp_cache), tpl_h, sigma)
            if sc > best_info[0]:
                best_info = (sc, stamp_obj.hint_scale, stamp_obj.hint_angle, loc, (tpl_h.shape[1], tpl_h.shape[0]))

    # 2) Probe native 1.0x scale
    if best_info[0] < early_stop:
        for s in (0.95, 1.00, 1.05):
            tpl = make_match_tpl(s, 0.0)
            if tpl is None:
                continue
            sigma = float(np.clip(tpl.shape[0] * 0.14, 2.5, 10.0))
            _, sc, loc = _eval_template(get_hp_cached(img_gray, sigma, hp_cache), tpl, sigma)
            if sc > best_info[0]:
                best_info = (sc, s, 0.0, loc, (tpl.shape[1], tpl.shape[0]))

    # 3) Log-spaced multi-scale coarse sweep (finish all scales to avoid stopping at a suboptimal scale)
    if best_info[0] < early_stop:
        scales = np.geomspace(max(0.15, min_scale), max(min_scale + 0.05, max_scale), 32)
        for s in scales:
            tpl = make_match_tpl(float(s), 0.0)
            if tpl is None:
                continue
            sigma = float(np.clip(tpl.shape[0] * 0.14, 2.5, 10.0))
            _, sc, loc = _eval_template(get_hp_cached(img_gray, sigma, hp_cache), tpl, sigma)
            if sc > best_info[0]:
                best_info = (sc, float(s), 0.0, loc, (tpl.shape[1], tpl.shape[0]))

    # 4) Coarse rotation sweep
    if angle_search > 0 and best_info[0] < max(0.78, thresh):
        ang_scales = sorted({float(np.clip(best_info[1] * k, min_scale, max_scale)) for k in (0.85, 1.0, 1.15)})
        angles = [float(a) for a in np.arange(-angle_search, angle_search + 0.1, 4.0) if abs(a) >= 1.0]
        for s in ang_scales:
            for da in angles:
                tpl = make_match_tpl(s, da)
                if tpl is None:
                    continue
                sigma = float(np.clip(tpl.shape[0] * 0.14, 2.5, 10.0))
                _, sc, loc = _eval_template(get_hp_cached(img_gray, sigma, hp_cache), tpl, sigma)
                if sc > best_info[0]:
                    best_info = (sc, s, da, loc, (tpl.shape[1], tpl.shape[0]))

    def scan_single_edge_hit() -> Optional[Hit]:
        if use_core:
            return None
        probe_scales: List[float] = []
        if stamp_obj.hint_scale is not None and min_scale <= stamp_obj.hint_scale <= max_scale:
            probe_scales.append(float(stamp_obj.hint_scale))
        if min_scale <= 1.0 <= max_scale and all(abs(p - 1.0) > 0.04 for p in probe_scales):
            probe_scales.append(1.0)
        edge_single_thr = max(0.65, thresh + 0.15)
        best_edge: Optional[Hit] = None
        for ps in probe_scales:
            ftpl = make_full_tpl(ps, 0.0)
            eth, etw = ftpl.shape
            if eth >= H - 2 or etw >= W - 2 or etw < min_tpl_w or eth < min_tpl_h:
                continue
            esig = float(np.clip(eth * 0.14, 2.5, 10.0))
            ehp = get_hp_cached(img_gray, esig, hp_cache)
            etpl_hp = build_padded_hp(ftpl, sigma=esig)
            pad_x = int(round(etw * 0.45))
            pad_y = int(round(eth * 0.45))
            strips = [
                (0, min(H, eth + pad_y), 0, W, 0, 0),                            # top
                (max(0, H - eth - pad_y), H, 0, W, 0, max(0, H - eth - pad_y)),  # bottom
                (0, H, 0, min(W, etw + pad_x), 0, 0),                            # left
                (0, H, max(0, W - etw - pad_x), W, max(0, W - etw - pad_x), 0),  # right
            ]
            for sy1, sy2, sx1, sx2, ox, oy in strips:
                sub = ehp[sy1:sy2, sx1:sx2]
                sh_s, sw_s = sub.shape
                pt = pad_y if sy1 == 0 else 0
                pb = pad_y if sy2 == H else 0
                pl = pad_x if sx1 == 0 else 0
                pr = pad_x if sx2 == W else 0
                sub_pad = cv2.copyMakeBorder(sub, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=0.0)
                vm = np.zeros(sub_pad.shape, dtype=np.float32)
                vm[pt:pt + sh_s, pl:pl + sw_s] = 1.0
                nmap = compute_masked_ncc_map(
                    sub_pad, vm, ftpl, etpl_hp, min_overlap_frac=0.45, min_energy_frac=0.45
                )
                ix1, ix2 = pl + 1, pl + sw_s - etw - 1
                iy1, iy2 = pt + 1, pt + sh_s - eth - 1
                if ix2 > ix1 and iy2 > iy1:
                    nmap[iy1:iy2, ix1:ix2] = -1.0
                _, mx, _, loc = cv2.minMaxLoc(nmap)
                if mx >= edge_single_thr:
                    fx = int(ox + loc[0] - pl)
                    fy = int(oy + loc[1] - pt)
                    if best_edge is None or mx > best_edge[0]:
                        best_edge = (float(mx), fx, fy, ftpl, ps, 0.0, "edge")
        return best_edge

    # If coarse score is low, try a 4-edge narrow strip scan to catch a single clipped corner logo
    if best_info[0] < thresh - 0.08:
        be = scan_single_edge_hit()
        if be is not None:
            if be[0] > best_info[0]:
                best_info = (be[0], be[4], 0.0, (be[1], be[2]), (be[3].shape[1], be[3].shape[0]))
            return [be], best_info
        return [], best_info

    # 5) Refine global best (scale, angle) before collecting all hits
    _, bs, ba, _, _ = best_info
    refine_scales = sorted({float(np.clip(bs * k, min_scale, max_scale)) for k in (0.91, 0.94, 0.97, 1.00, 1.03, 1.06, 1.09)})
    refine_angles = [ba + d for d in (-3.0, -1.5, 0.0, 1.5, 3.0)]
    best_grid: Dict[Tuple[float, float], Tuple[np.ndarray, float, Tuple[int, int], np.ndarray]] = {}

    for s in refine_scales:
        for da in refine_angles:
            tpl = make_match_tpl(float(s), float(da))
            if tpl is None:
                continue
            sigma = float(np.clip(tpl.shape[0] * 0.14, 2.5, 10.0))
            res, sc, loc = _eval_template(get_hp_cached(img_gray, sigma, hp_cache), tpl, sigma)
            if sc > best_info[0]:
                best_info = (sc, float(s), float(da), loc, (tpl.shape[1], tpl.shape[0]))
            best_grid[(float(s), float(da))] = (res, sc, loc, tpl)

    _, s_opt, da_opt, _, _ = best_info
    raw_hits: List[Hit] = []
    full_cache: Dict[Tuple[float, float], np.ndarray] = {}
    for (s, da), (res, sc, loc, mtpl) in best_grid.items():
        if abs(s / max(s_opt, 1e-6) - 1.0) <= 0.045 and abs(da - da_opt) <= 2.0 and res.size > 1:
            if (s, da) not in full_cache:
                full_cache[(s, da)] = make_full_tpl(s, da) if use_core else mtpl
            ftpl = full_cache[(s, da)]
            ys, xs = np.where(res >= thresh)
            for x, y in zip(xs, ys):
                fx, fy = map_to_full_loc(int(x), int(y), mtpl, ftpl, s, da)
                raw_hits.append((float(res[y, x]), fx, fy, ftpl, float(s), float(da), "scan"))

    hits = nms_hits(raw_hits)
    # Verify top 3 core hits against the full sparse template to eliminate UI false positives
    if use_core and hits:
        top3 = hits[: min(3, len(hits))]
        verified_full = False
        for _, fx, fy, ftpl, _, _, _ in top3:
            fsig = float(np.clip(ftpl.shape[0] * 0.14, 2.5, 10.0))
            fhp_img = get_hp_cached(img_gray, fsig, hp_cache)
            ftpl_hp = build_padded_hp(ftpl, sigma=fsig)
            fsc, _, _ = masked_ncc_single(fhp_img, ftpl, ftpl_hp, fx, fy, min_energy_frac=0.20, min_overlap_frac=0.20)
            if fsc >= 0.45:
                verified_full = True
                break
        if not verified_full:
            return [], best_info

    # With 0 interior hits on a dense stamp, scan 4 edge strips for a clipped corner logo
    if not hits and not use_core:
        be = scan_single_edge_hit()
        if be is not None:
            hits = [be]
            if be[0] > best_info[0]:
                best_info = (be[0], be[4], 0.0, (be[1], be[2]), (be[3].shape[1], be[3].shape[0]))

    return hits, best_info


def find_watermarks_font(
    img_gray: np.ndarray,
    text: str,
    font_info: Tuple[str, int],
    angle: float,
    angle_range: float,
    font_sizes: List[int],
    thresh: float,
    hp_cache: Dict[float, np.ndarray],
) -> Tuple[List[Hit], BestInfo]:
    H, W = img_gray.shape
    fp, fi = font_info
    angles = np.arange(angle - angle_range, angle + angle_range + 0.1, 2.0)
    raw_hits: List[Hit] = []
    best_info: BestInfo = (-1.0, 0.0, angle, (0, 0), (0, 0))

    for fs in font_sizes:
        for ang in angles:
            tpl = render_rotated_template(text, fp, fi, int(fs), float(ang))
            if tpl.shape[0] >= H - 2 or tpl.shape[1] >= W - 2:
                continue
            sigma = float(np.clip(tpl.shape[0] * 0.14, 2.5, 10.0))
            res, sc, loc = _eval_template(get_hp_cached(img_gray, sigma, hp_cache), tpl, sigma)
            if sc > best_info[0]:
                best_info = (sc, float(fs), float(ang), loc, (tpl.shape[1], tpl.shape[0]))
            if res.size > 1:
                ys, xs = np.where(res >= thresh)
                for x, y in zip(xs, ys):
                    raw_hits.append((float(res[y, x]), int(x), int(y), tpl, float(fs), float(ang), "scan"))

    return nms_hits(raw_hits), best_info


# ---------------------------------------------------------------------------
# Edge-clipped completion: lattice extrapolation + masked NCC edge scan
# ---------------------------------------------------------------------------

def infer_lattice_centers(
    anchors: Sequence[Tuple[float, float]],
    img_w: int,
    img_h: int,
    box_w: float,
    box_h: float,
) -> Optional[Tuple[List[Tuple[float, float]], int, float]]:
    if len(anchors) < 4:
        return None
    pts = np.asarray(anchors, dtype=np.float32)
    min_step = max(40.0, 0.65 * min(box_w, box_h))
    max_step = max(box_w, box_h) * 6.0
    tol = max(10.0, min(20.0, 0.25 * max(box_w, box_h)))

    diffs: List[np.ndarray] = []
    n = len(pts)
    for i in range(n):
        for j in range(i + 1, n):
            d = pts[j] - pts[i]
            length = float(np.hypot(d[0], d[1]))
            if min_step <= length <= max_step:
                if d[0] < -1e-3 or (abs(d[0]) <= 1e-3 and d[1] < 0):
                    d = -d
                diffs.append(d)
    if len(diffs) < 3:
        return None

    clusters: List[Tuple[np.ndarray, int]] = []
    for d in diffs:
        matched = False
        for idx, (mu, cnt) in enumerate(clusters):
            if np.linalg.norm(d - mu) <= tol * 1.2:
                clusters[idx] = ((mu * cnt + d) / (cnt + 1), cnt + 1)
                matched = True
                break
        if not matched:
            clusters.append((d.copy(), 1))

    valid_vecs = [mu for mu, cnt in clusters if cnt >= 2]
    if len(valid_vecs) < 2:
        return None
    valid_vecs.sort(key=lambda v: float(np.hypot(v[0], v[1])))

    best = (0, 1e9, 1e9, None, None, None)
    top_vecs = valid_vecs[: min(12, len(valid_vecs))]
    for i in range(len(top_vecs)):
        u = top_vecs[i]
        lu = float(np.hypot(u[0], u[1]))
        for j in range(i + 1, len(top_vecs)):
            v = top_vecs[j]
            lv = float(np.hypot(v[0], v[1]))
            area = abs(float(u[0] * v[1] - u[1] * v[0]))
            if area < 0.35 * box_w * box_h:
                continue
            if area / max(lu * lv, 1e-6) < 0.25:
                continue
            B = np.column_stack([u, v]).astype(np.float64)
            invB = np.linalg.inv(B)
            for o in pts:
                rel = (pts - o).astype(np.float64)
                uv = (invB @ rel.T).T
                recon = (B @ np.round(uv).T).T
                errs = np.linalg.norm(rel - recon, axis=1)
                inliers = errs <= tol
                cnt = int(inliers.sum())
                if cnt < max(4, int(np.ceil(0.75 * len(pts)))):
                    continue
                err = float(errs[inliers].mean())
                key = (-cnt, round(area / 100.0), err)
                best_key = (-best[0], round(best[2] / 100.0), best[1])
                if key < best_key:
                    best = (cnt, err, area, u, v, o)

    best_cnt, best_err, _, u, v, origin = best
    if u is None:
        return None

    B = np.column_stack([u, v]).astype(np.float64)
    invB = np.linalg.inv(B)
    pad_x, pad_y = box_w * 0.80, box_h * 0.80
    corners = np.array([
        [-pad_x, -pad_y],
        [img_w + pad_x, -pad_y],
        [img_w + pad_x, img_h + pad_y],
        [-pad_x, img_h + pad_y],
    ], dtype=np.float64)
    uv_c = (invB @ (corners - origin).T).T
    m_min, m_max = int(np.floor(uv_c[:, 0].min())) - 1, int(np.ceil(uv_c[:, 0].max())) + 1
    n_min, n_max = int(np.floor(uv_c[:, 1].min())) - 1, int(np.ceil(uv_c[:, 1].max())) + 1
    if (m_max - m_min + 1) * (n_max - n_min + 1) > 400:
        return None

    grid_pts: List[Tuple[float, float]] = []
    for m in range(m_min, m_max + 1):
        for k in range(n_min, n_max + 1):
            p = origin + m * u + k * v
            if -pad_x <= p[0] <= img_w + pad_x and -pad_y <= p[1] <= img_h + pad_y:
                grid_pts.append((float(p[0]), float(p[1])))
    return grid_pts, int(best_cnt), float(best_err)


def complete_grid_and_edge_hits(
    img_gray: np.ndarray,
    existing_hits: List[Hit],
    edge_thresh: float,
    use_grid: bool,
    use_edge_scan: bool,
    hp_cache: Dict[float, np.ndarray],
    stamp_obj: Optional[StampTemplate] = None,
) -> Tuple[List[Hit], int, int]:
    if not existing_hits:
        return [], 0, 0

    H, W = img_gray.shape
    top = sorted(existing_hits, key=lambda h: h[0], reverse=True)[: min(5, len(existing_hits))]
    med_scale = float(np.median([h[4] for h in top]))
    med_ang = float(np.median([h[5] for h in top]))
    canon = min(top, key=lambda h: abs(h[4] - med_scale) + 0.1 * abs(h[5] - med_ang))
    tpl = canon[3]
    th, tw = tpl.shape
    c_scale, c_ang = float(canon[4]), float(canon[5])

    # Sparse stamps: verify in-frame lattice sites with core (higher SNR) and edge-only sites with full template
    use_core = stamp_obj is not None and stamp_obj.core_bbox is not None
    if use_core:
        cx1, cy1, cx2, cy2 = stamp_obj.core_bbox  # type: ignore[misc]
        core_src = stamp_obj.mask[cy1:cy2, cx1:cx2]
        cnw = max(8, int(round(core_src.shape[1] * c_scale)))
        cnh = max(8, int(round(core_src.shape[0] * c_scale)))
        core_tpl = cv2.resize(core_src, (cnw, cnh), interpolation=cv2.INTER_AREA if c_scale < 1.0 else cv2.INTER_LINEAR)
        if abs(c_ang) >= 0.1:
            core_tpl = rotate_expand(core_tpl, c_ang)
        cth, ctw = core_tpl.shape
        rox, roy = core_offset_in_full(stamp_obj, c_scale, c_ang)
        core_sigma = float(np.clip(cth * 0.14, 2.5, 10.0))
        hp_core = get_hp_cached(img_gray, core_sigma, hp_cache)
        core_hp = build_padded_hp(core_tpl, sigma=core_sigma)
    else:
        core_tpl = tpl
        cth, ctw = th, tw
        rox, roy = 0.0, 0.0
        core_sigma = float(np.clip(th * 0.14, 2.5, 10.0))
        hp_core = get_hp_cached(img_gray, core_sigma, hp_cache)
        core_hp = build_padded_hp(tpl, sigma=core_sigma)

    sigma = float(np.clip(th * 0.14, 2.5, 10.0))
    hp_img = get_hp_cached(img_gray, sigma, hp_cache)
    tpl_hp = build_padded_hp(tpl, sigma=sigma)

    dedup_d = 0.55 * max(tw, th)
    all_centers = [(h[1] + h[3].shape[1] / 2.0, h[2] + h[3].shape[0] / 2.0) for h in existing_hits]
    added: List[Hit] = []
    grid_cnt, edge_cnt = 0, 0

    def is_dup(cx: float, cy: float) -> bool:
        return any(np.hypot(cx - kx, cy - ky) < dedup_d for kx, ky in all_centers)

    if use_grid and len(existing_hits) >= 4:
        lat_res = infer_lattice_centers(all_centers, W, H, float(tw), float(th))
        if lat_res is not None:
            grid_pts, lat_inliers, lat_err = lat_res
            rigid_lattice = (lat_inliers >= 6 and lat_err <= 2.5)
            core_verify_thr = max(0.28, edge_thresh - 0.10)
            dash_verify_thr = 0.22
            for cx, cy in grid_pts:
                if is_dup(cx, cy):
                    continue
                x0 = int(round(cx - tw / 2.0))
                y0 = int(round(cy - th / 2.0))
                cx0 = int(round(cx + rox - ctw / 2.0))
                cy0 = int(round(cy + roy - cth / 2.0))

                # Check that at least a few active template pixels lie inside the frame
                dx1, dy1 = max(0, x0), max(0, y0)
                dx2, dy2 = min(W, x0 + tw), min(H, y0 + th)
                if dx2 <= dx1 or dy2 <= dy1:
                    continue
                sub_m = tpl[dy1 - y0:dy2 - y0, dx1 - x0:dx2 - x0]
                if int((sub_m > 0.14).sum()) < 3:
                    continue

                # When a rigid high-precision lattice is locked (>= 6 inliers, mean err <= 2.5px), fill clipped/glare sites unconditionally
                if rigid_lattice:
                    best_sc, best_x, best_y = -1.0, x0, y0
                    c_sc, c_ov, _ = masked_ncc_single(hp_core, core_tpl, core_hp, cx0, cy0, min_energy_frac=0.18, min_overlap_frac=0.22)
                    if use_core and c_ov >= 0.22:
                        for dy in range(-4, 5):
                            for dx in range(-4, 5):
                                sc, _, _ = masked_ncc_single(hp_core, core_tpl, core_hp, cx0 + dx, cy0 + dy, min_energy_frac=0.18, min_overlap_frac=0.22)
                                if sc > best_sc:
                                    best_sc, best_x, best_y = sc, x0 + dx, y0 + dy
                        if best_sc < 0.20:
                            best_x, best_y = x0, y0
                    else:
                        best_sc = c_sc if c_sc > -0.5 else 0.0
                    added.append((max(best_sc, 0.0), best_x, best_y, tpl, c_scale, c_ang, "grid"))
                    all_centers.append((best_x + tw / 2.0, best_y + th / 2.0))
                    grid_cnt += 1
                    continue

                # Non-rigid / low-inlier lattice: verify correlation before accepting
                best_sc, best_x, best_y = -1.0, x0, y0
                c_sc, c_ov, _ = masked_ncc_single(hp_core, core_tpl, core_hp, cx0, cy0, min_energy_frac=0.18, min_overlap_frac=0.22)
                if use_core and c_ov >= 0.22:
                    for dy in range(-10, 11, 2):
                        for dx in range(-10, 11, 2):
                            sc, _, _ = masked_ncc_single(
                                hp_core, core_tpl, core_hp, cx0 + dx, cy0 + dy, min_energy_frac=0.18, min_overlap_frac=0.22
                            )
                            if sc > best_sc:
                                best_sc, best_x, best_y = sc, x0 + dx, y0 + dy
                    bx, by = best_x - x0, best_y - y0
                    for dy in range(-2, 3):
                        for dx in range(-2, 3):
                            sc, _, _ = masked_ncc_single(
                                hp_core, core_tpl, core_hp, cx0 + bx + dx, cy0 + by + dy, min_energy_frac=0.18, min_overlap_frac=0.22
                            )
                            if sc > best_sc:
                                best_sc, best_x, best_y = sc, x0 + bx + dx, y0 + by + dy
                    accept = best_sc >= core_verify_thr
                else:
                    min_ov = 0.08 if use_core else 0.22
                    min_en = 0.05 if use_core else 0.18
                    for dy in range(-10, 11, 2):
                        for dx in range(-10, 11, 2):
                            sc, _, _ = masked_ncc_single(
                                hp_img, tpl, tpl_hp, x0 + dx, y0 + dy, min_energy_frac=min_en, min_overlap_frac=min_ov
                            )
                            if sc > best_sc:
                                best_sc, best_x, best_y = sc, x0 + dx, y0 + dy
                    bx, by = best_x, best_y
                    for dy in range(-2, 3):
                        for dx in range(-2, 3):
                            sc, _, _ = masked_ncc_single(
                                hp_img, tpl, tpl_hp, bx + dx, by + dy, min_energy_frac=min_en, min_overlap_frac=min_ov
                            )
                            if sc > best_sc:
                                best_sc, best_x, best_y = sc, bx + dx, by + dy
                    accept = best_sc >= (dash_verify_thr if use_core else core_verify_thr)

                if accept:
                    added.append((best_sc, best_x, best_y, tpl, c_scale, c_ang, "grid"))
                    all_centers.append((best_x + tw / 2.0, best_y + th / 2.0))
                    grid_cnt += 1

    if use_edge_scan:
        # Use the core template when scanning edge-clipped sparse stamps
        etpl = core_tpl if use_core else tpl
        etpl_hp = core_hp if use_core else tpl_hp
        ehp = hp_core if use_core else hp_img
        eth, etw = etpl.shape
        pad_x = int(round(etw * 0.65))
        pad_y = int(round(eth * 0.65))
        hp_pad = cv2.copyMakeBorder(ehp, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=0.0)
        valid_mask = np.zeros(hp_pad.shape, dtype=np.float32)
        valid_mask[pad_y:pad_y + H, pad_x:pad_x + W] = 1.0

        ncc_map = compute_masked_ncc_map(
            hp_pad, valid_mask, etpl, etpl_hp, min_overlap_frac=0.30, min_energy_frac=0.25
        )
        inner_x1, inner_x2 = pad_x + 1, pad_x + W - etw - 1
        inner_y1, inner_y2 = pad_y + 1, pad_y + H - eth - 1
        if inner_x2 > inner_x1 and inner_y2 > inner_y1:
            ncc_map[inner_y1:inner_y2, inner_x1:inner_x2] = -1.0

        ys, xs = np.where(ncc_map >= edge_thresh)
        cands = sorted(((float(ncc_map[y, x]), int(x) - pad_x, int(y) - pad_y) for x, y in zip(xs, ys)), reverse=True)
        for sc, ex, ey in cands:
            if use_core:
                fcx = ex + etw / 2.0 - rox
                fcy = ey + eth / 2.0 - roy
                fx, fy = int(round(fcx - tw / 2.0)), int(round(fcy - th / 2.0))
            else:
                fx, fy = ex, ey
            cx, cy = fx + tw / 2.0, fy + th / 2.0
            if is_dup(cx, cy):
                continue
            added.append((sc, fx, fy, tpl, c_scale, c_ang, "edge"))
            all_centers.append((cx, cy))
            edge_cnt += 1

    return added, grid_cnt, edge_cnt


# ---------------------------------------------------------------------------
# Sub-pixel alignment, alpha unblending self-check, and inpainting
# ---------------------------------------------------------------------------

def place_template_in_roi(tpl: np.ndarray, ox: float, oy: float, roi_h: int, roi_w: int) -> np.ndarray:
    M = np.array([[1.0, 0.0, float(ox)], [0.0, 1.0, float(oy)]], dtype=np.float32)
    return np.clip(cv2.warpAffine(tpl, M, (roi_w, roi_h), flags=cv2.INTER_LINEAR, borderValue=0.0), 0.0, 1.0)


def refine_and_unblend_patch(
    img_bgr: np.ndarray,
    x: int,
    y: int,
    tpl: np.ndarray,
    fixed_alpha: Optional[float],
    min_improve: float = 0.55,
    build_mask_only: bool = False,
    mask_thr: float = 0.13,
    dilate_iter: int = 2,
    close_k: int = 3,
    roi_pad: int = 4,
) -> Tuple[bool, Optional[np.ndarray], np.ndarray, float]:
    H, W = img_bgr.shape[:2]
    th, tw = tpl.shape
    pad = max(4, int(roi_pad))
    rx1, ry1 = max(0, x - pad), max(0, y - pad)
    rx2, ry2 = min(W, x + tw + pad), min(H, y + th + pad)
    if rx2 <= rx1 or ry2 <= ry1:
        return False, None, np.zeros((0, 0), dtype=np.uint8), 0.45

    rh, rw = ry2 - ry1, rx2 - rx1
    roi = img_bgr[ry1:ry2, rx1:rx2].astype(np.float32)
    roi_gray = cv2.cvtColor(roi.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)

    base_ox, base_oy = float(x - rx1), float(y - ry1)
    sigma = float(np.clip(th * 0.14, 2.5, 10.0))
    hp_gray = signed_highpass(roi_gray, sigma=sigma)
    non_clip = roi_gray < 246.0

    def score_shift(dx: float, dy: float) -> float:
        ms = place_template_in_roi(tpl, base_ox + dx, base_oy + dy, rh, rw)
        v = non_clip & (cv2.dilate((ms > 0.10).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        if int(v.sum()) < 20:
            return -1.0
        a = ms[v] - ms[v].mean()
        b = hp_gray[v] - hp_gray[v].mean()
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.dot(a, b) / denom) if denom > 1e-6 else -1.0

    best_dx, best_dy, best_sc = 0.0, 0.0, -1.0
    for dx in range(-3, 4):
        for dy in range(-3, 4):
            sc = score_shift(float(dx), float(dy))
            if sc > best_sc:
                best_sc, best_dx, best_dy = sc, float(dx), float(dy)
    cx, cy = best_dx, best_dy
    for dx in np.arange(cx - 1.0, cx + 1.01, 0.25):
        for dy in np.arange(cy - 1.0, cy + 1.01, 0.25):
            sc = score_shift(float(dx), float(dy))
            if sc > best_sc:
                best_sc, best_dx, best_dy = sc, float(dx), float(dy)

    m_aligned = place_template_in_roi(tpl, base_ox + best_dx, base_oy + best_dy, rh, rw)
    raw_m = (m_aligned > mask_thr).astype(np.uint8) * 255
    if close_k > 1:
        ck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
        raw_m = cv2.morphologyEx(raw_m, cv2.MORPH_CLOSE, ck)
        # Dense block logos: fill letter gaps with convex hull to prevent LaMa speckle artifacts
        if close_k >= 9:
            pts = cv2.findNonZero(raw_m)
            if pts is not None and len(pts) >= 3:
                hull = cv2.convexHull(pts)
                raw_m = np.zeros_like(raw_m)
                cv2.fillConvexPoly(raw_m, hull, 255)
    if dilate_iter > 0:
        dk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        stroke_mask = cv2.dilate(raw_m, dk, iterations=dilate_iter)
    else:
        stroke_mask = raw_m

    if build_mask_only:
        return False, None, stroke_mask, 0.45

    eval_zone = (m_aligned > 0.14) & non_clip
    if int(eval_zone.sum()) < 20:
        return False, None, stroke_mask, 0.45

    bg_map = cv2.inpaint(roi_gray.astype(np.uint8), stroke_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA).astype(np.float32)
    if float(np.median(bg_map[eval_zone])) > 235.0:
        return False, None, stroke_mask, 0.45

    if fixed_alpha is not None:
        best_a = float(np.clip(fixed_alpha, 0.05, 0.72))
    else:
        best_a, best_err = 0.45, float("inf")
        for a in np.arange(0.15, 0.73, 0.02):
            am = np.clip(a * m_aligned, 0.0, 0.85)
            rest_g = np.clip((roi_gray - 255.0 * am) / (1.0 - am), 0.0, 255.0)
            err = float(np.mean(np.abs(rest_g[eval_zone] - bg_map[eval_zone])))
            if err < best_err:
                best_err, best_a = err, float(a)

    am = np.clip(best_a * m_aligned, 0.0, 0.85)
    rest_g = np.clip((roi_gray - 255.0 * am) / (1.0 - am), 0.0, 255.0)
    err_before = float(np.mean(np.abs(roi_gray[eval_zone] - bg_map[eval_zone])))
    err_after = float(np.mean(np.abs(rest_g[eval_zone] - bg_map[eval_zone])))
    if err_before < 1e-3 or (err_after / err_before) > (1.0 - min_improve):
        return False, None, stroke_mask, best_a

    a3 = am[..., None]
    restored = np.clip((roi - 255.0 * a3) / (1.0 - a3), 0.0, 255.0)
    return True, restored, stroke_mask, best_a


def detect_lama_devices() -> Dict[str, object]:
    """Probe available PyTorch compute devices without loading SimpleLama weights."""
    info: Dict[str, object] = {
        "torch": False,
        "cuda": False,
        "cuda_name": "",
        "vram_gb": 0.0,
        "cuda_devices": [],
        "mps": False,
        "default": "cpu",
    }
    try:
        import torch
        info["torch"] = True
        if torch.cuda.is_available():
            count = int(torch.cuda.device_count())
            devs = []
            for idx in range(count):
                props = torch.cuda.get_device_properties(idx)
                devs.append({
                    "index": idx,
                    "device": f"cuda:{idx}",
                    "name": str(torch.cuda.get_device_name(idx)),
                    "vram_gb": round(props.total_memory / (1024 ** 3), 1),
                })
            if devs:
                info["cuda"] = True
                info["cuda_devices"] = devs
                info["cuda_name"] = devs[0]["name"]
                info["vram_gb"] = devs[0]["vram_gb"]
                info["default"] = "cuda:0"
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            info["mps"] = True
            info["default"] = "mps"
    except Exception:
        pass
    return info


def resolve_lama_device(pref: str = "auto") -> str:
    """Resolve user preference (auto/cuda/cuda:N/mps/cpu) to a valid PyTorch device string."""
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
                    print(f"[Inpaint] CUDA device index {idx} out of range; falling back to cuda:0.")
                    return "cuda:0"
                return f"cuda:{idx}"
            return "cuda"
        except Exception as e:
            print(f"[Inpaint] CUDA check failed ({e}); falling back to cpu.")
            return "cpu"
    if raw == "mps":
        try:
            import torch
            if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                return "mps"
        except Exception:
            pass
        print("[Inpaint] MPS requested but unavailable; falling back to cpu.")
        return "cpu"
    print(f"[Inpaint] Unknown LaMa device '{raw}'; falling back to auto.")
    return resolve_lama_device("auto")


def _same_torch_device(cur_dev: object, target_str: str) -> bool:
    c = str(cur_dev or "").lower()
    t = str(target_str or "").lower()
    if c == t:
        return True
    return (c, t) in (("cuda", "cuda:0"), ("cuda:0", "cuda"))


def ensure_lama_loaded(lama_box: List[object], device_pref: str = "auto") -> object:
    """Load SimpleLama on the requested device, or move/reload cleanly if the device changed."""
    import torch
    target = resolve_lama_device(device_pref)
    cur = lama_box[0]
    if cur is not None:
        if _same_torch_device(getattr(cur, "device", ""), target):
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
    print(f"[Inpaint] Loaded SimpleLama on {target}{extra} (reused across batch)")
    return inst


def _inpaint_single_bbox(
    img_bgr: np.ndarray,
    mask_u8: np.ndarray,
    method: str,
    lama_box: List[object],
    lama_device: str = "auto",
) -> np.ndarray:
    if int(np.count_nonzero(mask_u8)) == 0 or method == "none":
        return img_bgr
    H, W = img_bgr.shape[:2]

    ys, xs = np.where(mask_u8 > 0)
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    context_pad, min_crop, edge_pad = 192, 512, 32
    cx1 = max(0, x1 - context_pad)
    cy1 = max(0, y1 - context_pad)
    cx2 = min(W, x2 + context_pad)
    cy2 = min(H, y2 + context_pad)
    cw, ch = cx2 - cx1, cy2 - cy1
    if cw < min_crop and W > cw:
        tw = min(min_crop, W)
        cx1 = max(0, min(W - tw, cx1 - (tw - cw) // 2))
        cx2 = cx1 + tw
    if ch < min_crop and H > ch:
        th = min(min_crop, H)
        cy1 = max(0, min(H - th, cy1 - (th - ch) // 2))
        cy2 = cy1 + th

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

    repaired_crop = None
    if method == "lama":
        try:
            lama = ensure_lama_loaded(lama_box, lama_device)
            # Pad with BORDER_REPLICATE to a multiple of 8 to prevent dark borders and size drift
            pad_h = (8 - (work_img.shape[0] % 8)) % 8
            pad_w = (8 - (work_img.shape[1] % 8)) % 8
            if pad_h or pad_w:
                img_in = cv2.copyMakeBorder(work_img, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
                mask_in = cv2.copyMakeBorder(work_mask, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
            else:
                img_in, mask_in = work_img, work_mask
            pil_i = Image.fromarray(cv2.cvtColor(img_in, cv2.COLOR_BGR2RGB))
            pil_m = Image.fromarray(mask_in).convert("L")
            res_bgr = cv2.cvtColor(np.array(lama(pil_i, pil_m)), cv2.COLOR_RGB2BGR)
            repaired_crop = res_bgr[pt:pt + crop_h, pl:pl + crop_w]
        except Exception as e:
            print(f"[Info] LaMa unavailable ({e}); falling back to Telea.")

    if repaired_crop is None:
        tmp_rep = cv2.inpaint(work_img, work_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
        repaired_crop = tmp_rep[pt:pt + crop_h, pl:pl + crop_w]

    out = img_bgr.copy()
    sub_out = out[cy1:cy2, cx1:cx2]
    m_bool = crop_mask > 0
    sub_out[m_bool] = repaired_crop[m_bool]
    return out


def inpaint_region(
    img_bgr: np.ndarray,
    mask_u8: np.ndarray,
    method: str,
    lama_box: List[object],
    lama_device: str = "auto",
) -> np.ndarray:
    """Split far-apart mask clusters into independent local crops to avoid running LaMa on a giant 4K union box."""
    if int(np.count_nonzero(mask_u8)) == 0 or method == "none":
        return img_bgr
    H, W = img_bgr.shape[:2]
    # Fast cluster check on 8x downsampled mask (INTER_AREA keeps thin 1px strokes)
    if max(H, W) >= 1000:
        sh, sw = max(1, H // 8), max(1, W // 8)
        small_src = (mask_u8 > 0).astype(np.uint8) * 255
        small = (cv2.resize(small_src, (sw, sh), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (37, 37))  # ~148px merge radius in full image
        dil = cv2.dilate(small, k, iterations=1)
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(dil, connectivity=8)
        if n_lbl > 2:
            ys, xs = np.where(mask_u8 > 0)
            union_area = (int(xs.max()) - int(xs.min()) + 1) * (int(ys.max()) - int(ys.min()) + 1)
            est_sum = 0
            boxes: List[Tuple[int, int, int, int]] = []
            for i in range(1, n_lbl):
                bx = int(stats[i, cv2.CC_STAT_LEFT]) * 8
                by = int(stats[i, cv2.CC_STAT_TOP]) * 8
                bw = int(stats[i, cv2.CC_STAT_WIDTH]) * 8
                bh = int(stats[i, cv2.CC_STAT_HEIGHT]) * 8
                if bw <= 0 or bh <= 0:
                    continue
                x1, y1 = max(0, bx), max(0, by)
                x2, y2 = min(W, bx + bw + 8), min(H, by + bh + 8)
                sub_m = mask_u8[y1:y2, x1:x2]
                if not np.any(sub_m > 0):
                    continue
                sy, sx = np.where(sub_m > 0)
                tx1, ty1 = x1 + int(sx.min()), y1 + int(sy.min())
                tx2, ty2 = x1 + int(sx.max()) + 1, y1 + int(sy.max()) + 1
                cw = min(W, max(512, (tx2 - tx1) + 384))
                ch = min(H, max(512, (ty2 - ty1) + 384))
                est_sum += cw * ch
                boxes.append((tx1, ty1, tx2, ty2))
            if len(boxes) >= 2 and union_area > 900 * 900 and est_sum < union_area * 0.65:
                out = img_bgr
                rem = mask_u8.copy()
                for tx1, ty1, tx2, ty2 in boxes:
                    sub = rem[ty1:ty2, tx1:tx2]
                    if not np.any(sub > 0):
                        continue
                    cm = np.zeros_like(mask_u8)
                    cm[ty1:ty2, tx1:tx2] = sub
                    rem[ty1:ty2, tx1:tx2] = 0
                    out = _inpaint_single_bbox(out, cm, method, lama_box, lama_device=lama_device)
                if np.any(rem > 0):
                    out = _inpaint_single_bbox(out, rem, method, lama_box, lama_device=lama_device)
                return out
    return _inpaint_single_bbox(img_bgr, mask_u8, method, lama_box, lama_device=lama_device)


# ---------------------------------------------------------------------------
# Template/image collection and main batch pipeline
# ---------------------------------------------------------------------------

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

    loaded: List[StampTemplate] = []
    for p in paths:
        try:
            st = load_stamp_template(p)
            loaded.append(st)
            warn = "  [Note] High fill ratio; check extraction with --debug" if st.fill_ratio > 0.30 else ""
            print(f"[Stamp] {st.name}: {st.desc} -> {st.mask.shape[1]}x{st.mask.shape[0]} (fill={st.fill_ratio:.1%}){warn}")
        except Exception as e:
            print(f"[Skip stamp] {p.name}: {e}")
    return loaded


def parse_texts_arg(raw_texts: Optional[str]) -> List[str]:
    if not raw_texts:
        return []
    parts = raw_texts.replace("，", ",").split(",")
    return [p.strip() for p in parts if p.strip()]


def _natural_sort_key(p: Path) -> List[object]:
    """Fallback natural numeric sort for non-Windows platforms."""
    s = str(p).lower()
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", s)]


def _get_win_strcmp_logical():
    if sys.platform != "win32":
        return None
    try:
        fn = ctypes.windll.shlwapi.StrCmpLogicalW
        fn.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p]
        fn.restype = ctypes.c_int
        return fn
    except Exception:
        return None


_WIN_STRCMP_LOGICAL = _get_win_strcmp_logical()


def sort_paths_natural(paths: Sequence[Path]) -> List[Path]:
    """Sort paths using Windows File Explorer order (StrCmpLogicalW) when on Windows."""
    if _WIN_STRCMP_LOGICAL is not None:
        cmp_fn = _WIN_STRCMP_LOGICAL
        def _cmp(a: Path, b: Path) -> int:
            c = cmp_fn(str(a.parent), str(b.parent))
            if c != 0:
                return c
            return cmp_fn(a.name, b.name)
        return sorted(paths, key=functools.cmp_to_key(_cmp))
    return sorted(paths, key=_natural_sort_key)


def collect_images(input_path: Path, exclude_dirs: Sequence[Path]) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    if not input_path.is_dir():
        return []
    imgs: List[Path] = []
    for p in sort_paths_natural(list(input_path.rglob("*"))):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        if any(is_inside_dir(p, ex) for ex in exclude_dirs):
            continue
        imgs.append(p)
    return imgs


def select_candidates_for_image(
    gray: np.ndarray,
    stamps: List[StampTemplate],
    fallback_texts: List[str],
    font_info: Optional[Tuple[str, int]],
    args: argparse.Namespace,
    hp_cache: Dict[float, np.ndarray],
) -> Tuple[List[MatchCandidate], Optional[MatchCandidate]]:
    """
    Select matching candidates across all stamp templates (and optional text fallback).
    Returns: (selected_candidates, overall_best_candidate_for_diagnostics)
    """
    evaluated: List[MatchCandidate] = []
    min_single_ncc = max(0.68, args.thresh + 0.20)

    for st in stamps:
        hits, best_info = find_watermarks_stamp(
            gray, st, args.thresh, args.min_scale, args.max_scale, args.stamp_angle_search, hp_cache
        )
        r_score = compute_rank_score(hits, best_info[0])
        cand = MatchCandidate(
            label=st.name, kind="stamp", hits=hits, best_info=best_info, rank_score=r_score, stamp_obj=st
        )
        evaluated.append(cand)
        # Early-stop when a single template matches with very high confidence
        if not args.multi_stamp and len(hits) >= 5 and best_info[0] >= 0.86:
            break

    def is_reliable(c: MatchCandidate) -> bool:
        if not c.hits:
            return False
        if len(c.hits) >= 2:
            return True
        # Relax single-hit threshold for dense corner logos (no sparse outer dashes) to tolerate partial occlusion
        is_dense_logo = (
            c.kind == "stamp"
            and c.stamp_obj is not None
            and c.stamp_obj.core_bbox is None
            and c.stamp_obj.fill_ratio >= 0.15
        )
        req_ncc = max(0.55, args.thresh + 0.10) if is_dense_logo else min_single_ncc
        return c.best_info[0] >= req_ncc

    reliable = [c for c in evaluated if is_reliable(c)]

    # If no image template matched reliably, try optional font-rendered text fallback
    if not reliable and fallback_texts and font_info is not None:
        font_sizes = list(range(args.min_size, args.max_size + 1, 2))
        for txt in fallback_texts:
            hits, best_info = find_watermarks_font(
                gray, txt, font_info, args.angle, args.angle_range, font_sizes, args.thresh, hp_cache
            )
            r_score = compute_rank_score(hits, best_info[0])
            cand = MatchCandidate(
                label=f"text:{txt}", kind="text", hits=hits, best_info=best_info, rank_score=r_score
            )
            evaluated.append(cand)
        reliable = [c for c in evaluated if is_reliable(c)]

    # Update overall best candidate for diagnostics
    overall_best = max(evaluated, key=lambda c: c.rank_score) if evaluated else None

    if not reliable:
        return [], overall_best

    if args.multi_stamp:
        reliable.sort(key=lambda c: c.rank_score, reverse=True)
        return reliable, overall_best

    winner = max(reliable, key=lambda c: c.rank_score)
    return [winner], overall_best


# ---------------------------------------------------------------------------
# Optional VLM overlay-text detection and verification loop (OpenAI / Basalt compatible)
# ---------------------------------------------------------------------------

_VLM_DEFAULT_MAX_PIXELS = 60_000_000  # stay safely below Basalt's 64 MP per-image limit
_VLM_DEFAULT_MAX_BYTES = 30 * 1024 * 1024  # stay safely below Basalt's 32 MiB per-image limit


def _vlm_log(msg: str, vlm_opts: Optional[Dict[str, object]] = None) -> None:
    cb = vlm_opts.get("log_cb") if isinstance(vlm_opts, dict) else None
    if callable(cb):
        try:
            cb(msg)
            return
        except Exception:
            pass
    print(msg, flush=True)


def _format_http_err_body(raw_body: str, limit: int = 240) -> str:
    txt = (raw_body or "").strip()
    if not txt:
        return ""
    try:
        data = json.loads(txt)
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict):
                msg = str(err.get("message") or err.get("detail") or err.get("type") or "").strip()
                if msg:
                    txt = msg
            elif isinstance(err, str) and err.strip():
                txt = err.strip()
            elif data.get("detail"):
                txt = str(data.get("detail")).strip()
    except Exception:
        pass
    txt = re.sub(r"\s+", " ", txt)
    return (txt[:limit] + "...") if len(txt) > limit else txt


def _encode_image_b64(
    img_bgr: np.ndarray,
    max_side: int = 1600,
    quality: int = 90,
    img_format: str = "jpg",
    max_pixels: int = _VLM_DEFAULT_MAX_PIXELS,
    max_bytes: int = _VLM_DEFAULT_MAX_BYTES,
    log_cb=None,
) -> Tuple[str, str]:
    def _log(msg: str) -> None:
        if callable(log_cb):
            try:
                log_cb(msg)
                return
            except Exception:
                pass
        print(msg, flush=True)

    orig_h, orig_w = img_bgr.shape[:2]
    work = img_bgr
    adjusted_reasons: List[str] = []
    if max_side > 0 and max(orig_h, orig_w) > max_side:
        s = max_side / float(max(orig_h, orig_w))
        work = cv2.resize(work, (max(1, int(round(orig_w * s))), max(1, int(round(orig_h * s)))), interpolation=cv2.INTER_AREA)

    if max_pixels > 0:
        wh, ww = work.shape[:2]
        if ww * wh > max_pixels:
            ps = float(np.sqrt(float(max_pixels) / float(ww * wh)))
            nw = max(1, int(round(ww * ps)))
            nh = max(1, int(round(wh * ps)))
            while nw * nh > max_pixels and max(nw, nh) > 1:
                if nw >= nh:
                    nw -= 1
                else:
                    nh -= 1
            work = cv2.resize(work, (nw, nh), interpolation=cv2.INTER_AREA)
            adjusted_reasons.append(f"pixels {ww * wh / 1e6:.1f}MP->{nw * nh / 1e6:.1f}MP")

    fmt = (img_format or "jpg").strip().lower()
    q = max(1, min(100, int(quality)))

    def _encode_once(f_name: str, q_val: int) -> Tuple[bytes, str]:
        if f_name == "png":
            ok, buf = cv2.imencode(".png", work)
            if not ok:
                raise RuntimeError("PNG encode failed")
            return buf.tobytes(), "image/png"
        ok, buf = cv2.imencode(".jpg", work, [cv2.IMWRITE_JPEG_QUALITY, max(1, min(100, int(q_val)))])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        return buf.tobytes(), "image/jpeg"

    raw, mime = _encode_once(fmt, q)
    used_desc = "PNG" if fmt == "png" else f"JPEG {q}"

    if max_bytes > 0 and len(raw) > max_bytes:
        orig_mb = len(raw) / (1024 * 1024)
        tried_jpg: List[int] = []
        if fmt == "png":
            tried_jpg = [95, 90, 85, 75]
        else:
            tried_jpg = [qv for qv in (90, 85, 75) if qv < q]
        for qv in tried_jpg:
            cand, cand_mime = _encode_once("jpg", qv)
            raw, mime, used_desc = cand, cand_mime, f"JPEG {qv}"
            if len(raw) <= max_bytes:
                break
        if len(raw) > max_bytes:
            for _ in range(6):
                wh, ww = work.shape[:2]
                if max(ww, wh) <= 512:
                    break
                nw = max(1, int(round(ww * 0.8)))
                nh = max(1, int(round(wh * 0.8)))
                work = cv2.resize(work, (nw, nh), interpolation=cv2.INTER_AREA)
                cand, cand_mime = _encode_once("jpg", 85)
                raw, mime, used_desc = cand, cand_mime, f"JPEG 85"
                if len(raw) <= max_bytes:
                    break
        adjusted_reasons.append(f"size {orig_mb:.1f}MiB->{len(raw) / (1024 * 1024):.1f}MiB ({used_desc})")

    if adjusted_reasons:
        wh, ww = work.shape[:2]
        _log(f"  [VLM auto-fit] {orig_w}x{orig_h} -> {ww}x{wh} ({', '.join(adjusted_reasons)})")
    return base64.b64encode(raw).decode("ascii"), mime


def _encode_jpeg_b64(img_bgr: np.ndarray, max_side: int = 1600, quality: int = 90) -> str:
    b64, _ = _encode_image_b64(img_bgr, max_side=max_side, quality=quality, img_format="jpg")
    return b64


def _extract_json_obj(text: str) -> Optional[Dict[str, object]]:
    s = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"\{.*\}", s, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def build_vlm_payload(
    model: str,
    messages: List[Dict[str, object]],
    max_tokens: int = 1024,
    temperature: float = 0.0,
    think_mode: str = "auto",
    think_budget: Optional[int] = None,
    extra_json: Optional[object] = None,
) -> Dict[str, object]:
    """Build an OpenAI / llama.cpp / Basalt / vLLM compatible VLM payload with thinking-budget and extra JSON support."""
    payload: Dict[str, object] = {
        "model": model,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "messages": messages,
    }
    tm = (think_mode or "auto").strip().lower()
    if think_budget is not None:
        tb = int(think_budget)
        if tb >= 0:
            payload["reasoning_budget"] = tb
        if tb == 0 and tm == "auto":
            tm = "off"
    if tm == "off":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload.setdefault("reasoning_budget", 0)
    elif tm == "on":
        payload["chat_template_kwargs"] = {"enable_thinking": True}
    if extra_json:
        if isinstance(extra_json, str):
            raw = extra_json.strip()
            if raw:
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        payload.update(parsed)
                except json.JSONDecodeError as e:
                    print(f"  [VLM extra_json parse error, ignored] {e}")
        elif isinstance(extra_json, dict):
            payload.update(extra_json)
    return payload


_VLM_COOLDOWN_UNTIL = 0.0
_VLM_COOLDOWN_MSG_PRINTED = False
_VLM_COOLDOWN_LOCK = threading.Lock()


def clamp_vlm_concurrency(val: object, max_val: int = 32) -> int:
    try:
        n = int(val)
    except (TypeError, ValueError):
        return 1
    return max(1, min(max_val, n))


def _enhance_for_vlm_detection(img_bgr: np.ndarray) -> np.ndarray:
    """Local adaptive contrast boost (CLAHE + mild unsharp) for VLM detection of faint text; inpainting still uses original RGB."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l_enh = clahe.apply(l_ch)
    out = cv2.cvtColor(cv2.merge([l_enh, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(out, (0, 0), 1.2)
    return cv2.addWeighted(out, 1.35, blur, -0.35, 0)


def _free_mem_if_needed(hp_cache: Optional[Dict[float, np.ndarray]] = None, img_shape: Tuple[int, ...] = ()) -> None:
    if hp_cache is not None:
        hp_cache.clear()
    if img_shape and max(img_shape[:2]) >= 1800:
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def vlm_chat_json(
    url: str,
    model: str,
    prompt: str,
    img_bgr: np.ndarray,
    max_side: int = 1600,
    timeout: float = 60.0,
    max_tokens: int = 1024,
    vlm_opts: Optional[Dict[str, object]] = None,
) -> Optional[Dict[str, object]]:
    global _VLM_COOLDOWN_UNTIL, _VLM_COOLDOWN_MSG_PRINTED
    now = time.time()
    with _VLM_COOLDOWN_LOCK:
        if now < _VLM_COOLDOWN_UNTIL:
            return None
        _VLM_COOLDOWN_MSG_PRINTED = False

    opts = vlm_opts or {}
    eff_max_tokens = int(opts.get("max_tokens", max_tokens) or max_tokens)
    eff_temp = float(opts.get("temperature", 0.0) or 0.0)
    eff_think_mode = str(opts.get("think_mode", "auto") or "auto")
    raw_tb = opts.get("think_budget", None)
    eff_tb: Optional[int] = None
    if raw_tb not in (None, "", -1, "-1"):
        try:
            eff_tb = int(raw_tb)
        except (TypeError, ValueError):
            eff_tb = None
    eff_extra = opts.get("extra_json", None)
    eff_fmt = str(opts.get("img_format", "jpg") or "jpg").strip().lower()
    eff_quality = int(opts.get("img_quality", 90) or 90)

    b64, mime = _encode_image_b64(
        img_bgr,
        max_side=max_side,
        quality=eff_quality,
        img_format=eff_fmt,
        log_cb=opts.get("log_cb"),
    )
    messages: List[Dict[str, object]] = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            ],
        }
    ]
    payload = build_vlm_payload(
        model=model,
        messages=messages,
        max_tokens=eff_max_tokens,
        temperature=eff_temp,
        think_mode=eff_think_mode,
        think_budget=eff_tb,
        extra_json=eff_extra,
    )
    body = json.dumps(payload).encode("utf-8")
    for attempt in range(2):
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"]
            if isinstance(content, list):
                content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
            return _extract_json_obj(str(content))
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="ignore")
            except Exception:
                pass
            if any(k in err_body.lower() for k in ("ram low", "low memory", "oom", "out of memory")):
                should_log = False
                with _VLM_COOLDOWN_LOCK:
                    _VLM_COOLDOWN_UNTIL = time.time() + 12.0
                    if not _VLM_COOLDOWN_MSG_PRINTED:
                        _VLM_COOLDOWN_MSG_PRINTED = True
                        should_log = True
                if should_log:
                    _vlm_log("  [VLM low-RAM cooldown 12s] Lower server --resident-budget-gib, disable thinking, or reduce max_side", vlm_opts)
                return None
            if e.code >= 500 and attempt == 0:
                time.sleep(0.5)
                continue
            detail = _format_http_err_body(err_body)
            if detail:
                _vlm_log(f"  [VLM HTTP {e.code}] {detail}", vlm_opts)
            else:
                _vlm_log(f"  [VLM error] {e}", vlm_opts)
            return None
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError) as e:
            if attempt == 0 and isinstance(e, TimeoutError):
                continue
            if "10061" in str(e) or "Connection refused" in str(e):
                with _VLM_COOLDOWN_LOCK:
                    _VLM_COOLDOWN_UNTIL = time.time() + 10.0
            _vlm_log(f"  [VLM error] {e}", vlm_opts)
            return None
    return None


def _parse_norm_boxes(raw_boxes: object, W: int, H: int, max_area_ratio: float = 0.35) -> List[Tuple[int, int, int, int]]:
    out: List[Tuple[int, int, int, int]] = []
    if not isinstance(raw_boxes, list):
        return out
    for b in raw_boxes:
        if not isinstance(b, (list, tuple)) or len(b) != 4:
            continue
        try:
            nx1, ny1, nx2, ny2 = [float(v) for v in b]
        except (TypeError, ValueError):
            continue
        x1 = int(round(np.clip(min(nx1, nx2), 0.0, 1000.0) / 1000.0 * W))
        y1 = int(round(np.clip(min(ny1, ny2), 0.0, 1000.0) / 1000.0 * H))
        x2 = int(round(np.clip(max(nx1, nx2), 0.0, 1000.0) / 1000.0 * W))
        y2 = int(round(np.clip(max(ny1, ny2), 0.0, 1000.0) / 1000.0 * H))
        bw, bh = x2 - x1, y2 - y1
        if bw < 8 or bh < 8:
            continue
        if bw * bh > max_area_ratio * W * H:
            continue
        out.append((x1, y1, x2, y2))
    return out


def build_vlm_stroke_mask(
    img_bgr: np.ndarray,
    box: Tuple[int, int, int, int],
    pad: int = 8,
    dilate_px: int = 3,
) -> np.ndarray:
    """
    Extract a stroke-level inpainting mask inside a VLM box so LaMa does not blur object edges/textures into a gray rectangle.
    - Combines fine signed high-pass with multi-scale (fine + size-adaptive) white top-hat for light text and icons
      (prevents thick filled dots/hearts on high-resolution images from losing their interior); falls back to black
      top-hat for dark translucent text if sparse.
    - Applies gentle closing and fills small enclosed intensity-matched holes (e.g. hollow centers of thick hearts/dots).
    - Falls back to a tight rectangle only when virtually no strokes can be segmented (ultra-faint text).
    """
    H, W = img_bgr.shape[:2]
    eff_pad = max(2, min(int(pad), 10))
    x1 = max(0, int(box[0]) - eff_pad)
    y1 = max(0, int(box[1]) - eff_pad)
    x2 = min(W, int(box[2]) + eff_pad)
    y2 = min(H, int(box[3]) + eff_pad)
    full = np.zeros((H, W), dtype=np.uint8)
    crop = img_bgr[y1:y2, x1:x2]
    ch, cw = crop.shape[:2]
    if ch < 8 or cw < 8:
        return full

    gray_u8 = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = gray_u8.astype(np.float32)
    min_dim = min(ch, cw)
    blur = cv2.GaussianBlur(gray, (0, 0), 5.0)
    hp = gray - blur

    k_fine = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    k_max = max(15, min(65, (min_dim // 2) | 1))
    k_adapt = max(15, min(k_max, int(round(min_dim * 0.10)) | 1))

    def _hat_adapt(op: int, ks: int) -> np.ndarray:
        if ks <= 27:
            kk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
            return cv2.morphologyEx(gray_u8, op, kk).astype(np.float32)
        ds = 2 if ks <= 45 else 3
        sh, sw = max(4, ch // ds), max(4, cw // ds)
        small = cv2.resize(gray_u8, (sw, sh), interpolation=cv2.INTER_AREA)
        sk = max(5, (ks // ds) | 1)
        kk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sk, sk))
        bg_op = cv2.MORPH_OPEN if op == cv2.MORPH_TOPHAT else cv2.MORPH_CLOSE
        bg_s = cv2.morphologyEx(small, bg_op, kk)
        bg = cv2.resize(bg_s, (cw, ch), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        return np.maximum(gray - bg, 0.0) if op == cv2.MORPH_TOPHAT else np.maximum(bg - gray, 0.0)

    def _binarize(sig_pos: np.ndarray) -> np.ndarray:
        vals = sig_pos[sig_pos > 1.5]
        if vals.size < 40:
            return np.zeros((ch, cw), dtype=np.uint8)
        thr = float(np.clip(float(np.percentile(vals, 42.0)) * 0.80, 5.5, 22.0))
        m = (sig_pos >= thr).astype(np.uint8) * 255
        n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        clean = np.zeros_like(m)
        for i in range(1, n_lbl):
            if int(stats[i, cv2.CC_STAT_AREA]) >= 5:
                clean[lbl == i] = 255
        return clean

    def _fill_small_holes(mask_u8: np.ndarray, is_light: bool) -> np.ndarray:
        ck = max(3, min(7, int(round(min_dim * 0.01)) | 1))
        ck_el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck, ck))
        closed = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, ck_el)
        if not np.any(closed > 0):
            return closed
        inv = cv2.bitwise_not(closed)
        n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(inv, 4)
        max_hole = max(120, min(12000, int(0.06 * ch * cw)))
        stroke_med = float(np.median(gray[closed > 0]))
        for i in range(1, n_lbl):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area > max_hole:
                continue
            bx = int(stats[i, cv2.CC_STAT_LEFT])
            by = int(stats[i, cv2.CC_STAT_TOP])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if bx == 0 or by == 0 or bx + bw >= cw or by + bh >= ch:
                continue
            hm = (lbl == i)
            vals = gray[hm]
            hmed = float(np.median(vals))
            hstd = float(np.std(vals))
            if hstd <= 18.0 and (
                (is_light and hmed >= stroke_med - 24.0) or ((not is_light) and hmed <= stroke_med + 24.0)
            ):
                closed[hm] = 255
        return closed

    th_fine = cv2.morphologyEx(gray_u8, cv2.MORPH_TOPHAT, k_fine).astype(np.float32)
    th_adapt = _hat_adapt(cv2.MORPH_TOPHAT, k_adapt) if k_adapt > 15 else th_fine
    th_comb = np.maximum(th_fine, th_adapt)
    pos_sig = np.maximum(hp, th_comb * 0.75)

    clean = _binarize(pos_sig)
    is_light = True
    ratio = float((clean > 0).mean())
    th_on_clean = float(np.median(th_comb[clean > 0])) if np.any(clean > 0) else 0.0
    if ratio < 0.06 or th_on_clean < 8.0:
        bh_fine = cv2.morphologyEx(gray_u8, cv2.MORPH_BLACKHAT, k_fine).astype(np.float32)
        bh_adapt = _hat_adapt(cv2.MORPH_BLACKHAT, k_adapt) if k_adapt > 15 else bh_fine
        bh_comb = np.maximum(bh_fine, bh_adapt)
        neg_sig = np.maximum(-hp, bh_comb * 0.75)
        dclean = _binarize(neg_sig)
        d_ratio = float((dclean > 0).mean())
        bh_on_dclean = float(np.median(bh_comb[dclean > 0])) if np.any(dclean > 0) else 0.0
        if (
            (ratio < 0.06 and d_ratio > ratio and bh_on_dclean >= 12.0 and bh_on_dclean > th_on_clean)
            or (th_on_clean < 8.0 and bh_on_dclean >= 20.0 and d_ratio >= 0.03)
        ):
            clean = dclean
            ratio = d_ratio
            is_light = False

    if ratio < 0.04:
        clean = np.full((ch, cw), 255, dtype=np.uint8)
    else:
        clean = _fill_small_holes(clean, is_light)
        eff_dil = int(round(dilate_px * float(np.clip(min_dim / 260.0, 1.0, 1.8)))) if dilate_px > 0 else 0
        if eff_dil > 0:
            dk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (eff_dil * 2 + 1, eff_dil * 2 + 1))
            clean = cv2.dilate(clean, dk, iterations=1)

    full[y1:y2, x1:x2] = clean
    return full


def build_vlm_retry_mask(
    img_bgr: np.ndarray,
    bad_items: Sequence[Tuple[Tuple[int, int, int, int], Sequence[Tuple[int, int, int, int]]]],
    pad: int = 12,
    dilate_px: int = 5,
) -> np.ndarray:
    """
    Build the second-pass retry mask after VLM verification flags residual spots.
    - When VLM localized specific residual box(es) (rb != parent box), fill a solid padded rectangle
      so stubborn dots or filled icons cannot slip through stroke segmentation a second time.
    - When VLM returned no sub-boxes and fell back to the full large parent box (> 120x120), use the
      adaptive stroke mask with stronger dilation to avoid wiping large background areas.
    """
    H, W = img_bgr.shape[:2]
    rmask = np.zeros((H, W), dtype=np.uint8)
    eff_pad = max(6, int(pad))
    for parent_box, res_boxes in bad_items:
        p_norm = tuple(int(v) for v in parent_box)
        for rb in res_boxes:
            rx1, ry1, rx2, ry2 = int(rb[0]), int(rb[1]), int(rb[2]), int(rb[3])
            is_full_fallback = p_norm == (rx1, ry1, rx2, ry2) and (rx2 - rx1) * (ry2 - ry1) > 120 * 120
            if is_full_fallback:
                rmask = cv2.bitwise_or(
                    rmask,
                    build_vlm_stroke_mask(img_bgr, (rx1, ry1, rx2, ry2), pad=eff_pad, dilate_px=dilate_px),
                )
            else:
                cv2.rectangle(
                    rmask,
                    (max(0, rx1 - eff_pad), max(0, ry1 - eff_pad)),
                    (min(W, rx2 + eff_pad), min(H, ry2 + eff_pad)),
                    255,
                    -1,
                )
    return rmask


def _parse_vlm_overlay_items(
    obj: Optional[Dict[str, object]], W: int, H: int, max_area_ratio: float = 0.50
) -> List[Tuple[Tuple[int, int, int, int], str]]:
    """Parse items:[{text, box}] or legacy boxes:[[...]] into [((x1,y1,x2,y2), text), ...]."""
    if not obj or not obj.get("found"):
        return []
    out: List[Tuple[Tuple[int, int, int, int], str]] = []
    items = obj.get("items")
    if isinstance(items, list):
        for it in items:
            if not isinstance(it, dict) or it.get("box") is None:
                continue
            parsed = _parse_norm_boxes([it.get("box")], W, H, max_area_ratio=max_area_ratio)
            if parsed:
                out.append((parsed[0], str(it.get("text", "") or "").strip()))
    if isinstance(obj.get("boxes"), list):
        for bx in _parse_norm_boxes(obj["boxes"], W, H, max_area_ratio=max_area_ratio):
            out.append((bx, ""))
    return out


def _parse_vlm_overlay_boxes(obj: Optional[Dict[str, object]], W: int, H: int, max_area_ratio: float = 0.50) -> List[Tuple[int, int, int, int]]:
    """Compatibility wrapper accepting both items:[{text, box}] and legacy boxes:[[...]]."""
    return [b for b, _ in _parse_vlm_overlay_items(obj, W, H, max_area_ratio=max_area_ratio)]


def try_save_vlm_stamps(
    img_bgr: np.ndarray,
    labeled_boxes: Sequence[Tuple[Tuple[int, int, int, int], str]],
    stamps_dir: Path,
    stamps_list: List[StampTemplate],
    dup_cc: float = 0.80,
    log_cb=None,
    ignore_files: Optional[Collection[str]] = None,
) -> List[str]:
    """
    Safely extract and save clean VLM-detected watermarks as transparent RGBA templates in stamps/:
      - Quality gate: accepts only flat, high-contrast backgrounds (rejects noisy/textured crops);
      - Dedup: checks full-template correlation against existing stamps/ (skips if cc >= dup_cc;
        files in ignore_files such as manually disabled templates are skipped during dedup);
      - Hot-load: appends new StampTemplate to stamps_list for immediate OpenCV matching on subsequent images.
    """
    def _log(msg: str) -> None:
        if log_cb is not None:
            log_cb(msg)
        else:
            print(msg, flush=True)

    try:
        _here = str(Path(__file__).resolve().parent)
        if _here not in sys.path:
            sys.path.insert(0, _here)
        import auto_discover_stamps as ads
    except Exception as e:
        _log(f"  [Auto-save skipped] Failed to import auto_discover_stamps: {e}")
        return []

    H, W = img_bgr.shape[:2]
    saved_names: List[str] = []
    stamps_dir.mkdir(parents=True, exist_ok=True)
    for (bx1, by1, bx2, by2), raw_text in labeled_boxes:
        bw, bh = bx2 - bx1, by2 - by1
        if bw < 36 or bh < 20 or (bw * bh) > 0.12 * W * H:
            continue
        pad = max(12, int(round(min(bw, bh) * 0.18)))
        px1, py1 = max(0, bx1 - pad), max(0, by1 - pad)
        px2, py2 = min(W, bx2 + pad), min(H, by2 + pad)
        crop = img_bgr[py1:py2, px1:px2]
        if crop.shape[0] < 24 or crop.shape[1] < 36:
            continue
        bg_std, _, contrast, _ = ads.score_crop_bg(crop)
        if contrast < 65.0 or bg_std > min(32.0, contrast * 0.25):
            continue
        rgba = ads.extract_clean_white_ramp(crop)
        fill = float((rgba[:, :, 3] > 35).mean())
        fg_px = int((rgba[:, :, 3] > 35).sum())
        if rgba.shape[0] < 12 or rgba.shape[1] < 16 or fg_px < 40 or not (0.02 <= fill <= 0.55):
            continue
        dup = ads.match_existing_stamps(rgba, stamps_dir, dup_cc=dup_cc, ignore_files=ignore_files)
        if dup is not None:
            continue
        slug = ads.normalize_slug(raw_text) if raw_text else "wm"
        out_name = f"vlm_{slug}.png"
        out_p = stamps_dir / out_name
        suf = 2
        while out_p.exists():
            out_name = f"vlm_{slug}_{suf}.png"
            out_p = stamps_dir / out_name
            suf += 1
        imwrite_unicode(out_p, rgba)
        try:
            st = load_stamp_template(out_p)
            stamps_list.append(st)
        except Exception as e:
            _log(f"  [Auto-save warning] Saved {out_name} but hot-load failed: {e}")
        _log(f"  [Stamp saved] {out_name} ({rgba.shape[1]}x{rgba.shape[0]}, fill={fill:.1%}, bg_std={bg_std:.1f})")
        saved_names.append(out_name)
    return saved_names


def _vlm_detect_in_crop(
    img_bgr: np.ndarray,
    crop_box: Tuple[int, int, int, int],
    url: str,
    model: str,
    timeout: float,
    hint_names: Optional[Sequence[str]] = None,
    max_side: int = 768,
    vlm_opts: Optional[Dict[str, object]] = None,
) -> List[Tuple[int, int, int, int]]:
    rx1, ry1, rx2, ry2 = crop_box
    crop = img_bgr[ry1:ry2, rx1:rx2]
    ch, cw = crop.shape[:2]
    if ch < 24 or cw < 24:
        return []
    hint_str = f" (examples: {', '.join(hint_names)})" if hint_names else ""
    prompt = (
        f"Find ALL digitally overlaid / embedded text added on top of this zoomed crop{hint_str}, "
        "including faint watermarks, URLs, social handles (@name, QQ, Weibo, Twitter, OnlyFans), promo notices, "
        "wide horizontal banners, edge-clipped text, and small flat icons attached to overlaid text. "
        "EXCLUDE text physically printed on real scene objects (bedsheets, clothing, posters, packaging, toys). "
        "Return boxes covering the ENTIRE visible overlaid text block from start to end. "
        'Reply ONLY JSON: {"found": true/false, "boxes": [[x1, y1, x2, y2]]} '
        "using integer normalized 0-1000 coordinates within this crop."
    )
    obj = vlm_chat_json(url, model, prompt, crop, max_side=max_side, timeout=timeout, vlm_opts=vlm_opts)
    if not obj or not obj.get("found"):
        return []
    local_boxes = _parse_vlm_overlay_boxes(obj, cw, ch, max_area_ratio=0.90)
    return [(rx1 + bx1, ry1 + by1, rx1 + bx2, ry1 + by2) for bx1, by1, bx2, by2 in local_boxes]


def _vlm_expand_if_touching(
    img_bgr: np.ndarray,
    init_crop: Tuple[int, int, int, int],
    init_boxes: List[Tuple[int, int, int, int]],
    url: str,
    model: str,
    timeout: float,
    hint_names: Optional[Sequence[str]] = None,
    max_rounds: int = 3,
    vlm_opts: Optional[Dict[str, object]] = None,
) -> List[Tuple[int, int, int, int]]:
    """
    When a VLM box touches an inner crop edge (likely a wide banner or long domain clipped by the crop),
    progressively expand the crop toward the touched edge(s) (up to max_rounds) until safe margins remain.
    """
    H, W = img_bgr.shape[:2]
    rx1, ry1, rx2, ry2 = init_crop
    boxes = init_boxes
    for round_i in range(max_rounds):
        if not boxes:
            break
        cw, ch = max(1, rx2 - rx1), max(1, ry2 - ry1)
        ux1 = min(b[0] for b in boxes)
        uy1 = min(b[1] for b in boxes)
        ux2 = max(b[2] for b in boxes)
        uy2 = max(b[3] for b in boxes)
        mx = max(18, int(round(cw * 0.08)))
        my = max(16, int(round(ch * 0.08)))

        touch_l = (rx1 > 0) and ((ux1 - rx1) <= mx)
        touch_r = (rx2 < W) and ((rx2 - ux2) <= mx)
        touch_t = (ry1 > 0) and ((uy1 - ry1) <= my)
        touch_b = (ry2 < H) and ((ry2 - uy2) <= my)
        if not (touch_l or touch_r or touch_t or touch_b):
            break

        # First round expands by a large fraction; later rounds stretch to the image border
        step_x = W if round_i >= 1 else max(int(round(cw * 1.6)), int(round(W * 0.35)))
        step_y = H if round_i >= 1 else max(int(round(ch * 1.2)), int(round(H * 0.16)))
        nx1 = max(0, rx1 - step_x) if touch_l else rx1
        nx2 = min(W, rx2 + step_x) if touch_r else rx2
        ny1 = max(0, ry1 - step_y) if touch_t else ry1
        ny2 = min(H, ry2 + step_y) if touch_b else ry2
        # Add vertical margin during horizontal expansion to catch tilted banners
        if touch_l or touch_r:
            pad_v = max(24, int(round((uy2 - uy1) * 0.35)))
            ny1 = max(0, min(ny1, uy1 - pad_v))
            ny2 = min(H, max(ny2, uy2 + pad_v))
        if (nx1, ny1, nx2, ny2) == (rx1, ry1, rx2, ry2):
            break

        # Trim excess empty vertical height on very wide banners to preserve text resolution
        if (nx2 - nx1) > max(768, 2 * (ny2 - ny1)):
            bh = max(48, uy2 - uy1)
            band_pad = max(90, int(round(bh * 1.1)))
            if not touch_t:
                ny1 = max(ny1, uy1 - band_pad)
            if not touch_b:
                ny2 = min(ny2, uy2 + band_pad)

        rx1, ry1, rx2, ry2 = nx1, ny1, nx2, ny2
        eff_max_side = 1280 if max(rx2 - rx1, ry2 - ry1) > 768 else 768
        new_boxes = _vlm_detect_in_crop(
            img_bgr, (rx1, ry1, rx2, ry2), url, model, timeout, hint_names, max_side=eff_max_side, vlm_opts=vlm_opts
        )
        if not new_boxes:
            # Keep previous valid boxes if expansion misses
            break
        # Adopt expanded detection only when it covers at least comparable area
        old_area = (ux2 - ux1) * (uy2 - uy1)
        nx_u1 = min(b[0] for b in new_boxes)
        ny_u1 = min(b[1] for b in new_boxes)
        nx_u2 = max(b[2] for b in new_boxes)
        ny_u2 = max(b[3] for b in new_boxes)
        new_area = (nx_u2 - nx_u1) * (ny_u2 - ny_u1)
        if new_area >= old_area * 0.85:
            boxes = new_boxes
        else:
            break
    return boxes


def vlm_detect_watermarks_labeled(
    img_bgr: np.ndarray,
    url: str,
    model: str,
    max_side: int = 1600,
    timeout: float = 60.0,
    hint_names: Optional[Sequence[str]] = None,
    candidate_box: Optional[Tuple[int, int, int, int]] = None,
    vlm_opts: Optional[Dict[str, object]] = None,
) -> List[Tuple[Tuple[int, int, int, int], str]]:
    """Same as vlm_detect_watermarks, but keeps short text labels for naming auto-saved templates."""
    H, W = img_bgr.shape[:2]

    def clamp_box(x1: int, y1: int, x2: int, y2: int) -> Tuple[int, int, int, int]:
        return max(0, x1), max(0, y1), min(W, x2), min(H, y2)

    hint_str = f" (known templates: {', '.join(hint_names)})" if hint_names else ""
    prompt = (
        f"Find ALL digitally overlaid / embedded text added on top of this photo{hint_str}, including: "
        "very faint low-contrast semi-transparent watermarks, tiled/repeated watermark grids, "
        "large translucent horizontal/diagonal banners across the top/middle/bottom, URLs/domains, "
        "social media handles (@name, Weibo, Twitter, QQ, OnlyFans), account numbers, promo/copyright notices, "
        "captions, and small flat icons/hearts attached directly to overlaid text. "
        "Look carefully even where text barely differs from the background brightness. "
        "EXCLUDE text or logos that physically belong to the real photographed scene "
        "(for example: text printed on bedsheets, clothes, posters, walls, plush toys, or product packaging). "
        'Reply ONLY JSON: {"found": true/false, "items": [{"text": "short label", "box": [x1, y1, x2, y2]}]} '
        "using integer normalized 0-1000 coordinates covering the ENTIRE text block (all lines included)."
    )
    obj = vlm_chat_json(url, model, prompt, img_bgr, max_side=max_side, timeout=timeout, max_tokens=1024, vlm_opts=vlm_opts)
    full_items = _parse_vlm_overlay_items(obj, W, H, max_area_ratio=0.50)
    if full_items:
        return full_items

    # 2) Low-contrast fallback: retry with CLAHE-enhanced view (inpainting still runs on original RGB)
    enh_bgr = _enhance_for_vlm_detection(img_bgr)
    obj_enh = vlm_chat_json(url, model, prompt, enh_bgr, max_side=max_side, timeout=timeout, max_tokens=1024, vlm_opts=vlm_opts)
    del enh_bgr
    enh_items = _parse_vlm_overlay_items(obj_enh, W, H, max_area_ratio=0.50)
    if enh_items:
        return enh_items

    if candidate_box is not None:
        bx1, by1, bx2, by2 = candidate_box
        cx, cy = (bx1 + bx2) // 2, (by1 + by2) // 2
        half = max(110, int(max(bx2 - bx1, by2 - by1) * 0.90))
        cbox = clamp_box(cx - half, cy - half, cx + half, cy + half)
        found = _vlm_detect_in_crop(img_bgr, cbox, url, model, timeout, hint_names, vlm_opts=vlm_opts)
        if found:
            return [(b, "") for b in _vlm_expand_if_touching(img_bgr, cbox, found, url, model, timeout, hint_names, vlm_opts=vlm_opts)]

    cw = min(max(240, W // 4), W)
    ch = min(max(220, H // 4), H)
    corners = [
        (0, 0, cw, ch),
        (W - cw, 0, W, ch),
        (0, H - ch, cw, H),
        (W - cw, H - ch, W, H),
    ]
    for cbox in corners:
        cc = clamp_box(*cbox)
        found = _vlm_detect_in_crop(img_bgr, cc, url, model, timeout, hint_names, vlm_opts=vlm_opts)
        if found:
            return [(b, "") for b in _vlm_expand_if_touching(img_bgr, cc, found, url, model, timeout, hint_names, vlm_opts=vlm_opts)]
    return []


def vlm_detect_watermarks(
    img_bgr: np.ndarray,
    url: str,
    model: str,
    max_side: int = 1600,
    timeout: float = 60.0,
    hint_names: Optional[Sequence[str]] = None,
    candidate_box: Optional[Tuple[int, int, int, int]] = None,
    vlm_opts: Optional[Dict[str, object]] = None,
) -> List[Tuple[int, int, int, int]]:
    """
    Staged detection of all digitally overlaid text/watermarks (excluding real scene text on objects):
      1) Run a full-image pass first (catches mid-image handles, multi-line notices, banners in one call);
      2) Fall back to candidate and tight corner crops with edge-touch auto-expansion when full-image misses.
    """
    return [b for b, _ in vlm_detect_watermarks_labeled(
        img_bgr, url, model, max_side=max_side, timeout=timeout,
        hint_names=hint_names, candidate_box=candidate_box, vlm_opts=vlm_opts,
    )]


def vlm_verify_patch(
    img_bgr: np.ndarray,
    box: Tuple[int, int, int, int],
    url: str,
    model: str,
    timeout: float = 60.0,
    vlm_opts: Optional[Dict[str, object]] = None,
) -> Tuple[bool, List[Tuple[int, int, int, int]]]:
    """Crop around the repaired box (proportional padding) and ask VLM to check for residual fragments."""
    H, W = img_bgr.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    pad_x = max(140, int(round(bw * 0.30)))
    pad_y = max(110, int(round(bh * 0.90)))
    rx1, ry1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    rx2, ry2 = min(W, x2 + pad_x), min(H, y2 + pad_y)
    crop = img_bgr[ry1:ry2, rx1:rx2]
    ch, cw = crop.shape[:2]
    if ch < 24 or cw < 24:
        return True, []
    prompt = (
        "Inspect this cropped photo region after overlaid-text/watermark removal. "
        "Is there ANY remaining digitally overlaid text, icon/heart sticker, or obvious messy smudge where overlaid text was? "
        "Ignore real scene text physically printed on bedsheets, clothes, posters, or objects. "
        'Reply with ONLY JSON: {"clean": true/false, "boxes": [[x1, y1, x2, y2]]} '
        "using normalized 0-1000 coordinates within this crop for any residual spots (empty list if clean)."
    )
    eff_ms = 1280 if max(cw, ch) > 768 else 768
    obj = vlm_chat_json(url, model, prompt, crop, max_side=eff_ms, timeout=timeout, vlm_opts=vlm_opts)
    if not obj:
        return True, []
    if obj.get("clean", True):
        return True, []
    local_boxes = _parse_norm_boxes(obj.get("boxes"), cw, ch, max_area_ratio=0.75)
    full_boxes = [(rx1 + bx1, ry1 + by1, rx1 + bx2, ry1 + by2) for bx1, by1, bx2, by2 in local_boxes]
    if not full_boxes:
        full_boxes = [box]
    return False, full_boxes


def vlm_verify_boxes(
    img_bgr: np.ndarray,
    boxes: Sequence[Tuple[int, int, int, int]],
    url: str,
    model: str,
    timeout: float = 60.0,
    vlm_opts: Optional[Dict[str, object]] = None,
    concurrency: int = 1,
) -> List[Tuple[Tuple[int, int, int, int], bool, List[Tuple[int, int, int, int]]]]:
    """Verify multiple repaired boxes, optionally in parallel, preserving original box order."""
    box_list = list(boxes)
    if not box_list:
        return []
    eff_conc = min(clamp_vlm_concurrency(concurrency), len(box_list))
    if eff_conc <= 1:
        return [(b, *vlm_verify_patch(img_bgr, b, url, model, timeout, vlm_opts=vlm_opts)) for b in box_list]
    with ThreadPoolExecutor(max_workers=eff_conc) as ex:
        futs = [ex.submit(vlm_verify_patch, img_bgr, b, url, model, timeout, vlm_opts) for b in box_list]
        return [(b, *f.result()) for b, f in zip(box_list, futs)]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Multi-template semi-transparent watermark batch remover v3.0")
    p.add_argument("input", nargs="?", help="Input image or folder (default: ./input)")
    p.add_argument("--stamp", help="Force a single template image (default: sweep ./stamps)")
    p.add_argument("--stamps-dir", help="Templates directory (default: ./stamps)")
    p.add_argument("-o", "--output", help="Output folder or single-file path (default: ./output)")
    p.add_argument("--debug-dir", help="Debug visualization directory (default: ./debug)")
    p.add_argument("-t", "--texts", help='Optional comma-separated text fallback, e.g. "SampleA,SampleB"')
    p.add_argument("--font", help="Custom font path for text fallback")
    p.add_argument("--font-index", type=int, default=0)
    p.add_argument("--angle", type=float, default=25.0, help="Estimated angle for text fallback (default: 25 deg)")
    p.add_argument("--angle-range", type=float, default=8.0, help="Angle search half-width for text fallback (default: +/-8 deg)")
    p.add_argument("--stamp-angle-search", type=float, default=16.0, help="Angle search half-width for stamps (default: +/-16 deg)")
    p.add_argument("--min-scale", type=float, default=0.35, help="Minimum template scale (default: 0.35)")
    p.add_argument("--max-scale", type=float, default=2.50, help="Maximum template scale (default: 2.50)")
    p.add_argument("--min-size", type=int, default=16, help="Minimum font size for text fallback")
    p.add_argument("--max-size", type=int, default=42, help="Maximum font size for text fallback")
    p.add_argument("--thresh", type=float, default=0.45, help="NCC threshold for normal hits (default: 0.45)")
    p.add_argument("--edge-thresh", type=float, default=0.40, help="Masked NCC threshold for clipped edges (default: 0.40)")
    p.add_argument("--multi-stamp", action="store_true", help="Remove multiple different templates from the same image")
    p.add_argument("--no-grid", action="store_true", help="Disable regular lattice extrapolation")
    p.add_argument("--no-edge-scan", action="store_true", help="Disable masked NCC edge scanning")
    p.add_argument("--mask-thr", type=float, default=0.13, help="Inpainting mask threshold (default: 0.13)")
    p.add_argument("--dilate", type=int, default=2, help="Inpainting mask dilation iterations (default: 2)")
    p.add_argument("--close-k", type=int, default=-1, help="Mask close kernel (-1=auto: sparse/thin=3, dense block=15; 0=off)")
    p.add_argument("--alpha", type=float, default=None, help="Manual alpha override in auto mode")
    p.add_argument("--mode", choices=["inpaint", "auto"], default="inpaint",
                   help="inpaint=stroke inpainting (default, best with lama); auto=try verified alpha unblending first")
    p.add_argument("--cleanup", choices=["lama", "telea", "none"], default="lama", help="Inpainting backend (default: lama)")
    p.add_argument("--lama-device", default="auto", help="LaMa compute device: auto / cuda / cuda:0 / mps / cpu (default: auto)")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing files in output/")
    p.add_argument("--copy-unmatched", action="store_true", help="Copy unmatched input images verbatim to output/")
    p.add_argument("--vlm-url", help="Optional OpenAI-compatible VLM endpoint URL (e.g. http://127.0.0.1:8080/v1/chat/completions)")
    p.add_argument("--vlm-model", default="basalt-model", help="VLM model name (default: basalt-model)")
    p.add_argument("--vlm-max-side", type=int, default=1600, help="Full-image max side for VLM (default: 1600; 0=original resolution)")
    p.add_argument("--vlm-img-format", choices=["jpg", "png"], default="jpg", help="Image encoding for VLM (jpg or lossless png; default: jpg)")
    p.add_argument("--vlm-jpeg-quality", type=int, default=90, help="JPEG quality for VLM (default: 90)")
    p.add_argument("--vlm-pad", type=int, default=12, help="VLM box padding in pixels (default: 12)")
    p.add_argument("--vlm-timeout", type=float, default=60.0, help="Per-request VLM timeout in seconds (default: 60)")
    p.add_argument("--vlm-concurrency", type=int, default=1, help="Max concurrent VLM requests (default: 1, range: 1-32)")
    p.add_argument("--vlm-max-tokens", type=int, default=1024, help="VLM max output tokens (default: 1024)")
    p.add_argument("--vlm-temperature", type=float, default=0.0, help="VLM sampling temperature (default: 0.0)")
    p.add_argument("--vlm-think-mode", choices=["auto", "off", "on"], default="auto", help="Thinking toggle: auto / off / on")
    p.add_argument("--vlm-think-budget", type=int, default=-1, help="Thinking token budget (-1=omit, 0=disable, >0=cap)")
    p.add_argument("--vlm-extra-json", default="", help='Extra JSON object merged into VLM payload (e.g. \'{"top_p":0.9}\')')
    p.add_argument("--vlm-save-stamps", action="store_true", help="Auto-save clean uniform-bg VLM hits to stamps/ (deduped & hot-loaded)")
    p.add_argument("--vlm-verify", action="store_true", help="Verify repaired patches with VLM; retry once and log persistent issues to debug/_review.txt")
    p.add_argument("--debug", action="store_true", help="Write annotated debug images and extracted stamps to debug/")
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    base_dir = Path.cwd()

    in_path = Path(clean_path_str(args.input)) if args.input else (base_dir / "input")
    out_arg = Path(clean_path_str(args.output)) if args.output else (base_dir / "output")
    stamps_dir = Path(clean_path_str(args.stamps_dir)) if args.stamps_dir else (base_dir / "stamps")
    debug_dir = Path(clean_path_str(args.debug_dir)) if args.debug_dir else (base_dir / "debug")

    # Initialize working directories on first zero-arg run
    if not args.input and not in_path.exists():
        in_path.mkdir(parents=True, exist_ok=True)
        stamps_dir.mkdir(parents=True, exist_ok=True)
        out_arg.mkdir(parents=True, exist_ok=True)
        print(f"[Init] Created directories: {in_path.name}/, {stamps_dir.name}/, {out_arg.name}/")
        print("Place source images in input/, watermark templates in stamps/, then re-run.")
        return 0

    if not in_path.exists():
        print(f"[Error] Input path not found: {in_path}")
        return 1

    stamps = collect_stamps(args, base_dir)
    fallback_texts = parse_texts_arg(args.texts)
    font_info = (args.font, args.font_index) if args.font else find_default_font()

    if not stamps and not fallback_texts:
        stamps_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Error] No templates found in {stamps_dir} and no -t/--texts provided.")
        print('Add a clean dark-background sample to stamps/, or pass -t "TextA,TextB".')
        return 1

    single_file_out = in_path.is_file() and out_arg.suffix.lower() in IMAGE_EXTS
    out_dir = out_arg.parent if single_file_out else out_arg
    exclude_dirs = [stamps_dir, debug_dir]
    if not in_path.is_file() and out_dir.resolve() != in_path.resolve():
        exclude_dirs.append(out_dir)

    images = collect_images(in_path, exclude_dirs)
    if not images:
        print(f"[Info] No images found in {in_path}.")
        return 0

    # Save extracted template previews under debug/_stamps/ when --debug is enabled
    if args.debug and stamps:
        st_dbg_dir = debug_dir / "_stamps"
        for st in stamps:
            imwrite_unicode(st_dbg_dir / f"{st.name}_extracted.png", np.clip(st.mask * 255.0, 0, 255).astype(np.uint8))

    same_dir_mode = (not in_path.is_file()) and (out_dir.resolve() == in_path.resolve())
    lama_box: List[object] = [None]
    lama_lock = threading.Lock()
    stamps_lock = threading.Lock()
    stats_lock = threading.Lock()
    skipped_cnt = 0
    vlm_fallback_cnt = 0
    vlm_retry_cnt = 0
    review_records: List[str] = []
    matched_stats: Dict[str, int] = {}
    unmatched_records: List[Tuple[str, str]] = []
    stamp_hint_names = [st.name for st in stamps]
    vlm_concurrency = clamp_vlm_concurrency(args.vlm_concurrency)
    vlm_opts = {
        "max_tokens": args.vlm_max_tokens,
        "temperature": args.vlm_temperature,
        "think_mode": args.vlm_think_mode,
        "think_budget": args.vlm_think_budget,
        "extra_json": args.vlm_extra_json,
        "img_format": args.vlm_img_format,
        "img_quality": args.vlm_jpeg_quality,
    }
    if args.vlm_url:
        print(
            f"[VLM] Enabled: {args.vlm_model} @ {args.vlm_url} "
            f"(verify={'ON' if args.vlm_verify else 'OFF'}, concurrency={vlm_concurrency})"
        )

    print(f"\nStarting batch: {len(images)} images | stamps={len(stamps)} | out={out_arg} | {args.mode}/{args.cleanup}\n")

    pending_items: List[Tuple[int, Path, Path, Path, str, Path]] = []
    for idx, img_path in enumerate(images, 1):
        if single_file_out:
            out_path = out_arg
            copy_path = out_arg
            rel_key = img_path.name
            dbg_path = debug_dir / f"{img_path.stem}_debug.png"
        else:
            rel = img_path.name if in_path.is_file() else img_path.relative_to(in_path)
            rel_path = Path(rel)
            stem_out = f"{rel_path.stem}_clean.png" if same_dir_mode else f"{rel_path.stem}.png"
            out_path = out_dir / rel_path.parent / stem_out
            copy_path = out_dir / rel_path
            rel_key = str(rel_path)
            dbg_path = debug_dir / rel_path.parent / f"{rel_path.stem}_debug.png"

        already_done = out_path.exists() or (
            args.copy_unmatched and not same_dir_mode and not single_file_out and copy_path.exists()
        )
        if already_done and not args.overwrite:
            print(f"[{idx}/{len(images)}] [Skip] {rel_key} (exists in output; pass --overwrite to reprocess)")
            skipped_cnt += 1
            continue
        pending_items.append((idx, img_path, out_path, copy_path, rel_key, dbg_path))

    use_pool = bool(args.vlm_url and vlm_concurrency > 1 and len(pending_items) > 1)
    verify_conc = 1 if use_pool else vlm_concurrency

    def _process_one(item: Tuple[int, Path, Path, Path, str, Path]) -> None:
        nonlocal skipped_cnt, vlm_fallback_cnt, vlm_retry_cnt, stamp_hint_names
        idx, img_path, out_path, copy_path, rel_key, dbg_path = item
        img = imread_unicode(img_path)
        if img is None:
            print(f"[{idx}/{len(images)}] [Skip] Unable to read: {rel_key}")
            with stats_lock:
                skipped_cnt += 1
            return

        H, W = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hp_cache: Dict[float, np.ndarray] = {}

        with stamps_lock:
            stamps_snap = list(stamps)
            hints_snap = list(stamp_hint_names)

        selected, best_overall = select_candidates_for_image(
            gray, stamps_snap, fallback_texts, font_info, args, hp_cache
        )

        if not selected:
            diag = "no candidate"
            if best_overall is not None:
                b_sc, b_val, b_ang, b_loc, b_wh = best_overall.best_info
                diag = f"best={best_overall.label} NCC={b_sc:.3f} scale/fs={b_val:.2f} da={b_ang:+.1f}°"

            # When OpenCV misses, optionally detect overlaid text via VLM
            if args.vlm_url:
                cand_box = None
                if best_overall is not None and best_overall.best_info[0] > 0.18 and best_overall.best_info[4][0] > 0:
                    bl, bw = best_overall.best_info[3], best_overall.best_info[4]
                    cand_box = (bl[0], bl[1], bl[0] + bw[0], bl[1] + bw[1])
                vlm_items = vlm_detect_watermarks_labeled(
                    img, args.vlm_url, args.vlm_model,
                    max_side=args.vlm_max_side, timeout=args.vlm_timeout,
                    hint_names=hints_snap, candidate_box=cand_box, vlm_opts=vlm_opts,
                )
                vlm_boxes = [b for b, _ in vlm_items]
                if vlm_boxes:
                    if args.vlm_save_stamps:
                        with stamps_lock:
                            new_sts = try_save_vlm_stamps(img, vlm_items, stamps_dir, stamps)
                            if new_sts:
                                stamp_hint_names = [st.name for st in stamps]
                    vlm_mask = np.zeros(gray.shape, dtype=np.uint8)
                    vis_v = img.copy()
                    padded_boxes: List[Tuple[int, int, int, int]] = []
                    for bx1, by1, bx2, by2 in vlm_boxes:
                        px1 = max(0, bx1 - args.vlm_pad)
                        py1 = max(0, by1 - args.vlm_pad)
                        px2 = min(W, bx2 + args.vlm_pad)
                        py2 = min(H, by2 + args.vlm_pad)
                        sm = build_vlm_stroke_mask(img, (bx1, by1, bx2, by2), pad=args.vlm_pad, dilate_px=3)
                        vlm_mask = cv2.bitwise_or(vlm_mask, sm)
                        padded_boxes.append((px1, py1, px2, py2))
                        if args.debug:
                            cv2.rectangle(vis_v, (px1, py1), (px2, py2), (0, 165, 255), 2)
                            cv2.putText(vis_v, "VLM", (max(2, px1), max(14, py1 - 4)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 165, 255), 1, cv2.LINE_AA)
                    with lama_lock:
                        out_u8 = inpaint_region(img.copy(), vlm_mask, args.cleanup, lama_box, lama_device=args.lama_device)
                    flagged = False
                    if args.vlm_verify:
                        checks = vlm_verify_boxes(
                            out_u8, padded_boxes, args.vlm_url, args.vlm_model,
                            args.vlm_timeout, vlm_opts=vlm_opts, concurrency=verify_conc,
                        )
                        bad_items = [(pb, res_boxes) for pb, is_clean, res_boxes in checks if not is_clean]
                        if bad_items:
                            rmask = build_vlm_retry_mask(out_u8, bad_items, pad=12, dilate_px=5)
                            with lama_lock:
                                out_u8 = inpaint_region(out_u8, rmask, args.cleanup, lama_box, lama_device=args.lama_device)
                            with stats_lock:
                                vlm_retry_cnt += len(bad_items)
                            rechecks = vlm_verify_boxes(
                                out_u8, [pb for pb, _ in bad_items], args.vlm_url, args.vlm_model,
                                args.vlm_timeout, vlm_opts=vlm_opts, concurrency=verify_conc,
                            )
                            if any(not ok for _, ok, _ in rechecks):
                                flagged = True
                    imwrite_unicode(out_path, out_u8)
                    if args.debug:
                        imwrite_unicode(dbg_path, vis_v)
                    with stats_lock:
                        vlm_fallback_cnt += 1
                        matched_stats["VLM"] = matched_stats.get("VLM", 0) + 1
                        if flagged:
                            review_records.append(rel_key)
                    note = " [review]" if flagged else ""
                    print(f"[{idx}/{len(images)}] [VLM] {rel_key} | boxes={len(padded_boxes)}{note} | ({diag}) -> {out_path}")
                    _free_mem_if_needed(hp_cache, img.shape)
                    return

            if best_overall is not None and args.debug and b_sc > 0 and b_wh[0] > 0:
                vis_u = img.copy()
                cv2.rectangle(vis_u, b_loc, (b_loc[0] + b_wh[0], b_loc[1] + b_wh[1]), (0, 255, 255), 2)
                cv2.putText(vis_u, f"best {best_overall.label} {b_sc:.2f}",
                            (max(2, b_loc[0]), max(14, b_loc[1] - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
                imwrite_unicode(dbg_path, vis_u)
            if args.copy_unmatched and not same_dir_mode and not single_file_out:
                copy_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(img_path, copy_path)
                print(f"[{idx}/{len(images)}] [Unmatched-copied] {rel_key} | {diag} -> {copy_path}")
            else:
                print(f"[{idx}/{len(images)}] [Unmatched] {rel_key} | {diag}")
            with stats_lock:
                unmatched_records.append((rel_key, diag))
            return

        # Complete lattice & clipped-edge hits per matched template, then deduplicate by center
        all_hits: List[Tuple[str, Hit]] = []
        used_labels: List[str] = []
        grid_total, edge_total = 0, 0
        for cand in selected:
            used_labels.append(cand.label)
            with stats_lock:
                matched_stats[cand.label] = matched_stats.get(cand.label, 0) + 1
            if cand.stamp_obj is not None:
                # Cache best scale/angle to speed up subsequent images of the same series
                with stamps_lock:
                    cand.stamp_obj.hint_scale = cand.best_info[1]
                    cand.stamp_obj.hint_angle = cand.best_info[2]

            extra_hits, gc, ec = complete_grid_and_edge_hits(
                gray,
                cand.hits,
                args.edge_thresh,
                use_grid=not args.no_grid,
                use_edge_scan=not args.no_edge_scan,
                hp_cache=hp_cache,
                stamp_obj=cand.stamp_obj,
            )
            grid_total += gc
            edge_total += ec
            for h in cand.hits + extra_hits:
                all_hits.append((cand.label, h))

        # Deduplicate overlapping boxes when merging multiple templates
        if len(selected) > 1:
            all_hits.sort(key=lambda t: t[1][0], reverse=True)
            deduped: List[Tuple[str, Hit]] = []
            for lbl, h in all_hits:
                _, x, y, tpl, _, _, _ = h
                cx, cy = x + tpl.shape[1] / 2.0, y + tpl.shape[0] / 2.0
                min_d = 0.50 * max(tpl.shape[1], tpl.shape[0])
                if all(np.hypot(cx - (kh[1] + kh[3].shape[1] / 2.0), cy - (kh[2] + kh[3].shape[0] / 2.0)) >= min_d
                       for _, kh in deduped):
                    deduped.append((lbl, h))
            all_hits = deduped

        out = img.copy().astype(np.float32)
        repair_mask = np.zeros(gray.shape, dtype=np.uint8)
        vis = img.copy()
        ok_cnt, inp_cnt = 0, 0

        stamp_map = {st.name: st for st in stamps_snap}
        for lbl_name, (sc, x, y, tpl, _, _, src_tag) in all_hits:
            th, tw = tpl.shape
            # Auto close kernel: dense solid corner logos use 15x15 convex hull to fill letter gaps and avoid LaMa speckles
            st_meta = stamp_map.get(lbl_name)
            eff_close_k = args.close_k
            eff_dilate = args.dilate
            if eff_close_k < 0:
                if st_meta is not None and st_meta.core_bbox is None and st_meta.fill_ratio >= 0.14:
                    eff_close_k = 15
                    eff_dilate = max(eff_dilate, 4)
                else:
                    eff_close_k = 3
            roi_pad = max(4, eff_dilate + 4) if eff_close_k >= 9 else 4

            rx1, ry1 = max(0, x - roi_pad), max(0, y - roi_pad)
            rx2, ry2 = min(W, x + tw + roi_pad), min(H, y + th + roi_pad)
            if rx2 <= rx1 or ry2 <= ry1:
                continue

            if args.mode == "inpaint":
                accepted, rest = False, None
                _, _, sm, a_used = refine_and_unblend_patch(
                    img, x, y, tpl, args.alpha, build_mask_only=True,
                    mask_thr=args.mask_thr, dilate_iter=eff_dilate, close_k=eff_close_k, roi_pad=roi_pad,
                )
            else:
                accepted, rest, sm, a_used = refine_and_unblend_patch(
                    img, x, y, tpl, args.alpha,
                    mask_thr=args.mask_thr, dilate_iter=eff_dilate, close_k=eff_close_k, roi_pad=roi_pad,
                )

            if accepted and rest is not None:
                out[ry1:ry2, rx1:rx2] = rest
                clipped = (img[ry1:ry2, rx1:rx2].max(axis=2) >= 248) & (sm > 0)
                repair_mask[ry1:ry2, rx1:rx2] = cv2.bitwise_or(
                    repair_mask[ry1:ry2, rx1:rx2], clipped.astype(np.uint8) * 255
                )
                ok_cnt += 1
                color = (0, 220, 0)
                tag_txt = f"{src_tag}:ok {a_used:.2f}"
            else:
                repair_mask[ry1:ry2, rx1:rx2] = cv2.bitwise_or(repair_mask[ry1:ry2, rx1:rx2], sm)
                inp_cnt += 1
                if src_tag == "grid":
                    color = (255, 200, 0)
                elif src_tag == "edge":
                    color = (255, 0, 255)
                else:
                    color = (0, 0, 255)
                tag_txt = f"{src_tag} {sc:.2f}"

            if args.debug:
                cv2.rectangle(vis, (x, y), (x + tw, y + th), color, 2)
                lx = max(2, min(W - 88, x))
                ly = max(14, min(H - 6, y - 4))
                cv2.putText(vis, tag_txt, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1, cv2.LINE_AA)

        out_u8 = np.clip(out, 0, 255).astype(np.uint8)
        if int(np.count_nonzero(repair_mask)) > 0:
            with lama_lock:
                out_u8 = inpaint_region(out_u8, repair_mask, args.cleanup, lama_box, lama_device=args.lama_device)

        flagged = False
        if args.vlm_url and args.vlm_verify and all_hits:
            hboxes = [
                (max(0, hx), max(0, hy), min(W, hx + htpl.shape[1]), min(H, hy + htpl.shape[0]))
                for _, (_, hx, hy, htpl, _, _, _) in all_hits[:6]
            ]
            checks = vlm_verify_boxes(
                out_u8, hboxes, args.vlm_url, args.vlm_model,
                args.vlm_timeout, vlm_opts=vlm_opts, concurrency=verify_conc,
            )
            bad_items = [(hb, res_boxes) for hb, is_clean, res_boxes in checks if not is_clean]
            if bad_items:
                rmask = np.zeros(gray.shape, dtype=np.uint8)
                for _, res_boxes in bad_items:
                    for rx1, ry1, rx2, ry2 in res_boxes:
                        cv2.rectangle(rmask, (max(0, rx1 - 12), max(0, ry1 - 12)), (min(W, rx2 + 12), min(H, ry2 + 12)), 255, -1)
                with lama_lock:
                    out_u8 = inpaint_region(out_u8, rmask, args.cleanup, lama_box, lama_device=args.lama_device)
                with stats_lock:
                    vlm_retry_cnt += len(bad_items)
                rechecks = vlm_verify_boxes(
                    out_u8, [hb for hb, _ in bad_items], args.vlm_url, args.vlm_model,
                    args.vlm_timeout, vlm_opts=vlm_opts, concurrency=verify_conc,
                )
                if any(not ok for _, ok, _ in rechecks):
                    flagged = True
            if flagged:
                with stats_lock:
                    review_records.append(rel_key)

        imwrite_unicode(out_path, out_u8)
        if args.debug:
            imwrite_unicode(dbg_path, vis)

        lbl_str = "+".join(used_labels)
        note = " [review]" if flagged else ""
        print(
            f"[{idx}/{len(images)}] [Done] {rel_key} | stamps={lbl_str} | "
            f"hits={len(all_hits)} (grid+{grid_total}, edge+{edge_total}) | "
            f"unblend={ok_cnt}, inpaint={inp_cnt}{note} -> {out_path}"
        )

    if use_pool:
        with ThreadPoolExecutor(max_workers=vlm_concurrency) as ex:
            it = iter(pending_items)
            in_flight = set()
            while True:
                while len(in_flight) < vlm_concurrency:
                    try:
                        in_flight.add(ex.submit(_process_one, next(it)))
                    except StopIteration:
                        break
                if not in_flight:
                    break
                done_set, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                for f in done_set:
                    f.result()
    else:
        for item in pending_items:
            _process_one(item)

    # Write unmatched and review lists under debug/ so output/ keeps only images
    if not single_file_out:
        unmatched_log = debug_dir / "_unmatched.txt"
        if unmatched_records:
            debug_dir.mkdir(parents=True, exist_ok=True)
            with open(unmatched_log, "w", encoding="utf-8") as f:
                for name, diag in unmatched_records:
                    f.write(f"{name}\t{diag}\n")
        elif unmatched_log.exists():
            unmatched_log.unlink()
        review_log = debug_dir / "_review.txt"
        if review_records:
            debug_dir.mkdir(parents=True, exist_ok=True)
            with open(review_log, "w", encoding="utf-8") as f:
                for name in review_records:
                    f.write(f"{name}\n")
        elif review_log.exists():
            review_log.unlink()

    print("\n=== Batch Summary ===")
    print(f"Total: {len(images)} | Skipped: {skipped_cnt} | Success: {sum(matched_stats.values()) if not args.multi_stamp else len(images) - skipped_cnt - len(unmatched_records)} | Unmatched: {len(unmatched_records)}")
    if args.vlm_url:
        print(f"VLM stats: fallback={vlm_fallback_cnt} | verify_retries={vlm_retry_cnt} | review={len(review_records)}")
    if matched_stats:
        print("Template hits: " + ", ".join(f"{k}={v}" for k, v in sorted(matched_stats.items(), key=lambda t: -t[1])))
    if unmatched_records and not single_file_out:
        print(f"Unmatched list saved to: {debug_dir / '_unmatched.txt'}")
    if review_records and not single_file_out:
        print(f"Review list saved to: {debug_dir / '_review.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
