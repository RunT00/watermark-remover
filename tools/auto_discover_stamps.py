#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VLM-driven automatic watermark template discovery (auto_discover_stamps.py v1.0)

How it works (zero-shot cold start without manual cropping):
  1. Sampling: uniformly sample N images from input/ (or --unmatched-file debug/_unmatched.txt),
     probe tight corner crops (+ optional edge midpoints and center) using a local OpenAI-compatible
     VLM (e.g. Basalt) returning {"found", "text", "style", "boxes"}.
  2. Multi-line merging & background scoring: merge adjacent per-line boxes into full watermark
     boxes with padding, and compute outer-border variance and foreground contrast.
  3. Dual-gate clustering: group by normalized VLM text first, then split/verify via
     merge_stamps.align_to_ref plus overlap correlation so visually distinct variants never mix.
  4. Promotion & dedup: promote only clusters appearing in >= min_images (default: 2) distinct
     images (single-image captions/prints are dropped) and deduplicate against existing stamps/.
  5. Smart RGBA extraction: use a clean linear ramp on uniform high-contrast backgrounds, or fall
     back to multi-image median fusion to suppress random background clutter.
  6. Optional --auto-run: launch remove_watermark_batch.py immediately after saving new templates.

Dependencies: pip install opencv-python numpy pillow (VLM requests use stdlib urllib only)

Examples:
  # Sample 24 images and save discovered templates to stamps/
  python auto_discover_stamps.py

  # Mine new watermark variants from an unmatched list
  python auto_discover_stamps.py --unmatched-file ./debug/_unmatched.txt --sample 30

  # Specify custom VLM endpoint/model and keep raw crops in debug/_auto_discover/
  python auto_discover_stamps.py --vlm-url http://127.0.0.1:8080/v1/chat/completions --vlm-model basalt-model --save-crops
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Collection, Dict, List, Optional, Tuple

import cv2
import numpy as np

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import merge_stamps as ms
import remove_watermark_batch as rwb


@dataclass
class DiscoveredCrop:
    img_path: Path
    box: Tuple[int, int, int, int]
    crop_bgr: np.ndarray
    text: str
    slug: str
    style: str
    dn: np.ndarray
    bg_std: float
    bg_med: float
    contrast: float
    quality: float


@dataclass
class CropCluster:
    slug: str
    style: str
    ref: DiscoveredCrop
    members: List[Tuple[DiscoveredCrop, float, np.ndarray, np.ndarray]] = field(default_factory=list)
    texts: List[str] = field(default_factory=list)

    @property
    def unique_images(self) -> int:
        return len({m[0].img_path.resolve() for m in self.members})


def normalize_slug(text: str) -> str:
    s = (text or "").strip().lower()
    if not s:
        return "wm"
    # Keep ASCII letters, digits, underscores (dots converted), and CJK chars to distinguish domain variants
    s = re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "_", s).strip("_")
    return s[:28] if s else "wm"


def merge_nearby_boxes(
    boxes: List[Tuple[int, int, int, int]],
    img_w: int,
    img_h: int,
    gap_ratio: float = 0.45,
) -> List[Tuple[int, int, int, int]]:
    """Merge adjacent per-line VLM boxes (e.g. title / subtitle / domain rows) into a single watermark box."""
    if len(boxes) <= 1:
        return boxes
    rects = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        out: List[List[int]] = []
        used = [False] * len(rects)
        for i in range(len(rects)):
            if used[i]:
                continue
            cur = rects[i][:]
            used[i] = True
            merged_any = True
            while merged_any:
                merged_any = False
                cw, ch = cur[2] - cur[0], cur[3] - cur[1]
                for j in range(len(rects)):
                    if used[j]:
                        continue
                    r = rects[j]
                    rw, rh = r[2] - r[0], r[3] - r[1]
                    pad_x = max(16.0, gap_ratio * max(cw, rw))
                    pad_y = max(16.0, gap_ratio * max(ch, rh))
                    if not (r[2] < cur[0] - pad_x or r[0] > cur[2] + pad_x or r[3] < cur[1] - pad_y or r[1] > cur[3] + pad_y):
                        cur[0] = min(cur[0], r[0])
                        cur[1] = min(cur[1], r[1])
                        cur[2] = max(cur[2], r[2])
                        cur[3] = max(cur[3], r[3])
                        cw, ch = cur[2] - cur[0], cur[3] - cur[1]
                        used[j] = True
                        merged_any = True
                        changed = True
            out.append(cur)
        rects = out
    return [(max(0, r[0]), max(0, r[1]), min(img_w, r[2]), min(img_h, r[3])) for r in rects]


def score_crop_bg(crop_bgr: np.ndarray) -> Tuple[float, float, float, float]:
    """Score outer-border background flatness and foreground contrast: (bg_std, bg_med, contrast, quality)."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    bm = np.zeros((h, w), dtype=bool)
    by = max(2, int(round(h * 0.12)))
    bx = max(2, int(round(w * 0.12)))
    bm[:by, :] = True
    bm[-by:, :] = True
    bm[:, :bx] = True
    bm[:, -bx:] = True
    bvals = gray[bm]
    bg_med = float(np.median(bvals))
    bg_std = float(np.std(bvals))
    p99 = float(np.percentile(gray, 99.0))
    contrast = max(0.0, p99 - bg_med)
    # Prefer dark, high-contrast crops with a uniform outer border (no edges, borders, or patterns)
    dark_bonus = max(0.0, (140.0 - bg_med) * 0.35)
    quality = contrast + dark_bonus - bg_std * 1.6
    return bg_std, bg_med, contrast, quality


def extract_clean_white_ramp(crop_bgr: np.ndarray) -> np.ndarray:
    """Extract a crisp transparent template from high-contrast white text on a uniform dark background."""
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
    lo = min(hi - 18.0, bg_med + max(28.0, bg_std * 2.8))
    lo = max(bg_med + 12.0, lo)
    alpha = np.clip((gray - lo) / max(hi - lo, 12.0), 0.0, 1.0)
    return ms.to_clean_rgba(alpha, thr=0.14, min_area=4, pad=2)


def extract_fg_for_align(crop_bgr: np.ndarray) -> Optional[np.ndarray]:
    try:
        return ms.extract_norm_fg(crop_bgr, k_min=19)
    except Exception:
        return None


def sample_images(in_dir: Path, unmatched_file: Optional[Path], max_sample: int) -> List[Path]:
    paths: List[Path] = []
    if unmatched_file is not None and unmatched_file.exists():
        for line in unmatched_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            rel = line.split("\t", 1)[0].strip()
            p = in_dir / rel
            if p.is_file() and p.suffix.lower() in rwb.IMAGE_EXTS:
                paths.append(p)
    else:
        paths = rwb.collect_images(in_dir, [in_dir / "stamps", in_dir / "output", in_dir / "debug"])

    if not paths:
        return []
    if max_sample > 0 and len(paths) > max_sample:
        idxs = np.linspace(0, len(paths) - 1, max_sample, dtype=int)
        return [paths[int(i)] for i in sorted(set(idxs))]
    return paths


def scan_image_with_vlm(
    img_bgr: np.ndarray,
    img_path: Path,
    url: str,
    model: str,
    timeout: float,
    scan_edges: bool = True,
    scan_center: bool = False,
    vlm_opts: Optional[Dict[str, object]] = None,
) -> List[DiscoveredCrop]:
    """Scan a single image using tight local crops (higher recall on small/faint corner logos than full-image resize)."""
    H, W = img_bgr.shape[:2]
    cw = min(max(240, min(W, H) // 4), 420, W)
    ch = min(max(220, min(W, H) // 4), 420, H)

    def clamp_box(x1: int, y1: int, x2: int, y2: int) -> Tuple[int, int, int, int]:
        return max(0, x1), max(0, y1), min(W, x2), min(H, y2)

    tiles: List[Tuple[int, int, int, int]] = [
        (0, 0, cw, ch),
        (W - cw, 0, W, ch),
        (0, H - ch, cw, H),
        (W - cw, H - ch, W, H),
    ]
    edge_tiles: List[Tuple[int, int, int, int]] = [
        (W // 2 - cw // 2, 0, W // 2 + cw // 2, ch),
        (W // 2 - cw // 2, H - ch, W // 2 + cw // 2, H),
        (0, H // 2 - ch // 2, cw, H // 2 + ch // 2),
        (W - cw, H // 2 - ch // 2, W, H // 2 + ch // 2),
    ]
    center_tiles: List[Tuple[int, int, int, int]] = [
        (W // 2 - cw // 2, H // 2 - ch // 2, W // 2 + cw // 2, H // 2 + ch // 2),
    ]

    prompt = (
        "Inspect this zoomed photo crop for ANY added watermark text, domain URL, or repeated logo. "
        "Ignore real scene objects, speech bubbles, clothing prints, and UI buttons. "
        'Reply ONLY JSON: {"found": true/false, "text": "short watermark text or empty", '
        '"style": "corner_logo"|"tiled_semi"|"none", "boxes": [[x1, y1, x2, y2]]} '
        "using integer normalized 0-1000 coordinates within this crop."
    )

    found_crops: List[DiscoveredCrop] = []

    def probe_tile(tile: Tuple[int, int, int, int]) -> bool:
        tx1, ty1, tx2, ty2 = clamp_box(*tile)
        sub = img_bgr[ty1:ty2, tx1:tx2]
        sh, sw = sub.shape[:2]
        if sh < 48 or sw < 48:
            return False
        obj = rwb.vlm_chat_json(url, model, prompt, sub, max_side=768, timeout=timeout, vlm_opts=vlm_opts)
        if not obj or not obj.get("found"):
            return False
        local_boxes = rwb._parse_norm_boxes(obj.get("boxes"), sw, sh, max_area_ratio=0.88)
        if not local_boxes:
            return False
        merged = merge_nearby_boxes(local_boxes, sw, sh, gap_ratio=0.45)
        raw_text = str(obj.get("text", "") or "").strip()
        style = str(obj.get("style", "corner_logo") or "corner_logo").strip()
        # Auto-expand when a detected box touches an inner crop edge (clipped banner or wide logo)
        global_init = [(tx1 + b[0], ty1 + b[1], tx1 + b[2], ty1 + b[3]) for b in merged]
        expanded_g = rwb._vlm_expand_if_touching(
            img_bgr, (tx1, ty1, tx2, ty2), global_init, url, model, timeout, max_rounds=2, vlm_opts=vlm_opts
        )
        if expanded_g:
            final_boxes = merge_nearby_boxes(expanded_g, W, H, gap_ratio=0.45)
        else:
            final_boxes = global_init
        slug = normalize_slug(raw_text)

        got = False
        for gx1, gy1, gx2, gy2 in final_boxes:
            bw, bh = gx2 - gx1, gy2 - gy1
            if bw < 28 or bh < 18:
                continue
            pad = max(14, int(round(min(bw, bh) * 0.16)))
            px1, py1 = max(0, gx1 - pad), max(0, gy1 - pad)
            px2, py2 = min(W, gx2 + pad), min(H, gy2 + pad)
            crop = img_bgr[py1:py2, px1:px2]
            dn = extract_fg_for_align(crop)
            if dn is None:
                continue
            bg_std, bg_med, contrast, quality = score_crop_bg(crop)
            found_crops.append(DiscoveredCrop(
                img_path=img_path,
                box=(px1, py1, px2, py2),
                crop_bgr=crop,
                text=raw_text,
                slug=slug,
                style=style,
                dn=dn,
                bg_std=bg_std,
                bg_med=bg_med,
                contrast=contrast,
                quality=quality,
            ))
            got = True
        return got

    for t in tiles:
        if probe_tile(t):
            # Stop after the first corner hit to save redundant VLM calls
            return found_crops

    if scan_edges:
        for t in edge_tiles:
            if probe_tile(t):
                return found_crops

    if scan_center:
        for t in center_tiles:
            if probe_tile(t):
                return found_crops

    return found_crops


def cluster_crops(crops: List[DiscoveredCrop], min_align_cc: float = 0.62) -> List[CropCluster]:
    """Dual-gate clustering: prefer matching text, backed by real geometric correlation from align_to_ref."""
    # Sort by quality so the cleanest high-contrast uniform crop serves as each cluster reference
    ordered = sorted(crops, key=lambda c: c.quality, reverse=True)
    clusters: List[CropCluster] = []

    for c in ordered:
        best_cl: Optional[CropCluster] = None
        best_res: Optional[Tuple[float, np.ndarray, np.ndarray]] = None
        for cl in clusters:
            ref = cl.ref
            cb = ms.find_core_bbox(ref.dn)
            try:
                cc, w_img, w_m, _ = ms.align_to_ref(ref.dn, c.dn, cb, angle_range=10.0, min_scale=0.55, max_scale=1.85)
            except Exception:
                continue
            # Allow slightly looser cc for matching text; require higher visual similarity when text differs
            need_cc = min_align_cc if (c.slug == cl.slug or c.slug == "wm" or cl.slug == "wm") else max(min_align_cc + 0.14, 0.78)
            # Re-check overlap correlation to guard against flat-patch false 1.0 scores from align_to_ref
            ov_mask = w_m > 0.5
            if int(ov_mask.sum()) < 200:
                continue
            rv, wv = ref.dn[ov_mask], w_img[ov_mask]
            if float(np.std(rv)) < 1e-3 or float(np.std(wv)) < 1e-3:
                continue
            real_cc = float(np.corrcoef(rv, wv)[0, 1])
            if not np.isfinite(real_cc):
                continue
            cc_eff = min(float(cc), real_cc)
            if cc_eff >= need_cc and (best_res is None or cc_eff > best_res[0]):
                best_cl = cl
                best_res = (cc_eff, w_img, w_m)

        if best_cl is not None and best_res is not None:
            cc, w_img, w_m = best_res
            best_cl.members.append((c, cc, w_img, w_m))
            if c.text:
                best_cl.texts.append(c.text)
            if best_cl.slug == "wm" and c.slug != "wm":
                best_cl.slug = c.slug
        else:
            cl = CropCluster(
                slug=c.slug,
                style=c.style,
                ref=c,
                members=[(c, 1.0, c.dn, np.ones_like(c.dn))],
                texts=[c.text] if c.text else [],
            )
            clusters.append(cl)

    clusters.sort(key=lambda cl: (cl.unique_images, len(cl.members), cl.ref.quality), reverse=True)
    return clusters


def build_stamp_from_cluster(cl: CropCluster, thr: float = 0.28) -> Tuple[np.ndarray, str]:
    """Pick the sharpest extraction strategy: clean uniform-bg linear ramp vs. multi-image median fusion."""
    # Prefer the flattest high-contrast sample for clean-ramp (avoids MORPH_OPEN gray haze around drop shadows)
    clean_cands = [
        m[0] for m in cl.members
        if m[0].contrast >= 65.0 and m[0].bg_std <= min(32.0, m[0].contrast * 0.25)
    ]
    if clean_cands:
        best_c = min(clean_cands, key=lambda c: c.bg_std - c.contrast * 0.08)
        rgba = extract_clean_white_ramp(best_c.crop_bgr)
        fill = float((rgba[:, :, 3] > 35).mean())
        if int((rgba[:, :, 3] > 35).sum()) >= 40 and fill <= 0.35:
            return rgba, "clean-ramp"

    if len(cl.members) >= 2:
        # No uniform crop available: fuse the top 8 aligned crops via pixelwise median
        top_m = sorted(cl.members, key=lambda m: (m[1], m[0].quality), reverse=True)[:8]
        arr = np.stack([m[2] for m in top_m], axis=0)
        msk = np.stack([m[3] for m in top_m], axis=0)
        cov = msk.sum(axis=0)
        req_cov = max(2, int(np.ceil(len(top_m) * 0.6)))
        with np.errstate(all="ignore"):
            med = np.nanmedian(np.where(msk > 0.5, arr, np.nan), axis=0)
        med = np.nan_to_num(med, nan=0.0)
        med = np.where(cov >= req_cov, med, 0.0)
        # Subtract low-percentile non-zero floor to suppress residual shadow haze
        nz = med[med > 0.05]
        if nz.size > 100:
            floor = float(np.percentile(nz, 22.0))
            med = np.clip((med - floor) / max(1.0 - floor, 0.2), 0.0, 1.0)
        rh, rw = med.shape
        if rh > 8 and rw > 8:
            med[:3, :] = 0.0
            med[-3:, :] = 0.0
            med[:, :3] = 0.0
            med[:, -3:] = 0.0
        rgba = ms.to_clean_rgba(med, thr=thr, min_area=4, pad=2)
        return rgba, f"median({len(top_m)})"

    rgba = extract_clean_white_ramp(cl.ref.crop_bgr)
    return rgba, "single-ramp"


def tight_crop_mask(mask: np.ndarray, thr: float = 0.08, pad: int = 2) -> np.ndarray:
    """Crop away empty transparent borders so differing VLM box padding doesn't break similarity checks."""
    if mask.ndim != 2 or mask.size == 0:
        return mask
    h, w = mask.shape
    ys, xs = np.where(mask > thr)
    if ys.size < 8:
        ys, xs = np.where(mask > 0.02)
    if ys.size < 8:
        return mask
    y1 = max(0, int(ys.min()) - pad)
    y2 = min(h, int(ys.max()) + 1 + pad)
    x1 = max(0, int(xs.min()) - pad)
    x2 = min(w, int(xs.max()) + 1 + pad)
    if (y2 - y1) < 6 or (x2 - x1) < 6:
        return mask
    return mask[y1:y2, x1:x2]


def _cap_mask_side(mask: np.ndarray, max_side: int) -> np.ndarray:
    h, w = mask.shape[:2]
    m = max(h, w)
    if max_side <= 0 or m <= max_side:
        return mask
    s = float(max_side) / float(m)
    nw = max(8, int(round(w * s)))
    nh = max(8, int(round(h * s)))
    return cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_AREA)


def full_stamp_similarity(a: np.ndarray, b: np.ndarray, fast: bool = False) -> float:
    """Full-template normalized cross-correlation after tight-cropping empty borders."""
    ac = tight_crop_mask(a.astype(np.float32, copy=False))
    bc = tight_crop_mask(b.astype(np.float32, copy=False))
    max_side = 112 if fast else 220
    ac = _cap_mask_side(ac, max_side)
    bc = _cap_mask_side(bc, max_side)
    ah, aw = ac.shape
    bh, bw = bc.shape
    if ah < 8 or aw < 8 or bh < 8 or bw < 8:
        return 0.0
    ar_a = aw / float(ah)
    ar_b = bw / float(bh)
    if max(ar_a, ar_b) / max(min(ar_a, ar_b), 1e-6) > 1.38:
        return 0.0
    sc0 = min(aw / float(bw), ah / float(bh))
    pad_half = 4 if fast else 6

    def _score_scale_angle(fs: float, ang: float) -> float:
        s = sc0 * fs
        nw, nh = max(8, int(round(bw * s))), max(8, int(round(bh * s)))
        br = cv2.resize(bc, (nw, nh), interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR)
        pw, ph = max(aw, nw) + pad_half * 2, max(ah, nh) + pad_half * 2
        ca = np.zeros((ph, pw), dtype=np.float32)
        ca[(ph - ah) // 2:(ph - ah) // 2 + ah, (pw - aw) // 2:(pw - aw) // 2 + aw] = ac
        cb = np.zeros((ph, pw), dtype=np.float32)
        cb[(ph - nh) // 2:(ph - nh) // 2 + nh, (pw - nw) // 2:(pw - nw) // 2 + nw] = br
        if float(np.std(ca)) < 1e-3 or float(np.std(cb)) < 1e-3:
            return -1.0
        ap = np.pad(ca, pad_half)
        if abs(ang) > 0.1:
            M = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), ang, 1.0)
            cbr = cv2.warpAffine(cb, M, (pw, ph), borderValue=0.0)
        else:
            cbr = cb
        if float(np.std(cbr)) < 1e-3:
            return -1.0
        res = cv2.matchTemplate(ap, cbr, cv2.TM_CCOEFF_NORMED)
        mx = float(np.max(res))
        return mx if np.isfinite(mx) else -1.0

    best = _score_scale_angle(1.0, 0.0)
    if fast and best < 0.45:
        return max(0.0, best)

    scales = (0.95, 1.0, 1.05) if fast else (0.94, 0.98, 1.0, 1.02, 1.06)
    angles = (-2.0, 0.0, 2.0) if fast else (-4.0, -2.0, 0.0, 2.0, 4.0)
    for fs in scales:
        for ang in angles:
            if fs == 1.0 and ang == 0.0:
                continue
            sc = _score_scale_angle(fs, ang)
            if sc > best:
                best = sc
    return max(0.0, best)


def cluster_similar_stamps(
    items: Sequence[Tuple[str, np.ndarray]],
    sim_thr: float = 0.68,
) -> List[Dict[str, object]]:
    """Group visually similar watermark masks using union-find over tight-cropped similarity.

    Returns a list of groups (only groups with >= 2 members), each containing:
      - files: sorted member filenames
      - max_sim: dict mapping filename -> highest pairwise similarity within the group
      - group_sim: highest pairwise similarity observed in the group
    """
    n = len(items)
    if n < 2:
        return []
    prepared: List[Tuple[str, np.ndarray, float]] = []
    for name, mask in items:
        cm = _cap_mask_side(tight_crop_mask(mask.astype(np.float32, copy=False)), 112)
        h, w = cm.shape[:2]
        ar = (w / float(h)) if h > 0 else 0.0
        prepared.append((name, cm, ar))

    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(x: int, y: int) -> None:
        rx, ry = _find(x), _find(y)
        if rx != ry:
            parent[ry] = rx

    max_sim: Dict[str, float] = {}
    pair_sims: List[Tuple[int, int, float]] = []
    for i in range(n):
        ni, mi, ari = prepared[i]
        if mi.shape[0] < 8 or mi.shape[1] < 8 or ari <= 0:
            continue
        for j in range(i + 1, n):
            nj, mj, arj = prepared[j]
            if mj.shape[0] < 8 or mj.shape[1] < 8 or arj <= 0:
                continue
            if max(ari, arj) / max(min(ari, arj), 1e-6) > 1.38:
                continue
            sc = full_stamp_similarity(mi, mj, fast=True)
            if sc >= sim_thr:
                _union(i, j)
                pair_sims.append((i, j, sc))
                if sc > max_sim.get(ni, 0.0):
                    max_sim[ni] = sc
                if sc > max_sim.get(nj, 0.0):
                    max_sim[nj] = sc

    buckets: Dict[int, List[int]] = {}
    for i in range(n):
        r = _find(i)
        buckets.setdefault(r, []).append(i)

    groups: List[Dict[str, object]] = []
    for idxs in buckets.values():
        if len(idxs) < 2:
            continue
        idx_set = set(idxs)
        g_max = max((sc for i, j, sc in pair_sims if i in idx_set and j in idx_set), default=0.0)
        files = sorted(prepared[i][0] for i in idxs)
        groups.append({
            "files": files,
            "max_sim": {fn: round(float(max_sim.get(fn, 0.0)), 3) for fn in files},
            "group_sim": round(float(g_max), 3),
        })
    groups.sort(key=lambda g: (-len(g["files"]), -float(g["group_sim"]), g["files"][0]))
    return groups


def match_existing_stamps(
    new_rgba: np.ndarray,
    stamps_dir: Path,
    dup_cc: float = 0.80,
    ignore_files: Optional[Collection[str]] = None,
) -> Optional[Tuple[str, float]]:
    """Deduplicate against existing templates in stamps/ to avoid writing near-identical auto_*.png files.

    Files listed in ignore_files (e.g. manually disabled templates) are skipped so a re-encountered
    watermark can still be auto-captured as a new template file.
    """
    if not stamps_dir.is_dir():
        return None
    new_alpha = (new_rgba[:, :, 3].astype(np.float32) / 255.0)
    if new_alpha.shape[0] < 10 or new_alpha.shape[1] < 10:
        return None
    ignored = {os.path.normcase(Path(x).name) for x in ignore_files} if ignore_files else set()
    best: Optional[Tuple[str, float]] = None
    for p in sorted(stamps_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in rwb.IMAGE_EXTS:
            continue
        if ignored and os.path.normcase(p.name) in ignored:
            continue
        try:
            st = rwb.load_stamp_template(p)
            cc = full_stamp_similarity(new_alpha, st.mask)
            if cc >= dup_cc and (best is None or cc > best[1]):
                best = (p.name, float(cc))
        except Exception:
            continue
    return best


def discover_stamps(
    in_dir: Path,
    stamps_dir: Path,
    vlm_url: str,
    vlm_model: str = "basalt-model",
    sample: int = 24,
    unmatched_file: Optional[Path] = None,
    min_images: int = 2,
    save_singles: bool = False,
    min_align_cc: float = 0.62,
    dup_cc: float = 0.80,
    scan_edges: bool = True,
    scan_center: bool = False,
    save_crops_dir: Optional[Path] = None,
    timeout: float = 60.0,
    vlm_opts: Optional[Dict[str, object]] = None,
    vlm_concurrency: int = 1,
    ignore_files: Optional[Collection[str]] = None,
    log_cb: Optional[Callable[[str], None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, object]:
    def log(msg: str) -> None:
        if log_cb is not None:
            log_cb(msg)
        else:
            print(msg, flush=True)

    paths = sample_images(in_dir, unmatched_file, sample)
    if not paths:
        log("[Error] No images found to sample.")
        return {"ok": False, "saved": [], "skipped_dup": [], "scanned": 0, "crops": 0, "clusters": 0}

    eff_conc = rwb.clamp_vlm_concurrency(vlm_concurrency)
    log(f"[Discover] Sampling {len(paths)} images | VLM={vlm_model} @ {vlm_url} (concurrency={eff_conc})")
    all_crops: List[DiscoveredCrop] = []
    t0 = time.perf_counter()

    def _scan_one(idx: int, p: Path) -> Tuple[int, Path, List[DiscoveredCrop]]:
        im = rwb.imread_unicode(p)
        if im is None:
            return idx, p, []
        found = scan_image_with_vlm(
            im, p, vlm_url, vlm_model, timeout=timeout,
            scan_edges=scan_edges, scan_center=scan_center, vlm_opts=vlm_opts,
        )
        return idx, p, found

    results_by_idx: List[Tuple[int, List[DiscoveredCrop]]] = []
    if eff_conc > 1 and len(paths) > 1:
        with ThreadPoolExecutor(max_workers=eff_conc) as ex:
            it = iter(enumerate(paths, 1))
            in_flight = set()
            stopped = False
            while True:
                while not stopped and len(in_flight) < eff_conc:
                    if stop_check is not None and stop_check():
                        log("[Discover] Stopped on request.")
                        stopped = True
                        break
                    try:
                        idx, p = next(it)
                    except StopIteration:
                        break
                    in_flight.add(ex.submit(_scan_one, idx, p))
                if not in_flight:
                    break
                done_set, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                for f in done_set:
                    idx, p, found = f.result()
                    if found:
                        c0 = found[0]
                        log(f"  [{idx}/{len(paths)}] Hit {p.name}: text={c0.text or '?'} style={c0.style} box={c0.box} q={c0.quality:.1f}")
                        results_by_idx.append((idx, found))
                    else:
                        log(f"  [{idx}/{len(paths)}] Miss {p.name}")
        results_by_idx.sort(key=lambda t: t[0])
        for _, found in results_by_idx:
            all_crops.extend(found)
    else:
        for idx, p in enumerate(paths, 1):
            if stop_check is not None and stop_check():
                log("[Discover] Stopped on request.")
                break
            _, _, found = _scan_one(idx, p)
            if found:
                c0 = found[0]
                log(f"  [{idx}/{len(paths)}] Hit {p.name}: text={c0.text or '?'} style={c0.style} box={c0.box} q={c0.quality:.1f}")
                all_crops.extend(found)
            else:
                log(f"  [{idx}/{len(paths)}] Miss {p.name}")

    if not all_crops:
        log("[Discover] No watermark candidates found.")
        return {"ok": True, "saved": [], "skipped_dup": [], "scanned": len(paths), "crops": 0, "clusters": 0}

    if save_crops_dir is not None:
        save_crops_dir.mkdir(parents=True, exist_ok=True)
        for i, c in enumerate(all_crops, 1):
            ms.imwrite_unicode(save_crops_dir / f"{i:03d}_{c.slug}_{c.img_path.stem}.png", c.crop_bgr)

    clusters = cluster_crops(all_crops, min_align_cc=min_align_cc)
    log(f"[Cluster] {len(all_crops)} crops -> {len(clusters)} candidate clusters")

    stamps_dir.mkdir(parents=True, exist_ok=True)
    saved_files: List[Dict[str, object]] = []
    skipped_dups: List[Dict[str, object]] = []
    req_imgs = 1 if save_singles else max(2, min_images)

    for ci, cl in enumerate(clusters, 1):
        n_img = cl.unique_images
        if n_img < req_imgs:
            log(f"  [Ignore single-image #{ci}] slug={cl.slug} (seen in {n_img} image)")
            continue
        rgba, method = build_stamp_from_cluster(cl)
        fill = float((rgba[:, :, 3] > 35).mean())
        if rgba.shape[0] < 10 or rgba.shape[1] < 10 or fill < 0.01:
            log(f"  [Ignore empty #{ci}] slug={cl.slug}")
            continue

        dup = match_existing_stamps(rgba, stamps_dir, dup_cc=dup_cc, ignore_files=ignore_files)
        if dup is not None:
            log(f"  [Skip dup #{ci}] slug={cl.slug} matches {dup[0]} (cc={dup[1]:.3f})")
            skipped_dups.append({"slug": cl.slug, "existing": dup[0], "cc": round(dup[1], 3)})
            continue

        out_name = f"auto_{cl.slug}.png"
        out_p = stamps_dir / out_name
        suf = 2
        while out_p.exists():
            out_name = f"auto_{cl.slug}_{suf}.png"
            out_p = stamps_dir / out_name
            suf += 1
        ms.imwrite_unicode(out_p, rgba)
        log(f"  [Saved] {out_name} ({rgba.shape[1]}x{rgba.shape[0]}, fill={fill:.1%}, imgs={n_img}, method={method})")
        saved_files.append({
            "file": out_name,
            "w": int(rgba.shape[1]),
            "h": int(rgba.shape[0]),
            "fill": round(fill, 4),
            "images": n_img,
            "method": method,
        })

    dt = time.perf_counter() - t0
    log(f"[Discover Done] {dt:.1f}s | saved={len(saved_files)} | skipped_dup={len(skipped_dups)}")
    return {
        "ok": True,
        "saved": saved_files,
        "skipped_dup": skipped_dups,
        "scanned": len(paths),
        "crops": len(all_crops),
        "clusters": len(clusters),
        "elapsed": round(dt, 1),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="VLM automatic watermark template discovery, clustering, and extraction v1.0")
    p.add_argument("input", nargs="?", default="input", help="Input image directory to sample (default: ./input)")
    p.add_argument("--stamps-dir", default="stamps", help="Output templates directory (default: ./stamps)")
    p.add_argument("--unmatched-file", help="Optional: sample only from a specified _unmatched.txt list")
    p.add_argument("--sample", type=int, default=24, help="Max images to sample (default: 24; 0 = all)")
    p.add_argument("--vlm-url", default="http://127.0.0.1:8080/v1/chat/completions", help="OpenAI-compatible VLM endpoint URL")
    p.add_argument("--vlm-model", default="basalt-model", help="VLM model name (default: basalt-model)")
    p.add_argument("--vlm-timeout", type=float, default=60.0, help="Per-request VLM timeout in seconds")
    p.add_argument("--vlm-concurrency", type=int, default=1, help="Max concurrent VLM requests (default: 1, range: 1-32)")
    p.add_argument("--min-images", type=int, default=2, help="Min distinct images required to promote a cluster (default: 2)")
    p.add_argument("--save-singles", action="store_true", help="Allow single-image clusters to be saved (use with caution)")
    p.add_argument("--min-cc", type=float, default=0.62, help="Minimum intra-cluster alignment correlation (default: 0.62)")
    p.add_argument("--dup-cc", type=float, default=0.80, help="Deduplication correlation threshold against existing stamps (default: 0.80)")
    p.add_argument("--no-edges", action="store_true", help="Scan corners only; skip edge midpoints")
    p.add_argument("--scan-center", action="store_true", help="Also scan center crop when corners/edges miss")
    p.add_argument("--save-crops", action="store_true", help="Save raw VLM crops to debug/_auto_discover/")
    p.add_argument("--auto-run", action="store_true", help="Run remove_watermark_batch.py automatically after discovery")
    args = p.parse_args()

    in_dir = Path(rwb.clean_path_str(args.input))
    stamps_dir = Path(rwb.clean_path_str(args.stamps_dir))
    um_file = Path(rwb.clean_path_str(args.unmatched_file)) if args.unmatched_file else None
    crops_dir = Path("debug/_auto_discover") if args.save_crops else None

    res = discover_stamps(
        in_dir=in_dir,
        stamps_dir=stamps_dir,
        vlm_url=args.vlm_url,
        vlm_model=args.vlm_model,
        sample=args.sample,
        unmatched_file=um_file,
        min_images=args.min_images,
        save_singles=args.save_singles,
        min_align_cc=args.min_cc,
        dup_cc=args.dup_cc,
        scan_edges=not args.no_edges,
        scan_center=args.scan_center,
        save_crops_dir=crops_dir,
        timeout=args.vlm_timeout,
        vlm_concurrency=args.vlm_concurrency,
    )
    if args.auto_run and res.get("ok"):
        batch_script = str(Path(__file__).resolve().parent / "remove_watermark_batch.py")
        cmd = [sys.executable, batch_script, str(in_dir), "--stamps-dir", str(stamps_dir), "--debug"]
        print(f"\n[Auto-run] {' '.join(cmd)}\n", flush=True)
        return subprocess.call(cmd)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
