#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-image aligned median fusion for extracting clean watermark templates (merge_stamps.py v1.0)

How it works:
  Collect 3-10 crops of the same watermark across different backgrounds (wood grain, stripes,
  glare, dark edges, or noise). Each crop is background-normalized and aligned by
  (scale + translation + small rotation) into a shared coordinate frame, then combined via
  pixelwise median:
    - Random background clutter (grain, stripes, dust, bright bars) cancels out;
    - Consistent watermark pixels (text, icons, dashed frames) stay sharp and intact.
  Exports a transparent RGBA PNG (pure white foreground + soft alpha) ready to drop into stamps/
  for direct use by remove_watermark_batch.py and fix_missed_gui.py.

Dependencies: pip install opencv-python numpy pillow

Examples:
  # Place multiple screenshots of the same watermark in raw_stamps/
  python merge_stamps.py ./raw_stamps -o ./stamps/example_wm.png

  # Pass explicit files and also export a center-only *_core.png
  python merge_stamps.py a.png b.png c.png d.png -o ./stamps/example_wm.png --save-core
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def imread_unicode(path: str | Path, flags: int = cv2.IMREAD_UNCHANGED) -> Optional[np.ndarray]:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, flags) if data.size > 0 else None
    except OSError:
        return None


def imwrite_unicode(path: str | Path, img: np.ndarray) -> bool:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def clean_path_str(raw: str) -> str:
    s = raw.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in {'"', "'"}:
        s = s[1:-1].strip()
    return s


def extract_norm_fg(img_raw: np.ndarray, k_min: int = 25) -> np.ndarray:
    """Remove low-frequency background via morphological opening and normalize using the inner 60% peak."""
    bgr = img_raw[:, :, :3] if img_raw.ndim == 3 else cv2.cvtColor(img_raw, cv2.COLOR_GRAY2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    k = max(k_min, int(round(min(h, w) * 0.22)) | 1)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(gray.astype(np.uint8), cv2.MORPH_OPEN, kern).astype(np.float32)
    diff = np.clip(gray - bg, 0.0, 255.0)
    inner = diff[h // 5:max(h // 5 + 1, 4 * h // 5), w // 5:max(w // 5 + 1, 4 * w // 5)]
    hi = float(np.percentile(inner, 99.4))
    if hi < 10.0:
        hi = float(np.percentile(diff, 99.4))
    if hi < 10.0:
        raise ValueError("Crop contrast is too low to extract watermark foreground.")
    return np.clip(diff / hi, 0.0, 1.0)


def collect_inputs(raw_args: List[str]) -> List[Path]:
    paths: List[Path] = []
    for item in raw_args:
        p = Path(clean_path_str(item))
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            paths.append(p)
        elif p.is_dir():
            paths.extend(sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS))
    # Deduplicate while preserving order
    seen = set()
    uniq = []
    for p in paths:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            uniq.append(p)
    return uniq


def find_core_bbox(dn: np.ndarray) -> Tuple[int, int, int, int]:
    """Use the inner 60% box as a coarse registration anchor to avoid border edges and neighboring fragments."""
    h, w = dn.shape
    y1, y2 = int(round(h * 0.22)), int(round(h * 0.78))
    x1, x2 = int(round(w * 0.22)), int(round(w * 0.78))
    return x1, y1, x2, y2


def align_to_ref(ref_dn: np.ndarray, tgt_dn: np.ndarray, ref_core_box: Tuple[int, int, int, int],
                 angle_range: float = 8.0, min_scale: float = 0.55, max_scale: float = 1.85) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Align tgt_dn into ref_dn coordinates (coarse scale+angle sweep followed by constrained ECC refinement)."""
    rh, rw = ref_dn.shape
    th, tw = tgt_dn.shape
    x1, y1, x2, y2 = ref_core_box
    core = ref_dn[y1:y2, x1:x2]
    ch0, cw0 = core.shape
    ref_c = np.array([x1 + cw0 / 2.0, y1 + ch0 / 2.0], dtype=np.float32)

    # 1) Coarse sweep: scale + rotation
    best = (-1.0, 1.0, 0.0, (0, 0))
    scales = np.linspace(min_scale, max_scale, 33)
    angles = np.arange(-angle_range, angle_range + 0.1, 2.0) if angle_range > 0 else [0.0]

    for s in scales:
        cw = max(16, int(round(cw0 * s)))
        ch = max(16, int(round(ch0 * s)))
        if cw >= tw - 2 or ch >= th - 2:
            continue
        interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
        c_rs = cv2.resize(core, (cw, ch), interpolation=interp)
        for ang in angles:
            if abs(ang) >= 0.1:
                M = cv2.getRotationMatrix2D((cw / 2.0, ch / 2.0), -float(ang), 1.0)
                c_rot = cv2.warpAffine(c_rs, M, (cw, ch), borderValue=0.0)
            else:
                c_rot = c_rs
            res = cv2.matchTemplate(tgt_dn, c_rot, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(res)
            if mx > best[0]:
                best = (float(mx), float(s), float(ang), (int(loc[0]), int(loc[1])))

    sc0, bs, ba, (lx, ly) = best

    # 2) Fine isotropic scale + rotation sweep around (bs, ba) to avoid affine shear from dark borders
    best_fine = best
    fine_scales = np.linspace(max(min_scale, bs * 0.92), min(max_scale, bs * 1.08), 17)
    fine_angles = np.arange(ba - 2.0, ba + 2.01, 0.5) if angle_range > 0 else [0.0]
    for s in fine_scales:
        cw = max(16, int(round(cw0 * s)))
        ch = max(16, int(round(ch0 * s)))
        if cw >= tw - 2 or ch >= th - 2:
            continue
        interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
        c_rs = cv2.resize(core, (cw, ch), interpolation=interp)
        for ang in fine_angles:
            if abs(ang) >= 0.1:
                M = cv2.getRotationMatrix2D((cw / 2.0, ch / 2.0), -float(ang), 1.0)
                c_rot = cv2.warpAffine(c_rs, M, (cw, ch), borderValue=0.0)
            else:
                c_rot = c_rs
            res = cv2.matchTemplate(tgt_dn, c_rot, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(res)
            if mx > best_fine[0]:
                best_fine = (float(mx), float(s), float(ang), (int(loc[0]), int(loc[1])))

    sc_f, s_f, ang_f, (lx_f, ly_f) = best_fine
    tgt_c = np.array([lx_f + (cw0 * s_f) / 2.0, ly_f + (ch0 * s_f) / 2.0], dtype=np.float32)
    rad = np.deg2rad(ang_f)
    # WARP_INVERSE_MAP expects the REF -> TGT matrix
    c, sn = s_f * float(np.cos(rad)), s_f * float(np.sin(rad))
    R = np.array([[c, sn], [-sn, c]], dtype=np.float32)
    t = tgt_c - R @ ref_c
    warp = np.hstack([R, t[:, None]]).astype(np.float32)

    # 3) ECC sub-pixel refinement initialized from similarity warp (accepted only if no shear and improved CC)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-5)
    core_mask = np.zeros((rh, rw), dtype=np.uint8)
    core_mask[y1:y2, x1:x2] = 255
    try:
        cc_e, w_e = cv2.findTransformECC(ref_dn, tgt_dn, warp.copy(), cv2.MOTION_AFFINE, criteria, core_mask, 5)
        sv = np.linalg.svd(w_e[:, :2], compute_uv=False)
        aniso = sv.max() / max(sv.min(), 1e-6)
        if np.all(np.isfinite(w_e)) and aniso <= 1.06 and 0.92 * s_f <= sv.mean() <= 1.08 * s_f and cc_e > sc_f:
            warp = w_e
            sc_f = float(cc_e)
    except cv2.error:
        pass

    warped = cv2.warpAffine(
        tgt_dn, warp, (rw, rh),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
    )
    wmask = cv2.warpAffine(
        np.ones_like(tgt_dn), warp, (rw, rh),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
    )
    return sc_f, warped, wmask, warp


def to_clean_rgba(alpha_f: np.ndarray, thr: float = 0.16, min_area: int = 3, pad: int = 3) -> np.ndarray:
    m = alpha_f.copy()
    hi = float(np.percentile(m[m > 0.05], 98.5)) if np.any(m > 0.05) else 1.0
    if hi > 0.1:
        m = np.clip(m / hi, 0.0, 1.0)
    m[m < thr] = 0.0

    # Drop tiny isolated noise components
    bin_m = (m > thr).astype(np.uint8)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(bin_m)
    keep = np.zeros_like(bin_m, dtype=bool)
    for i in range(1, n_lbl):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep |= (labels == i)
    if np.any(keep):
        m = np.where(cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0, m, 0.0)

    ys, xs = np.where(m > thr)
    if len(xs) == 0:
        return np.zeros((1, 1, 4), dtype=np.uint8)
    y1, y2 = max(0, int(ys.min()) - pad), min(m.shape[0], int(ys.max()) + pad + 1)
    x1, x2 = max(0, int(xs.min()) - pad), min(m.shape[1], int(xs.max()) + pad + 1)
    m_trim = m[y1:y2, x1:x2]
    rgba = np.full((m_trim.shape[0], m_trim.shape[1], 4), 255, dtype=np.uint8)
    rgba[:, :, 3] = np.round(np.clip(m_trim, 0.0, 1.0) * 255.0).astype(np.uint8)
    return rgba


def merge_stamps(
    paths: List[Path],
    ref_idx: int = -1,
    angle_range: float = 8.0,
    min_coverage: int = 0,
    thr: float = 0.16,
    min_align_cc: float = 0.60,
    border_margin: int = 4,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    if len(paths) < 2:
        raise ValueError("At least 2 crops of the same watermark on different backgrounds are required (3-8 recommended).")

    loaded = []
    for p in paths:
        raw = imread_unicode(p)
        if raw is None:
            print(f"[Skip] Unable to read: {p}")
            continue
        try:
            dn = extract_norm_fg(raw)
            loaded.append((p, dn))
            print(f"[Load] {p.name}: {dn.shape[1]}x{dn.shape[0]}")
        except Exception as e:
            print(f"[Skip] {p.name}: {e}")

    if len(loaded) < 2:
        raise ValueError("Fewer than 2 valid crops available.")

    # Auto-pick the sample closest to the median area as the reference frame
    if ref_idx < 0 or ref_idx >= len(loaded):
        areas = [dn.shape[0] * dn.shape[1] for _, dn in loaded]
        med_a = float(np.median(areas))
        ref_idx = int(np.argmin([abs(a - med_a) for a in areas]))

    ref_p, ref_dn = loaded[ref_idx]
    rh, rw = ref_dn.shape
    core_box = find_core_bbox(ref_dn)
    print(f"\n[Reference] {ref_p.name} ({rw}x{rh})")

    stack = [ref_dn]
    masks = [np.ones_like(ref_dn)]
    used_names = [ref_p.name]

    for i, (p, dn) in enumerate(loaded):
        if i == ref_idx:
            continue
        cc, w_img, w_m, warp = align_to_ref(ref_dn, dn, core_box, angle_range=angle_range)
        sv = np.linalg.svd(warp[:, :2], compute_uv=False)
        if cc < min_align_cc:
            print(f"  [Ignore] {p.name}: low alignment correlation ({cc:.3f} < {min_align_cc:.2f})")
            continue
        print(f"  [Align] {p.name}: cc={cc:.4f}, scale~{sv.mean():.3f}x")
        stack.append(w_img)
        masks.append(w_m)
        used_names.append(p.name)

    if len(stack) < 2:
        raise ValueError("Fewer than 2 crops aligned successfully; verify they show the same watermark.")

    arr = np.stack(stack, axis=0)
    msk = np.stack(masks, axis=0)
    cov = msk.sum(axis=0)
    req_cov = min_coverage if min_coverage > 0 else max(2, int(np.ceil(len(stack) * 0.6)))
    print(f"\n[Merge] samples={len(stack)}, min pixel coverage={req_cov}")

    nan_arr = np.where(msk > 0.5, arr, np.nan)
    with np.errstate(all="ignore"):
        med = np.nanmedian(nan_arr, axis=0)
    med = np.nan_to_num(med, nan=0.0)
    med = np.where(cov >= req_cov, med, 0.0)

    # Clear residual border lines along the outer margin
    if border_margin > 0 and rh > 2 * border_margin and rw > 2 * border_margin:
        med[:border_margin, :] = 0.0
        med[-border_margin:, :] = 0.0
        med[:, :border_margin] = 0.0
        med[:, -border_margin:] = 0.0

    # Suppress background noise floor and convert to clean RGBA
    rgba_full = to_clean_rgba(med, thr=thr, min_area=3, pad=3)

    # Also build a core-only version (excludes outer dashed borders for easier matching)
    x1, y1, x2, y2 = core_box
    core_only = np.zeros_like(med)
    core_only[y1:y2, x1:x2] = med[y1:y2, x1:x2]
    rgba_core = to_clean_rgba(core_only, thr=thr, min_area=3, pad=3)
    return rgba_full, rgba_core, used_names


def main() -> int:
    p = argparse.ArgumentParser(description="Merge multiple noisy watermark crops into a clean transparent RGBA template")
    p.add_argument("inputs", nargs="+", help="Watermark crop image paths or directories")
    p.add_argument("-o", "--output", default="merged_stamp.png", help="Output transparent PNG path (default: merged_stamp.png)")
    p.add_argument("--save-core", action="store_true", help="Also export a center-only *_core.png without outer dashed borders")
    p.add_argument("--angle-range", type=float, default=8.0, help="Allowed angle difference across crops (default: +/-8 deg)")
    p.add_argument("--thr", type=float, default=0.18, help="Background noise cutoff threshold (default: 0.18; higher is cleaner)")
    p.add_argument("--min-cc", type=float, default=0.60, help="Minimum alignment correlation coefficient (default: 0.60)")
    p.add_argument("--border-margin", type=int, default=4, help="Outer margin pixels to zero out (default: 4)")
    args = p.parse_args()

    paths = collect_inputs(args.inputs)
    if len(paths) < 2:
        print(f"[Error] Fewer than 2 valid images found: {paths}")
        return 1

    rgba_full, rgba_core, used = merge_stamps(
        paths, angle_range=args.angle_range, thr=args.thr,
        min_align_cc=args.min_cc, border_margin=args.border_margin,
    )

    out_p = Path(clean_path_str(args.output))
    assert imwrite_unicode(out_p, rgba_full), f"Failed to save: {out_p}"
    fill_f = float((rgba_full[:, :, 3] > 35).mean())
    print(f"[Saved] Full stamp: {out_p} ({rgba_full.shape[1]}x{rgba_full.shape[0]}, fill={fill_f:.1%})")

    if args.save_core:
        core_p = out_p.with_name(f"{out_p.stem}_core.png")
        assert imwrite_unicode(core_p, rgba_core), f"Failed to save: {core_p}"
        fill_c = float((rgba_core[:, :, 3] > 35).mean())
        print(f"[Saved] Core stamp: {core_p} ({rgba_core.shape[1]}x{rgba_core.shape[0]}, fill={fill_c:.1%})")

    print(f"[Done] Merged {len(used)} crops. Ready to place in stamps/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
