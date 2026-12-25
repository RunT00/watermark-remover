#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多图对齐融合提取干净水印模板工具 (merge_stamps.py v1.0)

原理：
  对同一个水印，收集 3~10 张不同背景的截图（哪怕每张都有木纹、条纹、反光、黑边或噪点），
  自动将各图去底归一化后按「缩放 + 平移 + 小角度旋转」对齐到同一坐标系，
  再逐像素取中位数（Median）：
    - 随机变化的背景干扰（木纹/条纹/尘点/局部亮条）会被中位数直接抵消；
    - 每一张里都出现的水印本体（文字、图标、虚线）会原样保留并变得非常锐利。
  输出带透明 Alpha 通道的 PNG（纯白文字 + 精准软 Alpha），可直接放进 stamps/ 供
  remove_watermark_batch.py 和 fix_missed_gui.py 直接读取（RGBA 直读，不再受去底算法干扰）。

依赖：pip install opencv-python numpy pillow

用法示例：
  # 把同一种水印的多张截图放进 raw_stamps/ 文件夹，直接运行输出 master_stamp.png
  python merge_stamps.py ./raw_stamps -o ./stamps/example_wm.png

  # 直接传入多张图片，并额外输出去掉虚线/只留主体的核心版 *_core.png
  python merge_stamps.py a.png b.png c.png d.png -o ./stamps/example_wm.png --debug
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
    """用大核形态学开运算去低频背景，并在内部 60% 区域统计峰值做归一化（避免边框亮条扭曲）。"""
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
        raise ValueError("截图对比度过低，无法提取水印前景。")
    return np.clip(diff / hi, 0.0, 1.0)


def collect_inputs(raw_args: List[str]) -> List[Path]:
    paths: List[Path] = []
    for item in raw_args:
        p = Path(clean_path_str(item))
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            paths.append(p)
        elif p.is_dir():
            paths.extend(sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS))
    # 去重保序
    seen = set()
    uniq = []
    for p in paths:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            uniq.append(p)
    return uniq


def find_core_bbox(dn: np.ndarray) -> Tuple[int, int, int, int]:
    """选取中间 60% 区域作为粗配准锚点，避开角落边框与相邻水印碎片。"""
    h, w = dn.shape
    y1, y2 = int(round(h * 0.22)), int(round(h * 0.78))
    x1, x2 = int(round(w * 0.22)), int(round(w * 0.78))
    return x1, y1, x2, y2


def align_to_ref(ref_dn: np.ndarray, tgt_dn: np.ndarray, ref_core_box: Tuple[int, int, int, int],
                 angle_range: float = 8.0, min_scale: float = 0.55, max_scale: float = 1.85) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """将 tgt_dn 对齐到 ref_dn 坐标系（粗多尺度+小角度搜索，再做严格约束的相似变换/刚体精调）。"""
    rh, rw = ref_dn.shape
    th, tw = tgt_dn.shape
    x1, y1, x2, y2 = ref_core_box
    core = ref_dn[y1:y2, x1:x2]
    ch0, cw0 = core.shape
    ref_c = np.array([x1 + cw0 / 2.0, y1 + ch0 / 2.0], dtype=np.float32)

    # 1) 粗扫：缩放 + 角度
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

    # 2) 在最优 (bs, ba) 附近做更细的等比缩放 + 小角度精搜（避免黑条干扰 Affine 剪切！）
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
    # WARP_INVERSE_MAP 需提供 REF -> TGT 矩阵
    c, sn = s_f * float(np.cos(rad)), s_f * float(np.sin(rad))
    R = np.array([[c, sn], [-sn, c]], dtype=np.float32)
    t = tgt_c - R @ ref_c
    warp = np.hstack([R, t[:, None]]).astype(np.float32)

    # 3) 用无剪切的等比相似初值做核心区 ECC 亚像素精配准（仅当显著提升且无剪切畸变时采纳）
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

    # 清除面积极小的孤立噪点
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
        raise ValueError("至少需要 2 张同一水印的不同背景截图才能做多图中值融合（推荐 3~8 张）。")

    loaded = []
    for p in paths:
        raw = imread_unicode(p)
        if raw is None:
            print(f"[跳过] 无法读取: {p}")
            continue
        try:
            dn = extract_norm_fg(raw)
            loaded.append((p, dn))
            print(f"[读取] {p.name}: {dn.shape[1]}x{dn.shape[0]}")
        except Exception as e:
            print(f"[跳过] {p.name}: {e}")

    if len(loaded) < 2:
        raise ValueError("有效截图不足 2 张。")

    # 自动选择面积接近中位数的一张作为参考坐标系
    if ref_idx < 0 or ref_idx >= len(loaded):
        areas = [dn.shape[0] * dn.shape[1] for _, dn in loaded]
        med_a = float(np.median(areas))
        ref_idx = int(np.argmin([abs(a - med_a) for a in areas]))

    ref_p, ref_dn = loaded[ref_idx]
    rh, rw = ref_dn.shape
    core_box = find_core_bbox(ref_dn)
    print(f"\n[参考图] {ref_p.name} ({rw}x{rh})")

    stack = [ref_dn]
    masks = [np.ones_like(ref_dn)]
    used_names = [ref_p.name]

    for i, (p, dn) in enumerate(loaded):
        if i == ref_idx:
            continue
        cc, w_img, w_m, warp = align_to_ref(ref_dn, dn, core_box, angle_range=angle_range)
        sv = np.linalg.svd(warp[:, :2], compute_uv=False)
        if cc < min_align_cc:
            print(f"  [忽略] {p.name}: 对齐相关系数偏低 ({cc:.3f} < {min_align_cc:.2f})")
            continue
        print(f"  [对齐] {p.name}: cc={cc:.4f}, scale≈{sv.mean():.3f}x")
        stack.append(w_img)
        masks.append(w_m)
        used_names.append(p.name)

    if len(stack) < 2:
        raise ValueError("成功对齐的截图不足 2 张，请确认传入的是同一种水印。")

    arr = np.stack(stack, axis=0)
    msk = np.stack(masks, axis=0)
    cov = msk.sum(axis=0)
    req_cov = min_coverage if min_coverage > 0 else max(2, int(np.ceil(len(stack) * 0.6)))
    print(f"\n[融合] 有效样本={len(stack)} 张，要求像素至少被 {req_cov} 张图覆盖")

    nan_arr = np.where(msk > 0.5, arr, np.nan)
    with np.errstate(all="ignore"):
        med = np.nanmedian(nan_arr, axis=0)
    med = np.nan_to_num(med, nan=0.0)
    med = np.where(cov >= req_cov, med, 0.0)

    # 抹除最外圈边框可能残留的截图边线
    if border_margin > 0 and rh > 2 * border_margin and rw > 2 * border_margin:
        med[:border_margin, :] = 0.0
        med[-border_margin:, :] = 0.0
        med[:, :border_margin] = 0.0
        med[:, -border_margin:] = 0.0

    # 对有极高背景噪声的图，用低分位噪底进一步压黑
    rgba_full = to_clean_rgba(med, thr=thr, min_area=3, pad=3)

    # 同步生成仅保留核心区（避免虚线过于分散导致边缘图不好对齐）的参考版
    x1, y1, x2, y2 = core_box
    core_only = np.zeros_like(med)
    core_only[y1:y2, x1:x2] = med[y1:y2, x1:x2]
    rgba_core = to_clean_rgba(core_only, thr=thr, min_area=3, pad=3)
    return rgba_full, rgba_core, used_names


def main() -> int:
    p = argparse.ArgumentParser(description="多张不完美水印截图 -> 对齐中值融合为超干净透明 RGBA 模板")
    p.add_argument("inputs", nargs="+", help="多张水印截图路径，或包含这些截图的文件夹路径")
    p.add_argument("-o", "--output", default="merged_stamp.png", help="输出完整透明模板 PNG 路径（默认 merged_stamp.png）")
    p.add_argument("--save-core", action="store_true", help="同时输出仅保留中心主体（去掉外围虚线）的 *_core.png")
    p.add_argument("--angle-range", type=float, default=8.0, help="允许各截图间的角度差（默认 ±8°）")
    p.add_argument("--thr", type=float, default=0.18, help="残余背景噪声截断阈值（默认 0.18，越大越干净）")
    p.add_argument("--min-cc", type=float, default=0.60, help="对齐相关系数最低要求（默认 0.60）")
    p.add_argument("--border-margin", type=int, default=4, help="忽略参考图最外圈边框像素数（默认 4）")
    args = p.parse_args()

    paths = collect_inputs(args.inputs)
    if len(paths) < 2:
        print(f"[错误] 找到有效图片不足 2 张：{paths}")
        return 1

    rgba_full, rgba_core, used = merge_stamps(
        paths, angle_range=args.angle_range, thr=args.thr,
        min_align_cc=args.min_cc, border_margin=args.border_margin,
    )

    out_p = Path(clean_path_str(args.output))
    assert imwrite_unicode(out_p, rgba_full), f"保存失败: {out_p}"
    fill_f = float((rgba_full[:, :, 3] > 35).mean())
    print(f"[输出] 完整模板: {out_p} ({rgba_full.shape[1]}x{rgba_full.shape[0]}, 占比={fill_f:.1%})")

    if args.save_core:
        core_p = out_p.with_name(f"{out_p.stem}_core.png")
        assert imwrite_unicode(core_p, rgba_core), f"保存失败: {core_p}"
        fill_c = float((rgba_core[:, :, 3] > 35).mean())
        print(f"[输出] 核心模板: {core_p} ({rgba_core.shape[1]}x{rgba_core.shape[0]}, 占比={fill_c:.1%})")

    print(f"[完成] 共融合 {len(used)} 张截图，可直接放入 stamps/ 使用。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
