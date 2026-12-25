#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多文案半透明白字水印批量去除工具 (remove_watermark_batch.py v3.0)

核心特性：
  1. 目录自动隔离（零配置即可直接跑）：
       watermark_remover/
       ├── remove_watermark_batch.py
       ├── stamps/    # 放各种不同水印文案的截图模板（每种文案截 1 张暗背景清晰样本即可）
       ├── input/     # 只放待处理的原始带水印图片（支持子目录）
       ├── output/    # 成品输出目录（自动记录未匹配清单 _unmatched.txt）
       └── debug/     # 仅开启 --debug 时输出调试框图与模板提取图，绝不污染 output/
  2. 多文案自动识别与择优：
       自动遍历 stamps/ 中所有模板，共享高通缓存并记住各模板最近命中的缩放/角度做快速预检，
       为每张图选出综合得分最高的模板；若单张图内同时叠了多种文案，可加 --multi-stamp。
  3. 未匹配保护与清单：
       找不到匹配模板的图片不会盲目输出假成品，而是写入 output/_unmatched.txt，方便补截新模板后重跑；
       也支持通过 -t / --texts "文案A,文案B" 在没有对应截图模板时用系统字体兜底扫描。
  4. 自动跳过已处理图片：
       output/ 里已存在同名成品时默认直接跳过（加 --overwrite 可强制重跑）。
  5. 边缘截断补全 + LaMa 窄笔画修补：
       保留规则晶格外推与 Masked NCC 边缘扫描，默认走 --mode inpaint --cleanup lama（避免逆混合错位黑洞）。

基础依赖：pip install opencv-python numpy pillow
可选依赖：pip install simple-lama-inpainting（推荐，PyTorch <= 2.15）

使用示例：
  # 零参数运行（自动读取 ./input 与 ./stamps，输出到 ./output，自动跳过已完成图片）
  python remove_watermark_batch.py

  # 先拿少量图开调试确认各模板提取与匹配效果（调试图全部放进 ./debug）
  python remove_watermark_batch.py --debug

  # 单张图内同时包含两种以上不同水印文案
  python remove_watermark_batch.py --multi-stamp

  # 强制指定单张模板或自定义目录，或追加文字兜底
  python remove_watermark_batch.py ./input --stamps-dir ./stamps -o ./output -t "新文案A,新文案B"

  # 临时不走 LaMa，改用 OpenCV Telea 快速预览定位
  python remove_watermark_batch.py --cleanup telea --debug
"""

from __future__ import annotations

import argparse
import glob
import platform
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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
# 通用工具：Unicode 路径读写、几何旋转、高通滤波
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
    """顺时针旋转（angle_deg > 0），自动扩大画布避免裁掉文字四角。"""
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
    """对稀疏模板（如四周带长虚线、有效占比 < 8%）自动提取高密度主体框，避免大量空白像素拉低 NCC。"""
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
    # 仅在核心框面积显著小于整图时启用（< 45%）
    if (x2 - x1) * (y2 - y1) >= 0.45 * h * w:
        return None
    return (x1, y1, x2, y2)


def core_offset_in_full(stamp_obj: StampTemplate, scale: float, da: float) -> Tuple[float, float]:
    """返回缩放+顺时针旋转 da 度后，core 中心相对于 full 中心的偏移 (rox, roy)。"""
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
    """提取白字正峰值，滤除缓慢变化背景。"""
    g = gray.astype(np.float32)
    return g - cv2.GaussianBlur(g, (0, 0), sigma)


def build_padded_hp(m: np.ndarray, sigma: float) -> np.ndarray:
    """零填充后再做高通，避免边缘像素因反射填充产生相关性衰减。"""
    p = max(8, int(round(sigma * 3.0)))
    mp = cv2.copyMakeBorder(m.astype(np.float32), p, p, p, p, cv2.BORDER_CONSTANT, value=0.0)
    hp = mp - cv2.GaussianBlur(mp, (0, 0), sigma)
    return hp[p:-p, p:-p]


# ---------------------------------------------------------------------------
# 模板加载与文字渲染
# ---------------------------------------------------------------------------

def load_stamp_template(stamp_path: Path) -> StampTemplate:
    raw = imread_unicode(stamp_path, flags=cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"无法读取水印模板: {stamp_path}")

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
        raise ValueError(f"模板对比度过低 ({stamp_path.name})，请挑选深色背景、文字清晰处重新截取。")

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
        raise ValueError(f"提取到的有效文字区域过小: {stamp_path.name}")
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
# 匹配与打分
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
    """综合考虑最高 NCC、前 3 处平均 NCC 与命中数量，避免错模板靠 1 处噪点胜出。"""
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
    # 屏蔽纯色/过曝平坦区域：避免 float32 浮点误差在 std≈0 时让 TM_CCOEFF_NORMED 爆出假 1.000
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
    ok = (n >= min_n) & (sum_e >= min_e) & (denom > 1e-4)

    ncc = np.full(n.shape, -1.0, dtype=np.float32)
    ncc[ok] = cov[ok] / denom[ok]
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

    min_tpl_w = max(32, int(round(W * 0.045)))
    min_tpl_h = max(16, int(round(H * 0.015)))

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

    # 1) 快速缓存提示预检（仅在极高置信度时跳过全局多尺度搜索）
    if stamp_obj.hint_scale is not None:
        tpl_h = make_match_tpl(stamp_obj.hint_scale, stamp_obj.hint_angle)
        if tpl_h is not None:
            sigma = float(np.clip(tpl_h.shape[0] * 0.14, 2.5, 10.0))
            _, sc, loc = _eval_template(get_hp_cached(img_gray, sigma, hp_cache), tpl_h, sigma)
            if sc > best_info[0]:
                best_info = (sc, stamp_obj.hint_scale, stamp_obj.hint_angle, loc, (tpl_h.shape[1], tpl_h.shape[0]))

    # 2) 原尺寸试探
    if best_info[0] < early_stop:
        for s in (0.95, 1.00, 1.05):
            tpl = make_match_tpl(s, 0.0)
            if tpl is None:
                continue
            sigma = float(np.clip(tpl.shape[0] * 0.14, 2.5, 10.0))
            _, sc, loc = _eval_template(get_hp_cached(img_gray, sigma, hp_cache), tpl, sigma)
            if sc > best_info[0]:
                best_info = (sc, s, 0.0, loc, (tpl.shape[1], tpl.shape[0]))

    # 3) 对数多尺度粗扫（完整跑完所有尺度取全局最优，避免在偏小缩放处提前停住）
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

    # 4) 粗角度扫描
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

    # 粗扫得分太低时直接跳过精细网格，加速多模板排除
    if best_info[0] < thresh - 0.08:
        return [], best_info

    # 5) 先在最优 (scale, angle) 附近锁定全局最佳缩放/角度，再收集全部命中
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
    # 稀疏模板（如四周带长虚线的图标水印）防误检：取前 3 个核心命中，用完整模板（含虚线）复核，防止缩小后的核心误中 UI 文字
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
# 边缘截断水印补全：晶格外推 + Masked NCC 扩边扫描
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

    # 对稀疏模板：用 core 验证在画面内的格点（信噪比更高），用 full 验证画面外仅虚线露出的格点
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

                # 先检查是否有有效模板像素落在画面内
                dx1, dy1 = max(0, x0), max(0, y0)
                dx2, dy2 = min(W, x0 + tw), min(H, y0 + th)
                if dx2 <= dx1 or dy2 <= dy1:
                    continue
                sub_m = tpl[dy1 - y0:dy2 - y0, dx1 - x0:dx2 - x0]
                if int((sub_m > 0.14).sum()) < 3:
                    continue

                # 若已锁定高精度刚性晶格（>=6 个内点且平均误差 <=2.5px），允许直接补全边缘/反光处被截断的格点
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

                # 非刚性/低内点数晶格：仍做相关性校验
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
        # 稀疏模板优先用 core 扫边缘截断的主体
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
# 局部亚像素对齐、逆混合自检与修补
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
) -> Tuple[bool, Optional[np.ndarray], np.ndarray, float]:
    H, W = img_bgr.shape[:2]
    th, tw = tpl.shape
    pad = 4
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


def inpaint_region(img_bgr: np.ndarray, mask_u8: np.ndarray, method: str, lama_box: List[object]) -> np.ndarray:
    if int(np.count_nonzero(mask_u8)) == 0 or method == "none":
        return img_bgr
    H, W = img_bgr.shape[:2]
    if method == "lama":
        try:
            if lama_box[0] is None:
                from simple_lama_inpainting import SimpleLama
                lama_box[0] = SimpleLama()
                print("[修复] 已加载 SimpleLama 模型（整批复用）")
            # 使用 BORDER_REPLICATE 对齐到 8 的倍数，防止 SimpleLama 补黑边以及输出尺寸变化
            pad_h = (8 - (H % 8)) % 8
            pad_w = (8 - (W % 8)) % 8
            if pad_h or pad_w:
                img_in = cv2.copyMakeBorder(img_bgr, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
                mask_in = cv2.copyMakeBorder(mask_u8, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
            else:
                img_in, mask_in = img_bgr, mask_u8
            pil_i = Image.fromarray(cv2.cvtColor(img_in, cv2.COLOR_BGR2RGB))
            pil_m = Image.fromarray(mask_in).convert("L")
            res_bgr = cv2.cvtColor(np.array(lama_box[0](pil_i, pil_m)), cv2.COLOR_RGB2BGR)[:H, :W]
            out = img_bgr.copy()
            m_bool = mask_u8 > 0
            out[m_bool] = res_bgr[m_bool]
            return out
        except Exception as e:
            print(f"[提示] LaMa 不可用 ({e})，自动改用 Telea。")
    return cv2.inpaint(img_bgr, mask_u8, inpaintRadius=3, flags=cv2.INPAINT_TELEA)


# ---------------------------------------------------------------------------
# 多模板收集、图片收集与主流程
# ---------------------------------------------------------------------------

def collect_stamps(args: argparse.Namespace, base_dir: Path) -> List[StampTemplate]:
    paths: List[Path] = []
    if args.stamp:
        sp = Path(clean_path_str(args.stamp))
        if not sp.exists():
            raise FileNotFoundError(f"找不到指定模板: {sp}")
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
            warn = "  [注意] 有效像素占比偏高，可能混入了背景亮边，建议用 --debug 检查提取图" if st.fill_ratio > 0.30 else ""
            print(f"[模板] {st.name}: {st.desc} -> {st.mask.shape[1]}x{st.mask.shape[0]} (占比={st.fill_ratio:.1%}){warn}")
        except Exception as e:
            print(f"[跳过模板] {p.name}: {e}")
    return loaded


def parse_texts_arg(raw_texts: Optional[str]) -> List[str]:
    if not raw_texts:
        return []
    parts = raw_texts.replace("，", ",").split(",")
    return [p.strip() for p in parts if p.strip()]


def collect_images(input_path: Path, exclude_dirs: Sequence[Path]) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    if not input_path.is_dir():
        return []
    imgs: List[Path] = []
    for p in sorted(input_path.rglob("*")):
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
    在所有 stamp 模板（以及可选文字兜底）中挑选命中者。
    返回: (selected_candidates, overall_best_candidate_for_diagnostics)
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
        # 单模板极高置信度匹配时提前终止，省去多余模板扫描
        if not args.multi_stamp and len(hits) >= 5 and best_info[0] >= 0.86:
            break

    def is_reliable(c: MatchCandidate) -> bool:
        return bool(c.hits) and (len(c.hits) >= 2 or c.best_info[0] >= min_single_ncc)

    reliable = [c for c in evaluated if is_reliable(c)]

    # 若没有任何图片模板可靠命中，则尝试可选的文字渲染兜底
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

    # 更新整体诊断最佳候选
    overall_best = max(evaluated, key=lambda c: c.rank_score) if evaluated else None

    if not reliable:
        return [], overall_best

    if args.multi_stamp:
        reliable.sort(key=lambda c: c.rank_score, reverse=True)
        return reliable, overall_best

    winner = max(reliable, key=lambda c: c.rank_score)
    return [winner], overall_best


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="多文案半透明白字水印批量去除工具 v3.0（目录隔离 + 自动选模板 + 自动跳过已完成）")
    p.add_argument("input", nargs="?", help="输入图片或文件夹（默认 ./input）")
    p.add_argument("--stamp", help="强制只使用某一张模板图（不填则自动遍历 ./stamps）")
    p.add_argument("--stamps-dir", help="多模板目录（默认 ./stamps）")
    p.add_argument("-o", "--output", help="成品输出目录或单图输出路径（默认 ./output）")
    p.add_argument("--debug-dir", help="调试图输出目录（默认 ./debug，与 output 隔离）")
    p.add_argument("-t", "--texts", help="可选文字兜底，多个文案用逗号分隔，例如：\"示例水印A,示例水印B\"")
    p.add_argument("--font", help="文字兜底模式自定义字体路径")
    p.add_argument("--font-index", type=int, default=0)
    p.add_argument("--angle", type=float, default=25.0, help="文字兜底估计倾角（默认 25°）")
    p.add_argument("--angle-range", type=float, default=8.0, help="文字兜底角度半宽（默认 ±8°）")
    p.add_argument("--stamp-angle-search", type=float, default=16.0, help="模板角度搜索半宽（默认 ±16°）")
    p.add_argument("--min-scale", type=float, default=0.35, help="模板最小缩放比例（默认 0.35）")
    p.add_argument("--max-scale", type=float, default=2.50, help="模板最大缩放比例（默认 2.50）")
    p.add_argument("--min-size", type=int, default=16, help="文字兜底最小字号")
    p.add_argument("--max-size", type=int, default=42, help="文字兜底最大字号")
    p.add_argument("--thresh", type=float, default=0.45, help="常规命中 NCC 阈值（默认 0.45）")
    p.add_argument("--edge-thresh", type=float, default=0.40, help="边缘截断水印 Masked NCC 阈值（默认 0.40）")
    p.add_argument("--multi-stamp", action="store_true", help="允许同一张图同时去除多个不同模板的水印")
    p.add_argument("--no-grid", action="store_true", help="关闭规则晶格外推补全")
    p.add_argument("--no-edge-scan", action="store_true", help="关闭非网格边缘扩边扫描")
    p.add_argument("--mask-thr", type=float, default=0.13, help="笔画修补掩膜阈值（默认 0.13，更小覆盖更多光晕）")
    p.add_argument("--dilate", type=int, default=2, help="笔画修补掩膜膨胀次数（默认 2）")
    p.add_argument("--close-k", type=int, default=3, help="笔画修补掩膜闭运算核大小（默认 3，0 为关闭）")
    p.add_argument("--alpha", type=float, default=None, help="auto 模式下手动锁定不透明度")
    p.add_argument("--mode", choices=["inpaint", "auto"], default="inpaint",
                   help="inpaint=统一窄笔画修补（搭配 lama 最稳，默认）；auto=先尝试带残差自检的逆混合")
    p.add_argument("--cleanup", choices=["lama", "telea", "none"], default="lama", help="修补后端（默认 lama）")
    p.add_argument("--overwrite", action="store_true", help="覆盖 output/ 里已存在的同名成品")
    p.add_argument("--copy-unmatched", action="store_true", help="将未匹配（无水印）的原图原样复制到 output/（保留原格式与字节）")
    p.add_argument("--debug", action="store_true", help="在 debug/ 中输出标注框与模板提取图")
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    base_dir = Path.cwd()

    in_path = Path(clean_path_str(args.input)) if args.input else (base_dir / "input")
    out_arg = Path(clean_path_str(args.output)) if args.output else (base_dir / "output")
    stamps_dir = Path(clean_path_str(args.stamps_dir)) if args.stamps_dir else (base_dir / "stamps")
    debug_dir = Path(clean_path_str(args.debug_dir)) if args.debug_dir else (base_dir / "debug")

    # 零参数首次运行时自动初始化目录结构
    if not args.input and not in_path.exists():
        in_path.mkdir(parents=True, exist_ok=True)
        stamps_dir.mkdir(parents=True, exist_ok=True)
        out_arg.mkdir(parents=True, exist_ok=True)
        print(f"[初始化] 已创建工作目录：{in_path.name}/、{stamps_dir.name}/、{out_arg.name}/")
        print("请把待处理原图放进 input/，把每种水印的暗底截图放进 stamps/，再重新运行本脚本。")
        return 0

    if not in_path.exists():
        print(f"[错误] 输入路径不存在: {in_path}")
        return 1

    stamps = collect_stamps(args, base_dir)
    fallback_texts = parse_texts_arg(args.texts)
    font_info = (args.font, args.font_index) if args.font else find_default_font()

    if not stamps and not fallback_texts:
        stamps_dir.mkdir(parents=True, exist_ok=True)
        print(f"[错误] 在 {stamps_dir} 中未找到任何模板图，且未指定 -t/--texts。")
        print("请为每种水印文案截取一张暗背景清晰样本放入 stamps/，或使用 -t \"文案A,文案B\"。")
        return 1

    single_file_out = in_path.is_file() and out_arg.suffix.lower() in IMAGE_EXTS
    out_dir = out_arg.parent if single_file_out else out_arg
    exclude_dirs = [stamps_dir, debug_dir]
    if not in_path.is_file() and out_dir.resolve() != in_path.resolve():
        exclude_dirs.append(out_dir)

    images = collect_images(in_path, exclude_dirs)
    if not images:
        print(f"[提示] 在 {in_path} 中未找到待处理图片。")
        return 0

    # 开启 --debug 时，将各模板提取结果统一保存在 debug/_stamps/（不污染 output/）
    if args.debug and stamps:
        st_dbg_dir = debug_dir / "_stamps"
        for st in stamps:
            imwrite_unicode(st_dbg_dir / f"{st.name}_extracted.png", np.clip(st.mask * 255.0, 0, 255).astype(np.uint8))

    same_dir_mode = (not in_path.is_file()) and (out_dir.resolve() == in_path.resolve())
    lama_box: List[object] = [None]
    skipped_cnt = 0
    matched_stats: Dict[str, int] = {}
    unmatched_records: List[Tuple[str, str]] = []

    print(f"\n开始处理：共 {len(images)} 张图片 | 模板数：{len(stamps)} | 输出：{out_arg} | 模式：{args.mode}/{args.cleanup}\n")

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
            print(f"[{idx}/{len(images)}] [跳过] {rel_key}（output 中已存在，加 --overwrite 可重跑）")
            skipped_cnt += 1
            continue

        img = imread_unicode(img_path)
        if img is None:
            print(f"[{idx}/{len(images)}] [跳过] 无法读取: {rel_key}")
            skipped_cnt += 1
            continue

        H, W = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hp_cache: Dict[float, np.ndarray] = {}

        selected, best_overall = select_candidates_for_image(
            gray, stamps, fallback_texts, font_info, args, hp_cache
        )

        if not selected:
            diag = "无可用候选"
            if best_overall is not None:
                b_sc, b_val, b_ang, b_loc, b_wh = best_overall.best_info
                diag = f"最高分={best_overall.label} NCC={b_sc:.3f} scale/fs={b_val:.2f} da={b_ang:+.1f}°"
                if args.debug and b_sc > 0 and b_wh[0] > 0:
                    vis_u = img.copy()
                    cv2.rectangle(vis_u, b_loc, (b_loc[0] + b_wh[0], b_loc[1] + b_wh[1]), (0, 255, 255), 2)
                    cv2.putText(vis_u, f"best {best_overall.label} {b_sc:.2f}",
                                (max(2, b_loc[0]), max(14, b_loc[1] - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
                    imwrite_unicode(dbg_path, vis_u)
            if args.copy_unmatched and not same_dir_mode and not single_file_out:
                copy_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(img_path, copy_path)
                print(f"[{idx}/{len(images)}] [未匹配-已复制] {rel_key} | {diag} -> {copy_path}")
            else:
                print(f"[{idx}/{len(images)}] [未匹配] {rel_key} | {diag}")
            unmatched_records.append((rel_key, diag))
            continue

        # 对选中的每个模板分别补全晶格与边缘截断，并按中心去重合并
        all_hits: List[Tuple[str, Hit]] = []
        used_labels: List[str] = []
        grid_total, edge_total = 0, 0
        for cand in selected:
            used_labels.append(cand.label)
            matched_stats[cand.label] = matched_stats.get(cand.label, 0) + 1
            if cand.stamp_obj is not None:
                # 记忆本模板最佳尺寸/角度，加速后续同风格图片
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

        # 多模板合并时避免重复框叠在同一位置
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

        for lbl_name, (sc, x, y, tpl, _, _, src_tag) in all_hits:
            th, tw = tpl.shape
            rx1, ry1 = max(0, x - 4), max(0, y - 4)
            rx2, ry2 = min(W, x + tw + 4), min(H, y + th + 4)
            if rx2 <= rx1 or ry2 <= ry1:
                continue

            if args.mode == "inpaint":
                accepted, rest = False, None
                _, _, sm, a_used = refine_and_unblend_patch(
                    img, x, y, tpl, args.alpha, build_mask_only=True,
                    mask_thr=args.mask_thr, dilate_iter=args.dilate, close_k=args.close_k,
                )
            else:
                accepted, rest, sm, a_used = refine_and_unblend_patch(
                    img, x, y, tpl, args.alpha,
                    mask_thr=args.mask_thr, dilate_iter=args.dilate, close_k=args.close_k,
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
            out_u8 = inpaint_region(out_u8, repair_mask, args.cleanup, lama_box)

        imwrite_unicode(out_path, out_u8)
        if args.debug:
            imwrite_unicode(dbg_path, vis)

        lbl_str = "+".join(used_labels)
        print(
            f"[{idx}/{len(images)}] [完成] {rel_key} | 模板={lbl_str} | "
            f"命中={len(all_hits)} (晶格+{grid_total}, 边缘+{edge_total}) | "
            f"逆混合={ok_cnt}, 修补={inp_cnt} -> {out_path}"
        )

    # 输出未匹配清单（方便补截新水印模板）
    if not single_file_out:
        unmatched_log = out_dir / "_unmatched.txt"
        if unmatched_records:
            out_dir.mkdir(parents=True, exist_ok=True)
            with open(unmatched_log, "w", encoding="utf-8") as f:
                for name, diag in unmatched_records:
                    f.write(f"{name}\t{diag}\n")
        elif unmatched_log.exists():
            unmatched_log.unlink()

    print("\n=== 批处理汇总 ===")
    print(f"总计：{len(images)} 张 | 跳过：{skipped_cnt} 张 | 成功：{sum(matched_stats.values()) if not args.multi_stamp else len(images) - skipped_cnt - len(unmatched_records)} 张 | 未匹配：{len(unmatched_records)} 张")
    if matched_stats:
        print("模板命中统计：" + ", ".join(f"{k}={v}张" for k, v in sorted(matched_stats.items(), key=lambda t: -t[1])))
    if unmatched_records and not single_file_out:
        print(f"未匹配清单已写入：{out_dir / '_unmatched.txt'}（补充新截图到 stamps/ 后直接重跑即可，已完成的会自动跳过）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
