#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
漏检水印点选补刀工具 (fix_missed_gui.py v1.2)

针对「边缘截断水印削不干净、高反差竖框/金属杆处出现白色锯齿涂抹」的升级修复：
  1. 画布四周外扩边距（默认 120px）：允许鼠标和黄色模板预览自由拖出图片边界，
     可将完整模板中心精确对齐到被画幅截断的边缘水印真实中心；
  2. 新增画面无损放大与平移（I/O 缩放、中键拖拽或方向键平移、0 键复位），
     配合边框外扩可 1~2px 级看清贴边细笔画；
  3. 掩码外扩升级（dilate 支持 0~6，默认 3px）+ 形态学闭运算（C 键开关，默认 ON）：
     彻底包住 WebP 压缩带来的淡白抗锯齿光晕与笔画小缝隙，防止 LaMa 把白边当背景往黑框/金属杆里抹；
  4. 新增画笔模式切换（B 键在圆笔刷 FREE / 矩形框 RECT 间切换），遇到竖直镜框/横条交叉处可一键框盖；
  5. 边缘裁剪修补优化：当掩码触碰画幅边缘时，同步对图像与掩码做边界外延填充（BORDER_REPLICATE），
     避免 LaMa 把贴边白字外轮廓反射回图内产生渗色；
  6. 仍保持：1:1 局部裁剪送入 LaMa（不缩放整图）、仅修改 mask>0 像素、多步撤销（Z）、切换模板（[/]）。

基础依赖：pip install opencv-python numpy pillow
可选依赖：pip install simple-lama-inpainting（推荐，PyTorch <= 2.15）

常用命令：
  # 零参数运行：自动打开 ./output 逐张补刀，加载 ./stamps，按 S 原地保存覆盖
  python fix_missed_gui.py

  # 只补指定图片并指定干净模板（如 example_stamp.png）
  python fix_missed_gui.py ./output/photo.png --stamp ./stamps/example_stamp.png

  # 另存为 *_fixed.png，不覆盖原文件
  python fix_missed_gui.py ./input/photo.jpg --stamp ./stamps/example_stamp.png --save-copy

  # 临时改用 OpenCV Telea（不加载 LaMa）
  python fix_missed_gui.py --cleanup telea
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
WIN_NAME = "Watermark Click-Fix v1.2 | L:Stamp R:Brush B:Mode I/O:Zoom C:Close D:Dilate S:Save"


@dataclass
class StampTemplate:
    name: str
    path: Path
    mask: np.ndarray
    desc: str
    fill_ratio: float


# ---------------------------------------------------------------------------
# 基础 IO 与模板提取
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


def signed_highpass(gray: np.ndarray, sigma: float = 5.0) -> np.ndarray:
    g = gray.astype(np.float32)
    return g - cv2.GaussianBlur(g, (0, 0), sigma)


def build_padded_hp(m: np.ndarray, sigma: float) -> np.ndarray:
    p = max(8, int(round(sigma * 3.0)))
    mp = cv2.copyMakeBorder(m.astype(np.float32), p, p, p, p, cv2.BORDER_CONSTANT, value=0.0)
    hp = mp - cv2.GaussianBlur(mp, (0, 0), sigma)
    return hp[p:-p, p:-p]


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
            return StampTemplate(stamp_path.stem, stamp_path, m, f"raw={raw_shape} (RGBA)", float((m > 0.14).mean()))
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
        raise ValueError(f"模板对比度过低: {stamp_path.name}")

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
        raise ValueError(f"提取的有效区域过小: {stamp_path.name}")
    return StampTemplate(stamp_path.stem, stamp_path, m, f"raw={raw_shape} ({mode})", float((m > 0.14).mean()))


# ---------------------------------------------------------------------------
# 模板变换、掩码膨胀闭合、防跑偏对齐、边缘安全裁剪修补
# ---------------------------------------------------------------------------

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
    """
    将软模板转为贴合笔画的二值掩码：
      - 外扩 dilate_px 像素以包住 WebP 压缩带来的淡白抗锯齿光晕；
      - 开启 morph_close 时用闭运算弥合窄缝隙，避免在黑框/金属杆上残留零碎白边导致 LaMa 渗色。
    """
    m = (tpl > thr).astype(np.uint8) * 255
    if dilate_px > 0:
        # 留足边距，确保膨胀轮廓不被模板画布四边切平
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
    """在点击坐标 (cx, cy)（允许在画幅外）附近 ±snap_radius 内用带符号高通 Masked NCC 微调对齐。"""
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
    stamp: np.ndarray,
    min_scale: float = 0.35,
    max_scale: float = 2.00,
    angle_search: float = 12.0,
) -> Tuple[bool, float, float, float]:
    """在当前图中快速估计模板的最佳 (scale, angle)（用于按 F 一键匹配尺寸）。"""
    H, W = img_gray.shape
    hp_cache = {}
    best_sc, best_s, best_a = -1.0, 1.0, 0.0

    def eval_one(s: float, a: float) -> float:
        tpl = transform_stamp(stamp, s, a)
        th, tw = tpl.shape
        if th >= H - 4 or tw >= W - 4 or tw < 24 or th < 12:
            return -1.0
        sigma = float(np.clip(th * 0.14, 2.5, 10.0))
        key = round(sigma * 2.0) / 2.0
        if key not in hp_cache:
            hp_cache[key] = signed_highpass(img_gray, sigma=key)
        tpl_hp = build_padded_hp(tpl, sigma=sigma)
        if float(np.std(tpl_hp)) < 1e-5:
            return -1.0
        res = cv2.matchTemplate(hp_cache[key], tpl_hp, cv2.TM_CCOEFF_NORMED)
        return float(cv2.minMaxLoc(res)[1])

    for s in np.geomspace(max(0.20, min_scale), max(min_scale + 0.05, max_scale), 20):
        sc = eval_one(float(s), 0.0)
        if sc > best_sc:
            best_sc, best_s, best_a = sc, float(s), 0.0

    if best_sc < 0.55 and angle_search > 0:
        for s in (best_s * 0.90, best_s, best_s * 1.10):
            for a in np.arange(-angle_search, angle_search + 0.1, 3.0):
                if abs(a) < 0.5:
                    continue
                sc = eval_one(float(s), float(a))
                if sc > best_sc:
                    best_sc, best_s, best_a = sc, float(s), float(a)

    return (best_sc >= 0.36), best_s, best_a, best_sc


def paste_mask_at_center(mask_canvas: np.ndarray, patch_mask: np.ndarray, cx: int, cy: int) -> int:
    """将二值 patch_mask 以 (cx, cy)（允许负值或超出画幅）为中心叠加到 mask_canvas。"""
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


def inpaint_masked_crop(
    img_bgr: np.ndarray,
    mask_u8: np.ndarray,
    method: str,
    lama_box: List[object],
    context_pad: int = 192,
    min_crop: int = 512,
    edge_pad: int = 32,
) -> np.ndarray:
    """
    围绕 mask 裁出 1:1 局部图块送入 LaMa/Telea（不缩放整图）。
    当掩码触碰画幅四边时，对图像和掩码同步执行 BORDER_REPLICATE 外延填充，
    确保贴边水印向外顺畅延续修补，不会把边界残余白字反拉回图内。
    """
    ys, xs = np.where(mask_u8 > 0)
    if len(xs) == 0:
        return img_bgr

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

    # 对触及原图边缘且该边存在掩码像素的方向做 REPLICATE 外延，防边缘渗色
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
            if lama_box[0] is None:
                from simple_lama_inpainting import SimpleLama
                lama_box[0] = SimpleLama()
                print("[修复] 已加载 SimpleLama 模型（后续点击直接复用）")
            pil_i = Image.fromarray(cv2.cvtColor(work_img, cv2.COLOR_BGR2RGB))
            pil_m = Image.fromarray(work_mask).convert("L")
            out_pil = lama_box[0](pil_i, pil_m)
            out_arr = cv2.cvtColor(np.array(out_pil), cv2.COLOR_RGB2BGR)
            repaired_crop = out_arr[pt:pt + crop_h, pl:pl + crop_w]
        except Exception as e:
            print(f"[提示] LaMa 不可用 ({e})，本次回退到 OpenCV Telea。")

    if repaired_crop is None:
        tmp_rep = cv2.inpaint(work_img, work_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
        repaired_crop = tmp_rep[pt:pt + crop_h, pl:pl + crop_w]

    out = img_bgr.copy()
    sub_out = out[cy1:cy2, cx1:cx2]
    m_bool = crop_mask > 0
    sub_out[m_bool] = repaired_crop[m_bool]
    return out


# ---------------------------------------------------------------------------
# 交互式 GUI 控制器（带外扩边距 + 放大平移 + 矩形/圆笔刷）
# ---------------------------------------------------------------------------

def get_wheel_delta(flags: int) -> int:
    if hasattr(cv2, "getMouseWheelDelta"):
        try:
            return int(cv2.getMouseWheelDelta(flags))
        except Exception:
            pass
    return int(np.int16((flags >> 16) & 0xFFFF))


class ClickFixApp:
    def __init__(
        self,
        images: List[Path],
        stamps: List[StampTemplate],
        args: argparse.Namespace,
        save_copy: bool,
        out_override: Optional[Path],
        base_input_dir: Optional[Path] = None,
    ):
        self.images = images
        self.stamps = stamps
        self.args = args
        self.save_copy = save_copy
        self.out_override = out_override
        self.base_input_dir = base_input_dir
        self.lama_box: List[object] = [None]

        self.img_idx = 0
        self.stamp_idx = 0
        self.scale = float(args.scale)
        self.angle = float(args.angle)
        self.dilate_px = int(args.dilate)
        self.morph_close = not args.no_close
        self.brush_radius = 12
        self.brush_mode = "free"  # "free" or "rect"
        self.auto_snap = not args.no_snap
        self.queue_mode = bool(args.queue)
        self.outer_margin = int(args.margin)

        # 当前图片与撤销状态
        self.orig_img: np.ndarray = np.zeros((1, 1, 3), dtype=np.uint8)
        self.curr_img: np.ndarray = np.zeros((1, 1, 3), dtype=np.uint8)
        self.curr_gray: np.ndarray = np.zeros((1, 1), dtype=np.uint8)
        self.undo_stack: List[np.ndarray] = []
        self.pending_mask: np.ndarray = np.zeros((1, 1), dtype=np.uint8)
        self.dirty = False

        # 视图变换（支持外扩边距 + 任意放大平移）
        self.hud_h = 34
        self.win_w = 960
        self.win_h = 760
        self.base_scale = 1.0
        self.zoom = 1.0
        self.view_cx = 0.0  # 当前视窗中心对应的图像坐标
        self.view_cy = 0.0

        # 交互状态
        self.cursor_img_xy: Optional[Tuple[int, int]] = None
        self.brushing = False
        self.last_brush_pt: Optional[Tuple[int, int]] = None
        self.rect_start_pt: Optional[Tuple[int, int]] = None
        self.rect_curr_pt: Optional[Tuple[int, int]] = None
        self._brush_tmp: Optional[np.ndarray] = None
        self.panning = False
        self.pan_start_disp: Tuple[int, int] = (0, 0)
        self.pan_start_view: Tuple[float, float] = (0.0, 0.0)
        self.status_msg = "Ready"

        # 模板缓存
        self._cache_key: Optional[Tuple[int, float, float, int, bool]] = None
        self._cached_tpl: np.ndarray = np.zeros((1, 1), dtype=np.float32)
        self._cached_mask: np.ndarray = np.zeros((1, 1), dtype=np.uint8)
        self._cached_contours: List[np.ndarray] = []

        self.load_image(0)

    def _effective_scale(self) -> float:
        return self.base_scale * self.zoom

    def _get_save_path(self, img_path: Path) -> Path:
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

    def _get_current_stamp_assets(self) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        key = (self.stamp_idx, round(self.scale, 3), round(self.angle, 1), self.dilate_px, self.morph_close)
        if key != self._cache_key:
            st = self.stamps[self.stamp_idx]
            tpl = transform_stamp(st.mask, self.scale, self.angle)
            bmask = stamp_to_binary_mask(tpl, dilate_px=self.dilate_px, thr=0.14, morph_close=self.morph_close)
            cnts, _ = cv2.findContours(bmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            self._cached_tpl = tpl
            self._cached_mask = bmask
            self._cached_contours = cnts
            self._cache_key = key
        return self._cached_tpl, self._cached_mask, self._cached_contours

    def reset_view(self) -> None:
        H, W = self.curr_img.shape[:2]
        m = self.outer_margin
        total_w = W + 2 * m
        total_h = H + 2 * m
        sx = self.args.max_win_w / float(max(total_w, 1))
        sy = max(240, self.args.max_win_h - self.hud_h) / float(max(total_h, 1))
        self.base_scale = min(1.0, sx, sy)
        self.zoom = 1.0
        self.win_w = max(860, min(self.args.max_win_w, int(round(total_w * self.base_scale))))
        self.win_h = max(320, min(self.args.max_win_h - self.hud_h, int(round(total_h * self.base_scale))))
        self.view_cx = W / 2.0
        self.view_cy = H / 2.0

    def _clamp_view_center(self) -> None:
        H, W = self.curr_img.shape[:2]
        m = self.outer_margin
        self.view_cx = float(np.clip(self.view_cx, -m, W + m))
        self.view_cy = float(np.clip(self.view_cy, -m, H + m))

    def load_image(self, idx: int) -> None:
        self.img_idx = idx % len(self.images)
        p = self.images[self.img_idx]
        img = imread_unicode(p)
        if img is None:
            raise RuntimeError(f"无法读取图片: {p}")
        self.orig_img = img
        self.curr_img = img.copy()
        self.curr_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        self.undo_stack.clear()
        self.pending_mask = np.zeros(img.shape[:2], dtype=np.uint8)
        self._brush_tmp = None
        self.rect_start_pt = None
        self.rect_curr_pt = None
        self.dirty = False
        self.reset_view()
        self.status_msg = f"Loaded {img.shape[1]}x{img.shape[0]}"
        print(f"\n[{self.img_idx + 1}/{len(self.images)}] 打开: {p} ({img.shape[1]}x{img.shape[0]}, margin={self.outer_margin}px)")

    def _disp_to_img_xy(self, dx: int, dy: int, allow_outside: bool = True) -> Optional[Tuple[int, int]]:
        if dy < self.hud_h:
            return None
        H, W = self.curr_img.shape[:2]
        s = self._effective_scale()
        ix = int(round(self.view_cx + (dx - self.win_w / 2.0) / s))
        iy = int(round(self.view_cy + ((dy - self.hud_h) - self.win_h / 2.0) / s))
        if allow_outside:
            m = self.outer_margin
            if -m <= ix <= W + m and -m <= iy <= H + m:
                return ix, iy
            return None
        if 0 <= ix < W and 0 <= iy < H:
            return ix, iy
        return None

    def _img_to_disp_xy(self, ix: float, iy: float) -> Tuple[int, int]:
        s = self._effective_scale()
        dx = int(round((ix - self.view_cx) * s + self.win_w / 2.0))
        dy = int(round((iy - self.view_cy) * s + self.win_h / 2.0 + self.hud_h))
        return dx, dy

    def _clamp_to_img(self, pt: Tuple[int, int]) -> Tuple[int, int]:
        H, W = self.curr_img.shape[:2]
        return int(np.clip(pt[0], 0, W - 1)), int(np.clip(pt[1], 0, H - 1))

    def _apply_mask_repair(self, mask_u8: np.ndarray, desc: str) -> None:
        if int(np.count_nonzero(mask_u8)) == 0:
            return
        self.undo_stack.append(self.curr_img.copy())
        if len(self.undo_stack) > 30:
            self.undo_stack.pop(0)
        self.curr_img = inpaint_masked_crop(
            self.curr_img, mask_u8, self.args.cleanup, self.lama_box
        )
        self.curr_gray = cv2.cvtColor(self.curr_img, cv2.COLOR_BGR2GRAY)
        self.dirty = True
        self.status_msg = f"Healed ({desc}) | Undo={len(self.undo_stack)}"

    def handle_stamp_click(self, ix: int, iy: int) -> None:
        tpl, bmask, _ = self._get_current_stamp_assets()
        tx, ty = ix, iy
        if self.auto_snap:
            tx, ty, snapped, n0, n1 = snap_center_locally(
                self.curr_gray, tpl, ix, iy, snap_radius=self.args.snap_radius
            )
            if snapped:
                snap_info = f"对齐偏移=({tx - ix:+d},{ty - iy:+d})px, NCC {n0:.2f}->{n1:.2f}"
            else:
                snap_info = f"保持点击坐标 (click NCC={n0:.2f}, max={n1:.2f})"
        else:
            snap_info = "Snap=OFF，直接按点击位置落章"

        if self.queue_mode:
            cnt = paste_mask_at_center(self.pending_mask, bmask, tx, ty)
            print(f"  [队列+] 模板={self.stamps[self.stamp_idx].name} center=({tx},{ty}) | {snap_info} | 掩码像素+{cnt}")
            self.status_msg = f"Queued stamp ({tx},{ty}) - press SPACE"
        else:
            tmp_mask = np.zeros(self.curr_img.shape[:2], dtype=np.uint8)
            cnt = paste_mask_at_center(tmp_mask, bmask, tx, ty)
            if cnt == 0:
                self.status_msg = "Click too far outside image"
                return
            print(
                f"  [修补] 模板={self.stamps[self.stamp_idx].name} center=({tx},{ty}) "
                f"s={self.scale:.2f} a={self.angle:+.1f} d={self.dilate_px} close={self.morph_close} | "
                f"{snap_info} | pixels={cnt}"
            )
            self._apply_mask_repair(tmp_mask, f"stamp {self.stamps[self.stamp_idx].name}")

    def flush_pending_mask(self) -> None:
        px = int(np.count_nonzero(self.pending_mask))
        if px == 0:
            self.status_msg = "Queue is empty"
            return
        print(f"  [执行队列] 修复像素={px}")
        mask_copy = self.pending_mask.copy()
        self.pending_mask.fill(0)
        self._apply_mask_repair(mask_copy, f"queue {px}px")

    def undo(self) -> None:
        if int(np.count_nonzero(self.pending_mask)) > 0:
            self.pending_mask.fill(0)
            self.status_msg = "Cleared pending queue mask"
            print("  [撤销] 已清空尚未执行的队列掩码")
            return
        if not self.undo_stack:
            self.status_msg = "Nothing to undo"
            return
        self.curr_img = self.undo_stack.pop()
        self.curr_gray = cv2.cvtColor(self.curr_img, cv2.COLOR_BGR2GRAY)
        self.dirty = len(self.undo_stack) > 0
        self.status_msg = f"Undo ok | left={len(self.undo_stack)}"
        print(f"  [撤销] 已回退 1 步（剩余可撤销 {len(self.undo_stack)} 步）")

    def save_current(self) -> bool:
        p = self.images[self.img_idx]
        out_p = self._get_save_path(p)
        ok = imwrite_unicode(out_p, self.curr_img)
        if ok:
            self.dirty = False
            self.status_msg = f"Saved: {out_p.name}"
            print(f"  [已保存] {out_p}")
        else:
            self.status_msg = f"SAVE FAILED: {out_p.name}"
            print(f"  [错误] 保存失败: {out_p}")
        return ok

    def change_zoom(self, factor: float) -> None:
        new_z = float(np.clip(self.zoom * factor, 1.0, 6.0))
        if abs(new_z - self.zoom) < 1e-4:
            return
        if self.cursor_img_xy is not None:
            # 以鼠标所在点为锚缩放，方便直接凑近看贴边像素
            anchor_x, anchor_y = self.cursor_img_xy
            old_s = self._effective_scale()
            self.zoom = new_z
            new_s = self._effective_scale()
            ratio = old_s / max(new_s, 1e-6)
            self.view_cx = anchor_x + (self.view_cx - anchor_x) * ratio
            self.view_cy = anchor_y + (self.view_cy - anchor_y) * ratio
        else:
            self.zoom = new_z
        self._clamp_view_center()
        self.status_msg = f"Zoom = {self.zoom:.2f}x"

    def _draw_rect_to_mask(self, mask: np.ndarray, p1: Tuple[int, int], p2: Tuple[int, int]) -> None:
        c1 = self._clamp_to_img(p1)
        c2 = self._clamp_to_img(p2)
        x1, x2 = min(c1[0], c2[0]), max(c1[0], c2[0])
        y1, y2 = min(c1[1], c2[1]), max(c1[1], c2[1])
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)

    def on_mouse(self, event: int, x: int, y: int, flags: int, _param) -> None:
        if event == cv2.EVENT_MBUTTONDOWN:
            self.panning = True
            self.pan_start_disp = (x, y)
            self.pan_start_view = (self.view_cx, self.view_cy)
            return

        if event == cv2.EVENT_MOUSEMOVE and self.panning:
            s = self._effective_scale()
            self.view_cx = self.pan_start_view[0] - (x - self.pan_start_disp[0]) / max(s, 1e-6)
            self.view_cy = self.pan_start_view[1] - (y - self.pan_start_disp[1]) / max(s, 1e-6)
            self._clamp_view_center()
            return

        if event == cv2.EVENT_MBUTTONUP:
            self.panning = False
            return

        pt = self._disp_to_img_xy(x, y, allow_outside=True)
        self.cursor_img_xy = pt

        if event == cv2.EVENT_MOUSEWHEEL:
            delta = get_wheel_delta(flags)
            if delta == 0:
                return
            step_up = delta > 0
            if flags & cv2.EVENT_FLAG_ALTKEY:
                self.change_zoom(1.25 if step_up else 0.8)
            elif flags & cv2.EVENT_FLAG_SHIFTKEY:
                self.brush_radius = int(np.clip(self.brush_radius + (2 if step_up else -2), 3, 60))
                self.status_msg = f"Brush radius = {self.brush_radius}px"
            else:
                factor = (1.02 if step_up else 0.98) if (flags & cv2.EVENT_FLAG_CTRLKEY) else (1.05 if step_up else 0.95)
                self.scale = float(np.clip(self.scale * factor, 0.15, 4.0))
                self.status_msg = f"Scale = {self.scale:.2f}x"
            return

        if event == cv2.EVENT_LBUTTONDOWN and pt is not None:
            self.handle_stamp_click(pt[0], pt[1])
            return

        if event == cv2.EVENT_RBUTTONDOWN and pt is not None:
            cpt = self._clamp_to_img(pt)
            self.brushing = True
            if self.brush_mode == "rect":
                self.rect_start_pt = cpt
                self.rect_curr_pt = cpt
            else:
                self.last_brush_pt = cpt
                if not self.queue_mode:
                    self._brush_tmp = np.zeros(self.curr_img.shape[:2], dtype=np.uint8)
                    cv2.circle(self._brush_tmp, cpt, self.brush_radius, 255, -1)
                else:
                    cv2.circle(self.pending_mask, cpt, self.brush_radius, 255, -1)
            return

        if event == cv2.EVENT_MOUSEMOVE and self.brushing and pt is not None:
            cpt = self._clamp_to_img(pt)
            if self.brush_mode == "rect":
                self.rect_curr_pt = cpt
            else:
                target = self.pending_mask if self.queue_mode else self._brush_tmp
                if target is not None:
                    if self.last_brush_pt is not None:
                        cv2.line(target, self.last_brush_pt, cpt, 255, thickness=self.brush_radius * 2)
                    cv2.circle(target, cpt, self.brush_radius, 255, -1)
                self.last_brush_pt = cpt
            return

        if event == cv2.EVENT_RBUTTONUP and self.brushing:
            self.brushing = False
            if self.brush_mode == "rect" and self.rect_start_pt is not None and self.rect_curr_pt is not None:
                p1, p2 = self.rect_start_pt, self.rect_curr_pt
                self.rect_start_pt = None
                self.rect_curr_pt = None
                if self.queue_mode:
                    self._draw_rect_to_mask(self.pending_mask, p1, p2)
                    self.status_msg = "Rect queued - press SPACE to heal"
                else:
                    tmp = np.zeros(self.curr_img.shape[:2], dtype=np.uint8)
                    self._draw_rect_to_mask(tmp, p1, p2)
                    cnt = int(np.count_nonzero(tmp))
                    if cnt > 0:
                        print(f"  [矩形修补] pixels={cnt}")
                        self._apply_mask_repair(tmp, f"rect {cnt}px")
            else:
                self.last_brush_pt = None
                if not self.queue_mode and self._brush_tmp is not None:
                    cnt = int(np.count_nonzero(self._brush_tmp))
                    tmp_m = self._brush_tmp
                    self._brush_tmp = None
                    if cnt > 0:
                        print(f"  [画笔修补] pixels={cnt}, r={self.brush_radius}px")
                        self._apply_mask_repair(tmp_m, f"brush {cnt}px")
                elif self.queue_mode:
                    self.status_msg = "Brush queued - press SPACE to heal"

    def render_frame(self) -> np.ndarray:
        H, W = self.curr_img.shape[:2]
        frame = np.full((self.win_h + self.hud_h, self.win_w, 3), 30, dtype=np.uint8)

        # 计算图像在窗口内的映射矩形并只重采样可见交集（防放大时爆内存）
        s = self._effective_scale()
        top_left_x = self.win_w / 2.0 - self.view_cx * s
        top_left_y = self.win_h / 2.0 - self.view_cy * s

        # 先构建当前图像叠加层
        vis = self.curr_img.copy()
        overlay_mask = self.pending_mask
        if self.brushing and not self.queue_mode and self._brush_tmp is not None:
            overlay_mask = cv2.bitwise_or(overlay_mask, self._brush_tmp)
        if int(np.count_nonzero(overlay_mask)) > 0:
            m_b = overlay_mask > 0
            vis[m_b] = np.clip(vis[m_b].astype(np.float32) * 0.45 + np.array([40, 220, 40]) * 0.55, 0, 255).astype(np.uint8)

        # 计算屏幕裁剪交集
        vx1_f, vy1_f = top_left_x, top_left_y
        vx2_f, vy2_f = top_left_x + W * s, top_left_y + H * s
        dx1 = max(0, int(np.floor(vx1_f)))
        dy1 = max(0, int(np.floor(vy1_f)))
        dx2 = min(self.win_w, int(np.ceil(vx2_f)))
        dy2 = min(self.win_h, int(np.ceil(vy2_f)))

        view_area = frame[self.hud_h:self.hud_h + self.win_h, :]
        if dx2 > dx1 and dy2 > dy1:
            ix1 = max(0, int(np.floor((dx1 - vx1_f) / s)))
            iy1 = max(0, int(np.floor((dy1 - vy1_f) / s)))
            ix2 = min(W, int(np.ceil((dx2 - vx1_f) / s)))
            iy2 = min(H, int(np.ceil((dy2 - vy1_f) / s)))
            if ix2 > ix1 and iy2 > iy1:
                sub = vis[iy1:iy2, ix1:ix2]
                # 目标位置
                tx1 = max(0, int(round(vx1_f + ix1 * s)))
                ty1 = max(0, int(round(vy1_f + iy1 * s)))
                tx2 = min(self.win_w, int(round(vx1_f + ix2 * s)))
                ty2 = min(self.win_h, int(round(vy1_f + iy2 * s)))
                if tx2 > tx1 and ty2 > ty1:
                    interp = cv2.INTER_NEAREST if s >= 2.0 else (cv2.INTER_LINEAR if s > 1.0 else cv2.INTER_AREA)
                    view_area[ty1:ty2, tx1:tx2] = cv2.resize(sub, (tx2 - tx1, ty2 - ty1), interpolation=interp)

        # 用细灰框标出真实图片边界，方便在边距区域直观对齐截断水印
        bx1, by1 = int(round(vx1_f)), int(round(vy1_f))
        bx2, by2 = int(round(vx2_f)) - 1, int(round(vy2_f)) - 1
        cv2.rectangle(view_area, (bx1, by1), (bx2, by2), (120, 120, 120), 1)

        # 实时绘制矩形框选预览
        if self.brushing and self.brush_mode == "rect" and self.rect_start_pt is not None and self.rect_curr_pt is not None:
            r1 = self._img_to_disp_xy(self.rect_start_pt[0], self.rect_start_pt[1])
            r2 = self._img_to_disp_xy(self.rect_curr_pt[0], self.rect_curr_pt[1])
            cv2.rectangle(frame, r1, r2, (40, 220, 40), 2)

        # 在完整画幅（含四周外扩边距！）上绘制黄色模板轮廓预览
        if self.cursor_img_xy is not None and not self.brushing and not self.panning:
            ix, iy = self.cursor_img_xy
            _, bmask, cnts = self._get_current_stamp_assets()
            ph, pw = bmask.shape
            ox = ix - pw / 2.0
            oy = iy - ph / 2.0
            shifted = []
            for c in cnts:
                pts = c.astype(np.float32)
                pts[:, :, 0] = (pts[:, :, 0] + ox - self.view_cx) * s + self.win_w / 2.0
                pts[:, :, 1] = (pts[:, :, 1] + oy - self.view_cy) * s + self.win_h / 2.0 + self.hud_h
                shifted.append(np.round(pts).astype(np.int32))
            cv2.drawContours(frame, shifted, -1, (0, 255, 255), 1, cv2.LINE_AA)
            c_dx, c_dy = self._img_to_disp_xy(ix, iy)
            if c_dy >= self.hud_h:
                cv2.drawMarker(frame, (c_dx, c_dy), (0, 255, 255), cv2.MARKER_CROSS, 10, 1)

        # 顶部 ASCII 状态栏（不遮挡图像区域）
        frame[0:self.hud_h, :] = 26
        st_name = self.stamps[self.stamp_idx].name.encode("ascii", errors="replace").decode("ascii")
        dirty_tag = "*" if self.dirty else ""
        mode_tag = "Q" if self.queue_mode else "I"
        snap_tag = "ON" if self.auto_snap else "OFF"
        close_tag = "ON" if self.morph_close else "OFF"
        hud_line = (
            f"[{self.img_idx + 1}/{len(self.images)}]{dirty_tag} "
            f"tpl:{st_name} s:{self.scale:.2f} a:{self.angle:+.0f} d:{self.dilate_px} cl:{close_tag} "
            f"br:{self.brush_mode}({self.brush_radius}) z:{self.zoom:.1f}x sn:{snap_tag} {mode_tag} | {self.status_msg}"
        )
        cv2.putText(frame, hud_line, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
        return frame

    def run(self) -> int:
        print("\n=== 操作说明 (v1.2 边缘增强版) ===")
        print("  左键点击   : 盖章对齐并修补（允许直接点在灰边框外侧来对齐边缘截断水印！）")
        print("  右键拖拽   : 圆笔刷涂抹（B 键可切换为 RECT 矩形框选，专治竖框/金属杆残留）")
        print("  滚轮 / - = : 缩放模板（Ctrl+滚轮微调；Shift+滚轮调画笔粗细）")
        print("  I / O / 0  : 放大 / 缩小画面 / 重置视图（Alt+滚轮也可缩放画面；中键拖拽或方向键平移）")
        print("  Q / E      : 逆时针 / 顺时针旋转模板 1°（加 Shift 转 5°）")
        print("  D / C      : 外扩像素循环 (0~6, 默认 3) / 开关闭运算弥合细缝 (默认 ON)")
        print("  [ / ]      : 切换 stamps/ 中的水印模板")
        print("  F / A      : 当前图自动估尺寸角度 / 开关防跑偏吸附 (Auto-Snap)")
        print("  M / Space  : 切换 INSTANT(点即修) / QUEUE(攒多处按 Space 一次修，极推荐用于交叉处)")
        print("  Z / R      : 撤销上一步 / 重置当前图")
        print("  S / Enter  : 保存当前图 / 保存并切下一张")
        print("  N / P / Esc: 下一张 / 上一张 / 退出\n")

        cv2.namedWindow(WIN_NAME, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WIN_NAME, self.on_mouse)

        while True:
            cv2.imshow(WIN_NAME, self.render_frame())
            key_ex = cv2.waitKeyEx(20)
            if key_ex == -1:
                try:
                    if cv2.getWindowProperty(WIN_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except Exception:
                    break
                continue

            # 跨平台方向键平移（Windows / Linux GTK）
            pan_step = max(20.0, 60.0 / max(self._effective_scale(), 0.25))
            if key_ex in (2424832, 65361):  # Left
                self.view_cx -= pan_step
                self._clamp_view_center()
                continue
            elif key_ex in (2555904, 65363):  # Right
                self.view_cx += pan_step
                self._clamp_view_center()
                continue
            elif key_ex in (2490368, 65362):  # Up
                self.view_cy -= pan_step
                self._clamp_view_center()
                continue
            elif key_ex in (2621440, 65364):  # Down
                self.view_cy += pan_step
                self._clamp_view_center()
                continue

            k = key_ex & 0xFF
            if k == 27:  # Esc
                if self.dirty:
                    print("[提示] 当前图尚有未保存改动（已直接退出，原文件未修改）。")
                break
            elif k in (ord("s"), ord("S")):
                self.save_current()
            elif k in (13, 10):
                if self.dirty:
                    self.save_current()
                if self.img_idx + 1 < len(self.images):
                    self.load_image(self.img_idx + 1)
                else:
                    print("[完成] 已是最后一张图片，按 Esc 可退出。")
            elif k == 32:
                if self.queue_mode:
                    self.flush_pending_mask()
            elif k in (ord("z"), ord("Z"), 8):
                self.undo()
            elif k in (ord("r"), ord("R")):
                self.curr_img = self.orig_img.copy()
                self.curr_gray = cv2.cvtColor(self.curr_img, cv2.COLOR_BGR2GRAY)
                self.undo_stack.clear()
                self.pending_mask.fill(0)
                self.dirty = False
                self.status_msg = "Reset image"
                print("  [重置] 已恢复到打开时的图像状态")
            elif k in (ord("i"), ord("I")):
                self.change_zoom(1.25)
            elif k in (ord("o"), ord("O")):
                self.change_zoom(0.8)
            elif k == ord("0"):
                self.reset_view()
                self.status_msg = "View reset"
            elif k in (ord("b"), ord("B")):
                self.brush_mode = "rect" if self.brush_mode == "free" else "free"
                self.status_msg = f"Brush mode = {self.brush_mode.upper()}"
                print(f"  [画笔] 切换为 {'RECT 矩形框选模式' if self.brush_mode == 'rect' else 'FREE 自由圆笔刷模式'}")
            elif k in (ord("c"), ord("C")):
                self.morph_close = not self.morph_close
                self.status_msg = f"Morph-close {'ON' if self.morph_close else 'OFF'}"
                print(f"  [掩码] 闭运算弥合细缝 = {'ON' if self.morph_close else 'OFF'}")
            elif k in (ord("d"), ord("D")):
                self.dilate_px = (self.dilate_px + 1) % 7
                self.status_msg = f"Dilate = {self.dilate_px}px"
            elif k in (ord("a"), ord("A")):
                self.auto_snap = not self.auto_snap
                self.status_msg = f"Auto-snap {'ON' if self.auto_snap else 'OFF'}"
                print(f"  [吸附] Auto-Snap = {'ON' if self.auto_snap else 'OFF'}")
            elif k in (ord("m"), ord("M")):
                self.queue_mode = not self.queue_mode
                self.pending_mask.fill(0)
                self.status_msg = f"Mode: {'QUEUE' if self.queue_mode else 'INSTANT'}"
                print(f"  [模式] 切换为 {'QUEUE（攒多处按 Space 一次修）' if self.queue_mode else 'INSTANT（点一下立刻修）'}")
            elif k == ord("q"):
                self.angle -= 1.0
                self.status_msg = f"Angle = {self.angle:+.1f}"
            elif k == ord("Q"):
                self.angle -= 5.0
                self.status_msg = f"Angle = {self.angle:+.1f}"
            elif k == ord("e"):
                self.angle += 1.0
                self.status_msg = f"Angle = {self.angle:+.1f}"
            elif k == ord("E"):
                self.angle += 5.0
                self.status_msg = f"Angle = {self.angle:+.1f}"
            elif k in (ord("-"), ord("_")):
                self.scale = float(np.clip(self.scale * 0.95, 0.15, 4.0))
                self.status_msg = f"Scale = {self.scale:.2f}x"
            elif k in (ord("="), ord("+")):
                self.scale = float(np.clip(self.scale * 1.05, 0.15, 4.0))
                self.status_msg = f"Scale = {self.scale:.2f}x"
            elif k == ord("[") and len(self.stamps) > 1:
                self.stamp_idx = (self.stamp_idx - 1) % len(self.stamps)
                self.status_msg = f"Stamp: {self.stamps[self.stamp_idx].name}"
            elif k == ord("]") and len(self.stamps) > 1:
                self.stamp_idx = (self.stamp_idx + 1) % len(self.stamps)
                self.status_msg = f"Stamp: {self.stamps[self.stamp_idx].name}"
            elif k in (ord("f"), ord("F")):
                print("  [自动匹配尺寸] 正在当前图中搜索最佳 scale/angle...")
                ok, bs, ba, bsc = auto_fit_scale_angle(self.curr_gray, self.stamps[self.stamp_idx].mask)
                if ok:
                    self.scale, self.angle = bs, ba
                    self.status_msg = f"Auto-fit s={bs:.2f} a={ba:+.1f} (NCC={bsc:.2f})"
                    print(f"  [自动匹配成功] scale={bs:.2f}x, da={ba:+.1f}°, NCC={bsc:.3f}")
                else:
                    self.status_msg = f"Auto-fit low NCC={bsc:.2f}, use wheel"
                    print(f"  [自动匹配得分偏低] NCC={bsc:.3f}，请用滚轮手动调整到贴合残影。")
            elif k in (ord("n"), ord("N")):
                if self.img_idx + 1 < len(self.images):
                    self.load_image(self.img_idx + 1)
                else:
                    self.status_msg = "Already last image"
            elif k in (ord("p"), ord("P")):
                if self.img_idx - 1 >= 0:
                    self.load_image(self.img_idx - 1)
                else:
                    self.status_msg = "Already first image"

        cv2.destroyAllWindows()
        return 0


def collect_images(target: Path) -> List[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        return sorted(p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    return []


def collect_stamps(args: argparse.Namespace, base_dir: Path) -> List[StampTemplate]:
    paths: List[Path] = []
    if args.stamp:
        sp = Path(clean_path_str(args.stamp))
        if not sp.exists():
            raise FileNotFoundError(f"找不到模板文件: {sp}")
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
            warn = "  [注意] 占比偏高，可能混入亮条/背景，建议仅留干净模板" if st.fill_ratio > 0.30 else ""
            print(f"[模板] {st.name}: {st.desc} -> {st.mask.shape[1]}x{st.mask.shape[0]} (占比={st.fill_ratio:.1%}){warn}")
        except Exception as e:
            print(f"[跳过模板] {p.name}: {e}")
    return stamps


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="漏检水印点选补刀工具 v1.2（外扩边距对齐 + 缩放平移 + 闭运算掩码 + 边缘 REPLICATE 修补）")
    p.add_argument("target", nargs="?", help="要补刀的图片或文件夹（默认 ./output）")
    p.add_argument("--stamp", help="指定单个水印模板图（不填则自动加载 ./stamps）")
    p.add_argument("--stamps-dir", help="模板目录（默认 ./stamps）")
    p.add_argument("-o", "--output", help="指定保存路径（不填则默认原地覆盖 ./output；用 --save-copy 可另存）")
    p.add_argument("--save-copy", action="store_true", help="按 S 保存时另存为 *_fixed.png，不覆盖原文件")
    p.add_argument("--cleanup", choices=["lama", "telea"], default="lama", help="修补后端（默认 lama）")
    p.add_argument("--scale", type=float, default=1.0, help="初始模板缩放倍率（默认 1.0）")
    p.add_argument("--angle", type=float, default=0.0, help="初始附加旋转角度（默认 0.0）")
    p.add_argument("--dilate", type=int, default=3, choices=[0, 1, 2, 3, 4, 5, 6], help="模板笔画外扩像素（默认 3）")
    p.add_argument("--no-close", action="store_true", help="禁用掩码闭运算弥合细缝")
    p.add_argument("--margin", type=int, default=120, help="画布四周外扩边距像素，方便对齐边缘截断水印（默认 120）")
    p.add_argument("--snap-radius", type=int, default=12, help="点击自动吸附半径像素（默认 12）")
    p.add_argument("--no-snap", action="store_true", help="启动时默认关闭自动吸附")
    p.add_argument("--queue", action="store_true", help="启动时默认进入 QUEUE 攒点模式（按 Space 批量修补）")
    p.add_argument("--max-win-w", type=int, default=1280, help="窗口最大宽度（默认 1280）")
    p.add_argument("--max-win-h", type=int, default=900, help="窗口最大高度（默认 900）")
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    base_dir = Path.cwd()

    target = Path(clean_path_str(args.target)) if args.target else (base_dir / "output")
    if not target.exists():
        print(f"[错误] 路径不存在: {target}")
        return 1

    images = collect_images(target)
    if not images:
        print(f"[错误] 未找到支持的图像文件: {target}")
        return 1

    stamps = collect_stamps(args, base_dir)
    if not stamps:
        print("[错误] 未找到可用水印模板，请将干净模板（如 example_stamp.png）放入 stamps/ 或使用 --stamp 指定。")
        return 1

    out_override = Path(clean_path_str(args.output)) if args.output else None
    save_copy = bool(args.save_copy)
    if not save_copy and out_override is None and any(p.name.lower() == "input" for p in (target.resolve(), *target.resolve().parents[:2])):
        print("[安全提示] 检测到目标在 input/ 目录，已自动开启 --save-copy（保存为 *_fixed.png）以免覆盖原图。")
        save_copy = True

    app = ClickFixApp(images, stamps, args, save_copy=save_copy, out_override=out_override, base_input_dir=target if target.is_dir() else None)
    return app.run()


if __name__ == "__main__":
    raise SystemExit(main())
