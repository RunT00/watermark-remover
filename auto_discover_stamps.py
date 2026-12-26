#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VLM 自动发现并提取水印模板工具 (auto_discover_stamps.py v1.0)

工作原理（零人工截图冷启动）：
  1. 采样探测：从 input/（或 --unmatched-file output/_unmatched.txt）均匀抽取 N 张图，
     对每张图切取「四角紧裁块 +（可选）四边中点/中心裁块」，送入本地 Basalt VLM
     （OpenAI 兼容接口）识别 {"found", "text", "style", "boxes"}；
  2. 多行合并与干净度打分：同一裁块内相近的逐行框自动合并为完整水印框，留边距裁剪，
     同时计算背景方差与前景对比度；
  3. 双重防串组聚类：先按 VLM 识别出的文字规范化分组，再用 merge_stamps.align_to_ref
     的对齐相关系数（cc >= min_cc）二次拆分——即使 VLM 把 .net 误读成 .com 也绝不混糊；
  4. 防误检晋升：仅当同一簇在 >= min_images（默认 2）张不同图片中出现，才晋升为正式模板
     （单图出现的气泡字幕、衣服印花自动丢弃）；同时自动与已有 stamps/ 查重避免重复写入；
  5. 智能提取透明 RGBA 模板：若簇内存在高对比度纯暗底样本（无纹理/无阴影干扰），
     自动采用柔和线性斜坡提取矢量级锐利白字；否则使用多图中值融合消除随机背景；
  6. 可选 --auto-run：发现完新模板后直接调用 remove_watermark_batch.py 开跑批处理。

依赖：pip install opencv-python numpy pillow（VLM 请求仅用 Python 标准库 urllib）

常用命令：
  # 默认采样 24 张图并调用本地 Basalt VLM 自动发现模板保存到 stamps/
  python auto_discover_stamps.py

  # 从未匹配清单里专门挖掘新变体水印模板
  python auto_discover_stamps.py --unmatched-file ./output/_unmatched.txt --sample 30

  # 自定义 VLM 地址与模型名，并将原始裁块保存到 debug/_auto_discover/ 方便检查
  python auto_discover_stamps.py --vlm-url http://127.0.0.1:8080/v1/chat/completions --vlm-model basalt-model --save-crops
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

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
    # 保留字母、数字、点(转下划线)和中文，便于区分域名变体
    s = re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "_", s).strip("_")
    return s[:28] if s else "wm"


def merge_nearby_boxes(
    boxes: List[Tuple[int, int, int, int]],
    img_w: int,
    img_h: int,
    gap_ratio: float = 0.45,
) -> List[Tuple[int, int, int, int]]:
    """将 VLM 返回的逐行水印框（如标题行 / 副标题行 / 域名行）合并为完整水印框。"""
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
    """评估裁块外圈背景平整度与前景对比度，返回 (bg_std, bg_med, contrast, quality)。"""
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
    # 偏爱：暗底、高对比度、外圈均匀（无墙边/黑框/花纹）
    dark_bonus = max(0.0, (140.0 - bg_med) * 0.35)
    quality = contrast + dark_bonus - bg_std * 1.6
    return bg_std, bg_med, contrast, quality


def extract_clean_white_ramp(crop_bgr: np.ndarray) -> np.ndarray:
    """对高对比度暗背景实心白字（如带细暗阴影的角标）使用柔和线性斜坡提取矢量级透明模板。"""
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
    """用紧裁块扫描单张图（实测 ~220~340px 紧裁块对小水印/半过曝水印召回率远高于整图）。"""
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
        # 若检测框贴近裁块内部边缘（可能为宽横幅/长水印被截断），自动扩窗补全一次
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
            # 找到第一个角标即可先收工，避免同一张图多调 3~7 次 VLM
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
    """双重聚类：优先同文字匹配，再用 align_to_ref 的真实几何相关系数兜底防串组。"""
    # 先按质量排序，质量最好（暗底高对比均匀）的优先当簇参考图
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
            # 同文字可放宽一点，不同文字必须高视觉相关性才归入同簇
            need_cc = min_align_cc if (c.slug == cl.slug or c.slug == "wm" or cl.slug == "wm") else max(min_align_cc + 0.14, 0.78)
            # 防止 align_to_ref 缩小子块在纯色区误报 1.0，用对齐后重叠区实测相关性二次校验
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
    """根据簇内样本质量自动选择最锐利的提取策略：极干净均匀底斜坡 vs 多图中值融合。"""
    # 优先挑选外圈背景最平整且对比度足够的样本走 clean-ramp（避免 MORPH_OPEN 把细暗阴影变成灰雾块）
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
        # 无平整底样本时，取对齐质量最高的 8 张做像素中值融合消除随机背景
        top_m = sorted(cl.members, key=lambda m: (m[1], m[0].quality), reverse=True)[:8]
        arr = np.stack([m[2] for m in top_m], axis=0)
        msk = np.stack([m[3] for m in top_m], axis=0)
        cov = msk.sum(axis=0)
        req_cov = max(2, int(np.ceil(len(top_m) * 0.6)))
        with np.errstate(all="ignore"):
            med = np.nanmedian(np.where(msk > 0.5, arr, np.nan), axis=0)
        med = np.nan_to_num(med, nan=0.0)
        med = np.where(cov >= req_cov, med, 0.0)
        # 减去非零弱底噪分位数，压制阴影导致的灰雾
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


def full_stamp_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """全模板归一化互相关相似度（避免 align_to_ref 缩小子块在纯色区误报 1.0）。"""
    ah, aw = a.shape
    bh, bw = b.shape
    if ah < 8 or aw < 8 or bh < 8 or bw < 8:
        return 0.0
    if abs(aw / float(ah) - bw / float(bh)) > 0.35:
        return 0.0
    sc0 = min(aw / float(bw), ah / float(bh))
    best = -1.0
    for fs in (0.94, 0.98, 1.0, 1.02, 1.06):
        s = sc0 * fs
        nw, nh = max(8, int(round(bw * s))), max(8, int(round(bh * s)))
        br = cv2.resize(b, (nw, nh), interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR)
        pw, ph = max(aw, nw) + 12, max(ah, nh) + 12
        ca = np.zeros((ph, pw), dtype=np.float32)
        ca[(ph - ah) // 2:(ph - ah) // 2 + ah, (pw - aw) // 2:(pw - aw) // 2 + aw] = a
        cb = np.zeros((ph, pw), dtype=np.float32)
        cb[(ph - nh) // 2:(ph - nh) // 2 + nh, (pw - nw) // 2:(pw - nw) // 2 + nw] = br
        if float(np.std(ca)) < 1e-3 or float(np.std(cb)) < 1e-3:
            continue
        ap = np.pad(ca, 6)
        for ang in (-4.0, -2.0, 0.0, 2.0, 4.0):
            if abs(ang) > 0.1:
                M = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), ang, 1.0)
                cbr = cv2.warpAffine(cb, M, (pw, ph), borderValue=0.0)
            else:
                cbr = cb
            if float(np.std(cbr)) < 1e-3:
                continue
            res = cv2.matchTemplate(ap, cbr, cv2.TM_CCOEFF_NORMED)
            mx = float(np.max(res))
            if np.isfinite(mx) and mx > best:
                best = mx
    return max(0.0, best)


def match_existing_stamps(new_rgba: np.ndarray, stamps_dir: Path, dup_cc: float = 0.80) -> Optional[Tuple[str, float]]:
    """与 stamps/ 中现有模板做全图查重，避免重复写入高度相似的 auto_*.png。"""
    if not stamps_dir.is_dir():
        return None
    new_alpha = (new_rgba[:, :, 3].astype(np.float32) / 255.0)
    if new_alpha.shape[0] < 10 or new_alpha.shape[1] < 10:
        return None
    best: Optional[Tuple[str, float]] = None
    for p in sorted(stamps_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in rwb.IMAGE_EXTS:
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
        log("[错误] 未找到可供采样的图片。")
        return {"ok": False, "saved": [], "skipped_dup": [], "scanned": 0, "crops": 0, "clusters": 0}

    log(f"[自动发现] 采样 {len(paths)} 张图 | VLM={vlm_model} @ {vlm_url}")
    all_crops: List[DiscoveredCrop] = []
    t0 = time.perf_counter()

    for idx, p in enumerate(paths, 1):
        if stop_check is not None and stop_check():
            log("[自动发现] 已按请求停止采样。")
            break
        im = rwb.imread_unicode(p)
        if im is None:
            continue
        found = scan_image_with_vlm(
            im, p, vlm_url, vlm_model, timeout=timeout,
            scan_edges=scan_edges, scan_center=scan_center, vlm_opts=vlm_opts,
        )
        if found:
            c0 = found[0]
            log(f"  [{idx}/{len(paths)}] 命中 {p.name}: text={c0.text or '?'} style={c0.style} box={c0.box} q={c0.quality:.1f}")
            all_crops.extend(found)
        else:
            log(f"  [{idx}/{len(paths)}] 未发现 {p.name}")

    if not all_crops:
        log("[自动发现] 未发现任何水印候选。")
        return {"ok": True, "saved": [], "skipped_dup": [], "scanned": len(paths), "crops": 0, "clusters": 0}

    if save_crops_dir is not None:
        save_crops_dir.mkdir(parents=True, exist_ok=True)
        for i, c in enumerate(all_crops, 1):
            ms.imwrite_unicode(save_crops_dir / f"{i:03d}_{c.slug}_{c.img_path.stem}.png", c.crop_bgr)

    clusters = cluster_crops(all_crops, min_align_cc=min_align_cc)
    log(f"[聚类完成] 共收集 {len(all_crops)} 个裁块 → 聚出 {len(clusters)} 个候选簇")

    stamps_dir.mkdir(parents=True, exist_ok=True)
    saved_files: List[Dict[str, object]] = []
    skipped_dups: List[Dict[str, object]] = []
    req_imgs = 1 if save_singles else max(2, min_images)

    for ci, cl in enumerate(clusters, 1):
        n_img = cl.unique_images
        if n_img < req_imgs:
            log(f"  [忽略单图簇 #{ci}] slug={cl.slug} (仅 {n_img} 张图出现，疑似字幕/印花)")
            continue
        rgba, method = build_stamp_from_cluster(cl)
        fill = float((rgba[:, :, 3] > 35).mean())
        if rgba.shape[0] < 10 or rgba.shape[1] < 10 or fill < 0.01:
            log(f"  [忽略无效簇 #{ci}] slug={cl.slug} (提取结果为空或过小)")
            continue

        dup = match_existing_stamps(rgba, stamps_dir, dup_cc=dup_cc)
        if dup is not None:
            log(f"  [跳过重复 #{ci}] slug={cl.slug} 与现有模板 {dup[0]} 高度相似 (cc={dup[1]:.3f})")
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
        log(f"  [已生成] {out_name} ({rgba.shape[1]}x{rgba.shape[0]}, 占比={fill:.1%}, 样本={n_img}张, 提取={method})")
        saved_files.append({
            "file": out_name,
            "w": int(rgba.shape[1]),
            "h": int(rgba.shape[0]),
            "fill": round(fill, 4),
            "images": n_img,
            "method": method,
        })

    dt = time.perf_counter() - t0
    log(f"[自动发现完成] 耗时 {dt:.1f}s | 新增模板 {len(saved_files)} 个 | 跳过重复 {len(skipped_dups)} 个")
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
    p = argparse.ArgumentParser(description="VLM 自动发现、聚类并提取透明水印模板工具 v1.0")
    p.add_argument("input", nargs="?", default="input", help="待采样图片目录（默认 ./input）")
    p.add_argument("--stamps-dir", default="stamps", help="输出模板目录（默认 ./stamps）")
    p.add_argument("--unmatched-file", help="可选：仅从指定的 _unmatched.txt 清单里采样发现新变体")
    p.add_argument("--sample", type=int, default=24, help="最多采样图片数（默认 24，0 表示全扫）")
    p.add_argument("--vlm-url", default="http://127.0.0.1:8080/v1/chat/completions", help="Basalt/OpenAI 兼容 VLM 地址")
    p.add_argument("--vlm-model", default="basalt-model", help="VLM 模型名（默认 basalt-model）")
    p.add_argument("--vlm-timeout", type=float, default=60.0, help="单次 VLM 超时秒数")
    p.add_argument("--min-images", type=int, default=2, help="至少在几张不同图里出现才晋升为模板（默认 2）")
    p.add_argument("--save-singles", action="store_true", help="允许仅在 1 张图里出现的候选也生成模板（慎用）")
    p.add_argument("--min-cc", type=float, default=0.62, help="簇内对齐相关性最低阈值（默认 0.62）")
    p.add_argument("--dup-cc", type=float, default=0.80, help="与已有模板查重阈值（默认 0.80）")
    p.add_argument("--no-edges", action="store_true", help="仅扫四角，不扫四边中点")
    p.add_argument("--scan-center", action="store_true", help="四角和四边未命中时加扫中心区域")
    p.add_argument("--save-crops", action="store_true", help="将 VLM 裁出的原始样本保存到 debug/_auto_discover/")
    p.add_argument("--auto-run", action="store_true", help="生成模板后自动运行 remove_watermark_batch.py")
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
    )
    if args.auto_run and res.get("ok"):
        cmd = [sys.executable, "remove_watermark_batch.py", str(in_dir), "--stamps-dir", str(stamps_dir), "--debug"]
        print(f"\n[衔接批处理] {' '.join(cmd)}\n", flush=True)
        return subprocess.call(cmd)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
