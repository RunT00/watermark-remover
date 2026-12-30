#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified dual-tab web workbench for batch watermark removal and manual click-fix (batch_web.py v1.0)

Zero-dependency local web console built on Python stdlib (http.server) + single-file HTML5.
Directly reuses remove_watermark_batch.py, auto_discover_stamps.py, and fix_missed_gui.py
(sharing a single SimpleLama instance across both tabs).

Core features:
  1. Template management: preview stamps/, upload/delete templates, auto-strategy tags,
     and one-click VLM auto-discovery.
  2. Full parameter UI & persistence: matching/inpainting flags, VLM model/thinking-budget/
     resolution/encoding settings, automatically saved to .workbench_config.json.
  3. Built-in VLM connectivity probe with latency readout.
  4. Live progress, stats, safe Stop, and scrolling logs.
  5. Interactive 1:1 gallery with filter tabs, hover split-compare lightbox (zoom/pan),
     and one-click jump into the embedded Manual Fix tab (/fix/).
  6. Local-only security: binds to 127.0.0.1 with random X-Token CSRF protection.

Usage:
  python batch_web.py
  python batch_web.py --port 8766 --no-browser
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent / "tools"
if TOOLS_DIR.is_dir() and str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import auto_discover_stamps as ads
import fix_missed_gui as fg
import remove_watermark_batch as rwb


def _safe_filename(name: str) -> str:
    base = Path(name).name
    base = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", base).strip()
    return base or "stamp.png"


def _encode_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("PNG encode failed")
    return buf.tobytes()


def _make_thumb_jpg(path: Path, max_side: int = 260) -> bytes:
    im = rwb.imread_unicode(path)
    if im is None:
        return b""
    h, w = im.shape[:2]
    s = min(1.0, float(max_side) / max(w, h, 1))
    if s < 1.0:
        im = cv2.resize(im, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buf.tobytes() if ok else b""


class BatchManager:
    def __init__(self, base_dir: Path):
        self.base_dir = base_dir.resolve()
        self.token = secrets.token_hex(16)
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.worker: Optional[threading.Thread] = None

        self.running = False
        self.discover_running = False
        self.discover_done_seq = 0
        self.stamps_updated_seq = 0
        self.discover_summary: Optional[Dict[str, object]] = None
        self.total = 0
        self.done = 0
        self.skipped = 0
        self.success = 0
        self.vlm_fallback = 0
        self.vlm_retry = 0
        self.unmatched = 0
        self.review = 0
        self.started_at = 0.0
        self.finished_at = 0.0
        self._proc_times: List[float] = []
        self._cur_img_t0 = 0.0
        self._first_proc_t = 0.0
        self._vlm_concurrency = 1
        self._active_files: Dict[int, str] = {}
        self.current_file = ""
        self.matched_stats: Dict[str, int] = {}
        self.logs: List[str] = []
        self.results: List[Dict[str, object]] = []
        self.last_dirs: Dict[str, Path] = {
            "input": self.base_dir / "input",
            "stamps": self.base_dir / "stamps",
            "output": self.base_dir / "output",
            "debug": self.base_dir / "debug",
        }
        self._thumb_cache: Dict[str, Tuple[float, bytes]] = {}
        self._stamp_thumb_cache: Dict[str, Tuple[float, str]] = {}
        self._stamp_check_cache: Dict[str, Tuple[float, int, bool, str]] = {}
        self._stamp_dup_cache: Dict[str, Tuple[Tuple[Tuple[str, float, int], ...], List[Dict[str, object]]]] = {}
        self._pick_lock = threading.Lock()
        self._reprocess_lock = threading.Lock()
        self._lama_lock = threading.Lock()
        self._stamps_lock = threading.Lock()
        self._priority_pending = 0
        self._priority_lock = threading.Lock()
        self._priority_done: set[str] = set()
        self._active_rel_keys: set[str] = set()
        self._fix_init_lock = threading.Lock()
        self.lama_box: List[object] = [None]
        self.fix_wb: Optional[fg.WorkbenchState] = None
        self.media_rev = 1
        self.config_path = self.base_dir / ".workbench_config.json"
        self._config_rev = 0
        _init_prefs = self.load_prefs()
        for _pk, _ck in (("dirInput", "input"), ("dirStamps", "stamps"), ("dirOutput", "output"), ("dirDebug", "debug")):
            _raw = _init_prefs.get(_pk)
            if isinstance(_raw, str) and rwb.clean_path_str(_raw):
                self.last_dirs[_ck] = self._resolve_dir(_raw, _ck)
        self.ui_lang = str(_init_prefs.get("_lang", "en") or "en")
        self.lama_device = str(_init_prefs.get("cfgLamaDevice", "auto") or "auto").strip().lower()
        self._device_info: Optional[Dict[str, object]] = None

    def _get_device_info(self) -> Dict[str, object]:
        if self._device_info is None:
            self._device_info = rwb.detect_lama_devices()
        return self._device_info

    def get_runtime_info(self) -> Dict[str, object]:
        info = dict(self._get_device_info())
        inst = self.lama_box[0]
        info["selected"] = self.lama_device
        info["lama_loaded"] = inst is not None
        info["lama_device"] = str(getattr(inst, "device", "")) if inst is not None else ""
        return info

    def _tr(self, zh: str, en: str) -> str:
        return en if self.ui_lang == "en" else zh

    def _load_prefs_unlocked(self) -> Tuple[Dict[str, object], bool]:
        if not self.config_path.is_file():
            return {}, True
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data, True
            return {}, False
        except Exception:
            return {}, False

    def _write_config_unlocked(self, data: Dict[str, object]) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, ensure_ascii=False, indent=2)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".workbench_config.",
            suffix=".tmp",
            dir=str(self.config_path.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            last_err: Optional[OSError] = None
            for attempt in range(5):
                try:
                    os.replace(tmp_path, self.config_path)
                    last_err = None
                    break
                except OSError as e:
                    last_err = e
                    time.sleep(0.02 * (attempt + 1))
            if last_err is not None:
                raise last_err
            self._config_rev += 1
        except Exception:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            raise

    def get_config_rev(self) -> int:
        with self.lock:
            return self._config_rev

    def load_prefs(self) -> Dict[str, object]:
        with self.lock:
            data, _ = self._load_prefs_unlocked()
            return data

    def save_prefs(self, prefs: Dict[str, object]) -> Dict[str, object]:
        if not isinstance(prefs, dict):
            return {"ok": False, "error": "Invalid prefs payload"}
        clean: Dict[str, object] = {}
        with self.lock:
            existing, ok = self._load_prefs_unlocked()
            if not ok:
                return {"ok": False, "error": "Failed to read existing .workbench_config.json"}
            clean.update(existing)
            for k, v in prefs.items():
                if isinstance(k, str) and (isinstance(v, (str, int, float, bool)) or v is None):
                    clean[k] = v
            self._write_config_unlocked(clean)
            if clean.get("_lang") in ("zh", "en"):
                self.ui_lang = str(clean["_lang"])
            if "cfgLamaDevice" in clean and clean["cfgLamaDevice"]:
                dev_pref = str(clean["cfgLamaDevice"]).strip().lower()
                self.lama_device = dev_pref
                if self.fix_wb is not None:
                    self.fix_wb.args.lama_device = dev_pref
            rev = self._config_rev
        return {"ok": True, "config_rev": rev}

    def _stamps_dir_key(self, st_dir: Path) -> str:
        return os.path.normcase(str(st_dir.resolve()))

    def _get_disabled_stamps_set(self, st_dir: Optional[Path] = None) -> set[str]:
        sdir = st_dir or self.last_dirs["stamps"]
        prefs = self.load_prefs()
        raw_map = prefs.get("_disabled_stamps")
        if not isinstance(raw_map, dict):
            return set()
        items = raw_map.get(self._stamps_dir_key(sdir))
        if not isinstance(items, list):
            return set()
        return {str(x) for x in items if isinstance(x, str) and x}

    def _update_disabled_stamps(self, st_dir: Path, mutator) -> Tuple[set[str], set[str], int]:
        key = self._stamps_dir_key(st_dir)
        with self.lock:
            existing, ok = self._load_prefs_unlocked()
            if not ok:
                raise RuntimeError("Failed to read existing .workbench_config.json; refusing to overwrite")
            raw_map = existing.get("_disabled_stamps")
            new_map: Dict[str, List[str]] = {}
            if isinstance(raw_map, dict):
                for k, v in raw_map.items():
                    if isinstance(k, str) and isinstance(v, list):
                        new_map[k] = [str(x) for x in v if isinstance(x, str) and x]
            cur_set = set(new_map.get(key, []))
            updated = set(mutator(set(cur_set)))
            if updated != cur_set:
                if updated:
                    new_map[key] = sorted(updated)
                else:
                    new_map.pop(key, None)
                existing["_disabled_stamps"] = new_map
                self._write_config_unlocked(existing)
            return cur_set, updated, self._config_rev

    def toggle_stamp_disabled(self, filename: str, disabled: Optional[bool] = None) -> Dict[str, object]:
        fn = _safe_filename(filename)
        with self.lock:
            sdir = self.last_dirs["stamps"]
        p = (sdir / fn).resolve()
        if not rwb.is_inside_dir(p, sdir) or not p.is_file():
            raise FileNotFoundError(f"Template not found: {fn}")
        exact_name = p.name
        norm_target = os.path.normcase(exact_name)
        new_state_box: List[bool] = [False]

        def _mutate(cur_set: set[str]) -> set[str]:
            is_currently_disabled = any(os.path.normcase(x) == norm_target for x in cur_set)
            ns = (not is_currently_disabled) if disabled is None else bool(disabled)
            new_state_box[0] = ns
            updated = {x for x in cur_set if os.path.normcase(x) != norm_target}
            if ns:
                updated.add(exact_name)
            return updated

        _, _, config_rev = self._update_disabled_stamps(sdir, _mutate)
        new_state = new_state_box[0]
        if new_state:
            self._append_log(self._tr(
                f"已禁用模板: {exact_name}（不主动比对，命中时仍可自动生成新模板）",
                f"Disabled template: {exact_name} (skipped in active matching; new template may still be auto-captured)",
            ))
        else:
            self._append_log(self._tr(f"已启用模板: {exact_name}", f"Enabled template: {exact_name}"))
        with self.lock:
            busy = bool(self.running or self.discover_running)
        return {
            "ok": True,
            "file": exact_name,
            "disabled": new_state,
            "busy": busy,
            "config_rev": config_rev,
            "stamps": self.list_stamps_info(sdir),
        }

    def toggle_all_stamps_disabled(self, disabled: bool) -> Dict[str, object]:
        with self.lock:
            sdir = self.last_dirs["stamps"]
        all_names: set[str] = set()
        if sdir.is_dir():
            for p in sorted(sdir.iterdir()):
                if p.is_file() and p.suffix.lower() in rwb.IMAGE_EXTS:
                    all_names.add(p.name)
        target = bool(disabled)
        _, _, config_rev = self._update_disabled_stamps(sdir, lambda _cur: set(all_names) if target else set())
        if target:
            self._append_log(self._tr(
                f"已全部禁用 {len(all_names)} 个模板（保留文件，不主动比对）",
                f"Disabled all {len(all_names)} template(s) (files kept; skipped in active matching)",
            ))
        else:
            self._append_log(self._tr(
                f"已全部启用 {len(all_names)} 个模板",
                f"Enabled all {len(all_names)} template(s)",
            ))
        with self.lock:
            busy = bool(self.running or self.discover_running)
        return {
            "ok": True,
            "disabled": target,
            "count": len(all_names),
            "busy": busy,
            "config_rev": config_rev,
            "stamps": self.list_stamps_info(sdir),
        }

    def _build_fix_args(self) -> argparse.Namespace:
        return argparse.Namespace(
            cleanup="lama",
            lama_device=self.lama_device,
            scale=1.0,
            angle=0.0,
            dilate=3,
            no_close=False,
            margin=120,
            snap_radius=12,
            no_snap=False,
            queue=False,
        )

    def _load_fix_assets(self) -> Tuple[List[Path], List[fg.StampTemplate], Path, Path]:
        out_dir = self.last_dirs["output"]
        st_dir = self.last_dirs["stamps"]
        images = fg.collect_images(out_dir) if out_dir.exists() else []
        stamps: List[fg.StampTemplate] = []
        if st_dir.is_dir():
            for p in sorted(st_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in fg.IMAGE_EXTS:
                    try:
                        stamps.append(fg.load_stamp_template(p))
                    except Exception:
                        pass
        return images, stamps, out_dir, st_dir

    def ensure_fix_wb(self, reload: bool = False, preferred_name: Optional[str] = None) -> fg.WorkbenchState:
        with self._fix_init_lock:
            with self.lock:
                existing = self.fix_wb
                dbg_dir = self.last_dirs["debug"]
                fix_args = self._build_fix_args()
            if existing is None:
                # Load assets and initial image outside self.lock so Batch tab polling stays responsive
                images, stamps, out_dir, st_dir = self._load_fix_assets()
                wb = fg.WorkbenchState(
                    images=images,
                    stamps=stamps,
                    args=fix_args,
                    save_copy=False,
                    out_override=None,
                    base_input_dir=out_dir if out_dir.is_dir() else None,
                    shared_lama_box=self.lama_box,
                    stamps_dir=st_dir,
                    unmatched_file=dbg_dir / "_unmatched.txt",
                    preferred_name=preferred_name,
                )
                with self.lock:
                    if self.fix_wb is None:
                        self.fix_wb = wb
                    return self.fix_wb
            wb = existing
        if reload:
            images, stamps, out_dir, _ = self._load_fix_assets()
            with self.lock:
                dbg_dir = self.last_dirs["debug"]
            wb.reload_files(
                images,
                stamps,
                base_input_dir=out_dir if out_dir.is_dir() else None,
                preferred_name=preferred_name,
                unmatched_file=dbg_dir / "_unmatched.txt",
            )
        return wb

    def sync_fix_images(self) -> Dict[str, object]:
        """Lightweight incremental sync of output/ images into the embedded Fix workbench."""
        with self.lock:
            wb = self.fix_wb
            out_dir = self.last_dirs["output"]
            dbg_dir = self.last_dirs["debug"]
        if wb is None:
            return {"ok": True, "added": [], "updated": [], "curr_changed": False, "curr_dirty": False, "total": 0, "thumb_rev": 1, "unmatched_changed": False}
        images = fg.collect_images(out_dir) if out_dir.is_dir() else []
        return wb.sync_images(images, unmatched_file=dbg_dir / "_unmatched.txt")

    def _count_images_in_dir(self, root_dir: Path, exclude_dirs: List[Path]) -> Tuple[int, str]:
        resolved_root = root_dir.resolve()
        resolved_ex = []
        for ex in exclude_dirs:
            try:
                resolved_ex.append(ex.resolve())
            except OSError:
                continue
        count = 0
        root_err = ""

        def _on_err(err: OSError) -> None:
            nonlocal root_err
            if not root_err:
                try:
                    err_path = Path(err.filename).resolve() if err.filename else resolved_root
                except OSError:
                    err_path = resolved_root
                if err_path == resolved_root:
                    root_err = str(err)

        try:
            for dirpath, dirnames, filenames in os.walk(resolved_root, onerror=_on_err):
                dp = Path(dirpath)
                kept_dirs: List[str] = []
                for dn in dirnames:
                    sub = dp / dn
                    if any(rwb.is_inside_dir(sub, ex) for ex in resolved_ex):
                        continue
                    kept_dirs.append(dn)
                dirnames[:] = kept_dirs
                for fn in filenames:
                    if os.path.splitext(fn)[1].lower() in rwb.IMAGE_EXTS:
                        count += 1
        except OSError as e:
            return 0, str(e)
        return count, root_err

    def _inspect_stamps_dir(self, st_dir: Path) -> Dict[str, object]:
        base = {
            "key": "stamps",
            "path": str(st_dir),
            "exists": False,
            "is_dir": False,
            "status": "err",
            "count": 0,
            "enabled_count": 0,
            "disabled_count": 0,
            "error_count": 0,
            "error_files": [],
            "error": "",
        }
        try:
            exists = st_dir.exists()
            is_dir = st_dir.is_dir() if exists else False
        except OSError as e:
            base["error"] = str(e)
            return base
        base["exists"] = exists
        base["is_dir"] = is_dir
        if not exists:
            base["error"] = "missing"
            return base
        if not is_dir:
            base["error"] = "not_dir"
            return base
        try:
            entries = sorted(st_dir.iterdir())
        except OSError as e:
            base["error"] = str(e)
            return base

        disabled_norm = {os.path.normcase(x) for x in self._get_disabled_stamps_set(st_dir)}
        ok_count = 0
        disabled_count = 0
        err_count = 0
        err_files: List[str] = []
        for p in entries:
            if not p.is_file() or p.suffix.lower() not in rwb.IMAGE_EXTS:
                continue
            ck = str(p.resolve())
            try:
                st_stat = p.stat()
                mtime, size = st_stat.st_mtime, st_stat.st_size
            except OSError as e:
                err_count += 1
                if len(err_files) < 5:
                    err_files.append(f"{p.name}: {e}")
                continue
            cached = self._stamp_check_cache.get(ck)
            if cached is not None and cached[0] == mtime and cached[1] == size:
                ok_flag, err_msg = cached[2], cached[3]
            else:
                try:
                    rwb.load_stamp_template(p)
                    ok_flag, err_msg = True, ""
                except Exception as e:
                    ok_flag, err_msg = False, str(e)
                self._stamp_check_cache[ck] = (mtime, size, ok_flag, err_msg)
            if ok_flag:
                ok_count += 1
                if os.path.normcase(p.name) in disabled_norm:
                    disabled_count += 1
            else:
                err_count += 1
                if len(err_files) < 5:
                    err_files.append(f"{p.name}: {err_msg}" if err_msg else p.name)

        enabled_count = max(0, ok_count - disabled_count)
        base["count"] = ok_count
        base["enabled_count"] = enabled_count
        base["disabled_count"] = disabled_count
        base["error_count"] = err_count
        base["error_files"] = err_files
        if ok_count > 0 and err_count == 0 and enabled_count > 0:
            base["status"] = "ok"
        elif ok_count > 0 and (err_count > 0 or enabled_count == 0):
            base["status"] = "warn"
        elif ok_count == 0 and err_count > 0:
            base["status"] = "err"
            base["error"] = "load_failed"
        else:
            base["status"] = "warn"
        return base

    def inspect_dirs(self, cfg: Optional[Dict[str, object]] = None) -> Dict[str, Dict[str, object]]:
        with self.lock:
            base_dirs = dict(self.last_dirs)

        resolved: Dict[str, Optional[Path]] = {}
        raw_map: Dict[str, str] = {}
        for ck in ("input", "output", "debug", "stamps"):
            cfg_key = f"{ck}_dir"
            if cfg is not None and cfg_key in cfg:
                raw = rwb.clean_path_str(str(cfg.get(cfg_key, "") or ""))
                raw_map[ck] = raw
                if not raw:
                    resolved[ck] = None
                else:
                    p = Path(raw)
                    resolved[ck] = p.resolve() if p.is_absolute() else (self.base_dir / p).resolve()
            else:
                resolved[ck] = base_dirs[ck]
                raw_map[ck] = str(base_dirs[ck])

        stats: Dict[str, Dict[str, object]] = {}

        def _empty_stat(ck: str) -> Dict[str, object]:
            return {
                "key": ck,
                "path": "",
                "exists": False,
                "is_dir": False,
                "status": "err",
                "count": 0,
                "error_count": 0,
                "error_files": [],
                "error": "empty",
            }

        in_dir = resolved["input"]
        out_dir = resolved["output"]
        dbg_dir = resolved["debug"]
        st_dir = resolved["stamps"]

        for ck, d in (("input", in_dir), ("output", out_dir), ("debug", dbg_dir)):
            if d is None:
                stats[ck] = _empty_stat(ck)
                continue
            item: Dict[str, object] = {
                "key": ck,
                "path": str(d),
                "exists": False,
                "is_dir": False,
                "status": "err",
                "count": 0,
                "error_count": 0,
                "error_files": [],
                "error": "",
            }
            try:
                exists = d.exists()
                is_dir = d.is_dir() if exists else False
            except OSError as e:
                item["error"] = str(e)
                stats[ck] = item
                continue
            item["exists"] = exists
            item["is_dir"] = is_dir
            if not exists:
                if ck in ("output", "debug"):
                    item["status"] = "missing"
                    item["error"] = "missing"
                else:
                    item["status"] = "err"
                    item["error"] = "missing"
                stats[ck] = item
                continue
            if not is_dir:
                item["status"] = "err"
                item["error"] = "not_dir"
                stats[ck] = item
                continue

            excludes: List[Path] = []
            if ck == "input":
                if st_dir is not None:
                    excludes.append(st_dir)
                if dbg_dir is not None:
                    excludes.append(dbg_dir)
                if out_dir is not None and out_dir.resolve() != d.resolve():
                    excludes.append(out_dir)

            cnt, err_msg = self._count_images_in_dir(d, excludes)
            if err_msg:
                item["status"] = "err"
                item["error"] = err_msg
            else:
                item["count"] = cnt
                if cnt > 0:
                    item["status"] = "ok"
                elif ck == "input":
                    item["status"] = "warn"
                else:
                    item["status"] = "empty"
            stats[ck] = item

        if st_dir is None:
            stats["stamps"] = _empty_stat("stamps")
        else:
            stats["stamps"] = self._inspect_stamps_dir(st_dir)

        return stats

    def _closest_existing_dir(self, raw: str, fallback_key: str) -> Path:
        s = rwb.clean_path_str(raw or "")
        if s:
            p = Path(s)
            cand = p if p.is_absolute() else (self.base_dir / p)
        else:
            cand = self.last_dirs.get(fallback_key, self.base_dir)
        for cur in (cand, *cand.parents):
            try:
                if cur.is_dir():
                    return cur.resolve()
            except OSError:
                continue
        return self.base_dir

    def pick_dir(self, key: str, current: str = "") -> Dict[str, object]:
        if key not in ("input", "output", "debug", "stamps"):
            return {"ok": False, "error": f"Unknown directory key: {key}"}
        if not self._pick_lock.acquire(blocking=False):
            return {
                "ok": False,
                "busy": True,
                "error": self._tr("已有文件夹选择窗口打开", "A folder dialog is already open"),
            }
        try:
            init_dir = self._closest_existing_dir(current, key)
            titles = {
                "input": self._tr("选择 input 目录", "Select input directory"),
                "output": self._tr("选择 output 目录", "Select output directory"),
                "debug": self._tr("选择 debug 目录", "Select debug directory"),
                "stamps": self._tr("选择 stamps 模板目录", "Select stamps directory"),
            }
            helper = (
                "import json, os, sys\n"
                "try:\n"
                "    import tkinter as tk\n"
                "    from tkinter import filedialog\n"
                "except Exception as e:\n"
                "    print(json.dumps({'ok': False, 'error': f'tkinter unavailable: {e}'}))\n"
                "    raise SystemExit(0)\n"
                "if sys.platform == 'win32':\n"
                "    try:\n"
                "        import ctypes\n"
                "        ctypes.windll.shcore.SetProcessDpiAwareness(1)\n"
                "    except Exception:\n"
                "        pass\n"
                "init_dir = sys.argv[1] if len(sys.argv) > 1 else ''\n"
                "title = sys.argv[2] if len(sys.argv) > 2 else 'Select Folder'\n"
                "root = tk.Tk()\n"
                "root.withdraw()\n"
                "try:\n"
                "    root.wm_attributes('-topmost', True)\n"
                "except Exception:\n"
                "    pass\n"
                "root.update_idletasks()\n"
                "root.lift()\n"
                "try:\n"
                "    root.focus_force()\n"
                "except Exception:\n"
                "    pass\n"
                "path = filedialog.askdirectory(parent=root, initialdir=init_dir or None, title=title)\n"
                "root.destroy()\n"
                "print(json.dumps({'ok': True, 'path': os.path.normpath(path) if path else ''}, ensure_ascii=False))\n"
            )
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            proc = subprocess.run(
                [sys.executable, "-c", helper, str(init_dir), titles[key]],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                timeout=300,
            )
            lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
            if not lines:
                err_txt = (proc.stderr or "").strip() or f"exit code {proc.returncode}"
                return {"ok": False, "error": self._tr(f"无法打开文件夹弹窗: {err_txt}", f"Failed to open folder dialog: {err_txt}")}
            payload = json.loads(lines[-1])
            if not payload.get("ok"):
                return {"ok": False, "error": str(payload.get("error") or "Folder dialog failed")}
            chosen = str(payload.get("path") or "").strip()
            if not chosen:
                return {"ok": True, "cancelled": True, "path": ""}
            return {"ok": True, "cancelled": False, "path": chosen}
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": self._tr("选择文件夹超时", "Folder dialog timed out")}
        except Exception as e:
            return {"ok": False, "error": str(e)}
        finally:
            self._pick_lock.release()

    def _recompute_result_stats_unlocked(self) -> None:
        self.total = len(self.results)
        self.done = len(self.results)
        self.skipped = 0
        self.success = 0
        self.vlm_fallback = 0
        self.unmatched = 0
        self.review = 0
        self.matched_stats = {}
        for it in self.results:
            st_k = str(it.get("status", ""))
            lbl = str(it.get("label", ""))
            if st_k == "skipped":
                self.skipped += 1
            elif st_k == "unmatched":
                self.unmatched += 1
            elif st_k == "vlm":
                self.success += 1
                self.vlm_fallback += 1
                self.matched_stats["VLM"] = self.matched_stats.get("VLM", 0) + 1
            elif st_k == "review":
                self.success += 1
                self.review += 1
                if lbl == "VLM":
                    self.vlm_fallback += 1
                    self.matched_stats["VLM"] = self.matched_stats.get("VLM", 0) + 1
                else:
                    for part in lbl.split("+"):
                        if part:
                            self.matched_stats[part] = self.matched_stats.get(part, 0) + 1
            elif st_k == "ok":
                self.success += 1
                for part in lbl.split("+"):
                    if part:
                        self.matched_stats[part] = self.matched_stats.get(part, 0) + 1
        if not self.results:
            self.started_at = 0.0
            self.finished_at = 0.0
            self.vlm_retry = 0

    def _prune_missing_results(self) -> bool:
        """Drop gallery result entries whose backing image file no longer exists on disk."""
        with self.lock:
            if self.running or self.discover_running or not self.results:
                return False
            results_snap = [dict(it) for it in self.results]
            in_dir = self.last_dirs["input"]
            out_dir = self.last_dirs["output"]
            dbg_dir = self.last_dirs["debug"]

        def _exists_in(base: Path, rel: str) -> bool:
            if not rel:
                return False
            try:
                p = (base / rel).resolve()
                return rwb.is_inside_dir(p, base) and p.is_file()
            except OSError:
                return False

        kept: List[Dict[str, object]] = []
        removed = False
        dbg_changed = False
        for it in results_snap:
            out_rel = str(it.get("output_rel", "") or "")
            in_rel = str(it.get("input_rel", "") or "")
            if out_rel:
                alive = _exists_in(out_dir, out_rel)
            elif in_rel:
                alive = _exists_in(in_dir, in_rel)
            else:
                alive = False
            if not alive:
                removed = True
                continue
            dbg_rel = str(it.get("debug_rel", "") or "")
            if dbg_rel and not _exists_in(dbg_dir, dbg_rel):
                it["debug_rel"] = ""
                dbg_changed = True
            kept.append(it)

        if not removed and not dbg_changed:
            return False

        with self.lock:
            if self.running or self.discover_running or len(self.results) != len(results_snap):
                return False
            self.results = kept
            if removed:
                self._recompute_result_stats_unlocked()
        return True

    def refresh_workspace(self, cfg: Optional[Dict[str, object]] = None) -> Dict[str, object]:
        with self.lock:
            if cfg:
                for key, ck in (("input_dir", "input"), ("stamps_dir", "stamps"), ("output_dir", "output"), ("debug_dir", "debug")):
                    raw = cfg.get(key)
                    if raw:
                        self.last_dirs[ck] = self._resolve_dir(str(raw), ck)
            self._thumb_cache.clear()
            self._stamp_thumb_cache.clear()
            self._stamp_check_cache.clear()
            self._stamp_dup_cache.clear()
            self.media_rev += 1
            dirs = {k: str(v) for k, v in self.last_dirs.items()}
            st_dir = self.last_dirs["stamps"]
            rev = self.media_rev
            has_fix = self.fix_wb is not None

        self._prune_missing_results()
        dir_stats = self.inspect_dirs()
        in_count = int(dir_stats["input"]["count"])
        out_count = int(dir_stats["output"]["count"])
        config_rev = self.get_config_rev()
        stamps = self.list_stamps_info(st_dir)
        if has_fix:
            self.ensure_fix_wb(reload=True)
        return {
            "ok": True,
            "dirs": dirs,
            "dir_stats": dir_stats,
            "input_count": in_count,
            "output_count": out_count,
            "media_rev": rev,
            "config_rev": config_rev,
            "stamps": stamps,
            "status": self.get_status(),
            "fix_loaded": has_fix,
        }

    def bump_media_rev(self) -> int:
        with self.lock:
            self._thumb_cache.clear()
            self.media_rev += 1
            return self.media_rev

    def _resolve_dir(self, raw: str, fallback_key: str) -> Path:
        s = rwb.clean_path_str(raw or "")
        if not s:
            return self.last_dirs[fallback_key]
        p = Path(s)
        return p.resolve() if p.is_absolute() else (self.base_dir / p).resolve()

    def _append_log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with self.lock:
            self.logs.append(line)
            if len(self.logs) > 600:
                self.logs = self.logs[-600:]

    def _pick_dup_keeper(self, files: List[str], meta_by_file: Dict[str, Dict[str, object]]) -> str:
        def _rank(fn: str) -> Tuple[int, int, float, int, str]:
            m = meta_by_file.get(fn, {})
            is_ok = 1 if m.get("mode_key") != "error" else 0
            is_active = 0 if m.get("disabled") else 1
            area = min(int(m.get("w", 0)) * int(m.get("h", 0)), 40000)
            fill = float(m.get("fill", 0.0))
            fill_score = -abs(fill - 0.16)
            return (is_ok, is_active, round(fill_score, 3), area, "")

        # Primary: ok > active > balanced fill > reasonable area; tie-break by shorter name then alpha
        return min(
            files,
            key=lambda fn: (
                -_rank(fn)[0],
                -_rank(fn)[1],
                -_rank(fn)[3] // 4000,
                -_rank(fn)[2],
                len(fn),
                fn.lower(),
            ),
        )

    def _compute_stamp_dup_groups_raw(
        self,
        sdir: Path,
        file_sig: Tuple[Tuple[str, float, int], ...],
        loaded_masks: Optional[List[Tuple[str, np.ndarray]]] = None,
        sim_thr: float = 0.65,
    ) -> List[Dict[str, object]]:
        ck = self._stamps_dir_key(sdir)
        with self.lock:
            cached = self._stamp_dup_cache.get(ck)
        if cached is not None and cached[0] == file_sig:
            return cached[1]
        if loaded_masks is None:
            loaded_masks = []
            for fn, _, _ in file_sig:
                p = sdir / fn
                try:
                    st = rwb.load_stamp_template(p)
                    loaded_masks.append((fn, st.mask))
                except Exception:
                    continue
        groups_raw = ads.cluster_similar_stamps(loaded_masks, sim_thr=sim_thr)
        with self.lock:
            self._stamp_dup_cache[ck] = (file_sig, groups_raw)
        return groups_raw

    def dedup_stamps(
        self,
        action: str = "disable",
        group_ids: Optional[List[int]] = None,
        keep_files: Optional[Dict[str, str]] = None,
    ) -> Dict[str, object]:
        act = str(action or "disable").strip().lower()
        if act not in ("disable", "delete"):
            raise ValueError("action must be 'disable' or 'delete'")
        with self.lock:
            sdir = self.last_dirs["stamps"]
        stamps = self.list_stamps_info(sdir)
        meta_by_file = {str(it["file"]): it for it in stamps}
        groups_by_id: Dict[int, List[str]] = {}
        for it in stamps:
            gid = int(it.get("dup_group", 0) or 0)
            if gid > 0:
                groups_by_id.setdefault(gid, []).append(str(it["file"]))

        target_ids = sorted(groups_by_id.keys())
        if group_ids is not None:
            allowed = {int(g) for g in group_ids if isinstance(g, (int, float, str)) and str(g).isdigit()}
            target_ids = [g for g in target_ids if g in allowed]

        keep_map: Dict[int, str] = {}
        if isinstance(keep_files, dict):
            for k, v in keep_files.items():
                if str(k).isdigit() and isinstance(v, str) and v:
                    keep_map[int(k)] = v

        kept_list: List[str] = []
        to_process: List[str] = []
        for gid in target_ids:
            members = sorted(groups_by_id.get(gid, []))
            if len(members) < 2:
                continue
            chosen = keep_map.get(gid, "")
            if chosen not in members:
                chosen = self._pick_dup_keeper(members, meta_by_file)
            kept_list.append(chosen)
            for fn in members:
                if fn != chosen:
                    to_process.append(fn)

        # Deduplicate preserving order
        seen_p: set[str] = set()
        unique_targets: List[str] = []
        for fn in to_process:
            nf = os.path.normcase(fn)
            if nf not in seen_p:
                seen_p.add(nf)
                unique_targets.append(fn)

        affected_files: List[str] = []
        if act == "disable":
            target_norm = {os.path.normcase(x) for x in unique_targets}
            def _mut_dis(cur: set[str]) -> set[str]:
                out = set(cur)
                for fn in unique_targets:
                    if os.path.normcase(fn) not in {os.path.normcase(x) for x in out}:
                        out.add(fn)
                return out
            cur_before, cur_after, config_rev = self._update_disabled_stamps(sdir, _mut_dis)
            before_norm = {os.path.normcase(x) for x in cur_before}
            affected_files = [fn for fn in unique_targets if os.path.normcase(fn) not in before_norm]
            self._append_log(self._tr(
                f"[模板去重] 已处理 {len(kept_list)} 组，保留 {len(kept_list)} 个，新禁用 {len(affected_files)} 个（文件已保留）",
                f"[Stamp dedup] Processed {len(kept_list)} group(s), kept {len(kept_list)}, disabled {len(affected_files)} (files kept)",
            ))
        else:
            del_norms: set[str] = set()
            for fn in unique_targets:
                p = (sdir / _safe_filename(fn)).resolve()
                if not rwb.is_inside_dir(p, sdir) or not p.is_file():
                    continue
                p.unlink()
                self._stamp_thumb_cache.pop(str(p), None)
                self._stamp_check_cache.pop(str(p), None)
                affected_files.append(p.name)
                del_norms.add(os.path.normcase(p.name))
            with self.lock:
                self._stamp_dup_cache.pop(self._stamps_dir_key(sdir), None)
            _, _, config_rev = self._update_disabled_stamps(
                sdir,
                lambda cur: {x for x in cur if os.path.normcase(x) not in del_norms},
            )
            self._append_log(self._tr(
                f"[模板去重] 已处理 {len(kept_list)} 组，保留 {len(kept_list)} 个，已删除 {len(affected_files)} 个重复文件",
                f"[Stamp dedup] Processed {len(kept_list)} group(s), kept {len(kept_list)}, deleted {len(affected_files)} duplicate file(s)",
            ))

        with self.lock:
            busy = bool(self.running or self.discover_running)
        return {
            "ok": True,
            "action": act,
            "groups_processed": len(kept_list),
            "kept": kept_list,
            "affected": affected_files,
            "busy": busy,
            "config_rev": config_rev,
            "stamps": self.list_stamps_info(sdir),
        }

    def list_stamps_info(self, stamps_dir: Optional[Path] = None) -> List[Dict[str, object]]:
        sdir = stamps_dir or self.last_dirs["stamps"]
        items: List[Dict[str, object]] = []
        if not sdir.is_dir():
            return items
        disabled_norm = {os.path.normcase(x) for x in self._get_disabled_stamps_set(sdir)}
        file_sig_list: List[Tuple[str, float, int]] = []
        loaded_masks: List[Tuple[str, np.ndarray]] = []
        for p in sorted(sdir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in rwb.IMAGE_EXTS:
                continue
            is_disabled = os.path.normcase(p.name) in disabled_norm
            try:
                st_stat = p.stat()
                mtime = st_stat.st_mtime
                file_sig_list.append((p.name, mtime, st_stat.st_size))
                ck = str(p.resolve())
                st = rwb.load_stamp_template(p)
                loaded_masks.append((p.name, st.mask))
                if ck not in self._stamp_thumb_cache or self._stamp_thumb_cache[ck][0] != mtime:
                    m = st.mask
                    h, w = m.shape
                    sc = min(1.0, 120.0 / max(w, h, 1))
                    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
                    rs = cv2.resize(m, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
                    rgba = np.full((nh, nw, 4), 255, dtype=np.uint8)
                    rgba[:, :, 3] = np.round(np.clip(rs, 0.0, 1.0) * 255.0).astype(np.uint8)
                    b64 = "data:image/png;base64," + base64.b64encode(_encode_png(rgba)).decode("ascii")
                    self._stamp_thumb_cache[ck] = (mtime, b64)
                if st.core_bbox is not None:
                    mode_key, mode_tag = "sparse_core", "Sparse Core"
                elif st.fill_ratio >= 0.14:
                    mode_key, mode_tag = "convex_hull", "Convex Hull"
                else:
                    mode_key, mode_tag = "standard", "Standard"
                items.append({
                    "file": p.name,
                    "name": st.name,
                    "w": int(st.mask.shape[1]),
                    "h": int(st.mask.shape[0]),
                    "fill": round(st.fill_ratio, 4),
                    "mode_key": mode_key,
                    "mode_tag": mode_tag,
                    "desc": st.desc,
                    "disabled": is_disabled,
                    "mtime": round(mtime, 3),
                    "dup_group": 0,
                    "dup_count": 1,
                    "dup_score": 0.0,
                    "dup_members": [],
                    "dup_recommended": False,
                    "thumb": self._stamp_thumb_cache[ck][1],
                })
            except Exception as e:
                try:
                    err_mtime = round(p.stat().st_mtime, 3)
                except OSError:
                    err_mtime = 0.0
                items.append({
                    "file": p.name,
                    "name": p.stem,
                    "w": 0,
                    "h": 0,
                    "fill": 0.0,
                    "mode_key": "error",
                    "mode_tag": "Read Error",
                    "desc": str(e),
                    "disabled": is_disabled,
                    "mtime": err_mtime,
                    "dup_group": 0,
                    "dup_count": 1,
                    "dup_score": 0.0,
                    "dup_members": [],
                    "dup_recommended": False,
                    "thumb": "",
                })
        # Annotate duplicate clusters (cached by directory file signature)
        if len(items) >= 2 and file_sig_list:
            groups_raw = self._compute_stamp_dup_groups_raw(sdir, tuple(file_sig_list), loaded_masks=loaded_masks)
            meta_by_file = {str(it["file"]): it for it in items}
            for gid, grp in enumerate(groups_raw, 1):
                files = [str(f) for f in grp.get("files", []) if str(f) in meta_by_file]
                if len(files) < 2:
                    continue
                max_sim_map = grp.get("max_sim", {}) if isinstance(grp.get("max_sim"), dict) else {}
                keeper = self._pick_dup_keeper(files, meta_by_file)
                for fn in files:
                    it = meta_by_file[fn]
                    it["dup_group"] = gid
                    it["dup_count"] = len(files)
                    it["dup_score"] = round(float(max_sim_map.get(fn, 0.0)), 3)
                    it["dup_members"] = list(files)
                    it["dup_recommended"] = (fn == keeper)
        return items

    def get_init(self) -> Dict[str, object]:
        with self.lock:
            dirs = {k: str(v) for k, v in self.last_dirs.items()}
            st_dir = self.last_dirs["stamps"]
        self._prune_missing_results()
        prefs = self.load_prefs()
        config_rev = self.get_config_rev()
        dir_stats = self.inspect_dirs()
        return {
            "token": self.token,
            "dirs": dirs,
            "dir_stats": dir_stats,
            "input_count": int(dir_stats["input"]["count"]),
            "output_count": int(dir_stats["output"]["count"]),
            "media_rev": self.media_rev,
            "config_rev": config_rev,
            "stamps": self.list_stamps_info(st_dir),
            "prefs": prefs,
            "runtime": self.get_runtime_info(),
            "status": self.get_status(),
        }

    def get_status(self) -> Dict[str, object]:
        with self.lock:
            elapsed = 0.0
            if self.started_at > 0:
                end_t = time.time() if self.running else (self.finished_at or time.time())
                elapsed = max(0.0, end_t - self.started_at)
            eta: Optional[float] = None
            processed = self.done - self.skipped
            remaining = max(0, self.total - self.done)
            if self.running and remaining > 0:
                if self._vlm_concurrency > 1 and processed >= 1 and self._first_proc_t > 0:
                    wall_dt = max(0.05, (time.perf_counter() - self._first_proc_t) / processed)
                    eta = wall_dt * remaining
                elif self._proc_times:
                    recent = self._proc_times[-12:]
                    if len(recent) >= 5:
                        # Trim the single highest & lowest outlier so VLM/unmatched spikes don't swing ETA
                        s_rec = sorted(recent)[1:-1]
                        avg_dt = sum(s_rec) / len(s_rec)
                    else:
                        avg_dt = sum(recent) / len(recent)
                    cur_el = (time.perf_counter() - self._cur_img_t0) if self._cur_img_t0 > 0 else 0.0
                    rem_cur = max(0.0, avg_dt - cur_el) if cur_el > 0 else avg_dt
                    eta = rem_cur + avg_dt * max(0, remaining - 1)
            elif self.running and remaining == 0:
                eta = 0.0
            return {
                "running": self.running,
                "discover_running": self.discover_running,
                "discover_done_seq": self.discover_done_seq,
                "stamps_updated_seq": self.stamps_updated_seq,
                "discover_summary": self.discover_summary,
                "total": self.total,
                "done": self.done,
                "skipped": self.skipped,
                "processed": max(0, processed),
                "success": self.success,
                "vlm_fallback": self.vlm_fallback,
                "vlm_retry": self.vlm_retry,
                "unmatched": self.unmatched,
                "review": self.review,
                "elapsed": round(elapsed, 1),
                "eta": round(eta, 1) if eta is not None else None,
                "current_file": self.current_file,
                "matched_stats": dict(self.matched_stats),
                "logs": list(self.logs[-160:]),
                "results": list(self.results),
                "runtime": self.get_runtime_info(),
            }

    def upload_stamp(self, filename: str, data_b64: str) -> Dict[str, object]:
        if "," in data_b64:
            data_b64 = data_b64.split(",", 1)[1]
        raw = base64.b64decode(data_b64)
        fn = _safe_filename(filename)
        if Path(fn).suffix.lower() not in rwb.IMAGE_EXTS:
            raise ValueError("Unsupported image format (.png/.jpg/.webp/.bmp/.tif)")
        with self.lock:
            sdir = self.last_dirs["stamps"]
        sdir.mkdir(parents=True, exist_ok=True)
        out_p = sdir / fn
        out_p.write_bytes(raw)
        self._stamp_thumb_cache.pop(str(out_p.resolve()), None)
        self._stamp_check_cache.pop(str(out_p.resolve()), None)
        norm_fn = os.path.normcase(fn)
        _, _, config_rev = self._update_disabled_stamps(
            sdir,
            lambda cur: {x for x in cur if os.path.normcase(x) != norm_fn},
        )
        self._append_log(self._tr(f"已上传模板: {fn}", f"Uploaded template: {fn}"))
        return {"ok": True, "config_rev": config_rev, "stamps": self.list_stamps_info(sdir)}

    def delete_stamp(self, filename: str) -> Dict[str, object]:
        fn = _safe_filename(filename)
        with self.lock:
            sdir = self.last_dirs["stamps"]
        p = (sdir / fn).resolve()
        if not rwb.is_inside_dir(p, sdir) or not p.is_file():
            raise FileNotFoundError(f"Template not found: {fn}")
        p.unlink()
        self._stamp_thumb_cache.pop(str(p), None)
        self._stamp_check_cache.pop(str(p), None)
        norm_fn = os.path.normcase(p.name)
        _, _, config_rev = self._update_disabled_stamps(
            sdir,
            lambda cur: {x for x in cur if os.path.normcase(x) != norm_fn},
        )
        self._append_log(self._tr(f"已删除模板: {fn}", f"Deleted template: {fn}"))
        return {"ok": True, "config_rev": config_rev, "stamps": self.list_stamps_info(sdir)}

    def restore_original(self, input_rel: str, output_rel: str = "") -> Dict[str, object]:
        """Replace a processed output file with a verbatim copy of its matching original in input/."""
        in_rel = str(input_rel or "").replace("\\", "/").lstrip("/")
        out_rel_in = str(output_rel or "").replace("\\", "/").lstrip("/")
        if not in_rel:
            raise ValueError("Missing input_rel")
        with self.lock:
            in_dir = self.last_dirs["input"].resolve()
            out_dir = self.last_dirs["output"].resolve()
        src = (in_dir / in_rel).resolve()
        if not rwb.is_inside_dir(src, in_dir) or not src.is_file():
            raise FileNotFoundError(f"Original image not found in input/: {in_rel}")

        rel_path = src.relative_to(in_dir)
        copy_rel = str(rel_path).replace("\\", "/")
        same_dir_mode = (out_dir == in_dir)

        old_out: Optional[Path] = None
        if out_rel_in:
            cand = (out_dir / out_rel_in).resolve()
            if rwb.is_inside_dir(cand, out_dir):
                old_out = cand

        if same_dir_mode:
            if old_out is not None and old_out.exists() and old_out != src:
                old_out.unlink()
        else:
            copy_path = (out_dir / rel_path).resolve()
            if not rwb.is_inside_dir(copy_path, out_dir):
                raise ValueError("Invalid destination path")
            copy_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, copy_path)
            if old_out is not None and old_out.exists() and old_out != src and old_out != copy_path:
                old_out.unlink()

        updated_item: Optional[Dict[str, object]] = None
        with self.lock:
            self._thumb_cache.clear()
            self.media_rev += 1
            for it in self.results:
                if it.get("input_rel") == in_rel:
                    old_status = str(it.get("status", ""))
                    old_label = str(it.get("label", ""))
                    if old_status == "ok":
                        self.success = max(0, self.success - 1)
                    elif old_status == "vlm":
                        self.success = max(0, self.success - 1)
                        self.vlm_fallback = max(0, self.vlm_fallback - 1)
                    elif old_status == "review":
                        self.success = max(0, self.success - 1)
                        self.review = max(0, self.review - 1)
                        if old_label == "VLM":
                            self.vlm_fallback = max(0, self.vlm_fallback - 1)
                    elif old_status == "skipped":
                        self.skipped = max(0, self.skipped - 1)
                    if old_status != "unmatched":
                        self.unmatched += 1
                    it["status"] = "unmatched"
                    it["label"] = "Restored"
                    it["info"] = "restored original · copied"
                    it["output_rel"] = copy_rel
                    updated_item = dict(it)
                    break
            rev = self.media_rev

        self._append_log(self._tr(
            f"[恢复原图] {in_rel} -> output/{copy_rel}",
            f"[Restored original] {in_rel} -> output/{copy_rel}",
        ))
        return {
            "ok": True,
            "input_rel": in_rel,
            "output_rel": copy_rel,
            "media_rev": rev,
            "item": updated_item,
            "status": self.get_status(),
        }

    def probe_vlm(self, url: str, model: str, vlm_opts: Optional[Dict[str, object]] = None) -> Dict[str, object]:
        url = url.strip()
        model = model.strip() or "basalt-model"
        opts = vlm_opts or {}
        raw_tb = opts.get("think_budget", None)
        eff_tb: Optional[int] = None
        if raw_tb not in (None, "", -1, "-1"):
            try:
                eff_tb = int(raw_tb)
            except (TypeError, ValueError):
                eff_tb = None
        payload = rwb.build_vlm_payload(
            model=model,
            messages=[{"role": "user", "content": "Reply with OK"}],
            max_tokens=max(16, int(opts.get("max_tokens", 64) or 64)),
            temperature=float(opts.get("temperature", 0.0) or 0.0),
            think_mode=str(opts.get("think_mode", "auto") or "auto"),
            think_budget=eff_tb,
            extra_json=opts.get("extra_json", None),
        )
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                data = json.loads(r.read().decode("utf-8"))
            dt = (time.perf_counter() - t0) * 1000.0
            msg = data["choices"][0]["message"]
            reply = str(msg.get("content") or msg.get("reasoning_content") or "").strip()
            return {"ok": True, "ms": round(dt), "reply": reply[:80]}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def _safe_media_path(self, kind: str, rel: str) -> Optional[Path]:
        if kind not in {"input", "output", "debug", "stamps"}:
            return None
        base = self.last_dirs[kind]
        p = (base / rel).resolve()
        if not rwb.is_inside_dir(p, base) or not p.is_file():
            return None
        return p

    def get_media(self, kind: str, rel: str, thumb: bool = False) -> Tuple[bytes, str]:
        p = self._safe_media_path(kind, rel)
        if p is None:
            return b"", "text/plain"
        if thumb:
            mtime = p.stat().st_mtime
            ck = f"{p}|{mtime}"
            if ck not in self._thumb_cache:
                if len(self._thumb_cache) > 500:
                    self._thumb_cache.clear()
                self._thumb_cache[ck] = (mtime, _make_thumb_jpg(p, max_side=260))
            return self._thumb_cache[ck][1], "image/jpeg"
        ext = p.suffix.lower()
        if ext in {".jpg", ".jpeg"}:
            return p.read_bytes(), "image/jpeg"
        if ext == ".png":
            return p.read_bytes(), "image/png"
        if ext == ".webp":
            return p.read_bytes(), "image/webp"
        im = rwb.imread_unicode(p)
        if im is None:
            return b"", "text/plain"
        return _encode_png(im), "image/png"

    def launch_fix_gui(self) -> Dict[str, object]:
        gui_script = self.base_dir / "tools" / "fix_missed_gui.py"
        if not gui_script.exists():
            gui_script = self.base_dir / "fix_missed_gui.py"
        if not gui_script.exists():
            return {"ok": False, "error": "fix_missed_gui.py not found"}
        out_dir = self.last_dirs["output"]
        st_dir = self.last_dirs["stamps"]
        cmd = [sys.executable, str(gui_script), str(out_dir), "--stamps-dir", str(st_dir)]
        subprocess.Popen(cmd, cwd=str(self.base_dir))
        self._append_log("Launched fix_missed_gui.py")
        return {"ok": True}

    def stop_job(self) -> Dict[str, object]:
        if not self.running and not self.discover_running:
            return {"ok": True, "running": False, "discover_running": False}
        self.stop_event.set()
        self._append_log(self._tr("收到停止请求，将在当前图片处理完毕后停止...", "Stop requested; finishing current image before stopping..."))
        return {"ok": True, "running": self.running, "discover_running": self.discover_running}

    def start_discover(self, cfg: Dict[str, object]) -> Dict[str, object]:
        with self.lock:
            if self.running or self.discover_running:
                return {"ok": False, "error": "Another job is already running; wait or stop it first"}
            in_dir = self._resolve_dir(str(cfg.get("input_dir", "")), "input")
            st_dir = self._resolve_dir(str(cfg.get("stamps_dir", "")), "stamps")
            out_dir = self._resolve_dir(str(cfg.get("output_dir", "")), "output")
            dbg_dir = self._resolve_dir(str(cfg.get("debug_dir", "")), "debug")
            self.last_dirs = {"input": in_dir, "stamps": st_dir, "output": out_dir, "debug": dbg_dir}

            self.stop_event.clear()
            self.discover_running = True
            self.discover_summary = None
            self.started_at = time.time()
            self.finished_at = 0.0
            self.current_file = "VLM auto-discovery..."
            self.logs = []

        self.worker = threading.Thread(
            target=self._run_discover_worker,
            args=(cfg, in_dir, st_dir, out_dir, dbg_dir),
            daemon=True,
        )
        self.worker.start()
        return {"ok": True}

    def _run_discover_worker(
        self,
        cfg: Dict[str, object],
        in_dir: Path,
        st_dir: Path,
        out_dir: Path,
        dbg_dir: Path,
    ) -> None:
        summary: Optional[Dict[str, object]] = None
        try:
            vlm_url = str(cfg.get("vlm_url", "") or "").strip() or "http://127.0.0.1:8080/v1/chat/completions"
            vlm_model = str(cfg.get("vlm_model", "basalt-model") or "basalt-model").strip()
            sample = max(0, int(cfg.get("sample", 24)))
            min_images = max(1, int(cfg.get("min_images", 2)))
            save_singles = bool(min_images <= 1)
            use_unmatched = bool(cfg.get("use_unmatched", False))
            save_crops = bool(cfg.get("save_crops", False))
            scan_center = bool(cfg.get("scan_center", False))
            vlm_timeout = float(cfg.get("vlm_timeout", 60.0))
            vlm_concurrency = rwb.clamp_vlm_concurrency(cfg.get("vlm_concurrency", 1))
            vlm_opts = {
                "max_tokens": int(cfg.get("vlm_max_tokens", 1024) or 1024),
                "temperature": float(cfg.get("vlm_temperature", 0.0) or 0.0),
                "think_mode": str(cfg.get("vlm_think_mode", "auto") or "auto"),
                "think_budget": int(cfg.get("vlm_think_budget", -1)),
                "extra_json": str(cfg.get("vlm_extra_json", "") or ""),
                "img_format": str(cfg.get("vlm_img_format", "jpg") or "jpg"),
                "img_quality": int(cfg.get("vlm_img_quality", 90) or 90),
                "log_cb": self._append_log,
            }

            um_file: Optional[Path] = None
            if use_unmatched:
                dbg_um = dbg_dir / "_unmatched.txt"
                legacy_um = out_dir / "_unmatched.txt"
                um_file = dbg_um if dbg_um.exists() else legacy_um
            if use_unmatched and (um_file is None or not um_file.exists()):
                self._append_log(f"[Discover] Unmatched list not found: {dbg_dir / '_unmatched.txt'}")
                summary = {"ok": False, "error": "_unmatched.txt not found"}
                return
            crops_dir = (dbg_dir / "_auto_discover") if save_crops else None

            disabled_files = self._get_disabled_stamps_set(st_dir)
            summary = ads.discover_stamps(
                in_dir=in_dir,
                stamps_dir=st_dir,
                vlm_url=vlm_url,
                vlm_model=vlm_model,
                sample=sample,
                unmatched_file=um_file,
                min_images=min_images,
                save_singles=save_singles,
                scan_edges=True,
                scan_center=scan_center,
                save_crops_dir=crops_dir,
                timeout=vlm_timeout,
                vlm_opts=vlm_opts,
                vlm_concurrency=vlm_concurrency,
                ignore_files=disabled_files,
                log_cb=self._append_log,
                stop_check=self.stop_event.is_set,
            )
        except Exception as e:
            self._append_log(f"[Discover Error] {e}")
            summary = {"ok": False, "error": str(e)}
        finally:
            with self.lock:
                self.discover_running = False
                self.discover_summary = summary
                self.discover_done_seq += 1
                self.current_file = ""
                self.finished_at = time.time()

    def start_job(self, cfg: Dict[str, object]) -> Dict[str, object]:
        with self.lock:
            if self.running or self.discover_running:
                return {"ok": False, "error": "Another job is already running"}
            in_dir = self._resolve_dir(str(cfg.get("input_dir", "")), "input")
            st_dir = self._resolve_dir(str(cfg.get("stamps_dir", "")), "stamps")
            out_dir = self._resolve_dir(str(cfg.get("output_dir", "")), "output")
            dbg_dir = self._resolve_dir(str(cfg.get("debug_dir", "")), "debug")
            self.last_dirs = {"input": in_dir, "stamps": st_dir, "output": out_dir, "debug": dbg_dir}

            self.stop_event.clear()
            self.running = True
            self.total = 0
            self.done = 0
            self.skipped = 0
            self.success = 0
            self.vlm_fallback = 0
            self.vlm_retry = 0
            self.unmatched = 0
            self.review = 0
            self.started_at = time.time()
            self.finished_at = 0.0
            self._proc_times = []
            self._cur_img_t0 = 0.0
            self._first_proc_t = 0.0
            self._vlm_concurrency = 1
            self._active_files = {}
            self._priority_done.clear()
            self._active_rel_keys.clear()
            self.current_file = ""
            self.matched_stats = {}
            self.logs = []
            self.results = []

        self.worker = threading.Thread(target=self._run_worker, args=(cfg, in_dir, st_dir, out_dir, dbg_dir), daemon=True)
        self.worker.start()
        return {"ok": True}

    def _parse_job_cfg(self, cfg: Dict[str, object]) -> Dict[str, object]:
        mode = str(cfg.get("mode", "inpaint"))
        cleanup = str(cfg.get("cleanup", "lama"))
        lama_device = str(cfg.get("lama_device", self.lama_device) or "auto").strip().lower()
        with self.lock:
            self.lama_device = lama_device
            if self.fix_wb is not None:
                self.fix_wb.args.lama_device = lama_device
        min_scale = float(cfg.get("min_scale", 0.35))
        max_scale = float(cfg.get("max_scale", 2.50))
        angle_search = float(cfg.get("stamp_angle_search", 16.0))
        thresh = float(cfg.get("thresh", 0.45))
        edge_thresh = float(cfg.get("edge_thresh", 0.40))
        mask_thr = float(cfg.get("mask_thr", 0.13))
        dilate = int(cfg.get("dilate", 2))
        close_k = int(cfg.get("close_k", -1))
        multi_stamp = bool(cfg.get("multi_stamp", False))
        use_grid = not bool(cfg.get("no_grid", False))
        use_edge_scan = not bool(cfg.get("no_edge_scan", False))
        overwrite = bool(cfg.get("overwrite", False))
        copy_unmatched = bool(cfg.get("copy_unmatched", False))
        debug = bool(cfg.get("debug", True))
        texts_raw = str(cfg.get("texts", "") or "")
        force_vlm = bool(cfg.get("force_vlm", False))
        use_vlm = bool(cfg.get("use_vlm", False)) or force_vlm
        vlm_url = str(cfg.get("vlm_url", "") or "").strip() if use_vlm else ""
        vlm_model = str(cfg.get("vlm_model", "basalt-model") or "basalt-model").strip()
        vlm_verify = bool(cfg.get("vlm_verify", False)) and bool(vlm_url)
        vlm_save_stamps = bool(cfg.get("vlm_save_stamps", False)) and bool(vlm_url)
        vlm_pad = int(cfg.get("vlm_pad", 12))
        raw_ms = cfg.get("vlm_max_side", 1600)
        vlm_max_side = int(raw_ms) if raw_ms not in (None, "") else 1600
        vlm_timeout = float(cfg.get("vlm_timeout", 60.0))
        vlm_concurrency = rwb.clamp_vlm_concurrency(cfg.get("vlm_concurrency", 1))
        vlm_opts = {
            "max_tokens": int(cfg.get("vlm_max_tokens", 1024) or 1024),
            "temperature": float(cfg.get("vlm_temperature", 0.0) or 0.0),
            "think_mode": str(cfg.get("vlm_think_mode", "auto") or "auto"),
            "think_budget": int(cfg.get("vlm_think_budget", -1)),
            "extra_json": str(cfg.get("vlm_extra_json", "") or ""),
            "img_format": str(cfg.get("vlm_img_format", "jpg") or "jpg"),
            "img_quality": int(cfg.get("vlm_img_quality", 90) or 90),
            "log_cb": self._append_log,
        }
        args = argparse.Namespace(
            thresh=thresh,
            edge_thresh=edge_thresh,
            min_scale=min_scale,
            max_scale=max_scale,
            stamp_angle_search=angle_search,
            multi_stamp=multi_stamp,
            min_size=16,
            max_size=42,
            angle=25.0,
            angle_range=8.0,
            alpha=None,
        )
        return {
            "mode": mode,
            "cleanup": cleanup,
            "lama_device": lama_device,
            "edge_thresh": edge_thresh,
            "mask_thr": mask_thr,
            "dilate": dilate,
            "close_k": close_k,
            "use_grid": use_grid,
            "use_edge_scan": use_edge_scan,
            "overwrite": overwrite,
            "copy_unmatched": copy_unmatched,
            "debug": debug,
            "fallback_texts": rwb.parse_texts_arg(texts_raw),
            "vlm_url": vlm_url,
            "force_vlm": force_vlm,
            "vlm_model": vlm_model,
            "vlm_verify": vlm_verify,
            "vlm_save_stamps": vlm_save_stamps,
            "vlm_pad": vlm_pad,
            "vlm_max_side": vlm_max_side,
            "vlm_timeout": vlm_timeout,
            "vlm_concurrency": vlm_concurrency,
            "vlm_opts": vlm_opts,
            "args": args,
        }

    def _load_active_stamps(
        self,
        st_dir: Path,
        disabled_files: set[str],
        log_items: bool = True,
    ) -> Tuple[List[rwb.StampTemplate], int]:
        disabled_norm = {os.path.normcase(x) for x in disabled_files}
        disabled_skipped_cnt = 0
        stamps: List[rwb.StampTemplate] = []
        if st_dir.is_dir():
            for p in sorted(st_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in rwb.IMAGE_EXTS:
                    if os.path.normcase(p.name) in disabled_norm:
                        disabled_skipped_cnt += 1
                        if log_items:
                            self._append_log(self._tr(
                                f"[禁用模板] {p.name}（已跳过主动比对）",
                                f"[Disabled stamp] {p.name} (skipped in active matching)",
                            ))
                        continue
                    try:
                        st = rwb.load_stamp_template(p)
                        stamps.append(st)
                        if log_items:
                            self._append_log(self._tr(
                                f"[模板] {st.name}: {st.desc} -> {st.mask.shape[1]}x{st.mask.shape[0]} (占比={st.fill_ratio:.1%})",
                                f"[Stamp] {st.name}: {st.desc} -> {st.mask.shape[1]}x{st.mask.shape[0]} (fill={st.fill_ratio:.1%})",
                            ))
                    except Exception as e:
                        if log_items:
                            self._append_log(self._tr(f"[跳过模板] {p.name}: {e}", f"[Skip stamp] {p.name}: {e}"))
        return stamps, disabled_skipped_cnt

    def _yield_for_priority(self, priority: bool) -> None:
        if priority:
            return
        while True:
            with self._priority_lock:
                if self._priority_pending <= 0:
                    return
            if self.stop_event.is_set():
                return
            time.sleep(0.04)

    def _run_single_image(
        self,
        img: np.ndarray,
        rel_key: str,
        out_path: Path,
        out_rel: str,
        img_path: Path,
        copy_path: Path,
        copy_rel: str,
        dbg_path: Path,
        dbg_rel: str,
        same_dir_mode: bool,
        st_dir: Path,
        stamps: List[rwb.StampTemplate],
        disabled_files: set[str],
        font_info: Optional[Tuple[str, int]],
        jc: Dict[str, object],
        lama_lock: threading.Lock,
        stamps_lock: threading.Lock,
        verify_conc: int,
        progress_cb=None,
        priority: bool = False,
    ) -> Tuple[Dict[str, object], Dict[str, object]]:
        """Process one image using the shared OpenCV + optional VLM pipeline."""
        mode = str(jc["mode"])
        cleanup = str(jc["cleanup"])
        lama_device = str(jc["lama_device"])
        edge_thresh = float(jc["edge_thresh"])
        mask_thr = float(jc["mask_thr"])
        dilate = int(jc["dilate"])
        close_k = int(jc["close_k"])
        use_grid = bool(jc["use_grid"])
        use_edge_scan = bool(jc["use_edge_scan"])
        copy_unmatched = bool(jc["copy_unmatched"])
        debug = bool(jc["debug"])
        fallback_texts = list(jc["fallback_texts"])
        vlm_url = str(jc["vlm_url"])
        vlm_model = str(jc["vlm_model"])
        vlm_verify = bool(jc["vlm_verify"])
        vlm_save_stamps = bool(jc["vlm_save_stamps"])
        vlm_pad = int(jc["vlm_pad"])
        vlm_max_side = int(jc["vlm_max_side"])
        vlm_timeout = float(jc["vlm_timeout"])
        vlm_opts = dict(jc["vlm_opts"])
        args = jc["args"]

        t0 = time.perf_counter()
        H, W = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hp_cache: Dict[float, np.ndarray] = {}

        force_vlm = bool(jc.get("force_vlm", False))
        with stamps_lock:
            stamps_snap = list(stamps)
            hints_snap = [] if force_vlm else [st.name for st in stamps]

        if force_vlm:
            selected, best_overall = [], None
        else:
            if progress_cb:
                progress_cb(self._tr(f"{rel_key} · 匹配模板中...", f"{rel_key} · matching stamps..."))
            selected, best_overall = rwb.select_candidates_for_image(
                gray, stamps_snap, fallback_texts, font_info, args, hp_cache
            )

        # Unmatched -> VLM fallback or mark unmatched
        if not selected:
            diag = "VLM: no overlay found" if force_vlm else "no candidate"
            b_sc = 0.0
            b_loc, b_wh = (0, 0), (0, 0)
            if best_overall is not None:
                b_sc, b_val, b_ang, b_loc, b_wh = best_overall.best_info
                diag = f"best={best_overall.label} NCC={b_sc:.3f} s={b_val:.2f} da={b_ang:+.1f}°"

            if vlm_url:
                if progress_cb:
                    progress_cb(self._tr(f"{rel_key} · VLM 检测中...", f"{rel_key} · VLM detecting..."))
                cand_box = (b_loc[0], b_loc[1], b_loc[0] + b_wh[0], b_loc[1] + b_wh[1]) if (b_sc > 0.18 and b_wh[0] > 0) else None
                vlm_items = rwb.vlm_detect_watermarks_labeled(
                    img, vlm_url, vlm_model, max_side=vlm_max_side,
                    timeout=vlm_timeout, hint_names=hints_snap, candidate_box=cand_box,
                    vlm_opts=vlm_opts,
                )
                vlm_boxes = [b for b, _ in vlm_items]
                if vlm_boxes:
                    stamps_updated = False
                    if vlm_save_stamps:
                        with stamps_lock:
                            new_sts = rwb.try_save_vlm_stamps(
                                img, vlm_items, st_dir, stamps,
                                log_cb=self._append_log,
                                ignore_files=disabled_files,
                            )
                            if new_sts:
                                stamps_updated = True
                                with self.lock:
                                    self.stamps_updated_seq += 1
                    vlm_mask = np.zeros(gray.shape, dtype=np.uint8)
                    vis_v = img.copy()
                    padded_boxes: List[Tuple[int, int, int, int]] = []
                    for bx1, by1, bx2, by2 in vlm_boxes:
                        px1, py1 = max(0, bx1 - vlm_pad), max(0, by1 - vlm_pad)
                        px2, py2 = min(W, bx2 + vlm_pad), min(H, by2 + vlm_pad)
                        sm = rwb.build_vlm_stroke_mask(img, (bx1, by1, bx2, by2), pad=vlm_pad, dilate_px=3)
                        vlm_mask = cv2.bitwise_or(vlm_mask, sm)
                        padded_boxes.append((px1, py1, px2, py2))
                        if debug:
                            cv2.rectangle(vis_v, (px1, py1), (px2, py2), (0, 165, 255), 2)
                            cv2.putText(vis_v, "VLM", (max(2, px1), max(14, py1 - 4)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 165, 255), 1, cv2.LINE_AA)
                    mask_px = int(np.count_nonzero(vlm_mask))
                    if progress_cb:
                        progress_cb(self._tr(f"{rel_key} · 修补中 ({cleanup})...", f"{rel_key} · inpainting ({cleanup})..."))
                    self._yield_for_priority(priority)
                    with lama_lock:
                        out_u8 = rwb.inpaint_region(img.copy(), vlm_mask, cleanup, self.lama_box, lama_device=lama_device)
                    flagged = False
                    retry_cnt = 0
                    if vlm_verify:
                        if progress_cb:
                            progress_cb(self._tr(f"{rel_key} · VLM 验收中...", f"{rel_key} · VLM verifying..."))
                        checks = rwb.vlm_verify_boxes(
                            out_u8, padded_boxes, vlm_url, vlm_model,
                            vlm_timeout, vlm_opts=vlm_opts, concurrency=verify_conc,
                        )
                        bad_items = [(pb, res_boxes) for pb, is_clean, res_boxes in checks if not is_clean]
                        if bad_items:
                            rmask = rwb.build_vlm_retry_mask(out_u8, bad_items, pad=12, dilate_px=5)
                            self._yield_for_priority(priority)
                            with lama_lock:
                                out_u8 = rwb.inpaint_region(out_u8, rmask, cleanup, self.lama_box, lama_device=lama_device)
                            retry_cnt = len(bad_items)
                            rechecks = rwb.vlm_verify_boxes(
                                out_u8, [pb for pb, _ in bad_items], vlm_url, vlm_model,
                                vlm_timeout, vlm_opts=vlm_opts, concurrency=verify_conc,
                            )
                            if any(not ok for _, ok, _ in rechecks):
                                flagged = True
                    rwb.imwrite_unicode(out_path, out_u8)
                    if debug:
                        rwb.imwrite_unicode(dbg_path, vis_v)
                    dt = time.perf_counter() - t0
                    status_k = "review" if flagged else "vlm"
                    rwb._free_mem_if_needed(hp_cache, img.shape)
                    res_item = {
                        "name": rel_key,
                        "status": status_k,
                        "label": "VLM",
                        "info": f"{len(padded_boxes)} boxes · {dt:.1f}s" + (" · mask 0px" if mask_px == 0 else "") + (" · review" if flagged else ""),
                        "input_rel": rel_key,
                        "output_rel": out_rel,
                        "debug_rel": dbg_rel if debug else "",
                    }
                    meta = {
                        "status": status_k,
                        "label": "VLM",
                        "used_labels": ["VLM"],
                        "boxes": len(padded_boxes),
                        "flagged": flagged,
                        "dt": dt,
                        "vlm_retry": retry_cnt,
                        "mask_px": mask_px,
                        "accepted_any": False,
                        "stamps_updated": stamps_updated,
                    }
                    return res_item, meta

            if debug and best_overall is not None and b_sc > 0 and b_wh[0] > 0:
                vis_u = img.copy()
                cv2.rectangle(vis_u, b_loc, (b_loc[0] + b_wh[0], b_loc[1] + b_wh[1]), (0, 255, 255), 2)
                cv2.putText(vis_u, f"best {best_overall.label} {b_sc:.2f}",
                            (max(2, b_loc[0]), max(14, b_loc[1] - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
                rwb.imwrite_unicode(dbg_path, vis_u)
            copied = False
            if copy_unmatched and not same_dir_mode:
                copy_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(img_path, copy_path)
                copied = True
            dt_um = time.perf_counter() - t0
            res_item = {
                "name": rel_key,
                "status": "unmatched",
                "label": "Unmatched",
                "info": diag + (" · copied" if copied else ""),
                "input_rel": rel_key,
                "output_rel": copy_rel if copied else "",
                "debug_rel": dbg_rel if (debug and dbg_path.exists()) else "",
            }
            meta = {
                "status": "unmatched",
                "label": "Unmatched",
                "used_labels": [],
                "diag": diag,
                "copied": copied,
                "flagged": False,
                "dt": dt_um,
                "vlm_retry": 0,
                "mask_px": 0,
                "accepted_any": False,
                "stamps_updated": False,
            }
            return res_item, meta

        # OpenCV hit -> lattice & edge completion + inpaint
        all_hits: List[Tuple[str, rwb.Hit]] = []
        used_labels: List[str] = []
        grid_total, edge_total = 0, 0
        for cand in selected:
            used_labels.append(cand.label)
            if cand.stamp_obj is not None:
                with stamps_lock:
                    cand.stamp_obj.hint_scale = cand.best_info[1]
                    cand.stamp_obj.hint_angle = cand.best_info[2]
            extra_hits, gc, ec = rwb.complete_grid_and_edge_hits(
                gray, cand.hits, edge_thresh, use_grid=use_grid,
                use_edge_scan=use_edge_scan, hp_cache=hp_cache, stamp_obj=cand.stamp_obj,
            )
            grid_total += gc
            edge_total += ec
            for h in cand.hits + extra_hits:
                all_hits.append((cand.label, h))

        if len(selected) > 1:
            all_hits.sort(key=lambda t: t[1][0], reverse=True)
            deduped: List[Tuple[str, rwb.Hit]] = []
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
        stamp_map = {st.name: st for st in stamps_snap}
        accepted_any = False
        for lbl_name, (sc, x, y, tpl, _, _, src_tag) in all_hits:
            th, tw = tpl.shape
            st_meta = stamp_map.get(lbl_name)
            eff_close_k = close_k
            eff_dilate = dilate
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
            if mode == "inpaint":
                accepted, rest = False, None
                _, _, sm, a_used = rwb.refine_and_unblend_patch(
                    img, x, y, tpl, None, build_mask_only=True,
                    mask_thr=mask_thr, dilate_iter=eff_dilate, close_k=eff_close_k, roi_pad=roi_pad,
                )
            else:
                accepted, rest, sm, a_used = rwb.refine_and_unblend_patch(
                    img, x, y, tpl, None,
                    mask_thr=mask_thr, dilate_iter=eff_dilate, close_k=eff_close_k, roi_pad=roi_pad,
                )
            if accepted and rest is not None:
                accepted_any = True
                out[ry1:ry2, rx1:rx2] = rest
                clipped = (img[ry1:ry2, rx1:rx2].max(axis=2) >= 248) & (sm > 0)
                repair_mask[ry1:ry2, rx1:rx2] = cv2.bitwise_or(repair_mask[ry1:ry2, rx1:rx2], clipped.astype(np.uint8) * 255)
                color = (0, 220, 0)
                tag_txt = f"{src_tag}:ok {a_used:.2f}"
            else:
                repair_mask[ry1:ry2, rx1:rx2] = cv2.bitwise_or(repair_mask[ry1:ry2, rx1:rx2], sm)
                color = (255, 200, 0) if src_tag == "grid" else ((255, 0, 255) if src_tag == "edge" else (0, 0, 255))
                tag_txt = f"{src_tag} {sc:.2f}"
            if debug:
                cv2.rectangle(vis, (x, y), (x + tw, y + th), color, 2)
                cv2.putText(vis, tag_txt, (max(2, min(W - 88, x)), max(14, min(H - 6, y - 4))),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1, cv2.LINE_AA)

        out_u8 = np.clip(out, 0, 255).astype(np.uint8)
        mask_px = int(np.count_nonzero(repair_mask))
        if mask_px > 0:
            if progress_cb:
                progress_cb(self._tr(f"{rel_key} · 修补中 ({cleanup})...", f"{rel_key} · inpainting ({cleanup})..."))
            self._yield_for_priority(priority)
            with lama_lock:
                out_u8 = rwb.inpaint_region(out_u8, repair_mask, cleanup, self.lama_box, lama_device=lama_device)

        flagged = False
        retry_cnt = 0
        if vlm_url and vlm_verify and all_hits:
            if progress_cb:
                progress_cb(self._tr(f"{rel_key} · VLM 验收中...", f"{rel_key} · VLM verifying..."))
            hboxes = [
                (max(0, hx), max(0, hy), min(W, hx + htpl.shape[1]), min(H, hy + htpl.shape[0]))
                for _, (_, hx, hy, htpl, _, _, _) in all_hits[:6]
            ]
            checks = rwb.vlm_verify_boxes(
                out_u8, hboxes, vlm_url, vlm_model,
                vlm_timeout, vlm_opts=vlm_opts, concurrency=verify_conc,
            )
            bad_items = [(hb, res_boxes) for hb, is_clean, res_boxes in checks if not is_clean]
            if bad_items:
                rmask = np.zeros(gray.shape, dtype=np.uint8)
                for _, res_boxes in bad_items:
                    for rx1, ry1, rx2, ry2 in res_boxes:
                        cv2.rectangle(rmask, (max(0, rx1 - 12), max(0, ry1 - 12)), (min(W, rx2 + 12), min(H, ry2 + 12)), 255, -1)
                self._yield_for_priority(priority)
                with lama_lock:
                    out_u8 = rwb.inpaint_region(out_u8, rmask, cleanup, self.lama_box, lama_device=lama_device)
                retry_cnt = len(bad_items)
                rechecks = rwb.vlm_verify_boxes(
                    out_u8, [hb for hb, _ in bad_items], vlm_url, vlm_model,
                    vlm_timeout, vlm_opts=vlm_opts, concurrency=verify_conc,
                )
                if any(not ok for _, ok, _ in rechecks):
                    flagged = True

        rwb.imwrite_unicode(out_path, out_u8)
        if debug:
            rwb.imwrite_unicode(dbg_path, vis)
        dt = time.perf_counter() - t0
        lbl_str = "+".join(used_labels)
        status_k = "review" if flagged else "ok"
        zero_note = " · mask 0px" if (mask_px == 0 and not accepted_any) else ""
        rwb._free_mem_if_needed(hp_cache, img.shape)
        res_item = {
            "name": rel_key,
            "status": status_k,
            "label": lbl_str,
            "info": f"hits {len(all_hits)} (grid+{grid_total}, edge+{edge_total}) · {dt:.1f}s{zero_note}" + (" · review" if flagged else ""),
            "input_rel": rel_key,
            "output_rel": out_rel,
            "debug_rel": dbg_rel if debug else "",
        }
        meta = {
            "status": status_k,
            "label": lbl_str,
            "used_labels": used_labels,
            "hits": len(all_hits),
            "grid_total": grid_total,
            "edge_total": edge_total,
            "flagged": flagged,
            "dt": dt,
            "vlm_retry": retry_cnt,
            "mask_px": mask_px,
            "accepted_any": accepted_any,
            "stamps_updated": False,
        }
        return res_item, meta

    def reprocess_image(self, cfg: Dict[str, object]) -> Dict[str, object]:
        """Re-run watermark removal on a single image from input/ using current sidebar settings."""
        in_rel = str(cfg.get("input_rel", "") or "").replace("\\", "/").lstrip("/")
        if not in_rel:
            raise ValueError("Missing input_rel")
        with self.lock:
            if self.discover_running:
                return {"ok": False, "error": self._tr("模板自动发现运行中，请稍候再试", "Template discovery is running; please wait")}
            batch_running = bool(self.running)
        if not self._reprocess_lock.acquire(blocking=False):
            return {"ok": False, "error": self._tr("正在重新处理另一张图片，请稍候", "Another image is currently reprocessing")}
        with self._priority_lock:
            self._priority_pending += 1
        try:
            in_dir = self._resolve_dir(str(cfg.get("input_dir", "")), "input")
            st_dir = self._resolve_dir(str(cfg.get("stamps_dir", "")), "stamps")
            out_dir = self._resolve_dir(str(cfg.get("output_dir", "")), "output")
            dbg_dir = self._resolve_dir(str(cfg.get("debug_dir", "")), "debug")
            if not batch_running:
                with self.lock:
                    self.last_dirs = {"input": in_dir, "stamps": st_dir, "output": out_dir, "debug": dbg_dir}

            src = (in_dir / in_rel).resolve()
            if not rwb.is_inside_dir(src, in_dir) or not src.is_file():
                raise FileNotFoundError(f"Original image not found in input/: {in_rel}")

            rel_path_chk = src.relative_to(in_dir)
            rel_key_chk = str(rel_path_chk).replace("\\", "/")
            if batch_running:
                with self.lock:
                    if rel_key_chk in self._active_rel_keys:
                        return {
                            "ok": False,
                            "error": self._tr(
                                "该图片正在被批处理写入中，请稍候 1–2 秒重试",
                                "This image is currently being processed by the batch job; retry in a moment",
                            ),
                        }

            img = rwb.imread_unicode(src)
            if img is None:
                raise RuntimeError(f"Unable to read original image: {in_rel}")

            jc = self._parse_job_cfg(cfg)
            force_vlm = bool(jc.get("force_vlm", False))
            disabled_files = self._get_disabled_stamps_set(st_dir)
            fallback_texts = list(jc["fallback_texts"])
            vlm_url = str(jc["vlm_url"])
            if force_vlm:
                if not vlm_url:
                    return {"ok": False, "error": self._tr("请先填写 VLM API 地址", "Please set the VLM API URL first")}
                stamps, disabled_skipped_cnt = [], 0
            else:
                stamps, disabled_skipped_cnt = self._load_active_stamps(st_dir, disabled_files, log_items=False)
                if not stamps and not fallback_texts and not vlm_url:
                    err_msg = (
                        self._tr(
                            f"当前 {disabled_skipped_cnt} 个模板已全部禁用，请先启用至少一个模板、填写文字兜底或开启 VLM",
                            f"All {disabled_skipped_cnt} template(s) are disabled; enable at least one, set text fallback, or enable VLM",
                        )
                        if disabled_skipped_cnt > 0
                        else self._tr(
                            "未找到可用模板，请先添加模板、填写文字兜底或开启 VLM",
                            "No templates found; add a template, set text fallback, or enable VLM",
                        )
                    )
                    return {"ok": False, "error": err_msg}

            cleanup = str(jc["cleanup"])
            lama_device = str(jc["lama_device"])
            if cleanup == "lama":
                with self._lama_lock:
                    resolved_dev = rwb.resolve_lama_device(lama_device)
                    cur_lama = self.lama_box[0]
                    if batch_running and cur_lama is not None:
                        # Avoid unloading/switching GPU mid-batch while worker threads share the resident model.
                        res_dev = str(getattr(cur_lama, "device", resolved_dev))
                        if not rwb._same_torch_device(res_dev, resolved_dev):
                            jc["lama_device"] = res_dev
                    elif cur_lama is None or not rwb._same_torch_device(getattr(cur_lama, "device", ""), resolved_dev):
                        try:
                            rwb.ensure_lama_loaded(self.lama_box, lama_device)
                        except Exception as e:
                            self._append_log(self._tr(
                                f"[提示] LaMa 不可用 ({e})，将自动回退 Telea。",
                                f"[Info] LaMa unavailable ({e}); falling back to Telea.",
                            ))

            rel_path = src.relative_to(in_dir)
            rel_key = str(rel_path).replace("\\", "/")
            same_dir_mode = (out_dir.resolve() == in_dir.resolve())
            stem_out = f"{rel_path.stem}_clean.png" if same_dir_mode else f"{rel_path.stem}.png"
            out_path = out_dir / rel_path.parent / stem_out
            out_rel = str(out_path.relative_to(out_dir)).replace("\\", "/")
            copy_path = out_dir / rel_path
            copy_rel = str(rel_path).replace("\\", "/")
            dbg_path = dbg_dir / rel_path.parent / f"{rel_path.stem}_debug.png"
            dbg_rel = str(dbg_path.relative_to(dbg_dir)).replace("\\", "/")

            font_info = rwb.find_default_font()
            res_item, meta = self._run_single_image(
                img=img,
                rel_key=rel_key,
                out_path=out_path,
                out_rel=out_rel,
                img_path=src,
                copy_path=copy_path,
                copy_rel=copy_rel,
                dbg_path=dbg_path,
                dbg_rel=dbg_rel,
                same_dir_mode=same_dir_mode,
                st_dir=st_dir,
                stamps=stamps,
                disabled_files=disabled_files,
                font_info=font_info,
                jc=jc,
                lama_lock=self._lama_lock,
                stamps_lock=self._stamps_lock,
                verify_conc=int(jc["vlm_concurrency"]),
                progress_cb=None,
                priority=True,
            )

            new_status = str(meta["status"])
            new_label = str(meta["label"])
            with self.lock:
                self._thumb_cache.clear()
                self.media_rev += 1
                self.vlm_retry += int(meta.get("vlm_retry", 0))
                if batch_running or self.running:
                    self._priority_done.add(rel_key)
                updated = False
                for i, it in enumerate(self.results):
                    if it.get("input_rel") == rel_key:
                        old_status = str(it.get("status", ""))
                        old_label = str(it.get("label", ""))
                        if old_status == "ok":
                            self.success = max(0, self.success - 1)
                        elif old_status == "vlm":
                            self.success = max(0, self.success - 1)
                            self.vlm_fallback = max(0, self.vlm_fallback - 1)
                        elif old_status == "review":
                            self.success = max(0, self.success - 1)
                            self.review = max(0, self.review - 1)
                            if old_label == "VLM":
                                self.vlm_fallback = max(0, self.vlm_fallback - 1)
                        elif old_status == "skipped":
                            self.skipped = max(0, self.skipped - 1)
                        elif old_status == "unmatched":
                            self.unmatched = max(0, self.unmatched - 1)

                        if new_status == "ok":
                            self.success += 1
                        elif new_status == "vlm":
                            self.success += 1
                            self.vlm_fallback += 1
                        elif new_status == "review":
                            self.success += 1
                            self.review += 1
                            if new_label == "VLM":
                                self.vlm_fallback += 1
                        elif new_status == "unmatched":
                            self.unmatched += 1

                        self.results[i] = dict(res_item)
                        updated = True
                        break
                if not updated:
                    self.results.append(dict(res_item))
                    self.total = max(self.total, len(self.results))
                    self.done = min(self.total, self.done + 1)
                    if new_status == "ok":
                        self.success += 1
                    elif new_status == "vlm":
                        self.success += 1
                        self.vlm_fallback += 1
                    elif new_status == "review":
                        self.success += 1
                        self.review += 1
                        if new_label == "VLM":
                            self.vlm_fallback += 1
                    elif new_status == "unmatched":
                        self.unmatched += 1
                rev = self.media_rev

            mask_px = int(meta.get("mask_px", 0))
            accepted_any = bool(meta.get("accepted_any", False))
            dt = float(meta.get("dt", 0.0))
            warn_zero = (new_status in ("ok", "review") and new_label != "VLM" and mask_px == 0 and not accepted_any)
            tag_zh = "插队重跑" if batch_running else "重新去水印"
            tag_en = "Priority reprocess" if batch_running else "Reprocess"
            self._append_log(self._tr(
                f"[{tag_zh}] {rel_key} | {new_label} | {res_item['info']}",
                f"[{tag_en}] {rel_key} | {new_label} | {res_item['info']}",
            ))
            return {
                "ok": True,
                "input_rel": rel_key,
                "output_rel": str(res_item.get("output_rel", "")),
                "media_rev": rev,
                "item": res_item,
                "mask_px": mask_px,
                "accepted_any": accepted_any,
                "warn_zero_mask": warn_zero,
                "elapsed": round(dt, 1),
                "priority_jump": batch_running,
                "stamps_updated": bool(meta.get("stamps_updated", False)),
                "status": self.get_status(),
            }
        finally:
            with self._priority_lock:
                self._priority_pending = max(0, self._priority_pending - 1)
            self._reprocess_lock.release()

    def _run_worker(self, cfg: Dict[str, object], in_dir: Path, st_dir: Path, out_dir: Path, dbg_dir: Path) -> None:
        try:
            jc = self._parse_job_cfg(cfg)
            mode = str(jc["mode"])
            cleanup = str(jc["cleanup"])
            lama_device = str(jc["lama_device"])
            overwrite = bool(jc["overwrite"])
            copy_unmatched = bool(jc["copy_unmatched"])
            debug = bool(jc["debug"])
            fallback_texts = list(jc["fallback_texts"])
            vlm_url = str(jc["vlm_url"])
            vlm_model = str(jc["vlm_model"])
            vlm_verify = bool(jc["vlm_verify"])
            vlm_concurrency = int(jc["vlm_concurrency"])
            with self.lock:
                self._vlm_concurrency = vlm_concurrency if vlm_url else 1

            if not in_dir.exists():
                self._append_log(self._tr(f"[错误] 找不到输入目录: {in_dir}", f"[Error] Input directory not found: {in_dir}"))
                return

            with self.lock:
                self.current_file = self._tr("正在加载水印模板...", "Loading templates...")
            self._append_log(self._tr("[准备] 正在加载水印模板...", "[Setup] Loading watermark templates..."))

            disabled_files = self._get_disabled_stamps_set(st_dir)
            force_vlm = bool(jc.get("force_vlm", False))
            if force_vlm:
                if not vlm_url:
                    self._append_log(self._tr(
                        "[错误] 已开启强制 VLM，但未填写 VLM API 地址。",
                        "[Error] Force VLM is enabled, but VLM API URL is empty.",
                    ))
                    return
                stamps, disabled_skipped_cnt = [], 0
                self._append_log(self._tr(
                    "[模式] 已开启强制 VLM（跳过模板匹配，保留当前模板启用/禁用状态）",
                    "[Mode] Force VLM enabled (skipping template matching; preserving template enabled/disabled state)",
                ))
            else:
                stamps, disabled_skipped_cnt = self._load_active_stamps(st_dir, disabled_files, log_items=True)

            font_info = rwb.find_default_font()
            if not force_vlm and not stamps and not fallback_texts and not vlm_url:
                if disabled_skipped_cnt > 0:
                    self._append_log(self._tr(
                        f"[错误] {st_dir} 中的 {disabled_skipped_cnt} 个模板已全部禁用，且未填写文字兜底或启用 VLM。",
                        f"[Error] All {disabled_skipped_cnt} template(s) in {st_dir} are disabled, and no text fallback or VLM is enabled.",
                    ))
                else:
                    self._append_log(self._tr(
                        f"[错误] {st_dir} 中未找到模板，且未填写文字兜底。",
                        f"[Error] No templates found in {st_dir} and no text fallback set.",
                    ))
                return
            if not force_vlm and not stamps and not fallback_texts and vlm_url:
                self._append_log(self._tr(
                    f"[提示] 当前无启用模板（已禁用 {disabled_skipped_cnt} 个），将仅使用 VLM 检测。",
                    f"[Info] No active templates ({disabled_skipped_cnt} disabled); running in VLM-only mode.",
                ))

            with self.lock:
                self.current_file = self._tr("正在扫描 input 目录...", "Scanning input directory...")
            self._append_log(self._tr("[准备] 正在扫描 input 目录...", "[Setup] Scanning input directory..."))
            exclude_dirs = [st_dir, dbg_dir]
            if out_dir.resolve() != in_dir.resolve():
                exclude_dirs.append(out_dir)
            images = rwb.collect_images(in_dir, exclude_dirs)
            if not images:
                self._append_log(self._tr(f"[提示] {in_dir} 中未找到图片。", f"[Info] No images found in {in_dir}."))
                return

            with self.lock:
                self.total = len(images)

            if debug and stamps:
                st_dbg = dbg_dir / "_stamps"
                for st in stamps:
                    rwb.imwrite_unicode(st_dbg / f"{st.name}_extracted.png", np.clip(st.mask * 255.0, 0, 255).astype(np.uint8))

            same_dir_mode = (out_dir.resolve() == in_dir.resolve())
            lama_box = self.lama_box
            stamp_hint_names = [st.name for st in stamps]
            unmatched_records: List[Tuple[str, str]] = []
            review_records: List[str] = []

            # Count pending images quickly so we only pre-load LaMa when work remains
            pending_count = len(images)
            if not overwrite:
                pending_count = 0
                for _p in images:
                    _rp = _p.relative_to(in_dir)
                    _stem = f"{_rp.stem}_clean.png" if same_dir_mode else f"{_rp.stem}.png"
                    _op = out_dir / _rp.parent / _stem
                    _cp = out_dir / _rp
                    if not (_op.exists() or (copy_unmatched and not same_dir_mode and _cp.exists())):
                        pending_count += 1

            dev_tag = ""
            if cleanup == "lama":
                resolved_dev = rwb.resolve_lama_device(lama_device)
                dev_tag = f" ({resolved_dev})"
                if pending_count > 0:
                    cur_lama = lama_box[0]
                    need_load = cur_lama is None or not rwb._same_torch_device(getattr(cur_lama, "device", ""), resolved_dev)
                    if need_load:
                        with self.lock:
                            self.current_file = self._tr(
                                f"正在加载 LaMa 到 {resolved_dev}...",
                                f"Loading LaMa on {resolved_dev}...",
                            )
                        self._append_log(self._tr(
                            f"[模型] 正在加载 SimpleLama 到 {resolved_dev}（首次加载可能需要 5–15 秒）...",
                            f"[Model] Loading SimpleLama on {resolved_dev} (first load may take 5-15s)...",
                        ))
                        t_lm = time.perf_counter()
                        try:
                            inst = rwb.ensure_lama_loaded(lama_box, lama_device)
                            loaded_dev = str(getattr(inst, "device", resolved_dev))
                            self._append_log(self._tr(
                                f"[模型] SimpleLama 已就绪 ({loaded_dev}, {time.perf_counter() - t_lm:.1f}s)",
                                f"[Model] SimpleLama ready ({loaded_dev}, {time.perf_counter() - t_lm:.1f}s)",
                            ))
                        except Exception as e:
                            self._append_log(self._tr(
                                f"[提示] LaMa 不可用 ({e})，将自动回退 Telea。",
                                f"[Info] LaMa unavailable ({e}); falling back to Telea.",
                            ))
                    else:
                        self._append_log(self._tr(
                            f"[模型] 复用已常驻的 SimpleLama ({getattr(cur_lama, 'device', resolved_dev)})",
                            f"[Model] Reusing resident SimpleLama ({getattr(cur_lama, 'device', resolved_dev)})",
                        ))

            self._append_log(
                (f"开始批处理：共 {len(images)} 张（待处理 {pending_count} 张）| 启用模板 {len(stamps)} 个"
                 + (f"（已禁用 {disabled_skipped_cnt}）" if disabled_skipped_cnt else "")
                 + f" | {mode}/{cleanup}{dev_tag}"
                 if self.ui_lang != "en"
                 else f"Starting batch: {len(images)} images ({pending_count} pending) | stamps={len(stamps)}"
                 + (f" ({disabled_skipped_cnt} disabled)" if disabled_skipped_cnt else "")
                 + f" | {mode}/{cleanup}{dev_tag}")
                + (f" | VLM={vlm_model} (verify={'ON' if vlm_verify else 'OFF'}, conc={vlm_concurrency})" if vlm_url else "")
            )
            resume_logged = False
            lama_lock = self._lama_lock
            stamps_lock = self._stamps_lock
            use_pool = bool(vlm_url and vlm_concurrency > 1 and pending_count > 1)
            verify_conc = 1 if use_pool else vlm_concurrency

            def _set_active(idx_i: int, label_txt: str) -> None:
                with self.lock:
                    if not use_pool:
                        self.current_file = label_txt
                    else:
                        self._active_files[idx_i] = label_txt
                        self.current_file = self._tr(
                            f"并发 {len(self._active_files)}/{vlm_concurrency} · {label_txt}",
                            f"{len(self._active_files)}/{vlm_concurrency} active · {label_txt}",
                        )

            def _clear_active(idx_i: int) -> None:
                with self.lock:
                    self._active_files.pop(idx_i, None)
                    if use_pool and self._active_files:
                        first_txt = next(iter(self._active_files.values()))
                        self.current_file = self._tr(
                            f"并发 {len(self._active_files)}/{vlm_concurrency} · {first_txt}",
                            f"{len(self._active_files)}/{vlm_concurrency} active · {first_txt}",
                        )

            pending_tasks: List[Tuple[int, Path, Path, str, Path, str, Path, str]] = []
            for idx, img_path in enumerate(images, 1):
                rel_path = img_path.relative_to(in_dir)
                rel_key = str(rel_path).replace("\\", "/")
                stem_out = f"{rel_path.stem}_clean.png" if same_dir_mode else f"{rel_path.stem}.png"
                out_path = out_dir / rel_path.parent / stem_out
                out_rel = str(out_path.relative_to(out_dir)).replace("\\", "/")
                copy_path = out_dir / rel_path
                copy_rel = str(rel_path).replace("\\", "/")
                dbg_path = dbg_dir / rel_path.parent / f"{rel_path.stem}_debug.png"
                dbg_rel = str(dbg_path.relative_to(dbg_dir)).replace("\\", "/")

                already_done = out_path.exists() or (copy_unmatched and not same_dir_mode and copy_path.exists())
                if already_done and not overwrite:
                    with self.lock:
                        self.skipped += 1
                        self.done += 1
                        self.results.append({
                            "name": rel_key,
                            "status": "skipped",
                            "label": "Skip",
                            "info": "exists in output/",
                            "input_rel": rel_key,
                            "output_rel": out_rel if out_path.exists() else copy_rel,
                            "debug_rel": dbg_rel if dbg_path.exists() else "",
                        })
                    continue

                if not resume_logged and self.skipped > 0:
                    resume_logged = True
                    self._append_log(self._tr(
                        f"[断点续跑] 已跳过 {self.skipped} 张已有成品，从 [{idx}/{len(images)}] {rel_key} 开始处理...",
                        f"[Resume] Skipped {self.skipped} existing files; starting at [{idx}/{len(images)}] {rel_key}...",
                    ))
                pending_tasks.append((idx, img_path, out_path, out_rel, copy_path, copy_rel, dbg_path, dbg_rel))

            def _process_task(task: Tuple[int, Path, Path, str, Path, str, Path, str]) -> None:
                idx, img_path, out_path, out_rel, copy_path, copy_rel, dbg_path, dbg_rel = task
                rel_key = str(img_path.relative_to(in_dir)).replace("\\", "/")
                with self.lock:
                    if rel_key in self._priority_done:
                        self._append_log(self._tr(
                            f"[{idx}/{len(images)}] [跳过] {rel_key}（已插队重新处理）",
                            f"[{idx}/{len(images)}] [Skip] {rel_key} (already priority-reprocessed)",
                        ))
                        return
                    self._active_rel_keys.add(rel_key)
                _set_active(idx, rel_key)
                try:
                    img = rwb.imread_unicode(img_path)
                    if img is None:
                        with self.lock:
                            self.skipped += 1
                            self.done += 1
                        self._append_log(self._tr(f"[{idx}/{len(images)}] [跳过] 无法读取 {rel_key}", f"[{idx}/{len(images)}] [Skip] Unable to read {rel_key}"))
                        return

                    t0 = time.perf_counter()
                    with self.lock:
                        if self._first_proc_t == 0.0:
                            self._first_proc_t = t0
                        if not use_pool:
                            self._cur_img_t0 = t0

                    res_item, meta = self._run_single_image(
                        img=img,
                        rel_key=rel_key,
                        out_path=out_path,
                        out_rel=out_rel,
                        img_path=img_path,
                        copy_path=copy_path,
                        copy_rel=copy_rel,
                        dbg_path=dbg_path,
                        dbg_rel=dbg_rel,
                        same_dir_mode=same_dir_mode,
                        st_dir=st_dir,
                        stamps=stamps,
                        disabled_files=disabled_files,
                        font_info=font_info,
                        jc=jc,
                        lama_lock=lama_lock,
                        stamps_lock=stamps_lock,
                        verify_conc=verify_conc,
                        progress_cb=lambda txt: _set_active(idx, txt),
                    )
                    st_k = str(meta["status"])
                    flagged = bool(meta["flagged"])
                    dt = float(meta["dt"])
                    with self.lock:
                        self._proc_times.append(dt)
                        if not use_pool:
                            self._cur_img_t0 = 0.0
                        self.done += 1
                        self.vlm_retry += int(meta.get("vlm_retry", 0))
                        if st_k == "unmatched":
                            unmatched_records.append((rel_key, str(meta.get("diag", ""))))
                            self.unmatched += 1
                        elif st_k in ("vlm", "review") and meta.get("label") == "VLM":
                            if flagged:
                                review_records.append(rel_key)
                                self.review += 1
                            self.success += 1
                            self.vlm_fallback += 1
                            self.matched_stats["VLM"] = self.matched_stats.get("VLM", 0) + 1
                        else:
                            if flagged:
                                review_records.append(rel_key)
                                self.review += 1
                            self.success += 1
                            for ul in meta.get("used_labels", []):
                                self.matched_stats[ul] = self.matched_stats.get(ul, 0) + 1
                        self.results.append(res_item)

                    if st_k == "unmatched":
                        copied = bool(meta.get("copied", False))
                        diag = str(meta.get("diag", ""))
                        self._append_log(self._tr(
                            f"[{idx}/{len(images)}] [{'未匹配-已复制' if copied else '未匹配'}] {rel_key} | {diag}",
                            f"[{idx}/{len(images)}] [{'Unmatched-copied' if copied else 'Unmatched'}] {rel_key} | {diag}",
                        ))
                    elif meta.get("label") == "VLM":
                        n_b = int(meta.get("boxes", 0))
                        self._append_log(self._tr(
                            f"[{idx}/{len(images)}] [VLM兜底] {rel_key} | {n_b} 框{' [待复核]' if flagged else ''} ({dt:.1f}s)",
                            f"[{idx}/{len(images)}] [VLM] {rel_key} | {n_b} boxes{' [review]' if flagged else ''} ({dt:.1f}s)",
                        ))
                    else:
                        lbl_str = str(meta.get("label", ""))
                        n_h = int(meta.get("hits", 0))
                        g_t = int(meta.get("grid_total", 0))
                        e_t = int(meta.get("edge_total", 0))
                        self._append_log(self._tr(
                            f"[{idx}/{len(images)}] [完成] {rel_key} | {lbl_str} | 命中={n_h} (晶格+{g_t}, 边缘+{e_t}){' [待复核]' if flagged else ''} ({dt:.1f}s)",
                            f"[{idx}/{len(images)}] [Done] {rel_key} | {lbl_str} | hits={n_h} (grid+{g_t}, edge+{e_t}){' [review]' if flagged else ''} ({dt:.1f}s)",
                        ))
                finally:
                    with self.lock:
                        self._active_rel_keys.discard(rel_key)
                    _clear_active(idx)

            if use_pool:
                with ThreadPoolExecutor(max_workers=vlm_concurrency) as ex:
                    it = iter(pending_tasks)
                    in_flight = set()
                    stopped = False
                    while True:
                        while not stopped and len(in_flight) < vlm_concurrency:
                            if self.stop_event.is_set():
                                self._append_log(self._tr("已按用户请求停止批处理。", "Batch stopped on user request."))
                                stopped = True
                                break
                            self._yield_for_priority(False)
                            if self.stop_event.is_set():
                                self._append_log(self._tr("已按用户请求停止批处理。", "Batch stopped on user request."))
                                stopped = True
                                break
                            try:
                                in_flight.add(ex.submit(_process_task, next(it)))
                            except StopIteration:
                                break
                        if not in_flight:
                            break
                        done_set, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                        for f in done_set:
                            f.result()
            else:
                for task in pending_tasks:
                    if self.stop_event.is_set():
                        self._append_log(self._tr("已按用户请求停止批处理。", "Batch stopped on user request."))
                        break
                    self._yield_for_priority(False)
                    if self.stop_event.is_set():
                        self._append_log(self._tr("已按用户请求停止批处理。", "Batch stopped on user request."))
                        break
                    _process_task(task)

            # Write summary lists into debug/ so output/ stays pure images
            unmatched_log = dbg_dir / "_unmatched.txt"
            if unmatched_records:
                dbg_dir.mkdir(parents=True, exist_ok=True)
                unmatched_log.write_text("\n".join(f"{n}\t{d}" for n, d in unmatched_records) + "\n", encoding="utf-8")
            elif unmatched_log.exists():
                unmatched_log.unlink()
            review_log = dbg_dir / "_review.txt"
            if review_records:
                dbg_dir.mkdir(parents=True, exist_ok=True)
                review_log.write_text("\n".join(review_records) + "\n", encoding="utf-8")
            elif review_log.exists():
                review_log.unlink()

            self._append_log(self._tr(
                f"=== 批处理结束 === 完成 {self.done}/{self.total} | 成功 {self.success} | 跳过 {self.skipped} | VLM兜底 {self.vlm_fallback} | 未匹配 {self.unmatched} | 待复核 {self.review}",
                f"=== Batch Finished === done={self.done}/{self.total} | success={self.success} | skipped={self.skipped} | vlm_fallback={self.vlm_fallback} | unmatched={self.unmatched} | review={self.review}",
            ))
        except Exception as e:
            self._append_log(self._tr(f"[致命错误] {e}", f"[Fatal Error] {e}"))
        finally:
            with self.lock:
                self.running = False
                self._cur_img_t0 = 0.0
                self._active_files = {}
                self._active_rel_keys.clear()
                self._priority_done.clear()
                self.current_file = ""
                self.finished_at = time.time()


# ---------------------------------------------------------------------------
# Single-file HTML/CSS/JS frontend workbench
# ---------------------------------------------------------------------------

BATCH_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Watermark Workbench</title>
<style>
  :root {
    --bg: #0c0f14;
    --surface: #12161f;
    --card: #171d29;
    --card-hi: #1d2433;
    --border: #252e40;
    --border-hi: #36435c;
    --text: #e9edf5;
    --muted: #8b96ad;
    --accent: #4f7cff;
    --accent-2: #6d5dfc;
    --accent-h: #3b68f0;
    --ok: #22c55e;
    --vlm: #f59e0b;
    --purple: #a78bfa;
    --bad: #ef4444;
    --radius: 10px;
    --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", "Inter", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif;
    --font-mono: ui-monospace, SFMono-Regular, "Cascadia Mono", Consolas, "Liberation Mono", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", monospace;
    --ease: cubic-bezier(0.22, 1, 0.36, 1);
    --ease-snappy: cubic-bezier(0.2, 0.8, 0.2, 1);
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; height: 100%; background: var(--bg); color: var(--text);
    font: 13px/1.45 var(--font-sans);
    overflow: hidden;
  }
  .app { display: grid; grid-template-rows: 54px 1fr; height: 100vh; }
  .batch-view { --sidebar-w: 364px; display: grid; grid-template-columns: var(--sidebar-w) 6px minmax(0, 1fr); min-height: 0; overflow: hidden; animation: viewFadeIn .22s var(--ease); }
  .batch-view.hidden { display: none; }
  .sidebar-resizer {
    position: relative; background: var(--surface); border-right: 1px solid var(--border);
    cursor: col-resize; touch-action: none; user-select: none; transition: border-color .16s var(--ease);
  }
  .sidebar-resizer::after {
    content: ""; position: absolute; top: 0; bottom: 0; left: 50%; width: 2px;
    transform: translateX(-50%); background: transparent; transition: background-color .16s var(--ease);
  }
  .sidebar-resizer:hover::after, .sidebar-resizer.dragging::after { background: var(--accent); }
  .sidebar-resizer:hover, .sidebar-resizer.dragging { border-right-color: var(--accent); }
  body.resizing-sidebar, body.resizing-sidebar * { cursor: col-resize !important; user-select: none !important; }
  body.resizing-y, body.resizing-y * { cursor: row-resize !important; user-select: none !important; }
  .fix-view { display: none; min-height: 0; width: 100%; height: 100%; background: var(--bg); }
  .fix-view.show { display: block; animation: viewFadeIn .22s var(--ease); }
  .fix-view iframe { width: 100%; height: 100%; border: 0; display: block; }
  @keyframes viewFadeIn { from { opacity: 0; transform: translateY(3px); } to { opacity: 1; transform: translateY(0); } }

  /* Topbar */
  .topbar {
    display: flex; align-items: center; gap: 10px; padding: 0 16px;
    background: linear-gradient(180deg, #151a25 0%, #11151e 100%);
    border-bottom: 1px solid var(--border);
  }
  .brand { display: flex; align-items: center; gap: 8px; font-weight: 750; font-size: 14.5px; letter-spacing: .1px; margin-right: 4px; }
  .brand-mark {
    width: 24px; height: 24px; border-radius: 7px;
    background: linear-gradient(135deg, var(--accent), var(--accent-2));
    display: inline-flex; align-items: center; justify-content: center; font-size: 13px; color: #fff;
    box-shadow: 0 2px 10px rgba(79, 124, 255, .35);
  }
  .brand span { color: #93b4ff; font-weight: 600; }
  .nav-tabs, .seg-group { display: inline-flex; background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 3px; gap: 2px; align-items: center; }
  .nav-tab, .seg-btn {
    background: transparent; color: var(--muted); border: 0; border-radius: 6px;
    padding: 5px 13px; font-size: 12px; font-weight: 600; cursor: pointer;
    transition: background-color .16s var(--ease), color .16s var(--ease), box-shadow .16s var(--ease), transform .1s var(--ease-snappy);
    white-space: nowrap;
  }
  .seg-btn { padding: 4px 10px; font-size: 11.5px; }
  .nav-tab:hover, .seg-btn:hover { color: var(--text); }
  .nav-tab:active, .seg-btn:active { transform: scale(0.96); }
  .nav-tab.active, .seg-btn.active {
    background: linear-gradient(135deg, var(--accent), var(--accent-2));
    color: #fff; box-shadow: 0 2px 8px rgba(79, 124, 255, .3);
  }
  .spacer { flex: 1; }
  .state-pill {
    display: inline-flex; align-items: center; gap: 6px;
    font-size: 11.5px; padding: 3px 10px; border-radius: 99px;
    background: var(--card); border: 1px solid var(--border); color: #cbd5e1;
  }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: #64748b; transition: background-color .2s var(--ease), box-shadow .2s var(--ease); }
  .dot.run { background: var(--ok); box-shadow: 0 0 8px var(--ok); animation: pulse 1.4s ease-in-out infinite; }
  .dot.disc { background: var(--vlm); box-shadow: 0 0 8px var(--vlm); animation: pulse 1.4s ease-in-out infinite; }
  @keyframes pulse { 0%, 100% { opacity: 1; transform: scale(1); } 50% { opacity: .45; transform: scale(0.88); } }

  .btn {
    background: var(--card); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 6px 12px; font-size: 12px; font-weight: 500; cursor: pointer;
    display: inline-flex; align-items: center; justify-content: center; gap: 6px;
    transition: background-color .15s var(--ease), border-color .15s var(--ease), color .15s var(--ease), filter .15s var(--ease), transform .1s var(--ease-snappy), box-shadow .15s var(--ease);
    white-space: nowrap;
  }
  .btn:hover:not(:disabled) { background: var(--card-hi); border-color: var(--border-hi); }
  .btn:active:not(:disabled) { transform: scale(0.97); }
  .btn:disabled { opacity: .45; cursor: not-allowed; }
  .btn.primary {
    background: linear-gradient(135deg, var(--accent), var(--accent-2));
    border-color: transparent; color: #fff; font-weight: 600;
    box-shadow: 0 2px 10px rgba(79, 124, 255, .28);
  }
  .btn.primary:hover:not(:disabled) { filter: brightness(1.08); box-shadow: 0 4px 14px rgba(79, 124, 255, .36); }
  .btn.danger { background: rgba(153, 27, 27, .35); border-color: #b91c1c; color: #fecaca; font-weight: 600; }
  .btn.danger:hover:not(:disabled) { background: rgba(185, 28, 28, .55); }
  .btn.run-toggle { min-width: 96px; }
  .btn.sm { padding: 4px 9px; font-size: 11.5px; border-radius: 6px; }
  .btn.ghost { background: transparent; border-color: transparent; color: var(--muted); }
  .btn.ghost:hover:not(:disabled) { color: var(--text); background: var(--card); }
  .ui-icon { width: 15px; height: 15px; display: block; flex-shrink: 0; pointer-events: none; }
  .btn-icon { width: 30px; height: 30px; padding: 0; flex-shrink: 0; justify-content: center; gap: 0; }
  .btn-icon.btn-sm { width: 26px; height: 26px; }
  .btn-icon.btn-sm .ui-icon { width: 14px; height: 14px; }
  .lang-btn { min-width: 54px; font-weight: 600; letter-spacing: .3px; }

  /* Sidebar */
  .sidebar {
    background: var(--surface); min-width: 0;
    overflow-y: auto; overflow-x: hidden; padding: 14px; display: flex; flex-direction: column; gap: 12px;
  }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 10px 12px; display: flex; flex-direction: column; min-width: 0;
    box-shadow: 0 1px 0 rgba(255,255,255,.02) inset;
    transition: border-color .18s var(--ease);
  }
  .card:hover { border-color: var(--border-hi); }
  .card-title {
    font-size: 11px; font-weight: 700; color: var(--muted);
    text-transform: uppercase; letter-spacing: .6px;
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
    cursor: pointer; user-select: none; min-height: 22px;
    transition: color .15s var(--ease);
  }
  .card-title:hover { color: #cbd5e1; }
  .card-title-main { display: inline-flex; align-items: center; gap: 5px; min-width: 0; }
  .card-title-actions { display: inline-flex; align-items: center; gap: 5px; flex-shrink: 0; }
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
  .card-body-wrap {
    display: grid; grid-template-rows: 1fr; opacity: 1;
    transition: grid-template-rows .24s var(--ease), opacity .18s var(--ease);
  }
  .card.collapsed > .card-body-wrap { grid-template-rows: 0fr; opacity: 0; pointer-events: none; }
  .card-body { display: flex; flex-direction: column; gap: 9px; min-width: 0; min-height: 0; overflow: hidden; padding-top: 9px; transition: padding-top .24s var(--ease); }
  .card.collapsed > .card-body-wrap > .card-body { padding-top: 0; }
  .field { display: flex; flex-direction: column; gap: 4px; min-width: 0; }
  .field label { font-size: 11.5px; color: #b8c2d6; display: flex; justify-content: space-between; align-items: center; gap: 8px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .has-tip { text-decoration: none; }
  .field label[data-tip], .field label[data-i18n-tip], .chk[data-tip], .chk[data-i18n-tip] { cursor: help; }
  .chk[data-tip] input, .chk[data-i18n-tip] input { cursor: pointer; }
  .region-box {
    --region-h: 104px;
    display: flex; flex-direction: column; min-width: 0;
    background: var(--bg); border: 1px solid var(--border); border-radius: 8px;
    overflow: hidden; transition: border-color .16s var(--ease), box-shadow .16s var(--ease);
  }
  .region-box:focus-within { border-color: var(--accent); box-shadow: 0 0 0 2px rgba(79, 124, 255, .14); }
  .region-head {
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
    padding: 5px 8px; border-bottom: 1px solid var(--border); background: rgba(255,255,255,.02);
  }
  .region-title { font-size: 11px; font-weight: 600; color: #b8c2d6; cursor: help; }
  .region-btn { padding: 2px 7px; font-size: 10.5px; }
  .region-input-wrap { height: var(--region-h); min-height: 60px; display: flex; flex-direction: column; }
  .region-input-wrap textarea {
    flex: 1; width: 100%; height: 100%; min-height: 0; resize: none; border: 0; border-radius: 0;
    background: transparent; color: var(--text); padding: 7px 9px; outline: none;
    font-family: var(--font-mono); font-size: 11.5px; line-height: 1.5;
  }
  .region-resizer-y {
    height: 7px; cursor: row-resize; touch-action: none; user-select: none;
    position: relative; background: transparent; border-top: 1px solid transparent;
    transition: background-color .16s var(--ease), border-color .16s var(--ease);
  }
  .region-resizer-y::after {
    content: ""; position: absolute; left: 50%; top: 50%; width: 28px; height: 2px;
    transform: translate(-50%, -50%); border-radius: 2px; background: var(--border-hi);
    transition: background-color .16s var(--ease), width .16s var(--ease);
  }
  .region-resizer-y:hover::after, .region-resizer-y.dragging::after { background: var(--accent); width: 42px; }
  .region-resizer-y:hover, .region-resizer-y.dragging { background: rgba(79, 124, 255, .08); }
  .dir-row { display: flex; align-items: center; gap: 6px; min-width: 0; }
  .dir-row input[type=text] { flex: 1; min-width: 0; }
  .dir-browse-btn { flex-shrink: 0; width: 29px; height: 29px; padding: 0; }
  .dir-browse-btn.is-busy { opacity: .65; animation: pulse 1s ease-in-out infinite; }
  .dir-status {
    display: inline-flex; align-items: center; gap: 5px;
    font-size: 10.5px; font-weight: 500; line-height: 1.3;
    padding: 1px 7px; border-radius: 99px;
    border: 1px solid var(--border); background: var(--bg); color: var(--muted);
    white-space: nowrap; flex-shrink: 0; max-width: 196px; overflow: hidden; text-overflow: ellipsis;
  }
  .dir-status-dot { width: 6px; height: 6px; border-radius: 50%; flex-shrink: 0; background: #64748b; }
  .dir-status.ok { color: #86efac; border-color: rgba(34, 197, 94, .34); background: rgba(34, 197, 94, .09); }
  .dir-status.ok .dir-status-dot { background: var(--ok); }
  .dir-status.warn { color: #fcd34d; border-color: rgba(245, 158, 11, .38); background: rgba(245, 158, 11, .10); }
  .dir-status.warn .dir-status-dot { background: var(--vlm); }
  .dir-status.err { color: #fca5a5; border-color: rgba(239, 68, 68, .42); background: rgba(239, 68, 68, .12); }
  .dir-status.err .dir-status-dot { background: var(--bad); }
  .dir-status.missing { color: #cbd5e1; border-color: rgba(148, 163, 184, .3); background: rgba(148, 163, 184, .08); }
  .dir-status.missing .dir-status-dot { background: #94a3b8; }
  .dir-status.empty { color: var(--muted); border-color: var(--border); background: var(--bg); }
  .dir-status.empty .dir-status-dot { background: #64748b; }
  .dir-status.loading { color: #93b4ff; border-color: rgba(79, 124, 255, .32); background: rgba(79, 124, 255, .09); }
  .dir-status.loading .dir-status-dot { background: var(--accent); animation: pulse 1.2s infinite; }
  .field input[type=text], .field input[type=number], .field select, .field textarea {
    background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 6px;
    padding: 6px 8px; font-size: 12px; outline: none; width: 100%; font-family: inherit;
    transition: border-color .15s var(--ease), box-shadow .15s var(--ease);
  }
  .field textarea { resize: none; min-height: 60px; font-family: var(--font-mono); font-size: 11px; }
  .field input:focus, .field select:focus, .field textarea:focus { border-color: var(--accent); box-shadow: 0 0 0 2px rgba(79, 124, 255, .15); }
  .grid2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
  .grid3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 7px; }
  .chk { display: flex; align-items: center; justify-content: space-between; gap: 8px; font-size: 12px; color: #d6dceb; cursor: pointer; }
  .chk input { accent-color: var(--accent); width: 15px; height: 15px; cursor: pointer; flex-shrink: 0; }

  .stamps-bulk-bar {
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
    flex-wrap: wrap; font-size: 11px; color: var(--muted); padding: 2px 0;
  }
  .stamps-bulk-actions { display: inline-flex; align-items: center; gap: 5px; flex-shrink: 0; flex-wrap: wrap; }
  .stamps-bulk-bar .btn.sm { padding: 2px 8px; font-size: 11px; }
  .stamps-sort-sel {
    background: var(--card); color: var(--text); border: 1px solid var(--border); border-radius: 6px;
    padding: 2px 6px; font-size: 11px; line-height: 1.3; outline: none; cursor: pointer;
    height: 22px; max-width: 118px;
  }
  .stamps-sort-sel:hover { border-color: var(--border-hi); }
  .stamps-sort-sel:focus { border-color: var(--accent); }
  .stamps-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(124px, 1fr)); gap: 7px; min-width: 0; }
  .st-item {
    position: relative; background: var(--bg); border: 1px solid var(--border); border-radius: 8px;
    padding: 6px; display: flex; flex-direction: column; gap: 4px; align-items: center;
    min-width: 0; overflow: hidden; transition: .12s; cursor: pointer;
  }
  .st-item:hover { border-color: var(--border-hi); }
  .st-item.disabled { background: #090c11; border-style: dashed; border-color: #475569; }
  .st-item.disabled img { filter: grayscale(1); opacity: .42; }
  .st-item.disabled .st-name { color: var(--muted); text-decoration: line-through; text-decoration-color: rgba(139,150,173,.48); }
  .st-item.disabled .st-sub { opacity: .7; }
  .st-img-wrap { position: relative; width: 100%; height: 50px; display: flex; align-items: center; justify-content: center; background: #080a0e; border-radius: 5px; overflow: hidden; }
  .st-item img { display: block; width: 100%; max-width: 100%; height: 50px; object-fit: contain; background: #080a0e; border-radius: 5px; }
  .st-dup-badge {
    position: absolute; bottom: 3px; right: 3px; z-index: 2;
    font-size: 9.5px; font-weight: 700; line-height: 1; padding: 2px 5px;
    border-radius: 4px; border: 1px solid currentColor;
    background: rgba(12, 15, 20, .86); cursor: pointer; white-space: nowrap;
  }
  .st-dup-badge:hover { filter: brightness(1.18); }
  .stamps-dup-bar {
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
    flex-wrap: wrap; font-size: 11px; padding: 5px 8px;
    border-radius: 7px; border: 1px solid rgba(245, 158, 11, .35);
    background: rgba(245, 158, 11, .08); color: #fcd34d;
  }
  .stamps-dup-bar .btn.sm { padding: 2px 8px; font-size: 11px; }
  .btn.chip-active { background: rgba(79, 124, 255, .28); border-color: var(--accent); color: #dbeafe; }
  .dup-modal-panel {
    width: min(860px, 94vw); max-height: 86vh; margin: auto;
    background: var(--surface); border: 1px solid var(--border-hi); border-radius: 12px;
    display: flex; flex-direction: column; overflow: hidden; box-shadow: 0 18px 50px rgba(0,0,0,.6);
  }
  .dup-modal-head {
    display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
    padding: 12px 16px; border-bottom: 1px solid var(--border);
  }
  .dup-modal-body {
    flex: 1; overflow-y: auto; padding: 14px 16px; display: flex; flex-direction: column; gap: 12px;
  }
  .dup-group-card {
    background: var(--card); border: 1px solid var(--border); border-radius: 9px; padding: 10px 12px;
    display: flex; flex-direction: column; gap: 9px;
  }
  .dup-group-card.focus { border-color: var(--accent); box-shadow: 0 0 0 2px rgba(79, 124, 255, .2); }
  .dup-group-head { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; font-size: 12px; }
  .dup-members-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(175px, 1fr)); gap: 8px; }
  .dup-member {
    display: flex; flex-direction: column; gap: 5px; padding: 7px; border-radius: 8px;
    background: var(--bg); border: 1px solid var(--border); cursor: pointer; transition: .12s; min-width: 0;
  }
  .dup-member:hover { border-color: var(--border-hi); }
  .dup-member.keep { border-color: var(--ok); background: rgba(34, 197, 94, .07); }
  .dup-member img { width: 100%; height: 64px; object-fit: contain; background: #07090d; border-radius: 5px; }
  .dup-member-row { display: flex; align-items: center; gap: 6px; min-width: 0; font-size: 11px; font-weight: 600; }
  .dup-member-row span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .dup-member-sub { font-size: 10px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .dup-tag { font-size: 9.5px; font-weight: 700; padding: 1px 5px; border-radius: 4px; background: rgba(34, 197, 94, .2); color: #86efac; flex-shrink: 0; }
  .dup-tag.off { background: rgba(148, 163, 184, .18); color: #cbd5e1; }
  .st-prev-stage {
    position: relative; display: flex; align-items: center; justify-content: center;
    padding: 24px; border-radius: 10px; border: 1px solid var(--border-hi);
    min-width: min(320px, 76vw); min-height: 220px; max-width: 86vw; max-height: 76vh;
    overflow: hidden; box-shadow: 0 12px 36px rgba(0,0,0,.45);
  }
  .st-prev-stage.bg-checker {
    background-color: #161b24;
    background-image:
      linear-gradient(45deg, #222a38 25%, transparent 25%),
      linear-gradient(-45deg, #222a38 25%, transparent 25%),
      linear-gradient(45deg, transparent 75%, #222a38 75%),
      linear-gradient(-45deg, transparent 75%, #222a38 75%);
    background-size: 16px 16px;
    background-position: 0 0, 0 8px, 8px -8px, -8px 0;
  }
  .st-prev-stage.bg-dark { background: #05070b; }
  .st-prev-stage.bg-light { background: #eef2f6; border-color: #cbd5e1; }
  .st-prev-stage img {
    display: block; max-width: 78vw; max-height: 66vh; object-fit: contain;
    transform-origin: center center; transition: transform .08s linear;
    pointer-events: none; user-select: none; -webkit-user-drag: none;
  }
  .st-item .st-name { font-size: 11px; font-weight: 600; width: 100%; max-width: 100%; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; text-align: center; }
  .st-item .st-sub { font-size: 10px; color: var(--muted); width: 100%; max-width: 100%; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; text-align: center; }
  .st-toggle {
    position: absolute; top: 4px; left: 4px; z-index: 2; background: rgba(0,0,0,.78); color: #cbd5e1;
    border: 1px solid #3f4b61; border-radius: 5px; width: 19px; height: 19px; font-size: 11px;
    line-height: 1; cursor: pointer; display: none; align-items: center; justify-content: center;
    padding: 0; transition: .12s;
  }
  .st-item:hover .st-toggle { display: flex; }
  .st-toggle:hover { border-color: #f59e0b; color: #fcd34d; }
  .st-item.disabled .st-toggle {
    display: flex; width: auto; height: 18px; padding: 0 5px; font-size: 9.5px; font-weight: 700;
    background: rgba(120, 53, 15, .42); border-color: rgba(245, 158, 11, .48); color: #fcd34d;
  }
  .st-item.disabled .st-toggle:hover {
    background: rgba(30, 64, 175, .55); border-color: var(--accent); color: #dbeafe;
  }
  .st-del {
    position: absolute; top: 4px; right: 4px; z-index: 2; background: rgba(0,0,0,.78); color: #f87171;
    border: 1px solid #5c1f1f; border-radius: 5px; width: 21px; height: 21px; padding: 0;
    cursor: pointer; display: none; align-items: center; justify-content: center;
    transition: background-color .12s var(--ease), border-color .12s var(--ease), color .12s var(--ease);
  }
  .st-del:hover { background: rgba(185, 28, 28, .48); border-color: #ef4444; color: #fecaca; }
  .st-del .ui-icon { width: 12px; height: 12px; }
  .st-item:hover .st-del { display: flex; }
  .empty-mini { grid-column: 1 / -1; text-align: center; font-size: 11.5px; color: var(--muted); padding: 12px 6px; border: 1px dashed var(--border); border-radius: 7px; }

  .drawer-wrap {
    display: grid; grid-template-rows: 0fr; opacity: 0; pointer-events: none;
    transition: grid-template-rows .24s var(--ease), opacity .18s var(--ease);
  }
  .drawer-wrap.show { grid-template-rows: 1fr; opacity: 1; pointer-events: auto; }
  .drawer { display: flex; flex-direction: column; gap: 8px; min-height: 0; overflow: hidden; }
  .drawer-wrap.show > .drawer { padding-top: 8px; padding-bottom: 4px; border-top: 1px dashed var(--border); }

  /* Main content */
  .main { display: flex; flex-direction: column; min-width: 0; min-height: 0; padding: 14px 16px; gap: 12px; overflow: hidden; }
  .stats-row { display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px; }
  .stat-box {
    background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 10px 12px; position: relative; overflow: hidden;
  }
  .stat-box::after { content: ""; position: absolute; left: 0; top: 0; right: 0; height: 2px; background: transparent; }
  .stat-box.ok::after { background: var(--ok); }
  .stat-box.vlm::after { background: var(--vlm); }
  .stat-box.um::after { background: var(--purple); }
  .stat-box.rv::after { background: var(--bad); }
  .stat-box .k { font-size: 11px; color: var(--muted); }
  .stat-box .v { font-size: 20px; font-weight: 700; font-variant-numeric: tabular-nums; margin-top: 3px; }
  .stat-box.ok .v { color: var(--ok); }
  .stat-box.vlm .v { color: var(--vlm); }
  .stat-box.um .v { color: var(--purple); }
  .stat-box.rv .v { color: var(--bad); }

  .progress-card {
    background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 11px 14px; display: flex; flex-direction: column; gap: 8px;
  }
  .prog-head { display: flex; align-items: center; gap: 10px; font-size: 12px; }
  .prog-file { color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; flex: 1; }
  .bar-bg { height: 8px; background: var(--bg); border-radius: 99px; overflow: hidden; border: 1px solid var(--border); }
  .bar-fill { position: relative; height: 100%; background: linear-gradient(90deg, var(--accent), var(--accent-2), var(--ok)); width: 0%; transition: width .32s var(--ease); overflow: hidden; }
  .bar-fill.active::after {
    content: ""; position: absolute; inset: 0;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,.32), transparent);
    transform: translateX(-100%);
    animation: barShimmer 1.4s ease-in-out infinite;
  }
  @keyframes barShimmer { to { transform: translateX(100%); } }
  .pills { display: flex; flex-wrap: wrap; gap: 6px; }
  .pill { font-size: 11px; padding: 2px 9px; border-radius: 99px; background: var(--card); border: 1px solid var(--border); color: #cbd5e1; }

  .workspace { --log-h: 168px; flex: 1; display: grid; grid-template-rows: minmax(180px, 1fr) 7px var(--log-h); min-height: 0; }
  .workspace-resizer {
    position: relative; cursor: row-resize; touch-action: none; user-select: none;
    background: transparent;
  }
  .workspace-resizer::after {
    content: ""; position: absolute; left: 50%; top: 50%; width: 42px; height: 2px;
    transform: translate(-50%, -50%); border-radius: 2px; background: var(--border);
    transition: background-color .16s var(--ease), width .16s var(--ease);
  }
  .workspace-resizer:hover::after, .workspace-resizer.dragging::after { background: var(--accent); width: 68px; }
  .gallery-card {
    background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
    display: flex; flex-direction: column; min-height: 0; overflow: hidden;
  }
  .gal-head { display: flex; align-items: center; gap: 6px; padding: 9px 12px; border-bottom: 1px solid var(--border); flex-wrap: wrap; }
  .tab { background: var(--bg); color: var(--muted); border: 1px solid var(--border); border-radius: 6px; padding: 4px 10px; font-size: 11.5px; cursor: pointer; transition: background-color .15s var(--ease), border-color .15s var(--ease), color .15s var(--ease), transform .1s var(--ease-snappy); display: inline-flex; align-items: center; gap: 5px; }
  .tab:hover { color: var(--text); border-color: var(--border-hi); }
  .tab:active { transform: scale(0.96); }
  .tab.active { background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600; }
  .tab-cnt { font-size: 10.5px; opacity: .78; font-variant-numeric: tabular-nums; }
  .tab.active .tab-cnt { opacity: .92; }
  .gal-grid { flex: 1; min-height: 0; overflow-y: auto; padding: 12px; display: grid; grid-template-columns: repeat(auto-fill, minmax(156px, 1fr)); grid-auto-rows: max-content; gap: 10px; align-content: start; align-items: start; }
  .gal-empty { grid-column: 1 / -1; text-align: center; color: var(--muted); padding: 48px 16px; font-size: 12.5px; }
  .res-card {
    background: var(--card); border: 1px solid var(--border); border-radius: 8px;
    overflow: hidden; cursor: pointer;
    transition: border-color .16s var(--ease), transform .18s var(--ease), box-shadow .18s var(--ease);
    display: flex; flex-direction: column; min-width: 0; align-self: start;
    animation: cardPop .22s var(--ease) both;
  }
  .res-card:hover { border-color: var(--accent); transform: translateY(-2px); box-shadow: 0 8px 20px rgba(0,0,0,.34); }
  .res-card:active { transform: translateY(0) scale(0.985); }
  @keyframes cardPop { from { opacity: 0; transform: translateY(4px) scale(0.985); } to { opacity: 1; transform: translateY(0) scale(1); } }
  .res-thumb { position: relative; flex-shrink: 0; width: 100%; aspect-ratio: 1 / 1; padding: 6px; background: #080a0e; overflow: hidden; display: flex; align-items: center; justify-content: center; }
  .res-thumb img { max-width: 100%; max-height: 100%; width: auto; height: auto; object-fit: contain; display: block; border-radius: 4px; }
  .res-badge { position: absolute; top: 6px; left: 6px; font-size: 10px; font-weight: 700; padding: 2px 6px; border-radius: 4px; color: #fff; background: #334155; }
  .res-badge.ok { background: #16a34a; }
  .res-badge.vlm { background: #d97706; }
  .res-badge.unmatched { background: #7e22ce; }
  .res-badge.review { background: #dc2626; }
  .res-badge.skipped { background: #475569; }
  .m-badge { font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 99px; color: #fff; background: #334155; white-space: nowrap; }
  .m-badge.ok { background: #16a34a; }
  .m-badge.vlm { background: #d97706; }
  .m-badge.unmatched { background: #7e22ce; }
  .m-badge.review { background: #dc2626; }
  .m-badge.skipped { background: #475569; }
  .res-meta { flex-shrink: 0; padding: 7px 8px 8px; line-height: 1.4; }
  .res-name { font-size: 11px; font-weight: 600; line-height: 1.4; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .res-info { font-size: 10px; color: var(--muted); line-height: 1.35; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; margin-top: 2px; }

  .log-card {
    background: #080a0f; border: 1px solid var(--border); border-radius: var(--radius);
    display: flex; flex-direction: column; min-height: 0; overflow: hidden;
  }
  .log-head {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    padding: 5px 10px; border-bottom: 1px solid var(--border); background: var(--surface);
    flex-shrink: 0;
  }
  .log-title { font-size: 11px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: .6px; }
  .log-body {
    flex: 1; min-height: 0; padding: 8px 12px; overflow-y: auto;
    font-family: var(--font-mono);
    font-size: 11.5px; color: #b7c2d6; white-space: pre-wrap; line-height: 1.55;
  }

  /* Lightbox modal */
  .modal {
    position: fixed; inset: 0; background: rgba(5, 7, 11, .9); backdrop-filter: blur(5px);
    display: flex; flex-direction: column; z-index: 50;
    opacity: 0; visibility: hidden; pointer-events: none;
    transition: opacity .2s var(--ease), visibility .2s var(--ease);
  }
  .modal.show { opacity: 1; visibility: visible; pointer-events: auto; }
  .modal-top {
    display: flex; align-items: center; gap: 8px; padding: 10px 16px;
    background: var(--surface); border-bottom: 1px solid var(--border);
    transform: translateY(-6px); transition: transform .22s var(--ease);
  }
  .modal.show .modal-top { transform: translateY(0); }
  .modal-body {
    flex: 1; display: flex; align-items: center; justify-content: center; padding: 16px;
    min-height: 0; position: relative; overflow: hidden; cursor: default;
    transform: scale(0.98); transition: transform .24s var(--ease);
  }
  .modal.show .modal-body { transform: scale(1); }
  .dup-modal-panel { transform: scale(0.96) translateY(8px); transition: transform .24s var(--ease); }
  .modal.show .dup-modal-panel { transform: scale(1) translateY(0); }
  .m-stage { display: inline-flex; align-items: center; justify-content: center; transform-origin: center center; cursor: grab; will-change: transform; }
  .m-stage.dragging { cursor: grabbing; }
  .m-stage img { display: block; max-width: 88vw; max-height: 78vh; object-fit: contain; border-radius: 8px; pointer-events: none; user-select: none; -webkit-user-drag: none; }
  .cmp-wrap { position: relative; overflow: hidden; border: 1px solid var(--border); border-radius: 8px; user-select: none; cursor: grab; }
  .cmp-wrap.dragging { cursor: grabbing; }
  .cmp-wrap img { display: block; max-width: 88vw; max-height: 78vh; object-fit: contain; pointer-events: none; border-radius: 0; }
  .cmp-over { position: absolute; inset: 0; overflow: hidden; pointer-events: none; }
  .cmp-line { position: absolute; top: 0; bottom: 0; width: 2px; background: var(--accent); pointer-events: none; box-shadow: 0 0 8px rgba(79, 124, 255, .6); }
  .cmp-knob { position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); width: 28px; height: 28px; border-radius: 50%; background: var(--accent); color: #fff; font-size: 12px; display: flex; align-items: center; justify-content: center; box-shadow: 0 2px 12px rgba(0,0,0,.55); }
  .cmp-lbl { position: absolute; top: 8px; background: rgba(0,0,0,.74); color: #fff; font-size: 11px; padding: 2px 8px; border-radius: 4px; pointer-events: none; }
  .m-zoom-pill { position: absolute; bottom: 14px; left: 50%; transform: translateX(-50%); background: rgba(15, 19, 28, .85); border: 1px solid var(--border-hi); color: #cbd5e1; font-size: 11px; padding: 2px 10px; border-radius: 99px; pointer-events: none; font-variant-numeric: tabular-nums; display: none; }
  .m-zoom-pill.show { display: block; }
  .m-nav-btn {
    position: absolute; top: 50%; transform: translateY(-50%); z-index: 5;
    width: 46px; height: 46px; border-radius: 50%;
    background: rgba(18, 22, 31, .72); border: 1px solid rgba(255,255,255,.16);
    color: #f1f5f9; font-size: 22px; line-height: 1; cursor: pointer;
    display: flex; align-items: center; justify-content: center;
    backdrop-filter: blur(6px); transition: background-color .16s var(--ease), border-color .16s var(--ease), transform .16s var(--ease), opacity .16s var(--ease); user-select: none;
  }
  .m-nav-btn:hover:not(:disabled) { background: rgba(79, 124, 255, .85); border-color: transparent; transform: translateY(-50%) scale(1.06); }
  .m-nav-btn:active:not(:disabled) { transform: translateY(-50%) scale(0.96); }
  .m-nav-btn:disabled { opacity: .2; cursor: default; }
  .m-nav-btn .ui-icon { width: 22px; height: 22px; }
  .m-nav-btn.prev { left: 18px; }
  .m-nav-btn.next { right: 18px; }

  .toast {
    position: fixed; left: 50%; bottom: 20px; transform: translate(-50%, 10px);
    background: rgba(23, 29, 41, .97); border: 1px solid var(--border-hi);
    padding: 8px 16px; border-radius: 9px; font-size: 12px; opacity: 0; pointer-events: none;
    transition: opacity .2s var(--ease), transform .24s var(--ease); z-index: 80; box-shadow: 0 8px 28px rgba(0,0,0,.45);
  }
  .toast.show { opacity: 1; transform: translate(-50%, 0); }

  /* Floating hover tooltip */
  .ui-tooltip {
    position: fixed; z-index: 120; max-width: 280px; pointer-events: none;
    background: rgba(15, 20, 30, .96); color: #e2e8f0;
    border: 1px solid var(--border-hi); border-radius: 7px;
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
  ::-webkit-scrollbar { width: 7px; height: 7px; }
  ::-webkit-scrollbar-thumb { background: #2c364a; border-radius: 4px; }
  ::-webkit-scrollbar-thumb:hover { background: #3b4863; }
</style>
</head>
<body>
<div class="app">
  <header class="topbar">
    <div class="brand"><span class="brand-mark">✦</span>Watermark <span>Workbench</span></div>
    <div class="nav-tabs">
      <button class="nav-tab active" data-main-tab="batch" data-i18n="nav_batch">Batch</button>
      <button class="nav-tab" data-main-tab="fix" data-i18n="nav_fix">Fix Tool</button>
    </div>
    <span class="state-pill"><span class="dot" id="stateDot"></span><span id="runStateText" data-i18n="state_idle">Idle</span></span>
    <span class="pill" id="dirBadge">in: 0 · out: 0</span>
    <div class="spacer"></div>
    <button class="btn sm lang-btn" id="btnLang" data-i18n-tip="tip_lang">中文</button>
    <button type="button" class="btn sm btn-icon btn-sm" id="btnRefresh" data-icon="refresh" data-i18n-title="btn_refresh_tip" data-i18n-aria-label="btn_refresh_tip" title="Rescan folders and sync Fix tab" aria-label="Rescan folders and sync Fix tab"></button>
    <button class="btn primary run-toggle batch-only" id="btnRunToggle" data-i18n="btn_start" data-i18n-tip="tip_run_start">▶ Start</button>
  </header>

  <div class="batch-view" id="batchView">
    <aside class="sidebar">
      <div class="card" data-card-id="batch_dirs">
        <div class="card-title">
          <span class="card-title-main"><span data-i18n="sec_dirs">Folders</span></span>
          <button type="button" class="card-collapse-btn" data-icon="chevron-up" aria-expanded="true" title="Collapse" aria-label="Collapse"></button>
        </div>
        <div class="card-body-wrap"><div class="card-body">
        <div class="field">
          <label data-i18n-tip="tip_dir_input"><span data-i18n="lbl_input">Input</span><span class="dir-status empty" id="dirStatusInput"><span class="dir-status-dot"></span><span class="dir-status-txt">-</span></span></label>
          <div class="dir-row">
            <input type="text" id="dirInput" />
            <button type="button" class="btn sm btn-icon dir-browse-btn" data-pick-key="input" data-icon="folder" data-i18n-title="btn_browse_tip" data-i18n-aria-label="btn_browse_tip" title="Choose folder" aria-label="Choose folder"></button>
          </div>
        </div>
        <div class="field">
          <label data-i18n-tip="tip_dir_output"><span data-i18n="lbl_output">Output</span><span class="dir-status empty" id="dirStatusOutput"><span class="dir-status-dot"></span><span class="dir-status-txt">-</span></span></label>
          <div class="dir-row">
            <input type="text" id="dirOutput" />
            <button type="button" class="btn sm btn-icon dir-browse-btn" data-pick-key="output" data-icon="folder" data-i18n-title="btn_browse_tip" data-i18n-aria-label="btn_browse_tip" title="Choose folder" aria-label="Choose folder"></button>
          </div>
        </div>
        <div class="field">
          <label data-i18n-tip="tip_dir_debug"><span data-i18n="lbl_debug">Debug</span><span class="dir-status empty" id="dirStatusDebug"><span class="dir-status-dot"></span><span class="dir-status-txt">-</span></span></label>
          <div class="dir-row">
            <input type="text" id="dirDebug" />
            <button type="button" class="btn sm btn-icon dir-browse-btn" data-pick-key="debug" data-icon="folder" data-i18n-title="btn_browse_tip" data-i18n-aria-label="btn_browse_tip" title="Choose folder" aria-label="Choose folder"></button>
          </div>
        </div>
        <div class="field">
          <label data-i18n-tip="tip_dir_stamps"><span data-i18n="lbl_stamps">Templates</span><span class="dir-status empty" id="dirStatusStamps"><span class="dir-status-dot"></span><span class="dir-status-txt">-</span></span></label>
          <div class="dir-row">
            <input type="text" id="dirStamps" />
            <button type="button" class="btn sm btn-icon dir-browse-btn" data-pick-key="stamps" data-icon="folder" data-i18n-title="btn_browse_tip" data-i18n-aria-label="btn_browse_tip" title="Choose folder" aria-label="Choose folder"></button>
          </div>
        </div>
        </div></div>
      </div>

      <div class="card" data-card-id="batch_stamps">
        <div class="card-title">
          <span class="card-title-main"><span><span data-i18n="sec_stamps">Templates</span> (<span id="stCount">0</span>)</span></span>
          <span class="card-title-actions">
            <button class="btn sm" id="btnToggleDiscover" data-i18n="btn_discover" data-i18n-tip="btn_discover_tip">AI Find</button>
            <label class="btn sm" style="cursor:pointer" data-i18n-tip="tip_upload_stamp"><span data-i18n="btn_upload">+ Upload</span><input type="file" id="stampUpload" accept="image/*" hidden /></label>
            <button type="button" class="card-collapse-btn" data-icon="chevron-up" aria-expanded="true" title="Collapse" aria-label="Collapse"></button>
          </span>
        </div>
        <div class="card-body-wrap"><div class="card-body">
        <div class="drawer-wrap" id="discoverDrawer"><div class="drawer">
          <div class="grid2">
            <div class="field"><label data-i18n="lbl_disc_sample" data-i18n-tip="tip_disc_sample">Sample count</label><input type="number" id="discSample" value="24" min="0" /></div>
            <div class="field"><label data-i18n="lbl_disc_min" data-i18n-tip="tip_disc_min">Min images</label><input type="number" id="discMinImgs" value="2" min="1" /></div>
          </div>
          <label class="chk" data-i18n-tip="tip_disc_um"><span data-i18n="lbl_disc_um">Unmatched only</span><input type="checkbox" id="discUnmatched" /></label>
          <label class="chk" data-i18n-tip="tip_disc_crops"><span data-i18n="lbl_disc_crops">Save crops</span><input type="checkbox" id="discSaveCrops" /></label>
          <label class="chk" data-i18n-tip="tip_disc_center"><span data-i18n="lbl_disc_center">Check center</span><input type="checkbox" id="discCenter" /></label>
          <button class="btn primary sm" id="btnDiscoverStart" data-i18n="btn_disc_start">Start AI Find</button>
        </div></div>
        <div class="stamps-bulk-bar" id="stampsBulkBar" style="display:none">
          <span id="stampsBulkInfo"></span>
          <span class="stamps-bulk-actions">
            <select id="stampsSort" class="stamps-sort-sel" data-i18n-tip="st_sort_tip">
              <option value="name_asc" data-i18n="st_sort_name_asc">Name A→Z</option>
              <option value="name_desc" data-i18n="st_sort_name_desc">Name Z→A</option>
              <option value="fill_desc" data-i18n="st_sort_fill_desc">Fill % ↓</option>
              <option value="fill_asc" data-i18n="st_sort_fill_asc">Fill % ↑</option>
              <option value="mtime_desc" data-i18n="st_sort_mtime_desc">Newest</option>
              <option value="mtime_asc" data-i18n="st_sort_mtime_asc">Oldest</option>
              <option value="active_first" data-i18n="st_sort_active_first">Active first</option>
              <option value="disabled_first" data-i18n="st_sort_disabled_first">Disabled first</option>
              <option value="group" data-i18n="st_sort_group">Dup group</option>
            </select>
            <button type="button" class="btn sm" id="btnEnableAllStamps" data-i18n="btn_enable_all" data-i18n-tip="btn_enable_all_tip">Enable All</button>
            <button type="button" class="btn sm" id="btnDisableAllStamps" data-i18n="btn_disable_all" data-i18n-tip="btn_disable_all_tip">Disable All</button>
          </span>
        </div>
        <div class="stamps-dup-bar" id="stampsDupBar" style="display:none">
          <span id="stampsDupInfo"></span>
          <span class="stamps-bulk-actions">
            <button type="button" class="btn sm" id="btnFilterDupStamps" data-i18n="btn_dup_filter" data-i18n-tip="tip_dup_filter">Dup only</button>
            <button type="button" class="btn sm" id="btnOpenDupModal" data-i18n="btn_dup_manage" data-i18n-tip="tip_dup_manage">Dedupe</button>
          </span>
        </div>
        <div class="stamps-grid" id="stampsGrid"></div>
        </div></div>
      </div>

      <div class="card" data-card-id="batch_params">
        <div class="card-title">
          <span class="card-title-main"><span data-i18n="sec_params">Repair Settings</span></span>
          <button type="button" class="card-collapse-btn" data-icon="chevron-up" aria-expanded="true" title="Collapse" aria-label="Collapse"></button>
        </div>
        <div class="card-body-wrap"><div class="card-body">
        <div class="grid2">
          <div class="field"><label data-i18n="lbl_mode" data-i18n-tip="tip_mode">Mode</label><select id="cfgMode"><option value="inpaint" data-i18n="opt_mode_inpaint">Inpaint</option><option value="auto" data-i18n="opt_mode_auto">Unblend</option></select></div>
          <div class="field"><label data-i18n="lbl_cleanup" data-i18n-tip="tip_cleanup">Engine</label><select id="cfgCleanup"><option value="lama" data-i18n="opt_clean_lama">LaMa</option><option value="telea" data-i18n="opt_clean_telea">Telea</option><option value="none" data-i18n="opt_clean_none">Detect only</option></select></div>
        </div>
        <div class="field">
          <label data-i18n-tip="tip_lama_dev" style="display:flex;justify-content:space-between;align-items:center">
            <span data-i18n="lbl_lama_dev">Device</span>
            <span id="lamaDevHint" style="font-size:10px;color:var(--muted);font-weight:400">-</span>
          </label>
          <select id="cfgLamaDevice">
            <option value="auto" data-i18n="opt_dev_auto">Auto (GPU)</option>
            <option value="cuda:0" data-i18n="opt_dev_cuda">cuda:0</option>
            <option value="cpu" data-i18n="opt_dev_cpu">CPU</option>
          </select>
        </div>
        <div class="grid3">
          <div class="field"><label data-i18n="lbl_min_s" data-i18n-tip="tip_min_s">Min size</label><input type="number" id="cfgMinS" step="0.05" value="0.35" /></div>
          <div class="field"><label data-i18n="lbl_max_s" data-i18n-tip="tip_max_s">Max size</label><input type="number" id="cfgMaxS" step="0.05" value="2.50" /></div>
          <div class="field"><label data-i18n="lbl_ang" data-i18n-tip="tip_ang">Angle ±°</label><input type="number" id="cfgAng" step="1" value="16" /></div>
        </div>
        <div class="grid3">
          <div class="field"><label data-i18n="lbl_thr" data-i18n-tip="tip_thr">Match</label><input type="number" id="cfgThr" step="0.02" value="0.45" /></div>
          <div class="field"><label data-i18n="lbl_edge_thr" data-i18n-tip="tip_edge_thr">Edge</label><input type="number" id="cfgEdgeThr" step="0.02" value="0.40" /></div>
          <div class="field"><label data-i18n="lbl_dilate" data-i18n-tip="tip_dilate">Expand</label><input type="number" id="cfgDilate" step="1" value="2" /></div>
        </div>
        <div class="grid2">
          <div class="field"><label data-i18n="lbl_mask_thr" data-i18n-tip="tip_mask_thr">Mask cut</label><input type="number" id="cfgMaskThr" step="0.01" value="0.13" /></div>
          <div class="field"><label data-i18n="lbl_close_k" data-i18n-tip="tip_close_k">Gap fill</label><input type="number" id="cfgCloseK" step="1" value="-1" /></div>
        </div>
        <label class="chk" data-i18n-tip="hint_resume"><span data-i18n="lbl_overwrite">Re-run done files</span><input type="checkbox" id="cfgOverwrite" /></label>
        <label class="chk" data-i18n-tip="tip_copy_um"><span data-i18n="lbl_copy_um">Copy unmatched</span><input type="checkbox" id="cfgCopyUM" checked /></label>
        <label class="chk" data-i18n-tip="tip_debug_out"><span data-i18n="lbl_debug_out">Save debug images</span><input type="checkbox" id="cfgDebug" checked /></label>
        <label class="chk" data-i18n-tip="tip_multi"><span data-i18n="lbl_multi">Multiple watermarks</span><input type="checkbox" id="cfgMulti" /></label>
        <div class="field"><label data-i18n="lbl_texts" data-i18n-tip="tip_texts">Text fallback</label><input type="text" id="cfgTexts" data-i18n-ph="ph_texts" placeholder="Comma-separated" /></div>
        </div></div>
      </div>

      <div class="card" data-card-id="batch_vlm">
        <div class="card-title">
          <span class="card-title-main"><span data-i18n="sec_vlm">AI Detection (VLM)</span></span>
          <span class="card-title-actions">
            <button class="btn sm" id="btnTestVlm" data-i18n="btn_test_vlm" data-i18n-tip="tip_test_vlm">Test</button>
            <button type="button" class="card-collapse-btn" data-icon="chevron-up" aria-expanded="true" title="Collapse" aria-label="Collapse"></button>
          </span>
        </div>
        <div class="card-body-wrap"><div class="card-body">
        <label class="chk" data-i18n-tip="tip_use_vlm"><span data-i18n="lbl_use_vlm">Detect overlay text</span><input type="checkbox" id="cfgUseVlm" /></label>
        <label class="chk" data-i18n-tip="lbl_force_vlm_tip"><span data-i18n="lbl_force_vlm">AI only (skip stamps)</span><input type="checkbox" id="cfgForceVlm" /></label>
        <label class="chk" data-i18n-tip="tip_vlm_verify"><span data-i18n="lbl_vlm_verify">Auto re-check</span><input type="checkbox" id="cfgVlmVerify" /></label>
        <label class="chk" data-i18n-tip="tip_vlm_save_st"><span data-i18n="lbl_vlm_save_st">Save new hits</span><input type="checkbox" id="cfgVlmSaveStamps" /></label>
        <div class="field"><label data-i18n="lbl_vlm_url" data-i18n-tip="tip_vlm_url">API URL</label><input type="text" id="cfgVlmUrl" value="http://127.0.0.1:8080/v1/chat/completions" /></div>
        <div class="field"><label data-i18n="lbl_vlm_model" data-i18n-tip="tip_vlm_model">Model</label><input type="text" id="cfgVlmModel" value="basalt-model" /></div>
        <div class="grid2">
          <div class="field"><label data-i18n="lbl_vlm_conc" data-i18n-tip="lbl_vlm_conc_tip">Parallel</label><input type="number" id="cfgVlmConcurrency" value="1" min="1" max="32" step="1" /></div>
          <div class="field"><label data-i18n="lbl_vlm_pad" data-i18n-tip="tip_vlm_pad">Box pad</label><input type="number" id="cfgVlmPad" value="12" min="0" /></div>
        </div>
        <div class="grid2">
          <div class="field">
            <label data-i18n="lbl_think_mode" data-i18n-tip="tip_think_mode">Thinking</label>
            <select id="cfgVlmThinkMode">
              <option value="auto" data-i18n="opt_think_auto">Auto</option>
              <option value="off" data-i18n="opt_think_off">Off</option>
              <option value="on" data-i18n="opt_think_on">On</option>
            </select>
          </div>
          <div class="field"><label data-i18n="lbl_think_budget" data-i18n-tip="tip_think_budget">Think cap</label><input type="number" id="cfgVlmThinkBudget" value="-1" min="-1" step="128" /></div>
        </div>
        <div class="grid2">
          <div class="field"><label data-i18n="lbl_max_tokens" data-i18n-tip="tip_max_tokens">Max tokens</label><input type="number" id="cfgVlmMaxTokens" value="1024" min="128" step="128" /></div>
          <div class="field"><label data-i18n="lbl_temp" data-i18n-tip="tip_temp">Randomness</label><input type="number" id="cfgVlmTemp" value="0.0" min="0" max="2" step="0.1" /></div>
        </div>
        <div class="grid2">
          <div class="field"><label data-i18n="lbl_max_side" data-i18n-tip="tip_max_side">Max side</label><input type="number" id="cfgVlmMaxSide" value="1600" min="0" step="128" /></div>
          <div class="field"><label data-i18n="lbl_timeout" data-i18n-tip="tip_timeout">Timeout (s)</label><input type="number" id="cfgVlmTimeout" value="60" min="5" step="5" /></div>
        </div>
        <div class="field">
          <label data-i18n="lbl_img_fmt" data-i18n-tip="tip_img_fmt">Image format</label>
          <select id="cfgVlmImgFmt">
            <option value="jpg:90" data-i18n="opt_fmt_jpg90">JPEG 90</option>
            <option value="jpg:95" data-i18n="opt_fmt_jpg95">JPEG 95</option>
            <option value="png:100" data-i18n="opt_fmt_png">PNG</option>
          </select>
        </div>
        <div class="region-box" id="regionVlmExtra">
          <div class="region-head">
            <span class="region-title" data-i18n="lbl_extra_json" data-i18n-tip="tip_extra_json">Extra JSON</span>
            <button type="button" class="btn sm ghost region-btn" id="btnFormatExtra" data-i18n="btn_format_json" data-i18n-tip="tip_format_json">Format</button>
          </div>
          <div class="region-input-wrap">
            <textarea id="cfgVlmExtra" placeholder='{"top_p": 0.9}'></textarea>
          </div>
          <div class="region-resizer-y" id="extraJsonResizer" data-i18n-tip="tip_region_resize_y"></div>
        </div>
        </div></div>
      </div>
    </aside>
    <div class="sidebar-resizer" id="sidebarResizer" data-i18n-tip="resizer_tip"></div>

    <main class="main">
      <div class="stats-row">
        <div class="stat-box"><div class="k" data-i18n="stat_done">Total / Done</div><div class="v" id="stDone">0 / 0</div></div>
        <div class="stat-box ok"><div class="k" data-i18n="stat_ok">Template</div><div class="v" id="stOk">0</div></div>
        <div class="stat-box vlm"><div class="k" data-i18n="stat_vlm">AI</div><div class="v" id="stVlm">0</div></div>
        <div class="stat-box um"><div class="k" data-i18n="stat_um">Unmatched</div><div class="v" id="stUm">0</div></div>
        <div class="stat-box rv"><div class="k" data-i18n="stat_rv">Check</div><div class="v" id="stRv">0</div></div>
        <div class="stat-box"><div class="k" data-i18n="stat_time">Time</div><div class="v" id="stTime" style="font-size:15px;margin-top:6px">0s</div></div>
      </div>

      <div class="progress-card">
        <div class="prog-head">
          <b id="progPct">0%</b>
          <span class="prog-file" id="progFile" data-i18n="prog_wait">Ready</span>
        </div>
        <div class="bar-bg"><div class="bar-fill" id="progBar"></div></div>
        <div class="pills" id="tplPills"></div>
      </div>

      <div class="workspace" id="workspaceGrid">
        <div class="gallery-card">
          <div class="gal-head">
            <button class="tab active" data-tab="all"><span data-i18n="tab_all">All</span> <span class="tab-cnt" id="cntAll">0</span></button>
            <button class="tab" data-tab="ok"><span data-i18n="tab_ok">Template</span> <span class="tab-cnt" id="cntOk">0</span></button>
            <button class="tab" data-tab="vlm"><span data-i18n="tab_vlm">AI</span> <span class="tab-cnt" id="cntVlm">0</span></button>
            <button class="tab" data-tab="unmatched"><span data-i18n="tab_um">Unmatched</span> <span class="tab-cnt" id="cntUm">0</span></button>
            <button class="tab" data-tab="review"><span data-i18n="tab_rv">Check</span> <span class="tab-cnt" id="cntRv">0</span></button>
            <button class="tab" data-tab="skipped"><span data-i18n="tab_skip">Skipped</span> <span class="tab-cnt" id="cntSkip">0</span></button>
            <div class="spacer"></div>
            <select id="galSort" class="stamps-sort-sel" data-i18n-tip="gal_sort_tip">
              <option value="order" data-i18n="gal_sort_order">Done order</option>
              <option value="name_asc" data-i18n="gal_sort_name_asc">Name A→Z</option>
              <option value="name_desc" data-i18n="gal_sort_name_desc">Name Z→A</option>
            </select>
            <span style="font-size:11px; color:var(--muted)" data-i18n="gal_tip" data-i18n-tip="gal_tip_detail">Click card to compare</span>
          </div>
          <div class="gal-grid" id="galGrid"></div>
        </div>
        <div class="workspace-resizer" id="workspaceResizer" data-i18n-tip="tip_ws_resize"></div>
        <div class="log-card">
          <div class="log-head">
            <span class="log-title" data-i18n="sec_log">Log</span>
            <button type="button" class="btn sm ghost btn-icon btn-sm" id="btnCopyLog" data-icon="copy" data-i18n-title="tip_copy_log" data-i18n-aria-label="tip_copy_log" title="Copy all log text" aria-label="Copy all log text"></button>
          </div>
          <div class="log-body" id="logBox">Ready. Click Start to run a batch.</div>
        </div>
      </div>
    </main>
  </div>

  <div class="fix-view" id="fixView">
    <iframe id="fixFrame" data-i18n-title="fix_frame_title" title="Manual Fix Workbench"></iframe>
  </div>
</div>

<div class="modal" id="modal">
  <div class="modal-top">
    <b id="mTitle">-</b>
    <span class="m-badge" id="mBadge">-</span>
    <span class="pill" id="mInfo">-</span>
    <div class="spacer"></div>
    <button class="btn sm" id="mReprocess" data-i18n="btn_reprocess" data-i18n-tip="btn_reprocess_tip">↻ Retry</button>
    <button class="btn sm" id="mForceVlm" style="border-color:rgba(245,158,11,.48);color:#fcd34d" data-i18n="btn_force_vlm" data-i18n-tip="btn_force_vlm_tip">↻ AI</button>
    <button class="btn sm danger" id="mRestore" data-i18n="btn_restore" data-i18n-tip="tip_restore">Restore</button>
    <button class="btn sm primary" id="mSendFix" data-i18n="btn_send_fix" data-i18n-tip="tip_send_fix">Fix →</button>
    <div class="seg-group">
      <button class="seg-btn active" data-view="compare" data-i18n="view_cmp">Split</button>
      <button class="seg-btn" data-view="output" data-i18n="view_out">After</button>
      <button class="seg-btn" data-view="input" data-i18n="view_in">Before</button>
      <button class="seg-btn" data-view="debug" data-i18n="view_dbg">Debug</button>
    </div>
    <button type="button" class="btn sm ghost btn-icon btn-sm" id="mClose" data-icon="x" data-i18n-title="btn_close" data-i18n-aria-label="btn_close" title="Close" aria-label="Close"></button>
  </div>
  <div class="modal-body" id="mBodyWrap" style="padding:0">
    <button type="button" class="m-nav-btn prev" id="mPrev" data-icon="chevron-left" data-i18n-title="btn_prev_tip" data-i18n-aria-label="btn_prev_tip" title="Prev (←)" aria-label="Prev (←)"></button>
    <div id="mBody" style="width:100%;height:100%;display:flex;align-items:center;justify-content:center;padding:16px;position:relative;overflow:hidden"></div>
    <button type="button" class="m-nav-btn next" id="mNext" data-icon="chevron-right" data-i18n-title="btn_next_tip" data-i18n-aria-label="btn_next_tip" title="Next (→)" aria-label="Next (→)"></button>
  </div>
</div>
<div class="modal" id="dupModal">
  <div class="dup-modal-panel" id="dupModalPanel">
    <div class="dup-modal-head">
      <b data-i18n="dup_modal_title">Duplicate Templates</b>
      <span class="pill" id="dupModalSummary">-</span>
      <div class="spacer"></div>
      <button type="button" class="btn sm" id="btnDupDisableAll" data-i18n="btn_dup_disable_all">Disable Extras</button>
      <button type="button" class="btn sm danger" id="btnDupDeleteAll" data-i18n="btn_dup_delete_all">Delete Extras</button>
      <button type="button" class="btn sm ghost btn-icon btn-sm" id="btnDupClose" data-icon="x" data-i18n-title="btn_close" data-i18n-aria-label="btn_close" title="Close" aria-label="Close"></button>
    </div>
    <div class="dup-modal-body" id="dupModalBody"></div>
  </div>
</div>
<div class="modal" id="stampModal">
  <div class="modal-top">
    <b id="smTitle">-</b>
    <span class="m-badge" id="smBadge">-</span>
    <span class="pill" id="smInfo">-</span>
    <button type="button" class="pill" id="smDupPill" style="display:none;cursor:pointer;border-color:rgba(245,158,11,.5);color:#fcd34d" data-i18n-tip="dup_badge_tip">-</button>
    <div class="spacer"></div>
    <div class="seg-group">
      <button type="button" class="seg-btn active" data-stbg="checker" data-i18n="st_bg_checker">Grid</button>
      <button type="button" class="seg-btn" data-stbg="dark" data-i18n="st_bg_dark">Dark</button>
      <button type="button" class="seg-btn" data-stbg="light" data-i18n="st_bg_light">Light</button>
    </div>
    <button type="button" class="btn sm" id="smToggle">-</button>
    <button type="button" class="btn sm danger btn-icon btn-sm" id="smDelete" data-icon="trash" data-i18n-title="btn_del_stamp" data-i18n-aria-label="btn_del_stamp" title="Delete" aria-label="Delete"></button>
    <button type="button" class="btn sm ghost btn-icon btn-sm" id="smClose" data-icon="x" data-i18n-title="btn_close" data-i18n-aria-label="btn_close" title="Close" aria-label="Close"></button>
  </div>
  <div class="modal-body" id="smBody">
    <button type="button" class="m-nav-btn prev" id="smPrev" data-icon="chevron-left" data-i18n-title="btn_prev_tip" data-i18n-aria-label="btn_prev_tip" title="Prev (←)" aria-label="Prev (←)"></button>
    <div class="st-prev-stage bg-checker" id="smStage"><img id="smImg" alt="" /></div>
    <button type="button" class="m-nav-btn next" id="smNext" data-icon="chevron-right" data-i18n-title="btn_next_tip" data-i18n-aria-label="btn_next_tip" title="Next (→)" aria-label="Next (→)"></button>
  </div>
</div>
<div class="toast" id="toast"></div>
<div class="ui-tooltip" id="uiTooltip" role="tooltip"></div>

<script>
const TOKEN = __TOKEN__;
const $ = (id) => document.getElementById(id);

const ICON_ATTRS = 'class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"';
const ICONS = {
  "chevron-up":    '<path d="m18 15-6-6-6 6"/>',
  "chevron-left":  '<path d="m15 18-6-6 6-6"/>',
  "chevron-right": '<path d="m9 18 6-6-6-6"/>',
  "folder":        '<path d="M20 20a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.9a2 2 0 0 1-1.69-.9L9.6 3.9A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2Z"/>',
  "refresh":       '<path d="M21 12a9 9 0 0 0-9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/><path d="M3 12a9 9 0 0 0 9 9 9.75 9.75 0 0 0 6.74-2.74L21 16"/><path d="M16 16h5v5"/>',
  "copy":          '<rect width="14" height="14" x="8" y="8" rx="2" ry="2"/><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/>',
  "trash":         '<path d="M3 6h18"/><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/><path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/><line x1="10" x2="10" y1="11" y2="17"/><line x1="14" x2="14" y1="11" y2="17"/>',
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

const I18N = {
  zh: {
    nav_batch: "批量", nav_fix: "补刀", fix_frame_title: "手动补刀工作台",
    tip_lang: "切换中英文",
    btn_refresh_tip: "重扫目录并同步到补刀页",
    dir_badge_in: "输入", dir_badge_out: "输出",
    btn_stop: "■ 停止", btn_start: "▶ 开始",
    tip_run_start: "开始批量去水印", tip_run_stop: "处理完当前这张后安全停止",
    sec_dirs: "目录",
    lbl_input: "输入", lbl_output: "输出", lbl_debug: "调试", lbl_stamps: "模板",
    tip_dir_input: "放待处理的原图（支持子目录）",
    tip_dir_output: "处理后的成品保存位置（不存在会自动创建）",
    tip_dir_debug: "保存检测框和日志的位置（不存在会自动创建）",
    tip_dir_stamps: "放水印透明模板 PNG 的位置",
    btn_browsing: "选择中...", btn_browse_tip: "打开文件夹选择框",
    dir_checking: "检测中...", dir_unset: "未设置", dir_missing_err: "不存在", dir_missing_auto: "待创建",
    dir_not_dir: "不是目录", dir_read_err: "读取失败",
    dir_tip_auto: "运行时会自动创建此文件夹", dir_tip_input_excl: "（已排除输出/调试/模板目录）",
    sec_stamps: "水印模板",
    btn_discover: "AI 找模板", btn_discover_tip: "用 AI 自动扫描图片并抠出透明水印模板",
    btn_upload: "+ 上传", tip_upload_stamp: "上传一张水印模板图片",
    lbl_disc_sample: "抽样张数", tip_disc_sample: "随机抽多少张图来找模板，填 0 表示全扫",
    lbl_disc_min: "最少出现", tip_disc_min: "至少在几张图里出现才算水印模板",
    lbl_disc_um: "只扫未匹配", tip_disc_um: "只扫描上次没命中的图片（debug/_unmatched.txt）",
    lbl_disc_crops: "保存裁图", tip_disc_crops: "把切出的候选图存到 debug/ 方便查看",
    lbl_disc_center: "补扫中心", tip_disc_center: "四角没找到时，再多扫一下画面中间",
    btn_disc_start: "开始扫描",
    sec_params: "修补参数",
    lbl_mode: "模式", tip_mode: "智能补全：直接擦除重画（推荐）\n逆混合：先尝试算回原色再补全",
    opt_mode_inpaint: "智能补全", opt_mode_auto: "逆混合优先",
    lbl_cleanup: "引擎", tip_cleanup: "LaMa：画质最好（推荐）\nTelea：速度快，适合细小文字\n仅检测：只出框图不修改图片",
    opt_clean_lama: "LaMa", opt_clean_telea: "Telea", opt_clean_none: "仅检测",
    lbl_lama_dev: "设备", tip_lama_dev: "运行 LaMa 的硬件；auto 会优先用显卡",
    opt_dev_auto: "自动（优先显卡）", opt_dev_cuda: "cuda:0（显存）", opt_dev_cpu: "CPU（内存）",
    lbl_min_s: "最小比例", tip_min_s: "模板缩小的最低倍率，默认 0.35",
    lbl_max_s: "最大比例", tip_max_s: "模板放大的最高倍率，默认 2.50",
    lbl_ang: "角度 ±°", tip_ang: "允许水印左右旋转的角度范围，默认 16°",
    lbl_thr: "匹配阈值", tip_thr: "越高越严格，误删更少但可能漏掉（默认 0.45）",
    lbl_edge_thr: "轮廓阈值", tip_edge_thr: "用来复核水印轮廓，减少纯色区误检（默认 0.40）",
    lbl_dilate: "外扩像素", tip_dilate: "把擦除范围向外多扩几像素，防止留白边（默认 2）",
    lbl_mask_thr: "选区阈值", tip_mask_thr: "模板透明度低于此值的噪点不擦除（默认 0.13）",
    lbl_close_k: "补缝强度", tip_close_k: "填补水印笔画间细缝，-1 表示自动判断",
    lbl_overwrite: "重跑已处理图",
    hint_resume: "默认会跳过输出目录里已有的图；开启后会全部重跑并覆盖（--overwrite）",
    lbl_copy_um: "未命中也复制", tip_copy_um: "没找到水印的图也原样复制到输出目录（--copy-unmatched）",
    lbl_debug_out: "保存调试图", tip_debug_out: "把检测框画到图上存进调试目录，方便排查（--debug）",
    lbl_multi: "多水印叠加", tip_multi: "一张图里同时有多种不同水印时开启（--multi-stamp）",
    lbl_texts: "文字兜底", tip_texts: "没有截图模板时，临时用系统字体渲染这些文字去匹配（逗号分隔）",
    ph_texts: "可选，多个用逗号隔开",
    sec_vlm: "AI 检测 (VLM)",
    btn_test_vlm: "测试", tip_test_vlm: "发一条测试请求，检查 AI 服务通不通",
    lbl_use_vlm: "用 AI 找文字", tip_use_vlm: "模板没命中时，调用视觉模型找后贴文字（避开衣服/海报等原有文字）",
    lbl_force_vlm: "只用 AI 检测", lbl_force_vlm_tip: "跳过模板匹配，直接全部走 AI（不改动现有模板开关）",
    lbl_vlm_verify: "修完自动复查", tip_vlm_verify: "修好后让 AI 再看一眼，有残留就自动扩框重修一次",
    lbl_vlm_save_st: "新水印存模板", tip_vlm_save_st: "AI 发现背景干净的新水印时，自动抠出透明模板存下来",
    lbl_vlm_url: "接口地址", tip_vlm_url: "OpenAI 兼容接口地址，例如本地 llama.cpp / vLLM",
    lbl_vlm_model: "模型名", tip_vlm_model: "传给接口的模型名称",
    lbl_vlm_conc: "并发数", lbl_vlm_conc_tip: "同时发起的 AI 请求数（1–32，默认 1）；需服务端支持并发",
    lbl_vlm_pad: "框外扩 px", tip_vlm_pad: "AI 框出的范围往外多扩几像素（默认 12）",
    lbl_think_mode: "思考模式", tip_think_mode: "找框任务建议关掉，速度更快、不容易截断",
    lbl_think_budget: "思考上限", tip_think_budget: "-1 跟随服务，0 关闭思考，正数为最大思考长度",
    opt_think_auto: "默认", opt_think_off: "关闭", opt_think_on: "开启",
    lbl_max_tokens: "最大输出", tip_max_tokens: "AI 单次回复的最大长度（默认 1024）",
    lbl_temp: "随机度", tip_temp: "越低越稳定，找水印建议保持 0.0",
    lbl_max_side: "发图最长边", tip_max_side: "发给 AI 前缩放图片（默认 1600，填 0 传原图）；不影响最终修补清晰度",
    lbl_timeout: "超时 (秒)", tip_timeout: "等待 AI 回复的最长秒数（默认 60）",
    lbl_img_fmt: "发图格式", tip_img_fmt: "JPEG 省流量更快，PNG 无损画质更好",
    opt_fmt_jpg90: "JPEG 90", opt_fmt_jpg95: "JPEG 95", opt_fmt_png: "PNG 无损",
    lbl_extra_json: "附加参数 (JSON)", tip_extra_json: "额外合并到请求体里的 JSON 字段，例如 {\"top_p\": 0.9}",
    btn_format_json: "格式化", tip_format_json: "校验并美化 JSON 格式",
    tip_region_resize_y: "上下拖拽调整输入框区域高度（双击重置）",
    tip_ws_resize: "上下拖拽调整画廊与日志区域比例（双击重置）",
    sec_log: "日志", tip_copy_log: "复制当前全部日志",
    stat_done: "进度", stat_ok: "模板修复", stat_vlm: "AI 修复", stat_um: "未命中", stat_rv: "待检查", stat_time: "耗时",
    tab_all: "全部", tab_ok: "模板", tab_vlm: "AI", tab_um: "未命中", tab_rv: "待检查", tab_skip: "跳过",
    gal_tip: "点击卡片对比", gal_tip_detail: "点击任意卡片可分屏对比原图、成品和调试框",
    gal_sort_tip: "结果列表排序方式", gal_sort_order: "完成顺序", gal_sort_name_asc: "名称 A→Z", gal_sort_name_desc: "名称 Z→A",
    gal_empty: "暂无结果，点右上角「开始」运行批处理",
    stamps_empty: "暂无模板，可点「+ 上传」或「AI 找模板」",
    btn_send_fix: "补刀 →", tip_send_fix: "在手动补刀页打开这张图继续精修",
    btn_reprocess: "↻ 重跑", btn_reprocessing: "处理中...", btn_reprocess_tip: "用当前左侧参数，从原图单独重跑这一张",
    btn_force_vlm: "↻ AI 重跑", btn_force_vlm_tip: "跳过模板，直接用 AI 从原图重跑这一张",
    btn_restore: "恢复原图", tip_restore: "用输入目录里的原图替换当前输出文件", btn_restored: "已恢复",
    view_cmp: "对比", view_out: "成品", view_in: "原图", view_dbg: "调试", btn_close: "关闭",
    btn_del_stamp: "删除", btn_disable_stamp: "禁用（保留文件，不主动比对）", btn_enable_stamp: "启用此模板",
    btn_enable_all: "全启", btn_disable_all: "全禁",
    btn_enable_all_tip: "启用当前所有模板", btn_disable_all_tip: "禁用当前所有模板（不删除文件）",
    st_sort_tip: "排序方式",
    st_sort_name_asc: "名称 A→Z", st_sort_name_desc: "名称 Z→A",
    st_sort_fill_desc: "占比 高→低", st_sort_fill_asc: "占比 低→高",
    st_sort_mtime_desc: "最新优先", st_sort_mtime_asc: "最早优先",
    st_sort_active_first: "启用优先", st_sort_disabled_first: "禁用优先",
    st_sort_group: "重复组",
    btn_dup_filter: "仅重复", tip_dup_filter: "只显示疑似重复的模板",
    btn_dup_manage: "整理", tip_dup_manage: "打开分组对比弹窗，一键清理重复模板",
    dup_modal_title: "疑似重复模板",
    btn_dup_disable_all: "禁用其余", btn_dup_delete_all: "删除其余",
    btn_dup_disable_grp: "禁用其余", btn_dup_delete_grp: "删除其余",
    dup_keep_badge: "推荐", dup_empty: "没发现重复模板",
    dup_badge_tip: "点击查看同组模板并整理",
    st_bg_checker: "棋盘", st_bg_dark: "深底", st_bg_light: "浅底",
    st_active_badge: "启用", st_btn_disable: "禁用", st_btn_enable: "启用",
    st_off_badge: "已禁", st_off_tip: "已禁用（保留文件，不主动比对）",
    resizer_tip: "拖拽调整侧栏宽度（双击重置）",
    sec_collapse: "折叠", sec_expand: "展开",
    btn_prev_tip: "上一张 (←)", btn_next_tip: "下一张 (→)",
    state_idle: "空闲", state_run: "运行中", state_disc: "找模板中",
    prog_wait: "等待开始", prog_done: "已完成", prog_cur: "正在处理: ",
    log_ready: "就绪。点右上角「开始」运行批处理。",
    log_starting: "正在启动...", prog_init: "初始化中...",
    cmp_orig: "原图", cmp_out: "成品", pending_unit: "张", skip_lbl: "跳过",
    no_dbg: "这张图没有调试框图",
    mode_sparse_core: "稀疏", mode_convex_hull: "实心", mode_standard: "常规", mode_error: "损坏",
    lbl_badge_skip: "跳过", lbl_badge_um: "未命中", lbl_badge_restored: "已恢复",
    err_refresh: "刷新失败", err_toggle: "切换失败", err_delete: "删除失败",
    err_upload: "上传失败", err_dedup: "整理失败", err_start: "启动失败",
  },
  en: {
    nav_batch: "Batch", nav_fix: "Fix", fix_frame_title: "Manual Fix Workbench",
    tip_lang: "Switch language",
    btn_refresh_tip: "Rescan folders and sync Fix tab",
    dir_badge_in: "in", dir_badge_out: "out",
    btn_stop: "■ Stop", btn_start: "▶ Start",
    tip_run_start: "Start batch watermark removal", tip_run_stop: "Stop safely after current image",
    sec_dirs: "Folders",
    lbl_input: "Input", lbl_output: "Output", lbl_debug: "Debug", lbl_stamps: "Templates",
    tip_dir_input: "Source images folder (subfolders supported)",
    tip_dir_output: "Where cleaned images are saved (auto-created)",
    tip_dir_debug: "Where debug boxes and logs are saved (auto-created)",
    tip_dir_stamps: "Folder holding transparent PNG watermark templates",
    btn_browsing: "Picking...", btn_browse_tip: "Choose folder",
    dir_checking: "Checking...", dir_unset: "Not set", dir_missing_err: "Missing", dir_missing_auto: "Auto-create",
    dir_not_dir: "Not a folder", dir_read_err: "Read error",
    dir_tip_auto: "Will be created automatically when you run", dir_tip_input_excl: " (excludes output/debug/stamps)",
    sec_stamps: "Templates",
    btn_discover: "AI Find", btn_discover_tip: "Scan images with AI and extract transparent templates",
    btn_upload: "+ Upload", tip_upload_stamp: "Upload a watermark template image",
    lbl_disc_sample: "Samples", tip_disc_sample: "How many images to scan (0 = all)",
    lbl_disc_min: "Min hits", tip_disc_min: "Minimum images a watermark must appear in",
    lbl_disc_um: "Unmatched only", tip_disc_um: "Only scan images listed in debug/_unmatched.txt",
    lbl_disc_crops: "Save crops", tip_disc_crops: "Save candidate crops into debug/ for review",
    lbl_disc_center: "Check center", tip_disc_center: "Also scan image center if corners miss",
    btn_disc_start: "Start Scan",
    sec_params: "Repair Settings",
    lbl_mode: "Mode", tip_mode: "Inpaint: erase & rebuild (best)\nUnblend: try reversing transparency first",
    opt_mode_inpaint: "Inpaint", opt_mode_auto: "Unblend",
    lbl_cleanup: "Engine", tip_cleanup: "LaMa: best quality (recommended)\nTelea: fast fallback\nDetect only: save boxes without editing",
    opt_clean_lama: "LaMa", opt_clean_telea: "Telea", opt_clean_none: "Detect only",
    lbl_lama_dev: "Device", tip_lama_dev: "Hardware for LaMa; Auto picks GPU when available",
    opt_dev_auto: "Auto (GPU)", opt_dev_cuda: "cuda:0 (VRAM)", opt_dev_cpu: "CPU (RAM)",
    lbl_min_s: "Min size", tip_min_s: "Smallest template scale factor (default 0.35)",
    lbl_max_s: "Max size", tip_max_s: "Largest template scale factor (default 2.50)",
    lbl_ang: "Angle ±°", tip_ang: "Max rotation search range in degrees (default 16)",
    lbl_thr: "Match", tip_thr: "Higher = stricter matching, fewer false hits (default 0.45)",
    lbl_edge_thr: "Edge", tip_edge_thr: "Edge verification cutoff to cut false hits (default 0.40)",
    lbl_dilate: "Expand", tip_dilate: "Expand erased mask outward by N pixels (default 2)",
    lbl_mask_thr: "Mask cut", tip_mask_thr: "Ignore faint template pixels below this alpha (default 0.13)",
    lbl_close_k: "Gap fill", tip_close_k: "Close thin gaps in strokes (-1 = auto)",
    lbl_overwrite: "Re-run done files",
    hint_resume: "Existing output files are skipped by default. Turn on to reprocess & overwrite (--overwrite).",
    lbl_copy_um: "Copy unmatched", tip_copy_um: "Copy images without hits to output as-is (--copy-unmatched)",
    lbl_debug_out: "Save debug images", tip_debug_out: "Save detection box previews to debug/ (--debug)",
    lbl_multi: "Multiple watermarks", tip_multi: "Match more than one watermark type per image (--multi-stamp)",
    lbl_texts: "Text fallback", tip_texts: "Optional font-rendered text to match when no image template exists (comma-separated)",
    ph_texts: "Optional, comma-separated",
    sec_vlm: "AI Detection (VLM)",
    btn_test_vlm: "Test", tip_test_vlm: "Ping the AI server to verify connectivity",
    lbl_use_vlm: "Detect overlay text", tip_use_vlm: "Ask a vision model to find pasted text while ignoring real-world text",
    lbl_force_vlm: "AI only (skip stamps)", lbl_force_vlm_tip: "Skip templates and send every image straight to AI (keeps template toggles intact)",
    lbl_vlm_verify: "Auto re-check", tip_vlm_verify: "Re-check repaired areas with AI and retry once if residue remains",
    lbl_vlm_save_st: "Save new hits", tip_vlm_save_st: "Auto-extract clean AI hits as transparent templates",
    lbl_vlm_url: "API URL", tip_vlm_url: "OpenAI-compatible endpoint (e.g. local llama.cpp / vLLM)",
    lbl_vlm_model: "Model", tip_vlm_model: "Model name sent in API requests",
    lbl_vlm_conc: "Parallel", lbl_vlm_conc_tip: "Concurrent AI requests (1-32, default 1). Requires server parallelism.",
    lbl_vlm_pad: "Box pad", tip_vlm_pad: "Extra padding pixels around AI boxes (default 12)",
    lbl_think_mode: "Thinking", tip_think_mode: "Turn off for faster box detection and fewer truncated replies",
    lbl_think_budget: "Think cap", tip_think_budget: "-1 server default, 0 off, >0 token cap",
    opt_think_auto: "Auto", opt_think_off: "Off", opt_think_on: "On",
    lbl_max_tokens: "Max tokens", tip_max_tokens: "Max tokens per AI response (default 1024)",
    lbl_temp: "Randomness", tip_temp: "Lower is more consistent; keep 0.0 for detection",
    lbl_max_side: "Max side", tip_max_side: "Resize sent images (default 1600, 0 = original). Final output stays full-res.",
    lbl_timeout: "Timeout (s)", tip_timeout: "Request timeout in seconds (default 60)",
    lbl_img_fmt: "Image format", tip_img_fmt: "JPEG is smaller & faster; PNG is lossless",
    opt_fmt_jpg90: "JPEG 90", opt_fmt_jpg95: "JPEG 95", opt_fmt_png: "PNG",
    lbl_extra_json: "Extra JSON", tip_extra_json: "Extra JSON fields merged into the request body, e.g. {\"top_p\": 0.9}",
    btn_format_json: "Format", tip_format_json: "Validate and pretty-print JSON",
    tip_region_resize_y: "Drag to resize this input region (double-click to reset)",
    tip_ws_resize: "Drag to resize Gallery vs Log height (double-click to reset)",
    sec_log: "Log", tip_copy_log: "Copy all log text",
    stat_done: "Progress", stat_ok: "Template", stat_vlm: "AI", stat_um: "Unmatched", stat_rv: "Check", stat_time: "Time",
    tab_all: "All", tab_ok: "Template", tab_vlm: "AI", tab_um: "Unmatched", tab_rv: "Check", tab_skip: "Skipped",
    gal_tip: "Click card to compare", gal_tip_detail: "Click any card to compare before, after, and debug boxes",
    gal_sort_tip: "Sort results", gal_sort_order: "Done order", gal_sort_name_asc: "Name A→Z", gal_sort_name_desc: "Name Z→A",
    gal_empty: "No results yet. Click Start to run a batch.",
    stamps_empty: "No templates yet. Click + Upload or AI Find.",
    btn_send_fix: "Fix →", tip_send_fix: "Open this image in the manual Fix tab",
    btn_reprocess: "↻ Retry", btn_reprocessing: "Working...", btn_reprocess_tip: "Re-run this image from original using current settings",
    btn_force_vlm: "↻ AI", btn_force_vlm_tip: "Skip templates and re-run this image with AI",
    btn_restore: "Restore", tip_restore: "Replace output with original image from input/", btn_restored: "Restored",
    view_cmp: "Split", view_out: "After", view_in: "Before", view_dbg: "Debug", btn_close: "Close",
    btn_del_stamp: "Delete", btn_disable_stamp: "Disable (keep file, skip matching)", btn_enable_stamp: "Enable template",
    btn_enable_all: "All On", btn_disable_all: "All Off",
    btn_enable_all_tip: "Enable all templates", btn_disable_all_tip: "Disable all templates (keeps files)",
    st_sort_tip: "Sort order",
    st_sort_name_asc: "Name A→Z", st_sort_name_desc: "Name Z→A",
    st_sort_fill_desc: "Fill % ↓", st_sort_fill_asc: "Fill % ↑",
    st_sort_mtime_desc: "Newest", st_sort_mtime_asc: "Oldest",
    st_sort_active_first: "Active first", st_sort_disabled_first: "Off first",
    st_sort_group: "Dup group",
    btn_dup_filter: "Dups", tip_dup_filter: "Show suspected duplicates only",
    btn_dup_manage: "Dedupe", tip_dup_manage: "Compare duplicate groups and clean up",
    dup_modal_title: "Duplicate Templates",
    btn_dup_disable_all: "Disable Extras", btn_dup_delete_all: "Delete Extras",
    btn_dup_disable_grp: "Disable Extras", btn_dup_delete_grp: "Delete Extras",
    dup_keep_badge: "Best", dup_empty: "No duplicates found",
    dup_badge_tip: "View duplicate group",
    st_bg_checker: "Grid", st_bg_dark: "Dark", st_bg_light: "Light",
    st_active_badge: "On", st_btn_disable: "Disable", st_btn_enable: "Enable",
    st_off_badge: "Off", st_off_tip: "Disabled (file kept, skipped in matching)",
    resizer_tip: "Drag to resize sidebar (double-click to reset)",
    sec_collapse: "Collapse", sec_expand: "Expand",
    btn_prev_tip: "Prev (←)", btn_next_tip: "Next (→)",
    state_idle: "Idle", state_run: "Running", state_disc: "Scanning",
    prog_wait: "Ready", prog_done: "Done", prog_cur: "Working: ",
    log_ready: "Ready. Click Start to run a batch.",
    log_starting: "Starting...", prog_init: "Initializing...",
    cmp_orig: "Before", cmp_out: "After", pending_unit: "imgs", skip_lbl: "Skip",
    no_dbg: "No debug image available",
    mode_sparse_core: "Sparse", mode_convex_hull: "Solid", mode_standard: "Standard", mode_error: "Error",
    lbl_badge_skip: "Skip", lbl_badge_um: "Miss", lbl_badge_restored: "Restored",
    err_refresh: "Refresh failed", err_toggle: "Toggle failed", err_delete: "Delete failed",
    err_upload: "Upload failed", err_dedup: "Dedup failed", err_start: "Failed to start",
  },
};

let lang = localStorage.getItem("wm_lang") || "en";
let tab = "all";
let allResults = [];
let filteredResults = [];
let modalIdx = -1;
let lastOutputCount = 0;
let modalView = "compare";
let splitPos = 0.5;
let lastLogCount = 0;
let lastResCount = 0;
let lastDiscoverSeq = 0;
let lastStampsSeq = 0;
let lastConfigRev = 0;
let stampActionChain = Promise.resolve();
let dupFilterOnly = false;
const dupKeepSelection = {};
let lastVisibleStamps = [];
let stampModalFile = "";
let stampModalBg = localStorage.getItem("wm_stamp_bg") || "checker";
const DUP_COLORS = ["#f59e0b", "#38bdf8", "#a78bfa", "#34d399", "#fb7185", "#facc15", "#60a5fa", "#c084fc"];
let mediaRev = 1;
let fixLoaded = false;
let lastStamps = [];
let lastStatus = null;
let lastRuntime = null;
let lastInputCount = null;
let lastDirStats = null;
let dirCheckTimer = null;
let dirCheckSeq = 0;
let lastDevSig = "";
let pollTimer = null;

function t(key) { return (I18N[lang] && I18N[lang][key]) || I18N.en[key] || key; }

function renderInCount() {
  const el = $("inCountLbl");
  if (el && lastInputCount !== null) {
    el.textContent = `${lastInputCount} ${t("pending_unit")}`;
  }
}
function renderDirBadge() {
  const el = $("dirBadge");
  if (el) {
    el.textContent = `${t("dir_badge_in")}: ${lastInputCount ?? 0} · ${t("dir_badge_out")}: ${lastOutputCount ?? 0}`;
  }
}

const DIR_FIELDS = [
  { key: "input", inputId: "dirInput", statusId: "dirStatusInput" },
  { key: "output", inputId: "dirOutput", statusId: "dirStatusOutput" },
  { key: "debug", inputId: "dirDebug", statusId: "dirStatusDebug" },
  { key: "stamps", inputId: "dirStamps", statusId: "dirStatusStamps" },
];

function formatDirStat(key, st) {
  if (!st) return { cls: "empty", text: "-", title: "" };
  const err = String(st.error || "");
  const pathLine = st.path ? (lang === "en" ? `Path: ${st.path}` : `路径: ${st.path}`) : "";
  if (err === "empty") {
    return {
      cls: "err",
      text: t("dir_unset"),
      title: lang === "en" ? "Please enter or browse a folder path" : "请输入或点击「浏览」选择文件夹",
    };
  }
  if (!st.exists) {
    if (key === "output" || key === "debug") {
      return {
        cls: "missing",
        text: t("dir_missing_auto"),
        title: [pathLine, t("dir_tip_auto")].filter(Boolean).join("\n"),
      };
    }
    return {
      cls: "err",
      text: t("dir_missing_err"),
      title: [pathLine, lang === "en" ? "Directory does not exist" : "找不到该目录，请检查路径或点击「浏览」"].filter(Boolean).join("\n"),
    };
  }
  if (!st.is_dir) {
    return {
      cls: "err",
      text: t("dir_not_dir"),
      title: [pathLine, lang === "en" ? "Path is not a directory" : "该路径不是文件夹"].filter(Boolean).join("\n"),
    };
  }
  if (err && err !== "load_failed") {
    return {
      cls: "err",
      text: t("dir_read_err"),
      title: [pathLine, err].filter(Boolean).join("\n"),
    };
  }
  const cnt = Number(st.count || 0);
  const errCnt = Number(st.error_count || 0);
  const errFiles = Array.isArray(st.error_files) ? st.error_files : [];
  if (key === "stamps") {
    const disCnt = Number(st.disabled_count || 0);
    const enCnt = Math.max(0, Number(st.enabled_count !== undefined ? st.enabled_count : (cnt - disCnt)));
    const unit = lang === "en" ? (cnt === 1 ? "stamp" : "stamps") : "个模板";
    if (errCnt > 0 && cnt === 0) {
      return {
        cls: "err",
        text: lang === "en" ? `${errCnt} failed` : `${errCnt} 个加载失败`,
        title: [pathLine, ...(errFiles.length ? [errFiles.join("\n")] : [])].filter(Boolean).join("\n"),
      };
    }
    if (errCnt > 0) {
      return {
        cls: "warn",
        text: lang === "en" ? `${enCnt}/${cnt} ok · ${errCnt} err` : `${enCnt}/${cnt} 启用 · ${errCnt} 失败`,
        title: [
          pathLine,
          lang === "en" ? `Loaded ${cnt} templates (${enCnt} active, ${disCnt} disabled), ${errCnt} failed to read:` : `共 ${cnt} 个模板（启用 ${enCnt}、禁用 ${disCnt}），${errCnt} 个读取失败：`,
          ...errFiles,
        ].filter(Boolean).join("\n"),
      };
    }
    if (cnt > 0 && disCnt > 0) {
      return {
        cls: enCnt > 0 ? "ok" : "warn",
        text: lang === "en" ? `${enCnt} active · ${disCnt} off` : `${enCnt} 启用 · ${disCnt} 禁用`,
        title: [
          pathLine,
          lang === "en"
            ? `${enCnt} active, ${disCnt} disabled (disabled files are kept and skipped in active matching, but may still be auto-captured as new templates)`
            : `启用 ${enCnt} 个，禁用 ${disCnt} 个（禁用模板保留文件且不主动比对，但命中条件时仍可自动生成新模板）`,
        ].filter(Boolean).join("\n"),
      };
    }
    if (cnt > 0) {
      return {
        cls: "ok",
        text: lang === "en" ? `${cnt} ${unit}` : `已加载 ${cnt} ${unit}`,
        title: [pathLine, lang === "en" ? `Loaded ${cnt} valid template(s)` : `已成功加载 ${cnt} 个有效模板`].filter(Boolean).join("\n"),
      };
    }
    return {
      cls: "warn",
      text: lang === "en" ? "0 stamps" : "0 个模板",
      title: [pathLine, lang === "en" ? "No template images found in this folder" : "当前目录下未找到水印模板图片"].filter(Boolean).join("\n"),
    };
  }

  const unit = lang === "en" ? (cnt === 1 ? "img" : "imgs") : "张图片";
  const tipParts = [pathLine];
  if (cnt > 0) {
    tipParts.push(lang === "en"
      ? `${cnt} image(s) detected${key === "input" ? t("dir_tip_input_excl") : ""}`
      : `共检测到 ${cnt} ${unit}${key === "input" ? t("dir_tip_input_excl") : ""}`);
  } else {
    tipParts.push(lang === "en"
      ? `No image files found${key === "input" ? t("dir_tip_input_excl") : ""}`
      : `当前目录下暂无图片${key === "input" ? t("dir_tip_input_excl") : ""}`);
  }
  return {
    cls: st.status || (cnt > 0 ? "ok" : (key === "input" ? "warn" : "empty")),
    text: lang === "en" ? `${cnt} ${unit}` : `${cnt} ${unit}`,
    title: tipParts.filter(Boolean).join("\n"),
  };
}

function setDirStatusChecking(key = null) {
  for (const f of DIR_FIELDS) {
    if (key && f.key !== key) continue;
    const el = $(f.statusId);
    if (!el) continue;
    el.className = "dir-status loading";
    const txt = el.querySelector(".dir-status-txt");
    if (txt) txt.textContent = t("dir_checking");
  }
}

function renderDirStats(stats) {
  if (!stats || typeof stats !== "object") return;
  lastDirStats = stats;
  for (const f of DIR_FIELDS) {
    const el = $(f.statusId);
    if (!el || !stats[f.key]) continue;
    const fmt = formatDirStat(f.key, stats[f.key]);
    el.className = `dir-status ${fmt.cls}`;
    el.title = fmt.title;
    const txt = el.querySelector(".dir-status-txt");
    if (txt) txt.textContent = fmt.text;
  }
  if (stats.input) {
    lastInputCount = Number(stats.input.count || 0);
    renderInCount();
  }
}

function getDirPayload() {
  return {
    input_dir: $("dirInput").value,
    output_dir: $("dirOutput").value,
    debug_dir: $("dirDebug").value,
    stamps_dir: $("dirStamps").value,
  };
}

async function checkDirsStatus(immediate = false, showLoading = false) {
  clearTimeout(dirCheckTimer);
  const run = async () => {
    const seq = ++dirCheckSeq;
    if (showLoading) setDirStatusChecking();
    try {
      const r = await apiPost("/api/dirs/status", getDirPayload());
      if (seq !== dirCheckSeq || !r || !r.ok || !r.dir_stats) return;
      renderDirStats(r.dir_stats);
    } catch {}
  };
  if (immediate) return run();
  dirCheckTimer = setTimeout(run, 380);
}

function updateCardCollapseBtn(card) {
  const btn = card && card.querySelector(":scope > .card-title .card-collapse-btn");
  if (!btn) return;
  const expanded = !card.classList.contains("collapsed");
  const lbl = t(expanded ? "sec_collapse" : "sec_expand");
  btn.setAttribute("aria-expanded", String(expanded));
  btn.setAttribute("aria-label", lbl);
  btn.title = lbl;
  btn.removeAttribute("data-tip");
}
function updateAllCardCollapseBtns() {
  document.querySelectorAll(".sidebar .card[data-card-id]").forEach(updateCardCollapseBtn);
}

function applyLang() {
  document.documentElement.lang = lang === "en" ? "en" : "zh-CN";
  $("btnLang").textContent = lang === "en" ? "中文" : "EN";
  document.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
  document.querySelectorAll("[data-i18n-title]").forEach((el) => { el.title = t(el.dataset.i18nTitle); el.removeAttribute("data-tip"); });
  document.querySelectorAll("[data-i18n-aria-label]").forEach((el) => { el.setAttribute("aria-label", t(el.dataset.i18nAriaLabel)); });
  document.querySelectorAll("[data-i18n-tip]").forEach((el) => { el.setAttribute("data-tip", t(el.dataset.i18nTip)); });
  document.querySelectorAll("[data-i18n-ph]").forEach((el) => { el.placeholder = t(el.dataset.i18nPh); });
  updateAllCardCollapseBtns();
  renderInCount();
  renderDirBadge();
  if (lastDirStats) renderDirStats(lastDirStats);
  if (lastStatus) applyStatus(lastStatus);
  else $("logBox").textContent = t("log_ready");
  if (lastRuntime) renderRuntime(lastRuntime, true);
  renderStamps(lastStamps);
  renderGallery();
  if (modalIdx >= 0) renderModal();
  if (fixLoaded) {
    try { $("fixFrame").contentWindow.postMessage({ type: "fix_set_lang", lang }, "*"); } catch {}
  }
}

const PERSIST_IDS = [
  "dirInput","dirOutput","dirDebug","dirStamps",
  "cfgMode","cfgCleanup","cfgLamaDevice","cfgMinS","cfgMaxS","cfgAng","cfgThr","cfgEdgeThr","cfgDilate",
  "cfgMaskThr","cfgCloseK","cfgOverwrite","cfgCopyUM","cfgDebug","cfgMulti","cfgTexts",
  "cfgUseVlm","cfgForceVlm","cfgVlmVerify","cfgVlmSaveStamps","cfgVlmUrl","cfgVlmModel","cfgVlmConcurrency","cfgVlmPad",
  "cfgVlmThinkMode","cfgVlmThinkBudget","cfgVlmMaxTokens","cfgVlmTemp","cfgVlmMaxSide","cfgVlmTimeout","cfgVlmImgFmt","cfgVlmExtra",
  "discSample","discMinImgs","discUnmatched","discSaveCrops","discCenter","stampsSort","galSort"
];
let _savePrefsTimer = null;
const SIDEBAR_DEFAULT_W = 364, SIDEBAR_MIN_W = 280, SIDEBAR_MAX_W = 760;
let sidebarW = (() => {
  const v = Number(localStorage.getItem("wm_sidebar_w"));
  return Number.isFinite(v) && v >= SIDEBAR_MIN_W ? v : SIDEBAR_DEFAULT_W;
})();
function clampSidebarWidth(w) {
  const maxW = Math.max(SIDEBAR_MIN_W, Math.min(SIDEBAR_MAX_W, Math.floor(window.innerWidth * 0.6)));
  return Math.round(Math.max(SIDEBAR_MIN_W, Math.min(maxW, w)));
}
function applySidebarWidth(w, persist = false) {
  const num = Number(w);
  if (!Number.isFinite(num)) return;
  const eff = clampSidebarWidth(num);
  $("batchView").style.setProperty("--sidebar-w", `${eff}px`);
  if (persist) {
    sidebarW = eff;
    localStorage.setItem("wm_sidebar_w", String(sidebarW));
    savePrefs(true);
  }
}

function collectPrefs() {
  const o = { _lang: lang, _sidebar_w: sidebarW };
  for (const id of PERSIST_IDS) {
    const el = $(id);
    if (!el) continue;
    o[id] = el.type === "checkbox" ? el.checked : el.value;
  }
  return o;
}
function savePrefs(immediate = false) {
  const o = collectPrefs();
  localStorage.setItem("wm_batch_prefs", JSON.stringify(o));
  const flush = () => {
    apiPost("/api/prefs", o).catch(() => {});
  };
  clearTimeout(_savePrefsTimer);
  if (immediate) flush();
  else _savePrefsTimer = setTimeout(flush, 300);
}
function applyPrefs(o) {
  if (!o || typeof o !== "object") return;
  if (o._lang === "zh" || o._lang === "en") {
    lang = o._lang;
    localStorage.setItem("wm_lang", lang);
  }
  if (o._sidebar_w !== undefined && Number.isFinite(Number(o._sidebar_w))) {
    sidebarW = clampSidebarWidth(Number(o._sidebar_w));
    localStorage.setItem("wm_sidebar_w", String(sidebarW));
    applySidebarWidth(sidebarW, false);
  }
  for (const id of PERSIST_IDS) {
    if (!(id in o)) continue;
    const el = $(id);
    if (!el) continue;
    if (el.type === "checkbox") el.checked = !!o[id];
    else if (o[id] !== null && o[id] !== undefined) {
      if (id.startsWith("dir") && String(o[id]) === "") continue;
      el.value = o[id];
    }
  }
}
function loadPrefs() {
  try { applyPrefs(JSON.parse(localStorage.getItem("wm_batch_prefs") || "{}")); } catch {}
}

function getVlmOpts() {
  const fmtRaw = ($("cfgVlmImgFmt").value || "jpg:90").split(":");
  return {
    max_tokens: parseInt($("cfgVlmMaxTokens").value, 10) || 1024,
    temperature: parseFloat($("cfgVlmTemp").value) || 0.0,
    think_mode: $("cfgVlmThinkMode").value || "auto",
    think_budget: parseInt($("cfgVlmThinkBudget").value, 10),
    extra_json: $("cfgVlmExtra").value || "",
    img_format: fmtRaw[0] || "jpg",
    img_quality: parseInt(fmtRaw[1], 10) || 90,
  };
}

function toast(msg, ms = 2400) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.classList.remove("show"), ms);
}
async function apiPost(url, body = {}) {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Token": TOKEN },
    body: JSON.stringify(body),
  });
  return r.json();
}
function fmtSec(s) {
  s = Math.round(s);
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  return `${m}m${String(s % 60).padStart(2, "0")}s`;
}
function mediaUrl(kind, rel, thumb = false) {
  return `/api/media?kind=${encodeURIComponent(kind)}&rel=${encodeURIComponent(rel)}${thumb ? "&thumb=1" : ""}&v=${mediaRev}`;
}

let lastFixSyncAt = 0;
function triggerFixSync(force = false) {
  if (!fixLoaded) return;
  const now = Date.now();
  if (!force && now - lastFixSyncAt < 2500) return;
  lastFixSyncAt = now;
  try { $("fixFrame").contentWindow.postMessage({ type: "fix_sync" }, "*"); } catch {}
}

function switchMainTab(name, openRel = "") {
  name = name === "fix" ? "fix" : "batch";
  localStorage.setItem("wm_main_tab", name);
  try {
    const nextUrl = name === "fix" ? "#fix" : (location.pathname + location.search);
    history.replaceState(null, "", nextUrl);
  } catch {}
  document.querySelectorAll(".nav-tab").forEach((b) => b.classList.toggle("active", b.dataset.mainTab === name));
  $("batchView").classList.toggle("hidden", name !== "batch");
  $("fixView").classList.toggle("show", name === "fix");
  document.querySelectorAll(".batch-only").forEach((el) => { el.style.display = name === "batch" ? "" : "none"; });
  if (name === "fix") {
    const fr = $("fixFrame");
    if (!fixLoaded) {
      fixLoaded = true;
      fr.src = openRel ? `/fix/?open=${encodeURIComponent(openRel)}` : "/fix/";
      fr.addEventListener("load", () => {
        setTimeout(() => {
          fr.contentWindow.postMessage({ type: "fix_set_lang", lang }, "*");
        }, 120);
      }, { once: true });
    } else {
      fr.contentWindow.postMessage({ type: "fix_set_lang", lang }, "*");
      if (openRel) {
        triggerFixSync(true);
        setTimeout(() => fr.contentWindow.postMessage({ type: "fix_open_rel", rel: openRel }, "*"), 120);
      } else {
        triggerFixSync(true);
      }
    }
  }
}

async function doRefresh(openRel = "", silent = false) {
  const btn = $("btnRefresh");
  btn.disabled = true;
  try {
    const r = await apiPost("/api/refresh", getDirPayload());
    if (!r.ok) { toast(r.error || t("err_refresh")); return; }
    mediaRev = r.media_rev || (mediaRev + 1);
    lastInputCount = r.input_count;
    lastOutputCount = r.output_count || 0;
    renderInCount();
    if (r.dir_stats) renderDirStats(r.dir_stats);
    renderDirBadge();
    applyStampsPayload(r);
    const prevModalItem = modalIdx >= 0 ? filteredResults[modalIdx] : null;
    if (r.status) {
      allResults = Array.isArray(r.status.results) ? r.status.results : [];
      lastResCount = allResults.length;
      applyStatus(r.status);
    }
    renderGallery();
    if (prevModalItem) {
      if (filteredResults.length === 0) {
        closeModal();
      } else {
        const nextIdx = filteredResults.findIndex((x) =>
          (prevModalItem.input_rel && x.input_rel === prevModalItem.input_rel) ||
          (prevModalItem.output_rel && x.output_rel === prevModalItem.output_rel)
        );
        if (nextIdx >= 0) {
          modalIdx = nextIdx;
          renderModal();
        } else {
          closeModal();
        }
      }
    }
    if (fixLoaded) $("fixFrame").contentWindow.postMessage({ type: "fix_reload", rel: openRel }, "*");
    if (!silent) {
      toast(lang === "en"
        ? `Refreshed: in ${r.input_count} · out ${r.output_count} · stamps ${r.stamps.length}`
        : `已刷新：input ${r.input_count} 张 · output ${r.output_count} 张 · 模板 ${r.stamps.length} 个`);
    }
  } catch (e) {
    toast(e.message);
  } finally {
    btn.disabled = false;
  }
}

function localizeBadge(item) {
  if (item.status === "skipped") return t("lbl_badge_skip");
  if (item.status === "unmatched") {
    return item.label === "Restored" ? t("lbl_badge_restored") : t("lbl_badge_um");
  }
  return item.label;
}
function localizeInfo(info) {
  const s = String(info || "");
  if (lang === "en") return s;
  return s
    .replace(/exists in output\//g, "output 中已存在")
    .replace(/restored original/g, "已恢复原图")
    .replace(/(\d+)\s+boxes\b/g, "$1 框")
    .replace(/\bhits\s+(\d+)/g, "命中 $1")
    .replace(/grid\+/g, "晶格+")
    .replace(/edge\+/g, "边缘+")
    .replace(/·\s*copied\b/g, "· 已原样复制")
    .replace(/·\s*review\b/g, "· 待复核")
    .replace(/·\s*mask\s+0px\b/g, "· 掩膜 0px")
    .replace(/\bVLM:\s*no overlay found\b/g, "VLM 未检出叠加文字")
    .replace(/\bno candidate\b/g, "无可用候选")
    .replace(/\bbest=/g, "最高分=");
}

function applyStampsPayload(payload) {
  if (!payload || !Array.isArray(payload.stamps)) return false;
  if (typeof payload.config_rev === "number") {
    if (payload.config_rev < lastConfigRev) return false;
    lastConfigRev = payload.config_rev;
  }
  renderStamps(payload.stamps);
  return true;
}

function enqueueStampMutation(fn) {
  const next = stampActionChain.then(fn, fn);
  stampActionChain = next.catch(() => {});
  return next;
}

function getDupGroups(stamps) {
  const map = new Map();
  for (const st of (Array.isArray(stamps) ? stamps : [])) {
    const gid = Number(st.dup_group || 0);
    if (gid <= 0) continue;
    if (!map.has(gid)) map.set(gid, []);
    map.get(gid).push(st);
  }
  const out = [];
  for (const [gid, members] of [...map.entries()].sort((a, b) => a[0] - b[0])) {
    if (members.length < 2) continue;
    members.sort((a, b) =>
      (Number(!!b.dup_recommended) - Number(!!a.dup_recommended)) ||
      (Number(!!a.disabled) - Number(!!b.disabled)) ||
      String(a.name || a.file).localeCompare(String(b.name || b.file), undefined, { numeric: true, sensitivity: "base" })
    );
    const rec = members.find((m) => !!m.dup_recommended) || members[0];
    if (!dupKeepSelection[gid] || !members.some((m) => m.file === dupKeepSelection[gid])) {
      dupKeepSelection[gid] = rec.file;
    }
    const maxSim = Math.max(...members.map((m) => Number(m.dup_score || 0)));
    out.push({ id: gid, members, keeper: dupKeepSelection[gid], maxSim });
  }
  return out;
}

function sortStampsList(stamps) {
  const mode = ($("stampsSort") && $("stampsSort").value) || "name_asc";
  const cmpName = (a, b) => String(a.name || a.file || "").localeCompare(
    String(b.name || b.file || ""), undefined, { numeric: true, sensitivity: "base" }
  );
  const out = Array.isArray(stamps) ? stamps.slice() : [];
  out.sort((a, b) => {
    switch (mode) {
      case "name_desc":
        return cmpName(b, a);
      case "fill_desc":
        return (Number(b.fill || 0) - Number(a.fill || 0)) || cmpName(a, b);
      case "fill_asc":
        return (Number(a.fill || 0) - Number(b.fill || 0)) || cmpName(a, b);
      case "mtime_desc":
        return (Number(b.mtime || 0) - Number(a.mtime || 0)) || cmpName(a, b);
      case "mtime_asc":
        return (Number(a.mtime || 0) - Number(b.mtime || 0)) || cmpName(a, b);
      case "active_first":
        return (Number(!!a.disabled) - Number(!!b.disabled)) || cmpName(a, b);
      case "disabled_first":
        return (Number(!!b.disabled) - Number(!!a.disabled)) || cmpName(a, b);
      case "group": {
        const ga = Number(a.dup_group || 0) || 1e9;
        const gb = Number(b.dup_group || 0) || 1e9;
        return (ga - gb) || (Number(!!b.dup_recommended) - Number(!!a.dup_recommended)) || cmpName(a, b);
      }
      case "name_asc":
      default:
        return cmpName(a, b);
    }
  });
  return out;
}

function dupColor(gid) {
  return DUP_COLORS[(Math.max(1, Number(gid || 1)) - 1) % DUP_COLORS.length];
}

function renderStamps(stamps) {
  lastStamps = Array.isArray(stamps) ? stamps : [];
  const totalCnt = lastStamps.length;
  const disCnt = lastStamps.filter((x) => !!x.disabled).length;
  const activeCnt = Math.max(0, totalCnt - disCnt);
  const dupGroups = getDupGroups(lastStamps);
  const dupFileCnt = dupGroups.reduce((acc, g) => acc + g.members.length, 0);
  if (!dupGroups.length) dupFilterOnly = false;
  const stCountEl = $("stCount");
  stCountEl.textContent = disCnt > 0 ? `${activeCnt}/${totalCnt}` : String(totalCnt);
  stCountEl.title = disCnt > 0
    ? (lang === "en" ? `${activeCnt} active, ${disCnt} disabled` : `启用 ${activeCnt} 个，禁用 ${disCnt} 个`)
    : "";
  const bulkBar = $("stampsBulkBar");
  if (bulkBar) {
    bulkBar.style.display = totalCnt > 0 ? "flex" : "none";
    const infoEl = $("stampsBulkInfo");
    if (infoEl) {
      if (disCnt === 0) infoEl.textContent = lang === "en" ? `All ${totalCnt} active` : `全部 ${totalCnt} 个已启用`;
      else if (activeCnt === 0) infoEl.textContent = lang === "en" ? `All ${totalCnt} disabled` : `全部 ${totalCnt} 个已禁用`;
      else infoEl.textContent = lang === "en" ? `${activeCnt} active · ${disCnt} off` : `${activeCnt} 启用 · ${disCnt} 禁用`;
    }
    const btnEn = $("btnEnableAllStamps"), btnDis = $("btnDisableAllStamps");
    if (btnEn) btnEn.style.display = disCnt > 0 ? "" : "none";
    if (btnDis) btnDis.style.display = activeCnt > 0 ? "" : "none";
  }
  const dupBar = $("stampsDupBar");
  if (dupBar) {
    dupBar.style.display = dupGroups.length > 0 ? "flex" : "none";
    const dupInfo = $("stampsDupInfo");
    if (dupInfo) {
      dupInfo.textContent = lang === "en"
        ? `${dupGroups.length} dup group${dupGroups.length === 1 ? "" : "s"} (${dupFileCnt})`
        : `疑似重复 ${dupGroups.length} 组 (${dupFileCnt} 个)`;
    }
    const btnF = $("btnFilterDupStamps");
    if (btnF) btnF.classList.toggle("chip-active", dupFilterOnly);
  }
  if ($("dupModal") && $("dupModal").classList.contains("show")) {
    renderDupModal(0);
  }
  if ($("stampModal") && $("stampModal").classList.contains("show")) {
    renderStampModal();
  }
  const g = $("stampsGrid");
  g.innerHTML = "";
  if (!lastStamps.length) {
    lastVisibleStamps = [];
    g.innerHTML = `<div class="empty-mini">${t("stamps_empty")}</div>`;
    return;
  }
  const visibleStamps = dupFilterOnly
    ? lastStamps.filter((x) => Number(x.dup_group || 0) > 0)
    : lastStamps;
  lastVisibleStamps = sortStampsList(visibleStamps);
  for (const st of lastVisibleStamps) {
    const isOff = !!st.disabled;
    const gid = Number(st.dup_group || 0);
    const gColor = gid > 0 ? dupColor(gid) : "";
    const modeTxt = st.mode_key ? t("mode_" + st.mode_key) : st.mode_tag;
    const d = document.createElement("div");
    d.className = "st-item" + (isOff ? " disabled" : "");
    if (gid > 0) d.style.borderColor = isOff ? gColor : `${gColor}88`;
    const dupTip = gid > 0
      ? (lang === "en"
        ? ` | Group G${gid} (×${st.dup_count}, sim ${Math.round(Number(st.dup_score || 0) * 100)}%)`
        : ` | 疑似重复组 G${gid}（共 ${st.dup_count} 个，最高相似度 ${Math.round(Number(st.dup_score || 0) * 100)}%）`)
      : "";
    d.title = `${st.desc} | ${st.w}x${st.h} | ${(st.fill*100).toFixed(1)}%${isOff ? " | " + t("st_off_tip") : ""}${dupTip}`;
    const dupBadgeHtml = gid > 0
      ? `<button type="button" class="st-dup-badge" style="color:${gColor}" title="${t("dup_badge_tip")}">G${gid} ×${st.dup_count}</button>`
      : "";
    d.innerHTML = `
      <button class="st-toggle" title="${isOff ? t("btn_enable_stamp") : t("btn_disable_stamp")}">${isOff ? t("st_off_badge") : "⊘"}</button>
      <button class="st-del" title="${t("btn_del_stamp")}" aria-label="${t("btn_del_stamp")}">${iconSvg("trash")}</button>
      <div class="st-img-wrap">
        ${st.thumb ? `<img src="${st.thumb}" />` : ''}
        ${dupBadgeHtml}
      </div>
      <div class="st-name">${st.name}</div>
      <div class="st-sub">${modeTxt} · ${(st.fill*100).toFixed(1)}%</div>`;
    d.onclick = () => openStampModal(st.file);
    const db = d.querySelector(".st-dup-badge");
    if (db) {
      db.onclick = (e) => {
        e.stopPropagation();
        openDupModal(gid);
      };
    }
    d.querySelector(".st-toggle").onclick = (e) => {
      e.stopPropagation();
      const btn = e.currentTarget;
      if (btn.disabled) return;
      btn.disabled = true;
      const nextDis = !isOff;
      enqueueStampMutation(async () => {
        try {
          const r = await apiPost("/api/stamp/toggle", { file: st.file, disabled: nextDis });
          if (r.ok) {
            applyStampsPayload(r);
            checkDirsStatus(true);
            const suffix = r.busy ? (lang === "en" ? " · next run" : " · 下次任务生效") : "";
            toast(nextDis
              ? (lang === "en" ? `Disabled ${st.file} (file kept)${suffix}` : `已禁用 ${st.file}（保留文件，不主动比对）${suffix}`)
              : (lang === "en" ? `Enabled ${st.file}${suffix}` : `已启用 ${st.file}${suffix}`));
          } else {
            btn.disabled = false;
            toast(r.error || t("err_toggle"));
          }
        } catch (err) {
          btn.disabled = false;
          toast(err.message || t("err_toggle"));
        }
      });
    };
    d.querySelector(".st-del").onclick = (e) => {
      e.stopPropagation();
      const msg = lang === "en" ? `Delete template ${st.file}?` : `确定删除模板 ${st.file}？`;
      if (!confirm(msg)) return;
      enqueueStampMutation(async () => {
        const r = await apiPost("/api/stamp/delete", { file: st.file });
        if (r.ok) { applyStampsPayload(r); checkDirsStatus(true); toast(lang === "en" ? `Deleted ${st.file}` : `已删除 ${st.file}`); }
        else toast(r.error || t("err_delete"));
      });
    };
    g.appendChild(d);
  }
}

function compareNaturalPath(a, b) {
  const pa = String(a || "").replace(/\\/g, "/").split("/");
  const pb = String(b || "").replace(/\\/g, "/").split("/");
  const len = Math.min(pa.length, pb.length);
  for (let i = 0; i < len; i++) {
    const d = pa[i].localeCompare(pb[i], undefined, { numeric: true, sensitivity: "base" });
    if (d !== 0) return d;
  }
  return pa.length - pb.length;
}

function getFiltered() {
  const list = tab === "all" ? allResults.slice() : allResults.filter((x) => x.status === tab);
  const mode = ($("galSort") && $("galSort").value) || "order";
  if (mode === "name_asc") {
    list.sort((a, b) => compareNaturalPath(a.name || a.input_rel, b.name || b.input_rel));
  } else if (mode === "name_desc") {
    list.sort((a, b) => compareNaturalPath(b.name || b.input_rel, a.name || a.input_rel));
  }
  return list;
}

function updateTabCounts() {
  const c = { all: allResults.length, ok: 0, vlm: 0, unmatched: 0, review: 0, skipped: 0 };
  for (const x of allResults) {
    if (x.status in c) c[x.status] += 1;
  }
  $("cntAll").textContent = c.all;
  $("cntOk").textContent = c.ok;
  $("cntVlm").textContent = c.vlm;
  $("cntUm").textContent = c.unmatched;
  $("cntRv").textContent = c.review;
  $("cntSkip").textContent = c.skipped;
}

function renderGallery() {
  updateTabCounts();
  filteredResults = getFiltered();
  const grid = $("galGrid");
  grid.innerHTML = "";
  if (!filteredResults.length) {
    grid.innerHTML = `<div class="gal-empty">${t("gal_empty")}</div>`;
    return;
  }
  filteredResults.forEach((item, i) => {
    const thumbSrc = item.output_rel ? mediaUrl("output", item.output_rel, true) : mediaUrl("input", item.input_rel, true);
    const card = document.createElement("div");
    card.className = "res-card";
    const badgeTxt = localizeBadge(item);
    const infoTxt = localizeInfo(item.info);
    card.innerHTML = `
      <div class="res-thumb">
        <img loading="lazy" src="${thumbSrc}" />
        <span class="res-badge ${item.status}">${badgeTxt}</span>
      </div>
      <div class="res-meta">
        <div class="res-name" title="${item.name}">${item.name}</div>
        <div class="res-info" title="${infoTxt}">${infoTxt}</div>
      </div>`;
    card.onclick = () => openModal(i);
    grid.appendChild(card);
  });
}

let mZoom = 1.0, mPanX = 0, mPanY = 0, mPanning = false, mDidPan = false;
let mPanStartX = 0, mPanStartY = 0, mPanOriginX = 0, mPanOriginY = 0;

function resetModalView() {
  mZoom = 1.0; mPanX = 0; mPanY = 0;
  applyModalTransform();
}
function applyModalTransform() {
  const st = $("mStage");
  if (st) st.style.transform = `translate(${mPanX}px, ${mPanY}px) scale(${mZoom})`;
  const zp = $("mZoomPill");
  if (zp) {
    zp.textContent = `${Math.round(mZoom * 100)}%`;
    zp.classList.toggle("show", Math.abs(mZoom - 1.0) > 0.01);
  }
}

function openModal(idx) {
  if (idx < 0 || idx >= filteredResults.length) return;
  modalIdx = idx;
  resetModalView();
  $("modal").classList.add("show");
  renderModal();
}
function closeModal() {
  $("modal").classList.remove("show");
  modalIdx = -1;
  mPanning = false;
}
function renderModal() {
  const item = filteredResults[modalIdx];
  if (!item) return;
  $("mTitle").textContent = `[${modalIdx + 1}/${filteredResults.length}] ${item.name}`;
  const mb = $("mBadge");
  if (mb) {
    mb.textContent = localizeBadge(item);
    mb.className = `m-badge ${item.status || "skipped"}`;
  }
  $("mInfo").textContent = localizeInfo(item.info);
  const mrp = $("mReprocess");
  if (mrp) {
    mrp.disabled = !item.input_rel;
    mrp.textContent = t("btn_reprocess");
  }
  const mfv = $("mForceVlm");
  if (mfv) {
    mfv.disabled = !item.input_rel;
    mfv.textContent = t("btn_force_vlm");
  }
  const mr = $("mRestore");
  if (mr) {
    const canRestore = !!(item.input_rel && !(item.status === "unmatched" && item.label === "Restored"));
    mr.disabled = !canRestore;
    mr.textContent = (item.status === "unmatched" && item.label === "Restored") ? t("btn_restored") : t("btn_restore");
  }
  document.querySelectorAll("[data-view]").forEach((b) => b.classList.toggle("active", b.dataset.view === modalView));
  $("mPrev").disabled = modalIdx <= 0;
  $("mNext").disabled = modalIdx >= filteredResults.length - 1;

  const body = $("mBody");
  const inSrc = mediaUrl("input", item.input_rel);
  const outSrc = item.output_rel ? mediaUrl("output", item.output_rel) : inSrc;
  const dbgSrc = item.debug_rel ? mediaUrl("debug", item.debug_rel) : "";

  let inner = "";
  if (modalView === "compare" && item.output_rel) {
    inner = `
      <div class="cmp-wrap" id="cmpWrap">
        <img src="${outSrc}" id="cmpBase" />
        <div class="cmp-over" id="cmpOver" style="clip-path:inset(0 ${(1-splitPos)*100}% 0 0)">
          <img src="${inSrc}" />
        </div>
        <div class="cmp-line" id="cmpLine" style="left:${splitPos*100}%"><div class="cmp-knob">⇄</div></div>
        <span class="cmp-lbl" style="left:8px">${t("cmp_orig")}</span>
        <span class="cmp-lbl" style="right:8px">${t("cmp_out")}</span>
      </div>`;
  } else if (modalView === "input") {
    inner = `<img src="${inSrc}" />`;
  } else if (modalView === "debug") {
    inner = dbgSrc ? `<img src="${dbgSrc}" />` : `<div style="color:var(--muted)">${t("no_dbg")}</div>`;
  } else {
    inner = `<img src="${outSrc}" />`;
  }

  body.innerHTML = `<div class="m-stage" id="mStage">${inner}</div><div class="m-zoom-pill" id="mZoomPill">100%</div>`;
  const stage = $("mStage");
  applyModalTransform();

  // Click empty backdrop to close preview (avoid closing after drag-panning)
  body.onclick = (e) => {
    if (mDidPan) { mDidPan = false; return; }
    if (e.target === body) closeModal();
  };

  // Double-click to reset zoom
  stage.ondblclick = (e) => {
    e.stopPropagation();
    resetModalView();
  };

  // Smooth mouse-wheel zoom around cursor (0.5x - 8x)
  body.onwheel = (e) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.15 : (1 / 1.15);
    const nextZoom = Math.max(0.5, Math.min(8.0, mZoom * factor));
    const rect = body.getBoundingClientRect();
    const ox = e.clientX - (rect.left + rect.width / 2);
    const oy = e.clientY - (rect.top + rect.height / 2);
    const ratio = nextZoom / mZoom;
    mPanX = ox - (ox - mPanX) * ratio;
    mPanY = oy - (oy - mPanY) * ratio;
    mZoom = nextZoom;
    if (Math.abs(mZoom - 1.0) < 0.04) { mZoom = 1.0; mPanX = 0; mPanY = 0; }
    applyModalTransform();
  };

  // Left-drag to pan
  stage.onmousedown = (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    mPanning = true;
    mDidPan = false;
    mPanStartX = e.clientX;
    mPanStartY = e.clientY;
    mPanOriginX = mPanX;
    mPanOriginY = mPanY;
    stage.classList.add("dragging");
    const cw = $("cmpWrap");
    if (cw) cw.classList.add("dragging");
  };
  window.onmousemove = (e) => {
    if (mPanning) {
      const dx = e.clientX - mPanStartX;
      const dy = e.clientY - mPanStartY;
      if (Math.hypot(dx, dy) > 3) mDidPan = true;
      mPanX = mPanOriginX + dx;
      mPanY = mPanOriginY + dy;
      applyModalTransform();
      return;
    }
  };
  window.onmouseup = () => {
    if (!mPanning) return;
    mPanning = false;
    stage.classList.remove("dragging");
    const cw = $("cmpWrap");
    if (cw) cw.classList.remove("dragging");
  };

  // Split compare: divider tracks cursor movement directly (no drag needed)
  const wrap = $("cmpWrap");
  if (wrap) {
    const setPos = (clientX) => {
      const r = wrap.getBoundingClientRect();
      if (r.width <= 0) return;
      splitPos = Math.max(0.01, Math.min(0.99, (clientX - r.left) / r.width));
      const ov = $("cmpOver"), ln = $("cmpLine");
      if (ov) ov.style.clipPath = `inset(0 ${(1 - splitPos) * 100}% 0 0)`;
      if (ln) ln.style.left = `${splitPos * 100}%`;
    };
    wrap.addEventListener("mousemove", (e) => {
      if (!mPanning) setPos(e.clientX);
    });
  }
}

function populateDeviceOptions(rt, force = false) {
  const sel = $("cfgLamaDevice");
  if (!sel || !rt) return;
  const gpus = Array.isArray(rt.cuda_devices) ? rt.cuda_devices : [];
  const sig = JSON.stringify([lang, gpus.map((g) => `${g.device}:${g.name}:${g.vram_gb}`), !!rt.mps]);
  if (!force && sig === lastDevSig) return;
  lastDevSig = sig;
  let cur = sel.value || rt.selected || "auto";
  if (cur === "cuda") cur = "cuda:0";
  sel.innerHTML = "";
  const addOpt = (val, txt) => {
    const o = document.createElement("option");
    o.value = val;
    o.textContent = txt;
    sel.appendChild(o);
  };
  addOpt("auto", t("opt_dev_auto"));
  for (const g of gpus) {
    addOpt(g.device, `${g.device} (${g.name} · ${g.vram_gb}GB)`);
  }
  if (rt.mps) addOpt("mps", "mps (Apple Metal)");
  addOpt("cpu", t("opt_dev_cpu"));
  if ([...sel.options].some((o) => o.value === cur)) {
    sel.value = cur;
  } else if (cur && cur.startsWith("cuda:")) {
    addOpt(cur, `${cur} (${lang === "en" ? "unavailable" : "当前不可用"})`);
    sel.value = cur;
  } else {
    sel.value = "auto";
  }
}

function renderRuntime(rt, forceOpts = false) {
  if (rt) lastRuntime = rt;
  const el = $("lamaDevHint");
  if (!el || !lastRuntime) return;
  const r = lastRuntime;
  populateDeviceOptions(r, forceOpts);
  const gpus = Array.isArray(r.cuda_devices) ? r.cuda_devices : [];
  const loadedDev = r.lama_loaded && r.lama_device ? (r.lama_device === "cuda" ? "cuda:0" : r.lama_device) : "";
  const targetSel = ($("cfgLamaDevice") && $("cfgLamaDevice").value) || r.selected || "auto";
  const matchDev = loadedDev || (targetSel === "cuda" ? "cuda:0" : (targetSel === "auto" ? (r.default || "cpu") : targetSel));
  const gpuObj = gpus.find((g) => g.device === matchDev) || gpus[0];
  const parts = [];
  if (gpus.length > 1) {
    parts.push(lang === "en" ? `${gpus.length} GPUs` : `检测到 ${gpus.length} 张显卡`);
  } else if (gpuObj) {
    parts.push(`${gpuObj.name} (${gpuObj.vram_gb}GB)`);
  } else if (r.mps) {
    parts.push("Apple MPS");
  } else {
    parts.push("CPU");
  }
  if (r.lama_loaded && r.lama_device) {
    parts.push((lang === "en" ? "loaded: " : "已加载: ") + r.lama_device);
  } else {
    parts.push(lang === "en" ? "idle" : "未加载");
  }
  el.textContent = parts.join(" · ");
}

function applyStatus(s) {
  lastStatus = s;
  if (s.runtime) renderRuntime(s.runtime);
  const busy = !!(s.running || s.discover_running);
  $("stDone").textContent = `${s.done} / ${s.total}`;
  $("stOk").textContent = s.success;
  $("stVlm").textContent = s.vlm_fallback;
  $("stUm").textContent = s.unmatched;
  $("stRv").textContent = s.review;
  $("stTime").textContent = s.running
    ? `${fmtSec(s.elapsed)} / ${s.eta !== null && s.eta !== undefined ? fmtSec(s.eta) : "--"}`
    : fmtSec(s.elapsed);

  const pct = s.total > 0 ? Math.round((s.done / s.total) * 100) : 0;
  $("progPct").textContent = s.discover_running ? "VLM" : `${pct}%`;
  $("progBar").style.width = `${s.discover_running ? 100 : pct}%`;
  $("progBar").classList.toggle("active", busy);
  $("progFile").textContent = busy ? `${t("prog_cur")}${s.current_file}` : (s.total > 0 ? t("prog_done") : t("prog_wait"));

  const dot = $("stateDot");
  dot.className = "dot" + (s.discover_running ? " disc" : (s.running ? " run" : ""));
  $("runStateText").textContent = s.discover_running ? t("state_disc") : (s.running ? t("state_run") : t("state_idle"));
  const runBtn = $("btnRunToggle");
  if (runBtn) {
    runBtn.dataset.busy = busy ? "1" : "0";
    runBtn.classList.toggle("danger", busy);
    runBtn.classList.toggle("primary", !busy);
    runBtn.textContent = busy ? t("btn_stop") : t("btn_start");
    runBtn.setAttribute("data-tip", busy ? t("tip_run_stop") : t("tip_run_start"));
  }
  $("btnDiscoverStart").disabled = busy;

  const pills = $("tplPills");
  pills.innerHTML = "";
  for (const [k, v] of Object.entries(s.matched_stats || {})) {
    const sp = document.createElement("span");
    sp.className = "pill";
    sp.textContent = `${k}: ${v}`;
    pills.appendChild(sp);
  }
  if (s.skipped > 0) {
    const sp = document.createElement("span");
    sp.className = "pill";
    sp.textContent = `${t("skip_lbl")}: ${s.skipped}`;
    pills.appendChild(sp);
  }

  if (s.logs && s.logs.length !== lastLogCount) {
    lastLogCount = s.logs.length;
    const lb = $("logBox");
    const nearBottom = lb.scrollHeight - lb.scrollTop - lb.clientHeight < 60;
    lb.textContent = s.logs.join("\n") || t("log_ready");
    if (nearBottom) lb.scrollTop = lb.scrollHeight;
  } else if (!s.logs || s.logs.length === 0) {
    $("logBox").textContent = t(busy ? "log_starting" : "log_ready");
  }

  if (s.results && s.results.length !== lastResCount) {
    allResults = s.results;
    lastResCount = s.results.length;
    renderGallery();
  }
  if (busy && $("fixView").classList.contains("show")) {
    triggerFixSync(false);
  }

  if (typeof s.stamps_updated_seq === "number" && s.stamps_updated_seq > lastStampsSeq) {
    lastStampsSeq = s.stamps_updated_seq;
    fetch("/api/stamps").then((r) => r.json()).then((d) => { if (d.ok && applyStampsPayload(d)) checkDirsStatus(true); }).catch(() => {});
  }

  if (typeof s.discover_done_seq === "number" && s.discover_done_seq > lastDiscoverSeq) {
    const isBoot = lastDiscoverSeq === 0 && !pollTimer;
    lastDiscoverSeq = s.discover_done_seq;
    if (!isBoot) {
      fetch("/api/stamps").then((r) => r.json()).then((d) => { if (d.ok && applyStampsPayload(d)) checkDirsStatus(true); }).catch(() => {});
      const sm = s.discover_summary || {};
      if (sm.ok) {
        const nNew = (sm.saved || []).length;
        const nDup = (sm.skipped_dup || []).length;
        toast(lang === "en" ? `Discovery done: +${nNew} new, ${nDup} duplicates skipped` : `自动发现完成：新增 ${nNew} 个模板，跳过重复 ${nDup} 个`, 3600);
      } else {
        toast(lang === "en" ? `Discovery failed: ${sm.error || "see logs"}` : `自动发现失败：${sm.error || "请查看日志"}`, 3600);
      }
    }
  }
}

async function poll() {
  try {
    const s = await (await fetch("/api/status")).json();
    applyStatus(s);
    if (!s.running && !s.discover_running && pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
      checkDirsStatus(true);
      if (lastDiscoverSeq === s.discover_done_seq && s.total > 0 && s.done >= s.total) {
        toast(lang === "en" ? "Batch completed" : "批处理已结束");
      }
    }
  } catch {}
}

// Wire UI
$("btnLang").onclick = () => {
  lang = lang === "en" ? "zh" : "en";
  localStorage.setItem("wm_lang", lang);
  savePrefs(true);
  applyLang();
};
PERSIST_IDS.forEach((id) => {
  const el = $(id);
  if (!el) return;
  el.addEventListener("change", () => savePrefs(true));
  if (el.tagName === "INPUT" || el.tagName === "TEXTAREA") {
    el.addEventListener("input", () => savePrefs(false));
  }
});
DIR_FIELDS.forEach((f) => {
  const el = $(f.inputId);
  if (!el) return;
  el.addEventListener("input", () => checkDirsStatus(false));
  el.addEventListener("change", () => {
    const busy = !!(lastStatus && (lastStatus.running || lastStatus.discover_running));
    if (busy) checkDirsStatus(true, true);
    else doRefresh("", true);
  });
});
document.querySelectorAll(".dir-browse-btn").forEach((btn) => {
  btn.onclick = async () => {
    const key = btn.dataset.pickKey;
    const meta = DIR_FIELDS.find((x) => x.key === key);
    if (!meta) return;
    const allBtns = [...document.querySelectorAll(".dir-browse-btn")];
    allBtns.forEach((b) => { b.disabled = true; });
    btn.classList.add("is-busy");
    btn.setAttribute("aria-busy", "true");
    btn.title = t("btn_browsing");
    btn.setAttribute("aria-label", t("btn_browsing"));
    btn.removeAttribute("data-tip");
    try {
      const r = await apiPost("/api/dirs/pick", { key, current: $(meta.inputId).value });
      if (!r.ok) {
        toast(r.error || (lang === "en" ? "Failed to open folder dialog" : "打开文件夹弹窗失败"), 3600);
        return;
      }
      if (!r.cancelled && r.path) {
        $(meta.inputId).value = r.path;
        savePrefs(true);
        const busy = !!(lastStatus && (lastStatus.running || lastStatus.discover_running));
        if (busy) await checkDirsStatus(true, true);
        else await doRefresh("", true);
      }
    } catch (e) {
      toast(e.message, 3600);
    } finally {
      btn.classList.remove("is-busy");
      btn.removeAttribute("aria-busy");
      allBtns.forEach((b) => {
        b.disabled = false;
        b.title = t("btn_browse_tip");
        b.setAttribute("aria-label", t("btn_browse_tip"));
        b.removeAttribute("data-tip");
      });
    }
  };
});
document.querySelectorAll(".tab").forEach((b) => {
  b.onclick = () => {
    tab = b.dataset.tab;
    document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === b));
    renderGallery();
  };
});
document.querySelectorAll("[data-view]").forEach((b) => {
  b.onclick = () => { modalView = b.dataset.view; renderModal(); };
});
$("mPrev").onclick = (e) => { e.stopPropagation(); if (modalIdx > 0) openModal(modalIdx - 1); };
$("mNext").onclick = (e) => { e.stopPropagation(); if (modalIdx + 1 < filteredResults.length) openModal(modalIdx + 1); };
window.addEventListener("keydown", (e) => {
  if ($("dupModal") && $("dupModal").classList.contains("show")) {
    if (e.key === "Escape") closeDupModal();
    return;
  }
  if ($("stampModal") && $("stampModal").classList.contains("show")) {
    if (e.key === "Escape") closeStampModal();
    if (e.key === "ArrowLeft") navStampModal(-1);
    if (e.key === "ArrowRight") navStampModal(1);
    return;
  }
  if (!$("modal").classList.contains("show")) return;
  if (e.key === "Escape") closeModal();
  if (e.key === "ArrowLeft" && modalIdx > 0) openModal(modalIdx - 1);
  if (e.key === "ArrowRight" && modalIdx + 1 < filteredResults.length) openModal(modalIdx + 1);
});

$("stampUpload").onchange = async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  const rd = new FileReader();
  rd.onload = () => {
    enqueueStampMutation(async () => {
      const r = await apiPost("/api/stamp/upload", { file: f.name, data_b64: rd.result });
      if (r.ok) { applyStampsPayload(r); checkDirsStatus(true); toast(lang === "en" ? `Uploaded ${f.name}` : `已上传模板 ${f.name}`); }
      else toast(r.error || t("err_upload"));
    });
  };
  rd.readAsDataURL(f);
  e.target.value = "";
};

$("btnToggleDiscover").onclick = () => $("discoverDrawer").classList.toggle("show");

async function toggleAllStamps(disabled) {
  const btnEn = $("btnEnableAllStamps"), btnDis = $("btnDisableAllStamps");
  if (btnEn) btnEn.disabled = true;
  if (btnDis) btnDis.disabled = true;
  return enqueueStampMutation(async () => {
    try {
      const r = await apiPost("/api/stamp/toggle_all", { disabled: !!disabled });
      if (!r.ok) return toast(r.error || t("err_toggle"));
      applyStampsPayload(r);
      checkDirsStatus(true);
      const suffix = r.busy ? (lang === "en" ? " · next run" : " · 下次任务生效") : "";
      toast(disabled
        ? (lang === "en" ? `Disabled all ${r.count} template(s) (files kept)${suffix}` : `已全部禁用 ${r.count} 个模板（保留文件）${suffix}`)
        : (lang === "en" ? `Enabled all ${r.count} template(s)${suffix}` : `已全部启用 ${r.count} 个模板${suffix}`));
    } catch (e) {
      toast(e.message);
    } finally {
      if (btnEn) btnEn.disabled = false;
      if (btnDis) btnDis.disabled = false;
    }
  });
}
if ($("btnEnableAllStamps")) $("btnEnableAllStamps").onclick = () => toggleAllStamps(false);
if ($("btnDisableAllStamps")) $("btnDisableAllStamps").onclick = () => toggleAllStamps(true);
if ($("stampsSort")) $("stampsSort").addEventListener("change", () => renderStamps(lastStamps));
if ($("galSort")) $("galSort").addEventListener("change", () => renderGallery());
if ($("btnFilterDupStamps")) {
  $("btnFilterDupStamps").onclick = () => {
    dupFilterOnly = !dupFilterOnly;
    renderStamps(lastStamps);
  };
}

function openDupModal(focusGid = 0) {
  $("dupModal").classList.add("show");
  renderDupModal(focusGid);
}
function closeDupModal() {
  $("dupModal").classList.remove("show");
}
function renderDupModal(focusGid = 0) {
  const groups = getDupGroups(lastStamps);
  const body = $("dupModalBody");
  const totalFiles = groups.reduce((acc, g) => acc + g.members.length, 0);
  const extras = Math.max(0, totalFiles - groups.length);
  $("dupModalSummary").textContent = lang === "en"
    ? `${groups.length} group(s) · ${extras} extra`
    : `${groups.length} 组 · ${extras} 个重复项`;
  $("btnDupDisableAll").disabled = !groups.length;
  $("btnDupDeleteAll").disabled = !groups.length;
  body.innerHTML = "";
  if (!groups.length) {
    body.innerHTML = `<div class="empty-mini" style="padding:28px">${t("dup_empty")}</div>`;
    return;
  }
  let focusEl = null;
  for (const grp of groups) {
    const gc = dupColor(grp.id);
    const card = document.createElement("div");
    card.className = "dup-group-card" + (focusGid === grp.id ? " focus" : "");
    card.style.borderLeft = `3px solid ${gc}`;
    const head = document.createElement("div");
    head.className = "dup-group-head";
    head.innerHTML = `
      <b style="color:${gc}">G${grp.id}</b>
      <span class="pill">${grp.members.length} ${lang === "en" ? "stamps" : "个模板"}</span>
      <span class="pill">${lang === "en" ? "max sim" : "最高相似"} ${Math.round(grp.maxSim * 100)}%</span>
      <div class="spacer"></div>
      <button type="button" class="btn sm btn-grp-dis">${t("btn_dup_disable_grp")}</button>
      <button type="button" class="btn sm danger btn-grp-del">${t("btn_dup_delete_grp")}</button>`;
    head.querySelector(".btn-grp-dis").onclick = () => runDupAction("disable", [grp.id]);
    head.querySelector(".btn-grp-del").onclick = () => runDupAction("delete", [grp.id]);
    card.appendChild(head);

    const grid = document.createElement("div");
    grid.className = "dup-members-grid";
    for (const m of grp.members) {
      const isKeep = dupKeepSelection[grp.id] === m.file;
      const el = document.createElement("label");
      el.className = "dup-member" + (isKeep ? " keep" : "");
      el.innerHTML = `
        ${m.thumb ? `<img src="${m.thumb}" />` : '<div style="height:64px"></div>'}
        <div class="dup-member-row">
          <input type="radio" name="dup_keep_${grp.id}" value="${m.file}" ${isKeep ? "checked" : ""} />
          <span title="${m.file}">${m.name}</span>
          ${m.dup_recommended ? `<span class="dup-tag">${t("dup_keep_badge")}</span>` : ""}
          ${m.disabled ? `<span class="dup-tag off">${t("st_off_badge")}</span>` : ""}
        </div>
        <div class="dup-member-sub">${m.w}×${m.h} · ${(Number(m.fill || 0) * 100).toFixed(1)}% · ${lang === "en" ? "sim" : "相似"} ${Math.round(Number(m.dup_score || 0) * 100)}%</div>`;
      el.querySelector("input").onchange = () => {
        dupKeepSelection[grp.id] = m.file;
        renderDupModal(0);
      };
      grid.appendChild(el);
    }
    card.appendChild(grid);
    body.appendChild(card);
    if (focusGid === grp.id) focusEl = card;
  }
  if (focusEl) focusEl.scrollIntoView({ block: "nearest", behavior: "smooth" });
}

async function runDupAction(action, groupIds = null) {
  const groups = getDupGroups(lastStamps);
  const targetGroups = groupIds ? groups.filter((g) => groupIds.includes(g.id)) : groups;
  if (!targetGroups.length) return;
  const extraCnt = targetGroups.reduce((acc, g) => acc + Math.max(0, g.members.length - 1), 0);
  if (action === "delete") {
    const msg = lang === "en"
      ? `Delete ${extraCnt} duplicate template file(s) across ${targetGroups.length} group(s)?\n\nThe selected keeper in each group will be kept.`
      : `确定删除 ${targetGroups.length} 组中的 ${extraCnt} 个重复模板文件吗？\n\n每组选中的保留项不会被删除。`;
    if (!confirm(msg)) return;
  }
  const keepFiles = {};
  for (const g of targetGroups) {
    if (dupKeepSelection[g.id]) keepFiles[String(g.id)] = dupKeepSelection[g.id];
  }
  return enqueueStampMutation(async () => {
    try {
      const r = await apiPost("/api/stamp/dedup", {
        action,
        group_ids: groupIds,
        keep_files: keepFiles,
      });
      if (!r.ok) { toast(r.error || t("err_dedup")); return; }
      applyStampsPayload(r);
      checkDirsStatus(true);
      const suffix = r.busy ? (lang === "en" ? " · next run" : " · 下次任务生效") : "";
      const nAff = (r.affected || []).length;
      toast(action === "delete"
        ? (lang === "en" ? `Deleted ${nAff} duplicate(s), kept ${r.groups_processed}` : `已删除 ${nAff} 个重复模板，保留 ${r.groups_processed} 个`)
        : (lang === "en" ? `Disabled ${nAff} duplicate(s) (files kept)${suffix}` : `已禁用 ${nAff} 个重复模板（文件保留）${suffix}`));
      if (!getDupGroups(lastStamps).length) closeDupModal();
    } catch (e) {
      toast(e.message);
    }
  });
}

if ($("btnOpenDupModal")) $("btnOpenDupModal").onclick = () => openDupModal(0);
if ($("btnDupClose")) $("btnDupClose").onclick = closeDupModal;
if ($("dupModal")) $("dupModal").onclick = (e) => { if (e.target === $("dupModal")) closeDupModal(); };
if ($("btnDupDisableAll")) $("btnDupDisableAll").onclick = () => runDupAction("disable", null);
if ($("btnDupDeleteAll")) $("btnDupDeleteAll").onclick = () => runDupAction("delete", null);

function applyStampModalBg(bg) {
  stampModalBg = (bg === "dark" || bg === "light") ? bg : "checker";
  localStorage.setItem("wm_stamp_bg", stampModalBg);
  const stage = $("smStage");
  if (stage) stage.className = `st-prev-stage bg-${stampModalBg}`;
  document.querySelectorAll("[data-stbg]").forEach((b) => {
    b.classList.toggle("active", b.dataset.stbg === stampModalBg);
  });
}
function openStampModal(file) {
  if (!file) return;
  stampModalFile = file;
  $("stampModal").classList.add("show");
  applyStampModalBg(stampModalBg);
  renderStampModal();
}
function closeStampModal() {
  $("stampModal").classList.remove("show");
  stampModalFile = "";
}
function navStampModal(delta) {
  const list = lastVisibleStamps.length ? lastVisibleStamps : sortStampsList(lastStamps);
  if (!list.length) return;
  const idx = list.findIndex((x) => x.file === stampModalFile);
  if (idx < 0) return;
  const next = idx + delta;
  if (next < 0 || next >= list.length) return;
  stampModalFile = list[next].file;
  renderStampModal();
}
function renderStampModal() {
  const list = lastVisibleStamps.length ? lastVisibleStamps : sortStampsList(lastStamps);
  const idx = list.findIndex((x) => x.file === stampModalFile);
  const st = idx >= 0 ? list[idx] : lastStamps.find((x) => x.file === stampModalFile);
  if (!st) { closeStampModal(); return; }
  const isOff = !!st.disabled;
  const modeTxt = st.mode_key ? t("mode_" + st.mode_key) : st.mode_tag;
  $("smTitle").textContent = idx >= 0 ? `[${idx + 1}/${list.length}] ${st.name}` : st.name;
  const badge = $("smBadge");
  badge.textContent = isOff ? t("st_off_badge") : t("st_active_badge");
  badge.className = "m-badge " + (isOff ? "skipped" : "ok");
  $("smInfo").textContent = `${st.file} · ${st.w}×${st.h} · ${(Number(st.fill || 0) * 100).toFixed(1)}% · ${modeTxt}`;
  const dp = $("smDupPill");
  const gid = Number(st.dup_group || 0);
  if (gid > 0) {
    dp.style.display = "";
    dp.style.color = dupColor(gid);
    dp.style.borderColor = dupColor(gid);
    dp.textContent = `G${gid} ×${st.dup_count} (${Math.round(Number(st.dup_score || 0) * 100)}%)`;
    dp.onclick = () => openDupModal(gid);
  } else {
    dp.style.display = "none";
  }
  const tog = $("smToggle");
  tog.textContent = isOff ? t("st_btn_enable") : t("st_btn_disable");
  tog.disabled = false;
  tog.onclick = () => {
    tog.disabled = true;
    const nextDis = !isOff;
    enqueueStampMutation(async () => {
      try {
        const r = await apiPost("/api/stamp/toggle", { file: st.file, disabled: nextDis });
        if (r.ok) {
          applyStampsPayload(r);
          checkDirsStatus(true);
          toast(nextDis
            ? (lang === "en" ? `Disabled ${st.file} (file kept)` : `已禁用 ${st.file}（保留文件）`)
            : (lang === "en" ? `Enabled ${st.file}` : `已启用 ${st.file}`));
        } else {
          tog.disabled = false;
          toast(r.error || t("err_toggle"));
        }
      } catch (e) {
        tog.disabled = false;
        toast(e.message);
      }
    });
  };
  $("smDelete").onclick = () => {
    const msg = lang === "en" ? `Delete template ${st.file}?` : `确定删除模板 ${st.file}？`;
    if (!confirm(msg)) return;
    enqueueStampMutation(async () => {
      const r = await apiPost("/api/stamp/delete", { file: st.file });
      if (!r.ok) { toast(r.error || t("err_delete")); return; }
      const nextList = sortStampsList(r.stamps || []);
      const nextItem = nextList[Math.min(Math.max(0, idx), Math.max(0, nextList.length - 1))];
      stampModalFile = nextItem ? nextItem.file : "";
      applyStampsPayload(r);
      checkDirsStatus(true);
      toast(lang === "en" ? `Deleted ${st.file}` : `已删除 ${st.file}`);
      if (!stampModalFile) closeStampModal();
    });
  };
  $("smPrev").disabled = idx <= 0;
  $("smNext").disabled = idx < 0 || idx >= list.length - 1;
  const img = $("smImg");
  img.style.width = "";
  img.style.height = "";
  img.onload = () => {
    const nw = img.naturalWidth || 0;
    const nh = img.naturalHeight || 0;
    if (nw > 0 && nh > 0 && Math.max(nw, nh) < 420) {
      const sc = Math.min(3.2, 460 / Math.max(nw, nh));
      img.style.width = `${Math.round(nw * sc)}px`;
      img.style.height = "auto";
    }
  };
  img.src = mediaUrl("stamps", st.file, false);
}
document.querySelectorAll("[data-stbg]").forEach((b) => {
  b.onclick = () => applyStampModalBg(b.dataset.stbg);
});
if ($("smPrev")) $("smPrev").onclick = (e) => { e.stopPropagation(); navStampModal(-1); };
if ($("smNext")) $("smNext").onclick = (e) => { e.stopPropagation(); navStampModal(1); };
if ($("smClose")) $("smClose").onclick = closeStampModal;
if ($("stampModal")) $("stampModal").onclick = (e) => {
  if (e.target === $("stampModal") || e.target === $("smBody")) closeStampModal();
};

$("btnDiscoverStart").onclick = async () => {
  const vo = getVlmOpts();
  const cfg = {
    input_dir: $("dirInput").value,
    output_dir: $("dirOutput").value,
    debug_dir: $("dirDebug").value,
    stamps_dir: $("dirStamps").value,
    vlm_url: $("cfgVlmUrl").value,
    vlm_model: $("cfgVlmModel").value,
    vlm_timeout: parseFloat($("cfgVlmTimeout").value) || 60,
    vlm_concurrency: Math.max(1, Math.min(32, parseInt($("cfgVlmConcurrency").value, 10) || 1)),
    vlm_max_tokens: vo.max_tokens,
    vlm_temperature: vo.temperature,
    vlm_think_mode: vo.think_mode,
    vlm_think_budget: isNaN(vo.think_budget) ? -1 : vo.think_budget,
    vlm_extra_json: vo.extra_json,
    vlm_img_format: vo.img_format,
    vlm_img_quality: vo.img_quality,
    sample: parseInt($("discSample").value, 10) || 0,
    min_images: parseInt($("discMinImgs").value, 10) || 2,
    use_unmatched: $("discUnmatched").checked,
    save_crops: $("discSaveCrops").checked,
    scan_center: $("discCenter").checked,
  };
  lastLogCount = 0;
  const r = await apiPost("/api/stamp/discover", cfg);
  if (!r.ok) return toast(r.error || t("err_start"));
  toast(lang === "en" ? "VLM auto-discovery started..." : "已启动 VLM 自动发现模板...");
  poll();
  if (!pollTimer) pollTimer = setInterval(poll, 700);
};

$("btnTestVlm").onclick = async () => {
  $("btnTestVlm").disabled = true;
  toast(lang === "en" ? "Pinging VLM..." : "正在探测 VLM...");
  const r = await apiPost("/api/vlm/probe", {
    url: $("cfgVlmUrl").value,
    model: $("cfgVlmModel").value,
    vlm_opts: getVlmOpts(),
  });
  $("btnTestVlm").disabled = false;
  if (r.ok) toast(lang === "en" ? `VLM OK (${r.ms}ms): ${r.reply}` : `VLM 连接成功 (${r.ms}ms): ${r.reply}`);
  else toast((lang === "en" ? "VLM error: " : "VLM 连接失败: ") + r.error, 3800);
};

function collectBatchCfg() {
  const vo = getVlmOpts();
  return {
    input_dir: $("dirInput").value,
    output_dir: $("dirOutput").value,
    debug_dir: $("dirDebug").value,
    stamps_dir: $("dirStamps").value,
    mode: $("cfgMode").value,
    cleanup: $("cfgCleanup").value,
    lama_device: $("cfgLamaDevice").value || "auto",
    min_scale: parseFloat($("cfgMinS").value),
    max_scale: parseFloat($("cfgMaxS").value),
    stamp_angle_search: parseFloat($("cfgAng").value),
    thresh: parseFloat($("cfgThr").value),
    edge_thresh: parseFloat($("cfgEdgeThr").value),
    dilate: parseInt($("cfgDilate").value, 10),
    mask_thr: parseFloat($("cfgMaskThr").value),
    close_k: parseInt($("cfgCloseK").value, 10),
    overwrite: $("cfgOverwrite").checked,
    copy_unmatched: $("cfgCopyUM").checked,
    debug: $("cfgDebug").checked,
    multi_stamp: $("cfgMulti").checked,
    texts: $("cfgTexts").value,
    use_vlm: $("cfgUseVlm").checked,
    force_vlm: $("cfgForceVlm").checked,
    vlm_verify: $("cfgVlmVerify").checked,
    vlm_save_stamps: $("cfgVlmSaveStamps").checked,
    vlm_url: $("cfgVlmUrl").value,
    vlm_model: $("cfgVlmModel").value,
    vlm_pad: parseInt($("cfgVlmPad").value, 10),
    vlm_max_side: (() => { const n = parseInt($("cfgVlmMaxSide").value, 10); return Number.isFinite(n) && n >= 0 ? n : 1600; })(),
    vlm_timeout: parseFloat($("cfgVlmTimeout").value) || 60,
    vlm_concurrency: Math.max(1, Math.min(32, parseInt($("cfgVlmConcurrency").value, 10) || 1)),
    vlm_max_tokens: vo.max_tokens,
    vlm_temperature: vo.temperature,
    vlm_think_mode: vo.think_mode,
    vlm_think_budget: isNaN(vo.think_budget) ? -1 : vo.think_budget,
    vlm_extra_json: vo.extra_json,
    vlm_img_format: vo.img_format,
    vlm_img_quality: vo.img_quality,
  };
}

$("btnRunToggle").onclick = async () => {
  const isBusy = $("btnRunToggle").dataset.busy === "1";
  if (isBusy) {
    await apiPost("/api/stop");
    toast(lang === "en" ? "Stopping..." : "正在停止...");
    return;
  }
  const cfg = collectBatchCfg();
  savePrefs();
  lastLogCount = 0; lastResCount = 0; allResults = []; renderGallery();
  $("logBox").textContent = t("log_starting");
  $("progFile").textContent = t("prog_init");
  const r = await apiPost("/api/start", cfg);
  if (!r.ok) return toast(r.error || t("err_start"));
  toast(lang === "en" ? "Batch started" : "批处理已启动");
  poll();
  pollTimer = setInterval(poll, 700);
};
if ($("mClose")) $("mClose").onclick = closeModal;
if ($("btnFormatExtra")) {
  $("btnFormatExtra").onclick = () => {
    const el = $("cfgVlmExtra");
    const raw = (el.value || "").trim();
    if (!raw) return toast(lang === "en" ? "Nothing to format" : "当前为空");
    try {
      const obj = JSON.parse(raw);
      el.value = JSON.stringify(obj, null, 2);
      savePrefs(true);
      toast(lang === "en" ? "JSON formatted" : "已格式化");
    } catch (e) {
      toast((lang === "en" ? "Invalid JSON: " : "JSON 格式有误：") + e.message, 3200);
    }
  };
}
if ($("btnCopyLog")) {
  $("btnCopyLog").onclick = async () => {
    const txt = $("logBox").textContent || "";
    try {
      await navigator.clipboard.writeText(txt);
      toast(lang === "en" ? "Log copied" : "已复制日志");
    } catch {
      toast(lang === "en" ? "Copy failed" : "复制失败");
    }
  };
}

$("btnRefresh").onclick = () => doRefresh();
document.querySelectorAll(".nav-tab").forEach((b) => {
  b.onclick = () => switchMainTab(b.dataset.mainTab);
});
async function runModalReprocess(forceVlm = false) {
  const item = filteredResults[modalIdx];
  if (!item || !item.input_rel) return;
  const mrp = $("mReprocess");
  const mfv = $("mForceVlm");
  const mr = $("mRestore");
  const prevDiscover = !!(lastStatus && lastStatus.discover_running);
  if (prevDiscover) {
    toast(lang === "en" ? "Template discovery is running; please wait" : "模板自动发现运行中，请稍候再试", 3200);
    return;
  }
  const prevBatchRunning = !!(lastStatus && lastStatus.running);
  const activeBtn = forceVlm ? mfv : mrp;
  if (mrp) mrp.disabled = true;
  if (mfv) mfv.disabled = true;
  if (mr) mr.disabled = true;
  if (activeBtn) activeBtn.textContent = prevBatchRunning
    ? (lang === "en" ? "Priority..." : "插队中...")
    : t("btn_reprocessing");
  if (prevBatchRunning) {
    toast(lang === "en" ? `Priority-queued: ${item.name}` : `已插队重跑：${item.name}`, 2400);
  }
  try {
    const extra = forceVlm
      ? { input_rel: item.input_rel, output_rel: item.output_rel || "", force_vlm: true, use_vlm: true }
      : { input_rel: item.input_rel, output_rel: item.output_rel || "" };
    const payload = Object.assign(collectBatchCfg(), extra);
    const r = await apiPost("/api/reprocess", payload);
    if (!r.ok) {
      toast((lang === "en" ? "Reprocess failed: " : "重新去水印失败：") + (r.error || "error"), 3800);
      return;
    }
    mediaRev = r.media_rev || (mediaRev + 1);
    if (r.status) {
      allResults = r.status.results || allResults;
      lastResCount = allResults.length;
      applyStatus(r.status);
    } else if (r.item) {
      const gi = allResults.findIndex((x) => x.input_rel === item.input_rel);
      if (gi >= 0) allResults[gi] = r.item;
    }
    if (r.stamps_updated) {
      fetch("/api/stamps").then((res) => res.json()).then((d) => { if (d.ok && applyStampsPayload(d)) checkDirsStatus(true); }).catch(() => {});
    }
    renderGallery();
    triggerFixSync(true);
    if (r.warn_zero_mask) {
      toast(lang === "en"
        ? `Reprocessed ${item.name} · warning: mask 0px (nothing erased — check template or mask thresh)`
        : `已重新处理 ${item.name} · 警告：掩膜 0px（未擦除任何像素，请检查模板或掩膜阈值）`, 4800);
    } else {
      const lbl = r.item ? localizeBadge(r.item) : "";
      const tag = forceVlm ? "VLM " : "";
      const pfxEn = r.priority_jump ? "Priority reprocessed" : "Reprocessed";
      const pfxZh = r.priority_jump ? "已插队" : "已";
      toast(lang === "en"
        ? `${pfxEn} (${tag.trim() || "auto"}): ${item.name}${lbl ? " · " + lbl : ""} (${r.elapsed}s)`
        : `${pfxZh}${forceVlm ? "强制 VLM " : ""}重新去水印：${item.name}${lbl ? " · " + lbl : ""} (${r.elapsed}s)`, 3200);
    }
    if (filteredResults.length === 0) {
      closeModal();
    } else {
      const nextIdx = filteredResults.findIndex((x) => x.input_rel === item.input_rel);
      modalIdx = nextIdx >= 0 ? nextIdx : Math.min(modalIdx, filteredResults.length - 1);
      renderModal();
    }
  } catch (e) {
    toast(e.message, 3800);
  } finally {
    if (modalIdx >= 0) {
      if (mrp) { mrp.disabled = false; mrp.textContent = t("btn_reprocess"); }
      if (mfv) { mfv.disabled = false; mfv.textContent = t("btn_force_vlm"); }
    }
  }
}
$("mReprocess").onclick = () => runModalReprocess(false);
if ($("mForceVlm")) $("mForceVlm").onclick = () => runModalReprocess(true);
$("mRestore").onclick = async () => {
  const item = filteredResults[modalIdx];
  if (!item || !item.input_rel) return;
  const oldOut = item.output_rel || "(none)";
  const msg = lang === "en"
    ? `Restore original for "${item.name}"?\n\nThis will replace output/${oldOut} with a verbatim copy of input/${item.input_rel}.`
    : `确定将 output 中的「${item.name}」恢复为原图吗？\n\n这会删除处理后的文件（output/${oldOut}），并原样复制原图（input/${item.input_rel}）。`;
  if (!confirm(msg)) return;
  const mr = $("mRestore");
  mr.disabled = true;
  try {
    const r = await apiPost("/api/restore", { input_rel: item.input_rel, output_rel: item.output_rel || "" });
    if (!r.ok) {
      toast((lang === "en" ? "Restore failed: " : "恢复失败：") + (r.error || "error"), 3600);
      mr.disabled = false;
      return;
    }
    mediaRev = r.media_rev || (mediaRev + 1);
    if (r.status) {
      allResults = r.status.results || allResults;
      lastResCount = allResults.length;
      applyStatus(r.status);
    } else if (r.item) {
      const gi = allResults.findIndex((x) => x.input_rel === item.input_rel);
      if (gi >= 0) allResults[gi] = r.item;
    }
    renderGallery();
    triggerFixSync(true);
    toast(lang === "en" ? `Restored original: ${item.name}` : `已恢复原图：${item.name}`);
    if (filteredResults.length === 0) {
      closeModal();
    } else {
      const nextIdx = filteredResults.findIndex((x) => x.input_rel === item.input_rel);
      modalIdx = nextIdx >= 0 ? nextIdx : Math.min(modalIdx, filteredResults.length - 1);
      renderModal();
    }
  } catch (e) {
    toast(e.message, 3600);
    mr.disabled = false;
  }
};
$("mSendFix").onclick = async () => {
  const item = filteredResults[modalIdx];
  if (!item) return;
  const targetRel = item.output_rel || item.name;
  closeModal();
  if (fixLoaded) {
    switchMainTab("fix");
    await doRefresh(targetRel);
  } else {
    switchMainTab("fix", targetRel);
  }
};
window.addEventListener("message", (e) => {
  const msg = e.data || {};
  if (msg.type === "fix_saved") {
    mediaRev += 1;
    renderGallery();
  } else if (msg.type === "fix_stamp_added") {
    fetch("/api/stamps").then((r) => r.json()).then((d) => { if (d.ok && applyStampsPayload(d)) checkDirsStatus(true); }).catch(() => {});
  }
});

(function wireCollapsibleCards() {
  const KEY = "wm_batch_collapsed";
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem(KEY) || "{}") || {}; } catch { saved = {}; }
  document.querySelectorAll(".sidebar .card[data-card-id]").forEach((card) => {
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

(function wireSidebarResizer() {
  const bar = $("sidebarResizer");
  const view = $("batchView");
  if (!bar || !view) return;
  let dragging = false, startX = 0, startW = SIDEBAR_DEFAULT_W, curW = SIDEBAR_DEFAULT_W;
  const onMove = (e) => {
    if (!dragging) return;
    curW = startW + (e.clientX - startX);
    applySidebarWidth(curW, false);
  };
  const onUp = () => {
    if (!dragging) return;
    dragging = false;
    bar.classList.remove("dragging");
    document.body.classList.remove("resizing-sidebar");
    window.removeEventListener("pointermove", onMove);
    window.removeEventListener("pointerup", onUp);
    window.removeEventListener("pointercancel", onUp);
    applySidebarWidth(curW, true);
  };
  bar.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    dragging = true;
    startX = e.clientX;
    const raw = parseFloat(getComputedStyle(view).getPropertyValue("--sidebar-w"));
    startW = Number.isFinite(raw) ? raw : sidebarW;
    curW = startW;
    bar.classList.add("dragging");
    document.body.classList.add("resizing-sidebar");
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
  });
  bar.addEventListener("dblclick", () => applySidebarWidth(SIDEBAR_DEFAULT_W, true));
  window.addEventListener("resize", () => applySidebarWidth(sidebarW, false));
})();

(function wireVerticalResizers() {
  function bindY(barId, targetEl, cssVar, storageKey, defH, minH, maxFn, invert) {
    const bar = $(barId);
    if (!bar || !targetEl) return;
    let curH = Number(localStorage.getItem(storageKey));
    if (!Number.isFinite(curH) || curH < minH) curH = defH;
    const apply = (h, persist = false) => {
      const maxH = Math.max(minH, maxFn());
      const eff = Math.round(Math.max(minH, Math.min(maxH, h)));
      targetEl.style.setProperty(cssVar, `${eff}px`);
      if (persist) { curH = eff; localStorage.setItem(storageKey, String(eff)); }
    };
    apply(curH, false);
    let dragging = false, startY = 0, startH = curH;
    const onMove = (e) => {
      if (!dragging) return;
      const dy = e.clientY - startY;
      curH = startH + (invert ? -dy : dy);
      apply(curH, false);
    };
    const onUp = () => {
      if (!dragging) return;
      dragging = false;
      bar.classList.remove("dragging");
      document.body.classList.remove("resizing-y");
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
      apply(curH, true);
    };
    bar.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      e.preventDefault();
      dragging = true;
      startY = e.clientY;
      const raw = parseFloat(getComputedStyle(targetEl).getPropertyValue(cssVar));
      startH = Number.isFinite(raw) ? raw : curH;
      bar.classList.add("dragging");
      document.body.classList.add("resizing-y");
      window.addEventListener("pointermove", onMove);
      window.addEventListener("pointerup", onUp);
      window.addEventListener("pointercancel", onUp);
    });
    bar.addEventListener("dblclick", () => apply(defH, true));
    window.addEventListener("resize", () => apply(curH, false));
  }
  bindY("workspaceResizer", $("workspaceGrid"), "--log-h", "wm_log_h", 168, 86, () => Math.floor(window.innerHeight * 0.58), true);
  bindY("extraJsonResizer", $("regionVlmExtra"), "--region-h", "wm_extra_json_h", 104, 60, () => 420, false);
})();

(function wireTooltips() {
  const tip = $("uiTooltip");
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

(async function boot() {
  // Restore active main tab immediately before awaiting /api/init to avoid flashing Batch first.
  const hashTab = location.hash === "#fix" ? "fix" : (location.hash === "#batch" ? "batch" : "");
  const savedTab = hashTab || localStorage.getItem("wm_main_tab") || "batch";
  if (savedTab === "fix") switchMainTab("fix");

  hydrateIcons();
  applySidebarWidth(sidebarW, false);
  loadPrefs();
  applyLang();
  const d = await (await fetch("/api/init")).json();
  $("dirInput").value = d.dirs.input;
  $("dirOutput").value = d.dirs.output;
  $("dirDebug").value = d.dirs.debug;
  $("dirStamps").value = d.dirs.stamps;
  // Server-side .workbench_config.json takes priority across browsers/ports
  if (d.prefs && Object.keys(d.prefs).length > 0) {
    applyPrefs(d.prefs);
    localStorage.setItem("wm_batch_prefs", JSON.stringify(collectPrefs()));
    applyLang();
  }
  mediaRev = d.media_rev || 1;
  lastInputCount = d.input_count;
  lastOutputCount = d.output_count || 0;
  renderInCount();
  if (d.dir_stats) renderDirStats(d.dir_stats);
  renderDirBadge();
  const dirsChanged = (
    $("dirInput").value !== d.dirs.input ||
    $("dirOutput").value !== d.dirs.output ||
    $("dirDebug").value !== d.dirs.debug ||
    $("dirStamps").value !== d.dirs.stamps
  );
  if (dirsChanged) checkDirsStatus(true, true);
  applyStampsPayload(d);
  lastDiscoverSeq = d.status.discover_done_seq || 0;
  lastStampsSeq = d.status.stamps_updated_seq || 0;
  if (d.runtime) renderRuntime(d.runtime, true);
  if (d.prefs && d.prefs.cfgLamaDevice) {
    const pv = d.prefs.cfgLamaDevice === "cuda" ? "cuda:0" : d.prefs.cfgLamaDevice;
    if ([...$("cfgLamaDevice").options].some((o) => o.value === pv)) $("cfgLamaDevice").value = pv;
  }
  applyStatus(d.status);
  if (d.status.running || d.status.discover_running) pollTimer = setInterval(poll, 700);
})();
</script>
</body>
</html>
"""


def make_handler(mgr: BatchManager):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def _send(self, code: int, data: bytes, ctype: str) -> None:
            try:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return

        def _send_json(self, code: int, obj: object) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _read_json(self) -> Dict[str, object]:
            ln = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(ln) if ln > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if parsed.path in ("/", "/index.html"):
                html = BATCH_HTML.replace("__TOKEN__", json.dumps(mgr.token))
                self._send(HTTPStatus.OK, html.encode("utf-8"), "text/html; charset=utf-8")
                return
            if parsed.path == "/fix":
                self.send_response(HTTPStatus.FOUND)
                self.send_header("Location", "/fix/")
                self.end_headers()
                return
            if parsed.path.startswith("/fix/"):
                sub_path = parsed.path[4:]  # keep leading /
                if sub_path == "/api/sync":
                    self._send_json(HTTPStatus.OK, mgr.sync_fix_images())
                    return
                open_pref = (qs.get("open", [""])[0] or "").strip() or None
                wb = mgr.ensure_fix_wb(reload=False, preferred_name=open_pref)
                def _sb(code: int, data: bytes, ctype: str, extra_headers: Optional[Dict[str, str]] = None) -> None:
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
                if fg.handle_fix_get(wb, sub_path, qs, _sb, self._send_json, api_base="/fix"):
                    return
                self._send(HTTPStatus.NOT_FOUND, b"Not Found", "text/plain")
                return
            if parsed.path == "/api/init":
                self._send_json(HTTPStatus.OK, mgr.get_init())
                return
            if parsed.path == "/api/status":
                self._send_json(HTTPStatus.OK, mgr.get_status())
                return
            if parsed.path == "/api/stamps":
                config_rev = mgr.get_config_rev()
                self._send_json(HTTPStatus.OK, {"ok": True, "config_rev": config_rev, "stamps": mgr.list_stamps_info()})
                return
            if parsed.path == "/api/media":
                kind = qs.get("kind", [""])[0]
                rel = qs.get("rel", [""])[0]
                thumb = qs.get("thumb", ["0"])[0] == "1"
                data, ctype = mgr.get_media(kind, rel, thumb=thumb)
                if not data:
                    self._send(HTTPStatus.NOT_FOUND, b"", "text/plain")
                    return
                self._send(HTTPStatus.OK, data, ctype)
                return
            self._send(HTTPStatus.NOT_FOUND, b"Not Found", "text/plain")

        def do_POST(self) -> None:
            path = urllib.parse.urlparse(self.path).path
            if path.startswith("/fix/"):
                sub_path = path[4:]
                wb = mgr.ensure_fix_wb(reload=False)
                if self.headers.get("X-Token") != wb.token:
                    self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Invalid token"})
                    return
                try:
                    body = self._read_json()
                    if sub_path == "/api/save":
                        res = wb.save_curr()
                        mgr.bump_media_rev()
                        self._send_json(HTTPStatus.OK, res)
                        return
                    if fg.handle_fix_post(wb, sub_path, body, self._send_json, shutdown_cb=None):
                        return
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})
                except Exception as e:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(e)})
                return
            if self.headers.get("X-Token") != mgr.token:
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Invalid token"})
                return
            try:
                body = self._read_json()
                if path == "/api/start":
                    self._send_json(HTTPStatus.OK, mgr.start_job(body))
                elif path == "/api/refresh":
                    self._send_json(HTTPStatus.OK, mgr.refresh_workspace(body))
                elif path == "/api/dirs/status":
                    self._send_json(HTTPStatus.OK, {"ok": True, "dir_stats": mgr.inspect_dirs(body)})
                elif path == "/api/dirs/pick":
                    self._send_json(HTTPStatus.OK, mgr.pick_dir(
                        str(body.get("key", "")),
                        str(body.get("current", "")),
                    ))
                elif path == "/api/prefs":
                    self._send_json(HTTPStatus.OK, mgr.save_prefs(body))
                elif path == "/api/stop":
                    self._send_json(HTTPStatus.OK, mgr.stop_job())
                elif path == "/api/restore":
                    self._send_json(HTTPStatus.OK, mgr.restore_original(
                        str(body.get("input_rel", "")),
                        str(body.get("output_rel", "")),
                    ))
                elif path == "/api/reprocess":
                    self._send_json(HTTPStatus.OK, mgr.reprocess_image(body))
                elif path == "/api/vlm/probe":
                    self._send_json(HTTPStatus.OK, mgr.probe_vlm(
                        str(body.get("url", "")),
                        str(body.get("model", "")),
                        body.get("vlm_opts") if isinstance(body.get("vlm_opts"), dict) else None,
                    ))
                elif path == "/api/stamp/upload":
                    self._send_json(HTTPStatus.OK, mgr.upload_stamp(str(body.get("file", "")), str(body.get("data_b64", ""))))
                elif path == "/api/stamp/delete":
                    self._send_json(HTTPStatus.OK, mgr.delete_stamp(str(body.get("file", ""))))
                elif path == "/api/stamp/toggle":
                    raw_dis = body.get("disabled", None)
                    dis_val: Optional[bool] = None if raw_dis is None else bool(raw_dis)
                    self._send_json(HTTPStatus.OK, mgr.toggle_stamp_disabled(str(body.get("file", "")), dis_val))
                elif path == "/api/stamp/toggle_all":
                    self._send_json(HTTPStatus.OK, mgr.toggle_all_stamps_disabled(bool(body.get("disabled", True))))
                elif path == "/api/stamp/dedup":
                    self._send_json(HTTPStatus.OK, mgr.dedup_stamps(
                        action=str(body.get("action", "disable")),
                        group_ids=body.get("group_ids") if isinstance(body.get("group_ids"), list) else None,
                        keep_files=body.get("keep_files") if isinstance(body.get("keep_files"), dict) else None,
                    ))
                elif path == "/api/stamp/discover":
                    self._send_json(HTTPStatus.OK, mgr.start_discover(body))
                elif path == "/api/launch_fix_gui":
                    self._send_json(HTTPStatus.OK, mgr.launch_fix_gui())
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})
            except Exception as e:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(e)})

    return Handler


def main() -> int:
    p = argparse.ArgumentParser(description="Unified web workbench for batch watermark removal and manual fix v1.0")
    p.add_argument("--port", type=int, default=8766, help="Local server port (default: 8766; 0 = auto-select free port)")
    p.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")
    args = p.parse_args()

    mgr = BatchManager(Path.cwd())
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(mgr))
    port = server.server_address[1]
    url = f"http://127.0.0.1:{port}/"
    print(f"[Workbench started] {url}  (Press Ctrl+C to stop)", flush=True)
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
