# Commands Cheat Sheet / 常用命令速查

## 1. `batch_web.py` (Unified Dual-Tab Web Workbench / 双 Tab 统一网页工作台)

```bash
# Default launch on http://127.0.0.1:8766 (Batch + Fix Tool, ZH/EN toggle, Refresh, VLM discovery)
python batch_web.py

# Windows one-click launcher
start_batch_web.bat

# Custom port / headless launch
python batch_web.py --port 8766 --no-browser
```

## 2. `auto_discover_stamps.py` (VLM Cold-Start Discovery / VLM 自动发现提取模板)

```bash
# Sample 24 images and save extracted transparent RGBA templates into stamps/
python tools/auto_discover_stamps.py --sample 24

# Mine new variants from output/_unmatched.txt and keep raw crops in debug/_auto_discover/
python tools/auto_discover_stamps.py --unmatched-file ./output/_unmatched.txt --sample 30 --save-crops

# Discover templates with concurrent VLM requests then automatically launch batch removal
python tools/auto_discover_stamps.py --vlm-url http://127.0.0.1:8080/v1/chat/completions --vlm-model basalt-model --vlm-concurrency 4 --auto-run
```

## 3. `remove_watermark_batch.py` (Batch CLI / 批量去除命令行)

```bash
# Default run (resumes automatically, skips existing files in output/)
python tools/remove_watermark_batch.py

# Output debug boxes & extracted template previews to debug/
python tools/remove_watermark_batch.py --debug

# Remove multiple different templates on the same image
python tools/remove_watermark_batch.py --multi-stamp

# Font-rendered text fallback for images unmatched by stamps/
python tools/remove_watermark_batch.py -t "SampleA,SampleB" --angle 25 --angle-range 8

# Force reprocessing and overwrite existing outputs
python tools/remove_watermark_batch.py --overwrite

# Explicitly place LaMa on a specific GPU VRAM (e.g. cuda:0, cuda:1) or cpu
python tools/remove_watermark_batch.py --lama-device cuda:0

# Copy unmatched originals verbatim into output/
python tools/remove_watermark_batch.py --copy-unmatched

# Enable VLM overlay-text detection (disabling thinking for speed) + post-inpaint verification
python tools/remove_watermark_batch.py --debug --copy-unmatched \
  --vlm-url http://127.0.0.1:8080/v1/chat/completions \
  --vlm-model basalt-model \
  --vlm-think-mode off \
  --vlm-think-budget 0 \
  --vlm-max-tokens 1024 \
  --vlm-temperature 0.0 \
  --vlm-concurrency 4 \
  --vlm-verify

# Auto-save clean uniform-background VLM hits into stamps/ (deduped & hot-loaded mid-batch)
python tools/remove_watermark_batch.py --vlm-url http://127.0.0.1:8080/v1/chat/completions \
  --vlm-model basalt-model \
  --vlm-save-stamps

# Send full original resolution (no resize) as lossless PNG to VLM
python tools/remove_watermark_batch.py --vlm-url http://127.0.0.1:8080/v1/chat/completions \
  --vlm-model basalt-model \
  --vlm-max-side 0 \
  --vlm-img-format png

# Pass extra server-specific JSON fields into the VLM payload
python tools/remove_watermark_batch.py --vlm-url http://127.0.0.1:8080/v1/chat/completions \
  --vlm-model basalt-model \
  --vlm-extra-json '{"top_p":0.9}'
```

## 4. `fix_missed_gui.py` (Browser Click-Fix Workbench v2.0 / 浏览器补刀工作台)

```bash
# Default: open ./output and launch browser UI (S overwrites in place)
python tools/fix_missed_gui.py

# Single image with locked stamp template
python tools/fix_missed_gui.py ./output/photo.png --stamp ./stamps/example_stamp.png

# Save as *_fixed.png without overwriting originals
python tools/fix_missed_gui.py ./input/photo.jpg --stamp ./stamps/example_stamp.png --save-copy

# Fast OpenCV Telea mode / custom port / no auto-open
python tools/fix_missed_gui.py --cleanup telea --port 8765 --no-browser
```

## 5. `merge_stamps.py` (Multi-Image Stamp Fusion / 多图对齐融合提模板)

```bash
# Fuse screenshots in raw_stamps/ into a transparent RGBA stamp
python tools/merge_stamps.py ./raw_stamps -o ./stamps/new_wm.png --save-core

# Raise threshold if background speckles remain
python tools/merge_stamps.py ./raw_stamps -o ./stamps/new_wm.png --save-core --thr 0.22
```
