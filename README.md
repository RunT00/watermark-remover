# Watermark Remover

[English](README.md) | [中文](README_zh.md)

A lightweight toolkit for batch-removing **semi-transparent watermarks and digitally overlaid text** from photos. It combines multi-template OpenCV matching, rigid lattice completion, local 1:1 `SimpleLama` inpainting, optional OpenAI-compatible VLM overlay-text detection (excluding real-world scene text printed on bedsheets, clothes, posters, etc.), cold-start VLM template discovery, and a unified zero-dependency **Batch + Manual Fix** browser workbench.

> [!IMPORTANT]
> Use this tool only on images you own or have explicit permission to edit.

## Highlights

- **Resume by default**: `input/`, `stamps/`, `output/`, and `debug/` are isolated automatically. Existing finished outputs (and copied unmatched files when `--copy-unmatched` is enabled) are skipped unless `--overwrite` is set. Clicking **Stop** finishes the current image safely before exiting.
- **Unified dual-tab web workbench (`batch_web.py` + `start_batch_web.bat`)**: Zero extra pip dependencies (`http.server` + single-file HTML5). Combines **Batch** and **Fix** tabs under one port (`127.0.0.1:8766`), sharing a single `SimpleLama` instance, with **ZH / EN** language toggle, unified inline SVG icon buttons for common actions (refresh, folder browse, collapse/expand, copy log, undo/redo, download, save, prev/next, delete, clear/close) with hover tooltips and ARIA labels, concise plain-language labels with custom hover tooltips (defaults & CLI details on hover), a merged **Start / Stop** toggle button, resizable **Gallery / Log** splitter and **Extra JSON** region (no raw textarea corner drag; double-click splitters to reset), automatic disk persistence of preferences (`.workbench_config.json`, gitignored), segmented lightbox compare controls, and one-click **Fix →** navigation.
- **All overlaid text vs. scene text (VLM)**: Works with any OpenAI-compatible / llama.cpp / Basalt / vLLM endpoint. Runs a full-image pass first (plus a **CLAHE contrast-enhanced** second pass for very faint low-contrast watermarks) while ignoring real scene text on objects. Falls back to candidate crops and **image-proportional corner crops** (`25% × 25%`, with **edge-touch auto-expansion**); automatically fits oversized VLM payloads under `60 MP` / `30 MiB` (falling back from PNG to JPEG and/or downscaling without affecting full-resolution inpainting), surfaces detailed HTTP error bodies in UI/console logs, builds **adaptive multi-scale stroke-level inpainting masks** (size-adaptive top-hat/black-hat, capped threshold, polarity guard, and intensity-matched hole filling so thick dots/hearts do not leak their centers), retries **localized residual spots with solid padded rectangles** during `vlm_verify` (falling back to the adaptive mask on unlocalized large boxes), adds HTTP 500 retry, **RAM-low cooldown**, optional post-inpaint verification (`debug/_review.txt`), and configurable **model / thinking mode / think budget / max tokens / temperature / extra JSON** options.
- **Cold-start template discovery (`auto_discover_stamps.py`)**: Samples images with VLM tight crops, merges multi-line boxes, double-clusters by normalized text + geometric alignment correlation, promotes clusters appearing in `>= 2` distinct images, deduplicates against `stamps/`, and extracts sharp transparent RGBA stamps (`clean-ramp` on uniform backgrounds or multi-image median fusion).
- **Sparse template matching & rigid lattice completion**: For sparse stamps (`fill_ratio < 8%`), automatically searches using the dense core while verifying and erasing with the full template. High-precision lattices (`>= 6` inliers, mean error `<= 2.5px`) complete clipped edges and glare spots unconditionally.
- **Damage-free inpainting**: Variance guard prevents fake `1.000` matches on flat patches; `SimpleLama` stays resident across the entire batch (and both web tabs), automatically splits far-apart mask clusters into independent local `512×512` crops (avoiding giant 4K union boxes), pads with `BORDER_REPLICATE` to multiples of 8, and composites strictly where `mask > 0`.
- **Browser click-fix workbench (`fix_missed_gui.py` v2.0)**: Works standalone or embedded inside `batch_web.py`. Supports resizable left/right sidebars (double-click splitter to reset), collapsible inspector sections, directly editable numeric inputs on all sliders, outer canvas margins (for clipped edge stamps), zoom/pan, **Stamp / Brush / Eraser / Rect / Pan** tools, **+ Upload Photo** (or drag-and-drop onto canvas) with **Download** for single-photo retouching without touching `output/`, **+ Crop Stamp** (extracts a transparent RGBA PNG directly from the original image into `stamps/` and selects it immediately), **incremental image-list sync** (`/api/sync`, appending newly finished batch outputs and invalidating only changed thumbnails without clearing undo/dirty edits), queue mode, hold/split before-after compare, undo/redo, and auto-fit scale/angle.

## Repository Structure

```text
watermark_remover/
├── batch_web.py                # Unified dual-tab web workbench (Batch + Fix Tool, shared LaMa)
├── start_batch_web.bat         # Windows one-click launcher
├── tools/
│   ├── remove_watermark_batch.py   # Batch CLI core (OpenCV + LaMa + optional VLM)
│   ├── auto_discover_stamps.py     # Cold-start VLM stamp discovery, clustering & RGBA extraction
│   ├── merge_stamps.py             # Multi-image aligned median fusion for transparent stamps
│   └── fix_missed_gui.py           # Browser click-fix workbench v2.0 (standalone or /fix/)
├── docs/
│   └── commands.md             # Command cheat sheet
├── README.md                   # English docs
├── README_zh.md                # Chinese docs
├── requirements.txt            # Python dependencies
├── AGENTS.md                   # Repository guidelines
├── LICENSE                     # MIT
└── .gitignore                  # Ignores local images, stamps, debug outputs, and weights
```

Local working directories (all gitignored):

- `input/` — source images (subdirectories supported)
- `stamps/` — watermark templates (transparent RGBA PNG preferred)
- `raw_stamps/` — cropped screenshots from different backgrounds for `merge_stamps.py`
- `output/` — cleaned images only
- `debug/` — annotated detection frames, extracted template previews (`--debug`), `_unmatched.txt`, and `_review.txt`

## Installation

Required dependencies:

```bash
pip install -r requirements.txt
```

Recommended inpainting backend (`simple-lama-inpainting`):

> [!NOTE]
> `simple-lama-inpainting` uses `torch.jit.load`, which was removed in PyTorch 2.16+. Pin `torch<=2.15.0`:
>
> ```bash
> pip install "torch<=2.15.0" simple-lama-inpainting
> ```

If LaMa is not installed, the pipeline automatically falls back to OpenCV Telea (`--cleanup telea`).

## Quick Start

### 1. Launch the Unified Web Workbench (Recommended)

```bash
python batch_web.py
# Or double-click start_batch_web.bat on Windows
```

Open `http://127.0.0.1:8766/` to:
- Switch between **Batch** and **Fix Tool** tabs on one port (sharing one `SimpleLama` model);
- Toggle **中文 / EN** in the top bar (synced to the Fix Tool iframe);
- Click the **Refresh** icon button anytime to rescan `input/`, `output/`, and `stamps/` with cache-busting; each directory input also provides a **Folder** browse icon button (native folder picker dialog) and a persistent status badge showing image/template counts or missing/invalid/load-error states;
- Click **🤖 Discover** inside the Templates card to bootstrap new transparent stamps via VLM; click any template card to preview it full-size (with Grid/Dark/Light background toggle, `←`/`→` navigation, quick disable/enable/delete, and duplicate-group jump); hover any template card to **Disable** (`⊘`) / click **Off** to re-enable (or use **Disable All / Enable All**) without deleting the file (disabled templates are skipped during active matching and VLM hints, persisted in `.workbench_config.json`, and ignored during auto-capture dedup so a re-encountered watermark can still generate a new template file); near-duplicate templates are tight-crop clustered with colored `G# ×N` badges, a **Dup group** sort option, **Dup only** filter, and a **Deduplicate** modal to keep the best copy and safely disable or delete extras; sort templates by name, fill percentage, modified time, enabled/disabled status, or duplicate group (persisted in `.workbench_config.json`); drag the splitter edge to resize the left sidebar (double-click to reset) and click any section header or its chevron button to collapse/expand it;
- Adjust `Think Mode`, `Think Budget`, `Max Tokens`, `Temperature`, `Full-img max side`, `Timeout`, `Image encoding`, or custom extra JSON directly inside the VLM card (click the card header if you want to collapse it);
- Sort the result gallery by completion order (default) or natural filename order (**Name A→Z / Z→A**, matching File Explorer, persisted in `.workbench_config.json`), and open any result card to drag the split-screen slider (segmented **Split / After / Before / Debug** switcher + **Close** icon button), click **↻ Retry** to re-run watermark removal on that single image from `input/` using your current sidebar settings and active templates (flagging `mask 0px` warnings when a template hits without erasing any pixels; **priority-jumps ahead of an active batch** by yielding the shared LaMa lock and skipping duplicate processing of that file) or **↻ AI** to bypass templates and run VLM directly on that image, click **Restore** (with confirmation) to replace a false-positive output with the verbatim file from `input/`, or click **Fix →** for manual touch-ups (you can also check **AI only (skip stamps)** in the AI Detection card to send an entire batch straight to VLM without changing your template enabled/disabled list).

### 2. Prepare Watermark Templates (Three Ways)

- **VLM cold-start discovery (no manual cropping):**

```bash
python tools/auto_discover_stamps.py --sample 24
python tools/auto_discover_stamps.py --unmatched-file ./debug/_unmatched.txt --sample 30 --save-crops
python tools/auto_discover_stamps.py --auto-run
```

- **From inside Fix Tool:** click **+ Crop Stamp**, drag an amber box over a new watermark, name it, and save it straight to `stamps/`.
- **From multiple noisy screenshots (`merge_stamps.py`):**

```bash
python tools/merge_stamps.py ./raw_stamps -o ./stamps/new_wm.png --save-core
```

> Keep only the full `new_wm.png` in `stamps/` (avoid leaving `*_core.png` alongside it). Raise `--thr` (default `0.18`, e.g. `0.22`) if faint background speckles remain.

### 3. Batch CLI Usage

```bash
# Default run (resumes automatically, skips existing output files)
python tools/remove_watermark_batch.py

# Debug boxes + copy unmatched originals + VLM overlay-text detection & verification
python tools/remove_watermark_batch.py --debug --copy-unmatched \
  --vlm-url http://127.0.0.1:8080/v1/chat/completions \
  --vlm-model basalt-model \
  --vlm-think-mode off \
  --vlm-max-tokens 1024 \
  --vlm-verify
```

Key flags:

| Flag | Purpose |
| --- | --- |
| `--overwrite` | Reprocess and overwrite existing files in `output/` |
| `--copy-unmatched` | Copy unmatched images verbatim to `output/` |
| `--multi-stamp` | Remove multiple different templates from the same image |
| `-t "TextA,TextB"` | Font-rendered fallback when no stamp template exists |
| `--mode inpaint \| auto` | `inpaint` (default, safest with LaMa) or `auto` (alpha unblend first) |
| `--cleanup lama \| telea \| none` | Inpainting backend |
| `--lama-device auto\|cuda:0\|cuda:1\|cpu` | Local LaMa compute device (`auto` prefers GPU VRAM; Web UI lists each detected GPU as `cuda:0`, `cuda:1`, etc., persisted in `.workbench_config.json`) |
| `--vlm-url` / `--vlm-model` | OpenAI-compatible VLM endpoint and model name |
| `--vlm-concurrency` | Max concurrent VLM requests (default `1`, range `1–32`; requires server-side parallelism such as llama.cpp `--parallel` or vLLM), applied to batch processing, verification, and template discovery |
| `--vlm-think-mode auto\|off\|on` | Toggle `chat_template_kwargs.enable_thinking` |
| `--vlm-think-budget -1\|0\|N` | Set `reasoning_budget` (`-1` omit, `0` disable, `>0` token cap) |
| `--vlm-max-tokens` / `--vlm-temperature` | Output token limit (`1024`) and sampling temperature (`0.0`) |
| `--vlm-max-side` | Full-image max side sent to VLM (`1600`, set `0` for original resolution) |
| `--vlm-img-format` / `--vlm-jpeg-quality` | VLM image encoding (`jpg` or lossless `png`) and JPEG quality (`90`–`95`) |
| `--vlm-extra-json '{"top_p":0.9}'` | Merge extra server-specific JSON fields into the request body |
| `--vlm-save-stamps` | Auto-extract clean uniform-bg VLM hits into `stamps/` (deduped & hot-loaded) |
| `--vlm-verify` | Post-inpaint check; retries once on residual spots, logs persistent issues to `debug/_review.txt` |

### 4. Standalone Fix Tool

```bash
python tools/fix_missed_gui.py
python tools/fix_missed_gui.py ./output/photo.png --stamp ./stamps/example_stamp.png
python tools/fix_missed_gui.py ./input/photo.jpg --save-copy --cleanup telea
```

## Resume Behavior & FAQ

- **How does resume work?** By default, any image whose output PNG (`output/.../<stem>.png`) already exists—or whose copied unmatched file exists when `--copy-unmatched` is on—is skipped automatically.
- **What if I stop mid-run?** The current image finishes cleanly before stopping (no half-written files). Note that `_unmatched.txt` and `_review.txt` are flushed at the end of a run; if you add a new template later and want previously skipped unmatched images re-scanned, remove those unmatched copies from `output/` or enable `--overwrite`.
- **Why does `vlm_chat_json` log `WinError 10061`?** Your local VLM server (e.g., `http://127.0.0.1:8080`) is not running or changed port. Start the server or click **Ping VLM** in the web workbench.
- **When should I use `Think Mode = off` / `Think Budget = 0`?** Most vision grounding calls run much faster and avoid wasting `max_tokens` on long reasoning traces when thinking is disabled or capped (e.g. `256`–`512`).

## License

[MIT](LICENSE)
