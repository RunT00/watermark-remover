# Watermark Remover

批量去除**半透明白色平铺水印**的轻量工具集：支持多文案模板自动匹配、多图对齐中值融合提取透明模板、稀疏水印自动主体匹配 + 刚性晶格补全、局部窄笔画 LaMa 无损贴回，以及交互式 GUI 补刀。

> [!IMPORTANT]
> 本工具仅用于处理你拥有合法版权或已获得授权的图片，请勿用于侵犯他人权益。

## 核心特点

- **目录自动隔离**：`input/`、`stamps/`、`output/`、`debug/` 自动分离，默认跳过已完成文件，未匹配图片写入 `output/_unmatched.txt`。
- **多图中值融合提模板 (`merge_stamps.py`)**：找不到干净深色背景样本时，收集 3~10 张不同背景的同一水印截图，自动对齐后逐像素取中位数抵消背景纹理，导出纯净 RGBA 透明模板。
- **稀疏模板高信噪比匹配 (`remove_watermark_batch.py`)**：对四周带长虚线、空白占比高的模板（有效像素 `< 8%`），自动提取中心高密度主体框进行搜索和晶格验证，再用**完整模板**复核防误检并生成掩膜擦除。
- **刚性晶格全覆盖补全**：从已命中的水印中心拟合 2D 晶格，高精度刚性晶格（`>= 6` 内点、误差 `<= 2.5px`）自动补齐边缘截断和反光处的格点。
- **防误检 & 尺寸无损**：
  - 过滤高通方差过低的纯白/平坦区域，避免 OpenCV `TM_CCOEFF_NORMED` 产生假 `1.000`；
  - `SimpleLama` 推理前按 `BORDER_REPLICATE` 补齐至 8 的倍数，推理后裁回原尺寸并**仅贴回掩膜区域**，非水印像素零改动。
- **交互式补刀工具 (`fix_missed_gui.py`)**：点选/刷涂修复极少数漏检水印或边缘残留，支持缩放、外扩画布边界和 LaMa / Telea 修复。

## 仓库结构

```text
watermark_remover/
├── remove_watermark_batch.py   # 批处理主脚本
├── merge_stamps.py             # 多图对齐融合提取透明 RGBA 模板
├── fix_missed_gui.py           # 交互式补刀 GUI
├── commands.md                 # 常用命令速查
├── requirements.txt            # 依赖清单
├── LICENSE                     # MIT
└── .gitignore                  # 已忽略所有本地图片/模板/模型目录
```

以下目录仅在本地使用，已被 `.gitignore` 忽略，**不会被提交**：

- `input/`：待处理的原始带水印图片（支持子目录）
- `stamps/`：水印模板 PNG/JPG（每种水印 1 张，优先放融合后的透明 RGBA 模板）
- `raw_stamps/`：用于 `merge_stamps.py` 融合的多张不同背景水印截图
- `output/`：处理后的成品输出（及 `_unmatched.txt`）
- `debug/`：开启 `--debug` 时的检测框与模板提取可视化图

## 安装依赖

基础依赖（必需）：

```bash
pip install -r requirements.txt
```

推荐安装 `simple-lama-inpainting`（效果远好于 OpenCV Telea）：

> [!NOTE]
> `simple-lama-inpainting` 依赖 `torch.jit.load`，在 PyTorch 2.16+ 中已被移除。请使用 `torch<=2.15.0`：
>
> ```bash
> pip install "torch<=2.15.0" simple-lama-inpainting
> ```

未安装 LaMa 时程序会自动回退到 OpenCV Telea（也可手动指定 `--cleanup telea`）。

## 快速开始

### 1. 准备水印模板（二选一）

- **有干净深色背景**：直接裁一张清晰的水印样本放进 `stamps/`（如 `stamps/wm_a.png`）。
- **只有杂乱背景**：截取 3~8 张不同背景的同一水印放进 `raw_stamps/`，融合生成透明模板：

```bash
python merge_stamps.py ./raw_stamps -o ./stamps/new_wm.png --save-core
```

> 建议只在 `stamps/` 放完整版 `new_wm.png`，不要同时放入 `*_core.png`，否则批处理可能优先选中核心版导致外围虚线漏擦。如果残余噪点较多，可调高 `--thr`（默认 `0.18`，如 `--thr 0.22`）。

### 2. 批量去除水印

把带水印原图放进 `input/`，直接运行：

```bash
# 零参数运行（自动遍历 stamps/，自动跳过 output/ 中已完成文件）
python remove_watermark_batch.py

# 开启调试框图输出到 debug/
python remove_watermark_batch.py --debug

# 强制重跑覆盖 output/，并适当加厚掩膜以包住压缩光晕
python remove_watermark_batch.py --debug --overwrite --dilate 3
```

其他常用选项：

- `--multi-stamp`：单张图内同时叠加多种不同水印文案
- `-t "文案A,文案B" --angle 25 --angle-range 8`：暂无截图模板时使用系统字体兜底扫描
- `--mask-thr 0.13` / `--dilate 2` / `--close-k 3`：微调修补掩膜的阈值、膨胀次数与闭运算核大小
- `--mode auto`：先尝试带残差自检的 Alpha 逆混合，失败再回退修补（默认 `inpaint` 搭配 LaMa 最稳）
- `--copy-unmatched`：将未匹配（无水印）的原图按原格式与原始字节直接复制到 `output/`
- `--cleanup telea`：临时切换 OpenCV Telea 快速预览定位

### 3. 人工补刀漏检处

```bash
# 自动打开 ./output 并加载 ./stamps，按 S 原地覆盖
python fix_missed_gui.py

# 指定单张图片与模板
python fix_missed_gui.py ./output/photo.png --stamp ./stamps/example_stamp.png

# 另存为 *_fixed.png，不覆盖原图
python fix_missed_gui.py ./input/photo.jpg --stamp ./stamps/example_stamp.png --save-copy
```

## License

[MIT](LICENSE)
