# Commands

## remove_watermark_batch.py

### 1. 零参数批处理（自动遍历 stamps/ 为每张图选最佳模板，自动跳过 output/ 中已完成的文件）

python remove_watermark_batch.py

### 2. 新加了一批模板时，建议先带 --debug 跑一遍，去 debug/ 确认框和模板提取是否干净

python remove_watermark_batch.py --debug

### 3. 如果单张图里同时叠了两种以上不同文案的水印

python remove_watermark_batch.py --multi-stamp

### 4. 还没来得及截新模板的文案，临时用系统字体兜底扫描（逗号分隔，仅对 stamps/ 未命中的图生效）

python remove_watermark_batch.py -t "新文案A,新文案B" --angle 25 --angle-range 8

### 5. 强制重跑并覆盖 output/ 中的已有成品

python remove_watermark_batch.py --overwrite

### 6. 把未匹配（无水印）的原图原样复制到 output/（保留原格式与字节）

python remove_watermark_batch.py --copy-unmatched

## fix_missed_gui.py

### 1. 零参数运行：自动打开 ./output（含子目录）逐张补刀，加载 ./stamps 模板，按 S 原地覆盖

python fix_missed_gui.py

### 2. 只补指定的一张图，并锁定干净模板

python fix_missed_gui.py ./output/photo.png --stamp ./stamps/example_stamp.png

### 3. 另存为 *_fixed.png，不覆盖原图（指向 input/ 目录时也会自动触发保护）

python fix_missed_gui.py ./input/photo.jpg --stamp ./stamps/example_stamp.png --save-copy

### 4. 临时改用 OpenCV Telea 快速修补

python fix_missed_gui.py --cleanup telea

## merge_stamps.py

### 把多张截图放进 raw_stamps/，输出透明模板到 stamps/，加 --save-core 同时生成核心版

python merge_stamps.py ./raw_stamps -o ./stamps/new_wm.png --save-core

### 如果背景杂点较多导致残留零星白点，适当调高 --thr（默认 0.18）

python merge_stamps.py ./raw_stamps -o ./stamps/new_wm.png --save-core --thr 0.22