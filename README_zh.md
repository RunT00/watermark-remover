# Watermark Remover

[English](README.md) | [中文](README_zh.md)

批量去除**半透明水印与后贴叠加文字**的轻量工具集：支持多文案模板自动匹配、多图对齐中值融合提取透明模板、稀疏水印主体匹配 + 刚性晶格补全、局部 `SimpleLama` 1:1 无损贴回、可选本地 OpenAI 兼容 VLM 叠加文字检测（排除床单/衣服/海报等实景原有文字）、VLM 零截图冷启动发现模板，以及**批量处理 + 手动补刀双 Tab 统一网页工作台**。

> [!IMPORTANT]
> 本工具仅用于处理你拥有合法版权或已获得授权的图片，请勿用于侵犯他人权益。

## 核心特点

- **默认支持断点续跑**：`input/`、`stamps/`、`output/`、`debug/` 自动隔离；`output/` 中已存在成品（以及开启 `--copy-unmatched` 时已复制的未匹配文件）会自动跳过，除非开启 `--overwrite`。点击「停止任务」会安全处理完当前张后再退出，不留残损文件。
- **统一双 Tab 网页工作台 (`batch_web.py` + `start_batch_web.bat`)**：零额外 pip 依赖（`http.server` + 单文件 HTML5）。将 **批量** 与 **补刀** 整合在同一个端口（`127.0.0.1:8766`），共享同一个 `SimpleLama` 模型实例；通用操作按钮（刷新、选择目录、折叠/展开、复制日志、撤销/重做、下载、保存、上一张/下一张、删除、清空/关闭）统一使用内联 SVG 图标并保留悬停提示与无障碍标签；界面文本简洁直白，默认值与详细说明统一收纳到**自定义悬停提示**（Tooltip），顶部 **开始 / 停止** 合并为单按钮切换，支持 **画廊 / 日志** 分隔条与 **附加参数 (JSON)** 区域拖拽调高（禁用输入框直接角标拉伸，双击分隔条重置）、平滑折叠/弹窗/进度条动画、**中文 / EN 语言切换**、配置自动持久化（`.workbench_config.json`，已忽略）以及 **「补刀 →」** 一键直达。
- **全图叠加文字 vs 实景文字 (VLM)**：兼容 OpenAI / llama.cpp / Basalt / vLLM 接口。先做一次全图扫描（未命中时自动加跑一轮 **CLAHE 局部对比度增强图**），自动排除床单、衣服、海报等实景原有文字；仍未命中时回退到候选框与**按图像比例自适应的四角裁块**（`25% × 25%`，带触边自动扩窗重扫）；发往 VLM 前自动把超限图片控制在 `60 MP` / `30 MiB` 以内（超限自动降分辨率或由 PNG 回退 JPEG，不影响原图分辨率无损修补），HTTP 报错详细原因直接输出到网页/终端日志，并带**自适应多尺度框内逐笔画掩膜**（顶帽/黑帽核随尺寸自适应、阈值上限保护、明暗极性校验与亮度匹配填洞，避免大图上粗笔画/实心小图标漏心）、**验收复修时对已定位残留小块改用实心扩框矩形**（未给出子框的大框仍走自适应笔画掩膜）、HTTP 500 重试、低内存冷却、可选验收复修（`debug/_review.txt`）及可配置的思考模式/Budget/Max Tokens/附加 JSON 参数。
- **VLM 零截图冷启动发现模板 (`auto_discover_stamps.py`)**：采样图片切取高分局部裁块送入 VLM，自动合并多行框、按「文字 + 几何对齐相关性」双重防串组聚类，仅晋升 `>= 2` 张图出现的水印簇、与已有 `stamps/` 自动全图查重，并智能选用均匀底线性斜坡（`clean-ramp`）或多图中值融合导出透明 RGBA 模板；也可一键在网页端点击「🤖 自动发现」或加 `--auto-run` 直连批处理。
- **稀疏模板高信噪比匹配 & 刚性晶格补全**：对四周带长虚线、有效像素 `< 8%` 的模板自动提取中心主体框搜索并验证，再用**完整模板**复核并生成掩膜；高精度刚性晶格（`>= 6` 内点、平均误差 `<= 2.5px`）自动补齐边缘截断和反光处格点。
- **防误检 & 尺寸无损**：方差过滤消除平坦纯色区假 `1.000` 匹配；`SimpleLama` 在整个批处理及网页双 Tab 间全程常驻复用，多处相距较远的水印会自动拆分为各自独立的 `512×512` 局部裁剪（避免合成超大 4K 包围框拖慢推理），配合 `BORDER_REPLICATE` 补齐至 8 的倍数，推理后仅贴回 `mask > 0` 像素。
- **浏览器补刀工作台 (`fix_missed_gui.py` v2.0)**：既可独立启动也可嵌入 `batch_web.py`。支持左右侧边栏拖拽调宽（双击分隔条恢复默认）、各分组卡片折叠（状态自动记忆）、滑块数值直接输入精调、外扩画布边界对齐截断水印、滚轮缩放平移、盖章/笔刷/橡皮擦/矩形/抓手工具、**「+ 上传单张图片」**（支持拖拽图片到画布直接修图）与 **「下载」**（不污染 `output/` 目录）、**「+ 框选存模板」**（从原图现框提取透明 RGBA 模板存入 `stamps/` 并立即选中盖章）、**左侧列表轻量增量同步**（`/api/sync`，仅追加新图并按文件变更刷新对应单张缩略图，不冲掉当前画布未保存编辑）、队列批量修补、分屏/按住原图对比、撤销/重做及自动匹配尺寸/角度。

## 仓库结构

```text
watermark_remover/
├── batch_web.py                # 统一网页工作台（批量处理 + 手动补刀双 Tab，共享 LaMa）
├── start_batch_web.bat         # Windows 一键双击启动脚本
├── tools/
│   ├── remove_watermark_batch.py   # 批处理核心与 CLI（OpenCV + LaMa + 可选 VLM）
│   ├── auto_discover_stamps.py     # VLM 冷启动自动发现、聚类并提取透明模板
│   ├── merge_stamps.py             # 多图对齐融合提取透明 RGBA 模板
│   └── fix_missed_gui.py           # 浏览器补刀工作台 v2.0（可独立运行或挂载于 /fix/）
├── docs/
│   └── commands.md             # 常用命令速查
├── README.md                   # 英文说明文档
├── README_zh.md                # 中文说明文档
├── requirements.txt            # 依赖清单
├── AGENTS.md                   # 仓库协作规范
├── LICENSE                     # MIT
└── .gitignore                  # 已忽略所有本地图片/模板/调试图/模型权重
```

以下目录仅在本地使用，已被 `.gitignore` 忽略，**不会被提交**：

- `input/`：待处理的原始图片（支持子目录）
- `stamps/`：水印模板 PNG/JPG（优先放融合/提取后的透明 RGBA PNG）
- `raw_stamps/`：供 `merge_stamps.py` 融合的多张不同背景水印截图
- `output/`：仅存放处理后的纯图片
- `debug/`：开启 `--debug` 时的检测框与模板提取可视化图，以及 `_unmatched.txt`、`_review.txt`

## 安装依赖

基础依赖（必需）：

```bash
pip install -r requirements.txt
```

推荐安装 `simple-lama-inpainting`（修补质量远好于 OpenCV Telea）：

> [!NOTE]
> `simple-lama-inpainting` 依赖 `torch.jit.load`，在 PyTorch 2.16+ 中已被移除。请使用 `torch<=2.15.0`：
>
> ```bash
> pip install "torch<=2.15.0" simple-lama-inpainting
> ```

未安装 LaMa 时程序会自动回退到 OpenCV Telea（也可手动指定 `--cleanup telea`）。

## 快速开始

### 1. 启动统一网页工作台（推荐）

```bash
python batch_web.py
# Windows 也可直接双击 start_batch_web.bat
```

浏览器打开 `http://127.0.0.1:8766/` 后即可：
- 顶部一键切换 **「批量处理 | 手动补刀」** 双 Tab（单端口，共享同一份 `SimpleLama` 实例）；
- 顶部点击 **「EN / 中文」** 切换中英界面（同步生效到补刀 Tab）；
- 随时点击顶部 **刷新图标按钮** 重新扫描 `input/`、`output/`、`stamps/` 并刷新缩略图缓存；每个目录输入框旁均配有 **文件夹浏览图标按钮**（弹出系统文件夹选择框）与常驻状态指示（显示当前图片/模板数量，或提示目录不存在、未创建、非目录、模板读取失败）；
- 在「水印模板」卡片点 **「🤖 自动发现」** 用 VLM 冷启动提取新模板；单击任意模板卡片可预览原图大图（支持棋盘格/深底/浅底背景切换、`←`/`→` 切换上下张、快捷禁用/启用/删除及直达重复组）；悬停任意模板卡片可点击左上角 **禁用**（`⊘`）或点击 **「已禁用」** 重新启用，也可点击 **「全部禁用 / 全部启用」** 一键切换（不删除文件，跳过主动比对与 VLM 提示词，状态持久化在 `.workbench_config.json`；自动发现与 VLM 自动保存模板查重时会跳过禁用文件，若图片中再次出现该水印且符合抓取条件仍会自动生成新的模板文件）；自动按紧致包围盒聚类疑似重复模板并显示彩色 `G# ×N` 角标，提供 **「仅看重复」** 筛选、**「重复组聚合」** 排序及 **「整理重复」** 弹窗（每组默认保留最优，支持一键禁用其余或确认后删除其余）；支持按名称（自然序）、占比百分比、修改时间、启用/禁用状态或重复组排序（选择自动持久化）；支持左右拖拽左侧边栏分隔条调整宽度（双击恢复默认），点击任意分组标题或其折叠箭头按钮可折叠/展开（状态自动记忆）；
- 在 VLM 卡片内直接常驻调整 `思考模式`、`Think Budget`、`Max Tokens`、`Temperature`、`整图最长边`、`超时`、`图像编码格式` 或自定义附加 JSON（需要收起时可直接点击卡片标题折叠）；
- 结果画廊支持按 **完成顺序**（默认）或与文件资源管理器一致的自然文件名顺序（**名称 A→Z / Z→A**，选择自动持久化到 `.workbench_config.json`）排序；点击结果卡片打开分屏对比弹窗（分段式 **对比 / 成品 / 原图 / 调试** 切换 + **关闭图标按钮**），可点 **「↻ 重跑」** 使用左侧当前参数与启用模板从 `input/` 原图单独重跑本张（若模板命中但掩膜为 `0px` 会明确警告提示；**批处理运行时支持插队优先执行**，通过共享 LaMa 锁与让渡机制尽快完成并跳过队列中同文件重复写入），或点 **「↻ AI 重跑」** 跳过模板直接走 VLM 重跑本张；遇到误消图可点 **「恢复原图」**（二次确认后用 `input/` 同名原图替换 `output/` 成品），或点 **「补刀 →」** 直接跳转补刀并定位到该图片（也可在左侧 AI 检测卡片勾选 **「只用 AI 检测」** 让整批直接走 VLM，而不改动现有模板启用/禁用状态）。

### 2. 准备水印模板（三选一）

- **VLM 零截图冷启动发现**：

```bash
python tools/auto_discover_stamps.py --sample 24
python tools/auto_discover_stamps.py --unmatched-file ./debug/_unmatched.txt --sample 30 --save-crops
python tools/auto_discover_stamps.py --auto-run
```

- **补刀台现框现存**：在「手动补刀」Tab 点击 **「+ 框选存模板」**，拉琥珀色虚线框住新水印并输入名称，即可提取透明 PNG 存入 `stamps/` 并自动切换为当前盖章。
- **杂乱背景多图融合 (`merge_stamps.py`)**：

```bash
python tools/merge_stamps.py ./raw_stamps -o ./stamps/new_wm.png --save-core
```

> 建议只在 `stamps/` 放完整版 `new_wm.png`，不要同时放入 `*_core.png`。如果残余噪点较多，可适当调高 `--thr`（默认 `0.18`，如 `--thr 0.22`）。

### 3. 命令行批处理

```bash
# 零参数运行（默认断点续跑，自动跳过 output/ 已完成文件）
python tools/remove_watermark_batch.py

# 开启调试图 + 未匹配原样复制 + VLM 检测所有叠加文字（关闭思考加速定位）+ 自动验收复修
python tools/remove_watermark_batch.py --debug --copy-unmatched \
  --vlm-url http://127.0.0.1:8080/v1/chat/completions \
  --vlm-model basalt-model \
  --vlm-think-mode off \
  --vlm-max-tokens 1024 \
  --vlm-verify
```

常用参数一览：

| 参数 | 说明 |
| --- | --- |
| `--overwrite` | 强制重跑并覆盖 `output/` 中的已有文件 |
| `--copy-unmatched` | 将未匹配原图按原格式与字节复制到 `output/` |
| `--multi-stamp` | 单张图内同时叠加多种不同水印模板 |
| `-t "文案A,文案B"` | 暂无截图模板时使用系统字体渲染兜底 |
| `--mode inpaint \| auto` | `inpaint`（默认，搭 LaMa 最稳）或 `auto`（先逆混合） |
| `--cleanup lama \| telea \| none` | 选择修补后端 |
| `--lama-device auto\|cuda:0\|cuda:1\|cpu` | 本地 LaMa 计算设备（`auto` 自动优先显卡显存；网页端自动枚举每张显卡如 `cuda:0`、`cuda:1`，并持久化到 `.workbench_config.json`） |
| `--vlm-url` / `--vlm-model` | OpenAI 兼容 VLM 接口地址与模型名 |
| `--vlm-concurrency` | 最大并发 VLM 请求数（默认 `1`，范围 `1–32`；需服务端支持并发如 llama.cpp `--parallel` / vLLM），同时适用于批处理、验收复修与模板自动发现 |
| `--vlm-think-mode auto\|off\|on` | 控制 `chat_template_kwargs.enable_thinking` |
| `--vlm-think-budget -1\|0\|N` | 控制 `reasoning_budget`（`-1` 不传，`0` 关闭思考，`>0` 上限 token） |
| `--vlm-max-tokens` / `--vlm-temperature` | 最大输出 token（默认 `1024`）与采样温度（默认 `0.0`） |
| `--vlm-max-side` | 送入 VLM 的整图最长边（默认 `1600`，填 `0` 不缩放传原图尺寸） |
| `--vlm-img-format` / `--vlm-jpeg-quality` | VLM 图像编码格式（`jpg` 或无损 `png`）及 JPEG 质量（默认 `90`） |
| `--vlm-extra-json '{"top_p":0.9}'` | 向 VLM 请求体合并自定义 JSON 字段 |
| `--vlm-save-stamps` | VLM 检出干净均匀底新水印时自动提取透明模板存入 `stamps/`（自动查重并热加载） |
| `--vlm-verify` | 修补后局部验收，发现残留自动扩框重试一次，仍残留写入 `debug/_review.txt` |

### 4. 独立启动浏览器补刀工作台

```bash
python tools/fix_missed_gui.py
python tools/fix_missed_gui.py ./output/photo.png --stamp ./stamps/example_stamp.png
python tools/fix_missed_gui.py ./input/photo.jpg --save-copy --cleanup telea
```

## 断点续跑与常见问题

- **支持断点续跑吗？** 默认支持。只要 `output/` 中已存在对应的成品 PNG（或开启 `--copy-unmatched` 时已存在原样复制文件），重跑时会直接跳过。
- **中途停止会怎样？** 点击「停止任务」会安全处理完当前图片再停，不会产生半截文件。需注意 `_unmatched.txt` 和 `_review.txt` 在批处理正常结束时写出；如果之后新增了模板想重扫此前被跳过的文件，需先删除对应的旧输出/复制件或勾选 `--overwrite`。
- **提示 `WinError 10061`？** 本地 VLM 服务（如 `http://127.0.0.1:8080`）未启动或端口不一致，启动后可在网页点「测试连接」确认。
- **什么时候建议关闭思考（`Think Mode = off` / `Think Budget = 0`）？** 定位框任务一般不需要长思维链，关闭或限制思考预算可大幅提速并避免 `max_tokens` 被思考内容耗尽导致 JSON 截断。

## License

[MIT](LICENSE)
