# psl_comfyui_utilities

个人用的 ComfyUI 自定义节点合集 / A personal collection of ComfyUI custom nodes.

所有节点均为 V3 节点（`comfy_api.latest` 的 `io.ComfyNode`），只依赖 ComfyUI 自带能力与 PyTorch，无额外第三方依赖。唯一例外：Video Combine (Memory) 与 RTX Chunked Upscale Video Combine 依赖外部 ffmpeg 子进程（非 Python 依赖），按「节点 `ffmpeg_path`（若填写）→ PATH → imageio-ffmpeg 内置二进制」的顺序查找。
All nodes are V3 nodes (`io.ComfyNode` from `comfy_api.latest`). They rely only on what ships with ComfyUI plus PyTorch — no extra third-party dependencies. The one exception: Video Combine (Memory) and RTX Chunked Upscale Video Combine use an external ffmpeg subprocess (not a Python dependency), resolved in the order the node's `ffmpeg_path` (when set) → PATH → imageio-ffmpeg bundled binary.

---

## 安装 / Installation

把本目录放进 `ComfyUI/custom_nodes/` 后重启 ComfyUI。
Drop this folder into `ComfyUI/custom_nodes/` and restart ComfyUI.

在节点搜索框里输入 `psl` 或 `personal` 可以一次性筛出本包全部节点。
Typing `psl` or `personal` in the node search box filters out every node in this pack at once.

---

## 节点一览 / Node Overview

| 节点 Node | 一句话作用 / What it does |
| --- | --- |
| [Deep VRAM Cleanup](#deep-vram-cleanup) | 手动清显存/内存：清节点缓存、卸载模型、归还内存，节点上直接看诊断 |
| [Memory Monitor Start / End](#memory-monitor-start--end) | 工作流首尾成对使用：系统级内存/显存曲线 + 最近 3 次日志，后台采样 |
| [Audio Harshness Suppressor](#audio-harshness-suppressor) | ⚠️ 实验性：只在真正刺耳的那几帧压高频，整条轨道不闷（效果尚未调好） |
| [Audio A/B Compare](#audio-ab-compare) | 两路音频合成一条左右分声道，戴耳机同时 A/B 对比 |
| [Audio Styler](#audio-styler) | 预设风格化整条音频（电影感/现实/磁带/电话/Lo-fi），强度可调 + 节点内波形与实时试听 |
| [Any Switch](#any-switch) | 可视化多路开关，勾选第几路输出第几路，或每趟随机一路 |
| [MiniMax H3 AV LoRA Stack](#minimax-h3-av-lora-stack) | 给 H3 音视频模型叠 8 路 LoRA，每路各自调音频/视频权重 |
| [MiniMax H3 Attention Output Stream](#minimax-h3-attention-output-stream) | 二采省显存：attention out_proj 按 chunk 写回残差，不再物化完整投影结果 |
| [MiniMax H3 Seam Guide](#minimax-h3-seam-guide) | 二采接缝：上一段 latent 尾部按 frame_idx 钉进本段，不 decode/re-encode |
| [Aspect Ratio Selector](#aspect-ratio-selector) | 画布上拖矩形选宽高比，按总像素数算出整数 W×H |
| [Model Reroute (Step LoRA Switch)](#model-reroute-step-lora-switch) | 采样中途热切换 LoRA 分支，前段用 A 后段用 B |
| [LoRA Step Schedule (Bypass)](#lora-step-schedule-bypass) | ⚠️ 实验性：每一步给 LoRA 不同强度；曲线/手填列表 + 节点内可拖动曲线 |
| [Value Curve (Array String)](#value-curve-array-string) | 拖动曲线生成数值序列，输出纯数组字符串（无方括号） |
| [Mask Paint Output](#mask-paint-output) | 预览底图、在其上画遮罩，成对输出 IMAGE + MASK |
| [Persistent Output](#persistent-output) | 三槽位记住前几趟运行的图/音频，断线后仍可复现做对比 |
| [Refreshable Text Box](#refreshable-text-box) | 文本框自动刷新显示上游文本，且不污染运行缓存 |
| [CLIP Text Encode (Cached)](#clip-text-encode-cached) | 文本编码结果按 (CLIP, 文本) 缓存，上游重跑但文本没变时不再重编码 |
| [MOSS-Image Prompt Weight (Presets)](#moss-image-prompt-weight-presets) | 预设短语列表合并进正面提示词并逐 token 加权，改权重不重编码 |
| [MiniMax H3 Image Prompt Weight (Presets)](#minimax-h3-image-prompt-weight-presets) | H3 Image 的预设短语逐 token 加权，支持空图早期条件与编辑参考图，改权重不重编码 |
| [Image Container (6 Outputs)](#image-container-6-outputs) | 图片池 + 点选排序（多选/单选/顺序单选），输出 6 路单图与 1 个 batch |
| [Text Container (6 Outputs)](#text-container-6-outputs) | 文本按分隔符切条 + 点选（多选/单选/顺序），输出 6 路字符串，刷新不污染缓存 |
| [Video Combine (Memory)](#video-combine-memory) | 帧+音频直接在内存合成 MP4 不落盘（NVENC 加速引擎），合并/落盘接官方节点 |
| [Advanced Video Match V2 (PSL)](#advanced-video-match-v2-psl) | 对齐前后两段视频的色差：参考尾帧锚点 + Oklab 稳健匹配 |

---

## 节点说明 / Node Reference

### Deep VRAM Cleanup

`nodes/deep_vram_cleanup.py` · `ui/deep_vram_cleanup.js` · 分类 Category：`utils/VRAM`

**中** —— 手动内存/显存清扫节点。勾选开关决定它做哪些事：清全部节点缓存、只清指定来源节点的缓存、卸载模型（含连带断开的模型）、`empty_cache`、裁剪 CUDA 池、清理游离张量。列表末尾的 `show_diagnostics`（默认关）控制是否采集并显示诊断文本框；关闭时完全不查询（不扫堆统计 tensor、不扫执行缓存、不做 source 的干跑估算），面板也不显示任何内容——无论清理开关是否开启、是否真的清理过。它是输出节点，可以直接选中它单独按 Run，也可以串在链路里当透传。
注意三点：① `clear_source_node_cache` 开启时前端会自动让本节点每次强制重跑，否则命中缓存就被跳过、清理不生效；② 只连了来源节点、没开定向清理开关且开了 `show_diagnostics` 时是**干跑**，只在诊断里统计各来源能释放多少缓存，不删任何东西；③ `purge_orphan_tensors` 会遍历全部 gc 对象拆 CUDA 张量，重且可能影响其他节点的内部状态，不确定就别开。系统内存归还那部分依赖 Windows 工作集修剪，其他平台会自动跳过。

**EN** — A manual VRAM/RAM janitor node. Toggles decide what it actually does: clear all node cache, clear only selected source nodes' cache, unload models (optionally including disconnected ones), `empty_cache`, trim the CUDA pool, purge orphan tensors. The trailing `show_diagnostics` toggle (off by default) controls whether the on-node diagnostics box is collected and shown; when off, no diagnostic query runs (no heap scan for tensors, no execution-cache scan, no source dry-run) and the panel shows nothing — regardless of cleanup toggles or whether anything was cleaned. It's an output node, so you can run it alone or leave it inline as a passthrough.
Three things worth knowing: (1) when targeted cache clearing is on, the front end auto-increments a nonce so this node really re-runs — a cache hit would otherwise skip the side effects entirely; (2) connecting cache sources *without* enabling the clearing toggle (and with `show_diagnostics` on) gives you a **dry run** that only measures how much each source could release; (3) `purge_orphan_tensors` walks every gc-tracked object detaching CUDA tensors — slow, aggressive, and it can disturb other nodes' state, so leave it off unless you know why you need it. The RAM-return step uses a Windows working-set trim and is skipped on other platforms.

---

### Memory Monitor Start / End

`nodes/memory_monitor.py` · `nodes/memory_monitor_core.py` · `nodes/system_memory.py` · `ui/memory_monitor.js` · 分类 Category：`utils/monitor`

**中** —— 成对使用的系统级监控：Start 放在工作流开头（Any 直通），End 放在结尾（Any 直通、输出节点）。**两个节点本身都是纯透传，不在 execute() 里做副作用，因此不会改变缓存签名，也不会让下游缓存失效。** Start 的 `interval`/`max_duration_min` 在节点前端面板里设置（存 `node.properties`，**不进 prompt**）；前端在 prompt 的 `execution_start` 读取面板值并调用 `/psl/memory_monitor/start`，在 `execution_success`/`execution_error`/`execution_interrupted` 调用 `/psl/memory_monitor/stop`。后台线程按 `interval` 秒记录整机物理内存、commit、NVIDIA GPU 专用/共享显存；End 节点内画两张曲线（上：系统内存，下：显存；纵轴为绝对 GB，虚线为各自上限），悬浮面板显示四组 GB 与百分比。数据来自 Windows `GlobalMemoryStatusEx` + PDH + DXGI，统计的是**所有进程**，不是只统计 ComfyUI。日志以 JSONL 落在 `user/psl_memory_monitor/`，最多保留最近 3 次；End 的下拉可回看这 3 次，刷新/重启后仍可看。异常/中断没走到 End 时，采样线程最多跑 `max_duration_min` 分钟自动收尾并保存部分日志。API 调用不会自动触发监控，需要显式调用 start/stop 路由。commit 与共享显存仅 Windows 有数据。Start/End 的内嵌面板都跟随节点高度缩放：Start 参数面板铺满节点、说明贴底；End 的两张图按剩余高度分配，节点缩小时图表压缩而不是溢出节点。只有显式拖动节点才会改变尺寸，加载工作流时保留保存的尺寸。

**EN** — A paired system-wide monitor: Start at the head of the chain (Any passthrough), End at the tail (Any passthrough, output node). **Both nodes are pure passthroughs with no side effects in execute(), so they do not change the cache signature or invalidate downstream caches.** Start's `interval`/`max_duration_min` live in a frontend panel (`node.properties`, **never in the prompt**); the frontend reads them on `execution_start` and calls `/psl/memory_monitor/start`, then calls `/psl/memory_monitor/stop` on `execution_success`/`execution_error`/`execution_interrupted`. A background thread records system physical RAM, commit, and NVIDIA dedicated/shared VRAM every `interval` seconds; End renders two stacked charts (system memory / VRAM) with absolute GB axes (dashed lines mark each capacity) and a hover crosshair showing GB and percentages. Data comes from Windows `GlobalMemoryStatusEx`, PDH and DXGI and covers **all processes**, not just ComfyUI. JSONL logs live in `user/psl_memory_monitor/`, keeping the latest three runs; End's dropdown can replay them after a reload/restart. If the workflow errors/interrupts before End, the sampler auto-stops after `max_duration_min` minutes and saves a partial log. API callers must call the start/stop routes explicitly. Commit and shared VRAM are Windows-only. Both embedded panels follow the node height: the Start parameter panel fills the node with its note pinned to the bottom, and End's two charts share the remaining height and compress instead of overflowing when the node shrinks. Only an explicit node resize changes the size; loading a workflow keeps the saved node size.

---

### Audio Harshness Suppressor

`nodes/audio_filter/` · 分类 Category：`audio/filter`

> ⚠️ **实验性节点，效果尚未调好 / Experimental — not tuned to a satisfactory result.**
> 目前没有可靠的调参办法：判别量在真实素材上分不开「刺耳段」与「正常人声」，默认参数取的是**不把事情弄坏**的一组，不是**能解决问题**的一组。
> No reliable tuning procedure exists yet — the decision value cannot separate genuinely harsh passages from ordinary vocals on real audio, so the defaults are chosen to avoid damage, not to fix the problem.

**中** —— 处理音频里扎耳朵的高频：齿音嘶声、镲片飞溅、过亮的"存在感"。它不是静态 EQ：逐帧比较目标频段与全谱的能量密度，只在频段真正突出的那些瞬间施加衰减，齿音之间的元音基本不动。因为判据是比值，与输入音量无关，`sensitivity_db` 不需要逐素材重标。可调频段上下限、触发阈值、最深衰减、attack/release 与干湿比。详细原理、默认值的实测依据和**已知失效模式**（非谐波伪影类问题不在能力范围内）见 [`nodes/audio_filter/README.md`](nodes/audio_filter/README.md)。

**EN** — Tames harsh high frequencies: sibilance, cymbal splash, over-bright "presence". It is deliberately not a static EQ: it measures band-vs-full-spectrum energy density per STFT frame and attenuates only in the moments where the band actually pokes out, so the material between the harsh hits stays put. The decision value is a ratio, hence level-independent, so `sensitivity_db` doesn't need recalibrating per file. Exposed: band low/high edges, trigger threshold, max reduction, attack/release, wet-dry mix. The sub-README documents the detection principle, how the defaults were measured, and a **known failure mode** (non-harmonic artefacts are out of scope).

---

### Audio A/B Compare

`nodes/ab_audio_compare.py` · 分类 Category：`audio/compare`

**中** —— 把两路音频合成一条左右分声道的对比音频：A 进左耳、B 进右耳，同一副耳机就能同时听两路做对比，不必来回切播放。核心已有的 `JoinAudioChannels` 在这个场景不合适（只收 mono、会把长边裁短、也不带预览），所以本节点自己实现：采样率不同时只把**较慢的一路上采样**到较快的一路（只升不降，不引入有损处理）；长度不同时短的一路**尾部补静音**而不裁剪——哪边先结束本身就是对比信息；多声道输入按均值下混；**不做响度匹配**，因为音量差也是对比对象。`swap_channels` 可以左右换边复听，用来排除人耳左右灵敏度差异带来的错觉。节点自带播放器，输出也能接 SaveAudio 存文件。

**EN** — Merges two audio signals into one split-channel file: A to the left ear, B to the right, so you can audition both at once on the same headphones instead of flipping between plays. The built-in `JoinAudioChannels` doesn't fit this job (mono-only, truncates the longer side, no preview), so this node does it itself: when sample rates differ only the **lower-rate side is upsampled** toward the higher one (never downsampled — lossy processing would contaminate the comparison); when lengths differ the shorter side is **padded with silence** rather than cropped, since which one ends first is itself comparison information; multichannel input is averaged down; and **no loudness matching**, because a volume difference is also part of what you're comparing. `swap_channels` flips L/R so you can re-listen and rule out your ears' own left/right bias. Ships with an on-node player, and the output can go straight into SaveAudio.

---

### Audio Styler

`nodes/audio_styler/` · `ui/audio_styler.js` · 分类 Category：`audio/style`

**中** —— 按预设给整条音频"调味道"：`cinematic`（电影感：低切、8k 空气感、轻压缩、1.8s 大厅尾音）、`realism`（写实：轻低频、0.18s 短房间反射）、`retro_tape`（磁带：软饱和、9k 低通、0.9Hz 抖晃）、`telephone`（300–3400Hz 电话频带 + 重度压缩）、`lofi`（8bit 位深压缩、5k 低通、黑胶底噪）。每个预设是一个"性格"，`intensity` 从**中性**（20Hz–20kHz、无压缩、无伪影）对数插值到该预设的全强度——上一轮试听里"效果强过头"的问题就是往 0 拉；`reverb`（混响量，衰减长度与色彩随预设）、`saturation`（单位增益 tanh 软饱和，只压峰值不抬小信号）、`tone`（±6dB 明暗倾斜）、`loudness_db`（处理后信号的 RMS 目标，峰值经 ≈-0.5dBFS 软限幅）是四个绝对量，`mix` 是总干湿比，`mix=0` 严格透传原声。全程纯 PyTorch：STFT 频域 EQ、帧率包络的宽带压缩、FFT 分块卷积混响（合成 IR）、分数延迟抖晃、位深量化、带限底噪、RMS 归一，不依赖 ffmpeg。
节点内嵌面板（`ui/audio_styler.js`）：上半画原声、下半画处理后波形（后端每次执行随 ui 负载下发 512 桶/声道 min-max 峰值），可分别播放两版做 A/B；「实时试听」用 Web Audio 按与后端 `derive_params` 镜像的同一套公式在浏览器里处理原声并循环播放，拖动滑条即时生效——这是近似实现，供调参手感用；试听端会先用 OfflineAudioContext 离线渲染整条湿声链、实测 RMS 并把监听电平对齐到 `loudness_db` 目标（干声不缩放，与后端一致）。最终音频以节点输出为准。已知限制：响度用 RMS 而非 LUFS 真积分；混响为合成 IR（非真实冲激响应）；预览与后端在某些音色细节（如卷积、压缩检测）上存在差异。预设与六个滑条全部内嵌在节点面板里（原生 widget 被隐藏，但值照常写回 prompt），参数不变时正常命中 ComfyUI 缓存、本节点不重跑；面板会把最近一次执行结果存到 localStorage，刷新页面后可恢复波形（temp 文件被清理时播放会提示重跑）。15 秒音频在 CPU 上约 0.1–0.3 秒。

**EN** — Styles a whole track from presets: `cinematic` (low-cut, 8k air, gentle compression, 1.8 s hall tail), `realism` (slight low bump, 0.18 s room), `retro_tape` (soft saturation, 9k low-pass, 0.9 Hz wow), `telephone` (300–3400 Hz band + heavy compression), `lofi` (8-bit crush, 5k low-pass, vinyl hiss). Each preset is a character and `intensity` interpolates from **neutral** (20 Hz–20 kHz, no compression, no artefacts) up to its full strength — the remedy for the "effects are too strong" problem from the listening pass is simply pulling it toward 0. `reverb` (amount; decay length and colour come from the preset), `saturation` (unity-gain tanh soft saturation — peaks bend, quiet parts keep their level), `tone` (±6 dB tilt) and `loudness_db` (target RMS of the processed signal, peaks rounded by a ≈ -0.5 dBFS soft limiter) are absolute amounts; `mix` is the overall dry/wet and `mix=0` passes the original through exactly. Everything is plain PyTorch — STFT-domain EQ, frame-rate broadband compression, chunked FFT-convolution reverb with synthetic IRs, fractional-delay wow, bit-depth quantisation, band-limited hiss and RMS normalisation — no ffmpeg.
The in-node panel (`ui/audio_styler.js`) draws the input waveform on top and the processed one below (the back end ships 512 min/max buckets per channel with every run's UI payload) and can play either version for an A/B listen. "Live audition" runs the input through a Web Audio chain that mirrors `derive_params` one-to-one and loops it, so moving a slider is audible immediately — an approximation for dialling things in. Before playback it renders the wet chain through an OfflineAudioContext, measures the RMS and aligns the monitoring level to the `loudness_db` target, leaving the dry signal unscaled exactly like the back end; the node output is the final word. Known limits: loudness is RMS rather than integrated LUFS; the reverb is a synthetic IR; the preview and the back end differ in tone details (convolution, compression detection) by ear. The preset pills and all six sliders live inside the node panel (native widgets are hidden but still write their values into the prompt), so unchanged settings hit ComfyUI's cache normally and the node does not re-run. The panel keeps the last result in localStorage and restores the waveform after a page reload (playback warns to re-run if the temp files were cleaned). A 15-second clip takes about 0.1–0.3 s on CPU.

---

### Any Switch

`nodes/any_switch.py` · `ui/any_switch.js` · 分类 Category：`utils/switch`

**中** —— 可视化多路开关：面板里勾选第几路就输出第几路（单选），一个都不选则输出 None。输入是 Any 类型的可增长列表，连满会自动长出下一个输入口（最多 10 路）。`mode` 切到 random 后每次运行随机挑一路输出——随机发生在**前端排队时**，会写进 prompt 从而改变缓存签名，因此本节点和下游每次都真正重跑，这正是随机模式要的语义；后端只在 selection 无效时兜底随机一次。列表里每行的条目名可以**双击原地改名**（回车确认、Esc 取消、留空恢复默认名）：名字存 `labels_json` 隐藏 widget，只随工作流文件持久化、不进 prompt，因此改名不会让下游缓存失效。面板高度随条目数自动增减（恒留 10px 余量），列表不会出现滚动条，多路时也不必手动把节点拉长。选中的那一路和模式都是普通 widget，随工作流文件持久化。**下游需要容忍 None。**

**EN** — A visual multi-way switch: tick the Nth slot in the panel and that slot is output (single-select); tick nothing and you get None. Inputs are an autogrowing Any list that adds a slot as soon as you fill it (up to 10). In `mode=random` each run picks one connected input at random — the draw happens **in the front end at queue time**, so it lands in the prompt, changes the cache signature, and genuinely re-runs this node and everything downstream, which is exactly the semantics random mode needs. The back end only falls back to its own draw when the selection value is unusable (e.g. the API path with no front-end script). Every row's entry name is **double-click renameable** (Enter commits, Esc cancels, empty restores the default): names live in the hidden `labels_json` widget, which is saved with the workflow file but kept out of the prompt, so renaming never invalidates a downstream cache. The panel grows and shrinks with the entry count (always 10px of slack), so the list never scrolls and there is no need to stretch the node by hand. Both the picked slot and the mode are plain widgets, so they persist with the workflow. **Downstream nodes must tolerate None.**

---

### MiniMax H3 AV LoRA Stack

`nodes/h3_av_lora.py` · 分类 Category：`MiniMax-H3/LoRA`

**中** —— 给 MiniMax H3 音频+视频扩散模型一次加载最多 8 路 LoRA，每路除了常规 `strength` 之外还有独立的 `audio_weight` 与 `video_weight`，可以把某路 LoRA 的影响偏向音频 token、偏向视频 token，或者两路等权。`loaded_info` 输出逐路的合并/运行时模块数、被跳过的文件、形状不匹配、不支持的变体等诊断信息（这些情况都按警告处理而非报错）。非平凡行为：`merge_mode` 控制权重合并策略，默认 `merge`：等权 LoRA 走标准 `add_patches` 全量合并；分权 LoRA 先按 `video_weight` 合并进权重（视频/条件行占序列绝大多数），运行时只对权重有差异的 token 行（通常只有几百个音频行）做残差修正，多路叠加不再产生全量逐模块 forward 开销。注意 INT8/FP8 量化层合并时会用重算 scale 把整层重量化：实测新量化抖动约 0.45 量化步长 RMS（与 int8 本身量化噪声同量级），弱 LoRA（delta 小于约 1 个量化步长）的增益会被稀释，必要时用更高 strength 重新校准。`auto` 逐模块判断：量化层留在运行时注入、只合并 bf16/fp16 层（画质优先）；`runtime` 完全不合并，与优化前逐模块注入逐位一致，可用同种子复现旧图。`keep_lora_on_gpu` 打开后 LoRA 权重缓存在显存（约 LoRA 大小的 bf16 占用），省掉每步重新上传；默认关闭。`token_refiner` 等非 block 的共享模块 key 归为全局项，不受 `audio_weight` 影响。输入不是 H3 模型（缺 `diffusion_model.blocks`）会直接报错；`chunks` 需要与 SolAttn 的 "MiniMax H3 Chunk FeedForward" 设置保持一致。

**EN** — Loads up to 8 LoRAs onto a MiniMax H3 audio+video diffusion model at once. Besides the usual `strength`, every slot carries its own `audio_weight` and `video_weight`, so a LoRA can be biased toward audio tokens, toward video tokens, or kept balanced across both. `loaded_info` returns a per-LoRA diagnostic string: merged/runtime module counts, skipped files, shape mismatches, unsupported variants, final wrap stats — those are reported as warnings rather than raised. Non-obvious behaviour: `merge_mode` picks the merge strategy; the default is `merge`. With it, equal-weight LoRAs take the standard fully-merged `add_patches` path; a modality-split LoRA is first merged at its `video_weight` (video/condition rows dominate the packed sequence) and only the rows whose weight differs — typically a few hundred audio rows — are corrected at runtime, so stacking several LoRAs no longer pays a full per-module forward cost. Beware INT8/FP8 checkpoints: merging requantizes the whole layer with a recalculated scale; measured dither is ~0.45 quantization step RMS (comparable to the int8 quantization noise itself) and LoRA deltas below ~1 step get diluted, so higher strengths may be needed. `auto` decides per module — quantized layers stay on runtime injection, only bf16/fp16 layers merge (quality first); `runtime` disables merging entirely and reproduces the pre-optimization output bit-for-bit, so old seeds still match. `keep_lora_on_gpu` caches the LoRA tensors in VRAM (~the LoRA size in bf16) so steps stop re-uploading them; off by default. Shared non-block keys such as `token_refiner` are applied globally and are not affected by `audio_weight`. A non-H3 input (no `diffusion_model.blocks`) is a hard error. `chunks` must match SolAttn's "MiniMax H3 Chunk FeedForward" setting.

---

### MiniMax H3 Attention Output Stream

`nodes/h3_stream_attention.py` · 分类 Category：`MiniMax-H3/optimization`

**中** —— H3 官方稀疏注意力已经流式 qkv，但仍会把完整 attention 输出和完整 `out_proj` 结果物化后再加回残差。这个伴生节点不替代官方 `Model Sparse Attention`，只补 block 级的两处接缝：`block.forward` 用 contextvar 记录当前残差流和 gate，`attn.out_proj.forward` 读到 context 后按 `out_chunk` 逐块投影，并立刻用该段 gate `addcmul_` 写回残差。这样完整的 `[tokens, hidden]` 投影结果不再分配；attention 本身的 `[tokens, 7168]` 输出仍在，若要连它一起省需要改 kernel。粗估省下的是 `tokens × hidden × 2B`：15s/1024×1888 约 2.2GB，15s/2560×1440 约 4.1GB，15s/4K 约 9.4GB。`out_chunk` 默认 8192，越大越快、越小峰值越低。`release_h` 打开后，在官方 sparse producer 的最后一趟 qkv 结束后、`sol_attn_chunked` 分配完整 attention 输出之前，释放 normed block 输入 `h`（约 `tokens × 5376 × 2B`），默认关；它只对官方稀疏闭包生效，识别不到时自动走普通路径。和官方 `Model Sparse Attention`、`Model Attention Backend`、`MiniMax H3 Chunk FeedForward`、官方权重级 LoRA 兼容；不建议和会包装 attention 输出张量的运行时补丁（例如 H3 AV LoRA Stack 的 runtime 注入）叠加。放在官方稀疏节点之后；若仍用 Low VRAM Attention，放在它之后或直接删掉它。`verbose` 打印打了多少个 block，并在采样时额外打印首次是否真的走了 out_proj 流式、或首次回退到完整 attention 输出；每个模型只各打一条，不刷每步日志。

**EN** — H3's official sparse path already streams qkv, but it still materializes the full attention output and the full `out_proj` result before the residual add. This companion node does not replace the official `Model Sparse Attention`; it patches only two H3 block seams: `block.forward` records the current residual stream and gate in a contextvar, and `attn.out_proj.forward` projects token chunks and immediately `addcmul_`s each chunk into the residual with the segment's gate. The full `[tokens, hidden]` projection is never allocated. The attention `[tokens, 7168]` output itself remains; removing that needs a kernel change. Expected saving is roughly `tokens × hidden × 2B`: about 2.2GB for 15s/1024×1888, 4.1GB for 15s/2560×1440, and 9.4GB for 15s/4K. `out_chunk` defaults to 8192; larger is faster, smaller lowers the peak. `release_h` drops the normed block input `h` (about `tokens × 5376 × 2B`) after the official sparse producer's last qkv pass and before `sol_attn_chunked` allocates the full attention output; it is off by default, requires the official sparse closure, and falls back to the normal path when that closure is not recognized. It works with the official `Model Sparse Attention`, `Model Attention Backend`, `MiniMax H3 Chunk FeedForward`, and weight-level official LoRAs. Do not stack it with runtime patches that wrap the attention output tensor (for example the H3 AV LoRA Stack runtime path). Place it after the official sparse node; if you still use Low VRAM Attention, place it after that node or remove Low VRAM Attention. `verbose` logs the patched block count plus one line on the first real out_proj stream (or the first fallback to the full attention output), then stays quiet per step.

---

### MiniMax H3 Seam Guide

`nodes/h3_seam_guide.py` · 分类 Category：`MiniMax-H3/conditioning`

**中** —— 二采低降噪专用的接缝引导。一采用 H3 Motion Context 参考了较长的头部（比如 22 帧）之后，二采的动作已经固定，只需要把接缝处那几帧（默认 5 帧）钉住，前面的头部交给低降噪自由修细节。本节点和官方 `Add Guide for MiniMax H3` 走同一套 `minimax_keyframes` 协议，区别只有两点：画面不是 IMAGE 编码出来的，而是直接从上一段 sampler 输出的 AV latent 里切尾部 step（与 H3 Motion Context 同一套切片算术），没有 h264 解码、没有 VAE 重编码，条件行与上一段生成结果逐比特一致；`frame_idx` 语义与 Add Guide 完全一致（引导第一帧的落点、负数从末尾数、窗口必须放得下），所以"上一段末尾 5 帧落在第 17 帧"就填 17。音频可选：`audio_frames > 0` 时从 `context_latent` 切同样尾部的音频，**末端对齐**到引导窗口的最后一帧（不是起点），跨接缝的音轨是延续而不是重启；沿用一采音频的话保持 0 即可。只接受与目标同分辨率的 latent（latent 不能缩放），`context_latent` 可直接接 H3 Motion Context Load Latent 的默认输出（也接受标准 NestedTensor）。注意二采的 `positive` 要接 H3 Motion Context 之前的原始条件，否则一采钉的头部锚点会跟着回来；窗口内已有的 keyframe 锚点会被剔除并告警，窗口外的 `first_frame` / `last_frame` 锚点保留。

**EN** — A seam guide built for the low-denoise second pass. After pass 1 pinned a longer context head (22 frames, say) with H3 Motion Context, pass 2 has the motion already fixed: only the few frames touching the join (5 by default) still need pinning, while the earlier head is left free to the refinement pass. It uses the same `minimax_keyframes` contract as the stock `Add Guide for MiniMax H3` node with two differences: the picture is not encoded from an IMAGE batch but sliced straight out of the previous clip's sampler-output AV latent (the same tail-slicing arithmetic as H3 Motion Context), so there is no h264 decode and no VAE re-encode and the cond rows are bit-identical to what the model produced; and `frame_idx` keeps Add Guide semantics exactly (the guide's first frame lands there, negative values count from the end, the window must fit), so "the previous clip's last 5 frames at frame 17" is simply `17`. Audio is optional: with `audio_frames > 0` the matching tail is sliced from `context_latent` too and **end-aligned** to the guide's last frame (not start-aligned), so the soundtrack continues across the join instead of restarting there; keep it at 0 when you carry pass-1 audio. The latent must match the target resolution (latents cannot be resized); H3 Motion Context Load Latent's default output can be wired directly (standard NestedTensors are accepted too). Feed the base conditioning (before H3 Motion Context) as `positive`, otherwise the pass-1 head anchors come back. Existing keyframe anchors inside the window are dropped with a warning; `first_frame` / `last_frame` anchors outside it are kept.

---

### Aspect Ratio Selector

`nodes/aspect_ratio_selector.py` · `ui/aspect_ratio_selector.js` · 分类 Category：`image/aspect_ratio`

**中** —— 可视化分辨率选择器：在节点上拖矩形直接定宽高比，后端按「总像素数」把比例换算成整数 W×H 输出。`total_megapixels` 单位是万像素（100 = 100 万 = 1 MP）；`min_step` 保证输出的宽高都是它的整数倍（默认 8，适配 VAE）。第三个输出 `actual_megapixels` 是取整之后的真实总像素，用来确认对齐步长带来的偏差。
可选接入一张图片：末尾的 `image` 输出按「总像素数」等比缩放，**始终保持输入图自身宽高比**（`upscale_method` 默认 `lanczos`；最小步长取整带来的细微比例差由 `crop` 处理：`disabled` 直接拉伸，`center` 先按目标比例中心裁掉边缘再缩放）。节点里选中的比例只决定 `宽度` / `高度` 两个输出，不影响这张图。未接图片时该输出为空，`upscale_method` / `crop` 两个 widget 也隐藏。连接图片后预设列表会在「自由比例」前多出「同输入图」：它只决定 width/height 输出的比例，总像素数与最小步长仍然生效；运行前无法得知输入图尺寸，预览框置灰并显示「运行后刷新」，运行后由后端 `ui` 回传真实尺寸并刷新（最近一次比例随工作流持久化）。断开输入图会自动退回原来的手动比例。

**EN** — A visual resolution picker: drag a rectangle on the node to set the aspect ratio, and the back end converts that ratio plus a total pixel budget into integer W×H outputs. `total_megapixels` is in units of 10k pixels (100 = 1,000,000 = 1 MP); `min_step` forces both edges to be multiples of it (8 by default, for VAE compatibility). The third output, `actual_megapixels`, reports the real budget after snapping so you can see how much the step rounding moved it.
An optional image input feeds the new trailing `image` output: it is resized proportionally to the pixel budget while **always keeping the input image's own aspect ratio** (`upscale_method` defaults to `lanczos`; the tiny ratio drift caused by step snapping is handled by `crop`: `disabled` stretches, `center` center-crops the edges before resizing). The selected ratio only controls the width/height outputs, not this image. The output is empty when nothing is connected, and the `upscale_method` / `crop` widgets stay hidden until an image is attached. With an image connected, the preset dropdown gains an "input image aspect" entry before "free": it only sets the ratio of the width/height outputs while the pixel budget and step snapping still apply. Since the image size is unknown before execution, the preview is greyed out until the node runs; the back end then reports the real size via `ui` and the preview refreshes (the last known ratio is persisted in the workflow). Disconnecting the image falls back to the previous manual ratio.

---

### Model Reroute (Step LoRA Switch)

`nodes/model_reroute.py` · 分类 Category：`model/reroute` · 详见 see [`docs/model_reroute.md`](docs/model_reroute.md)

**中** —— 在同一底模的两条 LoRA 分支之间，于采样中途（到达指定步数或 σ 阈值）热切换模型，让**同一次** KSampler 运行的前段用 LoRA A、后段用 LoRA B 去噪。`trigger=percent`（默认）按噪声水平切换，`switch_percent=0.2` 表示前 20% 的步用 A、之后用 B，与 Sol-Attn 的 `start_percent` 同刻度、对步数和采样器不敏感；`trigger=step` 按本次采样的实际调度步数切换。
关键约束与兼容性：两条分支必须来自同一个 checkpoint 对象；切换只替换两分支**差异**的权重补丁（`patches` / `object_patches` / `injections`），不触碰 `transformer_options`，因此与 Sol-Attn、Spectrum 这类基于 model_options 的节点兼容，本节点下游新增的补丁在两侧都保持生效；切换是一次性 A→B，每次采样结束自动恢复 A，同一个 MODEL 输出可复用于多个 KSampler；multi-GPU 并行采样下自动禁用并告警。块级缓存加速器（HyperStep / Teacache / EasyCache）在切换点后有缓存陈旧风险，建议把切换点避开它们的活动窗口。

**EN** — Hot-swaps between two LoRA branches of the same base model *mid-sampling*, so one single KSampler run denoises with LoRA A early and LoRA B late. `trigger=percent` (default) switches on the noise level — `switch_percent=0.2` means A for the first 20% of steps, B after — same scale as Sol-Attn's `start_percent`, insensitive to step count and sampler choice; `trigger=step` switches on the actual scheduled step index.
Constraints and compatibility: both branches must originate from the same checkpoint object. The swap only replaces the weight patches that actually **differ** between the branches (`patches` / `object_patches` / `injections`) and never touches `transformer_options`, so transformer_options-based nodes like Sol-Attn and Spectrum keep working, and patches added downstream of this node stay live on both sides. The switch is one-way A→B and branch A is restored at the end of every run, so the same MODEL output can be reused across multiple KSamplers deterministically. It disables itself with a warning under multi-GPU parallel sampling. Block-level cache accelerators (HyperStep / Teacache / EasyCache) risk stale caches after the switch point — keep the switch out of their active window.

---

### LoRA Step Schedule (Bypass)

`nodes/lora_step_schedule.py` · `ui/lora_step_schedule.js` · 分类 Category：`loaders`

**中** —— 不把 LoRA 合并进底模权重，而是把 LoRA 的 down/up 分支注入每个目标模块的 forward；采样每一步按当前 σ 对应的实际步号更新一次强度，所以同一个 LoRA 可以前段强、后段弱，或者反过来。用 `start_strength` / `end_strength` + 单调曲线（`linear` / `ease_in` / `ease_out` / `ease_in_out` / `cosine`）+ `points` 生成强度列表；`strength_list` 非空时优先使用手填列表（逗号/空格/换行分隔，支持中文逗号）。节点下方是曲线面板：虚线是曲线参考，实线是当前列表，上下拖动圆点会实时把整份列表写回 `strength_list`；“曲线生成”把当前曲线落成显式列表，“清空”恢复自动生成。
步数对齐：按本次采样 `sample_sigmas` 的实际步号取强度；实际步数多于列表时末尾保持最后一个值，少于列表时只取前几个值。`precision` 只控制 LoRA 分支（down/up matmul）的计算精度，默认 `bf16`，可选 `fp16` / `fp32`；底模精度不变。底模权重不被修改，LoRA 分支在模块 forward 里叠加，因此可与权重 offload/量化模型共存。多个本节点**串联在同一条 MODEL 链**上时会自动合并：每个模块只挂一个 hook、只 clone 一次输出，各 LoRA 仍按自己的列表更新强度；并行分支不会合并（它们本来就应该各走各的采样）。日志会打印 `合并 N 个动态 LoRA：M 个模块，K 个适配器，X 个拼接组 / Y 个单独分支`。同一模块/切片上的多路标准 LoRA 会用秩拼接：down/up 预拼一次，强度只在 rank 空间缩放；额外显存约等于被拼接适配器权重的一份拷贝（这个 MOSS LoRA 在 bf16 下约 148MB/路），模型 detach 时释放；LoHa/LoKr/mid 仍单独计算。对 MOSS-Image 这类 fused qkv LoRA，会按 core key map 的 `(key, (0, start, length))` 把 q/k/v 的 delta 加到同一个 qkv 输出的对应切片。挂载时只读模块类型和属性，不访问 `module.weight`，避免 MOSS-Image int8 动态加载器逐层 staging（178 个模块约 10 秒的开销）。
限制：支持标准 LoRA / LoHa / LoKr，以及 fused qkv 输出切片键（MOSS-Image q/k/v、Qwen gate_up、Flux3 linear1_qkv；仅 dim=0 输出切片）；带 function 变换的 tuple 键会明确报错。DoRA（`dora_scale`）、`reshape_weight`、`diff`/`set` 补丁也会明确报错，而不是静默降级。只处理 MODEL，不处理 CLIP。步号依赖采样器的 `predict_noise` 路径；没有 `sample_sigmas` 的自定义采样路径会退化为按模型调用次数递增，完全不经过 `predict_noise` 的路径只会以第一个强度参与。multi-GPU 并行下其余 GPU 分片可能仍按初始强度计算，会打一次警告。

**EN** — Instead of merging LoRA into the base weights, this node injects the LoRA down/up branch into each target module's forward pass and updates the multiplier once per sampling step from the actual sigma. One LoRA can therefore be strong early and weak late, or the reverse. `start_strength` / `end_strength` plus a monotonic curve (`linear` / `ease_in` / `ease_out` / `ease_in_out` / `cosine`) and `points` generate the schedule; when `strength_list` is non-empty it takes priority (comma/space/newline separated, full-width punctuation accepted). The panel below the node draws the reference curve as a dashed line and the active list as a solid line; dragging a point up or down writes the whole list back to `strength_list` in real time. “曲线生成” materializes the current curve into an explicit list, and “清空” returns to automatic generation.
Step alignment uses the actual step index derived from the sampler's `sample_sigmas`; if the run has more steps than the list the last value is held, and if it has fewer steps only the prefix is used. `precision` controls only the LoRA branch (down/up matmul, default `bf16`, optional `fp16` / `fp32`); the base model's dtype is untouched. Base weights are never modified — the branch is added in the forward pass, so it coexists with weight offloading and quantized models. Multiple instances **stacked on the same MODEL chain** are merged automatically: one hook per module and one output clone, while each LoRA keeps its own schedule; parallel branches are not merged (they are meant to sample independently). The log prints `合并 N 个动态 LoRA：M 个模块，K 个适配器，X 个拼接组 / Y 个单独分支`. Standard LoRAs sharing a module/slice use rank concatenation: down/up are concatenated once and strength is applied in rank space; extra VRAM is roughly one copy of the concatenated adapter weights (about 148 MB per LoRA for this MOSS file in bf16), released when the model is detached. LoHa/LoKr/mid adapters stay on the individual path. For fused qkv LoRAs such as MOSS-Image, core key maps emit `(key, (0, start, length))`: the q/k/v deltas are added to the corresponding slices of one qkv output. Attach reads only module type/attributes, never `module.weight`, avoiding the per-layer staging that MOSS-Image's int8 dynamic loader would otherwise perform (~10 s for 178 modules).
Limits: standard LoRA / LoHa / LoKr plus fused-projection output-slice keys (MOSS-Image q/k/v, Qwen gate_up, Flux3 linear1_qkv; dim=0 slices only); tuple keys with a function transform raise a clear error. DoRA (`dora_scale`), `reshape_weight`, and `diff`/`set` patches also raise a clear error instead of silently degrading. MODEL only, no CLIP. Step tracking relies on the sampler's `predict_noise` path; custom samplers without `sample_sigmas` fall back to a model-call counter, and paths that never call `predict_noise` only use the first strength. Under multi-GPU parallel sampling the auxiliary GPU shards may keep the initial strength; a one-time warning is logged.

---

### Value Curve (Array String)

`nodes/value_curve.py` · `ui/value_curve.js` · 分类 Category：`utils/curve`

**中** —— 输出纯数组字符串的数值曲线：`start_strength` / `end_strength` + 单调曲线（`linear` / `ease_in` / `ease_out` / `ease_in_out` / `cosine`）+ `points` 生成数值序列，最终输出形如 `0.3, 0.6, 1.0` 的字符串（不带方括号），可直接接到接受数字列表的文本输入（例如 MOSS-Image Prompt Weight 的「强度分段(列表)」）。`strength_list` 非空时优先使用手填列表（逗号/空格/换行分隔，支持中文逗号）。节点下方是与 LoRA Step Schedule 相同的曲线面板：虚线是曲线参考，实线是当前列表，上下拖动圆点会实时把整份列表写回 `strength_list` 并进入手动模式；“曲线生成”把当前曲线落成显式列表，“清空”恢复自动生成。输出数值按 3 位小数裁剪，与面板显示一致。

**EN** — A value curve that outputs a plain array string: `start_strength` / `end_strength` plus a monotonic curve (`linear` / `ease_in` / `ease_out` / `ease_in_out` / `cosine`) and `points` generate the values, emitted as a string like `0.3, 0.6, 1.0` (no brackets) that can feed any text input accepting a numeric list (for example the MOSS-Image Prompt Weight "strength schedule" input). When `strength_list` is non-empty it takes priority (comma/space/newline separated, full-width punctuation accepted). The panel below is the same as LoRA Step Schedule: dashed reference curve, solid active list; dragging a point writes the whole list back to `strength_list` in real time and switches to manual mode. “曲线生成” materializes the curve into an explicit list and “清空” returns to automatic generation. Output values are trimmed to 3 decimals, matching the panel.

---

### Mask Paint Output

`nodes/mask_paint_output.py` · `ui/mask_paint_output.js` · 分类 Category：`image/mask`

**中** —— 预览上游图片、在其上用**官方遮罩编辑器**绘制遮罩，然后成对输出 IMAGE 与 MASK。右键节点选「用遮罩编辑器打开」（或图片工具栏的遮罩按钮）唤出绘制工具，也支持直接粘贴/拖入底图。IMAGE 与 MASK 永远取自同一张绘制过的 PNG（RGB → IMAGE，alpha → MASK），所以节点上显示的和下游拿到的必定是同一对，不会出现"看着有遮罩、输出是空的"。
`stop_here` 是模式开关：开启 = 取图模式，本节点静默阻断下游（不报错、不弹窗）只用来画图，从关闭切回开启、或上游换了新图，都会作废当前图与遮罩改用上游图；关闭 = 输出模式，当前图与遮罩被锁定，上游怎么变化都不影响本节点，下游正常执行。两者分辨率对不上时 MASK 退回全零——错位的遮罩比空遮罩更危险，而空遮罩在预览里一眼可见。

**EN** — Previews an upstream image, lets you paint a mask on it with ComfyUI's **official mask editor**, and outputs the IMAGE/MASK pair. Open the editor from the node's context menu ("Open in MaskEditor") or the image toolbar; pasting or dropping a base image works too. IMAGE and MASK always come from the *same* painted PNG (RGB → IMAGE, alpha → MASK), so what the node shows and what downstream receives are guaranteed to be the same pair — no "the mask looked drawn but the output is empty".
`stop_here` is the mode switch: on = capture mode, this node silently blocks downstream (no error, no popup) so you can just paint; flipping from off back to on, or a genuinely new upstream image, discards the current image and mask and adopts the upstream one. off = output mode, the current image and mask are locked, further upstream changes no longer affect this node, and downstream runs normally. If the two resolutions don't match, MASK falls back to all-zeros — a misaligned mask is more dangerous than an empty one, and an empty one is obvious in the preview.

---

### Persistent Output

`nodes/persistent_output.py` · `ui/persistent_output.js` · 分类 Category：`utils/compare`

**中** —— 在 3 个独立槽位里跨运行记住输入（每个槽位 = 一批图 + 一段音频）。典型流程：第一趟把上游连到槽 1，第二趟连槽 2，第三趟连槽 3，然后**断开上游**——三个槽位各自复现它记住的内容，A/B/C 并排对比。
每个槽位三种状态：连着输入 → 存储被替换，输出是上游的**原始对象**（透传）；没连输入但有存档 → 输出存档的一份**新建临时副本**（复现）；从没存过 → 输出 None，因此**下游必须容忍 None**。存档只存在内存里、按节点 unique_id 索引，进程退出即消失；删除节点会顺带清掉存档，槽位上也有逐槽释放按钮。存档刻意用 numpy 缓冲而不是 torch 张量，因为在本进程里 torch 分配过的块基本不归还已提交内存——代价是桥接/复现时有一段双份内存，这是有意取舍。`gen` 是内部计数器，不要手改。

**EN** — Remembers its inputs across prompt runs in 3 independent slots, each holding an image batch plus an audio pair. Typical flow: wire upstream into slot 1 on run 1, slot 2 on run 2, slot 3 on run 3, then **disconnect the upstream** — each slot replays what it kept, giving you A/B/C side by side.
Per slot there are three states: connected → the store is replaced and the output is the **original upstream object** (bridge); not connected but stored → the output is a **fresh temporary clone** of the stored copy (replay); never stored → output is None, so **downstream must tolerate None**. Storage lives in RAM only, is keyed by the node's unique_id, and is gone at process exit; deleting the node clears it, and each slot has its own release button. The private copy is deliberately backed by numpy buffers rather than torch tensors, because torch-allocated blocks in this process essentially never give committed memory back — the price is a window of doubled RAM during bridge/replay, which is the intentional trade-off. `gen` is an internal counter; don't touch it.

---

### Refreshable Text Box

`nodes/refreshable_text_box.py` · `ui/refreshable_text_box.js` · 分类 Category：`text`

**中** —— 显示会自刷新的文本，且刷新不污染运行缓存。痛点是：文本框节点每次运行后把上游文本写回自己的 widget，下一次 prompt 里这个字面量就变了，运行缓存从本节点起整片失效——即使上游文本根本没变。而后端没有任何"某输入不参与缓存"的机制，`IS_CHANGED` 也救不了（变化的字面量照样进签名，它只能增加失效、不能减少）。所以由前端给文本 widget 挂 `serializeValue`：未锁定且上游可用（已连接、未被静音/绕过）时一律发送空串常量 → prompt 字节稳定 → 本节点与下游缓存不失效；锁定后才发送真实文本（此时失效是预期的，你就是要让改过的文本生效）。
典型用法：开着「允许覆盖」→ 运行到此节点 → 在文本框里编辑 → 关掉允许覆盖（锁定）→ 再运行。文本照样会随工作流文件持久化，不必为了不失效而牺牲保存。上游没接、上游输出 None、或上游被静音/绕过时不会刷新文本框（保留里面已有的内容）；上游已连接并输出空串时按空串处理，文本框会被清空。允许覆盖模式下没接上游或上游被静音/绕过时，提交给后端的就是文本框真实内容，输出也会回退到它（否则前端只能发空串常量，输出就会是空的）；上游可用时才发送空串常量来保缓存。上游被静音/绕过期间编辑文本框会让缓存失效（此时文本框是唯一内容来源，这种失效是应有的）；取消静音/绕过后再运行会自动恢复为上游刷新。

**EN** — Shows text that refreshes itself without letting that refresh bust the run cache. The pain it removes: a text-box node that writes upstream text back into its own widget changes that literal in the next prompt, so everything downstream re-runs even when the upstream text never changed. There is no back-end mechanism for "this input shouldn't affect caching", and `IS_CHANGED` can't help either — a changed literal still enters the signature, and it can only add invalidations, never remove them. So the fix lives in the front end: while unlocked and the upstream is usable (connected, not muted or bypassed), the text widget's `serializeValue` sends a constant empty string, keeping the prompt byte-stable and the cache intact; only after locking does it send the real text (and then the invalidation is expected — that's the point of editing).
Typical loop: leave "allow overwrite" on → run up to this node → edit the text → unlock (switch overwrite off) → run again. The text still persists with the workflow file, so you don't have to give up saving to avoid the invalidation. An unconnected upstream, one that outputs `None`, or one that is muted/bypassed never refreshes the box; a connected upstream that outputs an empty string does — the box is cleared. In overwrite mode with no upstream connected, or with the upstream muted/bypassed, the real text is submitted and used as the output fallback (otherwise only the constant empty string would reach the backend); the constant is sent only while the upstream is usable, to keep the cache stable. Editing the box while the upstream is muted/bypassed will invalidate the cache — the box is the only content source then, so that invalidation is correct; un-mute/un-bypass and run again to resume refreshing from upstream.

---

### CLIP Text Encode (Cached)

`nodes/cached_clip_text_encode.py` · 分类 Category：`conditioning`

**中** —— 与核心 CLIP Text Encode 等价，但按 (CLIP 对象, 文本) 缓存编码结果。痛点与 Refreshable Text Box 同源：ComfyUI 的缓存签名会把输入字面量和祖先签名一起纳入，所以 LoRA 开关、元数据同步、文本框刷新都会让下游文本编码重跑一次——哪怕最终文本一字未变。对 Qwen3.5-9B 这类大文本编码器，这次重编码就是数秒。本节点在 encode 外面加一层 4 条的小 LRU：命中时直接返回上次的 conditioning，不重新 tokenize/encode；文本或 CLIP 真正变化时照常重编码。带 hooks 的 conditioning 不缓存，`cache_mode=disabled` 可临时绕过。它只替换显式使用本节点的编码，不做全局 monkey-patch。
用法：把工作流里核心的 `CLIP Text Encode` 直接换成这个节点，`clip` / `text` 照原样接上，`cache_mode` 保持 `enabled`。缓存只持有 conditioning，CLIP 模型本身用 `weakref` 引用，不会阻止模型卸载或换出。缓存键还包含 `patcher.patches_uuid`：标准 `add_patches` 原地改权重也会换 uuid，因此同一对象、patch 数量不变的原地 LoRA 也能正确失效；只有绕过 `add_patches`、直接改底层权重（如 `load_state_dict`）、直接改 `patcher.patches`，或替换 `cond_stage_model` / `patcher` 的极端情况才需要 `cache_mode=disabled`。
注意：节点本身仍会被 ComfyUI 执行（上游签名变了），只是执行成本降到一次字典查找；若要让节点完全不执行，需要把触发词来源与 loader 解耦（独立节点 + 前端同步），不在本节点能力范围内。

**EN** — Drop-in equivalent of the core CLIP Text Encode that caches the encoded conditioning by (CLIP object, text). Same root cause as Refreshable Text Box: ComfyUI's cache signature includes input literals plus ancestor signatures, so toggling a LoRA, syncing metadata, or refreshing a text box re-runs the downstream text encode even when the final text is byte-identical. With a Qwen3.5-9B text encoder that costs seconds per run. This node wraps `encode` in a 4-entry LRU: on a hit it returns the previous conditioning without tokenizing/encoding again; a real text or CLIP change still re-encodes. Conditioning that carries hooks is never cached, and `cache_mode=disabled` bypasses the cache. It only affects encodes that explicitly use this node — no global monkey-patching.
Usage: replace a core CLIP Text Encode with this node, wire `clip` / `text` as before, and leave `cache_mode` on `enabled`. The cache holds conditioning only; the CLIP model is referenced through a `weakref`, so it won't block unloading or swapping. The cache key also includes `patcher.patches_uuid`: a standard `add_patches` call changes that uuid even when it patches the same object in place, so an in-place LoRA with an unchanged patch count still invalidates correctly. Only extreme cases that bypass `add_patches` — direct base-weight edits such as `load_state_dict`, direct edits to `patcher.patches`, or replacing `cond_stage_model` / `patcher` — need `cache_mode=disabled`.
Caveat: the node itself is still executed by ComfyUI (its ancestor signature changed); the cost drops to a dict lookup. Making the node not execute at all requires decoupling the trigger-word source from the loader (a separate node plus front-end syncing), which is out of scope here.

---

### MOSS-Image Prompt Weight (Presets)

`nodes/prompt_weight.py` · `nodes/prompt_weight_core.py` · `ui/prompt_weight.js` · 分类 Category：`MOSS-Image/prompt`

**中** —— 把工作流里保存的预设条目列表（纯文本 + 权重滑块，可拖动排序、可逐条启用）合并到正面提示词的前面或后面，再做逐 token 的注意力加权：权重 >1 给该 token 的 attention logits 加正偏置，<1 缩放 value 向量（0 等于移除，负值反向减去概念），1 为中性；同一短语的每一次出现都会生效。文本里仍然可以写 `(phrase:weight)` 语法，列表条目和它们会被一起定位。编码结果按 (CLIP, patch 状态, 合并文本) 做 4 条 LRU 缓存，只改权重不会触发 Qwen 文本编码器重跑，权重每次都会重新施加。
它只适用于官方 ComfyUI MOSS-Image 扩散模型（会校验 `diffusion_model` 的 `_forward` / `layers` / `text_embedder`）；`model` 与 `conditioning` 两路输出都要接给采样器，conditioning 长度对不上时权重会被跳过并打印 warning。模型支持 `context_attention_bias` 时 bias 走 conditioning 元数据；否则由 transformer block 的 attention override 施加，value 缩放也走同一个 override。本节点原先属于 moss-image 包，节点类型 ID `MOSSImagePromptWeightPreset` 与显示名未变，旧工作流可以直接加载。
可选输入 `vae` / `images` / `编辑格式` / `image_strength` 与官方 TextEncodeMOSSImageEdit 节点同源：接入图片后，参考图会按视觉尺寸面积预算（默认 384）缩放后进文本编码器（`Picture N:` 前缀，ai-toolkit 两种格式），有 VAE 时还会编码成 `reference_latents` 并带上对应的 `reference_latents_method` 给编辑 LoRA；文本权重与 `image_strength` 合并进同一个 `context_attention_bias`，因此**文本加权和图像条件可以同时生效**。视觉 token 会按 `grid_h*grid_w/4` 展开成对应数量的位置后再定位短语，展开长度与 conditioning 不一致时跳过权重并 warn。`视觉尺寸` 是文本编码器 vision 副本的面积预算：384 保持原行为，512/768/1024/1280/1536/1792 会增加 vision token 数；只缩小不放大，仅在图片进入文本编码器时生效，可配合 `image_strength` 调节影响强度。conditioning 总长超过 MOSS 的 4096 token 文本预算时会打印 warning。`分隔符` 同时控制 preset 条目之间、以及 preset 块与用户提示词之间，默认 `space` 保持原行为，可选 `none`/`newline`/`comma`。`编辑格式`、`image_strength` 与 `强度分段(列表)` 未接任何 `image_*` 时由前端自动隐藏；不接图片时行为与旧版完全一致。`强度分段(列表)` 可选填数字列表（如 `0.3, 0.6, 1.2`，方括号可省，也接受 `[0.3, 0.6, 1.2]`）：把采样轨迹按 sigma 百分比等分成对应段数、每段使用对应 `image_strength`，不需要预先知道总步数，换步数自动适配；0 会静音该段的视觉 token，留空则全程使用单值 `image_strength`。分段只作用于文本编码器视觉通道（ai-toolkit 格式，或不接 VAE），VAE 参考 latent 通道不受影响；`Moss-Image-Edit` 格式下会提示不生效。分段实现保持单条 conditioning、由模型 wrapper 按当前 sigma 切换 `context_attention_bias`，所以 VAE 参考 latent 的 `ref_kv` 只预计算一份，显存与统一强度相同（多段不会再成倍占用）。

**EN** — Merges a workflow-persisted list of preset entries (plain text + weight slider, reorderable, individually toggleable) into the positive prompt before or after the user text, then applies per-token attention weighting: a weight >1 adds a positive bias to that token's attention logits, <1 scales its value vector (0 removes it, negatives subtract the concept), and 1 is neutral; every occurrence of the matched phrase is weighted. `(phrase:weight)` syntax in the prompt text still works and is located together with the preset entries. The encoded result is cached in a 4-entry LRU keyed by (CLIP, patch state, merged text), so changing only weights never re-runs the Qwen text encoder while the weights are re-applied every run.
It only works with the official ComfyUI MOSS-Image diffusion model (it validates `diffusion_model`'s `_forward` / `layers` / `text_embedder`). Wire both the `model` and `conditioning` outputs to the sampler; when the conditioning length doesn't match, weighting is skipped with a warning. If the model supports `context_attention_bias`, the bias rides in the conditioning metadata; otherwise it is applied by an attention override in every transformer block, which also handles value scaling. This node used to live in the moss-image pack; its node type ID `MOSSImagePromptWeightPreset` and display name are unchanged, so existing workflows load as-is.
The optional `vae` / `images` / `edit_format` / `image_strength` inputs mirror the official TextEncodeMOSSImageEdit node: images are downscaled to the `vision_size` area budget (default 384) and sent to the text encoder with the same `Picture N:` prefix (ai-toolkit formats), and with a VAE they are also encoded into `reference_latents` with the matching `reference_latents_method` for the edit LoRA. Text weights and `image_strength` share one `context_attention_bias`, so **text weighting and image conditioning apply together**. Vision tokens expand into `grid_h*grid_w/4` positions before phrases are located; if the expanded layout disagrees with the conditioning length, weighting is skipped with a warning. `vision_size` is the area budget of the text-encoder vision copy: 384 keeps the previous behavior, while 512/768/1024/1280/1536/1792 raise the vision token count; it only shrinks and only applies when images enter the text encoder, and `image_strength` can tune their influence. A warning is logged when the conditioning length exceeds MOSS's 4096-token text budget. `merge_separator` controls both the join between preset entries and the join between the preset block and the user prompt (default `space`, options `none`/`newline`/`comma`). The frontend hides `edit_format`, `image_strength` and `strength_schedule` until an `image_*` input is connected; without images the node behaves exactly as before. `strength_schedule` optionally takes a list of numbers (e.g. `0.3, 0.6, 1.2`; brackets are optional and `[0.3, 0.6, 1.2]` also works): the sampling trajectory is split into equal sigma-percent slices, each using the matching `image_strength`; the step count is not needed and different samplers adapt automatically. A 0 mutes the vision tokens of that slice, and an empty value keeps the single `image_strength` for the whole run. The schedule only affects the text-encoder vision path (ai-toolkit formats, or no VAE); VAE reference latents are unchanged, and `Moss-Image-Edit` warns that it is ignored. The schedule keeps a single conditioning entry and switches `context_attention_bias` per sampling step inside the model wrapper, so the VAE reference `ref_kv` is precomputed only once — memory matches a uniform strength instead of scaling with the segment count.

---

### MiniMax H3 Image Prompt Weight (Presets)

`nodes/h3_prompt_weight.py` · `ui/prompt_weight.js` · 分类 Category：`MiniMax H3/prompt`

**中** —— 与 MOSS-Image 版本同一套逐 token 注意力加权，但接到 MiniMax H3 Image：预设条目合并进正面提示词后，`weight >1` 给匹配 token 的 attention logits 加正 bias，`<1` 缩放 value，`0` 移除、负值反向减去概念；同一短语的每一次出现都会生效。H3 的 packed 序列是 `[text | reference images | target image]`，prompt 位于文本段末尾，因此权重位置按 `context_len - prompt_len` 从尾部反推；Qwen3-VL 的 chat 特殊标记（`151644/872/198/151645`）只用于短语重新分词定位，不改变实际 prompt 模板。编码结果按 CLIP/patch 状态、合并文本、图片与 VAE 身份做 4 条 LRU 缓存；宽高只影响空 latent，改宽高或只改权重都不会重跑 32B 文本编码器。
可选 `vae` / `images` 与官方 `MiniMaxH3ImageConditioning` 同源：不接图是纯文生图，接图走编辑（有 VAE 时额外编码 reference latents），输出 `model` / `positive` / `latent` 三路。`空图条件` 把一张 512×512 黑图的 vision token 拼到 prompt 前面，只在 `empty_start..empty_end`（默认 0..0.25）的采样区间生效，用来软化纯文生图的硬渲染；接参考图时该选项由前端自动隐藏并在后端忽略。节点只适用于官方 H3 Image 模型，`conditioning` 长度对不上时会跳过权重并 warn。
`视觉短边` 默认 `auto` 完全走官方路径；`1024` 及其他显式尺寸（`384/512/768/1280/1536/1792/2048`）走自定义 vision 路径，可调 `图片条件权重`，**VAE reference latent 仍按官方 1024~2048 编码**。`图片条件权重` 会给 `minimax_token_tags == 0` 的 vision token 加 log bias（0 静音、1 中性、>1 强化），不碰 VAE 参考 latent；估算 vision token 总数超过 2048 时会打印 warning，方便判断文本是否被图片 token 稀释。`分隔符` 同时控制 preset 条目之间、以及 preset 块与用户提示词之间，默认 `none`：H3 对 ASCII 空格比较敏感，中文 preset 留空可避免模型把条目文字渲染到画面上；英文条目可改用 `space` 或 `newline`。

**EN** — The same per-token attention weighting as the MOSS-Image version, wired to MiniMax H3 Image: preset entries are merged into the positive prompt, then `weight >1` adds a positive bias to the matched tokens' attention logits, `<1` scales their value vectors (0 removes, negatives subtract), and every occurrence of a phrase is weighted. H3 packs `[text | reference images | target image]`, with the prompt at the end of the text segment, so positions are anchored from the tail (`context_len - prompt_len`). The Qwen3-VL chat specials (`151644/872/198/151645`) are only used to re-tokenize phrases for locating them; they do not change the actual prompt template. Encodings are kept in a 4-entry LRU keyed by CLIP/patch state, merged text, image identities and VAE; width/height only affect the zero latent, so resizing or changing only weights never re-runs the 32B text encoder.
Optional `vae` / `images` mirror the official `MiniMaxH3ImageConditioning` node: without images it is text-to-image, with images it edits (and with a VAE also encodes reference latents). Outputs are `model` / `positive` / `latent`. `empty_image` prepends a 512×512 black picture's vision tokens and is active only inside `empty_start..empty_end` (default 0..0.25), which softens hard text-to-image rendering; the frontend hides it when reference images are connected and the backend ignores it in that case. The node only supports the official H3 Image model and skips weighting with a warning when the conditioning length does not match.
`vision_short_edge` defaults to `auto`, which keeps the official path exactly. `1024` and the other explicit sizes (`384/512/768/1280/1536/1792/2048`) use the custom vision path, so `image_strength` applies, while the **VAE reference latents still use the official 1024~2048 sizing**. `image_strength` adds a log bias to the vision tokens whose `minimax_token_tags == 0` (0 mutes, 1 is neutral, >1 strengthens) and never touches the VAE reference latents. A warning is logged when the estimated total vision tokens exceed 2048, which helps spot text dilution by the picture tokens. `merge_separator` controls both the join between preset entries and the join between the preset block and the user prompt; it defaults to `none` because H3 is sensitive to ASCII spaces, so Chinese presets can omit them to avoid the model rendering the entry text (English entries can use `space` or `newline`).

---

### Image Container (6 Outputs)

`nodes/image_container.py` · `ui/image_container.js` · 分类 Category：`image/container`

**中** —— 多图容器：往节点里攒一批图，再点选决定哪几张输出、按什么顺序输出。三种进图方式：点按钮上传、把图片文件拖到节点上、Ctrl+V 粘贴剪贴板图片。单击缩略图选中它，按点击先后占用输出槽 1..6，左上角角标显示它占第几个槽，再点一次取消、后面的角标自动进位；长按拖拽只调整容器内的显示顺序，不影响角标编号；缩略图右上角 × 把该图移出容器。输出是 6 个单图槽 + 1 个 batch 槽（把选中的图合成一个批次，尺寸不一致时跳过合成，单图槽不受影响）。
`unselected_output` 决定没被选中的槽产出什么，差别在下游怎么反应：`none`（默认）该槽输出 None，下游照常运行只是少一张，适合多条线汇入同一个多图输入节点（前提是该入参可选且会判 None）；`block` 静默阻断连到它的节点且继续往更下游传染，适合每个槽各喂一条独立分支、没选就不想跑那条分支，注意多个槽汇入同一个节点时只要有一个没选那个节点就整个不跑；`placeholder` 输出一张与第一张选中图同尺寸的纯黑图，下游一定会跑但会把黑图当真图处理，只在下游既不吃 None 也不吃阻断时才用。
工具条「全不选」左侧有三个点选模式按钮：**多选**（默认，即上文的点选累加行为）、**单选**（同时只允许选中一张；从多选切过来时自动收拢为容器显示顺序的第一张；点已选中的那张保持不变，点另一张整体替换；可用「全不选」清空）、**顺序单选**（单选的一切行为 + 排队即推进：每次排队时本次运行仍用当前选中的图，选中项随即推进到容器里的下一张，连点多次排队会依次用第 1、2、3…张，到最后一张就停住不再动）。模式选择随工作流文件保存、不进 prompt（不影响缓存签名）。顺序单选的推进挂在前端 `serializeValue` 上（每次排队构建 prompt 时调用）：推进发生在排队瞬间，与运行成败无关——失败、取消、缓存命中都已推进；也正因如此，顺序模式下 selected_json 每次排队都不同，本节点每跑必重跑、下游跟着重跑，这是逐张步进的内在代价。

**EN** — A multi-image container: collect a pool of images on the node, then click to decide which ones get output and in what order. Three ways in: the upload button, dragging image files onto the node, or Ctrl+V from the clipboard. A single click selects a thumbnail and it takes the next free output slot 1..6 in click order, with its slot number shown as a corner badge; click again to drop it and the badges renumber; long-press-drag only reorders what's displayed inside the container and doesn't touch badge numbers; the × on a thumbnail removes it from the pool. Outputs are 6 single-image slots plus one batch slot that concatenates the selected images — skipped when sizes don't match, which leaves the single-image slots untouched.
`unselected_output` picks what an unselected slot yields, and the three options differ in how downstream reacts: `none` (default) outputs None so downstream still runs with one fewer image — good when several lines converge on the same multi-image node, provided that input is optional and None-checked; `block` returns an ExecutionBlocker, silently skipping the node it feeds (no error, no popup) and propagating further downstream — good when each slot drives its own branch and an unselected branch simply shouldn't run, but note that if several slots converge on one node, any single unselected slot stops that whole node; `placeholder` emits a black image matching the first selected image's size, so downstream definitely runs but treats black frames as real content with no warning — use it only when downstream tolerates neither None nor blocking.
To the left of the "deselect all" button the toolbar has three selection-mode buttons: **multi** (default, the click-to-accumulate behaviour described above), **single** (only one image can be selected at a time; switching over from multi collapses the selection to the first image in container order; clicking the selected image keeps it, clicking another one replaces it; "deselect all" still clears), and **sequential** (everything single does, plus queue-time stepping: when a prompt is queued this run still uses the currently selected image, and the selection then advances to the next image in container order — queueing N times back-to-back uses images 1..N in order, and it stays on the last one once reached). The mode is saved with the workflow file and never enters the prompt (no cache-signature impact). Sequential stepping is hooked into the front end's `serializeValue` (called each time a prompt is built on queue): the advance happens at queue time and cannot know the run's outcome — failures, cancels and cache hits advance all the same; for the same reason selected_json differs on every queue in sequential mode, so this node always re-runs and drags its downstream with it — an inherent cost of per-run stepping.

---

### Text Container (6 Outputs)

`nodes/text_container.py` · `ui/text_container.js` · 分类 Category：`text/container`

**中** —— 文本容器：把一段文本按分隔符切成若干条，点选条目决定 6 路 STRING 输出。节点默认显示 6 个空占位槽；点「运行到此节点」会用上游文本刷新列表。上游未接入时可以直接在槽里输入内容，所有槽都填满后自动在末尾追加一个空槽，每次填满都追加一个。上游接入后运行会**直接覆盖**手动预填内容；断开上游后这份列表就变成可编辑的手动槽，不会恢复旧预填。上游节点被静音或绕过时，运行会回退到当前列表作为手动内容，不会把列表清空，也不需要断开连线；取消禁用后再运行到本节点即可重新用上游刷新。条目被选中时右上角显示序号，序号就是它占用的输出槽；列表可以超过 6 条，但最多同时选中 6 条（超出的条目仍可被选中并占用 1..6 号槽）。工具条三档：多选（默认，什么都不选，按点击先后占用输出槽）、单选（同时只选一条）、顺序（单选 + 排队即推进）。切到单选/顺序时若当前没有选中，会自动选中第一个占位槽；列表变短导致选中的槽消失时，多选只丢掉消失的选中项，单选/顺序回退到第一个槽。
`delimiter` 是单个分隔符字符串，默认 `\n`，支持 `\t` / `\r` / `\\` 转义与多字符分隔符（如 `\n\n` 按空行切），留空表示不分割；每段自动去掉首尾空白并丢弃空段。`unselected_output` 决定没选中的槽、以及选中了但没有内容的槽（索引超出可分割条目、或手动槽为空）产出什么：`none` 输出 None，下游该入参收到 None；`block` 输出 ExecutionBlocker(None)，静默阻断下游并继续传染；`empty` 输出空串。三种语义的取舍与 Image Container 完全一致。
缓存是这里的关键：槽列表、模式、行高、来源全部存在 `ui_state_json`，前端用 `serializeValue` 固定提交空串——它随工作流文件持久化，但在 prompt 里永远是一个不变的常量，不参与缓存签名；prompt 里与列表有关的只有 `selection_json`（按输出槽排列的选中槽索引）、`manual_json`（手动内容）和 `upstream_mode`（是否接入上游）。上游接入且未被静音/绕过期间 `manual_json` 恒提交空数组，因此运行刷新列表、点选、拖行高都不会改变 prompt 字节，本节点与下游缓存不失效；从「预填手动内容」切到「上游结果」的那一次也不会额外多失效一轮。顺序模式的推进挂在 `selection_json.serializeValue` 上：本次运行用推进前的条目，随后游标推进，取消/失败/缓存命中都已推进——与 Image Container 相同，顺序模式下这个字面量每次排队都不同，本节点每跑必重跑、下游跟着重跑，这是逐条步进的内在代价。每行底部可拖动调整高度（双击复位），行高按槽位索引随工作流持久化；整个列表框随节点高度缩放，缩小时内部滚动，不会溢出节点。

**EN** — Splits a text into entries by a delimiter and lets you pick which entries drive 6 STRING outputs. The node shows 6 empty placeholder slots by default; "Run to this node" refreshes the list from the upstream text. With no upstream connected you can type directly into the slots; once every slot is filled a new empty slot is appended, one per fill. Running with an upstream connected **overwrites** the manual prefill outright; disconnecting afterwards leaves that list as an editable manual list (the old prefill is not restored). If the upstream node is muted or bypassed, running falls back to the current list as manual content instead of clearing it — no need to disconnect; re-enable the upstream and run to this node again to refresh from it. A selected entry shows its rank in the top-right corner — the rank is the output slot it occupies. The list can exceed 6 entries, but at most 6 can be selected at once (entries beyond 6 are still selectable and take slots 1..6). The toolbar has three modes: multi (default, nothing selected, click order gives output slots), single (one selection at a time), and sequential (single + advance on queue). Switching to single/sequential with nothing selected picks the first placeholder; when the list shrinks and a selected entry disappears, multi drops just that selection while single/sequential fall back to the first slot.
`delimiter` is a single separator string, defaulting to `\n`, with `\t` / `\r` / `\\` escapes and multi-character separators (e.g. `\n\n` for blank lines); an empty delimiter means no split. Each part is trimmed and empty parts are dropped. `unselected_output` chooses what an unselected slot — or a selected slot with no content (index past the split entries, or an empty manual slot) — yields: `none` gives None so downstream receives None; `block` gives ExecutionBlocker(None), silently blocking downstream and propagating further; `empty` gives an empty string. The trade-offs match Image Container exactly.
Caching is the crux here: the slot list, mode, row heights and source all live in `ui_state_json`, for which the front end's `serializeValue` submits a constant empty string — the full state persists with the workflow file, while the prompt only ever sees a constant that doesn't affect the cache signature. The only list-related prompt literals are `selection_json` (selected slot indices in output-slot order), `manual_json` (manual content) and `upstream_mode` (whether an upstream is connected). While an upstream is connected and active, `manual_json` always submits an empty array, so refreshing the list on a run, clicking entries and dragging row heights never change the prompt bytes and never invalidate this node or its downstream cache; the transition from manual prefill to upstream results doesn't cost an extra invalidation either. Sequential stepping is hooked into `selection_json.serializeValue`: the run uses the pre-advance entry, then the cursor advances — cancels, failures and cache hits all advance, exactly like Image Container. For the same reason that literal differs on every queue in sequential mode, so this node always re-runs and drags its downstream with it — the inherent cost of per-entry stepping. Each row's bottom edge can be dragged to resize it (double-click resets), and heights persist by slot index with the workflow. The list frame scales with the node height and scrolls internally instead of overflowing when the node is shrunk.

---

### Video Combine (Memory)

`nodes/psl_video_memory.py` · 分类 Category：`video/psl`

**中** —— 帧 + 可选音频直接在内存中合成 MP4，全程不落盘：ffmpeg 以 fragmented MP4 写 stdout，Python 侧用 BytesIO 接住后包成官方 VIDEO 类型（`VideoFromFile(BytesIO)`），可无缝接官方一切 VIDEO 下游。编码引擎复刻本机优化过的 VHS VideoCombine，三项加速机制全保留：① GPU 往返量化——CPU 大帧搬上 GPU 做乘/clamp/量化，只把小体积 uint8 传回，转换耗时约为纯 CPU 的 1/3 且显存峰值恒定；② 有界队列流水线——帧转换在 daemon 线程经 maxsize=4 的队列与 NVENC 编码重叠，队列满自动背压；③ NVENC 硬编 + fake_trc 色彩参数——输入按 sRGB 谎报为 BT.709 传递函数，输出侧 `scale=out_color_matrix=bt709` 消除 gamma 漂移。默认参数 `nvenc_h264-mp4 / yuv420p / 15 Mbps`，另有 `nvenc_hevc-mp4` 与 libx264 软编（crf/preset 可调）备选。与 VHS 的结构差异除输出内存化外还有音频：VHS 先落盘无声视频再用第二个 ffmpeg 进程 mux，本节点把音频写成临时 f32le 裸流文件与视频在**同一条命令**里完成编码合成；顺带修掉 VHS 流水线"转换线程异常被静默、产出残缺文件"的隐患（异常经队列回传主线程显式报错）。多段合并接官方 ConcatenateVideo、落盘接官方 SaveVideo——编码参数一致时都是纯 remux 零重编码。注意两点：① 依赖外部 ffmpeg（推荐 full build），按节点 `ffmpeg_path`（若填写）→ PATH → imageio-ffmpeg 内置二进制的顺序查找；② 中间视频驻留内存（15 Mbps 约 112 MB/分钟/段，输出缓存会持有引用），长会话多段拼接注意内存余量。

**EN** — Turns frames plus optional audio into an MP4 entirely in memory, never touching disk: ffmpeg writes a fragmented MP4 to stdout, Python collects it into a BytesIO and wraps it as the official VIDEO type (`VideoFromFile(BytesIO)`), so it plugs into any official VIDEO downstream. The encoding engine replicates the locally-tuned VHS VideoCombine, keeping all three speedups: (1) GPU round-trip quantization — large CPU-resident frames are moved onto the GPU for scale/clamp/cast and only the small uint8 result travels back, cutting conversion time to about a third with a flat VRAM ceiling; (2) a bounded-queue pipeline — frame conversion runs on a daemon thread and overlaps NVENC encoding through a maxsize=4 queue with natural back-pressure; (3) NVENC hardware encoding with fake_trc color args — input is labelled BT.709 (a benign lie for sRGB data) and the output side uses `scale=out_color_matrix=bt709` to kill the gamma drift. Defaults are `nvenc_h264-mp4 / yuv420p / 15 Mbps`, with `nvenc_hevc-mp4` and libx264 software encoding (crf/preset) as alternates. Two structural differences from VHS besides the in-memory output: audio — VHS writes a silent video first and muxes with a second ffmpeg process, while this node feeds audio as a temporary raw f32le file so one single command encodes and muxes everything; and a fixed hazard — VHS's conversion thread fails silently on error, producing truncated files, while here the exception travels back through the queue and fails loudly. For multi-segment merging wire it into the official ConcatenateVideo and SaveVideo — with matching encode parameters both are pure remux with zero re-encoding. Two caveats: ffmpeg is external (a full build is recommended) and resolved in the order the node's `ffmpeg_path` (when set) → PATH → imageio-ffmpeg bundled binary; and the intermediate video lives in RAM (about 112 MB per minute per segment at 15 Mbps; the output cache holds a reference), so mind memory on long sessions with many segments.

---

### Advanced Video Match V2 (PSL)

`nodes/video_match_v2.py` · 分类 Category：`video/psl`

**中** —— 把上一段视频的尾部色调对齐到下一段视频的开头，替代手工调色。移植自 SVI_with_PainterI2V 的 `SVI_AdvancedVideoMatchV2`。参考侧取尾部 `ref_anchor_frames` 帧做抗崩坏加权锚点；目标侧默认 `dual_anchor`：首帧完全对齐参考基准，随后按余弦曲线平滑过渡回目标视频自身的尾段基准，避免帧间统计跳变。匹配在 Oklab 空间做逐通道均值/方差映射，可选叠加 CDF 直方图修正（`affine_cdf`），另有 `affine_only` / `cdf_only`；`cdf_max_shift` 与 `cdf_chroma_guard` 防止饱和色被推得过深过艳。`frozen` 复用首帧的固定变换，`rolling` 保留旧版逐帧 EMA 行为。
注意 `dual_anchor` 会逐帧用当前帧的 mean/std 归一化，目标片段自身的曝光变化会被压平，淡出结束时可能看到明度回落；有曝光变化/淡出/溶解时推荐 `stable_anchor`：它只在**接缝局域**选锚点——参考侧在末尾 `max(2×ref_anchor_frames,16)` 帧里筛稳定帧并取最后 K 帧，目标侧只在开头同一窗口里筛稳定帧。
**场景切分对所有 `stat_mode` 生效**：参考 A 只用最后一个镜头段，目标 B 只用开头第一个镜头段，修正到目标第一个硬切处停止；切镜后的画面既不参与锚点，也不会继续被接缝映射改色。固定 B→A 映射按强度曲线混合，保留目标内部的曝光/对比动态。它同时自动限制整帧平均明度的净偏移、保持每帧输入 L 对比度，并按当前帧对比度降低溶解/闪白帧的修正强度，还会用相邻帧亮度识别开头 1–2 帧的瞬态过曝，再对亮度曲线做高斯时域平滑，把峰值摊到前后帧。平滑会在硬切/淡出处分段，不跨切镜扩散；目标首帧是否按闪光处理，会对比上一段视频末帧亮度来判断，接缝切镜/转场不处理。`cross_channel` 在 `stable_anchor` / `frozen` / `rolling` 下生效，`dual_anchor` 是逐通道映射，该参数无效。
**`seam` 模式用于分段续写的接缝**（上一段末尾 N 帧作为下一段开头的锚定帧）。`overlap_frames` 填 N（不能大于参考帧数）：输出的重叠区只保留参考帧，目标开头这 N 帧剔除，**输出即为合并好的成片**。接缝后每帧只做一次全局明度平移，把接缝首帧对到参考末尾 3 帧的明度中位数，再在 `fade_out` 帧内按 smoothstep 权重混合回原始值，窗口之外逐位不变。接缝后前 3 帧还会与参考末帧在静止像素上比较 0–1px / 1–2px 两个频段的纹理能量，差多少就按幅度比补回（限幅 0.6–1.6），随同一条曲线回落。接缝处明度差超过 8% 视为切镜/淡入，整段不修正；目标内首个硬切之后也不修正。该模式固定在 Oklab，只用到 `overlap_frames` / `fade_out` / `match_intensity` / `highlight_protect`。所有修正量都从画面实测，不依赖场景类型；边缘和人物轮廓的重绘跳动无法处理。
输出是「参考帧 + 修正后的目标帧」拼接，可直接替换原目标片段做对比。默认参数来自实际工作流：`window_size=3 / cdf_weight=0.50 / cross_channel=0.10 / cdf_max_shift=0.08 / cdf_chroma_guard=0.90`。

**EN** — Matches the tail color of the previous clip to the head of the next clip, replacing manual color grading. Ported from `SVI_AdvancedVideoMatchV2` in SVI_with_PainterI2V. The reference side builds a robust anchor from the last `ref_anchor_frames` frames (consistency-weighted against a single corrupted frame). The target side defaults to `dual_anchor`: frames start fully aligned to the reference baseline and smoothly interpolate back to the target clip's own tail baseline along a cosine curve, avoiding frame-to-frame statistic jumps. Matching runs in Oklab with per-channel mean/std plus optional CDF histogram correction (`affine_cdf`), with `affine_only` / `cdf_only` alternatives; `cdf_max_shift` and `cdf_chroma_guard` keep saturated colors from being pushed too deep or too vivid. `frozen` reuses a single transform computed from frame 0, and `rolling` preserves the old per-frame EMA behavior.
Note that `dual_anchor` normalizes every frame with its own mean/std, flattening the target clip's own exposure changes and potentially producing a brightness drop when the fade ends. For clips with exposure changes, fades or dissolves, prefer `stable_anchor`: it picks anchors **only near the seam** — the reference side filters stable frames inside its last `max(2×ref_anchor_frames,16)` frames and keeps the final K, while the target side filters stable frames inside the same-sized opening window.
**Scene segmentation applies to every `stat_mode`**: reference A only uses the final shot segment, target B only the first shot segment, and correction stops at the target's first hard cut. Post-cut frames therefore neither pollute the anchors nor keep receiving the seam transform. One fixed B→A transform is blended along the strength curve, preserving the target's internal exposure/contrast dynamics. It also caps the frame-mean luminance shift, preserves each frame's input L contrast, reduces correction strength on dissolve/flash frames according to their contrast, and detects transient overexposure at the start of the clip from neighbouring-frame luminance, then smooths the luminance curve with a Gaussian to spread the peak over adjacent frames. Smoothing is segmented at hard cuts/fades so it never blends across a cut; whether the target's first frame is treated as a flash is decided by comparing it with the previous clip's tail luminance, so seam cuts/transitions are left alone. `cross_channel` is active in `stable_anchor` / `frozen` / `rolling`; `dual_anchor` is a per-channel mapping where that parameter has no effect.
**`seam` is for chunked continuation** (the last N frames of one clip seed the next clip). Set `overlap_frames` to N (no larger than the reference): the output keeps only the reference frames for the overlap and drops the target's leading N frames, so **the output is the finished merged clip**. From the seam on, each frame gets a single global lightness offset so the first frame lands on the median lightness of the reference's last 3 frames, then blends back to the original values with a smoothstep weight over `fade_out` frames; frames beyond the window are untouched. The first 3 frames after the seam are also compared with the reference's last frame on static pixels for 0–1px / 1–2px texture energy, and the difference is compensated by amplitude ratio (clamped to 0.6–1.6), decaying along the same curve. A seam lightness gap above 8% is treated as a cut or fade-in and left alone, as is everything after the first hard cut inside the target. The mode always runs in Oklab and only uses `overlap_frames` / `fade_out` / `match_intensity` / `highlight_protect`. Every correction is measured from the frames, so it does not depend on scene type; edge and character-outline redraw popping cannot be fixed.
The output concatenates the reference frames with the corrected target frames, so it drops straight into a comparison or the next stage. Defaults come from a tuned workflow: `window_size=3 / cdf_weight=0.50 / cross_channel=0.10 / cdf_max_shift=0.08 / cdf_chroma_guard=0.90`.

---

## 仓库结构 / Layout

```
__init__.py                 注册入口 WEB_DIRECTORY=./ui · registration entry, WEB_DIRECTORY=./ui
nodes/                      节点后端 node back ends
  audio_filter/             Harshness Suppressor 及其 DSP 实现与脱离服务端可跑的测试
                            suppressor + its DSP core and tests that run without a server
  audio_styler/             Audio Styler 的预设与 DSP 实现 preset definitions & DSP core
ui/                         各节点的前端脚本 front-end scripts, served under /extensions/<pack name>/
tests/                      脱离服务端可跑的节点单测 node unit tests that run without a server
docs/model_reroute.md       Model Reroute 的用法、限制与兼容性表
                            usage, limits and compatibility matrix for Model Reroute
```

## 备注 / Notes

- 本包是个人工作流里长出来的工具集合，节点之间没有依赖关系，可以只用其中任意几个。
  These nodes grew out of one person's workflows. They don't depend on each other — use any subset.
- `audio_filter/dsp.py` 不依赖 ComfyUI，可直接 `python nodes/audio_filter/tests/test_dsp.py` 跑测试。
  `audio_filter/dsp.py` is ComfyUI-free; run `python nodes/audio_filter/tests/test_dsp.py` to test it standalone.
- 多个节点会**主动输出 None 或阻断下游**（Any Switch / Image Container / Text Container / Persistent Output / Mask Paint Output），这是设计而非 bug，相关小节各自说明了取舍。
  Several nodes deliberately output None or block downstream (Any Switch / Image Container / Text Container / Persistent Output / Mask Paint Output). That's design, not a bug — each section explains the trade-off.

## License

未附许可证文件 / No license file is included in this repository.
