# CosyVoice 使用文档（本仓库新增功能）

本文档汇总本仓库针对"语音合成 + 字幕生成"新增的脚本与命令。

## 脚本总览

| 脚本           | 职责                                                         |
| -------------- | ------------------------------------------------------------ |
| `gen.py`       | 合成音频（可选逐句 srt）                                     |
| `align_srt.py` | 对已有音频 + 已知文本做逐词/逐字时间戳字幕（ASR 只做时间戳） |
| `srt.py`       | 底层封装（`CosyVoiceSRT` + 对齐函数）                        |

**核心原则**：`gen.py` 只合成音频；`align_srt.py` 只做时间戳对齐，且**字幕文字 100% 使用你提供的原文**，ASR 不修改文字。

---

## 1. 环境准备

所有命令都在 conda 的 `cosyvoice` 环境中运行。

```bash
# 基础依赖（CosyVoice 本体，模型已下载到 pretrained_models/ 时仍需装 modelscope，
# 因为 cosyvoice.py 顶层无条件 import 它）
conda run -n cosyvoice pip install funasr modelscope   # FunASR 引擎（ASR 时间戳）
conda run -n cosyvoice pip install mlx-whisper         # mlx-whisper 引擎（Apple Silicon）
conda run -n cosyvoice pip install jieba               # 中文分词（逐词粒度需要）
```

> 说明：`modelscope` 是 CosyVoice 的硬依赖（`cosyvoice/cli/cosyvoice.py` 顶层无条件 `from modelscope import snapshot_download`），无论模型是否已在本地都必须安装。

---

## 2. 合成音频（`gen.py`）

### 参数

| 参数                     | 必填 | 说明                                                                                |
| ------------------------ | ---- | ----------------------------------------------------------------------------------- |
| `--voice`                | 是   | 参考音色（见下方"可用音色"）                                                        |
| `--text` / `--text-file` | 是   | 合成文本（二选一，优先 `--text-file`）                                              |
| `--model`                | 否   | `cosyvoice2`（默认）/ `cosyvoice3`                                                  |
| `--out`                  | 否   | 输出路径，默认 `output/audio.wav`。**按后缀自动选格式**：wav/flac/m4a/mp3           |
| `--bits`                 | 否   | wav 位深（默认 16 = PCM，体积为 32bit float 的一半；32 = IEEE Float）               |
| `--bitrate`              | 否   | 有损格式码率（`.m4a`/`.mp3`，默认 128k；语音建议 96k~128k）                         |
| `--srt`                  | 否   | 同步导出逐句 srt 路径（不传不导出）                                                 |
| `--srt-format`           | 否   | `srt`（默认）/ `vtt`                                                                |
| `--srt-range MIN MAX`    | 否   | 逐句字幕可见字数区间（默认 `12 24`）：短句合并到 MIN，超过 MAX 才在句内逗号处切；`0 0` = 不合并不切 |
| `--seed`                 | 否   | 随机种子，固定可复现                                                                |
| `--flow-steps`           | 否   | Flow 扩散步数（默认 10，原版行为）。降到 5 约快 20~35%，音质略降                    |
| `--speed`                | 否   | 语速倍率（默认 1.0）。>1 更快更短，字幕时间戳随之变化                               |
| `--sentence-pause`       | 否   | 句间停顿毫秒数（默认 0 = 不加）。在合成段之间插入静音，字幕自动顺延                 |
| `--auto-pause-chars`     | 否   | 长段落自动停顿阈值（默认 0 = 关闭）：段落字数超过该值时，在该段末尾自动插入停顿标记 |
| `--auto-pause-ms`        | 否   | 自动插入的停顿时长（毫秒，默认 500）                                                |
| `--threads`              | 否   | CPU 线程数（默认 0 = PyTorch 默认）；多进程并行时建议调小                           |
| `--jobs`                 | 否   | 并行进程数（默认 1 = 不并行）。按句切分多进程合成再拼接                             |
| `--seg-cache`            | 否   | 段落级缓存布尔值（默认 `true`）：`--seg-cache false` = 回到整篇流程                 |
| `--cache-dir`            | 否   | 段落缓存目录（默认 `<输出目录>/.cache/cv_seg`）                                     |
| `--join-gap-ms`          | 否   | 段间目标总间隙（毫秒，默认 400），实测即 400ms                                      |
| `--regen`                | 否   | 强制重新合成指定段落，如 `--regen 3,7`（1 起，旧版本保留）                          |
| `--config`               | 否   | 配置文件路径（默认脚本同目录的 `gen_config.yaml`）                                  |
| `--no-config`            | 否   | 忽略配置文件，只用命令行 + 内置默认值                                               |

### 配置文件 `gen_config.yaml`（可选）

仓库根目录的 `gen_config.yaml` 用来存放常用设置，省得每次敲一长串参数。

**优先级：命令行参数 > `gen_config.yaml` > 代码内置默认值**

```yaml
model: cosyvoice3 # 模型
voice: nice_mocangli # 音色
text: "" # 直接写文本
text_file: output/speech.txt # 从文件读文本（优先）
out: output/audio.m4a # 输出（后缀决定格式 wav/flac/m4a/mp3）
bits: 16 # wav 位深
bitrate: 96k # m4a/mp3 码率
srt: output/audio.srt # 字幕路径（空 = 不导出）
srt_format: srt
srt_range: [12, 24] # 字幕字数区间 [min, max]
flow_steps: 5 # Flow 步数
speed: 1.0 # 语速
auto_pause_chars: 0 # 长段落自动停顿阈值（0 = 关闭）
auto_pause_ms: 500 # 自动插入的停顿时长
threads: 0
jobs: 1
seed: 0
seg_cache: true # 段落级缓存（改哪段只重合成哪段）
cache_dir: "" # 空 = <输出目录>/.cache/cv_seg
join_gap_ms: 400 # 段落连接处的间隔（唯一控制段间静音的参数）
```

上面这份取值等价于以下命令（所以日常只需 `python gen.py`）：

```bash
python gen.py --model cosyvoice3 --voice nice_mocangli --text-file output/speech.txt \
  --out output/audio.m4a --srt output/audio.srt --flow-steps 5 --speed 1 --bitrate 96k
```

规则与用法：

- 文件里**没写的键** → 用代码默认值；写成**空字符串 `""`** → 视为"未设置"（该功能不启用）
- 命令行**显式传了某个参数** → 覆盖文件里的同名键（只有这一个参数被覆盖）
- 用 `--config other.yaml` 指定别的配置；用 `--no-config` 完全忽略配置
- 未识别的键会打印提示并忽略；数字写成字符串（如 `flow_steps: "5"`）会容错转换

```bash
# 日常：直接用配置（model/voice/text_file/out/srt/flow_steps/bitrate 全来自配置）
conda run -n cosyvoice python gen.py

# 临时覆盖其中几项，其余仍用配置
conda run -n cosyvoice python gen.py --voice man_surprise --text "换个音色试听"
conda run -n cosyvoice python gen.py --out output/audio.wav --bits 16   # 改回 16bit wav
conda run -n cosyvoice python gen.py --srt ""                          # 本次不导出字幕
conda run -n cosyvoice python gen.py --flow-steps 10                   # 本次用原版质量

# 完全不用配置（回到代码默认：cosyvoice2 / flow_steps 10 / 不导出字幕）
conda run -n cosyvoice python gen.py --no-config --voice man_surprise --text "测试"
```

> 注意：配置里的 `out` / `srt` 也是默认值，所以**不加 `--out` 时会写到配置指定的路径**
> （可能覆盖已有文件）。临时试验建议显式传 `--out`；要本次关闭字幕用 `--srt ""`。

> **路径基准**：`out` / `srt` / `text_file` / `cache_dir` 的相对路径一律以**配置文件所在目录**
> 为基准（无配置文件时 = 仓库根）。所以在任何目录执行 `python gen.py`，产物都固定落在仓库根的
> `output/` 下，不会跟着当前工作目录跑（早期版本按 cwd 解析，曾把产物写进 `pretrained_models/output/`）。

### 可用音色

`gen.py` 自动扫描 `asset/voices/` 下所有子目录（`man`、`nice`、`f-a`、`f-b`、`f-c`、`vivian`），格式为 `目录名_音色名`。例如：

```
man_surprise, man_normal, man_angry, man_happy, man_sad,
nice_caixukun, nice_guimi, nice_happy,
f-a_angry, f-b_wa, f-c_heihei, vivian_surprise, ...
```

运行 `python gen.py --help` 可查看完整列表。

### 示例

```bash
# 只合成音频
conda run -n cosyvoice python gen.py \
  --model cosyvoice2 --voice man_surprise \
  --text "什么？你说我图修歪了？不可能！" --out out.wav

# 从文件读文本
conda run -n cosyvoice python gen.py \
  --voice man_surprise --text-file tts.txt --out out.wav

# 合成音频 + 同步导出逐句 srt
conda run -n cosyvoice python gen.py \
  --voice man_surprise --text-file tts.txt \
  --out out.wav --srt out.sentence.srt

# 句间加 300ms 停顿
conda run -n cosyvoice python gen.py \
  --voice man_surprise --text-file tts.txt \
  --out out.wav --srt out.srt --sentence-pause 300
```

### 句间停顿（`--sentence-pause`）

默认 `0`：句子之间直接拼接，停顿完全由模型自己决定（通常比较短）。

传毫秒数（建议 **100~500**）后，会在**相邻合成段之间插入等长静音**：

- 停顿加在"**合成段**"边界，而不是每个句子。CosyVoice 会把相邻短句**合并成 60~80 字一段**
  以获得更自然的韵律，所以停顿大约每 1~2 句出现一次。
- 字幕时间轴会**自动顺延**，静音段不落字幕（表现为两条字幕之间的空档）
- 单段文本（短文本）不会插入停顿（没有相邻段）

实测（2 段文本）：`--sentence-pause 500` 使总时长 19.72s → 20.22s，字幕空档恰好 0.500s。

### 文本内停顿标记（自定义停顿位置）

如果只想在**特定位置**停顿，可直接在文本里写标记（优先级高于自动分段）：

| 写法                           | 含义                         |
| ------------------------------ | ---------------------------- |
| `[pause]` / `【停顿】`         | 停顿 300ms（默认值）         |
| `[pause:500]` / `【停顿:500】` | 停顿 500ms（可任意指定毫秒） |

```text
你好，这是第一句。[pause:800]这是第二句需要停顿一下。[pause]最后一句。
```

行为：

- 标记处把文本切成多段，**逐段合成**后在段间插入指定时长的静音
- 标记本身**不会朗读、也不进字幕**（表现为字幕之间的空档）
- 与 `--sentence-pause` 可叠加：标记管"指定位置"，`--sentence-pause` 管"其余段边界"
- 含标记时**自动改为单进程顺序合成**（忽略 `--jobs`），因为标记会决定分段结构

实测（`[pause:800]` + `[pause]`）：

- 音频里出现 **0.600s / 0.300s** 的静音段（样本数精确 14400 / 7200）
- 字幕空档为 **0.800s / 0.300s**，标记 token 零残留

> 注意：分段处两侧是**独立合成**的，段落衔接处的韵律可能略有断层（与 `--jobs` 的情形类似）。

### 长段落自动停顿（`--auto-pause-chars`）

不想在文本里手写 `[pause:xxx]` 时，可以按段落字数自动插入——**只在合成过程中生效，源文本文件不会被改写**。

```yaml
# gen_config.yaml
auto_pause_chars: 150 # 段落字数超过 150 时，在该段末尾自动补标记
auto_pause_ms: 500 # 补的标记是 [pause:500]
```

规则：

- **段落以换行分隔**（`text_file` 里一个自然段一行，段间空行）；字数按去掉发音注解 `{xìn}`、停顿标记、空白与标点后的可见字符数计算
- 段字数 **> `auto_pause_chars`** 时，在该段**末尾**补一个 `[pause:auto_pause_ms]`；不足阈值的段落不加
- 段末本来就有停顿标记时不重复插入（避免两段停顿叠加）
- 插入的标记与手写标记完全等价：切段合成、不朗读、不进字幕，字幕时间轴自动顺延
- 因为复用标记机制，**含自动停顿时会改为单进程顺序合成**（忽略 `--jobs`）
- `auto_pause_chars: 0`（默认）= 关闭；命令行可用 `--auto-pause-chars` / `--auto-pause-ms` 临时覆盖
- 只按**换行**分段：整篇挤在一行（没有换行）时不会触发，此时请按自然段换行，或改用 `--sentence-pause`

实测（`output/speech.txt` 共 71 段，可见字数 8~176，中位 63）：

- `auto_pause_chars: 150` → 只有最长的 1 段（176 字）末尾插入 `[pause:500]`
- `auto_pause_chars: 100` → 11 段超过阈值，插入 11 处
- 阈值调到 200 → 0 处（与"没有段落超过阈值"的提示一致）

### 段落级缓存与段间间隙（`--seg-cache` / `--join-gap-ms`）

默认开启。文本按 **一个非空行 = 一个段落** 逐段合成，每段按「段落文本哈希 + 配置指纹」缓存：
改哪段只重合成哪段，其余直接复用历史音频，输出音频与字幕时间轴每次重新拼接、重算。

```bash
# 首次：逐段合成（日志列出每段耗时）
conda run -n cosyvoice python gen.py --text-file output/speech.txt \
  --out output/audio.m4a --srt output/audio.srt

# 再跑一次：全部命中，输出与上次逐字节相同（wav/srt 的 sha1 一致）
# 改了第 2 段：只重合成第 2 段，第 1、3 段复用

# 对某段"抽卡"：强制重合成第 3、7 段，旧版本保留为变体 v0，新版本 v1（默认取最新）
conda run -n cosyvoice python gen.py --regen 3,7

# 一键回到旧行为（整篇合成，无缓存）
conda run -n cosyvoice python gen.py --seg-cache false
```

相关配置（也可用同名命令行参数临时覆盖）：

| 键            | 默认   | 说明                                                 |
| ------------- | ------ | ---------------------------------------------------- |
| `seg_cache`   | `true` | 布尔值；`false` = 回到整篇流程，行为与旧版本完全一致 |
| `cache_dir`   | `""`   | 空 = `<输出目录>/.cache/cv_seg/<配置指纹>/`          |
| `join_gap_ms` | `400`  | 段落连接处的间隔（毫秒），**唯一控制段间静音的参数** |

段落音频的首尾静音在合成后一律裁到语音边界（保留 0ms），连接处再按 `join_gap_ms` 精确插入静音：

| 设置               | 段间实测                               |
| ------------------ | -------------------------------------- |
| `join_gap_ms: 400` | 400ms                                  |
| `join_gap_ms: 50`  | 50ms                                   |
| `join_gap_ms: 0`   | 0ms（直接相接，仅 5ms 淡入淡出防爆音） |

- 全篇**开头/结尾也不留白**（第一个字紧贴 0 秒，最后一个字后直接结束）
- 段首/段尾的 `[pause:800]` 仍然覆盖该边界的间隔（严格 800ms），与 `join_gap_ms` 取其一
- 模型自带的 0.14~0.66s 随机首尾静音被裁掉，所以整体时长可预期（段落正文 + 固定间隔）

缓存怎么用（默认就生效，不需要额外参数）：

| 操作                 | 结果                                                                    |
| -------------------- | ----------------------------------------------------------------------- |
| 同一条命令再执行一次 | 全部命中缓存，0 段重合成，输出逐字节相同                                |
| 改了某段文本         | 只有那一段 miss，其余命中（按文本哈希自动匹配，换序、增删段都不会错配） |
| `--regen 3,7`        | **显式绕过**缓存，强制重合成第 3、7 段（旧版本保留为变体）              |
| `--seg-cache false`  | 完全不用缓存，回到整篇流程                                              |
| 改了 `join_gap_ms`   | 段音频不变 → 全部命中，只重算拼接与字幕时间轴                           |

规则细节：

- **间隙严格等于 `join_gap_ms`**：每段音频首尾已裁到语音边界（0ms 空白），
  拼接时直接插入 `join_gap_ms` 长度的静音，所以实测就是目标值（标记边界例外，见下）
- **`--regen` 的序号是"本次运行时"的段落序号**（按 `text_file` 的非空行从 1 数起），
  执行时会打印被强制重合成的段落开头，方便核对；缓存键是**段落文本的哈希**，所以增删段落不会错配：
  文本变了的段落自动 miss、没变的段继续命中（两段文本完全相同时共享同一条缓存，这是有意的去重）
- 边界顺序：段首标记 → 上段与本段之间；段尾标记 → 本段与下段之间；同处多个标记相加
- **显式标记优先**：段落**边界**上的 `[pause:800]`（写在段首或段尾）让该处间隙严格等于 800ms，
  此时不使用 `join_gap_ms`；边界处连续多个标记取和
- 段**内**的标记仍按原值插入；`sentence_pause` 语义不变（只作用于段内分段）
- 裁剪判据：`-40 dB` RMS、10ms 帧，且要求**持续语音 40ms** 才算语音边界
  （避免模型偶发的单帧毛刺被当成语音起点，导致间隙多出 0.4~0.5s）
- **指纹** = model / voice / 参考音频内容哈希 / flow_steps / speed / sentence_pause /
  auto_pause_chars / auto_pause_ms / `srt_range` 的 min（沿用旧字段名，旧缓存不会失效）。
  任一变化 → 整体失效重合成，避免旧音频冒充新参数结果；
  `join_gap_ms` 不在指纹里（它只影响拼接，不影响段音频）；
  `srt_range` 的 max 也不在——它只改字幕断句，命中缓存时按原文重排字幕，不重合成音频
- 段落级模式强制单进程顺序合成（`--jobs > 1` 会提示并忽略）
- 段落越短固定开销占比越高：每段约 15~25s（含字幕），短句多的文本请适度合并段落

实测（3 段冒烟，cosyvoice3 / flow_steps 5）：

| 场景        | 结果                                                                           |
| ----------- | ------------------------------------------------------------------------------ |
| 首跑        | 3 段合成，43.8s                                                                |
| 二跑        | 3 段命中，0.0s，wav/srt 的 sha1 与前次完全一致                                 |
| 改第 2 段   | 只重合成 1 段（16.8s），其余 2 段复用                                          |
| `--regen 2` | 只重合成第 2 段并生成变体 v1；`--regen 2,9` 会警告 9 越界并忽略                |
| 段间间隙    | 默认边界实测 **800ms**（该处 `[pause:800]`）与 **400ms**（默认 `join_gap_ms`） |
| 字幕        | 条数不重叠、时间轴随拼接顺延，无空洞                                           |

---

## 3. 逐词/逐字时间戳字幕（`align_srt.py`）

对**已合成**的音频 + 已知文本，用 ASR 提取时间戳并映射回原文，生成逐词/逐字 srt。

### 参数

| 参数                     | 必填 | 说明                                                                          |
| ------------------------ | ---- | ----------------------------------------------------------------------------- |
| `--audio`                | 是   | 已合成的 wav 路径                                                             |
| `--text` / `--text-file` | 是   | 已知文本（二选一，优先 `--text-file`）                                        |
| `--engine`               | 是   | `funasr` 或 `mlx-whisper`                                                     |
| `--granularity`          | 否   | `word`（默认，jieba 分词）/ `char`（逐字）                                    |
| `--model`                | 否   | mlx-whisper 模型 id（默认 `mlx-community/whisper-large-v3-mlx`）；funasr 忽略 |
| `--out`                  | 否   | 输出字幕路径（不传则打印到 stdout）                                           |
| `--format`               | 否   | `srt`（默认）/ `vtt`                                                          |

### 示例

```bash
# FunASR，词级（默认）
conda run -n cosyvoice python align_srt.py \
  --audio output/audio.wav --text-file output/speech.txt \
  --engine funasr --out output/audio.funasr.word.srt

# mlx-whisper，词级
conda run -n cosyvoice python align_srt.py \
  --audio output/audio.wav --text-file output/speech.txt \
  --engine mlx-whisper --out output/audio.mlx.word.srt

# 逐字粒度
conda run -n cosyvoice python align_srt.py \
  --audio output/out.wav --text-file output/speech.txt \
  --engine funasr --granularity char --out output/out.char.srt
```

### 后处理规则（自动生效，两种粒度都适用）

1. **纯标点不单独成条**：标点的时间并入前一条目；仅句尾的问号 `？?`、感叹号 `！!`
   保留文本追加到前一条（如 `好，真棒？` → `好` / `真棒？`）。开头的纯标点直接跳过。
2. **首尾未对齐段压缩**：ASR 未对齐到的首尾字符（多位于静音或文本与音频略有出入处）
   其时间会被压缩到锚点旁最多 0.6 秒的短窗口，**既不覆盖长静音、也不丢失文本**
   （如开头 0~0.9s 静音不会出现在字幕时间段里）。
3. **文字始终来自你的原文**，ASR 只提供时间戳。

> 注：句子级字幕（`gen.py --srt`）另有规则：句尾只保留问号/感叹号，见第 6 章。

---

## 4. 完整工作流（推荐）

```bash
# 1. 文本存成文件（避免命令行转义，长文本更稳）
cat > tts.txt <<'EOF'
今天天气真好。我们出去玩吧。晚上吃什么？
EOF

# 2. 合成音频
conda run -n cosyvoice python gen.py \
  --voice man_surprise --text-file tts.txt --out out.wav

# 3. 用两个 ASR 引擎分别对齐，对比效果与速度
conda run -n cosyvoice python align_srt.py --audio out.wav --text-file tts.txt \
  --engine funasr --out out.funasr.word.srt
conda run -n cosyvoice python align_srt.py --audio out.wav --text-file tts.txt \
  --engine mlx-whisper --out out.mlx.word.srt
```

---

## 5. 引擎效率参考（实测）

同一段约 100 秒中文音频、同机 Apple Silicon 实测：

| 引擎                     | 端到端耗时 | 说明                  |
| ------------------------ | ---------- | --------------------- |
| FunASR (`paraformer-zh`) | ~22s       | CPU onnx 推理，快     |
| mlx-whisper (`large-v3`) | ~194s      | 模型大（1550M），较慢 |

- **追求速度** → 用 `funasr`
- **追求效果**（复杂音频/口音/噪声）→ 用 `mlx-whisper`，或用 `--model` 指定小模型（如 `whisper-medium` / `whisper-small`）提速

---

## 6. 字幕断句规则（逐句模式）

`gen.py --srt` 的逐句字幕由 `srt.py` 处理，规则：

- **先切句、再切分句**：先按句末标点（`。！？…!?`）切句，句子是最小单位——
  一条字幕不会跨两个句子，句子的尾巴也不会被划到下一条里去
- 长度由 `--srt-range MIN MAX`（配置 `srt_range: [min, max]`，默认 `12 24`）一个参数控制：
  句子不足 MIN 时与相邻句合并成一组（合并后不超过 MAX）；
  只有**超长句**（可见字数 > MAX）才在**句子内部**按逗号/顿号/分号/冒号切分句，
  每片不少于 MIN；普通长度的句子不会被切开
- `min` 是硬下限、`max` 是软上限：句内每片仍要求 ≥ MIN，所以 `MIN 12 / MAX 10` 这种配置
  等同于不切；想要更细的粒度就把 MIN 一起调小（如 `8 16`）
- 特殊写法：`[0, 0]` = 只按句末标点切（不合并不在句内切）；`[12, 0]` = 只合并不切
- 合成时 frontend 按 token 预算切段，切点可能落在逗号处（把一句话劈成两段），
  字幕会把这种跨段接缝重新接回同一条
- 每条字幕句尾只保留问号 `？?` 和感叹号 `！!`，去掉其它标点；会跨过结尾的引号/括号清理，
  如 `“很伤害脑子。”` → `“很伤害脑子”`
- **引号归位**：上游切分可能把闭合引号 `”` 切给下一句，导致出现只含一个 `”` 的孤立条目。
  这里会把字幕开头的收尾标点（`”`、`）`、`。` 等，不含开引号 `“`）挪回上一条结尾
- **去除换行**：映射回原文时若跨行，会把文本内换行去掉（含中文的片段直接去空白），
  避免一条字幕显示成多行

---

## 7. 发音注解（注释式音标）

读错的字可以用**注释式拼音注解**修正：在字后面用花括号标注带调拼音。

### 语法

```
信{xìn}    # 字 + {带调拼音}
给{jǐ}予   # 如 example.py 的 hotfix 示例"给予"读 jǐ
阿{ā}      # 零声母音节整体作为韵母
```

### 行为（自动处理，无需手动拆分）

| 用途      | 展开结果                                              |
| --------- | ----------------------------------------------------- |
| TTS 合成  | `信{xìn}` → `[x][ìn]`（CosyVoice3 hotfix 拼音 token） |
| 字幕/对齐 | `信{xìn}` → `信`（剥除注解，保留干净原字）            |

- `gen.py`：合成用展开拼音的文本；`--srt` 逐句字幕自动用剥除注解的干净文本
- `align_srt.py`：自动剥除注解，对齐与字幕均使用干净原文
- **仅 `--model cosyvoice3` 支持**拼音 hotfix（CosyVoice2 无拼音 token），用 cosyvoice2 时会打印警告
- 拼音必须带声调符号（如 `xìn` 不是 `xin`），声母/韵母需在 `CosyVoice3Tokenizer` 支持列表内（`cosyvoice/tokenizer/tokenizer.py:295`）

### 示例

```bash
# speech.txt 第20行：信{xìn}负责提高关系的可预测性
# 合成（音频里"信"读 xìn）
conda run -n cosyvoice python gen.py --model cosyvoice3 \
  --voice man_surprise --text-file speech.txt --out out.wav --srt out.sentence.srt

# 对齐（字幕里显示干净的"信"）
conda run -n cosyvoice python align_srt.py --audio out.wav \
  --text-file speech.txt --engine funasr --out out.word.srt
```

> 也可以直接用 CosyVoice3 原生替换式语法 `[x][ìn]`（字被拼音替换），但字幕与对齐需另备干净文本。推荐注释式 `信{xìn}`，一份文本同时服务合成与字幕。

---

## 8. 常见问题

**Q: 为什么必须装 modelscope？**
A: `cosyvoice/cli/cosyvoice.py` 顶层无条件 `from modelscope import snapshot_download`，不装就无法 import CosyVoice。

**Q: FunASR 报"ASR 未能提取任何字级时间戳"？**
A: 需使用 `paraformer-zh` 模型（`srt.py` 已默认），且**不能加标点模型**（否则 text 变连续文本无法逐字对齐）。当前 `srt.py` 已正确配置。

**Q: 字幕文字会被 ASR 改掉吗？**
A: 不会。`align_srt.py` 用你提供的 `--text`/`--text-file` 作为最终字幕文字，ASR 只提供声学时间戳，通过 `difflib` 对齐映射回原文。

**Q: 如何看完整参数列表？**
A: `python gen.py --help` / `python align_srt.py --help`（无需 conda 环境即可查看，重依赖已延迟加载）。

---

## 9. 合成性能调优（gen.py）

纯 CPU（如 Apple Silicon 未启用 GPU）下合成较慢。在 M3 / 8 核 / 16GB 上实测（RTF = 计算耗时 ÷ 音频时长）：

### 耗时构成

| 阶段             | 占比 | 说明                      |
| ---------------- | ---- | ------------------------- |
| **Flow（扩散）** | ~50% | 受 `--flow-steps` 控制    |
| **LLM 解码**     | ~45% | 逐 token 自回归，难以调节 |
| HiFiGAN 声码器   | ~5%  | —                         |

总体 RTF ≈ **6.4**（即 1 分钟音频需约 6.4 分钟计算）。

### 可用旋钮

| 参数             | 效果                                      | 质量影响                                        |
| ---------------- | ----------------------------------------- | ----------------------------------------------- |
| `--flow-steps 5` | 实测 **快 20~35%**（RTF 6.4→4.4 左右）    | 细节略降；<5 步会变差（3 步实测反而更慢且失真） |
| `--speed 1.2`    | 音频按倍率变短，Flow/声码器随之少算       | 只是语速变快，音质不变                          |
| `--threads N`    | 默认用全部核心；多进程并行时建议设 4 左右 | 无                                              |

```bash
# 推荐组合：质量与速度折中
conda run -n cosyvoice python gen.py --model cosyvoice3 --voice nice_mocangli_short \
  --text-file output/speech.txt --out output/audio.wav --srt output/audio.srt \
  --flow-steps 5
```

### 已排除的方案

- **Apple GPU（MPS）**：实测仅快约 5%，因为瓶颈是逐 token 算子调度而非算力，且上层代码有 `float64`（MPS 不支持）需回退。
- **fp16 / TensorRT / vLLM**：CosyVoice 仅在 CUDA 下支持，Mac 不可用。

### 并行模式 `--jobs`（慎用，内存敏感）

按句末标点把文本切成 N 段，启动 N 个子进程并行合成，父进程负责拼接音频、
并把各段字幕时间轴整体平移后合并（已实现 `--jobs N`，默认 1 不启用）。

**16GB 内存机器实测：`--jobs 2` 反而更慢**（344s vs 单进程约 165s），原因：

- 每个进程常驻内存约 **5GB**，2 个进程 + 系统已用内存导致 **swap 大量写入**（实测 swap 已用 10GB）
- CPU 利用率反而降到 164%（单进程是 340%），时间耗在换页上

结论：

| 机器内存 | 建议                                            |
| -------- | ----------------------------------------------- |
| 16GB     | **不要用 `--jobs`**，用 `--flow-steps 5` 就够了 |
| ≥32GB    | 可试 `--jobs 2`（配合 `--threads 4`）           |

另外注意：各段是独立合成的，段落拼接处可能有**轻微韵律断层**（以及各段自带的首尾静音会叠加成略长的停顿），建议先小文本试听。

### 输出体积 / 音频格式

WAV 是**未压缩**格式，体积只取决于 采样率 × 位深 × 时长。上游原代码调用
`torchaudio.save(path, speech, sr)` 时**不指定位深**，而 torchaudio 对 float 张量默认写
IEEE Float(32bit)，因此体积翻倍：

| 位深                                     | 每小时  | 16.7 分钟 |
| ---------------------------------------- | ------- | --------- |
| 32-bit float（上游默认）                 | ~330 MB | 91.5 MB   |
| **16-bit PCM（本项目默认 `--bits 16`）** | ~165 MB | 45.7 MB   |

**按扩展名自动选择格式**：`--out` 用什么后缀就输出什么格式（wav/flac/m4a/mp3），
有损格式可用 `--bitrate` 指定码率（默认 128k）。

```bash
# 无损
... --out audio.flac
# 有损压缩
... --out audio.m4a --bitrate 128k
... --out audio.mp3 --bitrate 96k
```

同一段 16.7 分钟语音（24kHz 单声道）实测：

| 格式               | 体积    | SNR（解码后 vs 原音频） | 说明                                 |
| ------------------ | ------- | ----------------------- | ------------------------------------ |
| wav 32-bit float   | 91 MB   | —                       | 上游默认                             |
| **wav 16-bit PCM** | 45.7 MB | ~81 dB                  | 本项目默认，听感无损（CD 标准）      |
| **flac**           | 48 MB   | ~79 dB                  | **无损**（保留精度），体积≈16bit PCM |
| m4a AAC 128k       | 13 MB   | 42.7 dB                 | 有损，语音通常听不出                 |
| m4a AAC 96k        | 12.6 MB | 39.9 dB                 | 有损，语音一般可接受                 |
| mp3 96k            | 11.4 MB | 25.9 dB                 | 有损（同码率下不如 AAC）             |
| m4a AAC 64k        | 8.0 MB  | 28.7 dB                 | 有损，可能出现可闻 artifact          |

参考尺度：磁带 ~50 dB、黑胶 ~60 dB、CD ~96 dB。要点：

- **m4a/mp3 是"有损"，一定会降质量**（SNR 从 81 dB 掉到 26~43 dB），只是语音在
  ≥96k 时通常听不出。
- 想要"又小又无损"→ 用 **`.flac`**（48 MB，是 91 MB 的一半，且无质量损失）。
- 想进一步瘦身 → `.m4a --bitrate 96k`（12.6 MB）；低于 64k 开始有可闻瑕疵。
- 生成 `.m4a/.mp3` 需要 **ffmpeg**（macOS: `brew install ffmpeg`）。
