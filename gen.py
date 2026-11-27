#!/usr/bin/env python3
"""gen.py — CosyVoice 语音合成脚本（本项目二次开发）。

功能
----
1. 零样本复刻合成：--model cosyvoice2/cosyvoice3 + --voice 参考音色
2. 注释式发音纠音：文本写 信{xìn} → 合成读 xìn，字幕显示"信"（仅 cosyvoice3）
3. 可选逐句字幕：--srt（srt/vtt）。先切句再切分句：一条字幕不跨句、
   不在句中切断（只有超长句才在逗号处切开）；自动处理短句合并、句尾标点、引号归位
4. 句间停顿：--sentence-pause 毫秒（合成段之间插静音）；
   文本内标记 [pause] / [pause:500] / 【停顿:500】可精确指定停顿位置，标记不朗读、不进字幕
5. 长段落自动停顿：--auto-pause-chars N + --auto-pause-ms（段落字数超过 N 时，
   自动在该段末尾补一个 [pause:ms] 标记；只作用于合成时的内存文本，不改源文本）
6. 段落级缓存：文本按"一个非空行 = 一段"逐段合成并缓存（--seg-cache，默认开），
   改哪段只重合成哪段；--regen 3,7 强制重合成指定段落并保留旧版本
7. 段间间隔：--join-gap-ms（默认 400）精确控制段落连接处的静音；段落首尾静音会被裁掉，
   字幕时间轴按裁剪与拼接重算
8. 可选加速：--flow-steps（默认 10）、--speed、--threads、--jobs（并行）

配置
----
默认读取脚本同目录的 gen_config.yaml（用 --config 换路径，--no-config 忽略）。
优先级：命令行参数 > gen_config.yaml > 本文件内置默认值（CONFIG_DEFAULTS）。
配置文件里空字符串 "" 视为"未设置"；未识别的键会提示后忽略。

路径
----
out / srt / text_file / cache_dir 中的相对路径一律以**配置文件所在目录**为基准
（无配置文件时 = 本脚本所在目录，即仓库根）。因此无论从哪个目录执行
`python gen.py`，产物都固定落在仓库根下（默认 output/），不会随工作目录漂移。

输出格式（按 --out 后缀自动选择）
--------------------------------
.wav   默认，16-bit PCM。--bits 16/32 可选；32bit = 上游 torchaudio 默认行为
       （注意：torchaudio.save 对 float 张量默认写 IEEE Float 32bit，体积翻倍）
.flac  无损压缩，体积 ≈ 16bit PCM，无质量损失
.m4a   AAC 有损，码率用 --bitrate（默认 128k）
.mp3   MP3 有损，码率用 --bitrate（默认 128k）

flac/m4a/mp3 需要 ffmpeg（macOS: brew install ffmpeg）：先落一个中间 wav，
再交给 ffmpeg 编码，完成后自动删除中间文件。

实测体积 / 质量（16.7 分钟、24kHz 单声道；SNR = 解码回放 vs 原音频）
--------------------------------------------------------------
wav 32bit   91    MB   （上游默认，体积最大）
wav 16bit   45.7  MB   ~81 dB  ← 本项目默认，听感无损
flac        48    MB   ~79 dB  ← 无损且体积减半
m4a 128k    13    MB   42.7 dB
m4a 96k     12.6  MB   39.9 dB  ← 语音推荐
m4a 64k     8.0   MB   28.7 dB  （可能出现可闻瑕疵）

与上游的差异：上游 example.py / runtime client 直接 torchaudio.save 且不指定位深
（因此是 32bit float）。本脚本默认 16bit 以减半体积；需要上游行为时传 --bits 32。
详细说明见 USAGE.md。

# 示例（用户常用命令）：
# python gen.py --model cosyvoice3 --voice nice_mocangli --text-file output/speech.txt --out output/audio.m4a --srt output/audio.srt --flow-steps 5 --speed 1 --bitrate 96k
"""
import sys
import os
import re
import json
import time
import hashlib
import argparse
from typing import Any

# 本脚本（仓库根）目录。所有相对路径都以它为基准，避免随当前工作目录漂移。
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Matcha-TTS 子模块：上游写的是相对路径 'third_party/Matcha-TTS'，只在仓库根
# 目录下执行时才生效（在别的目录跑会 No module named 'matcha'），改为绝对路径。
sys.path.append(os.path.join(SCRIPT_DIR, 'third_party', 'Matcha-TTS'))
# 重依赖（torch / hyperpyyaml / onnxruntime 等）延迟到解析参数后再导入，
# 方便在未装依赖的环境里先跑 --help / 参数校验。
_IMPORTS = None


def _load_deps():
    global _IMPORTS
    if _IMPORTS is not None:
        return _IMPORTS
    from cosyvoice.cli.cosyvoice import AutoModel
    from cosyvoice.utils.common import set_all_random_seed
    import torch
    import torchaudio
    _IMPORTS = (AutoModel, set_all_random_seed, torch, torchaudio)
    return _IMPORTS

# 支持的模型 -> (本地模型目录, 是否 chat 式 prompt)
# 用绝对路径：AutoModel 靠 os.path.exists(model_dir) 判断本地是否已有模型，
# 相对路径会随工作目录漂移，指错时会去 ModelScope 重新下载几个 GB。
MODELS = {
    'cosyvoice2': (os.path.join(SCRIPT_DIR, 'pretrained_models', 'CosyVoice2-0.5B'), False),
    'cosyvoice3': (os.path.join(SCRIPT_DIR, 'pretrained_models', 'Fun-CosyVoice3-0.5B'), True),
}

# CosyVoice3 是 chat 式 LLM，prompt 文本需要这个前缀
CV3_PROMPT_PREFIX = 'You are a helpful assistant.<|endofprompt|>'

# 参考音色目录：本仓库 asset/voices（已从 F5-TTS/voices 拷入）。
# 如需调整，可改为绝对路径或其它目录。
VOICES_ROOT = os.path.join(SCRIPT_DIR, 'asset', 'voices')


def _discover_voice_dirs():
    """自动扫描 VOICES_ROOT 下所有子目录作为音色分组。"""
    if not os.path.isdir(VOICES_ROOT):
        return []
    return sorted(
        d for d in os.listdir(VOICES_ROOT)
        if os.path.isdir(os.path.join(VOICES_ROOT, d))
    )


def discover_voices():
    """扫描 VOICES_ROOT 所有子目录下的 {name}.wav + 同名 {name}.txt"""
    voices = {}
    for d in _discover_voice_dirs():
        base = os.path.join(VOICES_ROOT, d)
        if not os.path.isdir(base):
            continue
        for f in sorted(os.listdir(base)):
            if not f.endswith('.wav'):
                continue
            name = os.path.splitext(f)[0]
            txt = os.path.join(base, name + '.txt')
            if not os.path.exists(txt):
                print('警告：{} 缺少同名文字稿，跳过'.format(os.path.join(base, f)))
                continue
            with open(txt, 'r', encoding='utf-8') as fh:
                transcript = fh.read().strip()
            voices['{}_{}'.format(d, name)] = (os.path.join(base, f), transcript)
    return voices


def _fmt_desc(path, bits, bitrate):
    """输出格式的文字描述（仅用于打印）。"""
    ext = os.path.splitext(path)[1].lower().lstrip('.') or 'wav'
    if ext == 'wav':
        return '{}-bit PCM'.format(bits)
    if ext == 'flac':
        return 'FLAC 无损'
    return '{} {}'.format(ext.upper(), bitrate)


def _fmt_size(path):
    """文件体积文本（<1MB 用 KB）。"""
    size = os.path.getsize(path)
    return '{:.0f} KB'.format(size / 1024) if size < 1048576 else '{:.1f} MB'.format(size / 1048576)


def _save_audio(path, speech, sample_rate, bits, bitrate='128k'):
    """按输出扩展名保存音频。

    - .wav  ：直接写（bits=16 为 PCM，体积是 32bit float 的一半）
    - .flac ：无损压缩，用 ffmpeg 从 float 源编码（真正无损）
    - .m4a/.mp3：有损压缩，需要 ffmpeg（macOS: brew install ffmpeg）

    有损格式先落一个中间 wav 再交给 ffmpeg，避免依赖 torchaudio 的编码后端。
    """
    import shutil
    import subprocess
    import torchaudio

    ext = os.path.splitext(path)[1].lower().lstrip('.')

    if ext in ('', 'wav'):
        if bits == 16:
            torchaudio.save(path, speech, sample_rate,
                            encoding='PCM_S', bits_per_sample=16)
        else:
            torchaudio.save(path, speech, sample_rate)
        return

    if ext not in ('flac', 'm4a', 'mp3'):
        raise ValueError('不支持的输出格式 .{}（支持 wav/flac/m4a/mp3）'.format(ext))

    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise RuntimeError('输出 .{} 需要 ffmpeg，请先安装：brew install ffmpeg'.format(ext))

    codec = {'flac': 'flac', 'm4a': 'aac', 'mp3': 'libmp3lame'}[ext]
    # 无损格式用 32bit 中间件（保真），有损格式用 16bit 即可
    tmp_bits = 32 if ext == 'flac' else 16
    tmp = path + '.tmp.wav'
    if tmp_bits == 16:
        torchaudio.save(tmp, speech, sample_rate, encoding='PCM_S', bits_per_sample=16)
    else:
        torchaudio.save(tmp, speech, sample_rate)
    try:
        cmd = [ffmpeg, '-y', '-loglevel', 'error', '-i', tmp, '-c:a', codec]
        if ext != 'flac':
            cmd += ['-b:a', bitrate]
        cmd.append(path)
        subprocess.run(cmd, check=True)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _patch_flow_steps(cosyvoice, steps):
    """覆盖 Flow 扩散步数（上游硬编码 n_timesteps=10，见 cosyvoice/flow/flow.py）。

    步数越少，Flow（占总耗时约 50%）越快，但细节质量略降。
    这里用运行时包装实现，不改动上游源码。
    """
    decoder = cosyvoice.model.flow.decoder
    orig_forward = decoder.forward

    def _patched_forward(mu, mask, **kwargs):
        kwargs['n_timesteps'] = steps
        return orig_forward(mu, mask, **kwargs)

    decoder.forward = _patched_forward


_SENT_END_CHARS = '。？！…!?；;'


def _split_text_for_jobs(text, n):
    """把文本按句末标点尽量均分成 n 段（不切在发音注解 {} 内）。

    返回分段列表；可用的句末切点不足时会返回较少段数。
    """
    depth = 0
    cuts = []
    for i, ch in enumerate(text):
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth = max(0, depth - 1)
        elif depth == 0 and ch in _SENT_END_CHARS:
            if i + 1 < len(text):      # 末位切点会生成空段，跳过
                cuts.append(i + 1)
    n = min(n, len(cuts) + 1)
    if n <= 1:
        return [text]

    target = len(text) / float(n)
    parts = []
    start = 0
    for k in range(1, n):
        want = target * k
        remain = [c for c in cuts if c > start]
        if not remain:
            break
        best = min(remain, key=lambda c: abs(c - want))
        parts.append(text[start:best])
        start = best
    parts.append(text[start:])
    return [p for p in parts if p.strip()]


def _run_parallel(args, tts_text):
    """按句切分文本，多进程并行合成，再合并音频与字幕。

    返回 True 表示已接管输出（成功或失败）；False 表示应回退单进程。
    """
    import subprocess
    import shutil
    import tempfile
    import torch
    import torchaudio
    from srt import parse_srt, build_srt, build_vtt, shift_leading_punct

    parts = _split_text_for_jobs(tts_text, args.jobs)
    if len(parts) < 2:
        return False

    jobs = len(parts)
    cpu = os.cpu_count() or 4
    threads = args.threads if args.threads > 0 else max(1, cpu // jobs)
    if jobs > 2:
        print('提示：并行数 {} 较大，每个进程约占 5GB 内存，16GB 机器建议 ≤2'.format(jobs))

    out_dir = os.path.dirname(os.path.abspath(args.out)) or '.'
    os.makedirs(out_dir, exist_ok=True)
    work = tempfile.mkdtemp(prefix='.cvjobs_', dir=out_dir)
    print('并行合成：{} 段，每进程 {} 线程，工作目录 {}'.format(jobs, threads, work))
    for idx, p in enumerate(parts):
        print('  段{}: {} 字'.format(idx + 1, len(p)))

    script = os.path.abspath(__file__)
    procs = []
    for idx, part in enumerate(parts):
        tf = os.path.join(work, 'part{}.txt'.format(idx))
        with open(tf, 'w', encoding='utf-8') as fh:
            fh.write(part)
        # 父进程已完成配置合并，子进程用 --no-config 避免重复套用配置文件
        cmd = [sys.executable, script, '--no-config',
               '--model', args.model, '--voice', args.voice,
               '--text-file', tf,
               '--out', os.path.join(work, 'part{}.wav'.format(idx)),
               '--srt', os.path.join(work, 'part{}.srt'.format(idx)),
               '--srt-format', 'srt',
               '--srt-range', str(args.srt_range[0]), str(args.srt_range[1]),
               '--bits', str(args.bits),
               '--bitrate', str(args.bitrate),
               '--flow-steps', str(args.flow_steps),
               '--speed', str(args.speed),
               '--threads', str(threads),
               '--seed', str(args.seed + idx),
               '--sentence-pause', str(args.sentence_pause),
               '--jobs', '1']
        procs.append(subprocess.Popen(cmd))

    failed = [i for i, p in enumerate(procs) if p.wait() != 0]
    if failed:
        print('并行合成失败（段 {}），未合并输出。工作目录保留：{}'.format(failed, work))
        return True

    # 合并音频 + 平移字幕时间轴（分段之间同样加句间停顿）
    pause_sec = args.sentence_pause / 1000.0
    audios = []
    segments = []
    offset = 0.0
    sr = 0
    for idx in range(jobs):
        w, sr = torchaudio.load(os.path.join(work, 'part{}.wav'.format(idx)))
        if audios and pause_sec > 0:
            audios.append(torch.zeros(1, int(round(pause_sec * sr)), dtype=w.dtype))
            offset += pause_sec
        audios.append(w)
        duration = w.shape[1] / sr
        srt_file = os.path.join(work, 'part{}.srt'.format(idx))
        if os.path.exists(srt_file):
            with open(srt_file, encoding='utf-8') as fh:
                for e in parse_srt(fh.read()):
                    segments.append({'text': e['text'],
                                     'start': e['start'] + offset,
                                     'end': e['end'] + offset})
        offset += duration

    # 分段边界处可能残留开头的收尾标点（如闭合引号），归位到上一条
    segments = shift_leading_punct(segments)

    speech = torch.cat(audios, dim=1) if len(audios) > 1 else audios[0]
    _save_audio(args.out, speech, sr, args.bits, args.bitrate)
    print('已保存到 {}（时长 {:.2f}s，{} 段拼接，{}，{}）'.format(
        args.out, speech.shape[1] / sr, jobs,
        _fmt_desc(args.out, args.bits, args.bitrate), _fmt_size(args.out)))
    if args.srt:
        content = build_vtt(segments) if args.srt_format == 'vtt' else build_srt(segments)
        with open(args.srt, 'w', encoding='utf-8') as fh:
            fh.write(content)
        print('已导出逐句字幕到 {}（{} 格式，{} 条）'.format(
            args.srt, args.srt_format, len(segments)))
    shutil.rmtree(work, ignore_errors=True)
    return True


# 文本内停顿标记： [pause] / [pause:500] / 【停顿】 / 【停顿:500】
PAUSE_MARKER_RE = re.compile(
    r'[\[【]\s*(?:pause|停顿)\s*(?::\s*(\d+)\s*)?[\]】]', re.IGNORECASE)
PAUSE_MARKER_DEFAULT_MS = 300


def _extract_pause_markers(text):
    """把文本里的停顿标记拆成"分段 + 段间停顿(毫秒)"。

    支持写法：[pause]、[pause:500]、【停顿】、【停顿:500】；
    不写数字时用 PAUSE_MARKER_DEFAULT_MS(300ms)。

    Returns:
        (parts, pauses, found)
        parts  : 去掉标记后的文本片段（长度 = len(pauses) + 1）
        pauses : 段间停顿毫秒列表
        found  : 是否检测到标记
    """
    parts, pauses, pos = [], [], 0
    for m in PAUSE_MARKER_RE.finditer(text):
        parts.append(text[pos:m.start()])
        pauses.append(int(m.group(1)) if m.group(1) else PAUSE_MARKER_DEFAULT_MS)
        pos = m.end()
    parts.append(text[pos:])
    if len(parts) == 1:
        return [text], [], False
    return parts, pauses, True


# 发音注解 {xìn} 与停顿标记不参与"字数"统计
_ANNOTATION_BRACE_RE = re.compile(r'\{[^{}]*\}')


def _visible_len(text):
    """统计可见字数：去掉发音注解、停顿标记、空白与标点后的字符数。"""
    text = PAUSE_MARKER_RE.sub('', text)
    text = _ANNOTATION_BRACE_RE.sub('', text)
    text = re.sub(r'[^\w\u4e00-\u9fff]', '', text)
    return len(text)


def _auto_insert_pauses(text, min_chars, ms):
    """按段落自动补停顿标记（只改内存文本，不修改源文本文件）。

    段落以换行分隔：某段可见字数 > min_chars 时，在该段末尾补 [pause:ms]。
    段末本来就有停顿标记时不再重复插入；空行为段落分隔，不参与统计。

    Returns:
        (new_text, inserted_count)：未插入时原样返回 text。
    """
    if min_chars <= 0 or not text:
        return text, 0
    marker = '[pause:{}]'.format(ms)
    lines = text.split('\n')
    inserted = 0
    for i, raw in enumerate(lines):
        line = raw.rstrip()               # 去掉行尾空白/CR，用于判定与计字
        if not line or _visible_len(line) <= min_chars:
            continue
        m = PAUSE_MARKER_RE.search(line)
        if m and m.end() == len(line):
            continue                      # 段末已有标记，避免叠加两段停顿
        lines[i] = line + marker + raw[len(line):]   # 保留原有行尾（如 \r）
        inserted += 1
    if not inserted:
        return text, 0
    return '\n'.join(lines), inserted


def _synth_plain(cv, tts_text, prompt_text, prompt_wav, speed, pause_sec):
    """无字幕路径：逐段收集并拼接（相邻段之间可插 pause_sec 秒静音）。"""
    import torch
    pause_samples = int(round(pause_sec * cv.sample_rate)) if pause_sec > 0 else 0
    chunks = []
    for j in cv.inference_zero_shot(tts_text, prompt_text, prompt_wav,
                                    stream=False, speed=speed):
        if pause_samples and chunks:
            chunks.append(torch.zeros(1, pause_samples,
                                      dtype=j['tts_speech'].dtype,
                                      device=j['tts_speech'].device))
        chunks.append(j['tts_speech'])
    return torch.cat(chunks, dim=1) if len(chunks) > 1 else chunks[0]


def _synth_with_markers(cv, args, parts, pauses, prompt_text, prompt_wav):
    """按文本停顿标记逐段合成，并在段间插入标记指定的静音。

    Returns:
        (speech, segments)：segments 为合并后的字幕条目（未要求字幕时为空列表）
    """
    import torch
    from srt import parse_srt, expand_pinyin_annotations

    pause_sec = args.sentence_pause / 1000.0
    audios, segments, offset = [], [], 0.0

    for i, part in enumerate(parts):
        # 标记指定的停顿（插在上一段与本段之间）
        if i > 0 and pauses[i - 1] > 0 and audios:
            gap = int(round(pauses[i - 1] / 1000.0 * cv.sample_rate))
            if gap > 0:
                audios.append(torch.zeros(1, gap, dtype=audios[-1].dtype))
                offset += gap / cv.sample_rate
        if not part.strip():
            continue
        tts_part, sub_part = expand_pinyin_annotations(part)
        if args.srt:
            audio, srt_str = cv.inference_zero_shot(
                tts_part, prompt_text, prompt_wav, stream=False, speed=args.speed,
                return_subtitles='srt', subtitle_range=tuple(args.srt_range),
                subtitle_text=sub_part, sentence_pause=pause_sec)
            for e in parse_srt(srt_str):
                segments.append({'text': e['text'],
                                 'start': e['start'] + offset,
                                 'end': e['end'] + offset})
        else:
            audio = _synth_plain(cv, tts_part, prompt_text, prompt_wav,
                                 args.speed, pause_sec)
        audios.append(audio)
        offset += audio.shape[1] / cv.sample_rate

    speech = torch.cat(audios, dim=1) if len(audios) > 1 else audios[0]
    return speech, segments


# ═══════════════════════════════════════════════════════════════
#  段落级缓存 + 段间目标间隙(join_gap_ms) + 首尾静音裁剪
# ═══════════════════════════════════════════════════════════════
# 设计要点：
#   - 段落 = text_file 里的一个非空行（与 _auto_insert_pauses 的分段规则一致）
#   - 每段按「文本哈希 + 配置指纹」缓存；改哪段就只重合成哪段
#   - 每段音频首尾一律裁到语音边界，段间间隔由 join_gap_ms（或边界标记）精确插入
#   - 显式 [pause:xxx] 的边界：该侧静音裁到 0，间隙严格等于标记值

CACHE_VERSION = 'cvseg-v5'


def _split_paragraphs(text):
    """按换行切段（非空行 = 一段），与 _auto_insert_pauses 的分段规则一致。"""
    return [ln.strip() for ln in (text or '').split('\n') if ln.strip()]


def _sha1_bytes(*chunks):
    """把若干字符串/字节依次喂给 sha1，返回十六进制摘要。"""
    h = hashlib.sha1()
    for c in chunks:
        if isinstance(c, str):
            c = c.encode('utf-8')
        h.update(c)
        h.update(b'\x00')
    return h.hexdigest()


def _file_sha1(path):
    """文件内容哈希（用于参考音色变化检测）；读不到时返回 'missing'。"""
    try:
        h = hashlib.sha1()
        with open(path, 'rb') as fh:
            for blk in iter(lambda: fh.read(1 << 20), b''):
                h.update(blk)
        return h.hexdigest()
    except OSError:
        return 'missing'


def _paragraph_key(para):
    """段落缓存键：只用规范化后的段落文本（段落文本相同 → 音频可复用）。"""
    return _sha1_bytes('para', para.strip())[:16]


def _paragraph_seed(base_seed, key, variant):
    """段落级 seed：同段同变体可复现，换序不影响音色。"""
    h = int(_sha1_bytes(key, 'v', str(variant))[:8], 16)
    return (int(base_seed) + h) % (2 ** 31 - 1)


def _cache_root(args):
    """缓存根目录：cache_dir 为空时放在输出文件同级的 .cache/cv_seg。"""
    root = getattr(args, 'cache_dir', '') or ''
    if not root:
        out_dir = os.path.dirname(os.path.abspath(args.out)) or os.getcwd()
        root = os.path.join(out_dir, '.cache', 'cv_seg')
    return os.path.abspath(root)


def _cache_fingerprint(args, voice_name, prompt_wav):
    """影响音频内容的参数指纹：任一变化即整体失效（避免旧音频冒充新参数）。

    只收"会改变单段音频本身"的参数：join_gap_ms 只影响拼接处的时间轴，
    所以改段间间隔仍然全部命中缓存，只重算拼接与字幕时间轴。
    """
    return _sha1_bytes(
        CACHE_VERSION, args.model, voice_name, _file_sha1(prompt_wav),
        str(args.flow_steps), '%.6f' % float(args.speed),
        str(args.sentence_pause), str(args.auto_pause_chars),
        # 字幕区间只影响字幕文字，不改变音频；这里只取 min 且格式与旧版一致，
        # 免得多加字段让已有的段落缓存整体失效
        str(args.auto_pause_ms), str(args.srt_range[0]),
    )[:12]


def _atomic_write_bytes(path, data):
    tmp = '{}.tmp{}'.format(path, os.getpid())
    with open(tmp, 'wb') as fh:
        fh.write(data)
    os.replace(tmp, path)


def _trim_edge_silence(wav, sr, thresh_db=-40.0, win_ms=10, min_speech_ms=40):
    """裁到语音边界（首尾不留空白）。

    判据：逐 win_ms 帧算 RMS(dB)，首个/末个超过 thresh_db 的帧视为语音边界；
    但要求"持续语音"（连续 min_speech_ms 帧都超阈值）才算边界——模型输出里常
    有单帧毛刺/click（实测段首 170ms 处的瞬时噪声），单帧判定会把它当语音起点，
    导致该处之后真正的静音被保留下来，段间间隔比目标值大 0.4~0.5s。

    Returns:
        (cropped, head_trim_samples)，head_trim_samples 供字幕时间轴平移。
    """
    import torch
    n = int(wav.shape[-1])
    if n <= 0:
        return wav, 0
    win = max(1, int(sr * win_ms / 1000.0))
    nframes = n // win
    if nframes < 2:
        return wav, 0
    frames = wav[0, :nframes * win].float().reshape(nframes, win)
    db = 20.0 * torch.log10(torch.sqrt((frames * frames).mean(dim=1)).clamp_min(1e-8))
    mask = db > thresh_db
    idx = mask.nonzero().flatten()
    if idx.numel() == 0:                 # 整段都是静音：原样返回，不做裁切
        return wav, 0
    k = max(1, int(round(min_speech_ms / float(win_ms))))
    first_f, last_f = int(idx[0]), int(idx[-1]) + 1
    if k > 1 and nframes >= k:           # 找"连续 k 帧都超阈值"的持续语音段
        run_sum = mask.to(torch.int64).unfold(0, k, 1).sum(dim=1)
        strong = (run_sum == k).nonzero().flatten()
        if strong.numel() > 0:
            first_f = int(strong[0])
            last_f = int(strong[-1]) + k
    start = first_f * win
    end = min(n, last_f * win)
    if start <= 0 and end >= n:
        return wav, 0
    cropped = wav[:, start:end].clone()
    fade = max(1, int(sr * 0.005))       # 5ms 淡入淡出，防止切在非零处爆音
    if cropped.shape[-1] > 2 * fade:
        ramp = torch.linspace(0.0, 1.0, fade)
        cropped[:, :fade] *= ramp
        cropped[:, -fade:] *= ramp.flip(0)
    return cropped, start


def _edge_silence_ms(wav, sr, thresh_db=-40.0, win_ms=1):
    """测量音频首/尾低于阈值（静音）的长度，用于段间间隙的精确补齐。

    与 _trim_edge_silence 的"持续语音"判据不同，这里用最朴素的"首/末个超阈值帧"：
    裁剪后残留的极短呼吸声也算作"已占用的间隙"，这样拼接出来的间隙实测才会等于目标值。
    窗口取 1ms（而不是裁剪用的 10ms）：10ms 帧会把每侧保留量向下取整最多 10ms，
    两侧叠加就让 50ms 的目标间隙实测成 60ms。
    """
    import torch
    n = int(wav.shape[-1])
    win = max(1, int(sr * win_ms / 1000.0))
    nframes = n // win
    if nframes < 1:
        return 0.0, 0.0
    frames = wav[0, :nframes * win].float().reshape(nframes, win)
    db = 20.0 * torch.log10(torch.sqrt((frames * frames).mean(dim=1)).clamp_min(1e-8))
    loud = (db > thresh_db).nonzero().flatten()
    if loud.numel() == 0:                # 整段静音：整段都算间隙
        return n * 1000.0 / sr, n * 1000.0 / sr
    head = int(loud[0]) * win
    tail = n - (int(loud[-1]) + 1) * win
    return head * 1000.0 / sr, tail * 1000.0 / sr


def _paragraph_edges(parts, pauses):
    """拆出段落首/尾标记，返回 (inner_parts, inner_pauses, head_ms, tail_ms)。

    段落开头的 [pause] 表示"与上一段之间"的停顿，结尾的表示"与下一段之间"，
    都由外层拼接逻辑负责；段内标记仍按值插入。
    """
    n = len(parts)
    start, end = 0, n
    head_ms = tail_ms = 0
    if n > 1 and not parts[0].strip():
        head_ms = pauses[0]
        start = 1
    if end - 1 > start and not parts[end - 1].strip():
        tail_ms = pauses[end - 2]
        end -= 1
    return parts[start:end], pauses[start:end - 1], head_ms, tail_ms


def _synth_paragraph(cv, args, para, prompt_text, prompt_wav):
    """合成一个段落（段内标记按值插静音），返回裁剪后的音频与段内字幕。"""
    import torch
    from srt import parse_srt, expand_pinyin_annotations

    parts, pauses, _ = _extract_pause_markers(para)
    inner_parts, inner_pauses, head_ms, tail_ms = _paragraph_edges(parts, pauses)
    if not any(p.strip() for p in inner_parts):
        inner_parts, inner_pauses = [para.strip() or '。'], []

    sr = cv.sample_rate

    audios, segs, offset = [], [], 0.0
    for i, part in enumerate(inner_parts):
        if i > 0:
            gap_ms = inner_pauses[i - 1] if i - 1 < len(inner_pauses) else 0
            gap = int(round(gap_ms / 1000.0 * sr))
            if gap > 0:
                audios.append(torch.zeros(1, gap, dtype=torch.float32))
                offset += gap / sr
        tts_part, sub_part = expand_pinyin_annotations(part)
        audio, srt_str = cv.inference_zero_shot(
            tts_part, prompt_text, prompt_wav, stream=False, speed=args.speed,
            return_subtitles='srt', subtitle_range=tuple(args.srt_range),
            subtitle_text=sub_part, sentence_pause=args.sentence_pause / 1000.0)
        base = offset
        audios.append(audio)
        offset += audio.shape[-1] / sr
        for e in parse_srt(srt_str):
            segs.append({'text': e['text'],
                         'start': e['start'] + base,
                         'end': e['end'] + base})

    speech = torch.cat(audios, dim=1) if len(audios) > 1 else audios[0]
    # 段落只是拼接的中间产物：首尾一律裁到语音边界，段间间隔全由 join_gap_ms
    # （或边界标记）在拼接时精确插入，全篇开头/结尾也不留白。
    cropped, head_trim = _trim_edge_silence(speech, sr)
    # 参与拼接的"已含静音"用裁剪后实测值：没裁到（整段无声/极端边界）时仍能算准间隙
    kept_head, kept_tail = _edge_silence_ms(cropped, sr)
    shift = head_trim / float(sr)
    segs = [{'text': s['text'],
             'start': max(0.0, s['start'] - shift),
             'end': max(0.0, s['end'] - shift)} for s in segs]
    return {'audio': cropped, 'srt': segs, 'head_marker': head_ms,
            'tail_marker': tail_ms, 'kept_head_ms': kept_head,
            'kept_tail_ms': kept_tail, 'head_trim': head_trim}


class _SegCache:
    """段落音频缓存：<root>/<fingerprint>/<key>_v<N>.{wav,json}"""

    def __init__(self, root, fingerprint):
        self.root = root
        self.fingerprint = fingerprint
        self.dir = os.path.join(root, fingerprint)

    def _path(self, key, variant, ext):
        return os.path.join(self.dir, '{}_v{}.{}'.format(key, variant, ext))

    def variants(self, key):
        if not os.path.isdir(self.dir):
            return []
        out = []
        for f in os.listdir(self.dir):
            if f.startswith(key + '_v') and f.endswith('.json'):
                try:
                    out.append(int(f[len(key) + 2:-5]))
                except ValueError:
                    continue
        return sorted(out)

    def get(self, key, variant=None):
        """读缓存；文件缺失/损坏/元数据不一致一律视为 miss（返回 None）。"""
        import torchaudio
        vs = self.variants(key)
        if not vs:
            return None
        if variant is None:
            variant = vs[-1]
        if variant not in vs:
            return None
        wav_path = self._path(key, variant, 'wav')
        json_path = self._path(key, variant, 'json')
        if not (os.path.exists(wav_path) and os.path.exists(json_path)):
            return None
        try:
            with open(json_path, encoding='utf-8') as fh:
                meta = json.load(fh)
            wav, sr = torchaudio.load(wav_path)
        except Exception:
            return None
        if int(meta.get('samples', -1)) != int(wav.shape[-1]):
            return None
        if int(meta.get('sample_rate', -1)) != int(sr):
            return None
        meta['audio'] = wav
        meta['sample_rate'] = int(sr)
        meta['variant'] = variant
        return meta

    def put(self, key, variant, wav, meta):
        """写缓存，并返回"从磁盘读回"的张量（保证与下次命中逐字节一致）。"""
        import torchaudio
        os.makedirs(self.dir, exist_ok=True)
        wav_path = self._path(key, variant, 'wav')
        tmp = '{}.tmp{}.wav'.format(wav_path, os.getpid())   # 后缀必须是 .wav
        torchaudio.save(tmp, wav, int(meta['sample_rate']),
                        encoding='PCM_S', bits_per_sample=16)
        os.replace(tmp, wav_path)
        audio, sr = torchaudio.load(wav_path)
        meta = dict(meta)
        meta['samples'] = int(audio.shape[-1])
        meta['sample_rate'] = int(sr)
        _atomic_write_bytes(self._path(key, variant, 'json'),
                            json.dumps(meta, ensure_ascii=False).encode('utf-8'))
        return audio, meta


def _arg_bool(val):
    """命令行布尔值解析：true/false、1/0、yes/no、on/off（不区分大小写）。"""
    s = str(val).strip().lower()
    if s in ('1', 'true', 'yes', 'on', 'y', 't'):
        return True
    if s in ('0', 'false', 'no', 'off', 'n', 'f', ''):
        return False
    raise argparse.ArgumentTypeError(
        '需要布尔值 true/false，收到 {!r}'.format(val))


def _para_preview(para, width=24):
    """段落预览（用于 --regen 时核对序号含义）。"""
    text = (para or '').strip()
    return text if len(text) <= width else text[:width] + '…'


def _report_regen(regen, paragraphs):
    """打印 --regen 的解析结果：序号 + 对应段落开头，越界序号给警告。"""
    n = len(paragraphs)
    over = sorted(i for i in regen if i > n)
    if over:
        print('警告：--regen 段落序号超出范围已忽略: {}（共 {} 段）'.format(over, n))
    for i in sorted(i for i in regen if 1 <= i <= n):
        print('  [{}] 强制重合成: {}'.format(i, _para_preview(paragraphs[i - 1])))


def _parse_regen(spec):
    """解析 --regen 的段落序号列表（1 起，逗号分隔，支持中文逗号）。"""
    if not spec:
        return set()
    out = set()
    for tok in str(spec).replace('，', ',').split(','):
        tok = tok.strip()
        if not tok:
            continue
        if not tok.isdigit():
            raise ValueError(tok)
        v = int(tok)
        if v < 1:
            raise ValueError(tok)
        out.add(v)
    return out


def _synth_by_paragraphs(cv, args, paragraphs, prompt_text, prompt_wav):
    """段落级合成主流程：逐段命中/合成 → 拼接 → 字幕时间轴重算。"""
    import torch
    from srt import shift_leading_punct, stitch_cues_by_source
    from cosyvoice.utils.common import set_all_random_seed

    sr = cv.sample_rate
    cache = _SegCache(_cache_root(args),
                      _cache_fingerprint(args, args.voice, prompt_wav))
    regen = getattr(args, 'regen_set', set()) or set()
    n_para = len(paragraphs)

    print('段落级缓存: {}（指纹 {}）'.format(cache.dir, cache.fingerprint))
    print('段落数: {}（段间间隙 {}ms）'.format(n_para, args.join_gap_ms))

    audios, segments = [], []
    offset = 0.0
    prev_kept_tail, prev_tail_marker = 0.0, 0
    hit_idx, miss_idx = [], []
    miss_seconds = 0.0

    for i, para in enumerate(paragraphs, 1):
        key = _paragraph_key(para)
        cached = None if i in regen else cache.get(key)
        if cached is not None:
            audio = cached['audio']
            srt = cached.get('srt') or []
            kept_head = float(cached.get('kept_head_ms', 0.0))
            kept_tail = float(cached.get('kept_tail_ms', 0.0))
            head_marker = int(cached.get('head_marker', 0))
            tail_marker = int(cached.get('tail_marker', 0))
            hit_idx.append(i)
        else:
            vs = cache.variants(key)
            variant = (vs[-1] + 1) if (i in regen and vs) else (vs[-1] if vs else 0)
            seed_i = _paragraph_seed(args.seed, key, variant)
            set_all_random_seed(seed_i)
            t0 = time.time()
            rec = _synth_paragraph(cv, args, para, prompt_text, prompt_wav)
            cost = time.time() - t0
            miss_seconds += cost
            meta = {
                'text': para, 'key': key, 'variant': variant, 'seed': seed_i,
                'fingerprint': cache.fingerprint, 'sample_rate': sr,
                'head_trim_samples': rec['head_trim'],
                'kept_head_ms': round(rec['kept_head_ms'], 2),
                'kept_tail_ms': round(rec['kept_tail_ms'], 2),
                'head_marker': rec['head_marker'], 'tail_marker': rec['tail_marker'],
                'srt': rec['srt'], 'model': args.model, 'voice': args.voice,
                'flow_steps': args.flow_steps, 'speed': args.speed,
                'sentence_pause': args.sentence_pause,
                'created': time.strftime('%Y-%m-%dT%H:%M:%S'),
            }
            audio, meta = cache.put(key, variant, rec['audio'], meta)
            srt = meta['srt']
            kept_head, kept_tail = meta['kept_head_ms'], meta['kept_tail_ms']
            head_marker, tail_marker = meta['head_marker'], meta['tail_marker']
            miss_idx.append(i)
            print('  [{}] 重合成（变体 {}，seed {}，{:.1f}s）'.format(
                i, variant, seed_i, cost), flush=True)

        # 缓存里的字幕可能来自旧版本（在逗号处把句子劈开）：按原文把接缝拼回去。
        # 对刚合成的新数据是无操作（接缝已在句末）。
        srt = stitch_cues_by_source(para, srt, args.srt_range)

        if i > 1:
            markers = [m for m in (prev_tail_marker, head_marker) if m > 0]
            target_ms = float(sum(markers)) if markers else float(args.join_gap_ms)
            insert_ms = max(0.0, target_ms - prev_kept_tail - kept_head)
            gap = int(round(insert_ms / 1000.0 * sr))
            if gap > 0:
                audios.append(torch.zeros(1, gap, dtype=audio.dtype))
                offset += gap / sr

        audios.append(audio)
        for s in srt:
            segments.append({'text': s['text'],
                             'start': s['start'] + offset,
                             'end': s['end'] + offset})
        offset += audio.shape[-1] / sr
        prev_kept_tail, prev_tail_marker = kept_tail, tail_marker

    speech = torch.cat(audios, dim=1) if len(audios) > 1 else audios[0]
    segments = shift_leading_punct(segments)

    print('缓存命中 {} 段，重合成 {} 段（生成耗时 {:.1f}s）'.format(
        len(hit_idx), len(miss_idx), miss_seconds))
    if hit_idx and miss_idx:
        saved = miss_seconds / len(miss_idx) * len(hit_idx)
        print('复用节省约 {:.1f} 分钟（按重合成段均耗时估算）'.format(saved / 60.0))
    print('缓存目录: {}'.format(cache.dir))
    return speech, segments


# 字幕字数区间默认值 (min, max)：短句合并到 min，一条字幕超过 max 才在句内切。
# 改了 CONFIG_DEFAULTS.srt_range 时这里也要一起改（配置写坏时用它兜底）。
_SRT_RANGE_DEFAULT = (12, 24)

CONFIG_DEFAULTS = {
    'model': 'cosyvoice2',
    'voice': None,
    'text': None,
    'text_file': None,
    'out': 'output/audio.wav',
    'bits': 16,
    'bitrate': '128k',
    'srt': None,
    'srt_format': 'srt',
    'srt_range': list(_SRT_RANGE_DEFAULT),
    'flow_steps': 10,
    'speed': 1.0,
    'sentence_pause': 0,
    'auto_pause_chars': 0,
    'auto_pause_ms': 500,
    'seg_cache': True,
    'cache_dir': '',
    'join_gap_ms': 400,
    'threads': 0,
    'jobs': 1,
    'seed': 0,
}
DEFAULT_CONFIG_NAME = 'gen_config.yaml'


def _read_yaml(path):
    """读取 YAML（优先 PyYAML，回退 ruamel.yaml）。"""
    try:
        import yaml
        with open(path, encoding='utf-8') as fh:
            return yaml.safe_load(fh)
    except ImportError:
        from ruamel.yaml import YAML
        with open(path, encoding='utf-8') as fh:
            return YAML(typ='safe').load(fh)


def _load_config(path):
    """读取配置文件；不存在/解析失败时返回 {} 并给出提示。"""
    if not path or not os.path.exists(path):
        return {}
    try:
        cfg = _read_yaml(path)
    except Exception as e:
        print('警告：配置文件读取失败 {}（{}），改用内置默认值'.format(path, e))
        return {}
    if cfg is None:
        return {}
    if not isinstance(cfg, dict):
        print('警告：配置文件顶层应为键值结构，已忽略 {}'.format(path))
        return {}
    return cfg


def _normalize_srt_range(val, default=_SRT_RANGE_DEFAULT):
    """把配置/命令行给的 srt_range 归一化为 [min, max]。

    接受 [12, 24] / (12, 24) / "12,24" / "12-24"；写坏时告警并回退默认值。
    """
    try:
        parts = ([p for p in re.split(r'[,，、/:：\-\s]+', val.strip()) if p]
                 if isinstance(val, str) else list(val))
        if len(parts) != 2:
            raise ValueError
        min_len, max_len = int(parts[0]), int(parts[1])
    except (TypeError, ValueError):
        print('警告：srt_range 需要 [min, max] 两个整数（如 [12, 24]），'
              '已回退 {}'.format(list(default)))
        return list(default)
    return [max(0, min_len), max(0, max_len)]


def _apply_config(args, cfg):
    """填参数：优先级 命令行 > 配置文件 > 代码默认值。

    命令行未显式给出的参数（值为 None）才会被配置/默认值填充；
    配置里写成空字符串 "" 视为"未设置"，回退到代码默认值。
    """
    unknown = sorted(k for k in cfg if k not in CONFIG_DEFAULTS)
    if unknown:
        print('提示：配置文件中未识别的键已忽略: {}'.format(', '.join(unknown)))
    for key, dflt in CONFIG_DEFAULTS.items():
        if getattr(args, key, None) is not None:
            continue                       # 命令行已显式指定，优先级最高
        val = cfg.get(key)
        if val is None or (isinstance(val, str) and val == ''):
            val = dflt
        # 配置文件写成字符串数字时做一次容错转换（如 flow_steps: "5"）
        try:
            if key == 'speed':
                val = float(val) if val is not None else val
            elif key == 'seg_cache':
                if isinstance(val, str):
                    val = val.strip().lower() not in ('0', 'false', 'no', 'off', '')
                else:
                    val = bool(val)
            elif key == 'srt_range':
                val = _normalize_srt_range(val)
            elif key in ('bits', 'flow_steps', 'sentence_pause',
                         'auto_pause_chars', 'auto_pause_ms', 'join_gap_ms',
                         'threads', 'jobs', 'seed'):
                val = int(val) if val is not None else val
        except (TypeError, ValueError):
            print('警告：配置项 {} 的值 {!r} 类型不正确，已忽略'.format(key, val))
            val = dflt
        setattr(args, key, val)


def _path_base(cfg_path):
    """相对路径的基准目录：配置文件所在目录；没有配置文件时取脚本目录（仓库根）。"""
    if cfg_path:
        return os.path.dirname(os.path.abspath(cfg_path))
    return SCRIPT_DIR


def _rebase_paths(args, base):
    """把路径类参数的相对路径按 base 解析成绝对路径（绝对路径原样保留）。

    历史 BUG：这些路径原先按进程工作目录解析，在别的目录下 `python gen.py`
    会让产物落到 <cwd>/output/（例如 pretrained_models/output/）。现在统一以
    配置文件目录（默认仓库根）为基准，与 genVideo/cp-audio.sh 的假设一致。
    """
    moved = []
    for key in ('out', 'srt', 'text_file', 'cache_dir'):
        val = getattr(args, key, None)
        if not isinstance(val, str) or not val or os.path.isabs(val):
            continue
        new = os.path.normpath(os.path.join(base, val))
        if new != val:
            setattr(args, key, new)
            moved.append('{}={}'.format(key, new))
    if moved:
        print('相对路径以 {} 为基准：{}'.format(base, '，'.join(moved)))


def _validate_args(args, voices):
    """校验合并后的参数（配置值不经过 argparse 校验，需要自己查）。返回错误信息或 None。"""
    if args.model not in MODELS:
        return 'model 无效：{}（可选 {}）'.format(args.model, ' / '.join(MODELS))
    if args.voice not in voices:
        return '音色无效或未指定：{}（用 --voice 指定，或在 gen_config.yaml 中设置）'.format(args.voice)
    if args.bits not in (16, 32):
        return 'bits 只能是 16 或 32'
    if args.srt_format not in ('srt', 'vtt'):
        return 'srt_format 只能是 srt 或 vtt'
    if args.jobs < 1:
        return 'jobs 必须 >= 1'
    if args.flow_steps < 1:
        return 'flow_steps 必须 >= 1'
    if args.speed <= 0:
        return 'speed 必须 > 0'
    if args.sentence_pause < 0:
        return 'sentence_pause 必须 >= 0（单位毫秒）'
    if args.auto_pause_chars < 0:
        return 'auto_pause_chars 必须 >= 0（0 = 关闭自动停顿）'
    if args.auto_pause_chars > 0 and args.auto_pause_ms <= 0:
        return '启用 auto_pause_chars 时 auto_pause_ms 必须 > 0（自动停顿毫秒数）'
    if args.join_gap_ms < 0:
        return 'join_gap_ms 必须 >= 0（段间目标间隙，单位毫秒）'
    try:
        _parse_regen(getattr(args, 'regen', None))
    except ValueError as e:
        return '--regen 解析失败：{!r} 不是合法的段落序号（示例：--regen 2,5）'.format(str(e))
    if args.text_file and not os.path.exists(args.text_file):
        return '文本文件不存在：{}'.format(args.text_file)
    if not args.text_file and not args.text:
        return '请通过 --text / --text-file 提供文本，或在 gen_config.yaml 中设置'
    return None


def _build_parser(voices):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=None,
                        help='配置文件路径（默认取脚本同目录的 {}；不存在则忽略）'.format(DEFAULT_CONFIG_NAME))
    parser.add_argument('--no-config', action='store_true', help='忽略配置文件，只用命令行与内置默认值')
    parser.add_argument('--model', choices=list(MODELS.keys()), default=None,
                        help='切换模型：cosyvoice2 / cosyvoice3（默认 cosyvoice2）')
    parser.add_argument('--voice', default=None, choices=sorted(voices.keys()),
                        help='参考音色，例如 man_normal / man_surprise / nice_caixukun / nice_guimi 等')
    parser.add_argument('--text', default=None, help='外置目标文本（与 --text-file 二选一，优先 --text-file）')
    parser.add_argument('--text-file', default=None, help='从文件读取目标文本')
    parser.add_argument('--out', default=None,
                        help='输出路径，默认 output/audio.wav（相对路径以配置文件目录、'
                             '即仓库根为基准）。按后缀自动选格式：'
                             'wav（默认16bit）/ flac（无损）/ m4a、mp3（有损，需 ffmpeg）')
    parser.add_argument('--bits', type=int, choices=[16, 32], default=None,
                        help='输出位深（默认 16 = PCM，体积为 32bit float 的一半；32 = IEEE Float）')
    parser.add_argument('--bitrate', default=None,
                        help='有损格式码率（.m4a/.mp3 用，默认 128k）。语音建议 96k~128k；'
                             '输出 .flac 为无损、无需码率')
    parser.add_argument('--srt', default=None,
                        help='可选：同步导出的 srt/vtt 字幕路径，例如 output.srt（不传则不导出）')
    parser.add_argument('--srt-format', choices=['srt', 'vtt'], default=None,
                        help='字幕格式，默认 srt')
    parser.add_argument('--srt-range', type=int, nargs=2, default=None,
                        metavar=('MIN', 'MAX'),
                        help='每条字幕的可见字数区间（默认 12 24）：过短句向后合并到 MIN，'
                             '超过 MAX 才在句内按逗号切；0 0 = 只按句末标点切，不合并不切')
    parser.add_argument('--seed', type=int, default=None, help='随机种子，固定可复现')
    parser.add_argument('--flow-steps', type=int, default=None,
                        help='Flow 扩散步数（默认 10，越快越糊）。实测 10→5 约快 33%%，质量略降；建议 5~8')
    parser.add_argument('--speed', type=float, default=None,
                        help='语速倍率（默认 1.0）。>1 语速更快、音频更短，字幕时间戳随之变化')
    parser.add_argument('--sentence-pause', type=int, default=None,
                        help='句间停顿毫秒数（默认 0 = 不加，保持模型原本节奏）。'
                             '在每句合成结果之间插入静音，字幕时间轴自动顺延；建议 100~500')
    parser.add_argument('--auto-pause-chars', type=int, default=None,
                        help='长段落自动停顿阈值：段落字数超过该值时，在该段末尾自动插入停顿'
                             '（默认 0 = 关闭）。段落以换行分隔；只作用于合成过程，不改源文本')
    parser.add_argument('--auto-pause-ms', type=int, default=None,
                        help='长段落自动插入的停顿时长（毫秒，默认 500）')
    parser.add_argument('--seg-cache', dest='seg_cache', type=_arg_bool, nargs='?',
                        const=True, default=None, metavar='BOOL',
                        help='段落级缓存布尔值（默认 true）：按段落合成并缓存，改哪段只重合成哪段；'
                             '传 false 回退到整篇合成流程')
    parser.add_argument('--cache-dir', default=None,
                        help='段落缓存目录（默认 <输出目录>/.cache/cv_seg）')
    parser.add_argument('--join-gap-ms', type=int, default=None,
                        help='段间间隔毫秒数（默认 400）。段落首尾静音会被裁掉，'
                             '连接处按该值精确插入静音')
    parser.add_argument('--regen', default=None,
                        help='强制重合成指定段落序号（1 起，逗号分隔，如 2,5）；旧版本文件会保留')
    parser.add_argument('--threads', type=int, default=None,
                        help='CPU 线程数（默认 0 = 用 PyTorch 默认）。多进程并行时建议调小')
    parser.add_argument('--jobs', type=int, default=None,
                        help='并行进程数（默认 1 = 不并行）。按句切分文本、多进程合成再拼接；'
                             '每个进程约占 5GB 内存，16GB 机器建议 ≤2')
    return parser


def main():
    voices = discover_voices()
    if not voices:
        print('错误：未在 {} 的子目录下发现任何 (wav,txt) 对'.format(VOICES_ROOT))
        return

    parser = _build_parser(voices)
    args = parser.parse_args()

    # 配置合并：命令行 > 配置文件 > 代码默认值
    cfg_path = None
    if not args.no_config:
        cfg_path = args.config or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), DEFAULT_CONFIG_NAME)
    cfg = _load_config(cfg_path)
    _apply_config(args, cfg)
    if cfg:
        print('配置来源: {}（命令行参数优先）'.format(cfg_path))

    # 相对路径统一按配置文件目录（默认仓库根）解析，避免随工作目录漂移
    _rebase_paths(args, _path_base(cfg_path if cfg else None))

    err = _validate_args(args, voices)
    if err:
        print('错误：{}'.format(err))
        return

    if args.text_file:
        with open(args.text_file, 'r', encoding='utf-8') as fh:
            tts_text = fh.read().strip()
    else:
        tts_text = args.text

    # 长段落自动停顿：超过阈值的段落末尾补 [pause:ms]（只改内存文本，源文件不动）
    if args.auto_pause_chars > 0:
        tts_text, n_auto = _auto_insert_pauses(
            tts_text, args.auto_pause_chars, args.auto_pause_ms)
        if n_auto:
            print('自动停顿: {} 处（超过 {} 字的段落末尾插入 [pause:{}]）'.format(
                n_auto, args.auto_pause_chars, args.auto_pause_ms))
        else:
            print('自动停顿: 已启用（阈值 {} 字），本次没有段落超过阈值'.format(
                args.auto_pause_chars))

    # 段落级缓存模式：文本按段落逐段合成（标记在段内自行解析，不能整篇剥除）
    args.regen_set = _parse_regen(getattr(args, 'regen', None))
    seg_mode = bool(args.seg_cache)
    paragraphs = _split_paragraphs(tts_text) if seg_mode else []
    if seg_mode:
        if not paragraphs:
            print('错误：文本为空，无法按段落合成')
            return
        if args.jobs > 1:
            print('提示：段落级缓存模式为单进程顺序合成（忽略 --jobs）')
            args.jobs = 1
        if args.regen_set:
            _report_regen(args.regen_set, paragraphs)
    elif args.regen_set:
        print('提示：--regen 仅在段落级缓存模式下生效（当前 seg_cache=false），已忽略')
        args.regen_set = set()

    # 文本内停顿标记（整篇模式；段落模式下由每段自行解析）
    parts_marked, pauses_marked = [], []
    has_marker = False
    if not seg_mode:
        parts_marked, pauses_marked, has_marker = _extract_pause_markers(tts_text)
        if has_marker:
            tts_text = ''.join(parts_marked)   # 去掉标记后的纯文本
            print('检测到 {} 处停顿标记，段间停顿(ms): {}'.format(
                len(pauses_marked), pauses_marked))
            if args.jobs > 1:
                print('提示：含停顿标记时改用单进程顺序合成（忽略 --jobs）')
                args.jobs = 1

    model_dir, is_chat_prompt = MODELS[args.model]
    prompt_wav, transcript = voices[args.voice]
    prompt_text = (CV3_PROMPT_PREFIX + transcript) if is_chat_prompt else transcript

    print('模型: {} ({})'.format(args.model, model_dir))
    print('参考音色: {} -> {}'.format(args.voice, prompt_wav))
    print('prompt 文本: {}'.format(prompt_text))
    print('目标文本: {}'.format(tts_text))
    if args.sentence_pause:
        print('句间停顿: {} ms'.format(args.sentence_pause))

    # 并行模式（可选）：按句切分、多进程合成再拼接，父进程只负责调度与合并
    if args.jobs > 1:
        if _run_parallel(args, tts_text):
            return
        print('并行模式：句末切点不足，回退单进程')

    AutoModel, set_all_random_seed, torch, torchaudio = _load_deps()
    from srt import (CosyVoiceSRT, expand_pinyin_annotations,
                     build_srt, build_vtt, shift_leading_punct)

    # 发音注解支持：信{xìn} -> TTS 用 [x][ìn]（仅 cosyvoice3），字幕保留"信"
    # 含停顿标记时改为逐段处理（每段单独展开注解），这里只处理整篇文本的情况
    tts_text_in, subtitle_text = None, None
    if not has_marker:
        tts_text_in, subtitle_text = expand_pinyin_annotations(tts_text)
        if tts_text_in != tts_text:
            print('检测到发音注解，TTS 文本: {}'.format(tts_text_in))
            print('字幕文本（剥除注解）: {}'.format(subtitle_text))
            if args.model != 'cosyvoice3':
                print('警告：发音注解的拼音 hotfix 仅 cosyvoice3 支持，当前模型 {} 可能不生效'.format(args.model))

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    cosyvoice = AutoModel(model_dir=model_dir)
    if args.flow_steps != 10:
        _patch_flow_steps(cosyvoice, args.flow_steps)
        print('Flow 扩散步数: {}（默认 10；步数越少越快、质量略降）'.format(args.flow_steps))
    # CosyVoiceSRT 是动态委托封装（__getattr__ 转发），返回类型随参数变化，
    # 标注为 Any 以避免静态检查对联合类型的误报。
    cv: Any = CosyVoiceSRT(cosyvoice)
    set_all_random_seed(args.seed)

    # gen.py 只负责合成音频（可选逐句 srt）；逐词/逐字时间戳请用独立的 align_srt.py。
    # subtitle_text：字幕断句使用剥除注解后的干净原文，合成用展开拼音后的文本。
    subtitle = None
    sub_segments = None
    pause_sec = args.sentence_pause / 1000.0
    if seg_mode:
        # 段落级缓存路径：逐段合成/命中，段间按 join_gap_ms 精确补齐
        speech, sub_segments = _synth_by_paragraphs(
            cv, args, paragraphs, prompt_text, prompt_wav)
    elif has_marker:
        # 文本内标记路径：逐段合成并插入标记指定的静音
        speech, sub_segments = _synth_with_markers(
            cv, args, parts_marked, pauses_marked, prompt_text, prompt_wav)
    elif args.srt:
        # 走字幕路径：返回 (full_audio, subtitle_string) 并自动写文件
        speech, subtitle = cv.inference_zero_shot(
            tts_text_in, prompt_text, prompt_wav, stream=False, speed=args.speed,
            srt_path=args.srt, return_subtitles=args.srt_format,
            subtitle_range=tuple(args.srt_range),
            subtitle_text=subtitle_text,
            sentence_pause=pause_sec,
        )
    else:
        # 不导出字幕：逐段收集后拼接音频（相邻段之间可插静音）
        speech = _synth_plain(cv, tts_text_in, prompt_text, prompt_wav,
                              args.speed, pause_sec)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    _save_audio(args.out, speech, cosyvoice.sample_rate, args.bits, args.bitrate)
    print('已保存到 {}（时长 {:.2f}s，{}，{}）'.format(
        args.out, speech.shape[1] / cosyvoice.sample_rate,
        _fmt_desc(args.out, args.bits, args.bitrate), _fmt_size(args.out)))

    if args.srt and (subtitle is not None or sub_segments is not None):
        if sub_segments is not None:
            sub_segments = shift_leading_punct(sub_segments)
            content = (build_vtt(sub_segments) if args.srt_format == 'vtt'
                       else build_srt(sub_segments))
            n_items = len(sub_segments)
        else:
            content = subtitle if subtitle is not None else ''
            n_items = content.count('\n') // 3 + (1 if args.srt_format == 'vtt' else 0)
        with open(args.srt, 'w', encoding='utf-8') as fh:
            fh.write(content)
        print('已导出逐句字幕到 {}（{} 格式，{} 条）'.format(
            args.srt, args.srt_format, n_items))


if __name__ == '__main__':
    main()
