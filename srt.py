"""
CosyVoiceSRT — Middleware wrapping CosyVoice/CosyVoice2/CosyVoice3
with optional SRT subtitle generation for synthesized speech.

Usage:
    from cosyvoice.cli.cosyvoice import AutoModel
    from srt import CosyVoiceSRT

    cv = CosyVoiceSRT(AutoModel(model_dir='pretrained_models/CosyVoice2-0.5B'))

    # ── Original API (no SRT, generator-based, fully transparent) ──
    for result in cv.inference_sft('你好', '中文女'):
        torchaudio.save('out.wav', result['tts_speech'], cv.sample_rate)

    # ── With SRT: returns (full_audio_tensor, srt_string) ──
    audio, srt = cv.inference_sft(
        '今天天气真好。我们出去玩吧。晚上吃什么？',
        '中文女',
        return_srt=True,
    )
    torchaudio.save('output.wav', audio, cv.sample_rate)
    with open('output.srt', 'w', encoding='utf-8') as f:
        f.write(srt)

    # ── Auto-save SRT to file ──
    audio, srt = cv.inference_sft('你好', '中文女', srt_path='output.srt')

    # ── All inference methods supported ──
    audio, srt = cv.inference_zero_shot(..., return_srt=True)
    audio, srt = cv.inference_cross_lingual(..., return_srt=True)
    audio, srt = cv.inference_instruct(..., return_srt=True)
    audio, srt = cv.inference_instruct2(..., return_srt=True)
"""

import torch
import re
from typing import Optional, List, Dict, Generator, Tuple
from cosyvoice.cli.cosyvoice import CosyVoice, CosyVoice2, CosyVoice3


# ═══════════════════════════════════════════════════════════════
#  Subtitle sentence splitting (independent of synthesis splitting)
# ═══════════════════════════════════════════════════════════════

# 只在"句子结束"的标点后切分字幕，再按区间向后合并，避免相邻短句太碎。
# 逗号/顿号/分号/冒号属于句内停顿，切开就会把一句话从中间截断——例如
# "第一滴眼泪说：瞧这草坪上奔跑的孩子们，真美啊！" 曾被切成
# "…孩子们" + "真美啊！" 两条，读起来像两句话。
# 英文句点仅在后接空白或文本结尾时才算句末，避免切开小数（3.5）与网址。
_SUBTITLE_SENT_END = re.compile(r'(?<=[。！？…!?])|(?<=\.)(?=\s|$)')
# 句内分句标点：只在"句子内部"切短字幕时使用（绝不能切开句子）
_SUBTITLE_CLAUSE_END = re.compile(r'(?<=[，、；：,;])')
# 字幕字数区间 (min, max)，对应配置 srt_range：
#   min —— 过短的句子向后合并，直到可见字数不少于 min；
#   max —— 一条字幕超过 max 才在句内按逗号/顿号再切；
#   (0, 0) —— 不合并、也不按长度切分句，只按句末标点切；
#   max=0（min>0）—— 只合并不切（不设上限）。
_SUBTITLE_RANGE = (12, 24)
# 句末标点（用于判断"这句说完了没有"）
_SENT_END_CHARS = '。！？…!?'
# 允许保留在句尾的标点：只有问号/感叹号
_TRAILING_KEEP = set('？！?!')
# 句尾"包裹字符"（引号/括号的右半边）：清理句尾标点时要跨过它们看正文
_CLOSERS = '”’」』》〉）】"\''
# 允许从下一条字幕开头"挪回"上一条结尾的标点（开引号 “ 「 等不算）
_MOVABLE_LEADING = set('。，、；：？！…,.!?;:）】》」』”’"\'')
# 文本内停顿标记（对回原文时忽略）：[pause] / [pause:500] / 【停顿:500】
_PAUSE_MARKER_RE = re.compile(
    r'[\[【]\s*(?:pause|停顿)\s*(?::\s*\d+\s*)?[\]】]', re.IGNORECASE)


def _norm_ws(text: str) -> str:
    """规范化空白：含中文则去掉所有空白，否则折叠为单个空格。"""
    text = text.strip()
    if any('\u4e00' <= ch <= '\u9fff' for ch in text):
        return re.sub(r'\s+', '', text)
    return re.sub(r'\s+', ' ', text)


def _trim_body_punct(body: str) -> str:
    """正文句尾：去掉除问号/感叹号以外的标点。"""
    end = len(body)
    while end > 0 and body[end - 1] in '。？！；.!?;:：…，,、':
        end -= 1
    if end == len(body):
        return body
    head = body[:end].strip()
    keep = ''.join(ch for ch in body[end:] if ch in _TRAILING_KEEP)
    return head + keep


def _trim_trailing_punct(s: str) -> str:
    """去掉句尾除问号/感叹号之外的所有标点（会跨过结尾的引号/括号）。

    例如 "今天天气真好。" -> "今天天气真好"；"你说什么？" -> "你说什么？"；
    "太棒了！" -> "太棒了！"；'“很伤害脑子。”' -> '“很伤害脑子”'（引号保留）。
    """
    s = s.strip()
    i = len(s)
    while i > 0 and s[i - 1] in _CLOSERS:
        i -= 1
    return _trim_body_punct(s[:i]) + s[i:]


# ═══════════════════════════════════════════════════════════════
#  Pinyin pronunciation annotations: 信{xìn}
# ═══════════════════════════════════════════════════════════════
# 注释式发音修正：在字后用花括号标注带调拼音，如 信{xìn}。
# 展开后：
#   - TTS 文本：信{xìn} -> [x][ìn]（CosyVoice3 hotfix 拼音，仅 cosyvoice3 支持）
#   - 字幕文本：信{xìn} -> 信（保持干净原文，供字幕与 ASR 对齐使用）

_PINYIN_INITIALS = ['zh', 'ch', 'sh', 'b', 'p', 'm', 'f', 'd', 't', 'n', 'l',
                    'g', 'k', 'h', 'j', 'q', 'x', 'r', 'z', 'c', 's', 'y', 'w']
_ANNOTATION_RE = re.compile(r'(.)(\{[a-zāáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ]+\})')


def _pinyin_to_hotfix(pinyin: str) -> str:
    """把带调拼音音节转成 CosyVoice3 hotfix 语法 [声母][韵母]。

    例如 xìn -> [x][ìn]，shì -> [sh][ì]，ā（零声母）-> [ā]。
    """
    pinyin = pinyin.strip()
    for ini in _PINYIN_INITIALS:
        if pinyin.startswith(ini):
            final = pinyin[len(ini):]
            if final:
                return '[{}][{}]'.format(ini, final)
            return '[{}]'.format(ini)
    # 零声母音节（如 ā、ài）整体作为韵母 token
    return '[{}]'.format(pinyin)


def expand_pinyin_annotations(text: str):
    """展开注释式发音标注 信{xìn}。

    Returns:
        (tts_text, clean_text)
        tts_text: 注解展开为 CosyVoice3 hotfix 拼音（如 [x][ìn]），用于合成；
        clean_text: 注解剥除，保留原字（如 信），用于字幕与对齐。
    """
    def _to_hotfix(m):
        return _pinyin_to_hotfix(m.group(2)[1:-1])

    def _to_clean(m):
        return m.group(1)

    tts_text = _ANNOTATION_RE.sub(_to_hotfix, text)
    clean_text = _ANNOTATION_RE.sub(_to_clean, text)
    return tts_text, clean_text


# ═══════════════════════════════════════════════════════════════
#  Word-level timestamps via external ASR engines
# ═══════════════════════════════════════════════════════════════
# 两个引擎可选：funasr / mlx-whisper。ASR 只用于提取"声学时间戳"，
# 最终 srt 里的文字一律用调用方提供的原文，保证不改字。

_ASR_ENGINE = None   # 缓存已加载的引擎，避免重复加载模型
_ASR_ENGINE_NAME = None


def _load_funasr():
    from funasr import AutoModel as FunASRAutoModel
    # paraformer-zh 是官方短名，原生输出字级时间戳（timestamp 字段）。
    # 注意：用长模型名 speech_paraformer-large_asr_nat-... 时不会返回 timestamp，
    # 必须用 paraformer-zh 才能拿到逐字时间戳。
    # 注意：不能加 punc_model！加标点模型后 text 会变成无空格连续文本，
    # 导致 text.split() 无法逐字对齐 timestamp。去掉标点模型，text 才是
    # 空格分隔的字，timestamp 与之逐一对应。
    return FunASRAutoModel(model="paraformer-zh",
                           vad_model="fsmn-vad",
                           disable_update=True,
                           device="cpu" if not _cuda_available() else "cuda")


def _cuda_available():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def _extract_funasr_words(wav_path, sample_rate):
    """FunASR: 返回字级时间戳 [(char, start_sec, end_sec), ...]"""
    global _ASR_ENGINE, _ASR_ENGINE_NAME
    if _ASR_ENGINE is None or _ASR_ENGINE_NAME != 'funasr':
        _ASR_ENGINE = _load_funasr()
        _ASR_ENGINE_NAME = 'funasr'
    res = _ASR_ENGINE.generate(input=wav_path, batch_size_s=60)
    res = res[0]
    words = []
    # paraformer-zh 的 text 是空格分隔的字，timestamp 与之逐一对应（毫秒）
    text = res.get('text', '')
    ts = res.get('timestamp', []) or []
    chars = text.split()
    if len(ts) == len(chars):
        for c, (s, e) in zip(chars, ts):
            words.append((c, s / 1000.0, e / 1000.0))
    return words


def _load_mlx_whisper():
    import mlx_whisper
    return mlx_whisper


def _extract_mlx_whisper_words(wav_path, sample_rate, model_id='mlx-community/whisper-large-v3-mlx'):
    """mlx-whisper: 返回词级时间戳 [(char, start_sec, end_sec), ...]
    注意：mlx-whisper 是词级（word）时间戳，中文一个词常含多个字，
    这里把词的时长按其字数均分到每个字。
    """
    import mlx_whisper
    res = mlx_whisper.transcribe(wav_path, path_or_hf_repo=model_id, word_timestamps=True)
    words = []
    for seg in res.get('segments', []):
        for w in seg.get('words', []):
            word_text = w['word'].replace(' ', '')
            if not word_text:
                continue
            start, end = w['start'], w['end']
            chars = list(word_text)
            n = len(chars)
            per = (end - start) / n if n else 0
            for i, c in enumerate(chars):
                words.append((c, start + i * per, start + (i + 1) * per))
    return words


def _asr_word_timestamps(wav_path, sample_rate, engine='funasr', model_id=None):
    """统一入口：根据 engine 返回字级时间戳 [(char, start_sec, end_sec), ...]"""
    if engine == 'funasr':
        return _extract_funasr_words(wav_path, sample_rate)
    elif engine == 'mlx-whisper':
        return _extract_mlx_whisper_words(wav_path, sample_rate, model_id or 'mlx-community/whisper-large-v3-mlx')
    else:
        raise ValueError('unknown asr engine: {}'.format(engine))


def char_level_timestamps(text, wav_path, sample_rate, engine='funasr', model_id=None,
                          return_align=False):
    """把 ASR 时间戳映射回给定原文，返回逐字时间。

    保证每个 char 都来自 text（不改字）。使用 difflib 在字符级把 ASR 识别序列
    对齐到原文；ASR 缺失/多余的字通过相邻锚点线性插值补全。

    Args:
        return_align: 为 True 时返回 4 元组 (char, start, end, aligned)，
            aligned 表示该字是否被 ASR 真正对齐（False = 插值补出的）。
    """
    import difflib
    asr_words = _asr_word_timestamps(wav_path, sample_rate, engine, model_id)
    if not asr_words:
        # ASR 无结果，退化为按时长均匀分配
        raise RuntimeError('ASR 未能提取任何字级时间戳')

    # ASR token 可能含多个字符（英文单词/数字等），而 SequenceMatcher 的下标
    # 是按"字符"计的。这里把每个 token 的时长按字符数均分，展平成逐字序列，
    # 保证下标与字符一一对应（否则会出现 IndexError）。
    asr_char_times = []   # [(char, start_sec, end_sec), ...]
    for tok, s, e in asr_words:
        n_chars = len(tok)
        if n_chars == 0:
            continue
        per = (e - s) / n_chars
        for k, ch in enumerate(tok):
            asr_char_times.append((ch, s + k * per, s + (k + 1) * per))

    asr_text = ''.join(c for c, _, _ in asr_char_times)
    target = ''.join(c for c in text)

    sm = difflib.SequenceMatcher(None, target, asr_text, autojunk=False)
    # 建立原文每个字符的时间区间
    n = len(target)
    starts: List[Optional[float]] = [None] * n
    ends: List[Optional[float]] = [None] * n
    # 通过 opcodes 对齐：只信任 equal 块；其余用插值
    matches = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == 'equal':
            # target[i1:i2] 对应 asr_text[j1:j2]
            for k, off in enumerate(range(j1, j2)):
                c, s, e = asr_char_times[off]
                matches.append((i1 + k, s, e))
    # 把所有匹配按 target 位置填入，缺失的用相邻插值
    match_map = {i: (s, e) for i, s, e in matches}
    filled = []
    last_i, last_e = -1, 0.0
    for i in range(n):
        aligned = i in match_map
        if aligned:
            s, e = match_map[i]
        else:
            # 插值：找前后最近的锚点
            prev_e = last_e
            next_s = None
            for k in range(i + 1, n):
                if k in match_map:
                    next_s = match_map[k][0]
                    break
            if next_s is not None:
                s = prev_e
                e = next_s
            else:
                s = prev_e
                e = prev_e + 0.1
        starts[i] = s
        ends[i] = e
        if return_align:
            filled.append((target[i], s, e, aligned))
        else:
            filled.append((target[i], s, e))
        last_i, last_e = i, e
    return filled


def _is_pure_punct(token: str) -> bool:
    """判断 token 是否纯标点（不含汉字/字母/数字）。"""
    for ch in token:
        if ch.isalnum() or '\u4e00' <= ch <= '\u9fff':
            return False
    return bool(token)


def _core_chars(text: str) -> str:
    """只保留"实字"（去掉空白与标点），用于把字幕块对回原文。"""
    return ''.join(ch for ch in text if not _is_pure_punct(ch))


def _len_chars(text: str) -> int:
    """可见字数（不计空白与标点），字幕长度统一按这个口径算。"""
    return len(_core_chars(text))


def _map_norm_back(raw_text, norm_sentences):
    """把归一化后的句子映射回原始文本片段（保留原始写法，如阿拉伯数字）。

    文本归一化（ttsfrd/wetext）会把"2026年10月4日"改写成中文读法，便于 TTS 朗读。
    但字幕应显示原文。这里用 difflib 在字符级把归一化文本对齐回原文，取每句在
    原文中的对应片段，从而既保留原写法，又保证句段数量与合成段一一对应。

    Args:
        raw_text: 未归一化的原始文本（字幕显示用）。
        norm_sentences: text_normalize 返回的归一化句子列表。
    Returns:
        与 norm_sentences 等长的原文片段列表。
    """
    import difflib
    norm_full = ''.join(norm_sentences)
    if not norm_full or not raw_text:
        return list(norm_sentences)

    sm = difflib.SequenceMatcher(None, norm_full, raw_text, autojunk=False)
    # 归一化下标 -> 原文下标的单调映射
    idx_map = {}
    raw_cursor = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == 'equal':
            for k in range(i2 - i1):
                idx_map[i1 + k] = j1 + k
        elif tag == 'replace':
            for k in range(i1, i2):
                idx_map[k] = j1
        else:
            for k in range(i1, i2):
                idx_map[k] = raw_cursor
        if tag != 'insert':
            raw_cursor = j2

    out = []
    pos = 0
    for s in norm_sentences:
        start, end = pos, pos + len(s) - 1
        pos += len(s)
        r_start = idx_map.get(start)
        r_end = idx_map.get(end)
        if r_start is None or r_end is None or r_end < r_start:
            out.append(s)     # 极少数无法映射的情况：保留归一化句
            continue
        piece = _norm_ws(raw_text[r_start:r_end + 1])
        out.append(piece if piece else s)
    return out


def shift_leading_punct(segments):
    """把每条字幕开头的"收尾标点"挪回上一条结尾。

    上游句子切分可能把闭合引号等切给下一句，导致字幕里出现只含一个 "”"
    的条目，或把引语句拆成两条。这里把它们归位；某条若因此变空，时间并入上一条。

    Args:
        segments: [{'text','start','end'}, ...]
    Returns:
        处理后的新列表
    """
    out = []
    for seg in segments:
        text = str(seg.get('text', ''))
        i = 0
        while i < len(text) and text[i] in _MOVABLE_LEADING:
            i += 1
        prefix, rest = text[:i], _norm_ws(text[i:])
        if out and prefix:
            out[-1]['text'] = out[-1]['text'].rstrip() + prefix
        if rest:
            out.append({'text': rest, 'start': seg['start'], 'end': seg['end']})
        elif out:
            # 本条只剩标点：时间并入上一条
            out[-1]['end'] = max(out[-1]['end'], seg['end'])
        # 若 out 为空且无正文（整条纯标点且是首条）→ 丢弃
    return out


def merge_punct_chars(segs):
    """把逐字序列中的纯标点并入前一条（逐字模式用）。

    标点不单独成条：时间并入前一条目；仅问号/感叹号保留文本追加到前一条目。

    Args:
        segs: [(text, start_sec, end_sec), ...]
    Returns:
        处理后的 [(text, start_sec, end_sec), ...]
    """
    out = []
    for c, s, e in segs:
        if _is_pure_punct(c):
            if out:
                pc, ps, pe = out[-1]
                keep = c if c in _TRAILING_KEEP else ''
                out[-1] = (pc + keep, ps, max(pe, e))
            # 前面没有条目时直接跳过（不产生纯标点字幕）
            continue
        out.append((c, s, e))
    return out


def _clamp_unaligned_edges(segs, drop_flag=False):
    """把首尾"未被 ASR 对齐"的字符压缩到贴近锚点的短窗口内。

    首尾未对齐字符的插值时间往往跨越静音（如开头 0~0.92s 的空白），直接显示会让
    字幕覆盖静音区；但直接丢弃又会丢失真实文本（ASR 偶尔漏字）。因此这里把它们
    压缩成锚点旁最多 max_edge 秒的短窗口，既不覆盖长静音、也不丢文本。

    Args:
        segs: (char, start, end, aligned) 列表。
        drop_flag: 为 True 时返回 3 元组（去掉 aligned 标记）。
    """
    n = len(segs)
    if n == 0 or len(segs[0]) != 4:
        return [(s[0], s[1], s[2]) for s in segs] if drop_flag else list(segs)

    first = next((i for i in range(n) if segs[i][3]), None)
    last = next((i for i in range(n - 1, -1, -1) if segs[i][3]), None)
    if first is None or last is None:
        # 没有任何对齐信息，原样返回
        return [(s[0], s[1], s[2]) for s in segs] if drop_flag else list(segs)

    MAX_EDGE, PER_CHAR = 0.6, 0.2
    out = [[c, s, e, a] for c, s, e, a in segs]

    # 头部未对齐 run [0, first)：压缩到第一个锚点前的短窗口
    if first > 0:
        win = min(first * PER_CHAR, MAX_EDGE)
        run_start = max(segs[first][1] - win, 0.0)
        per = win / first
        for k in range(first):
            out[k][1] = run_start + k * per
            out[k][2] = run_start + (k + 1) * per

    # 尾部未对齐 run (last, n)：压缩到最后一个锚点后的短窗口
    tail_n = n - 1 - last
    if tail_n > 0:
        win = min(tail_n * PER_CHAR, MAX_EDGE)
        run_start = segs[last][2]
        per = win / tail_n
        for k in range(tail_n):
            idx = last + 1 + k
            out[idx][1] = run_start + k * per
            out[idx][2] = run_start + (k + 1) * per

    if drop_flag:
        return [(c, s, e) for c, s, e, _ in out]
    return [tuple(x) for x in out]


def word_level_timestamps(text, char_segs, clamp_unaligned_edges=True,
                          merge_punct=True):
    """把逐字时间戳按 jieba 分词合并成词级时间戳。

    Args:
        text: 原文（与 char_segs 字符一一对应）。
        char_segs: 逐字时间戳，3 元组 (char, start, end) 或 4 元组
            (char, start, end, aligned)（由 char_level_timestamps(return_align=True) 提供）。
        clamp_unaligned_edges: 为 True 时把首尾"未被 ASR 对齐"的字符时间压缩到
            锚点旁的短窗口（避免字幕覆盖静音，同时不丢文本）。需 4 元组输入才生效。
        merge_punct: 为 True 时纯标点词条不单独成条：时间并入前一个词，
            仅结尾的问号/感叹号保留文本追加到前词。

    Returns:
        词级时间戳 [(word, start_sec, end_sec), ...]，每个 word 来自原文。
    """
    import jieba
    # 用 jieba 对原文分词；空白 token 会被跳过，但位置照常推进（保证下标不漂移）
    raw_tokens = list(jieba.cut(text))
    if not any(t.strip() for t in raw_tokens):
        return [(s[0], s[1], s[2]) for s in char_segs]

    # 首尾未对齐字符的时间压缩（保留对齐标记，仅调整时间）
    has_align = len(char_segs) > 0 and len(char_segs[0]) == 4
    if has_align and clamp_unaligned_edges:
        char_segs = _clamp_unaligned_edges(char_segs)

    # 逐字时间戳按原文顺序建索引
    segs_by_char = {idx: (s[1], s[2]) for idx, s in enumerate(char_segs)}

    pos = 0
    words = []          # [(word, start, end), ...]
    for token in raw_tokens:
        n = len(token)
        if not token.strip():
            pos += n   # 空白 token 不输出，但位置要推进
            continue
        # 取 token 对应的字区间 [pos, pos+n)
        start = segs_by_char[pos][0] if pos in segs_by_char else 0.0
        end_pos = pos + n - 1
        end = segs_by_char[end_pos][1] if end_pos in segs_by_char else start

        if merge_punct and _is_pure_punct(token):
            # 纯标点并入前一个词：延长时间；仅保留问号/感叹号文本
            if words:
                pw, ps, pe = words[-1]
                keep = ''.join(ch for ch in token if ch in _TRAILING_KEEP)
                words[-1] = (pw + keep, ps, max(pe, end))
            pos += n
            continue

        words.append((token, start, end))
        pos += n

    return words


def _resolve_range(srt_range=None):
    """把 srt_range 归一化成 (min, max)。

    None/空/格式不对 → 默认区间；min<=0 → (0, 0)（不合并也不切）；
    max<=0（min>0）→ 不设上限，只合并不切；max<min → 按 min 处理。
    """
    if not srt_range:
        return _SUBTITLE_RANGE
    try:
        min_len, max_len = srt_range
    except (TypeError, ValueError):
        return _SUBTITLE_RANGE
    try:
        min_len, max_len = int(min_len), int(max_len)
    except (TypeError, ValueError):
        return _SUBTITLE_RANGE
    if min_len <= 0:
        return (0, 0)
    if 0 < max_len < min_len:
        max_len = min_len
    return (min_len, max(0, max_len))


def split_subtitle_sentences(text, srt_range=_SUBTITLE_RANGE, trim=True):
    """先切句、再切分句：正常情况下一条字幕就是一个完整的句子。

    1) 按句末标点（。！？…!?）切句——句子是最小单位，不跨句；
    2) 过短的句子先与相邻句子合并（累积到 min），避免一闪而过；
    3) 只有合并后的句子超过 max 时，才在**句子内部**按逗号切分句，
       每片不少于 min、尾巴并回本组最后一片，绝不并进下一句。

    这样普通长度的句子不会被切开。旧版是按字数一路往后累积的，会把上一句的
    尾巴划给下一句（"…孩子们，" | "真美啊！第二滴眼泪说…"）。

    与 CosyVoice 合成用的 60~80 token 长句切分解耦：只用于字幕断句。

    Args:
        text: 待断句文本。
        srt_range: 字数区间 (min, max)。(0, 0) 表示不合并、也不按长度切分句；
            max=0（min>0）表示只合并不切；None 用默认区间。
        trim: 是否清理句尾标点（只保留问号/感叹号）。跨段续接前需传 False，
            否则逗号会被提前抹掉、丢失句子边界信息。

    Returns:
        断句后的字符串列表（非空）。
    """
    # 1) 按句末标点切句；孤悬的全角引号归并到前一句
    parts = [p for p in _SUBTITLE_SENT_END.split(text) if p.strip()]
    sents = []
    for p in parts:
        if sents and p in ('"', '"', '”', '「', '」'):
            sents[-1] = sents[-1] + p
        else:
            sents.append(p)

    min_len, max_len = _resolve_range(srt_range)
    if min_len <= 0:
        cues = [s.strip() for s in sents]
    else:
        # 2) 过短的句子与相邻句子合并成"句子组"——但只在不超长时才合并，
        #    宁可留一条短字幕，也不为了凑长度把下一句切开
        groups, buf = [], ''
        for s in sents:
            if buf and max_len > 0 and _len_chars(buf + s) > max_len:
                groups.append(buf)
                buf = s
            else:
                buf += s
            if _len_chars(buf) >= min_len:
                groups.append(buf)
                buf = ''
        if buf.strip():
            if (groups and max_len > 0
                    and _len_chars(groups[-1] + buf) <= max_len):
                groups[-1] += buf          # 末尾余量并回上一组
            else:
                groups.append(buf)
        # 3) 只有超长的组才在句内按逗号切
        cues = []
        for g in groups:
            cues.extend(_split_long_group(g.strip(), (min_len, max_len)))

    if not trim:
        return [c for c in cues if c]
    return [_trim_trailing_punct(c) for c in cues if c]


def _split_long_group(group, srt_range=_SUBTITLE_RANGE):
    """句子组不超过 max 就整条返回；超过时在句内按逗号切。

    每片按 min 累积；末尾不足 min 的尾巴并回本组前一片。
    """
    min_len, max_len = _resolve_range(srt_range)
    if min_len <= 0 or max_len <= 0 or _len_chars(group) <= max_len:
        return [group]
    clauses = [p for p in _SUBTITLE_CLAUSE_END.split(group) if p.strip()]
    if len(clauses) <= 1:
        return [group]

    cues, buf = [], ''
    for p in clauses:
        buf += p
        if _len_chars(buf) >= min_len:
            cues.append(buf.strip())
            buf = ''
    if buf.strip():
        if cues:
            cues[-1] = cues[-1] + buf.strip()      # 尾巴留在本组，不跨句
        else:
            cues.append(buf.strip())
    return cues


def _can_merge(prev_text, text, max_len):
    """合并后是否不超过上限（max_len<=0 表示不设上限）。"""
    return max_len <= 0 or _len_chars(prev_text + text) <= max_len


def _ends_sentence(text: str) -> bool:
    """文本是否以句末标点结束（会跨过句尾的引号/括号）。"""
    t = (text or '').strip()
    while t and t[-1] in _CLOSERS:
        t = t[:-1].strip()
    return bool(t) and t[-1] in _SENT_END_CHARS


def join_broken_cues(pieces, srt_range=(0, 0)):
    """把合成段接缝处被切断的句子接回去（字幕不跨句，也不在句中切开）。

    合成时 frontend 按 token 预算切段，切点可能落在逗号处
    （"…看见孩子们，" | "真美啊！…"）。段内字幕由 split_subtitle_sentences
    负责（先切句、再在句内切分句），这里只处理**段与段的接缝**：
    若上一块还没以句末标点结束、而当前块是新合成段的第一块，就把两块接起来
    （文本拼接、时间取并集）。

    Args:
        pieces: [{'text','start','end', 'chunk_start'?'attach_to_prev'?}, ...]，
            text 必须保留原始标点（split_subtitle_sentences(..., trim=False)）。
        srt_range: 字数区间 (min, max)。默认 (0, 0) = 只做接缝续接、不合并；
            min>0 时把过短字幕合并到 min，合并后不超过 max（max=0 不设上限）。

    Returns:
        新的 segment 列表（已 trim 句尾标点）。
    """
    cues = []
    for p in pieces:
        text = p.get('text') or ''
        if not text.strip():
            continue
        sep = p.get('sep_before') or ''
        attach = bool(p.get('chunk_start') or p.get('attach_to_prev'))
        unfinished = bool(cues) and not _ends_sentence(cues[-1]['text'])
        if (attach and unfinished
                and not any(ch in _SENT_END_CHARS for ch in sep)):
            joiner = ''.join(ch for ch in sep if not ch.isspace())
            cues[-1]['text'] = cues[-1]['text'].rstrip() + joiner + text.lstrip()
            cues[-1]['end'] = max(cues[-1]['end'], p['end'])
        else:
            cues.append({'text': text, 'start': p['start'], 'end': p['end']})

    min_len, max_len = _resolve_range(srt_range)
    if min_len > 0:
        merged = []
        for c in cues:
            if (merged and _len_chars(merged[-1]['text']) < min_len
                    and _can_merge(merged[-1]['text'], c['text'], max_len)):
                merged[-1]['text'] = merged[-1]['text'].rstrip() + c['text'].lstrip()
                merged[-1]['end'] = max(merged[-1]['end'], c['end'])
            else:
                merged.append(c)
        # 末尾太短：并入前一条（不单独留一条只有几个字的字幕）
        if (len(merged) > 1 and _len_chars(merged[-1]['text']) < min_len
                and _can_merge(merged[-2]['text'], merged[-1]['text'], max_len)):
            tail = merged.pop()
            merged[-1]['text'] = merged[-1]['text'].rstrip() + tail['text'].lstrip()
            merged[-1]['end'] = max(merged[-1]['end'], tail['end'])
        cues = merged

    for c in cues:
        c['text'] = _trim_trailing_punct(c['text'])
    return [c for c in cues if c['text'].strip()]


def stitch_cues_by_source(source, cues, srt_range=_SUBTITLE_RANGE):
    """按原文重建已有字幕块（缓存修复），不改音频。

    段落级缓存把字幕和音频一起落库，命中时不会重新合成；旧版按字数一路往后
    累积，会出现 "…孩子们" | "真美啊！第二滴眼泪说…" 这种把上一句的尾巴
    粘到下一句开头、或一条里塞两句的情形。这里不动音频，只按源文本重建：

    1. 用当前规则重新断句（一条 = 一个完整句子；超长句才在句内按逗号切）；
    2. 旧字幕块的边界当作时间锚点（实字序号 → 时间），新边界按锚点线性插值取时间，
       所以时间轴仍贴着原音频，只是文字重新分配；
    3. 文字总字数与旧字幕不一致（如数字被归一化改写）时不动，原样返回。

    Args:
        source: 该段落原始文本（夹带停顿标记也没关系，会被忽略）。
        cues: [{'text','start','end'}, ...]，按时间顺序（缓存里的 srt 字段）。
        srt_range: 断句的字数区间 (min, max)（与配置 srt_range 一致）。

    Returns:
        重建后的 cues；与原文对不上时原样返回。
    """
    if not source or not cues:
        return cues

    src = _PAUSE_MARKER_RE.sub('', source)
    cores = [_core_chars(c['text']) for c in cues]
    if ''.join(cores) != _core_chars(src):
        return cues                       # 与原文对不上，保守不动

    # 用新规则重新断句（一条 = 一个完整句子；超长句才在句内按逗号切）
    texts = split_subtitle_sentences(src, srt_range or _SUBTITLE_RANGE)
    if not texts:
        return cues

    # 旧字幕块的边界 = 时间锚点（实字序号, 时间）；新边界按锚点线性插值取时间，
    # 这样既修正了断句，又不会让字幕与音频明显错位。
    anchors = [(0, float(cues[0]['start']))]
    pos = 0
    for core, c in zip(cores, cues):
        pos += len(core)
        anchors.append((pos, float(c['end'])))

    def _time_at(core_pos):
        for (p0, t0), (p1, t1) in zip(anchors, anchors[1:]):
            if core_pos <= p1:
                return t1 if p1 == p0 else t0 + (t1 - t0) * (core_pos - p0) / (p1 - p0)
        return anchors[-1][1]

    out, pos = [], 0
    for t in texts:
        n = len(_core_chars(t))
        if n == 0:
            continue
        start = _time_at(pos)
        pos += n
        out.append({'text': t, 'start': start, 'end': _time_at(pos)})
    return out


def _len_zh(text: str) -> int:
    """粗略估算字符长度，用于按比例分配时长。"""
    return len(text)


# ═══════════════════════════════════════════════════════════════
#  SRT helpers
# ═══════════════════════════════════════════════════════════════

def _fmt_srt_time(seconds: float) -> str:
    """Convert seconds to SRT timestamp: HH:MM:SS,mmm"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    # clamp millis to [0, 999]
    millis = max(0, min(999, millis))
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def build_srt(segments: List[Dict]) -> str:
    """Build SRT formatted string from segment list.

    Each segment: {text: str, start: float (seconds), end: float (seconds)}
    """
    lines = []
    for idx, seg in enumerate(segments, 1):
        lines.append(str(idx))
        lines.append(
            f"{_fmt_srt_time(seg['start'])} --> {_fmt_srt_time(seg['end'])}"
        )
        lines.append(seg['text'])
        lines.append('')
    return '\n'.join(lines)


# ═══════════════════════════════════════════════════════════════
#  Asynchronous versions of the helpers (for webui streaming)
# ═══════════════════════════════════════════════════════════════

def _fmt_vtt_time(seconds: float) -> str:
    """VTT timestamp: HH:MM:SS.mmm (WebVTT format)"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    millis = max(0, min(999, millis))
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def build_vtt(segments: List[Dict]) -> str:
    """Build WebVTT formatted string from segment list."""
    lines = ['WEBVTT', '']
    for idx, seg in enumerate(segments, 1):
        lines.append(
            f"{_fmt_vtt_time(seg['start'])} --> {_fmt_vtt_time(seg['end'])}"
        )
        lines.append(seg['text'])
        lines.append('')
    return '\n'.join(lines)


def parse_srt(content: str) -> List[Dict]:
    """解析 SRT 文本为 [{text, start(秒), end(秒)}, ...]。

    用于并行合成后合并各分段字幕（需要整体平移时间轴）。
    """
    ts = re.compile(r'(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)')
    segments: List[Dict] = []
    cur = None
    for raw in content.splitlines():
        line = raw.strip()
        m = ts.search(line)
        if m:
            if cur is not None:
                segments.append(cur)
            g = [int(x) for x in m.groups()]
            cur = {
                'text': '',
                'start': g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000.0,
                'end': g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000.0,
            }
        elif cur is not None and line:
            cur['text'] = (cur['text'] + '\n' + line).strip()
        elif cur is not None:
            segments.append(cur)
            cur = None
    if cur is not None:
        segments.append(cur)
    return segments


# ═══════════════════════════════════════════════════════════════
#  Wrapper
# ═══════════════════════════════════════════════════════════════

class CosyVoiceSRT:
    """Middleware wrapper that adds SRT generation to any CosyVoice instance.

    - Without `return_srt` / `srt_path`: behaves **identically** to the
      original CosyVoice (generator yields ``{'tts_speech': tensor}``).
    - With ``return_srt=True``: consumes the whole generator internally,
      returns ``(full_audio_tensor, srt_string)`` (requires ``stream=False``).
    - With ``srt_path='path.srt'``: same as above, also writes the .srt file.
    - Use ``return_subtitles='srt'`` / ``return_subtitles='vtt'`` to choose
      between SRT and WebVTT format.

    Additionally supports ``build_subtitles_only=True`` to produce subtitles
    **without synthesising audio** (uses only the frontend sentence split and
    a simulated placeholder duration). Useful for previewing subtitle timing.

    Also supports ``return_seq`` to return per-sentence audio chunks alongside
    per-sentence SRT entries instead of concatenated audio.
    """

    def __init__(self, cosyvoice):
        self._cv = cosyvoice
        self.sample_rate = getattr(cosyvoice, 'sample_rate', 24000)

    # ── transparent delegation ──

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        return getattr(self._cv, name)

    # ── internal runner ──

    def _run_and_build(
        self, method_name: str, tts_text,
        return_srt: bool, srt_path: Optional[str],
        return_subtitles: Optional[str], build_subtitles_only: bool,
        return_seq: bool, subtitle_split: bool = True,
        subtitle_range: Optional[Tuple[int, int]] = None,
        asr_engine: Optional[str] = None,
        asr_model_id: Optional[str] = None,
        subtitle_text: Optional[str] = None,
        *args, **kwargs
    ):
        """Run a single inference method, collect segments, optionally build subtitles.

        Args:
            method_name: e.g. 'inference_sft'
            tts_text: passed to the inference method (string or generator)
            return_srt / srt_path / return_subtitles / build_subtitles_only / return_seq:
                described in the class docstring.
            subtitle_split: when True, further split each synthesis segment into
                sentence-level subtitles (by 。？！，, etc.) and apportion the
                segment's duration proportionally by character count. This only
                affects subtitles, NOT the synthesis prosody.
            subtitle_range: (min, max) visible characters per subtitle. Adjacent
                short sentences are merged backward until min; a cue longer than max
                is split at inner punctuation (，、；：). (0, 0) disables both, and
                max=0 (with min>0) keeps merging but never splits inside a sentence.
            asr_engine: optional ASR engine ('funasr' or 'mlx-whisper') for
                word-level timestamps. When set, synthesised audio is aligned to
                tts_text via ASR and a word-level SRT is produced.
            asr_model_id: optional model id for mlx-whisper (default
                'mlx-community/whisper-large-v3-mlx').
            sentence_pause: 句间停顿秒数（默认 0）。在相邻合成段之间插入等长静音，
                字幕时间轴同步顺延（静音段不落字幕）。注意停顿加在"合成段"边界
                （约每 60~80 字一段），不是每个句子。
            *args / **kwargs: forwarded to the inference method.

        Returns:
            When subtitles are not requested:
                The original generator.
            When build_subtitles_only is True:
                (None, subtitles_string)
            When return_seq is True:
                A generator yielding (audio_tensor, srt_entry_dict) per sentence.
            Otherwise:
                (full_audio_tensor, subtitles_string)
        """
        word_srt = asr_engine is not None
        want_subtitles = return_srt or bool(srt_path) or return_subtitles is not None or word_srt

        # 包装器专有参数：必须在委托判断之前取出，否则会被透传给底层模型导致 TypeError
        sentence_pause = float(kwargs.pop('sentence_pause', 0.0) or 0.0)

        if not want_subtitles and not build_subtitles_only and not return_seq:
            # No SRT requested — delegate to original
            return getattr(self._cv, method_name)(tts_text, *args, **kwargs)

        # ── Pre-split text for SRT ──
        # subtitle_text（若提供）用于字幕断句（如剥除发音注解后的干净原文），
        # 合成仍使用 tts_text（含 hotfix 拼音）。两者标点一致时句段数一一对应。
        # 注意：text_normalize 会做文本归一化（数字→中文读法），这里把归一化后的
        # 句子再映射回原文，使字幕保留原始写法（如"2026年10月4日"）。
        text_frontend = kwargs.pop('text_frontend', True)
        split_source = subtitle_text if subtitle_text is not None else tts_text
        if isinstance(split_source, str):
            texts = _map_norm_back(split_source, list(self._cv.frontend.text_normalize(
                split_source, split=True, text_frontend=text_frontend
            )))
        else:
            # tts_text is a generator; we can't pre-split
            texts = None

        # ── Build subtitles only (dry-run, no synthesis) ──
        if build_subtitles_only:
            pieces = []
            if texts:
                dummy_duration = 2.0  # placeholder seconds per sentence
                offset = 0.0
                for t in texts:
                    # trim=False：先保留逗号等句内标点，等跨段续接完成后再统一清理
                    subs = (split_subtitle_sentences(
                                t, subtitle_range, trim=False)
                            if subtitle_split else [t])
                    n = max(len(subs), 1)
                    per = dummy_duration / n
                    for k, s in enumerate(subs):
                        pieces.append({
                            'text': s,
                            'start': offset,
                            'end': offset + per,
                            'chunk_start': (k == 0),
                        })
                        offset += per
            segments = join_broken_cues(pieces)
            return None, self._format_subtitles(segments, return_subtitles or 'srt')

        # ── Run inference and collect segments ──
        # Remove 'return_srt'/'srt_path'/'return_subtitles'/'build_subtitles_only'/'return_seq' from kwargs
        # since they may have been mixed in
        for k in ['return_srt', 'srt_path', 'return_subtitles', 'build_subtitles_only', 'return_seq']:
            kwargs.pop(k, None)

        gen = getattr(self._cv, method_name)(tts_text, *args, **kwargs)

        if return_seq:
            # Yield (audio, srt_entry) per sentence
            return self._yield_seq(gen, texts, subtitle_split, subtitle_range)

        # Collect all
        pieces = []          # 未清理标点的断句块，允许跨合成段续接
        offset = 0.0
        audios = []
        pause_samples = int(round(sentence_pause * self.sample_rate)) if sentence_pause > 0 else 0

        for idx, result in enumerate(gen):
            chunk = result['tts_speech']
            if pause_samples and audios:
                # 句间插入静音（字幕时间轴同步后移，静音段不落字幕）
                audios.append(torch.zeros(1, pause_samples,
                                          dtype=chunk.dtype, device=chunk.device))
                offset += pause_samples / self.sample_rate
            audios.append(chunk)
            duration = chunk.shape[1] / self.sample_rate
            seg_text = (texts[idx] if texts and idx < len(texts)
                        else f'[{idx}]')
            if subtitle_split and texts:
                # 段内：先切句、再在句内切分句（trim=False 保留标点，供接缝判断），
                # 并按字数比例分配本段时长
                subs = split_subtitle_sentences(seg_text, subtitle_range,
                                                trim=False)
                total = max(sum(_len_zh(s) for s in subs), 1)
                acc = offset
                for k, s in enumerate(subs):
                    dur = duration * _len_zh(s) / total
                    pieces.append({
                        'text': s,
                        'start': acc,
                        'end': acc + dur,
                        'chunk_start': (k == 0),   # 段首块可能与上一段属于同一句
                    })
                    acc += dur
                offset += duration
                continue
            pieces.append({
                'text': seg_text,
                'start': offset,
                'end': offset + duration,
            })
            offset += duration

        # 跨合成段续接：段首块若接在未完结的句子后面，说明 frontend 把句子
        # 从中间切开了 → 接回上一条（句尾标点清理也在这里做）
        segments = join_broken_cues(pieces)

        # 上游切分可能把闭合引号等切给下一句，这里把开头的收尾标点挪回上一条
        segments = shift_leading_punct(segments)

        full_audio = torch.cat(audios, dim=1) if audios else torch.empty(1, 0)

        subtitle_format = (return_subtitles if return_subtitles is not None
                           else 'srt')

        if word_srt:
            # ── Word-level SRT via ASR alignment ──
            if not isinstance(tts_text, str):
                raise ValueError('word-level SRT requires tts_text to be a string, not a generator')
            import tempfile, os as _os
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmpf:
                tmp_wav = tmpf.name
            try:
                import torchaudio
                torchaudio.save(tmp_wav, full_audio, self.sample_rate)
                word_segs = char_level_timestamps(
                    tts_text, tmp_wav, self.sample_rate,
                    engine=asr_engine, model_id=asr_model_id,
                )
            finally:
                if _os.path.exists(tmp_wav):
                    _os.remove(tmp_wav)
            # 逐字（可合并为词或保持逐字）构建 segment 列表
            segments = [{'text': c, 'start': s, 'end': e} for c, s, e in word_segs]
            subtitles_content = self._format_subtitles(segments, subtitle_format)
            if srt_path:
                with open(srt_path, 'w', encoding='utf-8') as f:
                    f.write(subtitles_content)
            return full_audio, subtitles_content

        subtitles_content = self._format_subtitles(segments, subtitle_format)

        if srt_path:
            with open(srt_path, 'w', encoding='utf-8') as f:
                f.write(subtitles_content)

        return full_audio, subtitles_content

    # ── per-mode wrappers ──

    def inference_sft(self, tts_text, spk_id, stream=False, speed=1.0,
                      text_frontend=True,
                      return_srt=False, srt_path=None,
                      return_subtitles: Optional[str] = None,
                      build_subtitles_only: bool = False,
                      return_seq: bool = False,
                      subtitle_split: bool = True,
                      subtitle_range: Optional[Tuple[int, int]] = None,
                      asr_engine: Optional[str] = None,
                      asr_model_id: Optional[str] = None,
                      sentence_pause: float = 0.0):
        if return_srt or srt_path or return_subtitles or build_subtitles_only or return_seq or asr_engine:
            assert not stream, 'return_srt requires stream=False; use return_seq for streaming access'
        return self._run_and_build(
            'inference_sft', tts_text, return_srt, srt_path,
            return_subtitles, build_subtitles_only, return_seq,
            subtitle_split, subtitle_range,
            asr_engine, asr_model_id,
            spk_id, stream=stream, speed=speed, text_frontend=text_frontend,
            sentence_pause=sentence_pause
        )

    def inference_zero_shot(self, tts_text, prompt_text, prompt_wav,
                            zero_shot_spk_id='', stream=False, speed=1.0,
                            text_frontend=True,
                            return_srt=False, srt_path=None,
                            return_subtitles: Optional[str] = None,
                            build_subtitles_only: bool = False,
                            return_seq: bool = False,
                            subtitle_split: bool = True,
                            subtitle_range: Optional[Tuple[int, int]] = None,
                            asr_engine: Optional[str] = None,
                            asr_model_id: Optional[str] = None,
                            subtitle_text: Optional[str] = None,
                            sentence_pause: float = 0.0):
        if return_srt or srt_path or return_subtitles or build_subtitles_only or return_seq or asr_engine:
            assert not stream, 'return_srt requires stream=False; use return_seq for streaming access'
        return self._run_and_build(
            'inference_zero_shot', tts_text, return_srt, srt_path,
            return_subtitles, build_subtitles_only, return_seq,
            subtitle_split, subtitle_range,
            asr_engine, asr_model_id, subtitle_text,
            prompt_text, prompt_wav,
            zero_shot_spk_id=zero_shot_spk_id,
            stream=stream, speed=speed, text_frontend=text_frontend,
            sentence_pause=sentence_pause
        )

    def inference_cross_lingual(self, tts_text, prompt_wav,
                                zero_shot_spk_id='', stream=False, speed=1.0,
                                text_frontend=True,
                                return_srt=False, srt_path=None,
                                return_subtitles: Optional[str] = None,
                                build_subtitles_only: bool = False,
                                return_seq: bool = False,
                                subtitle_split: bool = True,
                                subtitle_range: Optional[Tuple[int, int]] = None,
                                asr_engine: Optional[str] = None,
                                asr_model_id: Optional[str] = None,
                                sentence_pause: float = 0.0):
        if return_srt or srt_path or return_subtitles or build_subtitles_only or return_seq or asr_engine:
            assert not stream, 'return_srt requires stream=False; use return_seq for streaming access'
        return self._run_and_build(
            'inference_cross_lingual', tts_text, return_srt, srt_path,
            return_subtitles, build_subtitles_only, return_seq,
            subtitle_split, subtitle_range,
            asr_engine, asr_model_id,
            prompt_wav,
            zero_shot_spk_id=zero_shot_spk_id,
            stream=stream, speed=speed, text_frontend=text_frontend,
            sentence_pause=sentence_pause
        )

    def inference_instruct(self, tts_text, spk_id, instruct_text,
                           stream=False, speed=1.0, text_frontend=True,
                           return_srt=False, srt_path=None,
                           return_subtitles: Optional[str] = None,
                           build_subtitles_only: bool = False,
                           return_seq: bool = False,
                           subtitle_split: bool = True,
                           subtitle_range: Optional[Tuple[int, int]] = None,
                           asr_engine: Optional[str] = None,
                           asr_model_id: Optional[str] = None,
                           sentence_pause: float = 0.0):
        if return_srt or srt_path or return_subtitles or build_subtitles_only or return_seq or asr_engine:
            assert not stream, 'return_srt requires stream=False; use return_seq for streaming access'
        return self._run_and_build(
            'inference_instruct', tts_text, return_srt, srt_path,
            return_subtitles, build_subtitles_only, return_seq,
            subtitle_split, subtitle_range,
            asr_engine, asr_model_id,
            spk_id, instruct_text,
            stream=stream, speed=speed, text_frontend=text_frontend,
            sentence_pause=sentence_pause
        )

    def inference_instruct2(self, tts_text, instruct_text, prompt_wav,
                            zero_shot_spk_id='', stream=False, speed=1.0,
                            text_frontend=True,
                            return_srt=False, srt_path=None,
                            return_subtitles: Optional[str] = None,
                            build_subtitles_only: bool = False,
                            return_seq: bool = False,
                            subtitle_split: bool = True,
                            subtitle_range: Optional[Tuple[int, int]] = None,
                            asr_engine: Optional[str] = None,
                            asr_model_id: Optional[str] = None,
                            sentence_pause: float = 0.0):
        if return_srt or srt_path or return_subtitles or build_subtitles_only or return_seq or asr_engine:
            assert not stream, 'return_srt requires stream=False; use return_seq for streaming access'
        return self._run_and_build(
            'inference_instruct2', tts_text, return_srt, srt_path,
            return_subtitles, build_subtitles_only, return_seq,
            subtitle_split, subtitle_range,
            asr_engine, asr_model_id,
            instruct_text, prompt_wav,
            zero_shot_spk_id=zero_shot_spk_id,
            stream=stream, speed=speed, text_frontend=text_frontend,
            sentence_pause=sentence_pause
        )

    # ── internal helpers ──

    def _format_subtitles(self, segments: List[Dict], fmt: str) -> str:
        if fmt == 'vtt':
            return build_vtt(segments)
        return build_srt(segments)

    def _yield_seq(self, gen, texts, subtitle_split=True,
                   subtitle_range: Optional[Tuple[int, int]] = None):
        """Yields (audio_chunk, srt_entry_dict) per sentence."""
        offset = 0.0
        counter = 0
        for idx, result in enumerate(gen):
            audio = result['tts_speech']
            duration = audio.shape[1] / self.sample_rate
            seg_text = (texts[idx] if texts and idx < len(texts)
                        else f'[{idx}]')
            if subtitle_split and texts:
                subs = split_subtitle_sentences(seg_text, subtitle_range)
                if len(subs) > 1:
                    total = max(sum(_len_zh(s) for s in subs), 1)
                    acc = offset
                    for s in subs:
                        dur = duration * _len_zh(s) / total
                        counter += 1
                        yield (audio, {
                            'index': counter,
                            'text': s,
                            'start': acc,
                            'end': acc + dur,
                            'duration': dur,
                        })
                        acc += dur
                    offset += duration
                    continue
                if len(subs) == 1:
                    # 单句时也应用句尾标点规则
                    seg_text = subs[0]
            counter += 1
            entry = {
                'index': counter,
                'text': seg_text,
                'start': offset,
                'end': offset + duration,
                'duration': duration,
            }
            offset += duration
            yield (audio, entry)
