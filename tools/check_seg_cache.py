#!/usr/bin/env python3
"""check_seg_cache.py — 段落级缓存 / join_gap_ms / 首尾裁剪 的离线验收。

不加载模型：用一个"假 cv"生成确定性音频，跑 gen._synth_by_paragraphs 的完整流程。

覆盖场景：
  1. 3 段首跑 → 全 miss；再跑 → 全 hit，且两次输出逐字节相同
  2. 改第 2 段 → 只重合成 1 段，其余命中；srt 单调不重叠
  3. 删第 2 段 → 只剩 1、3 段且全部命中，总时长与预期一致
  4. 改 flow_steps → 指纹变化，全部重合成
  5. join_gap_ms=400 实测 400ms±10ms；[pause:800] 实测 800ms±10ms（未被裁剪）
  6. _trim_edge_silence：首尾静音全裁掉，返回头部裁掉量（供字幕平移）
  7. --seg-cache 布尔值（false/裸参/配置合并/非法值；负参数 --no-seg-cache 已移除）
  8. 段间间隔只有 join_gap_ms 一个来源：50 → 50ms、0 → 0ms；段音频首尾保留 0ms
  9. 改 join_gap_ms 不触发重合成（段音频不变），只重算拼接与字幕时间轴
 10. 全篇开头/结尾不留白

用法：conda run -n cosyvoice python tools/check_seg_cache.py
"""
import argparse
import contextlib
import io
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'third_party', 'Matcha-TTS'))

import torch  # noqa: E402

import gen  # noqa: E402
from srt import build_srt  # noqa: E402

SR = 24000
LEAD_S, TAIL_S, CHAR_S = 0.30, 0.25, 0.06
FAILED = []


def check(name, cond, detail=''):
    flag = 'PASS' if cond else 'FAIL'
    print('[{}] {}{}'.format(flag, name, ('  -> ' + detail) if detail else ''))
    if not cond:
        FAILED.append(name)


class FakeCV:
    """按文本长度生成 "静音 + 正弦 + 静音" 的确定性音频，并返回逐字 srt。"""

    sample_rate = SR

    def __init__(self):
        self.calls = []

    def inference_zero_shot(self, tts_text, prompt_text, prompt_wav, stream=False,
                            speed=1.0, return_subtitles=None, subtitle_min_length=12,
                            subtitle_text=None, sentence_pause=0.0, **kw):
        self.calls.append(tts_text)
        n = max(1, len(tts_text))
        lead = int(LEAD_S * SR)
        tail = int(TAIL_S * SR)
        body = max(1, int(CHAR_S * n * SR))
        t = torch.arange(body, dtype=torch.float32) / SR
        tone = 0.3 * torch.sin(2 * torch.pi * 220.0 * t)
        audio = torch.cat([torch.zeros(1, lead), tone.unsqueeze(0),
                           torch.zeros(1, tail)], dim=1)
        entries = [{'text': ch,
                    'start': LEAD_S + CHAR_S * i,
                    'end': LEAD_S + CHAR_S * (i + 1)} for i, ch in enumerate(tts_text)]
        return audio, build_srt(entries)


def make_args(tmpdir, **over):
    base = dict(
        model='cosyvoice3', voice='fake_voice', out=os.path.join(tmpdir, 'out.wav'),
        srt=os.path.join(tmpdir, 'out.srt'), srt_format='srt', srt_min_length=12,
        flow_steps=5, speed=1.0, sentence_pause=0, auto_pause_chars=0,
        auto_pause_ms=500, seg_cache=True, cache_dir='', join_gap_ms=400,
        seed=0, regen_set=set(),
    )
    base.update(over)
    return argparse.Namespace(**base)


def gaps_ms(speech, sr=SR, thresh_db=-40.0, win_ms=5, min_ms=120):
    """返回低于阈值的静音段 [(start_ms, dur_ms)]。"""
    win = int(sr * win_ms / 1000)
    nframes = speech.shape[-1] // win
    frames = speech[0, :nframes * win].reshape(nframes, win)
    db = 20 * torch.log10(torch.sqrt((frames * frames).mean(dim=1)).clamp_min(1e-8))
    quiet = (db <= thresh_db).tolist()
    out, start = [], None
    for i, q in enumerate(quiet):
        if q and start is None:
            start = i
        elif not q and start is not None:
            dur = (i - start) * win_ms
            if dur >= min_ms:
                out.append((start * win_ms, dur))
            start = None
    if start is not None:
        out.append((start * win_ms, (len(quiet) - start) * win_ms))
    return out


def overlaps(segments):
    bad = 0
    for a, b in zip(segments, segments[1:]):
        if b['start'] < a['end'] - 1e-3:
            bad += 1
    return bad


def main():
    tmpdir = tempfile.mkdtemp(prefix='segcache_check_')
    cache_dir = os.path.join(tmpdir, 'cache')
    print('临时目录:', tmpdir)

    paras1 = ['第一段测试文本。', '第二段测试文本更长一些。', '第三段测试。']
    args = make_args(tmpdir, cache_dir=cache_dir)

    # ── 场景 1：首跑全 miss，再跑全 hit，输出逐字节一致 ──
    cv = FakeCV()
    speech1, seg1 = gen._synth_by_paragraphs(
        cv, args, paras1, 'prompt', '/tmp/fake_prompt.wav')
    calls_first = len(cv.calls)
    check('场景1 首跑：3 段全部合成', calls_first == 3, 'calls={}'.format(calls_first))

    cv2 = FakeCV()
    speech2, seg2 = gen._synth_by_paragraphs(
        cv2, args, paras1, 'prompt', '/tmp/fake_prompt.wav')
    check('场景1 二跑：全部命中（0 次合成）', len(cv2.calls) == 0,
          'calls={}'.format(len(cv2.calls)))
    check('场景1 输出逐字节相同',
          speech1.numpy().tobytes() == speech2.numpy().tobytes(),
          'len {} vs {}'.format(speech1.shape[-1], speech2.shape[-1]))

    # ── 场景 5a：join_gap_ms=400 → 段间静音 400ms ──
    g = gaps_ms(speech1)
    mids = [d for _, d in g]
    check('场景5a join_gap=400 实测 400ms±10ms',
          any(abs(d - 400) <= 10 for d in mids), 'gaps={}'.format(mids))

    # ── 场景 2：改第 2 段 → 只重合成 1 段 ──
    paras2 = [paras1[0], '第二段被改写了，长度不同。', paras1[2]]
    cv3 = FakeCV()
    speech3, seg3 = gen._synth_by_paragraphs(
        cv3, args, paras2, 'prompt', '/tmp/fake_prompt.wav')
    check('场景2 改第 2 段：只重合成 1 段', len(cv3.calls) == 1,
          'calls={}'.format(len(cv3.calls)))
    check('场景2 重合成的正是第 2 段',
          len(cv3.calls) == 1 and cv3.calls[0] == paras2[1],
          'calls={}'.format(cv3.calls))
    check('场景2 srt 单调不重叠', overlaps(seg3) == 0,
          'overlaps={}'.format(overlaps(seg3)))
    check('场景2 字幕覆盖到音频末尾',
          seg3[-1]['end'] <= speech3.shape[-1] / SR + 1e-3,
          'last_end={:.2f}s audio={:.2f}s'.format(
              seg3[-1]['end'], speech3.shape[-1] / SR))

    # ── 场景 3：删第 2 段 → 1、3 段全部命中 ──
    paras3 = [paras1[0], paras1[2]]
    cv4 = FakeCV()
    speech4, seg4 = gen._synth_by_paragraphs(
        cv4, args, paras3, 'prompt', '/tmp/fake_prompt.wav')
    check('场景3 删段后全部命中', len(cv4.calls) == 0,
          'calls={}'.format(len(cv4.calls)))
    # 每段只保留正文（首尾静音裁到语音边界），段间插入完整 400ms
    expect = (int(0.06 * len(paras1[0]) * SR) + int(0.4 * SR)
              + int(0.06 * len(paras1[2]) * SR))
    check('场景3 总时长符合预期(±15ms)',
          abs(speech4.shape[-1] - expect) <= int(0.015 * SR),
          'actual={} expect={}'.format(speech4.shape[-1], expect))
    check('场景3 srt 无重叠', overlaps(seg4) == 0)
    g3 = [d for _, d in gaps_ms(speech4)]
    check('场景3 段间仍有 400ms 间隙', any(abs(d - 400) <= 10 for d in g3),
          'gaps={}'.format(g3))

    # ── 场景 4：改 flow_steps → 指纹变化，全部重合成 ──
    args_fp = make_args(tmpdir, cache_dir=cache_dir, flow_steps=6)
    cv5 = FakeCV()
    gen._synth_by_paragraphs(cv5, args_fp, paras1, 'prompt', '/tmp/fake_prompt.wav')
    check('场景4 改 flow_steps 触发全量重合成', len(cv5.calls) == 3,
          'calls={}'.format(len(cv5.calls)))

    # ── 场景 5b：[pause:800] 边界 800ms 且不被裁剪 ──
    cache2 = os.path.join(tmpdir, 'cache_pause')
    args_p = make_args(tmpdir, cache_dir=cache2)
    cv6 = FakeCV()
    paras_p = ['第一句带标记。[pause:800]', '第二句。']
    speech6, seg6 = gen._synth_by_paragraphs(
        cv6, args_p, paras_p, 'prompt', '/tmp/fake_prompt.wav')
    gp = [d for _, d in gaps_ms(speech6)]
    check('场景5b [pause:800] 实测 800ms±10ms', any(abs(d - 800) <= 10 for d in gp),
          'gaps={}'.format(gp))

    # ── 场景 6：裁剪数学（首尾静音全裁掉，返回头部裁掉量供字幕平移） ──
    wav = torch.cat([torch.zeros(1, int(0.30 * SR)),
                     0.3 * torch.sin(2 * torch.pi * 220.0 * torch.arange(int(1.0 * SR)) / SR).unsqueeze(0),
                     torch.zeros(1, int(0.25 * SR))], dim=1)
    cropped, head_trim = gen._trim_edge_silence(wav, SR)
    check('场景6 裁掉首部静音 300ms', abs(head_trim / SR * 1000 - 300) <= 12,
          'head_trim={:.1f}ms'.format(head_trim / SR * 1000))
    check('场景6 只剩正文（原长 - 550ms）',
          abs(cropped.shape[-1] - (wav.shape[-1] - int(0.55 * SR))) <= int(0.015 * SR),
          'cropped={} expect={}'.format(cropped.shape[-1], wav.shape[-1] - int(0.55 * SR)))

    # ── 场景 8：段间间隔只有一个参数 join_gap_ms，任何非零值都精确成立 ──
    cache3 = os.path.join(tmpdir, 'cache_tight')
    args_tight = make_args(tmpdir, cache_dir=cache3, join_gap_ms=50)
    cv7 = FakeCV()
    speech7, _ = gen._synth_by_paragraphs(
        cv7, args_tight, paras3, 'prompt', '/tmp/fake_prompt.wav')
    g7 = [d for _, d in gaps_ms(speech7, min_ms=30)]
    check('场景8 join_gap=50 → 段间 50ms±10ms',
          any(abs(d - 50) <= 10 for d in g7), 'gaps={}'.format(g7))
    tight_cache = gen._SegCache(
        cache3, gen._cache_fingerprint(args_tight, args_tight.voice, '/tmp/fake_prompt.wav'))
    rec = tight_cache.get(gen._paragraph_key(paras3[0]))
    check('场景8 段音频首尾保留 0ms（段落不带空白）',
          rec is not None and rec['kept_head_ms'] <= 1 and rec['kept_tail_ms'] <= 1,
          'kept_head={} kept_tail={}'.format(
              rec and round(rec['kept_head_ms'], 1), rec and round(rec['kept_tail_ms'], 1)))

    cache4 = os.path.join(tmpdir, 'cache_zero')
    args_zero = make_args(tmpdir, cache_dir=cache4, join_gap_ms=0)
    speech8, _ = gen._synth_by_paragraphs(
        FakeCV(), args_zero, paras3, 'prompt', '/tmp/fake_prompt.wav')
    g8 = [d for _, d in gaps_ms(speech8, min_ms=20)]
    check('场景8b join_gap=0 → 段间 0ms（直接相接）', not g8, 'gaps={}'.format(g8))

    # ── 场景 9：改 join_gap 但有效保留量不变 → 段音频仍命中，只重算时间轴 ──
    args_gap = make_args(tmpdir, cache_dir=cache_dir, join_gap_ms=600)
    cv8 = FakeCV()
    speech9, _ = gen._synth_by_paragraphs(
        cv8, args_gap, paras3, 'prompt', '/tmp/fake_prompt.wav')
    check('场景9 join_gap 400→600 仍全部命中缓存', len(cv8.calls) == 0,
          'calls={}'.format(len(cv8.calls)))
    g9 = [d for _, d in gaps_ms(speech9)]
    check('场景9 段间间隙随之变为 600ms', any(abs(d - 600) <= 10 for d in g9),
          'gaps={}'.format(g9))

    # ── 场景 10：全篇首尾不留白（段间间隔只来自 join_gap，不掺段落自带静音） ──
    cache5 = os.path.join(tmpdir, 'cache_tail')
    args_tail = make_args(tmpdir, cache_dir=cache5, join_gap_ms=400)
    speech10, _ = gen._synth_by_paragraphs(
        FakeCV(), args_tail, paras3, 'prompt', '/tmp/fake_prompt.wav')
    total_ms = speech10.shape[-1] / SR * 1000
    g10 = gaps_ms(speech10, min_ms=20)
    check('场景10 全篇开头没有空白（首帧即语音）', all(a >= 20 for a, _ in g10),
          'gaps={}'.format(g10))
    check('场景10 全篇结尾没有空白（末帧即语音）',
          all(a + d <= total_ms - 20 for a, d in g10),
          'total={:.0f}ms gaps={}'.format(total_ms, g10))

    # ── 场景 7：--seg-cache 布尔值（解析不加载模型） ──
    parser = gen._build_parser({'fake_voice': ('/tmp/fake_prompt.wav', 'prompt')})
    argv = ['--voice', 'fake_voice', '--text', 'x']
    a_off = parser.parse_args(argv + ['--seg-cache', 'false'])
    check('场景7 --seg-cache false → 关闭', a_off.seg_cache is False)
    a_on = parser.parse_args(argv + ['--seg-cache'])
    check('场景7 裸 --seg-cache → 开启', a_on.seg_cache is True)
    a_def = parser.parse_args(argv)
    check('场景7 未传 → None（交给配置/默认）', a_def.seg_cache is None)
    gen._apply_config(a_def, {})
    check('场景7 默认配置 → seg_cache=true', a_def.seg_cache is True)
    a_cfg = parser.parse_args(argv)
    gen._apply_config(a_cfg, {'seg_cache': 'false'})
    check('场景7 配置 seg_cache:"false" → 关闭', a_cfg.seg_cache is False)
    gen._apply_config(a_off, {'seg_cache': True})
    check('场景7 命令行 false 压过配置 true', a_off.seg_cache is False)
    bad, buf = False, io.StringIO()
    try:
        with contextlib.redirect_stderr(buf):
            parser.parse_args(argv + ['--seg-cache', 'maybe'])
    except SystemExit:
        bad = True
    check('场景7 非法布尔值报错退出', bad and '布尔值' in buf.getvalue(),
          buf.getvalue().strip().splitlines()[-1] if buf.getvalue().strip() else '')
    neg = False
    with contextlib.redirect_stderr(io.StringIO()):
        try:
            parser.parse_args(argv + ['--no-seg-cache'])
        except SystemExit:
            neg = True
    check('场景7 负参数 --no-seg-cache 已移除', neg)

    print('\n结果: {}'.format('全部通过' if not FAILED else '失败 {} 项: {}'.format(
        len(FAILED), FAILED)))
    return 1 if FAILED else 0


if __name__ == '__main__':
    sys.exit(main())
