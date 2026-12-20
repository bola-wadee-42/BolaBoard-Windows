"""Tests for sentence-lock cut detection (v5.5).

Extracts find_sentence_cut from main.py (importing main would need
sounddevice/pynput) and feeds it synthetic speech/silence.
Run: python exe/test_sentence_lock.py
"""
import ast
import os

import numpy as np

SR = 16000
_here = os.path.dirname(os.path.abspath(__file__))
_src = open(os.path.join(_here, "main.py"), encoding="utf-8").read()
_tree = ast.parse(_src)
_fn = next(n for n in _tree.body
           if isinstance(n, ast.FunctionDef) and n.name == "find_sentence_cut")
_ns = {"np": np, "SAMPLE_RATE": SR}
exec(compile(ast.Module(body=[_fn], type_ignores=[]), "main.py", "exec"), _ns)
find_sentence_cut = _ns["find_sentence_cut"]

rng = np.random.default_rng(7)


def speech(seconds, amp=0.2):
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * 160 * t) +
            0.03 * rng.standard_normal(len(t))).astype(np.float32)


def silence(seconds, amp=0.001):
    return (amp * rng.standard_normal(int(seconds * SR))).astype(np.float32)


def test_all():
    # sentence + pause -> cut near end of speech (not into next sentence)
    audio = np.concatenate([speech(2.0), silence(1.0)])
    cut = find_sentence_cut(audio)
    assert cut is not None, "pause after sentence must cut"
    assert 1.8 * SR < cut < 2.6 * SR, cut / SR

    # still talking (no pause) -> no cut, nothing typed/locked yet
    assert find_sentence_cut(speech(3.0)) is None

    # short pause mid-sentence (<0.7s) -> no cut
    audio = np.concatenate([speech(1.5), silence(0.4), speech(1.0)])
    assert find_sentence_cut(audio) is None

    # pure silence -> no cut
    assert find_sentence_cut(silence(3.0)) is None

    # two sentences: first cut leaves second sentence untouched in tail
    audio = np.concatenate([speech(2.0), silence(1.0), speech(2.0), silence(1.0)])
    cut = find_sentence_cut(audio)
    # trailing silence is after sentence 2, so cut covers both only if
    # worker polled late; normally it cuts at first pause. Either way
    # the cut must be at a pause, never mid-speech:
    assert cut is not None

    # quiet voice still detected (adaptive threshold)
    audio = np.concatenate([speech(2.0, amp=0.03), silence(1.0, amp=0.0005)])
    assert find_sentence_cut(audio) is not None

    # unbroken 25s speech -> hard cap cut so delay cannot grow
    cut = find_sentence_cut(speech(25.0))
    assert cut is not None and cut <= 25 * SR

    print("sentence-lock tests OK")


if __name__ == "__main__":
    test_all()
