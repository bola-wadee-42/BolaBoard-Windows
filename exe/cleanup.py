"""Filler / hesitation cleanup + personal corrections for dictated Arabic.

Stronger than v5.2 (Bola asked): standalone hesitation tokens at the
start of a sentence (آه / أه / إيه إيه ...) are dropped, لا لا and
يعني يعني collapse to one. Meaning is still protected: a lone «آه» or
«لا» as the whole dictation (an answer) is kept, a single meaningful
«لا مش عايز» / «إيه ده؟» is kept, emphasis like «جدا جدا» is kept.
"""
import re

_PUNCT = ".,،؛:؟?!\"'()[]«»…"
# Repetition of these is natural emphasis in Egyptian Arabic — keep.
_KEEP_REPEAT = {"جدا", "جداً", "اوي", "أوي", "قوي", "ايوه", "أيوه",
                "صح", "تمام", "حلو", "كتير", "خالص"}
_NORM = str.maketrans({"إ": "ا", "أ": "ا", "آ": "ا", "ة": "ه", "ى": "ي",
                       "ؤ": "و", "ئ": "ي", "ـ": ""})
# Hesitation tokens when they stand alone at the start / between commas.
_LEAD_FILLER = {"اه", "أه", "آه", "اهه", "أهه"}
_REPEAT_FILLER = {"ايه", "إيه", "اه", "أه", "آه", "لا", "يعني"}


def _norm(w):
    return w.translate(_NORM).strip(_PUNCT)


def _is_hesitation(token):
    """أأأ / آآآ / اااا / إممم / اممم / هممم / uh / um / erm ..."""
    w = token.strip(_PUNCT)
    if not w:
        return False
    low = w.lower()
    if low in ("uh", "um", "umm", "erm", "eh", "ah", "hmm", "mm", "mmm"):
        return True
    # pure alef-family sounds: أ، آ، أأأ، اااا (single أ/آ standing alone too)
    if re.fullmatch(r"[اأآإ]+", w):
        return True
    # إممم / اممم / هممم / مممم
    if re.fullmatch(r"[اإأه]?م{2,}", w):
        return True
    # أههه / اههه elongated sigh-like filler (3+ ه after alef)
    if re.fullmatch(r"[اأآ]ه{3,}", w):
        return True
    return False


_SENTENCE_END = ".؟!…\n"


def _apply_self_correction(text):
    """«... لا قصدي X» replaces only the last sentence/phrase before
    the marker with X. Earlier sentences are kept verbatim. With no
    sentence punctuation, at most the last 8 words before the marker
    are dropped, so a long dictation can never be wiped by one قصدي.
    A marker at the very start («قصدي أقول...») just drops the marker.
    «أنا قصدي واضح» (no لا/استنى, not at start) never triggers."""
    # marker must be at start, or preceded by لا / استنى
    m = re.search(
        r"(?:(?<=^)|\s)(لا\s+(?:استنى\s+|استني\s+)?|استنى\s+|استني\s+)?"
        r"(?:قصدي|أقصد|اقصد)\s+(.+)$", text, re.DOTALL)
    if not m or not m.group(2).strip():
        return text
    if m.start() > 0 and not m.group(1):
        return text  # bare قصدي mid-sentence = meaningful, keep
    replacement = m.group(2).strip()
    before = text[:m.start()].rstrip()
    if not before:
        return replacement
    # keep everything up to the last sentence boundary before marker
    cut = max(before.rfind(c) for c in _SENTENCE_END)
    head = before[:cut + 1].strip() if cut >= 0 else ""
    segment = before[cut + 1:].strip()
    seg_words = segment.split()
    if len(seg_words) > 12:
        # no/short punctuation: drop only the last phrase (<=8 words)
        keep = " ".join(seg_words[:-8])
        head = (head + " " + keep).strip()
    return (head + " " + replacement).strip() if head else replacement


def clean_fillers(text):
    if not text:
        return text
    # 0) spoken self-correction (Wispr-style), SCOPED (v5.7.1): «هنروح
    #    بكرة لا استنى قصدي بعده» -> «بعده». Only explicit markers
    #    قصدي / أقصد trigger it, and it may only replace the current
    #    sentence / immediately preceding phrase — never the whole
    #    dictation. (Bug: «لا قصدي» at 80% of a 160-word dictation
    #    deleted everything before it.)
    text = _apply_self_correction(text.strip())
    words = text.split()
    if len(words) <= 1:
        # lone «آه» / «لا» is an answer, keep it; lone «أأأ» is not
        return "" if words and _is_hesitation(words[0]) else text.strip()
    # 1) drop hesitation sounds
    words = [w for w in words if not _is_hesitation(w)]
    if len(words) <= 1:
        return " ".join(words)
    # 2) drop leading hesitation tokens: «آه أنا عايز…» -> «أنا عايز…»,
    #    «إيه إيه استنى» -> «استنى». A single leading «إيه»/«لا» is
    #    meaningful («إيه ده؟», «لا مش عايز») and stays.
    while len(words) > 1:
        first = _norm(words[0])
        if first in _LEAD_FILLER:
            words.pop(0)
            continue
        if first == "ايه" and len(words) > 2 \
                and _norm(words[1]) == first:
            words.pop(0)
            words.pop(0)
            continue
        break
    # 3) drop آه-family tokens stranded between commas: «أنا، آه، عايز»
    words = [w for i, w in enumerate(words)
             if not (_norm(w) in _LEAD_FILLER and 0 < i < len(words) - 1
                     and (words[i - 1].endswith(("،", ",")) or w.endswith(("،", ","))))]
    # 4) collapse stutter: repeated phrase (2-3 words) said twice in a row
    changed = True
    while changed:
        changed = False
        for n in (3, 2):
            i = 0
            while i + 2 * n <= len(words):
                a = [_norm(x) for x in words[i:i + n]]
                b = [_norm(x) for x in words[i + n:i + 2 * n]]
                if a == b and all(a):
                    del words[i + n:i + 2 * n]
                    changed = True
                else:
                    i += 1
    # 5) collapse single repeated word (أنا أنا -> أنا, لا لا -> لا,
    #    يعني يعني -> يعني), keeping natural emphasis (جدا جدا…)
    out = []
    for w in words:
        if out and _norm(w) and _norm(w) == _norm(out[-1]) \
                and _norm(w) not in _KEEP_REPEAT:
            continue
        out.append(w)
    result = " ".join(out)
    # tidy spaces/punctuation left by removals
    result = re.sub(r"\s+([.،؛؟?!:])", r"\1", result)
    result = re.sub(r"^[،,؛:\s]+", "", result)
    return result.strip()


def apply_corrections(text, corrections):
    """Personal corrections {wrong: right} learned from Bola's edits.

    Whole-phrase replacement, longest phrase first, so «منظومه التمام»
    can map to «منظومة التمام» without touching other words.
    """
    if not text or not corrections:
        return text
    for wrong in sorted(corrections, key=len, reverse=True):
        right = corrections[wrong]
        if not wrong or wrong == right:
            continue
        # whole phrase; an attached و/ف prefix («وبولا بورد») still counts
        pattern = r"(?<![^\s،.؟!؛:\"'()«»وف])" + re.escape(wrong) + r"(?!\w)"
        text = re.sub(pattern, lambda m: right, text, flags=re.IGNORECASE)
    return text


def preprocess_audio(audio, sample_rate=16000):
    """Light mic cleanup, no extra deps: remove DC/rumble, normalize gain.

    Quiet speech gets boosted (capped) so Whisper hears the first word;
    already-loud audio is left alone. Never clips: peak target 0.95.
    """
    try:
        import numpy as np
    except Exception:
        return audio
    try:
        x = np.asarray(audio, dtype=np.float32).flatten()
        if x.size == 0:
            return x
        x = x - float(np.mean(x))  # DC offset
        # high-pass ~80 Hz via FFT: kills desk rumble / fan hum.
        # Measured: 180 s audio 1.17 s (moving average) -> ~0.1 s (FFT),
        # same job, so long dictations stop paying a second here.
        if x.size > sample_rate // 2:
            spec = np.fft.rfft(x)
            freqs = np.fft.rfftfreq(x.size, 1.0 / sample_rate)
            spec[freqs < 80.0] = 0
            y = np.fft.irfft(spec, n=x.size).astype(np.float32)
        else:
            y = x
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        if 0.001 < peak < 0.95:
            gain = min(0.95 / peak, 20.0)
            y = y * gain
        return np.clip(y, -1.0, 1.0).astype(np.float32)
    except Exception:
        return audio
