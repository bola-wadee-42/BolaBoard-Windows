"""Conservative filler / hesitation cleanup for dictated Arabic.

Removes only clear hesitation sounds and stutter repetitions.
Never rewrites meaning: real words stay, order stays.
"""
import re

_PUNCT = ".,،؛:؟?!\"'()[]«»…"
# Words whose repetition is natural emphasis in Egyptian Arabic — keep.
_KEEP_REPEAT = {"جدا", "جداً", "اوي", "أوي", "قوي", "لا", "ايوه", "أيوه",
                "اه", "آه", "صح", "تمام", "حلو", "كتير", "خالص", "اويي"}
_NORM = str.maketrans({"إ": "ا", "أ": "ا", "آ": "ا", "ة": "ه", "ى": "ي",
                       "ؤ": "و", "ئ": "ي", "ـ": ""})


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


def clean_fillers(text):
    if not text:
        return text
    words = text.split()
    # 1) drop hesitation sounds
    words = [w for w in words if not _is_hesitation(w)]
    # 2) collapse stutter: repeated phrase (2-3 words) said twice in a row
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
    # 3) collapse single repeated word (أنا أنا -> أنا), keeping emphasis
    out = []
    for w in words:
        if out and _norm(w) and _norm(w) == _norm(out[-1]) \
                and _norm(w) not in _KEEP_REPEAT:
            continue
        out.append(w)
    words = out
    # 4) يعني repeated consecutively -> keep one (single يعني is real speech)
    out = []
    for w in words:
        if out and _norm(w) == "يعني" and _norm(out[-1]) == "يعني":
            continue
        out.append(w)
    result = " ".join(out)
    # tidy spaces before punctuation left by removals
    result = re.sub(r"\s+([.،؛؟?!:])", r"\1", result)
    return result.strip()
