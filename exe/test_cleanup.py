"""Tests for filler cleanup + corrections + audio prep.
Run: python exe/test_cleanup.py (or pytest)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cleanup import apply_corrections, clean_fillers, preprocess_audio


def check(src, expected):
    got = clean_fillers(src)
    assert got == expected, "clean_fillers(%r) = %r, expected %r" % (src, got, expected)


def test_all():
    # Bola's own case: long أأأ hesitation inside a sentence
    check("البروفايل لكل برنامج دي مش عايزها، أأأ أأ أ أ أ أ أ أ الباقيين ماشي",
          "البروفايل لكل برنامج دي مش عايزها، الباقيين ماشي")
    check("أأأ أنا عايز أروح بكرة", "أنا عايز أروح بكرة")
    check("آآآ ماشي تمام", "ماشي تمام")
    check("إممم خليني أفكر", "خليني أفكر")
    check("امممم طيب", "طيب")
    check("هممم مش عارف", "مش عارف")
    # v5.3 stronger: leading آه hesitation dropped (Bola: said آه, got لا)
    check("آه أنا عايز أكتب الكلام ده", "أنا عايز أكتب الكلام ده")
    check("أه أه ماشي نبدأ", "ماشي نبدأ")
    check("إيه إيه استنى شوية", "استنى شوية")
    check("يعني يعني هو كده", "يعني هو كده")
    check("أنا، آه، عايز أروح", "أنا، عايز أروح")
    # لا لا collapses to one لا
    check("لا لا مش عايز", "لا مش عايز")
    # stutter repetitions
    check("أنا أنا عايز أكتب", "أنا عايز أكتب")
    check("عايز عايز أروح", "عايز أروح")
    check("أنا عايز أنا عايز أروح دلوقتي", "أنا عايز أروح دلوقتي")
    # meaning preserved
    check("آه", "آه")                    # lone answer stays
    check("لا", "لا")                    # lone answer stays
    check("لا مش عايز أروح", "لا مش عايز أروح")
    check("إيه ده؟", "إيه ده؟")
    check("الكلام ده حلو جدا جدا", "الكلام ده حلو جدا جدا")
    check("يعني أنا مش فاهم", "يعني أنا مش فاهم")
    check("أنا رايح الشغل بكرة الصبح", "أنا رايح الشغل بكرة الصبح")
    check("تمام تمام ماشي", "تمام تمام ماشي")
    check("", "")
    check("أأأ", "")
    # spoken self-correction: keep only the corrected part
    check("هنروح بكرة لا استنى قصدي بعده", "بعده")
    check("قصدي أقول إن الشغل خلص", "أقول إن الشغل خلص")
    check("أنا قصدي واضح من الأول", "أنا قصدي واضح من الأول")

    # personal corrections: phrase-level, longest first, no partial words
    corr = {"منظومه التمام": "منظومة التمام", "بولا بورد": "BolaBoard",
            "تمام": "تمام"}
    assert apply_corrections("فتحت منظومه التمام وبولا بورد",
                             corr) == "فتحت منظومة التمام وBolaBoard"
    assert apply_corrections("كلام عادي", corr) == "كلام عادي"
    assert apply_corrections("كلام", {}) == "كلام"
    assert apply_corrections("", corr) == ""

    # audio prep: quiet signal boosted, loud untouched-ish, no clipping
    try:
        import numpy as np
    except Exception:
        return
    t = np.arange(16000, dtype=np.float32) / 16000.0
    quiet = (0.02 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    out = preprocess_audio(quiet)
    assert out.dtype == np.float32 and len(out) == len(quiet)
    assert float(np.max(np.abs(out))) > 0.35, float(np.max(np.abs(out)))
    loud = (0.9 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    out2 = preprocess_audio(loud)
    assert float(np.max(np.abs(out2))) <= 1.0
    assert len(preprocess_audio(np.zeros(0, dtype=np.float32))) == 0


if __name__ == "__main__":
    test_all()
    print("cleanup tests OK")
