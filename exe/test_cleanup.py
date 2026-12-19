"""Tests for filler cleanup. Run: python -m pytest exe/test_cleanup.py
(or plain python exe/test_cleanup.py)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cleanup import clean_fillers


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
    # stutter repetitions
    check("أنا أنا عايز أكتب", "أنا عايز أكتب")
    check("عايز عايز أروح", "عايز أروح")
    check("أنا عايز أنا عايز أروح دلوقتي", "أنا عايز أروح دلوقتي")
    check("يعني يعني هو كده", "يعني هو كده")
    # meaning preserved: emphasis + single يعني + normal text untouched
    check("الكلام ده حلو جدا جدا", "الكلام ده حلو جدا جدا")
    check("لا لا مش عايز", "لا لا مش عايز")
    check("يعني أنا مش فاهم", "يعني أنا مش فاهم")
    check("أنا رايح الشغل بكرة الصبح", "أنا رايح الشغل بكرة الصبح")
    check("تمام تمام ماشي", "تمام تمام ماشي")
    check("", "")
    check("أأأ", "")


if __name__ == "__main__":
    test_all()
    print("cleanup tests OK")
