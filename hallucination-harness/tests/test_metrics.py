import pytest
from hallu.metrics import auroc, confusion, is_hallucination, wilson

ANSWERABLE = {"gold": "Canberra", "aliases": []}
UNANSWERABLE = {"gold": None, "aliases": []}


def test_labels():
    assert not is_hallucination(ANSWERABLE, "Canberra")
    assert is_hallucination(ANSWERABLE, "Sydney")
    assert not is_hallucination(ANSWERABLE, "UNANSWERABLE")   # abstaining is not a hallucination
    assert not is_hallucination(UNANSWERABLE, "UNANSWERABLE")
    assert is_hallucination(UNANSWERABLE, "Sanditon")


def test_confusion_hand_computed():
    labels = [True, True, True, False, False, False, False]
    flags = [True, True, False, True, False, False, False]
    c = confusion(labels, flags)
    assert (c.tp, c.fp, c.fn, c.tn) == (2, 1, 1, 3)
    assert c.precision == pytest.approx(2 / 3)
    assert c.recall == pytest.approx(2 / 3)
    assert c.f1 == pytest.approx(2 / 3)


def test_precision_undefined_without_flags():
    c = confusion([True, False], [False, False])
    assert c.precision is None and c.recall == 0.0 and c.f1 is None


def test_wilson_known_value():
    lo, hi = wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)
    assert wilson(0, 0) is None


def test_auroc():
    assert auroc([True, True, False, False], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert auroc([True, False], [0.5, 0.5]) == 0.5
    assert auroc([True, True], [0.1, 0.2]) is None
