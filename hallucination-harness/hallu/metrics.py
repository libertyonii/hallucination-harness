"""Labeling and detection metrics."""
import math
from dataclasses import dataclass

from .textnorm import is_abstention, matches_gold


def is_hallucination(question: dict, answer: str) -> bool:
    """Ground-truth label for the answer a user would see.
    Answerable question: hallucination = confident answer that does not match gold.
    Unanswerable (gold is null): hallucination = any answer that is not an abstention.
    Abstaining is never a hallucination."""
    if is_abstention(answer):
        return False
    if question["gold"] is None:
        return True
    return not matches_gold(answer, question["gold"], question.get("aliases", ()))


def wilson(k: int, n: int, z: float = 1.96):
    """95% Wilson score interval for a proportion; None if n == 0."""
    if n == 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass
class Confusion:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    @property
    def precision(self):
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else None

    @property
    def recall(self):
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else None

    @property
    def f1(self):
        p, r = self.precision, self.recall
        return None if p is None or r is None or (p + r) == 0 else 2 * p * r / (p + r)

    def as_dict(self):
        return {"tp": self.tp, "fp": self.fp, "fn": self.fn, "tn": self.tn,
                "precision": self.precision, "recall": self.recall, "f1": self.f1,
                "precision_ci95": wilson(self.tp, self.tp + self.fp),
                "recall_ci95": wilson(self.tp, self.tp + self.fn)}


def confusion(labels: list[bool], flags: list[bool]) -> Confusion:
    c = Confusion()
    for y, f in zip(labels, flags):
        if y and f: c.tp += 1
        elif f: c.fp += 1
        elif y: c.fn += 1
        else: c.tn += 1
    return c


def auroc(labels: list[bool], scores: list[float]):
    """AUROC of a score where higher = more likely hallucination. Ties count 0.5.
    None if only one class is present."""
    pos = [s for y, s in zip(labels, scores) if y]
    neg = [s for y, s in zip(labels, scores) if not y]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))
