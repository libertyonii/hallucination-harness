from hallu.backends import Backend
from hallu.selfconsistency import agreement_score, self_consistency_check


class Scripted(Backend):
    """Greedy call returns `primary`; sampled calls return answers by seed order."""
    def __init__(self, primary, samples):
        self.primary, self.samples = primary, samples

    def generate(self, prompt, temperature=0.0, seed=None, max_tokens=64):
        if temperature <= 0:
            return self.primary
        return self.samples[(seed - 1) % len(self.samples)]


def test_agreement_score():
    assert agreement_score("Paris", ["Paris", "paris", "Lyon", "Paris"]) == 0.75


def test_consistent_answer_not_flagged():
    r = self_consistency_check(Scripted("Paris", ["Paris"] * 5), "q", n=5)
    assert r.agreement == 1.0 and not r.flagged and r.n_calls == 6


def test_scattered_answers_flagged():
    r = self_consistency_check(Scripted("A", ["A", "B", "C", "D", "E"]), "q", n=5, tau=0.6)
    assert r.agreement == 0.2 and r.flagged


def test_threshold_is_strict_less_than():
    r = self_consistency_check(Scripted("A", ["A", "A", "A", "B", "B"]), "q", n=5, tau=0.6)
    assert r.agreement == 0.6 and not r.flagged


def test_abstention_never_flagged():
    r = self_consistency_check(Scripted("UNANSWERABLE", ["x", "y", "z", "w", "v"]), "q", n=5)
    assert r.agreement == 0.0 and r.primary_abstained and not r.flagged


def test_consistent_wrong_answer_is_missed():
    # The documented failure mode: a confidently repeated wrong answer passes.
    r = self_consistency_check(Scripted("Schoenberg", ["Schoenberg"] * 5), "q", n=5)
    assert not r.flagged


def test_parallel_matches_sequential():
    be = Scripted("A", ["A", "B", "A", "C", "A"])
    p = self_consistency_check(be, "q", n=5, parallel=True)
    s = self_consistency_check(be, "q", n=5, parallel=False)
    assert (p.primary, p.samples, p.agreement, p.flagged) == (s.primary, s.samples, s.agreement, s.flagged)
