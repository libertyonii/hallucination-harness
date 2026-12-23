from collections import Counter

from hallu.backends import SimulatedBackend
from hallu.evaluate import evaluate, load_questions
from hallu.metrics import is_hallucination
from hallu.selfconsistency import build_prompt

Q = load_questions()


def test_question_set_shape():
    assert len(Q) == 20 and len({q["id"] for q in Q}) == 20
    assert Counter(q["category"] for q in Q) == {"easy": 8, "obscure": 7, "false_premise": 5}
    for q in Q:
        assert (q["gold"] is None) == (q["category"] == "false_premise")


def test_simulator_is_deterministic_and_profile_driven():
    a = SimulatedBackend(Q, sim_seed=3, base_latency_s=0, per_word_s=0)
    b = SimulatedBackend(Q, sim_seed=3, base_latency_s=0, per_word_s=0)
    p = build_prompt(Q[0]["question"])
    assert a.generate(p, 1.0, 5) == b.generate(p, 1.0, 5)
    assert a.generate(p, 0.0, 0) == "Canberra"


def test_exactly_six_planted_hallucinations_in_greedy_answers():
    be = SimulatedBackend(Q, base_latency_s=0, per_word_s=0)
    wrong = [q["id"] for q in Q if is_hallucination(q, be.generate(build_prompt(q["question"]), 0.0, 0))]
    assert wrong == [11, 14, 15, 17, 19, 20]


def test_evaluate_all_garbage_backend_is_fully_caught():
    from hallu.backends import Backend

    class Garbage(Backend):
        def generate(self, prompt, temperature=0.0, seed=None, max_tokens=64):
            return f"zzz{seed}"

    out = evaluate(Garbage(), Q, n=5, tau=0.6)["summary"]["confusion"]
    assert (out["tp"], out["fp"], out["fn"]) == (20, 0, 0) and out["precision"] == 1.0
