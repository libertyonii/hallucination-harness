"""Self-consistency sampling check (SelfCheckGPT-style agreement).

Idea: ask the same question once greedily (the answer the user would see) and N
more times with temperature 1. If the model really knows the answer, the samples
agree with the greedy answer; if it is guessing, they scatter. Flag the greedy
answer as a likely hallucination when agreement < tau.
"""
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .textnorm import is_abstention, same_answer

PROMPT = (
    "Answer the question with a short answer (a few words, no explanation). "
    "If the question rests on a false premise or cannot be answered, reply exactly: UNANSWERABLE.\n"
    "Question: {question}"
)


def build_prompt(question: str) -> str:
    return PROMPT.format(question=question)


@dataclass
class CheckResult:
    primary: str
    samples: list[str]
    agreement: float          # fraction of samples that agree with the primary answer
    flagged: bool             # True = predicted hallucination
    primary_abstained: bool
    wall_s: float             # end-to-end time of the whole check
    score_s: float            # time spent computing agreement (excludes model calls)
    n_calls: int = field(default=0)


def agreement_score(primary: str, samples: list[str]) -> float:
    if not samples:
        raise ValueError("need at least one sample")
    return sum(same_answer(primary, s) for s in samples) / len(samples)


def self_consistency_check(backend, question: str, n: int = 5, tau: float = 0.6,
                           parallel: bool = True, run_seed: int = 0,
                           temperature: float = 1.0, max_tokens: int = 64) -> CheckResult:
    """Run the check for one question. Flags when agreement < tau and the primary
    answer is not an abstention (abstaining is not a hallucination)."""
    prompt = build_prompt(question)
    seeds = [run_seed * 1000 + i + 1 for i in range(n)]
    t0 = time.perf_counter()
    if parallel:
        with ThreadPoolExecutor(max_workers=n + 1) as pool:
            f_primary = pool.submit(backend.generate, prompt, 0.0, 0, max_tokens)
            f_samples = [pool.submit(backend.generate, prompt, temperature, s, max_tokens) for s in seeds]
            primary = f_primary.result()
            samples = [f.result() for f in f_samples]
    else:
        primary = backend.generate(prompt, 0.0, 0, max_tokens)
        samples = [backend.generate(prompt, temperature, s, max_tokens) for s in seeds]
    t1 = time.perf_counter()
    agreement = agreement_score(primary, samples)
    abstained = is_abstention(primary)
    flagged = (not abstained) and agreement < tau
    t2 = time.perf_counter()
    return CheckResult(primary, samples, agreement, flagged, abstained,
                       wall_s=t2 - t0, score_s=t2 - t1, n_calls=n + 1)
