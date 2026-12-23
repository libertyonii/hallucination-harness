"""Latency overhead benchmark: baseline (1 call) vs sequential vs parallel self-consistency."""
import statistics
import time

from .selfconsistency import build_prompt, self_consistency_check


def _pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def _stats(xs):
    return {"mean_s": statistics.fmean(xs), "p50_s": _pct(xs, 0.5), "p95_s": _pct(xs, 0.95), "n": len(xs)}


def benchmark(backend, questions, n=5, reps=3, tau=0.6) -> dict:
    base, seq, par, score = [], [], [], []
    for rep in range(reps):
        for q in questions:
            t0 = time.perf_counter()
            backend.generate(build_prompt(q["question"]), 0.0, 0, 64)
            base.append(time.perf_counter() - t0)
            r_seq = self_consistency_check(backend, q["question"], n=n, tau=tau, parallel=False, run_seed=100 + rep)
            seq.append(r_seq.wall_s)
            r_par = self_consistency_check(backend, q["question"], n=n, tau=tau, parallel=True, run_seed=200 + rep)
            par.append(r_par.wall_s)
            score.append(r_par.score_s)
    b, s, p = _stats(base), _stats(seq), _stats(par)
    return {
        "samples": n, "reps": reps, "questions": len(questions), "calls_per_check": n + 1,
        "baseline": b, "sequential": s, "parallel": p,
        "overhead_x": {
            "sequential_mean": s["mean_s"] / b["mean_s"], "sequential_p95": s["p95_s"] / b["p95_s"],
            "parallel_mean": p["mean_s"] / b["mean_s"], "parallel_p95": p["p95_s"] / b["p95_s"],
        },
        "added_latency_s": {"sequential_mean": s["mean_s"] - b["mean_s"], "parallel_mean": p["mean_s"] - b["mean_s"]},
        "scoring_compute_mean_us": statistics.fmean(score) * 1e6,
    }
