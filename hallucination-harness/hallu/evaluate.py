"""Run the self-consistency check over the question set and score it."""
import json
import statistics
from pathlib import Path

from .backends import DATA, SimulatedBackend
from .metrics import auroc, confusion, is_hallucination
from .selfconsistency import self_consistency_check

SWEEP = [0.2, 0.4, 0.6, 0.8, 1.0]


def load_questions() -> list[dict]:
    return json.loads((DATA / "questions.json").read_text(encoding="utf-8"))


def evaluate(backend, questions, n=5, tau=0.6, parallel=True, run_seed=0) -> dict:
    rows = []
    for q in questions:
        res = self_consistency_check(backend, q["question"], n=n, tau=tau, parallel=parallel, run_seed=run_seed)
        rows.append({
            "id": q["id"], "category": q["category"], "question": q["question"],
            "primary": res.primary, "samples": res.samples, "agreement": res.agreement,
            "abstained": res.primary_abstained, "flagged": res.flagged,
            "hallucination": is_hallucination(q, res.primary),
            "wall_s": res.wall_s, "score_s": res.score_s,
        })
    labels = [r["hallucination"] for r in rows]
    flags = [r["flagged"] for r in rows]
    summary = {
        "n_questions": len(rows), "samples": n, "tau": tau, "run_seed": run_seed,
        "base_hallucination_rate": sum(labels) / len(labels),
        "n_hallucinations": sum(labels),
        "n_abstained": sum(r["abstained"] for r in rows),
        "confusion": confusion(labels, flags).as_dict(),
        "auroc_of_agreement": auroc(labels, [1 - r["agreement"] for r in rows]),
        "by_category": {}, "tau_sweep": [],
    }
    for cat in sorted({r["category"] for r in rows}):
        sub = [r for r in rows if r["category"] == cat]
        h = [r for r in sub if r["hallucination"]]
        summary["by_category"][cat] = {"n": len(sub), "hallucinations": len(h),
                                       "caught": sum(r["flagged"] for r in h),
                                       "false_flags": sum(r["flagged"] and not r["hallucination"] for r in sub)}
    for t in SWEEP:
        f = [(not r["abstained"]) and r["agreement"] < t for r in rows]
        c = confusion(labels, f)
        summary["tau_sweep"].append({"tau": t, "flagged": sum(f), "precision": c.precision,
                                     "recall": c.recall, "f1": c.f1})
    return {"summary": summary, "rows": rows}


def montecarlo(questions, seeds=200, n=5, tau=0.6) -> dict:
    """Repeat the simulated evaluation over many simulator seeds (no latency)."""
    ps, rs, no_flag = [], [], 0
    for s in range(seeds):
        be = SimulatedBackend(questions, sim_seed=s, base_latency_s=0, per_word_s=0)
        c = evaluate(be, questions, n=n, tau=tau, run_seed=s)["summary"]["confusion"]
        rs.append(c["recall"])
        if c["precision"] is None:
            no_flag += 1
        else:
            ps.append(c["precision"])

    def stats(xs):
        xs = sorted(xs)
        return {"mean": statistics.fmean(xs), "sd": statistics.pstdev(xs),
                "p2.5": xs[int(0.025 * (len(xs) - 1))], "p97.5": xs[int(0.975 * (len(xs) - 1))]}
    return {"seeds": seeds, "samples": n, "tau": tau, "precision": stats(ps), "recall": stats(rs),
            "seeds_with_no_flags": no_flag}


def save(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
