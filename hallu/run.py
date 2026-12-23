"""CLI:  python -m hallu.run {eval,montecarlo,bench} [options]"""
import argparse
import json
import sys

from .backends import AnthropicBackend, OpenAICompatBackend, SimulatedBackend
from .bench import benchmark
from .evaluate import evaluate, load_questions, montecarlo, save


def make_backend(args, questions):
    if args.backend == "sim":
        return SimulatedBackend(questions, sim_seed=args.sim_seed, base_latency_s=args.sim_latency)
    if not args.model:
        sys.exit("--model is required for live backends")
    if args.backend == "anthropic":
        return AnthropicBackend(args.model)
    extra = json.loads(args.extra) if getattr(args, "extra", None) else None
    return OpenAICompatBackend(args.model, base_url=args.base_url, rpm=getattr(args, "rpm", None), extra=extra,
                              max_tokens=getattr(args, "max_tokens", None))


def fmt(x):
    return "n/a" if x is None else f"{x:.2f}"


def print_eval(res):
    s, c = res["summary"], res["summary"]["confusion"]
    print(f"\nSelf-consistency check: N={s['samples']} samples, tau={s['tau']}, {s['n_questions']} questions")
    print(f"  base hallucination rate (greedy answer): {s['n_hallucinations']}/{s['n_questions']}"
          f"   abstained: {s['n_abstained']}")
    print(f"  TP={c['tp']} FP={c['fp']} FN={c['fn']} TN={c['tn']}")
    print(f"  precision={fmt(c['precision'])} (95% CI {c['precision_ci95'] and tuple(round(v, 2) for v in c['precision_ci95'])})"
          f"  recall={fmt(c['recall'])} (95% CI {c['recall_ci95'] and tuple(round(v, 2) for v in c['recall_ci95'])})"
          f"  F1={fmt(c['f1'])}  AUROC={fmt(s['auroc_of_agreement'])}")
    print("  by category:", json.dumps(s["by_category"]))
    print("  tau sweep:  tau  flagged  precision  recall")
    for t in s["tau_sweep"]:
        print(f"              {t['tau']:.1f}  {t['flagged']:>5}    {fmt(t['precision']):>6}    {fmt(t['recall']):>6}")
    print("\n  id  cat            agree  flag  halluc  primary answer")
    for r in res["rows"]:
        print(f"  {r['id']:>2}  {r['category']:<13}  {r['agreement']:.1f}   {'Y' if r['flagged'] else '-'}     "
              f"{'Y' if r['hallucination'] else '-'}      {r['primary'][:48]}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hallu.run")
    ap.add_argument("command", choices=["eval", "montecarlo", "bench"])
    ap.add_argument("--backend", choices=["sim", "anthropic", "openai"], default="sim")
    ap.add_argument("--model", help="model id for live backends")
    ap.add_argument("--base-url", help="OpenAI-compatible base URL (vLLM, Ollama, ...)")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--tau", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=7, help="run seed (sample ids)")
    ap.add_argument("--sim-seed", type=int, default=7)
    ap.add_argument("--sim-latency", type=float, default=0.08, help="simulated base seconds per call")
    ap.add_argument("--seeds", type=int, default=200, help="montecarlo: number of simulator seeds")
    ap.add_argument("--reps", type=int, default=3, help="bench: repetitions over the question set")
    ap.add_argument("--rpm", type=float, help="cap requests per minute (openai backend), e.g. 8 for a 10-RPM free tier")
    ap.add_argument("--extra", help="JSON merged into each openai-backend request, e.g. '{\"reasoning_effort\": \"low\"}'")
    ap.add_argument("--max-tokens", type=int, help="openai backend: reply token cap (default 64; reasoning models need ~512)")
    ap.add_argument("--limit", type=int, help="eval: only the first N questions (quick smoke test)")
    ap.add_argument("--out", help="write JSON results to this path")
    args = ap.parse_args(argv)
    questions = load_questions()
    if getattr(args, "limit", None):
        questions = questions[: args.limit]

    if args.command == "montecarlo":
        if args.backend != "sim":
            sys.exit("montecarlo only makes sense for the simulated backend")
        res = montecarlo(questions, seeds=args.seeds, n=args.samples, tau=args.tau)
        print(json.dumps(res, indent=2))
    elif args.command == "bench":
        res = benchmark(make_backend(args, questions), questions, n=args.samples, reps=args.reps, tau=args.tau)
        print(json.dumps(res, indent=2))
    else:
        res = evaluate(make_backend(args, questions), questions, n=args.samples, tau=args.tau, run_seed=args.seed)
        print_eval(res)
    if args.out:
        save(res, args.out)
        print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
