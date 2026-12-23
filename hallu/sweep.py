"""Latency vs N sweep + plot.  python -m hallu.sweep [run.py backend options] --ns 3 5 7
Works with any backend; the committed plot in results/ used the SIMULATOR."""
import argparse, json
from .bench import benchmark
from .evaluate import load_questions
from .run import make_backend


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="sim"); ap.add_argument("--model"); ap.add_argument("--base-url")
    ap.add_argument("--sim-seed", type=int, default=7); ap.add_argument("--sim-latency", type=float, default=0.08)
    ap.add_argument("--rpm", type=float)
    ap.add_argument("--ns", type=int, nargs="+", default=[3, 5, 7])
    ap.add_argument("--reps", type=int, default=3); ap.add_argument("--tau", type=float, default=0.6)
    ap.add_argument("--out", default="results/latency_vs_n"); ap.add_argument("--label", default="SIMULATED latency")
    a = ap.parse_args()
    qs = load_questions()
    be = make_backend(a, qs)
    res = {n: benchmark(be, qs, n=n, reps=a.reps, tau=a.tau) for n in a.ns}
    json.dump(res, open(a.out + ".json", "w"), indent=2)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ns = a.ns
    ax.plot(ns, [res[n]["baseline"]["mean_s"] * 1e3 for n in ns], "k--", label="baseline (1 call)")
    ax.plot(ns, [res[n]["sequential"]["mean_s"] * 1e3 for n in ns], "o-", label="sequential mean")
    ax.plot(ns, [res[n]["parallel"]["mean_s"] * 1e3 for n in ns], "s-", label="parallel mean")
    ax.plot(ns, [res[n]["parallel"]["p95_s"] * 1e3 for n in ns], "s:", label="parallel p95")
    ax.set_xticks(ns); ax.set_xlabel("samples N (calls per check = N+1)"); ax.set_ylabel("latency per check (ms)")
    ax.set_title(f"Self-consistency latency vs N ({a.label})"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(a.out + ".png", dpi=150)
    for n in ns:
        r = res[n]; print(n, round(r["sequential"]["mean_s"]*1e3,1), round(r["parallel"]["mean_s"]*1e3,1), round(r["overhead_x"]["sequential_mean"],2), round(r["overhead_x"]["parallel_mean"],2))

if __name__ == "__main__":
    main()
