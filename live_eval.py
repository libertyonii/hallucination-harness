"""One command for the real-model row, using a local Ollama server.

    python live_eval.py                     # llama3.1:8b
    python live_eval.py --model llama3.2:3b # smaller model for low-RAM laptops

Same 20 questions, N=5, tau=0.6 and matching rules as the simulated run.
Saves results/live_<model>.json (every answer) and results/live_<model>.txt.
"""
import argparse
import contextlib
import io
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from hallu.backends import BackendError, OpenAICompatBackend
from hallu.evaluate import evaluate, load_questions, save
from hallu.run import fmt, print_eval


def table_row(model, res):
    s, c = res["summary"], res["summary"]["confusion"]
    ci = lambda x: "n/a" if x is None else f"{x[0]:.2f}-{x[1]:.2f}"
    return (f"| {model} | N={s['samples']}, tau={s['tau']} | {s['n_hallucinations']}/{s['n_questions']} "
            f"| TP {c['tp']}, FP {c['fp']}, FN {c['fn']}, TN {c['tn']} "
            f"| {fmt(c['precision'])} ({ci(c['precision_ci95'])}) | {fmt(c['recall'])} ({ci(c['recall_ci95'])}) |")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3.1:8b")
    ap.add_argument("--base-url", default="http://localhost:11434/v1")
    ap.add_argument("--out-dir", default=str(Path(__file__).parent / "results"))
    args = ap.parse_args(argv)

    # api_key is a dummy so that a key left in OPENAI_API_KEY is never sent
    backend = OpenAICompatBackend(args.model, base_url=args.base_url, api_key="ollama", timeout=600)
    questions = load_questions()

    print(f"Loading {args.model} (the first call can take a few minutes)...", flush=True)
    try:
        backend.generate("Reply with the word ready.", 0.0, 0, 8)
    except BackendError as exc:
        sys.exit(f"Could not get an answer from {args.base_url}.\n"
                 f"Check that Ollama is running and that you ran: ollama pull {args.model}\n{exc}")

    print(f"Running {len(questions)} questions, 6 calls each...", flush=True)
    calls, ask = [0], backend.generate

    def generate_with_progress(*a):
        text = ask(*a)
        calls[0] += 1
        if calls[0] % 6 == 0:
            print(f"  question {calls[0] // 6}/{len(questions)} done", flush=True)
        return text

    backend.generate = generate_with_progress
    t0 = time.time()
    # one call at a time: easier on a laptop, and it does not change the answers being scored
    res = evaluate(backend, questions, n=5, tau=0.6, parallel=False, run_seed=7)
    res["summary"].update({"backend": "ollama (OpenAI-compatible)", "model": args.model,
                           "base_url": args.base_url, "date": datetime.now().isoformat(timespec="seconds"),
                           "total_seconds": round(time.time() - t0, 1)})

    stem = "live_" + re.sub(r"[^A-Za-z0-9._-]+", "-", args.model)
    out = Path(args.out_dir)
    save(res, out / f"{stem}.json")  # save before printing so a console error cannot lose the run
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print(f"model: {args.model}   date: {res['summary']['date']}")
        print_eval(res)
        print("\nROW:", table_row(args.model, res))
    (out / f"{stem}.txt").write_text(buf.getvalue(), encoding="utf-8")
    print(buf.getvalue().encode(sys.stdout.encoding or "utf-8", "replace").decode(sys.stdout.encoding or "utf-8"))
    print(f"Saved {out / (stem + '.json')} and {out / (stem + '.txt')}")


if __name__ == "__main__":
    main()
