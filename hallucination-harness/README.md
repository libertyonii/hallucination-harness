# Hallucination-detection harness (self-consistency sampling)

Runs a self-consistency check on 20 Q&A items with known answers, reports precision/recall of "hallucination caught", and benchmarks latency overhead. See REPORT.md for background and the decision guide.

**Important:** the default `sim` backend is a simulator with hand-written answer profiles (`hallu/data/sim_profiles.json`). Its results show the harness works; they are not evidence about any real model. The Anthropic and OpenAI-compatible adapters were only tested against a local fake server in `tests/`.

## Run
    pip install requests pytest
    python -m pytest -q
    python -m hallu.run eval --backend sim --samples 5 --tau 0.6
    python -m hallu.run montecarlo --seeds 200 --samples 5 --tau 0.6
    python -m hallu.run bench --backend sim --samples 5 --reps 3
    # live
    export ANTHROPIC_API_KEY=...
    python -m hallu.run eval --backend anthropic --model <model-id> --out results/live.json
    python -m hallu.run eval --backend openai --model <name> --base-url http://localhost:8000/v1

## Layout
- `hallu/selfconsistency.py` the technique; `metrics.py` precision/recall/Wilson CI/AUROC; `evaluate.py`, `bench.py`, `run.py` CLI
- `hallu/backends.py` sim, Anthropic, OpenAI-compatible; `textnorm.py` answer matching and abstention detection (rule-based)
- `hallu/data/questions.json` the 20 questions; `tests/` 30 tests; `results/` saved simulated runs

## Real model on your own machine (Ollama, no API key or quota)
    ollama pull llama3.1:8b
    pip install requests
    python live_eval.py
Writes `results/live_llama3.1-8b.json` (every answer and sample) and a `.txt` summary with a results-table row. `--model llama3.2:3b` for low-RAM machines. First real run: December 22, 2026 (see REPORT.md section 3.3).

## Latency vs N
    python -m hallu.sweep --ns 3 5 7 --reps 2                      # simulated; writes results/latency_vs_n.{json,png}
    python -m hallu.sweep --backend openai --model <name> --base-url <url> --label "live latency"

## Free-tier / rate-limited providers (e.g. Groq)
    python -m hallu.run eval --backend openai --model <name> --base-url https://api.groq.com/openai/v1 --samples 5 --tau 0.6 --rpm 8 --out results/live_eval.json
- `--rpm N` spaces requests (one full eval is about 120 calls; check your daily request cap).
- `--limit 2` runs only the first 2 questions (cheap smoke test).
- Reasoning models: add `--max-tokens 512 --extra '{"reasoning_effort": "low"}'` (PowerShell 5.1: escape the quotes as `\"`).
- Set `OPENAI_API_KEY` in your shell; never commit it.
