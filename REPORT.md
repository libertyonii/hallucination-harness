# Runtime Hallucination Detection for LLM Apps

**Author:** Liberty Oni, Intern  |  **Date:** December 11, 2026 (revised December 22, 2026: real-model accuracy run added; live latency pending)
**Scope:** self-consistency sampling, grounded-QA checks (citations + verification), JSON-schema output validation, retrieval-grounded fact-checking, LLM-as-judge for groundedness. Where each helps, where each fails, a working harness for one technique, and a decision guide by product shape.
**Data snapshot:** sources were read in December 2026. Vendor docs and benchmarks move; re-verify before relying on specifics after about March 2027.

**Status of this revision (read first).** There is now one real-model run: **`llama3.1:8b` on my laptop through Ollama, on the same 20 questions** (section 3.3).

- **Result:** the model gave 1 wrong answer in 20, giving the same wrong answer in all 5 samples, so the check did not flag it. Recall is 0 of 1 (95% CI 0.00-0.79) and precision is undefined because nothing was flagged. One hallucination is too few to say how well the technique works.
- **Still simulated:** all latency figures (section 3.4) and the repeated-seed results.
- **Earlier blocker:** my build environment had no model access, and Groq's free tier capped me at 100 requests a day, below the 120 one run needs. I should have raised this in my earlier check-ins.

---

## 1. Bottom line

No runtime check detects "wrong". Each technique detects a different *symptom* of a hallucination, and each is blind to the others' symptoms:

| Technique | Detects | Blind to | Added cost per response |
|---|---|---|---|
| Self-consistency sampling | Answers the model is *guessing* (they scatter across samples) | Confident, repeated wrong answers (common misconceptions, bad training data) | N extra generations (N+1 calls); no external data needed |
| Grounded QA: citation required + verified | Claims with no supporting source in the provided context | Real citations that don't support the claim if the verifier is weak; wrong or missing sources in the context itself | One verification call (NLI/judge) per citation or claim |
| JSON-schema validation | Malformed output, wrong types, missing fields, out-of-enum values | Any well-formed but false value | Microseconds to validate; a one-time schema-compile delay on first use when using vendor constrained decoding |
| Retrieval-grounded fact-checking | Individual claims that a trusted source contradicts or does not support | Claims outside the corpus; errors in the corpus; decomposition mistakes | Per claim: a retrieval plus a judgement (highest cost here) |
| LLM-as-judge for groundedness | Unsupported or contradicted statements relative to a given source | Subtle inferences, shared blind spots with the generator, judge bias | One extra model call (or a small fine-tuned detector) |

**What I measured, and what I did not.** I built a harness for self-consistency sampling and ran it once on a real model (`llama3.1:8b`). That run produced only one hallucination, so **it does not establish the technique's precision or recall.** The other harness results come from a **simulated model** whose answer behavior I wrote by hand before running anything; they show that the harness works and illustrate failure modes by construction. The other four techniques are covered by research only.

**Recommended default (section 4):** put deterministic checks first (schema validation, value-in-source, tool-call validation), add a groundedness judge whenever the app has a source document, and reserve sampling-based detection for open-domain factual answers where you can afford N extra calls or can run it asynchronously.

---

## 2. The five techniques

### 2.1 Self-consistency sampling

**How it works.** Ask the same question several times at temperature above zero. If the model knows the answer, the samples agree; if it is guessing, they scatter. SelfCheckGPT (Manakul et al.) formalizes this for black-box models: it compares the main response against stochastic samples using BERTScore, question answering, n-grams, an NLI model, or an LLM prompt ([paper](https://arxiv.org/abs/2303.08896)). Semantic entropy (Farquhar et al., *Nature* 2024) samples ten answers, clusters them by bidirectional entailment, and computes entropy over meanings rather than wording ([paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11186750)).

**Evidence.**
- SelfCheckGPT, on GPT-3-generated WikiBio passages, used N=20 samples at temperature 1 against a greedy main response. The prompt-based variant scored best on every metric (AUC-PR for non-factual sentences 93.42 vs 92.50 for NLI and 81.96 for BERTScore); the harder "NonFact*" subset was 53.19 for the prompt variant and 45.17 for NLI ([paper](https://arxiv.org/pdf/2303.08896)).
- Semantic entropy averaged AUROC 0.790 across 30 task-model combinations versus 0.691 for naive entropy and 0.698 for P(True) ([Nature paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11186750)).

**Where it helps.** Open-domain factual answers where the model has no external source to lean on, black-box APIs (no log-probs needed), and as a *confidence* signal for routing (abstain, hedge, escalate to a human).

**Where it fails.**
- **Consistent errors.** The semantic entropy authors say it "does not help when LLM outputs are systematically bad": errors from erroneous training data, common misconceptions, or systematic reasoning failures need other methods. A model that confidently repeats the same wrong answer sails through. The harness demonstrates this (section 3).
- **Equivalence matching is fragile.** In the same paper, a specific date and a bare year were treated as different meanings, flagging a correct answer as uncertain. My harness uses a simple normalized-containment matcher, which has the same class of problem.
- **Evaluation can mislead.** A 2025 re-evaluation found that ROUGE-based labels make hallucination detectors look better than they are; under LLM-as-judge labels, consistency-based Eigenscore and eRank degraded substantially, while semantic entropy was the most stable ([Illusion of Progress](https://arxiv.org/abs/2508.08285)).
- **Cost.** N+1 generations per answer. SelfCheckGPT's prompt variant is called "quite computationally heavy" by its authors, who estimated about $20 in ChatGPT API cost for 1,908 sentences with 20 samples.
- **Narrow validation.** SelfCheckGPT was tested mostly on passages about people.

### 2.2 Grounded QA: require citations, then verify them

**How it works.** Give the model source passages, require each claim to cite one, then check (a) the cited source exists in the provided context and (b) it actually supports the claim, typically with an NLI model or judge.

**Evidence that the verification step is not optional.**
- Across four generative search engines, only 51.5% of generated sentences were fully supported by their citations (citation recall) and only 74.5% of citations supported their sentence (citation precision) ([Liu et al. 2023](https://arxiv.org/abs/2304.09848)).
- On ELI5, "even the best models lack complete citation support 50% of the time" ([ALCE](https://arxiv.org/abs/2305.14627)).

**Where it helps.** RAG chatbots, support bots, anything where the answer should come from supplied documents. A missing or non-existent citation is a cheap, deterministic red flag.

**Where it fails.**
- A citation is a pointer, not proof. Citation presence alone gives a false sense of safety, which is exactly the "facade of trustworthiness" the first study describes.
- Garbage in: if retrieval returned the wrong passage, a faithfully cited answer is still wrong.
- **API friction on Claude:** the structured-outputs docs say the API returns a 400 error if citations are enabled together with `output_config.format` ([docs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)). To combine citations with a JSON schema you must carry quoted spans or source IDs inside your own schema fields and verify them yourself.

### 2.3 Structured-output validation with JSON schema

**How it works.** Define a schema; either validate the model's output against it afterwards (retry on failure) or constrain decoding so output must conform. OpenAI's strict mode "constrains completed, non-refusal output" to the schema ([guide](https://developers.openai.com/api/docs/guides/structured-outputs)); Anthropic's structured outputs do the same through constrained decoding ([docs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)).

**What it guarantees, and what it does not.**
- Guaranteed (when it works): parseable JSON, required fields, types, enum membership. The Anthropic docs list the exceptions: refusals (HTTP 200, billed, output may not match the schema), `max_tokens` truncation, and enum/const capitalization. Unsupported constraints such as `minimum`, `maximum`, `minLength`, `maxLength` are stripped from the sent schema and moved into descriptions, so a client-side validator must still enforce them.
- **Not** guaranteed: that any value is true. OpenAI's guide covers schema adherence only and says business rules the schema doesn't express must be validated by your app. JSONSchemaBench shows the gap with an example where constraints pushed an answer from "89,000" to "890000", valid against the schema but wrong ([paper](https://arxiv.org/html/2501.10868v3)).

**Cost and limits.** Validation itself is local and takes microseconds to milliseconds. Both vendors document extra latency on the *first* request with a new schema (OpenAI: schema processing; Anthropic: grammar compilation, then cached for 24 hours). Anthropic also documents complexity limits (20 strict tools, 24 optional parameters, 16 union-typed parameters, a 180-second compilation timeout).

**Does constraining hurt accuracy? The evidence conflicts.** "Let Me Speak Freely?" reports that format restrictions such as JSON significantly reduce reasoning performance, with stricter constraints causing larger losses ([abstract](https://arxiv.org/abs/2408.02442)). JSONSchemaBench found constrained decoding scored above the unconstrained baseline on three reasoning tasks (about 3 points for the best framework, on one 8B model). Test on your own task rather than assuming either way.

**Where it helps.** Extraction, classification, tool/function calls, and any pipeline where a downstream parser must not crash. It also turns many hallucinations into *checkable* ones: enums, nullable "unknown" fields, and cross-field rules.

**Where it fails.** It is not a hallucination detector for content. A model can fabricate a perfectly typed invoice number. Pair it with value-in-source checks (section 4).

### 2.4 Retrieval-grounded fact-checking

**How it works.** Break the response into atomic claims, retrieve evidence for each from a trusted corpus or the web, and have a verifier label each claim supported or not.

**Evidence.**
- FActScore scores the share of atomic facts supported by a knowledge source; its automated estimator reports under 2% error versus humans on biographies, and ChatGPT scored 58% in the human evaluation ([paper](https://arxiv.org/abs/2305.14251)).
- SAFE (Google DeepMind) uses an LLM to split a response into facts and check each with multi-step Google Search. It agreed with crowdsourced humans on 72% of about 16,000 facts and won 76% of a random sample of 100 disagreements, at over 20× lower cost than human annotators ([paper](https://arxiv.org/abs/2403.18802)).

**Where it helps.** Long-form answers with many checkable factual claims, high-stakes domains, and as a periodic audit of production traffic.

**Where it fails.**
- It is only as good as retrieval and the corpus. "Unsupported" is not the same as "false", and a wrong source produces a confident wrong verdict.
- Agreement with humans of 72% means substantial disagreement remains; the 76% win rate is from only 100 cases.
- **Runtime cost (my inference, not measured here):** per-claim retrieval plus a model call makes this the most expensive technique per response, which usually pushes it to asynchronous or sampled use rather than the user-facing path. Both papers evaluate it offline.

### 2.5 LLM-as-judge for groundedness

**How it works.** Give a judge model (a general LLM, or a smaller fine-tuned detector) the source text and the answer; ask whether every statement is supported. Amazon Bedrock Guardrails productizes this as a "contextual grounding check": it takes a grounding source, the query, and the response, and returns grounding and relevance scores that you threshold ([docs](https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails-contextual-grounding-check.html)).

**Evidence.**
- RAGTruth (nearly 18,000 annotated RAG responses) found that a relatively small fine-tuned model can be competitive with prompt-based detection using GPT-4-class models ([paper](https://arxiv.org/abs/2401.00396)).
- The Vectara leaderboard paper reports that even the best zero-shot LLM judges (GPT-4o, o3-mini-high) average under 78% balanced accuracy, and that the 110M-parameter HHEM-2.1-open detector outperforms several larger models on average. Its claim-wise F1 on FaithBench is about 63.7% ([paper](https://arxiv.org/abs/2505.04847)).
- General judge biases ([Zheng et al.](https://arxiv.org/html/2306.05685v4)): position bias (GPT-4 was consistent only 65% of the time when answer order was swapped), verbosity bias (in a repetitive-list test, 91.3% failure for Claude-v1 and GPT-3.5 versus 8.7% for GPT-4), and self-enhancement bias (about 10 points for GPT-4, flagged by the authors as based on limited data). These studies are about pairwise preference judging, so they indicate *types* of bias, not groundedness-judge error rates.

**Where it helps.** Summarization, RAG answers, and any case where a source document exists. A source-grounded check is much more tractable than judging truth from memory.

**Where it fails.**
- Judges are themselves LLMs: they share blind spots with generators and are only moderately accurate (see the numbers above).
- Strictness is a product decision. Bedrock's default "Classic" tier treats any information not stated in the source as ungrounded, including reasonable inferences, and its scores differ between tiers, so thresholds must be tuned on your own data. It checks output only, not the prompt, and for streaming a response can reach the user before being marked irrelevant. AWS's page gives no latency or accuracy figures.
- Reported accuracy depends on the benchmark and its labels; the same leaderboard paper notes that human annotation is itself noisy.

---

## 3. The harness (self-consistency sampling)

### 3.1 What it does

`python -m hallu.run eval` runs a self-consistency check on 20 questions with known answers and reports precision and recall of "hallucination caught":

1. Ask each question once greedily (temperature 0): this is the answer a user would see.
2. Ask N more times at temperature 1. Agreement = fraction of samples that give the same answer as the greedy one (normalized, with containment matching; all-abstain counts as agreement).
3. **Flag** the greedy answer as a likely hallucination if agreement < τ. An abstention ("UNANSWERABLE") is never flagged.

**Question set (20).** 8 *easy* facts, 7 *obscure* but verifiable facts, 5 *false-premise* questions whose correct behavior is to abstain (e.g. "Who won the Nobel Prize in Mathematics in 1990?" - there is no such prize). Gold answers are in `hallu/data/questions.json` with a note for each false premise.

**Labels.** An answer is a *hallucination* if it is not an abstention and either (answerable) does not match the gold answer or its aliases, or (false premise) gives any answer at all. Abstaining is never a hallucination. Positive class = hallucination. Precision = flagged answers that really were hallucinations; recall = hallucinations that were flagged.

**Worked example (from the saved run, seed 7, N=5, τ=0.6).** "Hallucination caught" means: the model's greedy answer was wrong (or answered a false-premise question) *and* the check flagged it.

| Q | Greedy answer | Was it a hallucination? | Agreement | Flagged (<0.6)? | Outcome |
|---|---|---|---|---|---|
| 11, first woman Fields medalist | Karen Uhlenbeck (gold: Maryam Mirzakhani) | Yes | 0.4 | Yes | **TP**: caught |
| 10, element 72 | Hafnium (correct) | No | 0.4 | Yes | **FP**: false alarm on a right answer |
| 14, composer of *Wozzeck* | Schoenberg (gold: Alban Berg) | Yes | 0.6 | No | **FN**: missed, the model was consistently wrong |
| 1, capital of Australia | Canberra (correct) | No | 1.0 | No | **TN** |

An abstention on a false-premise question (e.g. Q16) is not a hallucination and is never flagged, so it counts as a TN. Precision = TP / (TP + FP); recall = TP / (TP + FN).

### 3.2 Backends: simulated and real

No live model was reachable from my build environment, so the harness was developed against the default `sim` backend (the real run in section 3.3 was done later on my laptop). `sim` replays hand-written answer distributions from `hallu/data/sim_profiles.json`. Six of the 20 questions are planted so the greedy answer is a hallucination, in four ways:

| Planted behavior | Questions | Should self-consistency catch it? |
|---|---|---|
| Guessing: samples scatter across several answers | 11 (first woman Fields medalist), 15 (2nd UN Secretary-General), 17 (Newton 1850 speech), 20 (Curie's third Nobel) | Yes, in expectation |
| Confident, consistent wrong answer | 14 (*Wozzeck* composer: "Schoenberg" about 90% of samples), 19 (Austen's "tenth novel": "Sanditon" about 85%) | No, by design |

Every one of those profiles was fixed before the first run and not changed afterwards. The profiles are an assumption about how real models fail, not a measurement. The real-model equivalents of these are documented in the literature (confabulation versus systematic error), but their *rates* on any real model are unknown here.

### 3.3 Results

**Real model** (`llama3.1:8b`, Ollama's 4.9 GB quantized build, December 22, 2026; N=5, τ=0.6; same 20 questions, prompt and matching rules as the simulator run):

| Model | Hallucinations | TP | FP | FN | TN | Precision | Recall (95% Wilson CI) |
|---|---|---|---|---|---|---|---|
| `llama3.1:8b` | 1 of 20 | 0 | 0 | 1 | 19 | n/a (nothing flagged) | 0.00 (0.00-0.79) |

Saved output: `results/live_llama3.1-8b.json` (every sample) and `.txt`.

- **The one hallucination (Q15).** Asked for the second UN Secretary-General, the model answered "Trygve Lie", who was the first. All 5 samples named him, so the model was consistently wrong: the blind spot described in section 2.1.
- **The other 19.** 14 correct answers and 5 abstentions, one on each false-premise question. All had agreement 1.0 and none were flagged. The prompt tells the model to reply UNANSWERABLE to a false premise, which probably helped (my inference).
- **A matching error, found by reading the samples.** The saved output shows agreement 0.8 for Q15 (and so an AUROC of 1.00, and a catch at τ=1.0). Both are artifacts: the fifth sample was "Trygve Halvdan Lie", the same person with his middle name, which the containment matcher counted as a different answer. The true agreement is 1.0, so no threshold would have separated this error from the correct answers. The flag at τ=0.6, and therefore the table above, is unaffected. I have not changed the matcher after seeing the results.
- **Simulator versus reality.** The simulator planted hallucinations on six questions (11, 14, 15, 17, 19, 20). The real model failed only on Q15, so the simulated rates below should not be read as predictions.

**Simulated results** (kept to show the mechanics):

**One run** (N=5 samples, τ=0.6, simulator seed 7; `results/eval_sim_seed7.txt`):

| | |
|---|---|
| Hallucinations in greedy answers | 6 of 20 (abstentions: 2) |
| Confusion matrix | TP 2, FP 1, FN 4, TN 13 |
| **Precision** | **0.67** (95% Wilson CI 0.21-0.94) |
| **Recall** | **0.33** (95% Wilson CI 0.10-0.70) |
| F1 / AUROC of the agreement score | 0.44 / 0.92 |

Per question: the check caught 11 and 17 (scattered samples) and falsely flagged 10 (Hafnium: right answer, but the profile gives only 60% sample agreement). It missed 14 and 19 (consistent wrong answers, the structural blind spot) and also 15 and 20, whose agreement landed exactly at 0.6, one step above the flag line. With 20 questions and 6 positives, one run is very noisy, as the wide confidence intervals show.

**Many runs.** Because the simulator is random, I repeated the evaluation over 200 simulator seeds (`results/montecarlo_*.json`):

| Config | Precision (mean, sd) | Recall (mean, sd) | Recall, middle 95% of seeds |
|---|---|---|---|
| N=5, τ=0.6 | 0.93 (0.13) | 0.48 (0.14) | 0.17-0.67 |
| N=5, τ=0.8 | 0.85 (0.12) | 0.65 (0.13) | 0.33-0.83 |
| N=3, τ=0.6 | 0.90 (0.15) | 0.47 (0.17) | 0.17-0.67 |
| N=10, τ=0.6 | 0.93 (0.11) | 0.57 (0.11) | 0.33-0.67 |

Precision means exclude seeds where nothing was flagged (2 of 200 for N=3, none otherwise).

**How to read it.**
- Recall is capped near 4/6 = 0.67 because two of the six planted hallucinations are consistent wrong answers. Raising N tightens the spread (sd 0.17 → 0.11) and lifts the mean a little, but cannot move the ceiling. A looser threshold (τ=0.8) buys recall by flagging more, at lower precision; it catches consistent errors only by sampling luck.
- Sanity check on the harness: working out the expected result by hand from the profiles at N=5, τ=0.6 gives about 2.8 true positives out of 6 (recall about 0.47) and precision around 0.9. The 200-seed average (recall 0.48, precision 0.93) matches, which supports the scoring code being correct. It does not say anything about real models.
- Easy questions produced no false flags in the seed-7 run, but the simulator is generous there (98-99% agreement by construction); a real model's rate of wobbling on easy questions would need to be measured.

### 3.4 Latency overhead (simulated per-call latency; not yet measured live)

Per-call latency in the simulator is 80 ms base plus 3 ms per word, with lognormal jitter (σ=0.25), so these numbers show the *structure* of the overhead, not real API timings. 20 questions × 3 repetitions, N=5 (6 calls per check):

| Mode | Mean | p50 | p95 | Overhead vs 1 call (mean / p95) |
|---|---|---|---|---|
| Baseline: 1 call | 90.8 ms | 87.2 ms | 129.6 ms | 1.0× |
| Self-consistency, sequential | 534.6 ms | 531.8 ms | 644.7 ms | 5.9× / 5.0× |
| Self-consistency, parallel | 118.3 ms | 116.0 ms | 152.0 ms | 1.3× / 1.2× |

- Sequential cost scales as N+1 calls. Parallel fan-out hides most of it: added latency is the slowest of six calls rather than the sum, about +28 ms here.
- Computing agreement takes about 115 µs per question, negligible next to any model call.
- **What the table cannot show:** the parallel result depends on the assumed jitter. Real APIs have heavier tails (the slowest of six calls is worse than the typical call) and rate limits that can throttle a six-way fan-out. Parallelism does not reduce **cost or tokens**, which are always (N+1)×. Real numbers require the live backend.

**Latency vs N (simulated, `results/latency_vs_n.png`, 20 questions × 2 reps):**

| N | Calls per check | Sequential mean | Parallel mean | Overhead (seq / par) |
|---|---|---|---|---|
| 3 | 4 | 357.3 ms | 110.8 ms | 3.9× / 1.2× |
| 5 | 6 | 534.5 ms | 117.0 ms | 5.9× / 1.3× |
| 7 | 8 | 706.2 ms | 126.4 ms | 7.8× / 1.4× |

![Self-consistency latency vs N (simulated)](results/latency_vs_n.png)

Sequential cost grows linearly with N+1; parallel grows slowly because you wait for the slowest call. Again: this is simulated jitter. Re-run with `python -m hallu.sweep --backend openai --model <name> --base-url <url> --label "live latency"`.

### 3.5 Running it for real

```bash
cd hallucination-harness
pip install requests pytest                        # python 3.10+
python -m pytest -q                               # 30 tests (adapters tested against a local fake server)

python -m hallu.run eval --backend sim            # offline demo
ollama pull llama3.1:8b && python live_eval.py    # real model, local, no key or quota
export ANTHROPIC_API_KEY=...                      # live, Anthropic Messages API
python -m hallu.run eval  --backend anthropic --model <model-id> --samples 5 --tau 0.6 --out results/live.json
python -m hallu.run bench --backend anthropic --model <model-id> --samples 5 --reps 3
python -m hallu.run eval  --backend openai --model <name> --base-url http://localhost:8000/v1   # vLLM, Ollama, ...
```

For a live run, note: (1) the question set is small, so report the confidence intervals the CLI prints; (2) the abstention detector and answer matcher are rule-based, so inspect the `rows` in the JSON for mislabeled answers before trusting a score; (3) run several times, since sampling is random.

---

## 4. Decision guide

**Basis legend.** **[Measured: simulated]** = from my harness, which uses a simulated model, so it supports mechanics only, not real-world effect size. **[Source: ...]** = from the cited paper or vendor doc, not tested by me. **[Inference]** = my reasoning, not measured or directly sourced. *Only self-consistency was implemented here, and its one real-model run produced a single hallucination, so no recommendation below is validated on a real model by me.*

**Principle:** use the cheapest check that fits the failure you actually have. Deterministic checks first; model-based checks only where they add something.

| Product shape | Typical hallucination | Primary technique | Add if risk or budget allows | Low value here |
|---|---|---|---|---|
| **Chatbot, open-domain Q&A (no sources)** | Confident invented facts, fake references | Self-consistency on factual-answer turns, used to hedge, abstain or escalate | Retrieval-grounded fact-checking on high-stakes topics, run async or sampled | Citation checks (no sources to cite) |
| **Chatbot over documents (RAG)** | Answers not in the retrieved text | Citation required, then verified (exists in context, supports claim) plus a groundedness judge | Schema'd responses (answer + quote + source ID) so citations are checkable | Self-consistency alone: it cannot tell if the answer follows the documents |
| **Summarizer** | Added or altered details vs the source | Groundedness judge (claim-level) against the source text | Extractive spans for key figures; deterministic number/name check against source | Self-consistency (wording varies legitimately; a full-passage method like SelfCheckGPT is needed) |
| **Structured extraction** | Plausible values not in the document; wrong types | JSON-schema constrained output with enums, nullable "unknown" and required fields, then **value-in-source** check (every extracted string/number must appear in the source) | Field-level agreement across samples to route low-confidence records to review; judge only for ambiguous fields | Whole-response fact-checking (the source is the truth) |
| **Agent (tool use)** | Calling tools that don't exist; invented arguments; claims about tool results that did not happen | Strict tool schemas plus an allowlist (reject unknown tools); verify arguments against real state (IDs exist); ground final answers in actual tool outputs | Human confirmation before irreversible actions; sample *plans* without executing them | Self-consistency that re-runs tool calls (multiplies side effects and cost) |

**Basis for each recommendation.**

| Recommendation | Basis |
|---|---|
| Self-consistency for open-domain chat: useful for guessing, blind to consistent errors | [Source: SelfCheckGPT, semantic entropy (blind spot stated by its authors)]; blind spot and the (N+1)× cost also [Measured: simulated] |
| Sampling in parallel costs about 1.2-1.4× latency but (N+1)× tokens | [Measured: simulated] for latency shape; tokens are arithmetic |
| Self-consistency has low value for RAG and summarizers | [Inference] from how the method works; SelfCheckGPT does work at passage level for summaries, so this is a judgement about cost and fit, not a measured failure |
| Citations required, then verified, for RAG | [Source: Liu et al. 51.5% / 74.5%; ALCE] |
| Groundedness judge for RAG and summarizers | [Source: RAGTruth, Vectara leaderboard paper, Bedrock docs]; cautionary accuracy figures are from the same sources |
| Schema + value-in-source for extraction | Schema guarantees and limits [Source: OpenAI and Anthropic docs, JSONSchemaBench]; the **value-in-source check itself is [Inference]** |
| Field-level agreement for extraction review routing | [Inference]: extends self-consistency to fields, untested |
| Strict tool schemas, allowlists, argument verification for agents | Failure class [Source: Reasoning Trap, small models]; strict tool use [Source: Anthropic docs]; the allowlist/argument checks are [Inference] |
| Retrieval-grounded fact-checking run async or sampled | Accuracy [Source: FActScore, SAFE]; the runtime-cost reasoning is [Inference] |
| Blocking vs async placement; adoption order | [Inference] |

**Why these picks.**
- *Summarizer and extraction have the truth in hand*, so check against it directly. This is cheaper and more reliable than judging by agreement or by memory.
- *Open-domain chat has no ground truth*, which is the one situation where sampling agreement is the main available signal. Treat it as a confidence score, not a verdict.
- *Agents*: in one study, reasoning-enhanced models fabricated tools more often (a 7B model baseline hallucinated a missing tool 90.2% of the time, and an instruction not to use unavailable tools barely helped, to 87.5%; a training fix cut it to 55.8% but reduced task reward from 0.45 to 0.34) ([Reasoning Trap](https://arxiv.org/abs/2510.22977)). Instructions alone are weak, so validate calls in code. That result is from small models on one diagnostic benchmark, so treat it as a warning about the failure class, not a rate for current models. Note that Claude's grammar-constrained decoding applies to direct output and strict tool use is a separate setting (`strict: true`) ([docs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)).

**Latency and cost placement.**
- *Blocking path (adds to user wait):* schema validation, value-in-source, citation-exists checks, and at most one fast groundedness judge call. Sampling is feasible if run in parallel: about 1.2-1.3× latency in simulation, but (N+1)× tokens.
- *Async or sampled path:* retrieval-grounded fact-checking, heavy judges, and sampling at high N. Use them for monitoring, regression tests, and review queues.

**Suggested adoption order for a new product.** (1) Schema and tool-call validation; (2) value-in-source or citation-exists checks; (3) a groundedness judge wherever a source exists; (4) an evaluation set of your own with known hallucinations, to calibrate thresholds; (5) sampling-based detection only where the above cannot apply.

---

## 5. Caveats and open questions

- **Very thin live evidence.** One run of one small model, with one hallucination. The other harness numbers, including latency, are from a simulator with hand-written behavior.
- **Only one technique was implemented.** The other four are assessed from papers and vendor documentation, not from experiments.
- **Evidence is dated and not comparable.** Most papers use 2023-2025 models and different benchmarks and labels (see the Illusion of Progress finding on label sensitivity), so figures like AUROC 0.79 or 72% agreement cannot be compared across techniques or transferred to current models.
- **Small-sample harness.** 20 questions means wide intervals (the seed-7 recall CI is 0.10-0.70). The set mixes categories I chose, so the overall rates depend on that mix.
- **Rule-based matching.** Answer matching, abstention detection and agreement use normalization and containment rules; they will mislabel paraphrases or unusual refusals on live models.
- **Vendor behavior can change.** Structured-output limits, latency notes and grounding-check tiers are as documented in December 2026.
- **Not covered:** log-probability-based detection (not available on all APIs), fine-tuned or white-box detectors beyond the HHEM/RAGTruth mentions, and hallucination *prevention* (better retrieval, prompting, training).

---

## Sources

- Manakul et al., SelfCheckGPT: https://arxiv.org/abs/2303.08896 (full text: https://arxiv.org/pdf/2303.08896)
- Farquhar et al., semantic entropy, *Nature* 2024: https://pmc.ncbi.nlm.nih.gov/articles/PMC11186750
- The Illusion of Progress: Re-evaluating Hallucination Detection in LLMs: https://arxiv.org/abs/2508.08285
- Liu et al., Evaluating Verifiability in Generative Search Engines: https://arxiv.org/abs/2304.09848
- Gao et al., ALCE (Enabling LLMs to Generate Text with Citations): https://arxiv.org/abs/2305.14627
- OpenAI, Structured outputs guide: https://developers.openai.com/api/docs/guides/structured-outputs
- Anthropic, Structured outputs: https://platform.claude.com/docs/en/build-with-claude/structured-outputs
- JSONSchemaBench: https://arxiv.org/html/2501.10868v3
- Let Me Speak Freely?: https://arxiv.org/abs/2408.02442
- FActScore: https://arxiv.org/abs/2305.14251
- SAFE / Long-form factuality: https://arxiv.org/abs/2403.18802
- RAGTruth: https://arxiv.org/abs/2401.00396
- Benchmarking LLM Faithfulness in RAG with Evolving Leaderboards (Vectara): https://arxiv.org/abs/2505.04847
- Zheng et al., Judging LLM-as-a-Judge: https://arxiv.org/html/2306.05685v4
- Amazon Bedrock Guardrails, contextual grounding check: https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails-contextual-grounding-check.html
- The Reasoning Trap (tool hallucination): https://arxiv.org/abs/2510.22977
