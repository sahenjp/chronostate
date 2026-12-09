# ChronoResonance

[日本語](README.ja.md)

ChronoResonance is a deterministic retrieval engine for long multi-session dialogues. Its Python retrieval core runs on CPU with Python's standard library only. It makes no internal LLM calls and does not use dense embeddings, BM25, TF-IDF cosine, RRF, MMR, or PageRank.

This repository also contains the evaluation code used for the measurements below. It downloads public benchmarks, counts tokens, and scores retrieval recall and LoCoMo reader F1.

## Benchmark results

![Retrieval recall and reader F1 at 4500 tokens](docs/assets/comparison_4500tok.png)

### Python 4,500-token strict TURN recall

TURN recall is strict all-evidence recall: every gold evidence turn must be retrieved. MEAN is mean evidence-turn recall, and SESSION is strict all-evidence session recall. The ChronoResonance columns are `qwen3-exact` and `o200k_base`. Both token counts had zero budget violations. The BM25 and neveremem columns are cited reference targets, not values re-run for these tables.

| Benchmark | Category | qwen3-exact | o200k_base | BM25 ref | neveremem ref |
|---|---:|---:|---:|---:|---:|
| LoCoMo | MH | 0.584 | 0.594 | 0.36 | 0.46 |
| LoCoMo | Temp | 0.925 | 0.925 | 0.87 | 0.91 |
| LoCoMo | OD | 0.573 | 0.573 | 0.48 | 0.51 |
| LoCoMo | SH | 0.988 | 0.988 | 0.94 | 0.97 |
| LongMemEval-S | SSU | 0.984 | 0.984 | 0.97 | 0.95 |
| LongMemEval-S | SSA | 1.000 | 1.000 | 1.00 | 0.93 |
| LongMemEval-S | SSP | 0.867 | 0.833 | 0.47 | 0.73 |
| LongMemEval-S | Multi | 0.872 | 0.880 | 0.06 | 0.79 |
| LongMemEval-S | Temp | 0.955 | 0.962 | 0.15 | 0.86 |
| LongMemEval-S | KU | 1.000 | 1.000 | 0.01 | 0.97 |

| Benchmark | Token counter | TURN | MEAN | SESSION |
|---|---|---:|---:|---:|
| LoCoMo | qwen3-exact | 0.877 | 0.921 | 0.936 |
| LoCoMo | o200k_base | 0.879 | 0.922 | 0.938 |
| LongMemEval-S | qwen3-exact | 0.944 | 0.968 | 0.962 |
| LongMemEval-S | o200k_base | 0.946 | 0.968 | 0.964 |

LoCoMo has 1,540 questions in categories 1-4. LongMemEval-S has 500 questions.

### LoCoMo reader F1

These runs cover the full 1,540-question LoCoMo set. The reader was `Qwen3-4B-Q4_K_M` with thinking enabled. Tokens were counted with `qwen3-exact`, and answers were scored with the official LoCoMo token F1 normalization.

| System | Overall F1 | MH | Temp | OD | SH | Truncations | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| ChronoResonance 2500tok | 59.59 | 45.19 | 66.24 | 27.36 | 65.55 | 0 | 0 |
| ChronoResonance 4500tok | 59.82 | 44.30 | 68.06 | 30.65 | 65.20 | 4 | 0 |
| neveremem 2500tok ref | 59.77 |  |  |  |  |  |  |
| neveremem 4500tok ref | 54.39 |  |  |  |  |  |  |
| BM25 2500tok ref | 58.39 |  |  |  |  |  |  |
| BM25 4500tok ref | 55.73 |  |  |  |  |  |  |
| Mem-T GRPO ref | 58.65 |  |  |  |  |  |  |

ChronoResonance appends resolved calendar dates inline, for example [10 May 2023], within its token budget. The neveremem, Mem-T GRPO, and published BM25 numbers are cited reference targets rather than locally executed runs.

### Python 500-token tight-budget recall

![Retrieval recall at 500 tokens](docs/assets/comparison_500tok.png)

The ChronoResonance columns are `o200k_base` and `qwen3-exact`. Both token counts had zero budget violations.

| Benchmark | Metric | o200k_base | qwen3-exact | neveremem ref |
|---|---:|---:|---:|---:|
| LoCoMo | TURN | 0.848 | 0.843 | 0.841 |
| LoCoMo | MEAN | 0.894 | 0.891 | 0.891 |
| LoCoMo | SESSION | 0.909 | 0.906 | 0.860 |
| LongMemEval-S | TURN | 0.942 | 0.933 | 0.754 |
| LongMemEval-S | MEAN | 0.964 | 0.958 | 0.829 |
| LongMemEval-S | SESSION | 0.960 | 0.956 | 0.680 |
| LongMemEval-S | SSA | 1.000 | 1.000 | 0.790 |
| LongMemEval-S | SSU | 0.984 | 0.984 | 0.970 |
| LongMemEval-S | KU | 1.000 | 0.986 | 0.890 |
| LongMemEval-S | Temp | 0.947 | 0.924 | 0.720 |
| LongMemEval-S | SSP | 0.833 | 0.833 | 0.600 |
| LongMemEval-S | Multi | 0.880 | 0.880 | 0.620 |

LongMemEval-S has 500 questions. The tight-budget LoCoMo run has 1,986 questions in categories 1-5.

### Rust bilingual JA+EN core

The `rust/` directory contains `chronostate-core`, a separate Rust implementation with its own recall profile. It depends only on `serde` and `serde_json`, supports incremental `append_turn` indexing, and returns sub-millisecond queries in the measured benchmark runs. Its budgets use Rust's built-in conservative token estimator rather than exact BPE tokenization, so the Rust tables are labeled in estimated tokens.

The Japanese and English bilingual suite has 7 questions covering relative dates and cross-language concepts. It passed 7/7, with query latency p50 0.025 ms, p95 0.046 ms, and peak RSS 6.1 MiB.

| Benchmark | Budget | Questions | Strict TURN | Query p50 | Peak RSS |
|---|---:|---:|---:|---:|---:|
| LoCoMo | 4,500 est. tokens | 1,540 | 83.34% | 0.209 ms | 9.6 MiB |
| LoCoMo | 500 est. tokens | 1,986 | 82.20% | 0.242 ms | 9.6 MiB |
| LongMemEval-S | 4,500 est. tokens | 500 | 93.53% | 0.347 ms | 23.4 MiB |
| LongMemEval-S | 500 est. tokens | 500 | 93.53% | 0.424 ms | 23.4 MiB |

LongMemEval-M was measured on all 500 questions. The median question had 476 sessions and about 1.61 million estimated tokens, streamed from a 2.74 GB input file. Peak RSS for the run was 74.4 MiB. The LoCoMo and LongMemEval-S peak RSS values are for complete benchmark runs covering both budgets.

| Budget | Strict TURN | Mean TURN | Strict SESSION | Query p50 | Query p95 |
|---|---:|---:|---:|---:|---:|
| 4,500 est. tokens | 82.46% | 87.96% | 82.80% | 0.710 ms | 0.834 ms |
| 500 est. tokens | 81.63% | 87.40% | 82.20% | 0.484 ms | 0.640 ms |

The Python streaming evaluator, `--benchmark longmemeval_m`, was verified on the 100-question prefix slice of the same 2.74 GB file in bounded memory. It is much slower per query than the Rust core.

## How it works

- `field.py` scores evidence with dual-timescale Shannon surprisal and Poisson saturation bit coverage. Rare terms matter more, and repeated evidence does not grow without bound.
- `wavefront.py` couples exchange pairs and diffuses activation along the one-dimensional turn order inside each session. A second pulse harvests bridge terms between the question and evidence.
- `anticipation.py` adds a small deterministic inventory of ordinary English concept triggers for associative, preference, and inference questions. The channel is gated by an explicit query cue or low direct lexical coverage.
- `cooccur.py` measures a sparse pointwise mutual-information neighbor field inside the indexed conversation only. It uses no pretrained weights or external corpus statistics, and the associative pulse is bounded relative to direct query mass.
- `temporal.py` grounds relative dates in session timestamps. `stance.py` tracks person-specific preference and state-change cues.
- `state_ledger.py` compiles deterministic causal world-state entries anchored to source turns. Cross-session supersession chains can be rendered as a token-capped `[State Updates]` context card.
- `packer.py` uses token-normalized session saturation to pack the context within the measured budget. At tight budgets, `micro_extract.py` cuts verbatim excerpts instead of filling the budget with whole turns.
- The evaluation harness includes a streaming LongMemEval-M reader that decodes one top-level JSON value at a time in bounded chunks. The runner caps worker count for that benchmark to bound memory use.
- The Rust core is a separate bilingual implementation. It incrementally indexes appended turns, resolves English and Japanese relative dates, compiles causal state updates, and enforces budgets with its conservative token estimator.

## Quickstart

```bash
git clone https://github.com/sahenjp/chronoresonance.git
cd chronoresonance
python3 -m pip install --target .deps pytest regex nltk tiktoken
python3 scripts/download_datasets.py
python3 -m pytest -q
PYTHONPATH=src python3 -m memsearch.eval.runner --engine chrono --benchmark all --budget 4500
```

The commands keep third-party packages in the gitignored `.deps/` directory. Dataset files are written to the gitignored `data/` directory. Evaluation JSON is written to the gitignored `results/` directory.

The default token counter is `o200k_base` through `tiktoken`, with a deterministic Unicode fallback when `tiktoken` is absent. For exact Qwen3 token counts, install `tokenizers` and `transformers`, place a Qwen3 `tokenizer.json` locally, and pass `--tokenizer qwen3` or set `MEMSEARCH_QWEN3_TOKENIZER` to that file.

### Rust core

After downloading the datasets, run the Rust tests and benchmark harness with:

```bash
cd rust && cargo test --release && cargo run --release --bin chronostate_bench -- ../data
```

### LoCoMo reader F1

The reader evaluation needs a separate local OpenAI-compatible server. Start that server first, then run:

```bash
PYTHONPATH=src python3 -m memsearch.eval.locomo_f1 \
  --engine chrono --budget 2500 \
  --base-url http://127.0.0.1:18432/v1 \
  --model Qwen3-4B-Q4_K_M
```

Rows are appended to a JSONL checkpoint. Re-running the same command skips completed question IDs and retries errors.

### Python API

Run Python with `PYTHONPATH=src` from the source tree, or install the project into your own environment first.

```python
from memsearch.engine import ChronoResonanceRetriever
from memsearch.eval.metrics import TokenCounter
from memsearch.types import Conversation, EvalQuestion, Session, Turn

turn = Turn("t1", "Alice", "I moved to Oslo in March 2024.", "s1", 0, "2024-03-12")
conversation = Conversation("demo", (Session("s1", (turn,), "2024-03-12", 1),))
question = EvalQuestion("q1", "Where did Alice move?", "Oslo", "demo", ("t1",), "demo")
result = ChronoResonanceRetriever().retrieve(conversation, question, 500, TokenCounter())
print(result.used_tokens)
print(result.rendered_context)
```

The Python import package name is memsearch.

## Known limits

- The Python core rules remain English-oriented, including morphological rooting, relative dates, concept triggers, and state cues. Japanese and English support lives in the separate `rust/` implementation.
- Pure lexical and structural matching cannot connect zero-overlap semantic paraphrases without shared words or bridge entities.
- The Python streaming LongMemEval-M evaluator has been verified on a 100-question prefix slice. The full 500-question LongMemEval-M measurements reported here are from the Rust core.
- Rust budgets use a conservative built-in token estimator rather than exact BPE tokenization. Rust is also a separate implementation, so its recall profile is not directly interchangeable with the Python tables.
- Reader F1 is measured on LoCoMo with `Qwen3-4B-Q4_K_M`. Other readers and benchmarks have not been scored for reader F1.

## License

MIT License. See [LICENSE](LICENSE).
