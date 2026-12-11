# ChronoResonance

[日本語](README.ja.md)

ChronoResonance is a deterministic retrieval engine for long multi-session dialogues. Its retrieval core runs on CPU with Python's standard library only. It makes no internal LLM calls and does not use dense embeddings, BM25, TF-IDF cosine, RRF, MMR, or PageRank.

This repository also contains the evaluation code used for the measurements below. It downloads public benchmarks, counts tokens, and scores retrieval recall and LoCoMo reader F1.

## Benchmark results

![Retrieval recall and reader F1 at 4500 tokens](docs/assets/comparison_4500tok.png)

### 4,500-token TURN recall

TURN recall is strict all-evidence recall: every gold evidence turn must be retrieved. The ChronoResonance columns are `qwen3-exact` and `o200k_base`. Both token counts had zero budget violations. The BM25 and neveremem columns are cited reference targets, not values re-run for this table.

| Benchmark | Category | qwen3-exact | o200k_base | BM25 ref | neveremem ref |
|---|---:|---:|---:|---:|---:|
| LoCoMo | MH | 0.534 | 0.544 | 0.36 | 0.46 |
| LoCoMo | Temp | 0.925 | 0.928 | 0.87 | 0.91 |
| LoCoMo | OD | 0.539 | 0.539 | 0.48 | 0.51 |
| LoCoMo | SH | 0.988 | 0.989 | 0.94 | 0.97 |
| LongMemEval-S | SSU | 0.984 | 0.984 | 0.97 | 0.95 |
| LongMemEval-S | SSA | 1.000 | 1.000 | 1.00 | 0.93 |
| LongMemEval-S | SSP | 0.833 | 0.833 | 0.47 | 0.73 |
| LongMemEval-S | Multi | 0.896 | 0.904 | 0.06 | 0.79 |
| LongMemEval-S | Temp | 0.947 | 0.955 | 0.15 | 0.86 |
| LongMemEval-S | KU | 1.000 | 1.000 | 0.01 | 0.97 |

LoCoMo has 1,540 questions in categories 1-4. LongMemEval-S has 500 questions.

### LoCoMo reader F1

These runs cover the full 1,540-question LoCoMo set. The reader was `Qwen3-4B-Q4_K_M` with thinking enabled. Tokens were counted with `qwen3-exact`, and answers were scored with the official LoCoMo token F1 normalization.

| System | Overall F1 | MH | Temp | OD | SH |
|---|---:|---:|---:|---:|---:|
| ChronoResonance 2500tok | 59.39 | 44.06 | 65.94 | 27.22 | 65.71 |
| ChronoResonance 4500tok | 59.12 | 42.94 | 65.98 | 29.77 | 65.27 |
| neveremem 2500tok ref | 59.77 |  |  |  |  |
| neveremem 4500tok ref | 54.39 |  |  |  |  |
| BM25 2500tok ref | 58.39 |  |  |  |  |
| BM25 4500tok ref | 55.73 |  |  |  |  |
| Mem-T GRPO ref | 58.65 |  |  |  |  |

ChronoResonance appends resolved calendar dates inline (for example, [10 May 2023]) within its token budget. The neveremem, Mem-T GRPO, and published BM25 numbers are cited reference targets rather than locally executed runs.

### 500-token tight-budget recall

![Retrieval recall at 500 tokens](docs/assets/comparison_500tok.png)

The ChronoResonance columns are `o200k_base` and `qwen3-exact`.

| Benchmark | Metric | o200k_base | qwen3-exact | neveremem ref |
|---|---:|---:|---:|---:|
| LongMemEval-S | TURN | 0.864 | 0.860 | 0.754 |
| LongMemEval-S | MEAN | 0.918 | 0.917 | 0.829 |
| LongMemEval-S | SESSION | 0.902 | 0.890 | 0.680 |
| LongMemEval-S | SSA | 1.000 | 1.000 | 0.790 |
| LongMemEval-S | SSU | 0.984 | 0.984 | 0.970 |
| LongMemEval-S | KU | 0.972 | 0.972 | 0.890 |
| LongMemEval-S | Temp | 0.886 | 0.856 | 0.720 |
| LongMemEval-S | SSP | 0.733 | 0.733 | 0.600 |
| LongMemEval-S | Multi | 0.688 | 0.704 | 0.620 |
| LoCoMo | TURN | 0.779 | 0.774 | 0.841 |
| LoCoMo | MEAN | 0.830 | 0.823 | 0.891 |
| LoCoMo | SESSION | 0.866 | 0.858 | 0.860 |

LongMemEval-S has 500 questions. The tight-budget LoCoMo run has 1,986 questions in categories 1-5.

## How it works

- `field.py` scores evidence with dual-timescale Shannon surprisal and Poisson saturation bit coverage. Rare terms matter more, and repeated evidence does not grow without bound.
- `wavefront.py` couples exchange pairs and diffuses activation along the one-dimensional turn order inside each session. Nearby turns can support a partial lexical match.
- A two-pulse causal wavefront searches for bridge terms between the question and evidence. `temporal.py` grounds relative dates in session timestamps, and `stance.py` tracks person-specific state changes.
- `packer.py` uses token-normalized session saturation to pack the context within the measured budget. At tight budgets, `micro_extract.py` cuts verbatim excerpts instead of filling the budget with whole turns.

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

- Unicode lexical features and repeated state slots work across scripts. Relative-date and discourse rules cover English and Japanese.
- Pure lexical and structural matching cannot connect zero-overlap semantic paraphrases without shared words or bridge entities.
- The full benchmark runs cover LoCoMo and LongMemEval-S. Controlled probes cover Japanese dialogue, mixed-language engineering notes, and operational logs. LongMemEval-M remains unevaluated.

## License

MIT License. See [LICENSE](LICENSE).
