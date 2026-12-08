"""Command-line evaluation runner for token-budgeted memory retrieval."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import lru_cache, partial
from itertools import islice
from pathlib import Path
from typing import Any, Iterable

from memsearch.engine import ChronoResonanceRetriever
from memsearch.eval.bm25_baseline import BM25BaselineRetriever
from memsearch.eval.datasets import category_counts, iter_longmemeval_examples, load_locomo, load_longmemeval
from memsearch.eval.metrics import (
    TOKENIZER_CHOICES,
    TokenCounter,
    any_hit_recall,
    mean_turn_recall,
    session_all_recall,
    strict_all_recall,
)
from memsearch.types import BenchmarkExample

ROOT = Path(__file__).resolve().parents[3]

REFERENCE_TARGETS = {
    "locomo": {
        "BM25": {"MH": 0.36, "Temp": 0.87, "OD": 0.48, "SH": 0.94},
        "neveremem": {"MH": 0.46, "Temp": 0.91, "OD": 0.51, "SH": 0.97},
    },
    "longmemeval_s": {
        "BM25": {"SSU": 0.97, "SSA": 1.00, "SSP": 0.47, "Multi": 0.06, "Temp": 0.15, "KU": 0.01},
        "neveremem": {"SSU": 0.95, "SSA": 0.93, "SSP": 0.73, "Multi": 0.79, "Temp": 0.86, "KU": 0.97},
    },
    "longmemeval_m": {},
}

CATEGORY_ORDER = {
    "locomo": ["MH", "Temp", "OD", "SH", "ADV"],
    "longmemeval_s": ["SSU", "SSA", "SSP", "Multi", "Temp", "KU"],
    "longmemeval_m": ["SSU", "SSA", "SSP", "Multi", "Temp", "KU"],
}

@lru_cache(maxsize=len(TOKENIZER_CHOICES))
def process_token_counter(tokenizer: str = "o200k") -> TokenCounter:
    return TokenCounter(tokenizer=tokenizer)


_RETRIEVERS: dict[tuple[str, str, float, float, int], Any] = {}


def process_retriever(engine: str, unit: str, k1: float, b: float, cache_capacity: int = 8):
    key = (engine, unit, k1, b, cache_capacity)
    if key not in _RETRIEVERS:
        if engine == "chrono":
            _RETRIEVERS[key] = ChronoResonanceRetriever(cache_capacity=cache_capacity)
        else:
            _RETRIEVERS[key] = BM25BaselineRetriever(unit=unit, k1=k1, b=b)
    return _RETRIEVERS[key]


def memory_bounded_workers(benchmark: str, requested_workers: int) -> int:
    """Return the worker count allowed for a benchmark's memory profile."""
    workers = max(1, int(requested_workers))
    if benchmark == "longmemeval_m":
        return min(2, workers)
    return workers


def eval_one(payload: tuple[BenchmarkExample, str, str, float, float, int], tokenizer: str = "o200k") -> dict[str, Any]:
    example, engine, unit, k1, b, budget = payload
    started = time.perf_counter()
    cache_capacity = 0 if example.question.benchmark == "longmemeval_m" else 8
    retriever = process_retriever(engine, unit, k1, b, cache_capacity=cache_capacity)
    result = retriever.retrieve(example.conversation, example.question, budget, process_token_counter(tokenizer))
    gold = example.question.evidence_turn_ids
    retrieved = result.retrieved_turn_ids
    gold_sessions = evidence_sessions(example)
    retrieved_sessions = list(dict.fromkeys(item.turn.session_id for item in result.retrieved))
    return {
        "question_id": example.question.id,
        "benchmark": example.question.benchmark,
        "category": example.question.category,
        "unit": result.unit,
        "strict_all_recall": strict_all_recall(gold, retrieved),
        "mean_turn_recall": mean_turn_recall(gold, retrieved),
        "any_hit_recall": any_hit_recall(gold, retrieved),
        "session_all_recall": session_all_recall(gold_sessions, retrieved_sessions),
        "gold_turn_ids": sorted(set(gold)),
        "retrieved_turn_ids": sorted(retrieved),
        "retrieved_unit_ids": list(dict.fromkeys(item.unit_id for item in result.retrieved)),
        "retrieved_session_ids": retrieved_sessions,
        "gold_session_ids": gold_sessions,
        "gold_turns": len(set(gold)),
        "retrieved_turns": len(retrieved),
        "used_tokens": result.used_tokens,
        "budget_tokens": result.budget_tokens,
        "is_abstention": example.question.is_abstention,
        "elapsed_ms": (time.perf_counter() - started) * 1000.0,
        "haystack_session_count": len(example.conversation.sessions),
        "haystack_turn_count": sum(len(s.turns) for s in example.conversation.sessions),
    }


def eval_chunk(payload: tuple[list[BenchmarkExample], str, str, float, float, int], tokenizer: str = "o200k") -> list[dict[str, Any]]:
    examples, engine, unit, k1, b, budget = payload
    return [eval_one((example, engine, unit, k1, b, budget), tokenizer) for example in examples]


def evaluate_examples(
    examples: list[BenchmarkExample],
    *,
    engine: str,
    unit: str,
    k1: float,
    b: float,
    budget: int,
    workers: int,
    tokenizer: str = "o200k",
) -> list[dict[str, Any]]:
    # Group repeated questions for the same conversation.  Besides reducing
    # serialization, this lets ChronoResonance reuse its per-conversation index
    # inside each worker process (especially important for LoCoMo).
    grouped: dict[str, list[BenchmarkExample]] = {}
    for example in examples:
        grouped.setdefault(example.conversation.id, []).append(example)
    chunks = [(rows, engine, unit, k1, b, budget) for rows in grouped.values()]
    evaluate = partial(eval_chunk, tokenizer=tokenizer)
    if workers <= 1 or len(chunks) <= 1:
        return [row for chunk in chunks for row in evaluate(chunk)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        nested = list(pool.map(evaluate, chunks))
    return [row for rows in nested for row in rows]


def evaluate_streaming_examples(
    examples: Iterable[BenchmarkExample],
    *,
    engine: str,
    unit: str,
    k1: float,
    b: float,
    budget: int,
    workers: int,
    tokenizer: str = "o200k",
) -> list[dict[str, Any]]:
    """Evaluate a one-pass example iterator with bounded in-flight haystacks.

    Unlike :func:`evaluate_examples`, this function never groups or materializes
    the input.  At most ``workers`` giant examples are submitted at a time; a new
    row is pulled from the iterator only after a previous row has finished.
    Returned metric rows are small scalars/ids and may safely be retained.
    """
    if workers <= 1:
        rows: list[dict[str, Any]] = []
        for example in examples:
            rows.append(eval_one((example, engine, unit, k1, b, budget), tokenizer))
        return rows

    iterator = iter(examples)
    pending: dict[Any, int] = {}
    rows_by_position: dict[int, dict[str, Any]] = {}
    exhausted = False
    next_position = 0

    def fill(pool: ProcessPoolExecutor) -> None:
        nonlocal exhausted, next_position
        while not exhausted and len(pending) < workers:
            try:
                example = next(iterator)
            except StopIteration:
                exhausted = True
                return
            future = pool.submit(eval_one, (example, engine, unit, k1, b, budget), tokenizer=tokenizer)
            pending[future] = next_position
            next_position += 1

    with ProcessPoolExecutor(max_workers=workers) as pool:
        fill(pool)
        while pending:
            done, _unfinished = wait(tuple(pending), return_when=FIRST_COMPLETED)
            for future in done:
                position = pending.pop(future)
                rows_by_position[position] = future.result()
            fill(pool)
    return [rows_by_position[position] for position in sorted(rows_by_position)]


def _metric_summary(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    out: dict[str, Any] = {"n": len(rows)}
    for name in ("strict_all_recall", "mean_turn_recall", "any_hit_recall", "session_all_recall"):
        valid_values = [row[name] for row in rows if row[name] is not None]
        zero_filled = [(row[name] if row[name] is not None else 0.0) for row in rows]
        out[name] = {
            "mean": (sum(valid_values) / len(valid_values)) if valid_values else None,
            "mean_zero_empty_gold": (sum(zero_filled) / len(zero_filled)) if zero_filled else None,
            "valid_n": len(valid_values),
            "empty_gold_n": len(rows) - len(valid_values),
        }
    elapsed = sorted(float(row.get("elapsed_ms", 0.0)) for row in rows)
    if elapsed:
        out["elapsed_ms"] = {
            "mean_ms": sum(elapsed) / len(elapsed),
            "p50_ms": elapsed[max(0, math.ceil(0.50 * len(elapsed)) - 1)],
            "p95_ms": elapsed[max(0, math.ceil(0.95 * len(elapsed)) - 1)],
        }
    else:
        out["elapsed_ms"] = {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    out["mean_used_tokens"] = sum(row["used_tokens"] for row in rows) / len(rows) if rows else 0.0
    out["mean_retrieved_turns"] = sum(row["retrieved_turns"] for row in rows) / len(rows) if rows else 0.0
    out["mean_gold_turns"] = sum(row["gold_turns"] for row in rows) / len(rows) if rows else 0.0
    out["abstention_n"] = sum(1 for row in rows if row["is_abstention"])
    return out


def summarize(rows: list[dict[str, Any]], benchmark: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["category"]].append(row)
    categories: dict[str, Any] = {}
    ordered = CATEGORY_ORDER[benchmark] + sorted(set(grouped) - set(CATEGORY_ORDER[benchmark]))
    for category in ordered:
        if category in grouped:
            categories[category] = _metric_summary(grouped[category])
    return {
        "benchmark": benchmark,
        "n": len(rows),
        "categories": categories,
        "overall": _metric_summary(rows),
    }


def fmt(value: float | None) -> str:
    return "  -  " if value is None else f"{value:.3f}"


def print_table(summary: dict[str, Any], unit: str, budget: int) -> None:
    benchmark = summary["benchmark"]
    print(f"\n## {benchmark} | unit={unit} | budget={budget} tokens")
    print("category   n  strict  meanR  anyhit    sess  BM25ref  neveremem  usedTok  gold/evid")
    print("--------- --  -------  -----  ------  ------  -------  ---------  -------  ----------")
    for category, row in summary["categories"].items():
        references = REFERENCE_TARGETS[benchmark] if budget in (2500, 4500) else {}
        bm25_ref = references.get("BM25", {}).get(category)
        nem_ref = references.get("neveremem", {}).get(category)
        strict = row["strict_all_recall"]["mean"]
        mean_r = row["mean_turn_recall"]["mean"]
        anyhit = row["any_hit_recall"]["mean"]
        session_all = row["session_all_recall"]["mean"]
        print(
            f"{category:<9} {row['n']:>2}  {fmt(strict):>7}  {fmt(mean_r):>5}  {fmt(anyhit):>6}  {fmt(session_all):>6}  "
            f"{fmt(bm25_ref):>7}  {fmt(nem_ref):>9}  {row['mean_used_tokens']:>7.0f}  "
            f"{row['mean_gold_turns']:>4.2f}/{row['strict_all_recall']['valid_n']}"
        )
    latency = summary["overall"]["elapsed_ms"]
    print(f"latency_ms mean={latency['mean_ms']:.1f} p50={latency['p50_ms']:.1f} p95={latency['p95_ms']:.1f}")
    print("strict/mean/anyhit/sess exclude empty-gold rows; JSON also contains mean_zero_empty_gold.")


def evidence_sessions(example: BenchmarkExample) -> list[str]:
    """Prefer native session annotations, including sessions with no labeled turn."""
    native = example.question.metadata.get("answer_session_ids")
    if native:
        return sorted(set(native))
    gold = set(example.question.evidence_turn_ids)
    return sorted({turn.session_id for turn in example.conversation.iter_turns() if turn.id in gold})


def inspect_examples(examples: list[BenchmarkExample], benchmark: str, per_category: int = 3) -> None:
    wanted = CATEGORY_ORDER[benchmark]
    print(f"\n## representative structure inspect: {benchmark}")
    for category in wanted:
        rows = [ex for ex in examples if ex.question.category == category][:per_category]
        for ex in rows:
            q = ex.question
            gold = set(q.evidence_turn_ids)
            gold_sessions = evidence_sessions(ex)
            lengths = [len(s.turns) for s in ex.conversation.sessions]
            print(
                f"{category} {q.id}: sessions={len(lengths)} turns={sum(lengths)} "
                f"gold_turns={len(gold)} gold_sessions={len(gold_sessions)} abs={q.is_abstention} "
                f"question={q.question[:90]!r}"
            )


def load_benchmark(benchmark: str, data_dir: Path, *, include_adversarial: bool = False) -> dict[str, list[BenchmarkExample]]:
    out: dict[str, list[BenchmarkExample]] = {}
    if benchmark in {"locomo", "all"}:
        out["locomo"] = load_locomo(data_dir / "locomo10.json", include_adversarial=include_adversarial)
    if benchmark in {"longmemeval", "longmemeval_s", "all"}:
        out["longmemeval_s"] = load_longmemeval(data_dir / "longmemeval_s_cleaned.json")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default="bm25", choices=["bm25", "chrono"], help="retriever implementation")
    parser.add_argument("--benchmark", default="all", choices=["all", "locomo", "longmemeval", "longmemeval_s", "longmemeval_m"])
    parser.add_argument("--budget", type=int, default=4500, choices=[2500, 4500], help="token budget (other values can be passed with --any-budget)")
    parser.add_argument("--any-budget", type=int, default=None, help="non-standard token budget")
    parser.add_argument("--unit", default="session", choices=["turn", "session"])
    parser.add_argument("--tokenizer", choices=TOKENIZER_CHOICES, default="o200k")
    parser.add_argument("--k1", type=float, default=1.5)
    parser.add_argument("--b", type=float, default=0.75)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--limit", type=int, default=None, help="debug-only limit per benchmark")
    parser.add_argument("--include-adversarial", action="store_true", help="include LoCoMo category 5")
    parser.add_argument("--inspect", action="store_true", help="print representative structural examples")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)
    if args.any_budget is not None and args.any_budget <= 0:
        parser.error("--any-budget must be a positive token count")

    budget = args.any_budget if args.any_budget is not None else args.budget
    started = time.time()
    if args.benchmark == "longmemeval_m":
        datasets: dict[str, Any] = {"longmemeval_m": None}
    else:
        datasets = load_benchmark(args.benchmark, args.data_dir, include_adversarial=args.include_adversarial)
        if args.limit is not None:
            datasets = {name: rows[: args.limit] for name, rows in datasets.items()}

    workers = memory_bounded_workers(args.benchmark, args.workers)
    token_counter = process_token_counter(args.tokenizer)
    print(f"token_counter={token_counter.backend}; workers={workers}; unit={'turn' if args.engine == 'chrono' else args.unit}; k1={args.k1}; b={args.b}; budget={budget}")

    output: dict[str, Any] = {
        "engine": args.engine,
        "unit": "turn" if args.engine == "chrono" else args.unit,
        "k1": args.k1,
        "b": args.b,
        "budget_tokens": budget,
        "token_counter": token_counter.backend,
        "include_adversarial": args.include_adversarial,
        "reference_targets": REFERENCE_TARGETS if budget in (2500, 4500) else {},
        "benchmarks": {},
        "dataset_stats": {},
    }

    for benchmark, examples in datasets.items():
        if benchmark == "longmemeval_m":
            stream = iter_longmemeval_examples(args.data_dir / "longmemeval_m_cleaned.json")
            if args.limit is not None:
                stream = islice(stream, args.limit)
            categories: Counter[str] = Counter()
            conversation_ids: set[str] = set()
            stats = {
                "questions": 0,
                "unique_conversation_turns": 0,
                "question_haystack_turn_instances": 0,
                "empty_gold_questions": 0,
                "abstention_questions": 0,
            }

            def observed_examples():
                for example in stream:
                    categories[example.question.category] += 1
                    stats["questions"] += 1
                    turn_count = sum(len(session.turns) for session in example.conversation.sessions)
                    stats["question_haystack_turn_instances"] += turn_count
                    if example.conversation.id not in conversation_ids:
                        conversation_ids.add(example.conversation.id)
                        stats["unique_conversation_turns"] += turn_count
                    stats["empty_gold_questions"] += int(not example.question.evidence_turn_ids)
                    stats["abstention_questions"] += int(example.question.is_abstention)
                    yield example

            rows = evaluate_streaming_examples(
                observed_examples(), engine=args.engine, unit=args.unit, k1=args.k1, b=args.b,
                budget=budget, workers=workers, tokenizer=args.tokenizer,
            )
            stats["category_counts"] = dict(categories)
            stats["conversations"] = len(conversation_ids)
            output["dataset_stats"][benchmark] = stats
        else:
            unique_conversations = {ex.conversation.id: ex.conversation for ex in examples}
            output["dataset_stats"][benchmark] = {
                "questions": len(examples),
                "category_counts": dict(category_counts(examples)),
                "conversations": len(unique_conversations),
                "unique_conversation_turns": sum(sum(len(s.turns) for s in conv.sessions) for conv in unique_conversations.values()),
                "question_haystack_turn_instances": sum(sum(len(s.turns) for s in ex.conversation.sessions) for ex in examples),
                "empty_gold_questions": sum(not ex.question.evidence_turn_ids for ex in examples),
                "abstention_questions": sum(ex.question.is_abstention for ex in examples),
            }
            if args.inspect:
                inspect_examples(examples, benchmark)
            rows = evaluate_examples(examples, engine=args.engine, unit=args.unit, k1=args.k1, b=args.b, budget=budget, workers=workers, tokenizer=args.tokenizer)
        summary = summarize(rows, benchmark)
        summary["rows"] = rows
        output["benchmarks"][benchmark] = summary
        print_table(summary, "turn" if args.engine == "chrono" else args.unit, budget)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    result_path = args.results_dir / f"{args.engine}_{args.benchmark}_{'turn' if args.engine == 'chrono' else args.unit}_{budget}tok_{stamp}.json"
    # Rows are useful for audit but very large for full LongMemEval.  Keep all
    # scalar row metrics, not conversation payloads (none were present anyway).
    result_path.write_text(json.dumps(output, indent=2, sort_keys=True))
    print(f"\nsaved: {result_path}")
    print(f"elapsed_sec={time.time() - started:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
