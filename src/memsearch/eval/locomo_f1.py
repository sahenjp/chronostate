"""End-to-end LoCoMo reader F1 harness driven by a local ``llama-server``.

The harness retrieves a token-budgeted context with a retrieval engine, asks a
local OpenAI-compatible chat endpoint to answer the question from that context
only, and scores the answer with the official LoCoMo token F1.  Both engines
share the identical prompt, sampling parameters, tokenizer, and official F1
scorer, while each engine supplies its own budgeted context rendering.

``llama-server`` lives outside this process: the orchestrator owns GPU server
lifecycle.  This module only speaks HTTP, checkpoints every completed question
to JSONL, and resumes by skipping successfully scored question ids.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit, urlunsplit
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from os import SEEK_END
from pathlib import Path
from typing import Any, Iterable, Sequence

from memsearch.engine.chrono_resonance import ChronoResonanceRetriever
from memsearch.engine.packer import format_context
from memsearch.eval.bm25_baseline import BM25BaselineRetriever
from memsearch.eval.datasets import load_locomo
from memsearch.eval.metrics import TOKENIZER_CHOICES, TokenCounter, locomo_f1
from memsearch.types import BenchmarkExample, Conversation, RetrievalResult

ROOT = Path(__file__).resolve().parents[3]

CATEGORY_ORDER = ("MH", "Temp", "OD", "SH")

THINK_OPEN = "<" + "think" + ">"
THINK_CLOSE = "<" + "/think" + ">"

SYSTEM_PROMPT = (
    "Respond in English. Based on the provided conversation excerpts, answer the question with only a concise short phrase "
    "(typically 1 to 6 words). Use exact key words from the context when possible, in third-person phrasing rather than "
    "copying first-person quotes ('I', 'my', 'we'). Never restate the question or explain your answer. "
    "For date or time questions, always output a concrete calendar date, month, year, or duration "
    "(e.g., '7 May 2023', 'June 2023', '2022', '3 years', 'week before 23 August 2023') using any bracketed resolved date "
    "or session date header, and never leave relative words like 'yesterday', 'last week', 'this month', or 'next month' unresolved. "
    "For multi-item questions, output only the short items separated by commas. "
    "Never answer 'not mentioned', 'unknown', or 'no information'; always give your best concise short-phrase answer inferred from the excerpts."
)

# Overall LoCoMo F1 (0-100) reported for the same 1,540 questions.
REFERENCE_TARGETS: tuple[tuple[str, float], ...] = (
    ("neveremem 2500tok", 59.77),
    ("neveremem 4500tok", 54.39),
    ("BM25 2500tok", 58.39),
    ("BM25 4500tok", 55.73),
    ("Mem-T GRPO", 58.65),
)


# --------------------------------------------------------------------------
# Thinking / answer extraction
# --------------------------------------------------------------------------


def _message_text(value: Any) -> str:
    """Coerce an OpenAI ``content`` value (string or part list) to plain text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
                elif isinstance(text, dict) and isinstance(text.get("value"), str):
                    parts.append(text["value"])
        return "".join(parts)
    return str(value)


def strip_think_blocks(text: str) -> tuple[str, str]:
    """Split ``content`` into (visible answer, extracted thinking prose).

    Handles any number of `` thinking...</think>`` blocks plus a trailing block
    left unterminated by a length cut-off.
    """
    visible: list[str] = []
    thinking: list[str] = []
    rest = text
    while True:
        start = rest.find(THINK_OPEN)
        if start < 0:
            break
        end = rest.find(THINK_CLOSE, start + len(THINK_OPEN))
        if end < 0:
            thinking.append(rest[start + len(THINK_OPEN) :])
            rest = rest[:start]
            break
        thinking.append(rest[start + len(THINK_OPEN) : end])
        rest = rest[:start] + rest[end + len(THINK_CLOSE) :]
    visible.append(rest)
    answer = " ".join("".join(visible).split())
    return answer, "\n".join(part.strip() for part in thinking if part.strip())


def has_unterminated_think_block(text: str) -> bool:
    """True when a ```` block was opened and never closed."""
    return text.count(THINK_OPEN) > text.count(THINK_CLOSE)


def extract_final_answer(
    message: dict[str, Any] | None,
    finish_reason: str | None = None,
) -> tuple[str, str, bool]:
    """Return ``(answer, thinking, truncated)`` for one chat completion message.

    ``llama-server`` returns Qwen3 reasoning either in ``reasoning_content`` or
    inline as ``content``.  Thinking prose is never allowed to reach the F1
    scorer. All length cutoffs are recorded, and visible partial answers are
    scored unless the thinking block is still open.
    """
    message = message or {}
    content = _message_text(message.get("content"))
    reasoning = _message_text(message.get("reasoning_content")).strip()
    answer, inline_thinking = strip_think_blocks(content)
    thinking_parts = [part for part in (reasoning, inline_thinking) if part]
    thinking = "\n".join(thinking_parts).strip()
    truncated = finish_reason == "length"
    if truncated and has_unterminated_think_block(content):
        answer = ""
    return answer, thinking, truncated


# --------------------------------------------------------------------------
# Context formatting (identical template for every engine)
# --------------------------------------------------------------------------


def build_context(result: RetrievalResult, conversation: Conversation, engine: str) -> str:
    """Return the exact context budgeted by the selected retriever."""
    return format_context(result, conversation)


def build_user_prompt(context: str, question: str) -> str:
    return (
        "Conversation excerpts:\n"
        f"{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def build_messages(context: str, question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(context, question)},
    ]


# --------------------------------------------------------------------------
# llama-server client
# --------------------------------------------------------------------------


class ChatError(RuntimeError):
    """Raised when the chat endpoint cannot be used for one question."""


def build_chat_payload(
    messages: Sequence[dict[str, str]],
    *,
    model: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
    seed: int,
    presence_penalty: float = 0.0,
    enable_thinking: bool = True,
    include_thinking_flag: bool = True,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": list(messages),
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": min_p,
        "seed": seed,
        "stream": False,
    }
    if presence_penalty != 0.0:
        payload["presence_penalty"] = presence_penalty
    # Qwen3 chat templates enable thinking by default; the explicit flag keeps
    # the intent visible for templates that do not.
    if include_thinking_flag:
        payload["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
    return payload


def post_chat(base_url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    """POST one chat completion to an OpenAI-compatible endpoint."""
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:500]
        raise ChatError(f"HTTP {error.code}: {detail}") from error
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise ChatError(f"transport: {error}") from error
    try:
        decoded = json.loads(body)
    except ValueError as error:
        raise ChatError(f"invalid JSON response: {body[:200]!r}") from error
    if not isinstance(decoded, dict):
        raise ChatError("expected a JSON object in chat response")
    return decoded


def chat_complete(
    messages: Sequence[dict[str, str]],
    *,
    base_url: str,
    model: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
    seed: int,
    timeout: float,
    retries: int = 2,
    presence_penalty: float = 0.0,
) -> dict[str, Any]:
    """Complete one chat request, retrying transport errors and unknown fields.

    Older ``llama-server`` builds reject ``chat_template_kwargs``; on such a
    rejection the request is retried once without that field.
    """
    payload = build_chat_payload(
        messages,
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        seed=seed,
        presence_penalty=presence_penalty,
    )
    attempts: list[dict[str, Any]] = [payload]
    fallback = dict(payload)
    fallback.pop("chat_template_kwargs", None)
    attempts.append(fallback)

    last_error: ChatError | None = None
    for index, attempt in enumerate(attempts):
        for retry in range(retries + 1):
            try:
                return post_chat(base_url, attempt, timeout)
            except ChatError as error:
                last_error = error
                # A rejected request shape is not worth retrying as-is; drop the
                # optional fields and try the fallback body instead.
                if index == 0 and "HTTP 400" in str(error):
                    break
                if retry < retries:
                    time.sleep(0.5 * (retry + 1))
    raise ChatError(str(last_error) if last_error else "request failed")


# --------------------------------------------------------------------------
# Checkpointing
# --------------------------------------------------------------------------


@dataclass(slots=True)
class ReaderRow:
    """One scored question, also the JSONL checkpoint record."""

    question_id: str
    conversation_id: str
    category: str
    raw_category: int
    question: str
    gold_answer: str
    prediction: str
    thinking: str
    f1: float
    truncated: bool
    prompt_tokens: int
    completion_tokens: int
    context_tokens: int
    finish_reason: str
    latency_sec: float
    error: str | None = None
    config_fingerprint: dict[str, Any] | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ReaderRow":
        return cls(
            question_id=str(payload["question_id"]),
            conversation_id=str(payload.get("conversation_id", "")),
            category=str(payload.get("category", "")),
            raw_category=int(payload.get("raw_category", 0) or 0),
            question=str(payload.get("question", "")),
            gold_answer=str(payload.get("gold_answer", "")),
            prediction=str(payload.get("prediction", "")),
            thinking=str(payload.get("thinking", "")),
            f1=float(payload.get("f1", 0.0) or 0.0),
            truncated=bool(payload.get("truncated", False)),
            prompt_tokens=int(payload.get("prompt_tokens", 0) or 0),
            completion_tokens=int(payload.get("completion_tokens", 0) or 0),
            context_tokens=int(payload.get("context_tokens", 0) or 0),
            finish_reason=str(payload.get("finish_reason", "")),
            latency_sec=float(payload.get("latency_sec", 0.0) or 0.0),
            error=payload.get("error"),
            config_fingerprint=payload.get("config_fingerprint"),
        )


def normalize_base_url(base_url: str) -> str:
    """Normalize endpoint identity for checkpoint config fingerprints."""
    parts = urlsplit(str(base_url).strip())
    path = parts.path.rstrip("/")
    netloc = parts.netloc.rsplit("@", 1)[-1].lower()
    return urlunsplit((parts.scheme.lower(), netloc, path, parts.query, ""))


def checkpoint_fingerprint(config: dict[str, Any], token_backend: str) -> dict[str, Any]:
    prompt = build_messages("{context}", "{question}")
    return {
        **{key: config.get(key) for key in ("engine", "unit", "model", "temperature", "top_p", "top_k", "min_p", "max_tokens", "seed")},
        "budget": config["budget_tokens"],
        "prompt_sha256": hashlib.sha256(json.dumps(prompt, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest(),
        "presence_penalty": config.get("presence_penalty", 0.0),
        "base_url": normalize_base_url(config.get("base_url", "")),
        "tokenizer": token_backend,
        **({"k1": config.get("k1", 1.5), "b": config.get("b", 0.75)} if config["engine"] == "bm25" else {}),
    }


def load_checkpoint(
    path: Path,
    fingerprint: dict[str, Any] | None = None,
    *,
    ignore_config_mismatch: bool = False,
) -> dict[str, ReaderRow]:
    """Read a JSONL checkpoint, keeping the best row seen per question id.

    A successful row always beats an errored row for the same id, so a resumed
    run never replaces a scored answer with a later failure.
    """
    rows: dict[str, ReaderRow] = {}
    if not path.exists():
        return rows
    with path.open("rb") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    continue
                row = ReaderRow.from_dict(payload)
            except (ValueError, KeyError, TypeError, OverflowError):
                continue
            if fingerprint is not None and row.config_fingerprint != fingerprint and not ignore_config_mismatch:
                saved = row.config_fingerprint
                fields = ", ".join(key for key in fingerprint if not isinstance(saved, dict) or saved.get(key) != fingerprint[key])
                detail = f" ({fields})" if fields else ""
                raise ValueError(
                    f"checkpoint config mismatch at {path}:{line_number}{detail}. "
                    "Use a new --out path or pass --ignore-config-mismatch to reuse these rows."
                )
            previous = rows.get(row.question_id)
            if previous is None or previous.error is not None:
                rows[row.question_id] = row
    return rows


class CheckpointWriter:
    """Append-only JSONL checkpoint; one line per completed question."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def append(self, row: ReaderRow) -> None:
        line = (row.to_json() + "\n").encode("utf-8")
        with self._lock:
            with self.path.open("a+b") as handle:
                if handle.tell():
                    handle.seek(-1, SEEK_END)
                    if handle.read(1) != b"\n":
                        line = b"\n" + line
                handle.write(line)


# --------------------------------------------------------------------------
# Deterministic stratified sampling
# --------------------------------------------------------------------------


def _allocate(sizes: list[int], limit: int) -> list[int]:
    """Hamilton largest-remainder allocation with at least one per category."""
    total = sum(sizes)
    if limit >= total:
        return list(sizes)
    if limit < len(sizes):
        ranked = sorted(range(len(sizes)), key=lambda i: (-sizes[i], i))[:max(0, limit)]
        return [1 if i in ranked else 0 for i in range(len(sizes))]

    quotas = [limit * size / total for size in sizes]
    allocation = [min(size, max(1, int(math.floor(quota)))) for size, quota in zip(sizes, quotas)]
    while sum(allocation) > limit:
        index = max(
            (i for i, count in enumerate(allocation) if count > 1),
            key=lambda i: (allocation[i] - quotas[i], allocation[i]),
        )
        allocation[index] -= 1
    order = sorted(range(len(sizes)), key=lambda i: (-(quotas[i] - allocation[i]), i))
    while sum(allocation) < limit:
        progressed = False
        for index in order:
            if sum(allocation) >= limit:
                break
            if allocation[index] < sizes[index]:
                allocation[index] += 1
                progressed = True
        if not progressed:
            break
    return allocation


def _seeded_key(seed: int, question_id: str) -> str:
    return hashlib.sha256(f"{seed}:{question_id}".encode("utf-8")).hexdigest()


def stratified_sample(
    examples: Sequence[BenchmarkExample],
    limit: int | None,
    seed: int = 42,
) -> list[BenchmarkExample]:
    """Deterministically pick ``limit`` examples spread over LoCoMo categories.

    Each category receives a proportional share (largest remainder, minimum one
    question) and the picks within a category are ordered by a seeded hash of the
    question id, so the same ``(data, limit, seed)`` always yields the same
    pilot and different seeds rotate the pilot without unbalancing it.
    """
    indexed = list(enumerate(examples))
    if limit is None or limit >= len(indexed):
        return list(examples)

    grouped: dict[str, list[tuple[int, BenchmarkExample]]] = {}
    for position, example in indexed:
        grouped.setdefault(example.question.category, []).append((position, example))
    categories = sorted(grouped, key=lambda name: (CATEGORY_ORDER.index(name) if name in CATEGORY_ORDER else 99, name))
    sizes = [len(grouped[name]) for name in categories]
    allocation = _allocate(sizes, limit)

    picked: list[tuple[int, BenchmarkExample]] = []
    for name, count in zip(categories, allocation):
        if count <= 0:
            continue
        rows = sorted(grouped[name], key=lambda item: _seeded_key(seed, item[1].question.id))
        picked.extend(rows[:count])
    picked.sort(key=lambda item: item[0])
    return [example for _position, example in picked]


# --------------------------------------------------------------------------
# Core run loop
# --------------------------------------------------------------------------


def build_retriever(engine: str, unit: str, k1: float = 1.5, b: float = 0.75):
    if engine == "chrono":
        return ChronoResonanceRetriever()
    return BM25BaselineRetriever(unit=unit, k1=k1, b=b)


def response_usage(response: dict[str, Any]) -> tuple[int, int]:
    usage = response.get("usage")
    if usage is None:
        return 0, 0
    if not isinstance(usage, dict):
        raise ChatError("expected a JSON object for chat response usage")
    try:
        return int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
    except (TypeError, ValueError, OverflowError) as error:
        raise ChatError("invalid chat response token usage") from error


def first_choice(response: dict[str, Any]) -> tuple[dict[str, Any], str]:
    if not isinstance(response, dict):
        raise ChatError("expected a JSON object in chat response")
    choices = response.get("choices") or []
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ChatError("response contained no valid choices")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        raise ChatError("expected a JSON object for chat response message")
    return message, str(choice.get("finish_reason") or "")


def chat_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    """Select the chat client settings out of a full harness configuration."""
    return {
        key: config[key]
        for key in ("base_url", "model", "max_tokens", "temperature", "top_p", "top_k", "min_p", "presence_penalty", "seed", "timeout")
        if key in config
    }


def score_example(
    example: BenchmarkExample,
    context: str,
    *,
    config: dict[str, Any],
) -> ReaderRow:
    """Ask the reader one question and score the extraction against official F1."""
    started = time.perf_counter()
    messages = build_messages(context, example.question.question)
    try:
        response = chat_complete(messages, **chat_kwargs(config))
        message, finish_reason = first_choice(response)
        answer, thinking, truncated = extract_final_answer(message, finish_reason)
        prompt_tokens, completion_tokens = response_usage(response)
        error = None
    except ChatError as failure:
        answer, thinking, truncated = "", "", False
        prompt_tokens, completion_tokens = 0, 0
        finish_reason = ""
        error = str(failure)
    latency = time.perf_counter() - started
    raw_category = int(example.question.raw_category or 0)
    f1 = 0.0 if error is not None else locomo_f1(answer, example.question.answer, raw_category)
    return ReaderRow(
        question_id=example.question.id,
        conversation_id=example.conversation.id,
        category=example.question.category,
        raw_category=raw_category,
        question=example.question.question,
        gold_answer=example.question.answer,
        prediction=answer,
        thinking=thinking[:4000],
        f1=f1,
        truncated=truncated,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        context_tokens=0,
        finish_reason=finish_reason,
        latency_sec=latency,
        error=error,
    )


def run_evaluation(
    examples: Sequence[BenchmarkExample],
    *,
    config: dict[str, Any],
    concurrency: int,
    checkpoint: CheckpointWriter | None = None,
    token_counter: TokenCounter | None = None,
    already_done: Iterable[str] = (),
    progress: bool = True,
) -> list[ReaderRow]:
    """Retrieve, prompt, and score every example that is not already checkpointed.

    Retrieval runs sequentially in this process because the engine keeps a
    per-conversation index cache; only the HTTP round trips are parallelised, so
    both engines see the same scheduling and the cache stays race-free.
    """
    done = set(already_done)
    pending = [example for example in examples if example.question.id not in done]
    if progress:
        print(f"questions: {len(examples)} total, {len(done & {e.question.id for e in examples})} resumed, {len(pending)} to run")

    retriever = build_retriever(
        config["engine"],
        config["unit"],
        k1=float(config.get("k1", 1.5)),
        b=float(config.get("b", 0.75)),
    )
    budget = int(config["budget_tokens"])
    token_counter = token_counter if token_counter is not None else TokenCounter()
    fingerprint = checkpoint_fingerprint(config, token_counter.backend)
    prefetched: list[tuple[BenchmarkExample, str, int]] = []
    for example in pending:
        result = retriever.retrieve(example.conversation, example.question, budget, token_counter)
        context = build_context(result, example.conversation, config["engine"])
        prefetched.append((example, context, result.used_tokens))

    rows: list[ReaderRow] = []
    total = len(prefetched)
    counter_lock = threading.Lock()
    completed = [0]

    def work(item: tuple[BenchmarkExample, str, int]) -> ReaderRow:
        example, context, context_tokens = item
        row = score_example(example, context, config=config)
        row.context_tokens = context_tokens
        row.config_fingerprint = fingerprint
        if checkpoint is not None:
            checkpoint.append(row)
        if progress:
            with counter_lock:
                completed[0] += 1
                done_count = completed[0]
            if done_count % 25 == 0 or done_count == total:
                print(f"  scored {done_count}/{total}", flush=True)
        return row

    if concurrency <= 1 or len(prefetched) <= 1:
        for item in prefetched:
            rows.append(work(item))
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for row in pool.map(work, prefetched):
                rows.append(row)
    return rows


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize(
    rows: Sequence[ReaderRow],
    *,
    config: dict[str, Any],
    elapsed_sec: float,
    prompt_token_backend: str | None = None,
) -> dict[str, Any]:
    """Build the final JSON summary; F1 is reported on the 0-100 scale."""
    ordered = sorted(rows, key=lambda row: row.question_id)
    overall = _mean([row.f1 for row in ordered])
    per_category: dict[str, Any] = {}
    for category in CATEGORY_ORDER + tuple(
        sorted({row.category for row in ordered} - set(CATEGORY_ORDER))
    ):
        members = [row for row in ordered if row.category == category]
        if not members:
            continue
        mean_f1 = _mean([row.f1 for row in members]) or 0.0
        per_category[category] = {
            "n": len(members),
            "f1": 100.0 * mean_f1,
            "f1_raw": mean_f1,
        }
    observed = 100.0 * overall if overall is not None else None
    comparison = [
        {
            "label": label,
            "target_f1": target,
            "observed_f1": observed,
            "delta": (observed - target) if observed is not None else None,
        }
        for label, target in REFERENCE_TARGETS
    ]
    return {
        "engine": config["engine"],
        "unit": config["unit"],
        "budget_tokens": config["budget_tokens"],
        "model": config["model"],
        "base_url": normalize_base_url(config["base_url"]),
        "sampling": {
            "temperature": config["temperature"],
            "top_p": config["top_p"],
            "top_k": config["top_k"],
            "min_p": config["min_p"],
            "presence_penalty": config.get("presence_penalty", 0.0),
            "seed": config["seed"],
            "max_tokens": config["max_tokens"],
        },
        "n_evaluated": len(ordered),
        "overall_f1": observed,
        "overall_f1_raw": overall,
        "per_category": per_category,
        "truncation_count": sum(1 for row in ordered if row.truncated or row.finish_reason == "length"),
        "error_count": sum(1 for row in ordered if row.error is not None),
        "mean_prompt_tokens": _mean([row.prompt_tokens for row in ordered]),
        "mean_completion_tokens": _mean([row.completion_tokens for row in ordered]),
        "mean_context_tokens": _mean([row.context_tokens for row in ordered]),
        "elapsed_sec": elapsed_sec,
        "prompt_token_backend": prompt_token_backend,
        "reference_targets": {label: target for label, target in REFERENCE_TARGETS},
        "comparison": comparison,
    }


def print_report(summary: dict[str, Any]) -> None:
    overall = summary["overall_f1"]
    print(
        f"\n## LoCoMo reader F1 | engine={summary['engine']} unit={summary['unit']} "
        f"budget={summary['budget_tokens']} | n={summary['n_evaluated']}"
    )
    print(f"overall F1: {'n/a' if overall is None else f'{overall:.2f}'}")
    print("category   n      F1")
    print("---------  ----  ------")
    for category, row in summary["per_category"].items():
        print(f"{category:<9}  {row['n']:>4}  {row['f1']:>6.2f}")
    print(
        f"truncated={summary['truncation_count']} errors={summary['error_count']} "
        f"prompt_tok={summary['mean_prompt_tokens'] or 0:.0f} "
        f"completion_tok={summary['mean_completion_tokens'] or 0:.0f} "
        f"elapsed={summary['elapsed_sec']:.1f}s"
    )
    print("\ncomparison (overall F1, 0-100):")
    print("target                 target   observed    delta")
    print("--------------------  -------  ---------  -------")
    for row in summary["comparison"]:
        observed = row["observed_f1"]
        delta = row["delta"]
        print(
            f"{row['label']:<20}  {row['target_f1']:>7.2f}  "
            f"{'n/a' if observed is None else f'{observed:>9.2f}'}  "
            f"{'n/a' if delta is None else f'{delta:>+7.2f}'}"
        )


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", default="chrono", choices=["chrono", "bm25"])
    parser.add_argument("--unit", default="turn", choices=["turn", "session"], help="BM25 granularity; chrono always uses turns")
    parser.add_argument("--tokenizer", choices=TOKENIZER_CHOICES, default="o200k")
    parser.add_argument("--budget", type=int, default=2500, choices=[2500, 4500], help="token budget (other values via --any-budget)")
    parser.add_argument("--any-budget", type=int, default=None, help="non-standard token budget")
    parser.add_argument("--base-url", default="http://127.0.0.1:18432/v1")
    parser.add_argument("--model", default="Qwen3-4B-Q4_K_M")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=1600)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--presence-penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stratified-limit", type=int, default=None, help="deterministic stratified pilot size, e.g. 154; omit for all questions")
    parser.add_argument("--out", type=Path, default=None, help="checkpoint JSONL; completed question ids are skipped on resume")
    parser.add_argument("--ignore-config-mismatch", action="store_true", help="allow reuse of rows with a different or missing config fingerprint")
    parser.add_argument("--summary-out", type=Path, default=None, help="final JSON summary path")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--timeout", type=float, default=600.0, help="per-request timeout in seconds")
    parser.add_argument("--k1", type=float, default=1.5, help="BM25 k1")
    parser.add_argument("--b", type=float, default=0.75, help="BM25 b")
    args = parser.parse_args(argv)
    if args.any_budget is not None and args.any_budget <= 0:
        parser.error("--any-budget must be a positive token count")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.time()

    engine = args.engine
    unit = "turn" if engine == "chrono" else args.unit
    if engine == "chrono" and args.unit != "turn":
        print("note: chrono retrieves turns; --unit is ignored")
    budget = args.any_budget if args.any_budget is not None else args.budget

    stem = f"locomo_f1_{engine}_{unit}_{budget}tok"
    out_path = args.out or (ROOT / "results" / f"{stem}.jsonl")
    summary_path = args.summary_out or (ROOT / "results" / f"{stem}.summary.json")

    token_counter = TokenCounter(tokenizer=args.tokenizer)
    examples = load_locomo(args.data_dir / "locomo10.json")
    selected = stratified_sample(examples, args.stratified_limit, seed=args.seed)
    print(
        f"engine={engine} unit={unit} budget={budget} model={args.model} "
        f"concurrency={args.concurrency} token_counter={token_counter.backend}"
    )
    print(f"questions selected={len(selected)} (of {len(examples)}); checkpoint={out_path}")

    config = {
        "engine": engine,
        "unit": unit,
        "budget_tokens": budget,
        "base_url": args.base_url,
        "model": args.model,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
        "presence_penalty": args.presence_penalty,
        "seed": args.seed,
        "timeout": args.timeout,
        "k1": args.k1,
        "b": args.b,
    }

    fingerprint = checkpoint_fingerprint(config, token_counter.backend)
    existing = load_checkpoint(out_path, fingerprint, ignore_config_mismatch=args.ignore_config_mismatch)
    already_done = {qid for qid, row in existing.items() if row.error is None}
    if existing:
        print(f"resume: {len(already_done)} question ids already in checkpoint, {len(existing) - len(already_done)} errors eligible for retry")
    checkpoint = CheckpointWriter(out_path)
    rows = run_evaluation(
        selected,
        config=config,
        concurrency=args.concurrency,
        checkpoint=checkpoint,
        token_counter=token_counter,
        already_done=already_done,
    )

    merged = {**existing, **{row.question_id: row for row in rows}}
    wanted = {example.question.id for example in selected}
    final_rows = [row for qid, row in merged.items() if qid in wanted]
    missing = sorted(wanted - set(merged))

    summary = summarize(
        final_rows,
        config=config,
        elapsed_sec=time.time() - started,
        prompt_token_backend=token_counter.backend,
    )
    summary["n_selected"] = len(selected)
    summary["missing_question_ids"] = missing
    print_report(summary)

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(f"\nsaved checkpoint: {out_path}")
    print(f"saved summary: {summary_path}")
    if missing:
        print(f"warning: {len(missing)} selected questions were not scored")
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
