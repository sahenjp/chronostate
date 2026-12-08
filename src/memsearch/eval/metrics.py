"""Metric implementations and token accounting."""

from __future__ import annotations

import os
import string
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Iterable

import regex
from nltk.stem import PorterStemmer

_PS = PorterStemmer()
TOKENIZER_CHOICES = ("auto", "o200k", "qwen3")
_QWEN3_JSON = Path(__file__).resolve().parents[3] / "models/qwen3-tokenizer/tokenizer.json"


class TokenCounter:
    """Fast token counter with exact-tokenizer support when available.

    The default uses tiktoken ``o200k_base`` with a Unicode regex fallback.
    ``auto`` tries the local Qwen3 tokenizer first. ``qwen3`` requires it.
    """

    def __init__(self, prefer_qwen3: bool | None = None, *, tokenizer: str = "o200k"):
        if prefer_qwen3 is not None:
            tokenizer = "auto" if prefer_qwen3 else "o200k"
        if tokenizer not in TOKENIZER_CHOICES:
            raise ValueError(f"unknown tokenizer: {tokenizer!r}")
        self.backend = "regex-unicode-fallback"
        self._count = self._count_regex

        if tokenizer in {"auto", "qwen3"}:
            try:
                self._load_qwen3()
                return
            except (ImportError, OSError, ValueError) as error:
                if tokenizer == "qwen3":
                    raise ValueError(f"could not load the local Qwen3 tokenizer: {error}") from error

        try:
            import tiktoken  # type: ignore

            encoding = tiktoken.get_encoding("o200k_base")
            self._count = lambda text: len(encoding.encode(text, disallowed_special=()))
            self.backend = "tiktoken:o200k_base"
        except (ImportError, OSError, ValueError):
            pass

    def _load_qwen3(self) -> None:
        override = os.environ.get("MEMSEARCH_QWEN3_TOKENIZER")
        path = Path(override).expanduser() if override else _QWEN3_JSON
        if path.is_dir():
            path /= "tokenizer.json"
        if path.is_file():
            try:
                from tokenizers import Tokenizer
            except ImportError as error:
                raise ValueError("install tokenizers to read tokenizer.json") from error
            try:
                tokenizer = Tokenizer.from_file(str(path))
            except Exception as error:
                raise ValueError(f"invalid tokenizer JSON at {path}") from error
            self._count = lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)
            self.backend = f"qwen3-exact:sha256:{sha256(path.read_bytes()).hexdigest()}"
            return

        from transformers import AutoTokenizer  # type: ignore

        model_id = override or "Qwen/Qwen3-0.6B"
        tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        self._count = lambda text: len(tokenizer.encode(text, add_special_tokens=False))
        self.backend = f"qwen3-exact:{model_id}"

    @staticmethod
    def _count_regex(text: str) -> int:
        return len(regex.findall(r"[\p{L}\p{N}\p{M}]+|[^\p{Z}\p{C}\s]", text, flags=regex.UNICODE))

    def count(self, text: str) -> int:
        return self._count(text)

    def count_many(self, texts: Iterable[str]) -> list[int]:
        return [self.count(text) for text in texts]


def strict_all_recall(gold_turn_ids: Iterable[str], retrieved_turn_ids: Iterable[str]) -> float | None:
    """1.0 iff every gold evidence turn is retrieved; ``None`` for empty gold."""
    gold = set(gold_turn_ids)
    if not gold:
        return None
    retrieved = set(retrieved_turn_ids)
    return 1.0 if gold <= retrieved else 0.0


def session_all_recall(gold_session_ids: Iterable[str], retrieved_session_ids: Iterable[str]) -> float | None:
    """1.0 iff every gold evidence session is represented; ``None`` for empty gold."""
    return strict_all_recall(gold_session_ids, retrieved_session_ids)


def mean_turn_recall(gold_turn_ids: Iterable[str], retrieved_turn_ids: Iterable[str]) -> float | None:
    """``|gold ∩ retrieved| / |gold|``; ``None`` for empty gold."""
    gold = set(gold_turn_ids)
    if not gold:
        return None
    retrieved = set(retrieved_turn_ids)
    return len(gold & retrieved) / len(gold)


def any_hit_recall(gold_turn_ids: Iterable[str], retrieved_turn_ids: Iterable[str]) -> float | None:
    """1.0 iff at least one gold evidence turn is retrieved; ``None`` for empty gold."""
    gold = set(gold_turn_ids)
    if not gold:
        return None
    retrieved = set(retrieved_turn_ids)
    return 1.0 if gold & retrieved else 0.0


def normalize_answer(s: str) -> str:
    """LoCoMo official answer normalization.

    Matches snap-research/locomo task_eval/evaluation.py exactly: commas are
    removed first, then punctuation, articles plus ``and``, lowercase, and
    whitespace are normalized.
    """
    s = str(s).replace(",", "")

    def remove_articles(text: str) -> str:
        return regex.sub(r"\b(a|an|the|and)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def f1_score(prediction: str, ground_truth: str) -> float:
    """Official LoCoMo token F1, including Porter stemming."""
    prediction_tokens = [_PS.stem(w) for w in normalize_answer(prediction).split()]
    ground_truth_tokens = [_PS.stem(w) for w in normalize_answer(ground_truth).split()]
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)
    return 2 * precision * recall / (precision + recall)


def multianswer_f1(prediction: str, ground_truth: str) -> float:
    """Official category-1 LoCoMo F1 over comma-separated sub-answers."""
    predictions = [p.strip() for p in str(prediction).split(",")]
    ground_truths = [g.strip() for g in str(ground_truth).split(",")]
    if not ground_truths:
        return 0.0
    return sum(max(f1_score(pred, gt) for pred in predictions) for gt in ground_truths) / len(ground_truths)


def locomo_f1(prediction: str, answer: str, category: int | str) -> float:
    """Dispatch to the official per-category LoCoMo F1 rule."""
    try:
        cat = int(category)
    except (TypeError, ValueError):
        names = {"MH": 1, "Temp": 2, "OD": 3, "SH": 4, "ADV": 5}
        cat = names.get(str(category), 0)
    answer = str(answer)
    if cat == 3:
        answer = answer.split(";")[0].strip()
    if cat == 1:
        return multianswer_f1(prediction, answer)
    if cat in {2, 3, 4}:
        return f1_score(prediction, answer)
    if cat == 5:
        output = prediction.lower()
        return 1.0 if "no information available" in output or "not mentioned" in output else 0.0
    raise ValueError(f"unknown LoCoMo category: {category!r}")


def mean_valid(values: Iterable[float | None], empty_as_zero: bool = False) -> tuple[float | None, int, int]:
    """Return (mean, valid_count, total_count).

    With ``empty_as_zero``, missing values contribute zero to the mean over all
    rows; ``valid_count`` still reports how many rows had real gold evidence.
    """
    total = 0
    valid = 0
    acc = 0.0
    for value in values:
        total += 1
        if value is not None:
            valid += 1
            acc += value
    if empty_as_zero:
        return (acc / total if total else None), valid, total
    return (acc / valid if valid else None), valid, total
