"""Dataset loaders for LoCoMo and cleaned LongMemEval-S."""

from __future__ import annotations

import codecs
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator

from memsearch.types import BenchmarkExample, Conversation, EvalQuestion, Session, Turn

# Verified against snap-research/locomo task_eval/evaluation.py:
# category 1 uses comma-split multi-answer partial F1 (multi-hop); category 2
# examples are date/time questions (temporal); category 3 truncates answers at
# semicolons because they contain world knowledge alternatives (open-domain);
# category 4 is ordinary direct evidence lookup (single-hop).  Category 5 is
# adversarial/abstention and intentionally excluded by default.
LOCOMO_CATEGORY_NAMES = {
    1: "MH",
    2: "Temp",
    3: "OD",
    4: "SH",
    5: "ADV",
}

LONGMEMEVAL_CATEGORY_NAMES = {
    "single-session-user": "SSU",
    "single-session-assistant": "SSA",
    "single-session-preference": "SSP",
    "multi-session": "Multi",
    "temporal-reasoning": "Temp",
    "knowledge-update": "KU",
}

_SESSION_RE = re.compile(r"^session_(\d+)$")


def _locomo_turn_text(turn: dict) -> str:
    raw_text = str(turn["text"]).strip()
    caption = turn.get("blip_caption")
    if isinstance(caption, str) and caption.strip():
        cap = caption.strip().rstrip(".")
        return f"{raw_text} [shared {cap}]" if raw_text else f"[shared {cap}]"
    return raw_text


def locomo_conversation(raw: dict) -> Conversation:
    conv_raw = raw["conversation"]
    session_nums = sorted(
        int(match.group(1))
        for key in conv_raw
        if (match := _SESSION_RE.match(key)) and isinstance(conv_raw[key], list) and conv_raw[key]
    )
    sessions: list[Session] = []
    for num in session_nums:
        session_id = f"S{num}"
        timestamp = conv_raw.get(f"session_{num}_date_time")
        turns = tuple(
            Turn(
                id=str(turn["dia_id"]),
                speaker=str(turn["speaker"]),
                text=_locomo_turn_text(turn),
                session_id=session_id,
                turn_index=index,
                timestamp=timestamp,
                metadata={k: v for k, v in turn.items() if k not in {"speaker", "text", "dia_id"}},
            )
            for index, turn in enumerate(conv_raw[f"session_{num}"], start=1)
        )
        sessions.append(Session(id=session_id, turns=turns, timestamp=timestamp, session_index=num))
    return Conversation(
        id=str(raw.get("sample_id", "locomo")),
        sessions=tuple(sessions),
        metadata={
            "speaker_a": conv_raw.get("speaker_a"),
            "speaker_b": conv_raw.get("speaker_b"),
            "benchmark": "locomo",
        },
    )


def _json_container_end(text: str, start: int = 0) -> int | None:
    """Return the end offset of a complete JSON object/array starting at ``start``.

    This lightweight boundary scanner exists so the streaming reader can hand one
    complete value at a time to ``json.JSONDecoder.raw_decode`` without first
    materializing the whole input file.
    """
    depth = 0
    in_string = False
    escaped = False
    for pos in range(start, len(text)):
        char = text[pos]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
        elif char in "]}":
            depth -= 1
            if depth == 0:
                return pos + 1
            if depth < 0:
                raise ValueError("malformed JSON container: unexpected closing bracket")
    return None


def iter_longmemeval_streaming(path: str | Path, chunk_size: int = 4 * 1024 * 1024):
    """Yield rows from a large top-level JSON array without loading the file.

    The reader consumes UTF-8 input in bounded binary chunks (4 MiB by default),
    detects one complete top-level object/array boundary at a time, and decodes
    only that value with ``json.JSONDecoder.raw_decode``.  It is intended for the
    multi-gigabyte LongMemEval-M haystack file, where even the standard
    ``json.load`` representation of one row must be allowed to fall out of scope
    before the next row is read.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    utf8_decoder = codecs.getincrementaldecoder("utf-8")()
    json_decoder = json.JSONDecoder()
    buffer = ""
    eof = False

    with Path(path).open("rb") as handle:
        def read_chunk() -> bool:
            nonlocal buffer, eof
            if eof:
                return False
            chunk = handle.read(chunk_size)
            if chunk:
                buffer += utf8_decoder.decode(chunk, final=False)
                return True
            tail = utf8_decoder.decode(b"", final=True)
            eof = True
            if tail:
                buffer += tail
            return bool(tail)

        read_chunk()
        buffer = buffer.lstrip(" \t\r\n")
        while not buffer and not eof and read_chunk():
            buffer = buffer.lstrip(" \t\r\n")
        if not buffer or buffer[0] != "[":
            raise ValueError("streaming LongMemEval input must be a top-level JSON array")
        buffer = buffer[1:]

        def finish_array() -> None:
            nonlocal buffer
            buffer = buffer[1:]
            while True:
                buffer = buffer.lstrip(" \t\r\n")
                while not buffer and not eof and read_chunk():
                    buffer = buffer.lstrip(" \t\r\n")
                if buffer:
                    raise ValueError("trailing data after streaming LongMemEval array")
                if eof:
                    return

        expect_value = True
        saw_value = False
        while True:
            buffer = buffer.lstrip(" \t\r\n")
            while not buffer and not eof and read_chunk():
                buffer = buffer.lstrip(" \t\r\n")
            if not buffer:
                if expect_value:
                    raise ValueError("unexpected end of streaming LongMemEval input")
                raise ValueError("unterminated top-level JSON array")

            if expect_value and buffer[0] == "]":
                if saw_value:
                    raise ValueError("trailing comma in streaming LongMemEval array")
                finish_array()
                return
            if not expect_value:
                if buffer[0] == "]":
                    finish_array()
                    return
                if buffer[0] != ",":
                    raise ValueError("expected comma or array end after streaming LongMemEval row")
                buffer = buffer[1:]
                expect_value = True
                continue

            if buffer[0] not in "{[":
                raise ValueError("streaming LongMemEval rows must be JSON objects or arrays")
            end = _json_container_end(buffer)
            while end is None and not eof:
                if not read_chunk():
                    break
                end = _json_container_end(buffer)
            if end is None:
                raise ValueError("unterminated JSON row in streaming LongMemEval input")
            row, consumed = json_decoder.raw_decode(buffer[:end])
            if consumed != end:
                raise ValueError("internal streaming JSON boundary mismatch")
            buffer = buffer[end:]
            expect_value = False
            saw_value = True
            yield row


def load_locomo(path: str | Path, include_adversarial: bool = False) -> list[BenchmarkExample]:
    """Load LoCoMo evaluation examples.

    Evidence uses the dataset's native dialog ids (`D<session>:<turn>`).  Only
    categories 1-4 are emitted unless ``include_adversarial`` is true.
    """
    rows = json.loads(Path(path).read_text())
    examples: list[BenchmarkExample] = []
    for row in rows:
        conversation = locomo_conversation(row)
        known_turns = {turn.id for turn in conversation.iter_turns()}
        for idx, qa in enumerate(row.get("qa", [])):
            raw_category = int(qa["category"])
            if raw_category == 5 and not include_adversarial:
                continue
            evidence = tuple(str(item) for item in qa.get("evidence", []) if str(item) in known_turns)
            answer = qa.get("answer", "")
            examples.append(
                BenchmarkExample(
                    conversation=conversation,
                    question=EvalQuestion(
                        id=f"{row.get('sample_id', 'locomo')}:q{idx}",
                        question=str(qa["question"]),
                        answer=str(answer),
                        category=LOCOMO_CATEGORY_NAMES.get(raw_category, str(raw_category)),
                        raw_category=raw_category,
                        evidence_turn_ids=evidence,
                        benchmark="locomo",
                        is_abstention=(raw_category == 5),
                        metadata={"sample_id": row.get("sample_id"), "raw_evidence": tuple(qa.get("evidence", []))},
                    ),
                )
            )
    return examples


def longmemeval_example(row: dict, benchmark: str = "longmemeval_s") -> BenchmarkExample:
    sessions: list[Session] = []
    evidence_turn_ids: list[str] = []

    for session_index, (session_id, date, raw_turns) in enumerate(
        zip(row["haystack_session_ids"], row["haystack_dates"], row["haystack_sessions"]), start=1
    ):
        turns = tuple(
            Turn(
                id=f"{session_id}:{turn_index}",
                speaker=str(turn.get("role", "unknown")),
                text=str(turn.get("content", "")),
                session_id=session_id,
                turn_index=turn_index,
                timestamp=date,
                has_answer=turn.get("has_answer"),
                metadata={k: v for k, v in turn.items() if k not in {"role", "content", "has_answer"}},
            )
            for turn_index, turn in enumerate(raw_turns, start=1)
        )
        session = Session(
            id=session_id,
            turns=turns,
            timestamp=date,
            session_index=session_index,
            metadata={"benchmark": benchmark},
        )
        sessions.append(session)
        for turn in session.turns:
            if turn.has_answer is True:
                evidence_turn_ids.append(turn.id)

    question_id = str(row["question_id"])
    raw_type = str(row["question_type"])
    conversation = Conversation(
        id=f"longmemeval:{question_id}",
        sessions=tuple(sessions),
        metadata={"benchmark": benchmark, "question_date": row.get("question_date")},
    )
    question = EvalQuestion(
        id=question_id,
        question=str(row["question"]),
        answer=str(row.get("answer", "")),
        category=LONGMEMEVAL_CATEGORY_NAMES.get(raw_type, raw_type),
        raw_category=raw_type,
        evidence_turn_ids=tuple(dict.fromkeys(evidence_turn_ids)),
        benchmark=benchmark,
        is_abstention=question_id.endswith("_abs"),
        metadata={
            "question_date": row.get("question_date"),
            "answer_session_ids": tuple(row.get("answer_session_ids", [])),
            "haystack_session_count": len(sessions),
            "haystack_turn_count": sum(len(session.turns) for session in sessions),
        },
    )
    return BenchmarkExample(conversation=conversation, question=question)


def iter_longmemeval_examples(
    path: str | Path,
    *,
    chunk_size: int = 4 * 1024 * 1024,
    benchmark: str = "longmemeval_m",
) -> Iterator[BenchmarkExample]:
    """Stream LongMemEval rows as benchmark examples one at a time."""

    def convert(row: dict) -> BenchmarkExample:
        return longmemeval_example(row, benchmark=benchmark)

    return map(convert, iter_longmemeval_streaming(path, chunk_size=chunk_size))


def load_longmemeval(path: str | Path) -> list[BenchmarkExample]:
    """Load cleaned LongMemEval-S.

    ``has_answer`` is preserved on every :class:`Turn` when present.  Gold
    retrieval evidence is the set of turns explicitly marked ``has_answer``;
    abstention (``_abs``) and noisy rows can therefore have empty evidence and
    are identified through ``EvalQuestion.is_abstention``/metadata.
    """
    rows = json.loads(Path(path).read_text())
    # Do not share Session objects across questions: even when text is identical,
    # has_answer is benchmark evidence metadata and must remain row-specific.
    return [longmemeval_example(row) for row in rows]


def category_counts(examples: Iterable[BenchmarkExample]) -> Counter[str]:
    return Counter(example.question.category for example in examples)
