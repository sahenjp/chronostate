"""Dataset loaders for LoCoMo and cleaned LongMemEval-S."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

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


def longmemeval_example(row: dict) -> BenchmarkExample:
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
            metadata={"benchmark": "longmemeval_s"},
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
        metadata={"benchmark": "longmemeval_s", "question_date": row.get("question_date")},
    )
    question = EvalQuestion(
        id=question_id,
        question=str(row["question"]),
        answer=str(row.get("answer", "")),
        category=LONGMEMEVAL_CATEGORY_NAMES.get(raw_type, raw_type),
        raw_category=raw_type,
        evidence_turn_ids=tuple(dict.fromkeys(evidence_turn_ids)),
        benchmark="longmemeval_s",
        is_abstention=question_id.endswith("_abs"),
        metadata={
            "question_date": row.get("question_date"),
            "answer_session_ids": tuple(row.get("answer_session_ids", [])),
            "haystack_session_count": len(sessions),
            "haystack_turn_count": sum(len(session.turns) for session in sessions),
        },
    )
    return BenchmarkExample(conversation=conversation, question=question)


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
