"""Core schema types for memory retrieval evaluation.

These types intentionally depend only on the Python standard library.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class Turn:
    id: str
    speaker: str
    text: str
    session_id: str
    turn_index: int
    timestamp: str | None = None
    has_answer: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def display_text(self) -> str:
        return f"{self.speaker}: {self.text}"


@dataclass(frozen=True, slots=True)
class Session:
    id: str
    turns: tuple[Turn, ...]
    timestamp: str | None = None
    session_index: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n".join(turn.display_text for turn in self.turns)


@dataclass(frozen=True, slots=True)
class Conversation:
    id: str
    sessions: tuple[Session, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    def iter_turns(self):
        for session in self.sessions:
            yield from session.turns

    @property
    def turns(self) -> tuple[Turn, ...]:
        return tuple(self.iter_turns())


@dataclass(frozen=True, slots=True)
class EvalQuestion:
    id: str
    question: str
    answer: str
    category: str
    evidence_turn_ids: tuple[str, ...]
    benchmark: str
    raw_category: int | str | None = None
    is_abstention: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BenchmarkExample:
    conversation: Conversation
    question: EvalQuestion


@dataclass(frozen=True, slots=True)
class RetrievedTurn:
    turn: Turn
    score: float
    rank: int
    unit_id: str
    unit: str = "turn"


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    question_id: str
    retrieved: tuple[RetrievedTurn, ...]
    budget_tokens: int
    used_tokens: int
    retriever: str
    unit: str
    rendered_context: str | None = None

    @property
    def retrieved_turn_ids(self) -> set[str]:
        return {item.turn.id for item in self.retrieved}


class Retriever(Protocol):
    """Minimal synchronous retrieval interface used by the evaluation runner."""

    name: str

    def retrieve(
        self,
        conversation: Conversation,
        question: EvalQuestion,
        budget_tokens: int,
        token_counter: Any,
    ) -> RetrievalResult:
        ...
