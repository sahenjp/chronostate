"""Clean-room BM25 benchmark comparator.

This module is deliberately isolated in ``memsearch.eval``.  It is a baseline
used only to calibrate benchmark scores and must not become a dependency of any
future production retrieval engine.
"""

from __future__ import annotations

import math
import regex
from collections import Counter, defaultdict
from dataclasses import dataclass

from memsearch.context import render_sessions, session_timestamp
from memsearch.types import Conversation, EvalQuestion, RetrievalResult, RetrievedTurn, Turn

_TOKEN_RE = regex.compile(r"[\p{L}\p{N}_]+", flags=regex.IGNORECASE | regex.UNICODE)


def bm25_tokens(text: str) -> list[str]:
    return [match.group(0).lower() for match in _TOKEN_RE.finditer(text)]


@dataclass(slots=True)
class _Unit:
    id: str
    text: str
    turns: tuple[Turn, ...]
    session_pos: int


class BM25Index:
    """Small exact BM25Okapi-style index for one conversation haystack."""

    def __init__(self, units: list[_Unit], k1: float = 1.5, b: float = 0.75):
        self.units = units
        self.k1 = float(k1)
        self.b = float(b)
        self.doc_freqs: list[Counter[str]] = []
        self.doc_lengths: list[int] = []
        self.df: dict[str, int] = defaultdict(int)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

        for doc_id, unit in enumerate(units):
            tf = Counter(bm25_tokens(unit.text))
            length = sum(tf.values())
            self.doc_freqs.append(tf)
            self.doc_lengths.append(length)
            for term, freq in tf.items():
                self.df[term] += 1
                self.postings[term].append((doc_id, freq))
        self.avgdl = sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0.0
        self.n_docs = len(units)

    def score(self, query: str) -> list[tuple[int, float]]:
        if not self.units:
            return []
        scores = [0.0] * self.n_docs
        query_terms = sorted(set(bm25_tokens(query)))
        for term in query_terms:
            postings = self.postings.get(term)
            if not postings:
                continue
            df = self.df[term]
            # Robertson/Sparck Jones idf as used by standard BM25Okapi.
            idf = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            for doc_id, freq in postings:
                dl = self.doc_lengths[doc_id]
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / (self.avgdl or 1.0))
                scores[doc_id] += idf * (freq * (self.k1 + 1.0)) / denom
        return sorted(enumerate(scores), key=lambda item: (-item[1], item[0]))


class BM25BaselineRetriever:
    """Token-budgeted BM25 comparator at turn or session granularity."""

    def __init__(self, unit: str = "turn", k1: float = 1.5, b: float = 0.75):
        if unit not in {"turn", "session"}:
            raise ValueError("unit must be 'turn' or 'session'")
        self.unit = unit
        self.k1 = k1
        self.b = b
        self.name = f"bm25-{unit}-k1-{k1:g}-b-{b:g}"

    def _units(self, conversation: Conversation) -> list[_Unit]:
        if self.unit == "turn":
            return [
                _Unit(id=turn.id, text=turn.display_text, turns=(turn,), session_pos=pos)
                for pos, session in enumerate(conversation.sessions)
                for turn in session.turns
            ]
        return [
            _Unit(id=session.id, text=session.text, turns=session.turns, session_pos=pos)
            for pos, session in enumerate(conversation.sessions)
            if session.turns
        ]

    def retrieve(self, conversation: Conversation, question: EvalQuestion, budget_tokens: int, token_counter) -> RetrievalResult:
        if not question.question.strip() or budget_tokens <= 0:
            return RetrievalResult(question.id, (), budget_tokens, 0, self.name, self.unit, rendered_context="")
        units = self._units(conversation)
        index = BM25Index(units, k1=self.k1, b=self.b)
        ranked = index.score(question.question)

        selected: list[RetrievedTurn] = []
        selected_sessions: dict[int, tuple[Turn, ...]] = {}
        timestamps = [session_timestamp(session) for session in conversation.sessions]
        context = ""
        used = 0
        unit_rank = 0
        for doc_id, score in ranked:
            unit = units[doc_id]
            # Greedy packing: consider units in rank order, skipping a unit that
            # does not fit and continuing to smaller later units.
            previous = selected_sessions.get(unit.session_pos, ())
            selected_sessions[unit.session_pos] = previous + unit.turns
            candidate = render_sessions(
                (pos, timestamps[pos], turns)
                for pos, turns in sorted(selected_sessions.items())
            )
            candidate_tokens = token_counter.count(candidate)
            if candidate_tokens > budget_tokens:
                if previous:
                    selected_sessions[unit.session_pos] = previous
                else:
                    del selected_sessions[unit.session_pos]
                continue
            unit_rank += 1
            context, used = candidate, candidate_tokens
            for turn in unit.turns:
                selected.append(
                    RetrievedTurn(
                        turn=turn,
                        score=score,
                        rank=unit_rank,
                        unit_id=unit.id,
                        unit=self.unit,
                    )
                )
        return RetrievalResult(
            question_id=question.id,
            retrieved=tuple(selected),
            budget_tokens=budget_tokens,
            used_tokens=used,
            retriever=self.name,
            unit=self.unit,
            rendered_context=context,
        )
