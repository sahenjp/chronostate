"""ChronoResonance conversational memory retrieval engine."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
from hashlib import blake2b

from memsearch.engine.features import ConversationIndex, build_conversation_index
from memsearch.engine.packer import ensure_token_costs, pack_wavefront, retrieval_result
from memsearch.engine.stance import persona_density, state_update_signal
from memsearch.engine.temporal import resolve_calendar_atoms
from memsearch.engine.wavefront import score_wavefront
from memsearch.types import Conversation, EvalQuestion, RetrievalResult


def _fingerprint(conversation: Conversation) -> bytes:
    digest = blake2b(digest_size=32)

    def add_field(value) -> None:
        data = str(value).encode("utf-8", "surrogatepass")
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)

    for session in conversation.sessions:
        add_field(session.id)
        add_field(session.timestamp)
        add_field(len(session.turns))
        for turn in session.turns:
            for value in (turn.id, turn.session_id, turn.turn_index, turn.speaker, turn.text, turn.timestamp):
                add_field(value)
    return digest.digest()


class ConversationIndexCache:
    """Small LRU cache; evaluations often repeat each haystack across many questions."""

    def __init__(self, capacity: int = 8):
        self.capacity = max(0, capacity)
        self._cache: OrderedDict[tuple[str, bytes, str | None], ConversationIndex] = OrderedDict()

    def get(self, conversation: Conversation, token_backend: str | None = None) -> ConversationIndex:
        key = (conversation.id, _fingerprint(conversation), token_backend) if self.capacity else None
        if key is not None and key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        index = build_conversation_index(
            conversation,
            temporal_resolver=resolve_calendar_atoms,
            stance_functions=(persona_density, state_update_signal),
        )
        if self.capacity:
            self._cache[key] = index
            self._cache.move_to_end(key)
            while len(self._cache) > self.capacity:
                self._cache.popitem(last=False)
        return index

    def clear(self) -> None:
        self._cache.clear()


_DEFAULT_CACHE = ConversationIndexCache()


def _retrieve_with_cache(
    cache: ConversationIndexCache,
    conversation: Conversation,
    query: str,
    budget_tokens: int,
    token_counter,
    query_time: str | None,
    include_state_card: bool = True,
) -> RetrievalResult:
    if not query.strip() or budget_tokens <= 0:
        return RetrievalResult("", (), budget_tokens, 0, "chrono", "turn", rendered_context="")
    index = cache.get(conversation, getattr(token_counter, "backend", None))
    ensure_token_costs(index, token_counter)
    wave = score_wavefront(index, query, query_time=query_time)
    packed = pack_wavefront(
        index, wave, budget_tokens, token_counter, query=query,
        include_state_card=include_state_card and budget_tokens >= 1200,
    )
    return retrieval_result(conversation, index, packed, budget_tokens, "chrono")


def retrieve_query(
    conversation: Conversation,
    query: str,
    budget_tokens: int,
    token_counter,
    query_time: str | None = None,
    include_state_card: bool = True,
) -> RetrievalResult:
    """Retrieve evidence turns without labels, model calls, or dense vectors."""
    return _retrieve_with_cache(
        _DEFAULT_CACHE, conversation, query, budget_tokens, token_counter, query_time, include_state_card,
    )


class ChronoResonanceRetriever:
    """Evaluation adapter for the label-free core retrieval API."""

    name = "chrono"

    def __init__(self, cache_capacity: int = 8, include_state_card: bool = True):
        self.cache = ConversationIndexCache(cache_capacity)
        self.include_state_card = include_state_card

    def retrieve(
        self,
        conversation: Conversation,
        question: EvalQuestion,
        budget_tokens: int,
        token_counter,
    ) -> RetrievalResult:
        core = _retrieve_with_cache(
            self.cache,
            conversation,
            question.question,
            budget_tokens,
            token_counter,
            question.metadata.get("question_date"),
            self.include_state_card,
        )
        return replace(core, question_id=question.id, retriever=self.name)
