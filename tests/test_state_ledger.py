from __future__ import annotations

import re
import struct
from dataclasses import replace

from memsearch.engine import ChronoResonanceRetriever, retrieve_query
from memsearch.engine.state_ledger import compile_state_ledger, detect_query_slots
from memsearch.types import Conversation, EvalQuestion, Session, Turn


class WordCounter:
    def count(self, text: str) -> int:
        return len(re.findall(r"\S+", text))


def ledger_conversation() -> Conversation:
    rows = [
        ("s-one", "2023-05-08", [
            ("Alice", "Hey! I live in Oslo and work as a counselor."),
            ("Bob", "That sounds meaningful."),
            ("Alice", "I love watercolor painting and I adopted a cat named Luna."),
        ]),
        ("s-two", "2023-06-03", [
            ("Alice", "OMG! I moved to Bergen last Friday and started working as a teacher."),
            ("Bob", "Congrats on the move!"),
            ("Alice", "I still love watercolor painting, but now I prefer oil painting."),
        ]),
    ]
    sessions = []
    for sid, stamp, turns in rows:
        sessions.append(Session(sid, tuple(
            Turn(f"{sid}:{pos}", speaker, text, sid, pos, stamp)
            for pos, (speaker, text) in enumerate(turns, 1)
        ), stamp, len(sessions) + 1))
    return Conversation("ledger-demo", tuple(sessions))


def multi_update_conversation() -> Conversation:
    return Conversation("multi-update", (
        Session("s-one", (
            Turn("s-one:1", "Alice", "I live in Oslo.", "s-one", 1, "2023-05-08"),
            Turn("s-one:2", "Alice", "I work as a counselor.", "s-one", 2, "2023-05-08"),
            Turn("s-one:3", "Alice", "I am single.", "s-one", 3, "2023-05-08"),
        ), "2023-05-08", 1),
        Session("s-two", (
            Turn("s-two:1", "Alice", "I moved to Bergen.", "s-two", 1, "2023-06-03"),
            Turn("s-two:2", "Alice", "I started working as a teacher.", "s-two", 2, "2023-06-03"),
            Turn("s-two:3", "Alice", "I got engaged to Ben.", "s-two", 3, "2023-06-03"),
        ), "2023-06-03", 2),
    ))


def test_compile_state_ledger_resolves_first_person_and_classifies_slots():
    ledger = compile_state_ledger(ledger_conversation())
    entries = ledger.entries
    assert any(e.subject == "Alice" and e.slot == "location" and "Oslo" in e.value for e in entries)
    assert any(e.subject == "Alice" and e.slot == "occupation_edu" and "counselor" in e.value for e in entries)
    assert any(e.subject == "Alice" and e.slot == "preference_hobby" and "watercolor" in e.value for e in entries)
    assert any(e.subject == "Alice" and e.slot == "family_pets" and "Luna" in e.value for e in entries)
    location = next(e for e in entries if e.slot == "location" and "Bergen" in e.value)
    assert location.is_update
    assert location.event_date == "2023-06-02"
    assert all(e.turn_id and e.session_pos >= 0 and e.turn_idx >= 0 for e in entries)


def test_state_update_chain_links_old_to_new_for_single_valued_slots():
    ledger = compile_state_ledger(ledger_conversation())
    moves = [e for e in ledger.entries if e.subject == "Alice" and e.slot == "location"]
    assert len(moves) >= 2
    assert moves[-1].supersedes_turn_idx == moves[0].turn_idx
    line = ledger.transition_line(moves[-1])
    assert "UPDATED" in line and "==>" in line and "Oslo" in line and "Bergen" in line
    hobbies = [e for e in ledger.entries if e.subject == "Alice" and e.slot == "preference_hobby" and "watercolor" in e.value]
    assert len(hobbies) == 1  # repeated stable preferences are deduplicated chronologically


def test_detect_query_slots_uses_general_question_intent_only():
    assert detect_query_slots("Where does she live now?") == frozenset({"location"})
    assert detect_query_slots("What is my job and where did I study?") == frozenset({"occupation_edu"})
    assert detect_query_slots("What is his relationship status and does he have kids?") == frozenset({"relationship_status", "family_pets"})
    assert detect_query_slots("What activities would they enjoy?") == frozenset({"preference_hobby"})
    assert detect_query_slots("Which books has he read or bought?") == frozenset({"possession_media"})
    assert detect_query_slots("When did she attend the festival?") == frozenset({"event_milestone"})
    assert not detect_query_slots("What exact words were spoken?")


def test_slot_resonance_lifts_matching_subject_state_turn_without_labels():
    conv = ledger_conversation()
    counter = WordCounter()
    result = retrieve_query(conv, "Where does Alice live now?", 500, counter)
    move_turn = conv.sessions[1].turns[0]
    assert move_turn.id in result.retrieved_turn_ids
    assert result.retrieved[0].score > 0


def test_state_updates_card_is_compact_grounded_and_disabled_at_tight_budgets():
    conv = ledger_conversation()
    counter = WordCounter()
    q = EvalQuestion("q", "Where does Alice live now?", "", "x", (), "x")
    wide = ChronoResonanceRetriever().retrieve(conv, q, 1200, counter)
    assert wide.rendered_context.startswith("[State Updates]\n")
    assert not wide.rendered_context.startswith("[Compiled Facts]")
    card = wide.rendered_context.split("\n\n", 1)[0]
    assert len(card.splitlines()) <= 3
    assert "UPDATED" in card and "==>" in card
    assert "location" in card and "Oslo" in card and "Bergen" in card
    assert all("UPDATED" in line and "==>" in line for line in card.splitlines()[1:])
    assert "watercolor" not in card
    assert counter.count(card) <= 90
    assert counter.count(wide.rendered_context) == wide.used_tokens <= 1200
    selected = wide.retrieved_turn_ids
    for entry in compile_state_ledger(conv).entries:
        if entry.supersedes_turn_idx is not None and entry.value in card:
            assert conv.turns[entry.turn_idx].id in selected
    tight = ChronoResonanceRetriever().retrieve(conv, q, 500, counter)
    assert not tight.rendered_context.startswith(("[Compiled Facts]", "[State Updates]"))
    assert counter.count(tight.rendered_context) == tight.used_tokens <= 500


def test_state_updates_card_emits_cross_session_single_valued_update():
    conv = Conversation("austin-seattle", (
        Session("s-one", (
            Turn("s-one:1", "Alice", "I live in Austin and work as a counselor.", "s-one", 1, "2023-05-08"),
            Turn("s-one:2", "Bob", "That sounds meaningful.", "s-one", 2, "2023-05-08"),
        ), "2023-05-08", 1),
        Session("s-two", (
            Turn("s-two:1", "Alice", "I moved to Seattle last Friday and started working as a teacher.", "s-two", 1, "2023-06-03"),
            Turn("s-two:2", "Bob", "Congrats on the move!", "s-two", 2, "2023-06-03"),
        ), "2023-06-03", 2),
    ))
    counter = WordCounter()
    q = EvalQuestion("q", "Where does Alice live now?", "", "x", (), "x")
    result = ChronoResonanceRetriever().retrieve(conv, q, 1200, counter)
    assert result.rendered_context.startswith("[State Updates]\n")
    card = result.rendered_context.split("\n\n", 1)[0]
    assert re.search(r"UPDATED[^\n]*Austin[^\n]*==>[^\n]*Seattle", card)
    assert len(card.splitlines()) <= 3
    assert sum(line.startswith("- ") for line in card.splitlines()) <= 3
    assert counter.count(card) <= 90
    natural_update_query = EvalQuestion("q-natural", "How has Alice's location changed?", "", "x", (), "x")
    natural = ChronoResonanceRetriever().retrieve(conv, natural_update_query, 1200, counter)
    assert natural.rendered_context.startswith("[State Updates]\n")
    natural_card = natural.rendered_context.split("\n\n", 1)[0]
    assert re.search(r"UPDATED[^\n]*Austin[^\n]*==>[^\n]*Seattle", natural_card)


def test_state_updates_card_is_empty_without_cross_session_update():
    conv = Conversation("stable-preferences", (
        Session("s-one", (
            Turn("s-one:1", "Alice", "I love watercolor painting and I adopted a cat named Luna.", "s-one", 1, "2023-05-08"),
            Turn("s-one:2", "Bob", "That sounds lovely.", "s-one", 2, "2023-05-08"),
        ), "2023-05-08", 1),
        Session("s-two", (
            Turn("s-two:1", "Alice", "I still love watercolor painting.", "s-two", 1, "2023-06-03"),
            Turn("s-two:2", "Bob", "Wonderful!", "s-two", 2, "2023-06-03"),
        ), "2023-06-03", 2),
    ))
    counter = WordCounter()
    q = EvalQuestion("q", "What does Alice enjoy?", "", "x", (), "x")
    result = ChronoResonanceRetriever().retrieve(conv, q, 1200, counter)
    baseline = ChronoResonanceRetriever(include_state_card=False).retrieve(conv, q, 1200, counter)
    assert result.rendered_context
    assert result.rendered_context == baseline.rendered_context
    assert result.used_tokens == baseline.used_tokens
    assert "[State Updates]" not in result.rendered_context
    assert "[Compiled Facts]" not in result.rendered_context
    assert counter.count(result.rendered_context) == result.used_tokens <= 1200


def test_state_updates_card_limits_header_plus_update_lines_to_three():
    conv = multi_update_conversation()
    counter = WordCounter()
    q = EvalQuestion(
        "q",
        "Where does Alice live now, what is her job, and what is her relationship status?",
        "",
        "x",
        (),
        "x",
    )
    wide = ChronoResonanceRetriever().retrieve(conv, q, 1200, counter)
    assert wide.rendered_context.startswith("[State Updates]\n")
    card = wide.rendered_context.split("\n\n", 1)[0]
    lines = card.splitlines()
    assert len(lines) == 3
    assert lines[0] == "[State Updates]"
    assert all("UPDATED" in line and "==>" in line for line in lines[1:])
    assert counter.count(card) <= 90


def test_conversations_without_state_updates_do_not_spend_budget_on_state_headers():
    conv = Conversation("stable-only", (
        Session("s-one", (
            Turn("s-one:1", "Alice", "I live in Oslo.", "s-one", 1, "2023-05-08"),
            Turn("s-one:2", "Bob", "How long have you lived there?", "s-one", 2, "2023-05-08"),
            Turn("s-one:3", "Alice", "For five years.", "s-one", 3, "2023-05-08"),
        ), "2023-05-08", 1),
        Session("s-two", (
            Turn("s-two:1", "Bob", "What is new?", "s-two", 1, "2023-06-03"),
            Turn("s-two:2", "Alice", "Work is busy, but life is calm.", "s-two", 2, "2023-06-03"),
        ), "2023-06-03", 2),
    ))
    ledger = compile_state_ledger(conv)
    assert any(entry.slot == "location" and "Oslo" in entry.value for entry in ledger.entries)
    assert all(entry.supersedes_turn_idx is None for entry in ledger.entries)
    counter = WordCounter()
    q = EvalQuestion("q", "Where does Alice live now?", "", "x", (), "x")
    with_cards_enabled = ChronoResonanceRetriever().retrieve(conv, q, 1200, counter)
    without_cards = ChronoResonanceRetriever(include_state_card=False).retrieve(conv, q, 1200, counter)
    assert not with_cards_enabled.rendered_context.startswith(("[Compiled Facts]", "[State Updates]"))
    assert with_cards_enabled.rendered_context == without_cards.rendered_context
    assert with_cards_enabled.used_tokens == without_cards.used_tokens
    assert counter.count(with_cards_enabled.rendered_context) == with_cards_enabled.used_tokens <= 1200


def test_state_ledger_does_not_use_turn_or_conversation_metadata():
    conv = ledger_conversation()
    changed = replace(conv, metadata={"private": "noise"}, sessions=tuple(
        replace(session, metadata={"random": pos}, turns=tuple(
            replace(turn, has_answer=True, metadata={"answer": "fake", "noise": pos})
            for turn in session.turns
        ))
        for pos, session in enumerate(conv.sessions)
    ))
    assert compile_state_ledger(conv) == compile_state_ledger(changed)


def test_state_ledger_is_invariant_to_session_id_anonymization():
    conv = ledger_conversation()
    renamed = replace(conv, sessions=tuple(
        replace(session, id=f"匿名-{pos}", turns=tuple(
            replace(turn, id=f"匿名-{pos}:{turn.turn_index}", session_id=f"匿名-{pos}")
            for turn in session.turns
        ))
        for pos, session in enumerate(conv.sessions)
    ))
    original = compile_state_ledger(conv)
    anonymized = compile_state_ledger(renamed)
    assert [(e.subject, e.slot, e.value, e.session_pos, e.turn_idx, e.is_update, e.supersedes_turn_idx) for e in original.entries] == [
        (e.subject, e.slot, e.value, e.session_pos, e.turn_idx, e.is_update, e.supersedes_turn_idx) for e in anonymized.entries
    ]


def test_tight_budget_context_is_verbatim_and_uses_many_evidence_excerpts():
    conv = ledger_conversation()
    counter = WordCounter()
    result = retrieve_query(conv, "Where does Alice live now?", 500, counter)
    lines = result.rendered_context.splitlines()
    speakers = {turn.id: turn for turn in conv.turns}
    evidence_lines = [line for line in lines if line and not line.startswith("[") and line != "..."]
    assert len(evidence_lines) >= 4
    for line in evidence_lines:
        speaker, body = line.split(": ", 1)
        candidates = [turn for turn in conv.turns if turn.speaker == speaker or {"U": "user", "A": "assistant"}.get(speaker) == turn.speaker]
        assert any(body in turn.text or body in turn.display_text for turn in candidates)
    assert counter.count(result.rendered_context) == result.used_tokens <= 500


def test_multivalued_slots_never_chain_as_updated_even_with_change_cues():
    rows = [
        ("s-one", "2023-05-08", [("Alice", "My favorite hobby is watercolor painting and I bought a camera.")]),
        ("s-two", "2023-06-03", [("Alice", "Now my favorite hobby is oil painting and I bought a bicycle.")]),
    ]
    sessions = tuple(
        Session(sid, tuple(Turn(f"{sid}:1", speaker, text, sid, 1, stamp) for speaker, text in turns), stamp, pos)
        for pos, (sid, stamp, turns) in enumerate(rows, 1)
    )
    ledger = compile_state_ledger(Conversation("multi-valued", sessions))
    assert any(entry.slot == "preference_hobby" and "oil painting" in entry.value for entry in ledger.entries)
    assert any(entry.slot == "possession_media" and "bicycle" in entry.value for entry in ledger.entries)
    for entry in ledger.entries:
        if entry.slot in {"family_pets", "preference_hobby", "possession_media", "event_milestone"}:
            assert entry.supersedes_turn_idx is None
            line = ledger.transition_line(entry)
            assert "UPDATED" not in line
            assert "==>" not in line


def test_relationship_status_is_single_valued_and_chains_old_to_new():
    conv = Conversation("relationship", (
        Session("s-one", (Turn("s-one:1", "Alice", "I am single right now.", "s-one", 1, "2023-05-08"),), "2023-05-08", 1),
        Session("s-two", (Turn("s-two:1", "Alice", "I got engaged to Ben last weekend.", "s-two", 1, "2023-06-03"),), "2023-06-03", 2),
    ))
    ledger = compile_state_ledger(conv)
    rows = [entry for entry in ledger.entries if entry.slot == "relationship_status"]
    assert len(rows) == 2
    assert rows[-1].supersedes_turn_idx == rows[0].turn_idx
    line = ledger.transition_line(rows[-1])
    assert "UPDATED" in line and "==>" in line and "single" in line and "engaged" in line
    assert not any(entry.slot == "family_pets" and "engaged" in entry.value for entry in ledger.entries)


def test_compiled_values_do_not_start_with_truncated_auxiliary_or_conjunction_fragments():
    conv = Conversation("clauses", (
        Session("s-one", (
            Turn("s-one:1", "Alice", "Yeah, I have been into pottery lately, and it has been wonderful.", "s-one", 1, "2023-05-08"),
            Turn("s-one:2", "Alice", "But have been hiking every weekend since then.", "s-one", 2, "2023-05-08"),
            Turn("s-one:3", "Bob", "That sounds amazing!", "s-one", 3, "2023-05-08"),
            Turn("s-one:4", "Bob", "Congrats on the move!", "s-one", 4, "2023-05-08"),
        ), "2023-05-08", 1),
    ))
    ledger = compile_state_ledger(conv)
    assert ledger.entries
    for entry in ledger.entries:
        first = entry.value.lower().split(None, 1)[0]
        assert first not in {"have", "has", "had", "been", "being", "and", "but", "so", "or"}
        assert not entry.value.lower().startswith(("have been", "and ", "but ", "so "))
        assert len(entry.value.split()) <= 32
        assert "sounds amazing" not in entry.value.lower()
        assert "congrats on the move" not in entry.value.lower()


def test_same_session_changes_never_form_update_chains_or_state_cards():
    conv = Conversation("same-session-change", (
        Session("s-one", (
            Turn("s-one:1", "Alice", "I live in Oslo.", "s-one", 1, "2023-05-08"),
            Turn("s-one:2", "Alice", "I moved to Bergen now.", "s-one", 2, "2023-05-08"),
        ), "2023-05-08", 1),
    ))
    ledger = compile_state_ledger(conv)
    locations = [entry for entry in ledger.entries if entry.slot == "location"]
    assert len(locations) == 2
    assert all(entry.supersedes_turn_idx is None for entry in locations)
    q = EvalQuestion("q", "Where does Alice live now?", "", "x", (), "x")
    result = ChronoResonanceRetriever().retrieve(conv, q, 1200, WordCounter())
    assert "[State Updates]" not in result.rendered_context


def test_transition_lines_render_natural_calendar_dates_not_iso():
    ledger = compile_state_ledger(ledger_conversation())
    updated = next(entry for entry in ledger.entries if entry.supersedes_turn_idx is not None)
    line = ledger.transition_line(updated)
    assert "8 May 2023" in line
    assert "2 June 2023" in line
    assert "2023-05-08" not in line
    assert "2023-06-02" not in line


def test_retrieval_is_deterministic_across_python_hash_seeds():
    import json
    import os
    import subprocess
    import sys

    program = r'''
import json
from memsearch.engine import retrieve_query
from memsearch.types import Conversation, Session, Turn

class Counter:
    backend = "words"
    def count(self, text):
        return len(text.split())

rows = []
for session_pos, (sid, stamp, texts) in enumerate((
    ("s1", "2023-01-29", [
        "I live in Oslo and work as a counselor.",
        "I love watercolor painting, hiking, and my cat Luna.",
        "We talked about pottery, gardens, cameras, and mystery novels.",
    ]),
    ("s2", "2023-02-12", [
        "I moved to Bergen last Friday and started working as a teacher.",
        "I still enjoy hiking and watercolor painting with friends.",
    ]),
    ("s3", "2023-03-20", [
        "Yesterday I joined a pottery studio and bought a new camera.",
        "My garden plans include tomatoes beside the hiking club clubhouse.",
    ]),
), 1):
    rows.append(Session(sid, tuple(
        Turn(f"{sid}:{pos}", "user" if pos % 2 else "Alice", text, sid, pos, stamp)
        for pos, text in enumerate(texts, 1)
    ), stamp, session_pos))
conv = Conversation("hash-determinism", tuple(rows))
out = []
for query in (
    "What activities would Alice enjoy?",
    "When did Alice move, and how did her job change?",
    "What camera and pottery studio details are associated with hiking?",
):
    result = retrieve_query(conv, query, 1200, Counter(), query_time="2023-03-21")
    out.append({
        "context": result.rendered_context,
        "scores": [[item.turn.id, item.score] for item in result.retrieved],
        "used": result.used_tokens,
    })
print(json.dumps(out, sort_keys=True, separators=(",", ":")))
'''

    outputs = []
    for seed in ("1", "99"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        completed = subprocess.run(
            [sys.executable, "-c", program],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        outputs.append(completed.stdout)
    assert outputs[0] == outputs[1]
