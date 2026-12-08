from __future__ import annotations

import random
import re
import struct
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from memsearch.engine import ChronoResonanceRetriever, retrieve_query
from memsearch.engine.chrono_resonance import ConversationIndexCache
from memsearch.engine.features import build_conversation_index, extract_features, morphological_root
from memsearch.engine.packer import PackedContext, _ground_selected_context, format_context, pack_wavefront, render_context
from memsearch.engine.temporal import annotate_relative_dates, parse_timestamp, resolve_calendar_atoms, temporal_query_intent
from memsearch.engine.wavefront import ScoredTurn, WavefrontResult
from memsearch.eval.metrics import TokenCounter
from memsearch.types import Conversation, EvalQuestion, Session, Turn


class SimpleCounter:
    def count(self, text: str) -> int:
        return len(re.findall(r"\S+", text))


class ScaledCounter(SimpleCounter):
    def __init__(self, scale):
        self.scale = scale

    def count(self, text):
        return self.scale * super().count(text)


def synthetic_conversation() -> Conversation:
    sessions = []
    rows = [
        ("s1", "2023/05/20 (Sat) 02:21", [
            ("user", "I graduated with a Business Administration degree."),
            ("assistant", "Congratulations on your Business Administration degree!"),
            ("user", "I also enjoy quiet watercolor painting on weekends."),
        ]),
        ("s2", "2023/06/03 (Sat) 10:00", [
            ("user", "Last Friday I adopted a black cat named Luna."),
            ("assistant", "Luna sounds lovely."),
            ("user", "I used to drink coffee but now I drink green tea."),
        ]),
    ]
    for session_id, stamp, turns in rows:
        sessions.append(Session(
            id=session_id,
            timestamp=stamp,
            session_index=len(sessions) + 1,
            turns=tuple(
                Turn(
                    id=f"{session_id}:{i}",
                    speaker=speaker,
                    text=text,
                    session_id=session_id,
                    turn_index=i,
                    timestamp=stamp,
                    has_answer=False,
                    metadata={"noise": i},
                )
                for i, (speaker, text) in enumerate(turns, start=1)
            ),
        ))
    return Conversation(id="synthetic", sessions=tuple(sessions), metadata={"private": "x"})


def question(text: str = "What degree did I graduate with?") -> EvalQuestion:
    return EvalQuestion(
        id="q",
        question=text,
        answer="gold",
        category="SH",
        raw_category=4,
        evidence_turn_ids=("s1:1",),
        benchmark="synthetic",
        is_abstention=False,
        metadata={"question_date": "2023/06/05 (Mon) 12:00", "secret": "label"},
    )


def test_morphological_rooter_and_multiscale_features():
    assert morphological_root("running") == "run"
    assert morphological_root("studies") == "study"
    assert morphological_root("moved") == "mov"
    assert morphological_root("cat") == "cat"
    fs = extract_features("I bought 3 copies of The Nightingale in New York.", speaker="Alice")
    assert "num:3" in fs.atoms
    assert "ent:new york" in fs.atoms
    assert "ent:alice" in fs.atoms
    assert any(atom.startswith("lex:") for atom in fs.atoms)
    assert any(atom.startswith("bi:") for atom in fs.atoms)


def test_timestamp_and_relative_calendar_resolution():
    dt = parse_timestamp("1:56 pm on 8 May, 2023")
    assert (dt.year, dt.month, dt.day, dt.hour) == (2023, 5, 8, 13)
    dt2 = parse_timestamp("2023/05/20 (Sat) 02:21")
    assert (dt2.year, dt2.month, dt2.day) == (2023, 5, 20)
    atoms = resolve_calendar_atoms("last Friday", "2023/05/20 (Sat) 02:21")
    assert "ymd:2023-05-19" in atoms
    explicit = resolve_calendar_atoms("April 10, 2022", None)
    assert "ymd:2022-04-10" in explicit
    assert temporal_query_intent("Which event happened first?")


def test_iso_time_single_relative_day_and_extreme_offsets():
    dt = parse_timestamp("2024-01-12T18:23:51+05:30")
    assert dt.isoformat() == "2024-01-12T18:23:51+05:30"
    assert parse_timestamp("2024-01-12T18:23:51Z").isoformat() == "2024-01-12T18:23:51+00:00"
    assert parse_timestamp("10001-01-01") is None
    atoms = resolve_calendar_atoms("It happened on 2024-02-29T13:00:00Z", None)
    assert {"ymd:2024-02-29", "ym:2024-02", "year:2024"} <= atoms
    atoms = resolve_calendar_atoms("day  before yesterday", dt)
    assert "ymd:2024-01-10" in atoms and "ymd:2024-01-11" not in atoms
    assert resolve_calendar_atoms("yesterday, last week, last month, last year", "0001-01-01") == frozenset()
    assert resolve_calendar_atoms("tomorrow, next week, next month, next year", "9999-12-31") == frozenset()
    assert resolve_calendar_atoms(f"{'9' * 5000} years ago, 9999999 years later", dt) == frozenset()


@pytest.mark.parametrize(("text", "expected"), [
    ("last summer", {"year:2022", "season:2022-summer"}),
    ("this spring", {"year:2023", "season:2023-spring"}),
    ("next fall", {"year:2024", "season:2024-autumn"}),
    ("autumn 2024", {"year:2024", "season:2024-autumn"}),
    ("last  night", {"ymd:2023-05-07"}),
    ("a couple weeks ago", {"ymd:2023-04-24"}),
    ("a couple of months ago", {"ym:2023-03"}),
    ("in three days", {"ymd:2023-05-11"}),
    ("2 weeks from now", {"ymd:2023-05-22"}),
    ("in two months", {"ym:2023-07"}),
    ("in 3 years", {"year:2026"}),
])
def test_calendar_atoms_for_seasons_and_durations(text, expected):
    assert expected <= resolve_calendar_atoms(text, "2023-05-08")


@pytest.mark.parametrize(("timestamp", "text", "expected"), [
    ("8 May, 2023", "Yesterday, the day before yesterday, or tomorrow.",
     "Yesterday [7 May 2023], the day before yesterday [6 May 2023], or tomorrow [9 May 2023]."),
    ("23 August, 2023", "last week, next week, last weekend",
     "last week [week before 23 August 2023], next week [week after 23 August 2023], "
     "last weekend [weekend before 23 August 2023]"),
    ("8 May, 2023", "last month, this month, next month, last year, next year",
     "last month [April 2023], this month [May 2023], next month [June 2023], last year [2022], next year [2024]"),
    ("8 May, 2023", "last Friday, last Monday, last Sunday",
     "last Friday [5 May 2023], last Monday [1 May 2023], last Sunday [7 May 2023]"),
    ("8 May, 2023", "two days ago, two weeks ago, two months ago, 2 years ago, a few days ago",
     "two days ago [6 May 2023], two weeks ago [24 April 2023], two months ago [March 2023], "
     "2 years ago [2021], a few days ago [around 5 May 2023]"),
    ("2024-03-01", "1 day ago, twenty-one days ago, thirty one days ago, last month",
     "1 day ago [29 February 2024], twenty-one days ago [9 February 2024], "
     "thirty one days ago [30 January 2024], last month [February 2024]"),
    ("31 December 2023", "tomorrow, next month", "tomorrow [1 January 2024], next month [January 2024]"),
    ("1 January 2024", "yesterday, last month, 3 months ago",
     "yesterday [31 December 2023], last month [December 2023], 3 months ago [October 2023]"),
    ("2023/05/08 (Mon) 10:00", "yesterday [7 May 2023], tomorrow (2023-05-09), next month [plans]",
     "yesterday [7 May 2023], tomorrow (2023-05-09), next month [June 2023] [plans]"),
    ("8 May, 2023", "yesterday's meeting, tomorrow (May 9, 2023), the last week of May",
     "yesterday's [7 May 2023] meeting, tomorrow (May 9, 2023), the last week of May"),
    ("2023-01-03", "last summer, this spring, next fall, last winter, this autumn",
     "last summer [summer 2022], this spring [spring 2023], next fall [fall 2024], "
     "last winter [winter 2022], this autumn [autumn 2023]"),
    ("2023-10-12", "last summer, this summer [summer 2023], next winter (winter 2024)",
     "last summer [summer 2022], this summer [summer 2023], next winter (winter 2024)"),
    ("2024-03-01", "last night, a couple weeks ago, a couple of months ago",
     "last night [29 February 2024], a couple weeks ago [around 16 February 2024], "
     "a couple of months ago [around January 2024]"),
    ("2023-12-30", "in 3 days, 2 weeks from now, In a month, in 2 years from now",
     "in 3 days [2 January 2024], 2 weeks from now [13 January 2024], In a month [January 2024], "
     "in 2 years from now [2025]"),
])
def test_inline_calendar_grounding_is_idempotent(timestamp, text, expected):
    assert annotate_relative_dates(text, timestamp) == expected
    assert annotate_relative_dates(expected, timestamp) == expected


@pytest.mark.parametrize(("timestamp", "text"), [
    (None, "today and yesterday"),
    ("31 February 2023", "yesterday"),
    ("10001-01-01", "tomorrow"),
    ("0001-01-01", "yesterday, last week, last month, last year, two days ago, two years ago"),
    ("9999-12-31", "tomorrow, next week, next month, next year"),
    ("8 May, 2023", f"{'9' * 5000} years ago, 0 days ago, 1.5 days ago, -3 days ago, "
                    "thirty two days ago, 1,001 days ago"),
    ("0001-01-01", "last spring, last night, a couple of months ago"),
    ("9999-12-31", "next summer, in 3 days, 2 weeks from now, in a month, in a year"),
    ("2023-05-08", "in 0 days, in 32 days, in 1.5 days from now, -3 weeks from now, "
                   "1,001 years from now, in a few days later"),
])
def test_inline_calendar_grounding_leaves_unresolvable_text_intact(timestamp, text):
    assert annotate_relative_dates(text, timestamp) == text


@pytest.mark.parametrize(("weekday", "rendered", "iso"), [
    ("mon", "15 May 2023", "2023-05-15"),
    ("tue", "16 May 2023", "2023-05-16"),
    ("tues", "16 May 2023", "2023-05-16"),
    ("wed", "17 May 2023", "2023-05-17"),
    ("thu", "18 May 2023", "2023-05-18"),
    ("thur", "18 May 2023", "2023-05-18"),
    ("thurs", "18 May 2023", "2023-05-18"),
    ("fri", "19 May 2023", "2023-05-19"),
    ("sat", "13 May 2023", "2023-05-13"),
    ("sun", "14 May 2023", "2023-05-14"),
])
def test_abbreviated_weekdays_resolve_identically_in_indexing_and_rendering(weekday, rendered, iso):
    timestamp = "2023/05/20 (Sat) 02:21"
    text = f"We met last {weekday}."
    assert annotate_relative_dates(text, timestamp) == f"We met last {weekday} [{rendered}]."
    assert f"ymd:{iso}" in resolve_calendar_atoms(text, timestamp)


def test_chrono_budgets_the_grounded_text_with_session_timestamp_fallback():
    turn = Turn(id="t1", speaker="Caroline", text="I went kayaking yesterday.", session_id="date", turn_index=1)
    session = Session(id="date", timestamp="8 May, 2023", turns=(turn,))
    conversation = Conversation(id="dated", sessions=(session,))
    counter = SimpleCounter()
    header = "[S1 2023-05-08]\n"
    expected = header + "Caroline: I went kayaking yesterday [7 May 2023]."
    raw_budget = counter.count(header + turn.display_text)
    annotated_budget = counter.count(expected)

    enough = retrieve_query(conversation, "When did Caroline go kayaking?", annotated_budget + 1, counter)
    non_temporal = retrieve_query(conversation, "Which sport did Caroline try?", annotated_budget + 1, counter)
    tight = retrieve_query(conversation, "When did Caroline go kayaking?", raw_budget + 1, counter)
    assert enough.rendered_context == expected
    assert enough.used_tokens == annotated_budget
    assert non_temporal.rendered_context == expected
    assert non_temporal.used_tokens == annotated_budget
    assert tight.retrieved_turn_ids == {"t1"}
    assert tight.rendered_context == header + turn.display_text
    assert tight.used_tokens == raw_budget
    assert enough.retrieved[0].turn.text == turn.text


def test_chrono_retrieves_relevant_turn_and_respects_exact_budget():
    conv = synthetic_conversation()
    counter = SimpleCounter()
    result = retrieve_query(conv, "What degree did I graduate with?", 24, counter)
    assert "s1:1" in result.retrieved_turn_ids
    assert result.used_tokens <= 24
    rendered = format_context(result)
    assert "[S1 2023-05-20]" in rendered
    assert counter.count(rendered) == result.used_tokens
    assert list(result.retrieved) == sorted(result.retrieved, key=lambda x: (x.turn.session_id, x.turn.turn_index))


def test_session_id_rename_preserves_context_and_turn_scores_bit_for_bit():
    conversation = synthetic_conversation()

    def rename(ids):
        return replace(conversation, sessions=tuple(
            replace(session, id=alias, turns=tuple(replace(turn, session_id=alias) for turn in session.turns))
            for session, alias in zip(conversation.sessions, ids)
        ))

    labelled = rename(("answer_gold_01", "distractor"))
    anonymized = rename((" \n任意 [new]", "☃" * 500))
    retriever = ChronoResonanceRetriever()
    counter = SimpleCounter()
    for budget in (24, 80):
        original = retriever.retrieve(labelled, question(), budget, counter)
        renamed = retriever.retrieve(anonymized, question(), budget, counter)
        assert original.retrieved and renamed.retrieved
        assert all(item.turn.session_id in {session.id for session in anonymized.sessions} for item in renamed.retrieved)
        assert [item.turn.id for item in original.retrieved] == [item.turn.id for item in renamed.retrieved]
        assert [struct.pack("!d", item.score) for item in original.retrieved] == [struct.pack("!d", item.score) for item in renamed.retrieved]
        assert format_context(original) == format_context(renamed)
        assert "answer_gold_01" not in format_context(original)
        assert counter.count(format_context(original)) == original.used_tokens == renamed.used_tokens <= budget
    assert "Last Friday [2 June 2023]" in format_context(original)


def compact_conversation() -> Conversation:
    sessions = []
    for session_pos in range(4):
        session_id = f"episode-{session_pos}"
        turns = tuple(
            Turn(
                id=f"{session_id}:{i}",
                speaker="user" if i % 2 else "assistant",
                text=f"maple trail field trip part-{i}",
                session_id=session_id,
                turn_index=i,
            )
            for i in range(1, 5)
        )
        sessions.append(Session(id=session_id, turns=turns))
    return Conversation(id="compact", sessions=tuple(sessions))


def compact_wave() -> WavefrontResult:
    strengths = [(2, 80), (6, 60), (10, 40), (14, 12), (15, 11), (13, 10)]
    return WavefrontResult(
        turns=[ScoredTurn(i, score, score, 0, 0, 0, 0, {}, {}, {}, {}) for i, score in strengths],
        query_weights={}, bridge_weights={},
        temporal_query=False, preference_query=False, state_query=False, multi_anchor_query=True,
        first_person_query=False, assistant_recall_query=False, query_temporal_atoms=frozenset(),
    )


def temporal_wave(turn_count: int) -> WavefrontResult:
    return WavefrontResult(
        turns=[ScoredTurn(i, 100 - i, 100 - i, 0, 0, 0, 0, {}, {}, {}, {}) for i in range(turn_count)],
        query_weights={}, bridge_weights={},
        temporal_query=True, preference_query=False, state_query=False, multi_anchor_query=False,
        first_person_query=False, assistant_recall_query=False, query_temporal_atoms=frozenset(),
    )


def tight_temporal_conversation(session_lengths: tuple[int, ...]) -> Conversation:
    sessions = []
    global_pos = 0
    for session_pos, length in enumerate(session_lengths):
        session_id = f"tight-{session_pos}"
        turns = []
        for turn_pos in range(length):
            text = (
                "I went kayaking yesterday." if global_pos == 0
                else f"filler conversation turn number {global_pos} with plain words"
            )
            turns.append(Turn(
                id=f"{session_id}:{turn_pos + 1}", speaker="user", text=text,
                session_id=session_id, turn_index=turn_pos + 1, timestamp="8 May, 2023",
            ))
            global_pos += 1
        sessions.append(Session(id=session_id, timestamp="8 May, 2023", turns=tuple(turns)))
    return Conversation(id="tight-temporal", sessions=tuple(sessions))


def packed_at_ungrounded_capacity(conversation: Conversation):
    index = build_conversation_index(conversation)
    counter = SimpleCounter()
    selected = list(range(index.turn_count))
    context = render_context(index, selected)
    budget = counter.count(context)
    wave = temporal_wave(index.turn_count)
    packed = PackedContext(selected, {item.index: item for item in wave.turns}, context, budget)
    return index, counter, packed, budget


def test_sparse_full_budget_temporal_query_trims_tail_to_ground_top_evidence():
    index, counter, packed, budget = packed_at_ungrounded_capacity(tight_temporal_conversation((16,)))
    packed = _ground_selected_context(index, packed, budget, counter, allow_tail_trim=True, span_cap=None)
    victims = set(range(index.turn_count)) - set(packed.selected_indices)
    assert "yesterday [7 May 2023]" in packed.context
    assert victims and min(victims) >= 12
    assert counter.count(packed.context) == packed.used_tokens <= budget


def test_compact_full_budget_temporal_query_trims_edge_without_intra_window_gaps():
    index, counter, packed, budget = packed_at_ungrounded_capacity(tight_temporal_conversation((4, 4, 4, 4)))
    packed = _ground_selected_context(index, packed, budget, counter, allow_tail_trim=True, span_cap=budget)
    victims = set(range(index.turn_count)) - set(packed.selected_indices)
    assert "yesterday [7 May 2023]" in packed.context
    assert victims and min(victims) >= 12
    assert "\n...\n" not in packed.context
    assert counter.count(packed.context) == packed.used_tokens <= budget


def test_compact_grounding_releases_span_capacity_in_the_target_session():
    index, counter, packed, budget = packed_at_ungrounded_capacity(tight_temporal_conversation((4, 4, 4, 4)))
    packed.scored_turns[3].score = 0
    span_cap = counter.count(render_context(index, [0, 1, 2, 3]))
    packed = _ground_selected_context(index, packed, budget + 20, counter, allow_tail_trim=True, span_cap=span_cap)
    assert "yesterday [7 May 2023]" in packed.context
    assert set(packed.selected_indices) == set(range(index.turn_count)) - {3}
    assert "\n...\n" not in packed.context
    assert counter.count(packed.context.split("\n\n")[0]) <= span_cap


def test_full_budget_non_temporal_query_does_not_sacrifice_evidence_for_dates():
    index, counter, packed, budget = packed_at_ungrounded_capacity(tight_temporal_conversation((16,)))
    packed = _ground_selected_context(index, packed, budget, counter, allow_tail_trim=False, span_cap=None)
    assert set(packed.selected_indices) == set(range(index.turn_count))
    assert counter.count(packed.context) == packed.used_tokens <= budget


def test_compact_episodes_restore_unscored_turns_in_resonant_sessions():
    index = build_conversation_index(compact_conversation())
    counter = ScaledCounter(11)
    packed = pack_wavefront(index, compact_wave(), 1100, counter)
    assert set(range(12)) <= set(packed.selected_indices)
    assert "\n...\n" not in packed.context
    assert counter.count(packed.context) == packed.used_tokens <= 1100


def test_compact_arcs_charge_inline_dates_to_both_token_limits():
    base = compact_conversation()
    conversation = replace(base, sessions=tuple(
        replace(session, timestamp="8 May, 2023", turns=tuple(
            replace(turn, text="maple trail tomorrow") for turn in session.turns
        ))
        for session in base.sessions
    ))
    index = build_conversation_index(conversation)
    counter = ScaledCounter(14)
    packed = pack_wavefront(index, compact_wave(), 1106, counter)
    blocks = packed.context.split("\n\n")
    assert "tomorrow [9 May 2023]" in packed.context
    assert max(map(counter.count, blocks)) <= 320
    assert "\n...\n" not in packed.context
    assert counter.count(packed.context) == packed.used_tokens <= 1106


def test_compact_episode_falls_back_to_contiguous_window_around_best_turn():
    index = build_conversation_index(compact_conversation())
    counter = ScaledCounter(10)
    packed = pack_wavefront(index, compact_wave(), 1070, counter)
    assert set(packed.selected_indices) == set(range(12)) | {14, 15}
    assert packed.context == render_context(index, [*range(12), 14, 15])
    assert "\n...\n" not in packed.context
    assert counter.count(packed.context) == packed.used_tokens <= 1070


def test_compact_episode_limits_long_arcs_and_keeps_short_sessions_whole():
    base = compact_conversation()
    sessions = []
    for pos in range(6):
        session = base.sessions[pos % len(base.sessions)]
        session_id = f"episode-{pos}"
        turns = tuple(
            replace(session.turns[i % 4], id=f"{session_id}:{i}", session_id=session_id, turn_index=i,
                    text="maple trail " * 25)
            for i in range(30 if pos == 0 else 5)
        )
        sessions.append(replace(session, id=session_id, turns=turns))
    index = build_conversation_index(replace(base, sessions=tuple(sessions)))
    wave = replace(compact_wave(), turns=[
        ScoredTurn(i, score, score, 0, 0, 0, 0, {}, {}, {}, {})
        for i, score in [(15, 80), (33, 60), (38, 40), (43, 30), (48, 20), (53, 10)]
    ])
    counter = SimpleCounter()
    packed = pack_wavefront(index, wave, 2500, counter)
    first_arc = sorted(i for i in packed.selected_indices if i < 30)
    assert 15 in first_arc
    assert len(first_arc) > 1
    assert first_arc == list(range(first_arc[0], first_arc[-1] + 1))
    assert counter.count(render_context(index, first_arc)) <= 312
    assert set(range(30, 35)) <= set(packed.selected_indices)
    assert "\n...\n" not in packed.context
    assert counter.count(packed.context) == packed.used_tokens <= 2500


def test_tight_budget_keeps_excerpts_contiguous_in_sessions_with_many_short_turns():
    conversation = tight_temporal_conversation((20,) * 8)
    conversation = replace(conversation, sessions=tuple(
        replace(session, turns=tuple(replace(turn, text="short dialogue " * 17) for turn in session.turns))
        for session in conversation.sessions
    ))
    index = build_conversation_index(conversation)
    anchors = [pos * 20 + offset for pos in range(8) for offset in (4, 15)]
    wave = replace(temporal_wave(index.turn_count), temporal_query=False, turns=[
        ScoredTurn(i, 100 - rank, 100 - rank, 0, 0, 0, 0, {}, {}, {}, {})
        for rank, i in enumerate(anchors)
    ])
    counter = SimpleCounter()
    packed = pack_wavefront(index, wave, 2500, counter)
    assert set(anchors[::2]) <= set(packed.selected_indices)
    assert len(packed.selected_indices) > len(anchors)
    assert "\n\n[Session 1 excerpt]\n" in render_context(index, [4, 15], separate_excerpts=True)
    assert "\n...\n" not in packed.context
    assert counter.count(packed.context) == packed.used_tokens <= 2500


def test_compact_episode_invariance_under_session_id_anonymization():
    conversation = compact_conversation()
    anonymized = replace(conversation, sessions=tuple(
        replace(session, id=alias, turns=tuple(
            replace(turn, id=f"{alias}:{turn.turn_index}", session_id=alias)
            for turn in session.turns
        ))
        for session, alias in zip(conversation.sessions, ("任意" * 300, "[]\n", "x", "id/3"))
    ))
    retriever = ChronoResonanceRetriever()
    counter = SimpleCounter()
    query = question("What did we say about the maple trail field trip?")
    original = retriever.retrieve(conversation, query, 107, counter)
    renamed = retriever.retrieve(anonymized, query, 107, counter)
    positions = (
        {session.id: pos for pos, session in enumerate(conv.sessions)}
        for conv in (conversation, anonymized)
    )
    original_positions, renamed_positions = positions
    assert original.retrieved and original.used_tokens == renamed.used_tokens <= 107
    assert "\n...\n" not in format_context(original)
    assert format_context(original) == format_context(renamed)
    assert [
        (original_positions[item.turn.session_id], item.turn.turn_index, struct.pack("!d", item.score), item.rank)
        for item in original.retrieved
    ] == [
        (renamed_positions[item.turn.session_id], item.turn.turn_index, struct.pack("!d", item.score), item.rank)
        for item in renamed.retrieved
    ]


def test_tight_budget_spends_capacity_on_evidence_before_unscored_gaps():
    base = synthetic_conversation()
    first, second = base.sessions
    rows = ["top evidence", "long " * 310, "long " * 310, "some evidence", "here is what I meant earlier", "more evidence"]
    first = replace(first, turns=tuple(
        replace(first.turns[0], id=f"a{i}", turn_index=i, text=line)
        for i, line in enumerate(rows, start=1)
    ))
    second = replace(second, turns=(replace(second.turns[0], text="other weaker independent evidence"),))
    index = build_conversation_index(replace(base, sessions=(first, second)))
    wave = WavefrontResult(
        turns=[
            ScoredTurn(i, score, score, 0, 0, 0, 0, coverage, {}, {}, {})
            for i, score, coverage in [(0, 100, {"x": 1}), (6, 16, {}), (3, 10, {"y": 1}), (5, 10, {"z": 1})]
        ],
        query_weights={"x": 1, "y": 1, "z": 1}, bridge_weights={},
        temporal_query=False, preference_query=False, state_query=False, multi_anchor_query=True,
        first_person_query=False, assistant_recall_query=False, query_temporal_atoms=frozenset(),
    )
    counter = SimpleCounter()
    packed = pack_wavefront(index, wave, 29, counter)
    assert set(packed.selected_indices) == {0, 3, 5, 6}
    assert packed.context.splitlines() == [
        "[S1 2023-05-20]", "U: top evidence", "U: some evidence", "U: more evidence",
        "", "[S2 2023-06-03]", "U: other weaker independent evidence",
    ]
    assert counter.count(packed.context) == packed.used_tokens <= 29


def test_cache_refreshes_same_length_edit_and_recomputes_costs_for_other_backend():
    class WordCounter(SimpleCounter):
        backend = "words"

    class CharacterCounter:
        backend = "characters"

        def count(self, text):
            return len(text)

    conversation = synthetic_conversation()
    session = conversation.sessions[0]
    original = session.turns[1]
    changed = replace(original, text="Z" * len(original.text))
    edited = replace(conversation, sessions=(replace(session, turns=(session.turns[0], changed, session.turns[2])), conversation.sessions[1]))
    retriever = ChronoResonanceRetriever()
    words, chars = WordCounter(), CharacterCounter()
    query = question()
    before = retriever.retrieve(conversation, query, 100, words)
    after = retriever.retrieve(edited, query, 100, words)
    assert before.retrieved_turn_ids == after.retrieved_turn_ids
    assert changed.text in format_context(after) and original.text in format_context(before)
    char_result = retriever.retrieve(edited, query, 100, chars)
    assert session.turns[0].id in char_result.retrieved_turn_ids
    assert char_result != after
    assert chars.count(format_context(char_result)) == char_result.used_tokens <= 100
    assert retriever.retrieve(edited, query, 100, words) == after
    assert retriever.retrieve(edited, question("  \t"), 100, words).used_tokens == 0


def test_chrono_adapter_uses_only_question_text_and_question_date():
    conv = synthetic_conversation()
    counter = SimpleCounter()
    retriever = ChronoResonanceRetriever()
    q1 = question()
    q2 = replace(
        q1,
        answer="completely different label",
        category="KU",
        raw_category="knowledge-update",
        evidence_turn_ids=("s2:3",),
        benchmark="other",
        is_abstention=True,
        metadata={"question_date": q1.metadata["question_date"], "random": "noise"},
    )
    r1 = retriever.retrieve(conv, q1, 60, counter)
    r2 = retriever.retrieve(conv, q2, 60, counter)
    assert [x.turn.id for x in r1.retrieved] == [x.turn.id for x in r2.retrieved]
    assert [x.score for x in r1.retrieved] == [x.score for x in r2.retrieved]
    assert r1.used_tokens == r2.used_tokens


def test_anti_leakage_turn_and_conversation_metadata_randomized():
    rng = random.Random(1337)
    base = synthetic_conversation()
    randomized_sessions = []
    for session in base.sessions:
        turns = []
        for turn in session.turns:
            turns.append(replace(
                turn,
                has_answer=rng.choice([None, False, True]),
                metadata={"random": rng.random(), "evidence": "fake", "answer": "fake"},
            ))
        randomized_sessions.append(replace(session, turns=tuple(turns), metadata={"random": rng.random()}))
    randomized = Conversation(
        id=base.id,
        sessions=tuple(randomized_sessions),
        metadata={"random": rng.random(), "answer_session_ids": ("fake",)},
    )
    counter = SimpleCounter()
    query = "What degree did I graduate with?"
    # Clear the structural cache so this equality check exercises the full index path.
    cache = ConversationIndexCache()
    import memsearch.engine.chrono_resonance as cr
    old_cache = cr._DEFAULT_CACHE
    cr._DEFAULT_CACHE = cache
    try:
        a = retrieve_query(base, query, 80, counter, query_time="2023/06/05")
        cache.clear()
        b = retrieve_query(randomized, query, 80, counter, query_time="2023/06/05")
    finally:
        cr._DEFAULT_CACHE = old_cache
    assert [x.turn.id for x in a.retrieved] == [x.turn.id for x in b.retrieved]
    assert [x.score for x in a.retrieved] == [x.score for x in b.retrieved]
    assert a.used_tokens == b.used_tokens


def test_engine_source_contains_no_labels_or_forbidden_ir_dependencies():
    root = Path(__file__).resolve().parents[1] / "src" / "memsearch" / "engine"
    source = "\n".join(path.read_text() for path in root.glob("*.py"))
    forbidden = [
        "evidence_turn_ids", "raw_category", "question.category", "question.answer",
        "is_abstention", "has_answer", "bm25_baseline", "BM25Index", "tf-idf",
        "cosine_similarity", "PageRank", "rank fusion", "1/(k+rank)",
    ]
    for needle in forbidden:
        assert needle not in source


def diffusion_conversation() -> Conversation:
    turns = [
        ("user", "Zephyr quartz anchored the first exchange."),
        ("assistant", "A plain reply without extra detail."),
        ("user", "A brief followup continues the thread."),
        ("assistant", "More ordinary discussion keeps moving."),
        ("user", "Still more ordinary discussion here."),
        ("assistant", "Another ordinary line in the middle."),
        ("user", "Yet another ordinary line farther away."),
        ("assistant", "The farthest ordinary line closes things."),
    ]
    session = Session(
        id="diffusion",
        timestamp="2023/07/01 (Sat) 10:00",
        session_index=1,
        turns=tuple(
            Turn(
                id=f"diffusion:{i}",
                speaker=speaker,
                text=text,
                session_id="diffusion",
                turn_index=i,
                timestamp="2023/07/01 (Sat) 10:00",
            )
            for i, (speaker, text) in enumerate(turns, start=1)
        ),
    )
    return Conversation(id="diffusion-conv", sessions=(session,))


def test_derivational_prefix_atoms_are_extracted_for_long_content_words():
    fs = extract_features("Photography feels meaningful.")
    assert "lex:photography" in fs.atoms
    assert "pre:photo" in fs.atoms


def test_sentence_initial_stopwords_are_not_named_entities():
    fs = extract_features("Been there before. Time flies when life feels meaningful.")
    assert "ent:been" not in fs.atoms
    assert "ent:time" not in fs.atoms


def test_conversation_index_precomputes_positions_adjacency_and_postings():
    from memsearch.engine.features import build_conversation_index

    index = build_conversation_index(synthetic_conversation())
    assert index.turn_pos_in_session[0] == 0
    assert index.turn_pos_in_session[3] == 0
    assert index.postings["ent:luna"] == (3, 4)
    assert index.adjacent_atoms[0] == frozenset(index.records[1].features.atoms)


def test_episodic_kernel_diffusion_lifts_nearby_exchange_turns():
    from memsearch.engine.features import build_conversation_index
    from memsearch.engine.wavefront import score_wavefront

    index = build_conversation_index(diffusion_conversation())
    wave = score_wavefront(index, "zephyr quartz")
    scores = {item.index: item.score for item in wave.turns}
    assert scores[2] > scores[6]
    assert scores[1] > scores[6]


def test_preference_persona_turn_has_additive_resonance_without_lexical_match():
    from memsearch.engine.features import build_conversation_index
    from memsearch.engine.wavefront import score_wavefront

    session = Session(
        id="persona",
        timestamp="2023/07/01 (Sat) 10:00",
        session_index=1,
        turns=(
            Turn(id="persona:1", speaker="user", text="I love watercolor painting.", session_id="persona", turn_index=1, timestamp="2023/07/01 (Sat) 10:00"),
            Turn(id="persona:2", speaker="assistant", text="That sounds peaceful.", session_id="persona", turn_index=2, timestamp="2023/07/01 (Sat) 10:00"),
        ),
    )
    from memsearch.engine.stance import persona_density, state_update_signal

    index = build_conversation_index(
        Conversation(id="persona-conv", sessions=(session,)),
        stance_functions=(persona_density, state_update_signal),
    )
    wave = score_wavefront(index, "What hobbies would I enjoy?")
    scores = {item.index: item.score for item in wave.turns}
    assert scores[0] > 0.0
    assert scores[0] > scores[1]


def test_token_session_saturation_is_smooth_and_budget_normalized():
    from memsearch.engine.packer import token_session_saturation

    compact = token_session_saturation(120.0, 4500)
    medium = token_session_saturation(630.0, 4500)
    bloated = token_session_saturation(2000.0, 4500)
    assert 0.85 < compact < 1.0
    assert medium == pytest.approx(0.5)
    assert 0.0 < bloated < medium


def test_bridge_pulse_spills_into_immediate_exchange_neighbors():
    from memsearch.engine.features import build_conversation_index
    from memsearch.engine.wavefront import score_wavefront

    rows = [
        ("s1", [
            ("user", "Alpha started this exchange."),
            ("assistant", "The lumen clue matters here."),
            ("user", "A concise answer continues without repeating the clue."),
        ]),
        ("s2", [
            ("user", "A separate mention of lumen elsewhere."),
        ]),
    ]
    sessions = []
    for session_id, speaker_texts in rows:
        sessions.append(Session(
            id=session_id,
            timestamp="2023/07/01 (Sat) 10:00",
            session_index=len(sessions) + 1,
            turns=tuple(
                Turn(id=f"{session_id}:{i}", speaker=speaker, text=text, session_id=session_id, turn_index=i, timestamp="2023/07/01 (Sat) 10:00")
                for i, (speaker, text) in enumerate(speaker_texts, start=1)
            ),
        ))
    index = build_conversation_index(Conversation(id="bridge-spill", sessions=tuple(sessions)))
    wave = score_wavefront(index, "alpha")
    target = next(item for item in wave.turns if item.index == 2)
    assert "lex:lumen" in target.bridge_coverage


def test_this_weekday_resolution_is_identical_for_indexing_and_rendering():
    timestamp = "2023/05/08 (Mon) 10:00"
    annotated = annotate_relative_dates("this Wednesday", timestamp)
    assert annotated == "this Wednesday [10 May 2023]"
    atoms = resolve_calendar_atoms("this Wednesday", timestamp)
    assert "ymd:2023-05-10" in atoms
    assert "ymd:2023-05-03" not in atoms


def test_cached_index_scores_are_bit_identical_with_long_assistant_turn():
    long_reply = "detailed reflective response " * 150
    session = Session(
        id="cache-long",
        timestamp="2023/07/01 (Sat) 10:00",
        session_index=1,
        turns=(
            Turn(id="cache-long:1", speaker="user", text="I adore ultramarine astronomy notebooks.", session_id="cache-long", turn_index=1, timestamp="2023/07/01 (Sat) 10:00"),
            Turn(id="cache-long:2", speaker="assistant", text=long_reply, session_id="cache-long", turn_index=2, timestamp="2023/07/01 (Sat) 10:00"),
            Turn(id="cache-long:3", speaker="user", text="Thanks, that helps me think it through.", session_id="cache-long", turn_index=3, timestamp="2023/07/01 (Sat) 10:00"),
        ),
    )
    conversation = Conversation(id="cache-long-conversation", sessions=(session,))
    retriever = ChronoResonanceRetriever()
    counter = SimpleCounter()
    query = question("What astronomy notebooks do I adore?")

    cold = retriever.retrieve(conversation, query, 5000, counter)
    cached = retriever.retrieve(conversation, query, 5000, counter)

    def comparable(result):
        return (
            result.used_tokens,
            result.rendered_context,
            [(item.turn.id, struct.pack("!d", item.score), item.rank) for item in result.retrieved],
        )

    assert comparable(cached) == comparable(cold)


@pytest.fixture(params=["o200k", "qwen3"])
def exact_counter(request):
    try:
        counter = TokenCounter(tokenizer=request.param)
    except ValueError as error:
        pytest.skip(str(error))
    if counter.backend == "regex-unicode-fallback":
        pytest.skip("install the o200k tokenizer for exact counts")
    return counter


@pytest.mark.parametrize("budget", [500, 1000])
def test_tight_budget_preserves_source_sentences_and_a_short_reply(exact_counter, budget):
    answer = "I bought the cobalt bicycle at the Riverside repair shop near Union Station."
    long_text = (
        "It was a bright and sunny morning with several friends visiting from out of town. "
        "We talked about the garden and planned a picnic before getting in the car. "
        + answer +
        " We stopped for lunch before heading home to plant some rosemary by the garden wall."
    )
    turns = (
        Turn("a", "Caroline", long_text, "private/one", 1),
        Turn("b", "Caroline", "I kept it.", "private/one", 2),
        Turn("empty", "Caroline", "……", "private/one", 3),
    )
    conv = Conversation("test-source", (Session("private/one", turns, "8 May, 2023"),))
    result = retrieve_query(conv, "Where did Caroline buy the cobalt bicycle?", budget, exact_counter)
    lines = result.rendered_context.splitlines()
    assert lines[0] == "[S1 2023-05-08]"
    assert lines[-1] == "Caroline: I kept it."
    extracted = lines[1].removeprefix("Caroline: ")
    assert "cobalt bicycle" in extracted and extracted in long_text and extracted != long_text
    assert exact_counter.count(extracted) >= 10
    assert result.retrieved_turn_ids == {"a", "b"}
    assert result.retrieved[0].turn is turns[0]
    assert exact_counter.count(result.rendered_context) == result.used_tokens <= budget


@pytest.mark.parametrize("caption", ["[Photo: blue ceramic vase]", "[shared blue ceramic vase]"])
def test_tight_caption_is_removed_only_without_atom_overlap(caption):
    counter = SimpleCounter()
    text = "I brought my new tripod to the studio for the afternoon. " + caption
    turn = Turn("t", "Pat", text, "internal", 1)
    conv = Conversation("caption", (Session("internal", (turn,)),))
    unneeded = retrieve_query(conv, "Where did Pat bring the tripod?", 500, counter)
    needed = retrieve_query(conv, "What blue ceramic vase did Pat share?", 500, counter)
    assert unneeded.rendered_context == "[S1]\nPat: " + text.removesuffix(caption).rstrip()
    assert needed.rendered_context == "[S1]\nPat: " + text


def test_500tok_keeps_word_aligned_assistant_answer_and_is_id_invariant(exact_counter):
    prompt = "Can you recommend a recipe for lentil stew using the pressure cooker?"
    advice = "For lentil stew, simmer the onions, cumin and lentils for exactly thirteen minutes"
    reply = (
        "The vegetables can be prepared using a clean board and a sharp knife " * 18
        + advice
        + " before releasing the steam and adding the lemon juice for a brighter flavor"
        + " while the rest of dinner stays warm on the counter" * 18
        + "."
    )
    session = Session("answer-labelled-id", (
        Turn("prompt", "user", prompt, "answer-labelled-id", 1),
        Turn("reply", "assistant", reply, "answer-labelled-id", 2),
    ), "2023-09-12")
    others = tuple(Session(f"distractor-{i}", (
        Turn(f"noise-{i}", "assistant", "Other recipes use beans and rice for dinner with friends. " * 13,
             f"distractor-{i}", 1),
    ), "2023-09-11") for i in range(26))
    conv = Conversation("word-window", (*others, session))
    renamed = replace(conv, sessions=tuple(
        replace(s, id=f"\n 山 {i} [changed]", turns=tuple(
            replace(t, id=f"turn-{i}/{t.turn_index}", session_id=f"\n 山 {i} [changed]") for t in s.turns
        ))
        for i, s in enumerate(conv.sessions)
    ))
    query = "In the pressure cooker recipe you recommended, how long should I cook the lentil stew?"
    result = retrieve_query(conv, query, 500, exact_counter)
    alternate = retrieve_query(renamed, query, 500, exact_counter)
    assert "reply" in result.retrieved_turn_ids
    body = next(line[3:] for line in result.rendered_context.splitlines() if "lentil" in line and line.startswith("A: "))
    assert body in reply and body != reply
    start = reply.index(body)
    end = start + len(body)
    assert start == 0 or reply[start - 1].isspace()
    assert end == len(reply) or reply[end].isspace()
    assert 10 <= exact_counter.count(body) <= 40
    assert "[S27 2023-09-12]" in result.rendered_context
    assert result.rendered_context == alternate.rendered_context
    assert exact_counter.count(result.rendered_context) == result.used_tokens == alternate.used_tokens <= 500
    original_scores = [(item.rank, struct.pack("!d", item.score)) for item in result.retrieved]
    assert original_scores == [(item.rank, struct.pack("!d", item.score)) for item in alternate.retrieved]


def wide_snapshot(budget, long_sessions):
    base = tight_temporal_conversation((24,) * 8 if long_sessions else (6,) * 8)
    conv = replace(base, sessions=tuple(
        replace(s, turns=tuple(
            replace(t, text=t.text + (
                " I planted maple trees by the river and walked the maple trail yesterday."
                if t.turn_index % 7 == 1 else " We had a long talk about gardening and wildlife." * 5
            ))
            for t in s.turns
        ))
        for s in base.sessions
    ))
    result = retrieve_query(conv, "When did I walk the maple trail by the river?", budget, SimpleCounter())
    scores = tuple((r.turn.id, struct.pack("!d", r.score).hex(), r.rank, r.unit_id, r.unit) for r in result.retrieved)
    return sha256(repr((result.used_tokens, result.rendered_context, scores)).encode()).hexdigest()


@pytest.mark.parametrize(("budget", "long_sessions", "expected"), [
    (1001, False, "fd839fafebe44afdd078b5f2a5287f761c17c147003bc79db0166a4e5c4e9447"),
    (2500, False, "6d7a821b59a0848e1da7be9107189d05b6864d256a8bfd52de243a13768227ea"),
    (2500, True, "7525dddc8b1ebd05d1c4782e9e70193ec6df594d40ae38d8c0bfb69f5a2a0028"),
    (4500, False, "6d7a821b59a0848e1da7be9107189d05b6864d256a8bfd52de243a13768227ea"),
    (4500, True, "f241b73dc28925fb143d5af27f2969aea87ad494937e0475981f6d0f06d48642"),
])
def test_wide_budget_matches_bb31359(budget, long_sessions, expected):
    assert wide_snapshot(budget, long_sessions) == expected


def test_500tok_couples_prompt_to_answer_without_lexical_overlap():
    turns = (
        Turn("p", "user", "What pre-race warm-up should I use for a marathon?", "s", 1),
        Turn("a", "assistant", "Start with eight minutes of brisk movement, then gradually increase the pace.", "s", 2),
    )
    distractors = tuple(Session(f"noise-{i}", (
        Turn(f"n{i}", "user", "Those marathon street closures caused delays and heavy traffic across the city.",
             f"noise-{i}", 1),
    )) for i in range(40))
    conv = Conversation("coupled-answer", (*distractors, Session("s", turns)))
    result = retrieve_query(conv, "What did you recommend for my pre-race warm-up before the marathon?", 500, SimpleCounter())
    assert {"p", "a"} <= result.retrieved_turn_ids
    assert "A: " + turns[1].text in result.rendered_context
