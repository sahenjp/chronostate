from __future__ import annotations

import re
from pathlib import Path

from memsearch.engine.anticipation import (
    TRIGGER_LEXEMES,
    active_query_triggers,
    add_trigger_atoms,
    has_anticipation_cue,
    prior_trigger_families,
    trigger_atoms_from_features,
)
from memsearch.engine.cooccur import associative_query_weights
from memsearch.engine.features import build_conversation_index, extract_features
from memsearch.engine.field import weighted_query_atoms
from memsearch.types import Conversation, Session, Turn


def test_trigger_inventory_is_universal_and_covers_expected_families():
    assert len(TRIGGER_LEXEMES) == 16
    assert {
        "art_craft", "outdoor_nature", "fitness_sport", "food_diet", "pets_animals",
        "family_rel", "career_edu", "books_media", "music_perf", "travel_place",
        "tech_gaming", "charity_comm", "fashion_style", "finance_buy", "health_med",
        "values_traits",
    } == set(TRIGGER_LEXEMES)
    forbidden = re.compile(r"caroline|melanie|locomo|longmemeval|benchmark|dataset", re.I)
    serialized = repr(TRIGGER_LEXEMES)
    assert not forbidden.search(serialized)


def test_triggers_normalize_inflections_and_emphasize_personal_statements():
    plain = trigger_atoms_from_features(extract_features("Painting and hiking were discussed."))
    personal = trigger_atoms_from_features(
        extract_features("I love painting and hiking with my dog."),
        persona_density=0.5,
        self_utterance=True,
    )
    assert plain["trig:art_craft"] >= 1
    assert plain["trig:outdoor_nature"] >= 1
    assert personal["trig:art_craft"] > plain["trig:art_craft"]
    assert "trig:pets_animals" in personal


def test_query_trigger_channel_is_strictly_gated():
    turn = Turn("t", "user", "I enjoy watercolor painting in the studio.", "s", 1)
    index = build_conversation_index(Conversation("c", (Session("s", (turn,)),)))
    exact = extract_features("Where did I paint the watercolor?")
    assert exact.atoms
    # Direct lexical coverage is high and there is no associative cue.
    inactive, cue, coverage = active_query_triggers(exact, index, query_text="Where did I paint the watercolor?")
    assert not inactive and not cue and coverage > 0.25

    associative = extract_features("What activities would I enjoy?")
    active, cue, _coverage = active_query_triggers(associative, index, query_text="What activities would I enjoy?")
    assert cue and active
    assert "trig:art_craft" in active  # broad forward activity prior
    assert "trig:outdoor_nature" in active

    unseen = extract_features("What watercolor present would be suitable?")
    active, cue, coverage = active_query_triggers(unseen, index, query_text="What watercolor present would be suitable?")
    assert cue and "trig:art_craft" in active


def test_abstract_universal_cues_map_to_concept_families():
    assert "art_craft" in prior_trigger_families("What activities does she enjoy?")
    assert "family_rel" in prior_trigger_families("What is his relationship status?")
    assert "values_traits" in prior_trigger_families("What kind of person is she?")
    assert has_anticipation_cue("What gift would they like?")


def test_indexing_emits_weighted_trigger_atoms_without_external_inputs():
    turns = (
        Turn("a", "user", "I love watercolor painting and hiking.", "s", 1),
        Turn("b", "assistant", "Painting and hiking sound restorative.", "s", 2),
    )
    index = build_conversation_index(Conversation("c", (Session("s", turns),)))
    assert index.df_turn["trig:art_craft"] == 2
    first = index.records[0].features.atoms["trig:art_craft"]
    second = index.records[1].features.atoms["trig:art_craft"]
    assert first > second


def _association_conversation() -> Conversation:
    sessions = []
    for pos in range(1, 7):
        sid = f"s{pos}"
        if pos <= 2:
            text = "Zircon quartz."
        else:
            text = "A separate neutral note about ordinary plans."
        sessions.append(Session(sid, (
            Turn(f"{sid}:1", "user", text, sid, 1),
            Turn(f"{sid}:2", "assistant", "A plain acknowledgement.", sid, 2),
            Turn(f"{sid}:3", "user", "Unrelated everyday chatter continues.", sid, 3),
            Turn(f"{sid}:4", "assistant", "Another plain acknowledgement.", sid, 4),
            Turn(f"{sid}:5", "user", "The exchange ends quietly.", sid, 5),
        )))
    return Conversation("associations", tuple(sessions))


def test_cooccurrence_field_is_corpus_induced_bounded_and_deterministic():
    index = build_conversation_index(_association_conversation())
    field = index.cooccurrence_field
    assert field is not None and field.episode_count == index.turn_count
    neighbors = field.neighbors.get("lex:zircon", ())
    assert neighbors
    assert len(neighbors) <= 8
    assert all(pmi >= 1.5 for _atom, pmi in neighbors)
    assert any(atom == "lex:quartz" for atom, _pmi in neighbors)

    query_weights = weighted_query_atoms(extract_features("zircon"), index)
    projected = associative_query_weights(index, query_weights)
    assert projected
    assert sum(projected.values()) <= 0.28 * sum(query_weights.values()) + 1e-9
    assert "lex:zircon" not in projected


def test_engine_source_has_no_dataset_specific_trigger_rules():
    root = Path(__file__).resolve().parents[1] / "src" / "memsearch" / "engine"
    source = "\n".join(path.read_text() for path in root.glob("*.py"))
    assert not re.search(r"caroline|melanie|locomo|longmemeval", source, re.I)
