"""Compile sparse, chronological chains of competing observations of a fact."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone

from memsearch.engine.features import ConversationIndex, extract_features, normalize_number, normalize_space
from memsearch.engine.field import DirectField
from memsearch.engine.temporal import parse_timestamp

_CLAUSES = re.compile(r"(?<=[.!?;])\s+|(?<=[。！？；])\s*|\n+")
_ASSIGNMENT = re.compile(r"(?P<key>[^:=→⇒?？]{2,64}?)\s*(?:[:：=→⇒]|は)\s*(?P<value>[^:=→⇒?？]{1,64})")
_MEASUREMENT = re.compile(r"(?P<key>.{5,85}?)\s*(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>[^\W\d_]{0,16}|%)")
_OBJECT = re.compile(r"(?P<key>.{6,85})\s+(?P<value>[^\W\d_][\w-]*|[\"'「『][^\n]{2,40}[\"'」』])")
_STATE_KINDS = frozenset({"lex", "ent", "num", "id", "path", "g2", "g3"})
_TERMINATORS = " \t.!;。！；"


@dataclass(frozen=True, slots=True)
class Observation:
    turn_index: int
    value: str
    time: datetime | None


@dataclass(frozen=True, slots=True)
class StateChain:
    anchors: frozenset[str]
    observations: tuple[Observation, ...]
    explicit: bool


def _state_atoms(text: str) -> frozenset[str]:
    return frozenset(atom for atom in extract_features(text).atoms if atom.partition(":")[0] in _STATE_KINDS)


def _instant(timestamp: str | None) -> datetime | None:
    moment = parse_timestamp(timestamp)
    if moment is not None:
        return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)
    return None


def _claims(text: str):
    for clause in _CLAUSES.split(text):
        if not 5 <= len(clause) <= 150 or clause.rstrip().endswith(("?", "？")):
            continue
        clause = clause.strip(_TERMINATORS)
        if match := _ASSIGNMENT.fullmatch(clause):
            key = match["key"].strip(" \t-#\"'`{[")
            value = match["value"].strip(" \t,\"'`}]」』")
            if key and value:
                yield key, "", value, True
        elif match := _MEASUREMENT.fullmatch(clause):
            # A conserved unit distinguishes two measurements on the same subject.
            value = normalize_number(match["value"])
            if value is not None:
                yield match["key"], match["unit"], value, False
        elif match := _OBJECT.fullmatch(clause):
            # Proper names and quoted literals can fill a repeated sentence frame.
            value = match["value"]
            if value[0].isupper() or value[0] in "\"'「『":
                yield match["key"], "", value, False


def compile_state_chains(index: ConversationIndex) -> None:
    """Link adjacent distinct values of each repeated slot in timeline order."""
    slots: dict[tuple[str, str, bool], list[tuple[int, str]]] = defaultdict(list)
    for record in index.records:
        for key, unit, value, explicit in _claims(record.turn.text):
            key, unit, value = map(normalize_space, (key, unit, value))
            slots[key, unit, explicit].append((record.global_index, value))

    chains = []
    postings: dict[str, list[int]] = defaultdict(list)
    for (key, _, explicit), rows in slots.items():
        if len({i for i, _ in rows}) < 2 or len({value for _, value in rows}) < 2:
            continue
        anchors = _state_atoms(key)
        if not anchors or (not explicit and len(anchors) < 2):
            continue
        observations = []
        for i, value in rows:
            record = index.records[i]
            session = index.conversation.sessions[record.session_pos]
            observations.append(Observation(i, value, _instant(record.turn.timestamp or session.timestamp)))
        # Place dated observations in chronological order while retaining the
        # positions of undated observations in the supplied sequence.
        dated = iter(sorted((row for row in observations if row.time is not None), key=lambda row: row.time))
        ordered = (next(dated) if row.time is not None else row for row in observations)
        versions: list[Observation] = []
        for row in ordered:
            if not versions or row.value != versions[-1].value:
                versions.append(row)
        for atom in anchors.union(*(_state_atoms(row.value) for row in versions)):
            postings[atom].append(len(chains))
        chains.append(StateChain(anchors, tuple(versions), explicit))

    index.state_chains = tuple(chains)
    index.state_postings = {atom: tuple(rows) for atom, rows in postings.items()}


def state_chain_scores(
    index: ConversationIndex,
    direct: DirectField,
    *,
    current: bool,
    history: bool,
    query_time: datetime | None,
) -> dict[int, float]:
    """Send a bounded pulse along query-activated edges without cycles."""
    scores: dict[int, float] = {}
    candidates = {
        chain_id for atom in direct.query_weights for chain_id in index.state_postings.get(atom, ())
    }
    if not candidates:
        return scores
    observed_mass = sum(weight for atom, weight in direct.query_weights.items() if atom in index.postings)
    for chain_id in sorted(candidates):
        chain = index.state_chains[chain_id]
        if not (chain.explicit or current or history):
            continue
        nodes = [row for row in chain.observations if query_time is None or row.time is None or row.time <= query_time]
        if len(nodes) < 2:
            continue
        anchor_mass = sum(weight for atom, weight in direct.query_weights.items() if atom in chain.anchors)
        anchor_coverage = anchor_mass / direct.total_query_weight
        if not chain.explicit and anchor_coverage < 0.40:
            continue
        matching = [sum(direct.self_coverage[row.turn_index].values()) for row in nodes]
        peak = max(matching)
        if not peak:
            continue
        # A value can seed a hop to its neighboring versions even when the
        # question omits the slot name. A broad query needs a stronger match.
        if anchor_coverage < 0.18 and peak < 0.35 * observed_mass:
            continue
        strength = peak * (0.60 if chain.explicit else 0.12)
        if history:
            seeds = [pos for pos, mass in enumerate(matching) if mass >= peak * 0.60]
            for seed in seeds:
                for pos in range(max(0, seed - 2), min(len(nodes), seed + 3)):
                    i = nodes[pos].turn_index
                    scores[i] = max(scores.get(i, 0.0), strength * 0.65 ** abs(pos - seed))
        elif anchor_mass:
            i = nodes[-1].turn_index
            scores[i] = max(scores.get(i, 0.0), strength)
    return scores
