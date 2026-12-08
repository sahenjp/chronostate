"""Corpus-induced local co-occurrence field.

Associations are measured only from the conversation being indexed.  The field
is a sparse pointwise mutual-information table over short contiguous dialogue
episodes; it contains no pretrained weights or external corpus statistics.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

from memsearch.engine.features import ConversationIndex
from memsearch.engine.field import atom_kind, feature_surprisal


@dataclass(frozen=True, slots=True)
class CoOccurrenceField:
    """Top corpus-induced neighbors for each salient atom."""

    neighbors: dict[str, tuple[tuple[str, float], ...]]
    episode_count: int
    pair_count: int


def _eligible_atom(atom: str, index: ConversationIndex) -> bool:
    kind = atom_kind(atom)
    if kind not in {"ent", "bi", "lex"}:
        return False
    df = index.df_turn.get(atom, 0)
    n = max(1, index.turn_count)
    if kind == "lex":
        return 2 <= df <= max(2, int(math.ceil(0.25 * n)))
    # Entities and compressed bigrams are type-level high-surprisal atoms, but
    # one-off bigrams are mostly local noise and ubiquitous speaker/name markers
    # are not useful associative seeds.  Corpus-local recurrence and surprisal
    # floors remove both without any external lexicon.
    minimum_df = 2 if kind == "bi" else 1
    return df >= minimum_df and feature_surprisal(atom, index) >= 1.0


def build_cooccurrence_field(index: ConversationIndex, radius: int = 2, *, max_neighbors: int = 8, min_pmi: float = 1.5) -> CoOccurrenceField:
    """Measure exact atom co-occurrence inside short same-session episodes.

    Each turn centers one micro-episode extending at most ``radius`` turns in
    either direction and never crossing a session boundary.  Complexity is
    linear in the number of centered episodes times the square of the number of
    salient atoms in each small episode.
    """
    if index.turn_count == 0:
        return CoOccurrenceField({}, 0, 0)

    # Keep only the strongest high-surprisal atoms in each turn.  This bounded
    # turn-level rare-atom set is what makes the exact pair measurement scale;
    # otherwise ordinary recurring dialogue atoms dominate every local window.
    per_turn_limit = 8
    kept_by_turn: list[set[str]] = []
    eligible: set[str] = set()
    surprisal_cache: dict[str, float] = {}
    eligible_cache: dict[str, bool] = {}

    def cached_surprisal(atom: str) -> float:
        value = surprisal_cache.get(atom)
        if value is None:
            value = feature_surprisal(atom, index)
            surprisal_cache[atom] = value
        return value

    def cached_eligible(atom: str) -> bool:
        value = eligible_cache.get(atom)
        if value is None:
            value = _eligible_atom(atom, index)
            eligible_cache[atom] = value
        return value

    for record in index.records:
        candidates = [
            (cached_surprisal(atom) * (1.0 + 0.15 * min(count - 1, 2)), atom)
            for atom, count in record.features.atoms.items()
            if cached_eligible(atom)
        ]
        candidates.sort(key=lambda item: (-item[0], item[1]))
        kept = {atom for _score, atom in candidates[:per_turn_limit]}
        kept_by_turn.append(kept)
        eligible.update(kept)
    if not eligible:
        return CoOccurrenceField({}, index.turn_count, 0)
    atom_ids = {atom: atom_id for atom_id, atom in enumerate(sorted(eligible))}
    id_atoms = tuple(sorted(eligible))
    episodes: list[tuple[int, ...]] = []

    for rows in index.session_records:
        if not rows:
            continue
        for pos in range(len(rows)):
            left = max(0, pos - radius)
            right = min(len(rows), pos + radius + 1)
            present: set[int] = set()
            for row in rows[left:right]:
                for atom in kept_by_turn[row]:
                    atom_id = atom_ids.get(atom)
                    if atom_id is not None:
                        present.add(atom_id)
            episodes.append(tuple(sorted(present)))

    episode_count = len(episodes)
    ep_df = [0] * len(atom_ids)
    pair_counts: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    pair_total = 0
    for episode in episodes:
        for atom_id in episode:
            ep_df[atom_id] += 1
        for left_pos, left in enumerate(episode):
            target = pair_counts[left]
            for right in episode[left_pos + 1:]:
                if right not in target:
                    target[right] = 1
                    pair_total += 1
                else:
                    target[right] += 1

    accrued: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for left, neighbors in sorted(pair_counts.items()):
        left_df = ep_df[left]
        for right, count in sorted(neighbors.items()):
            denominator = left_df * ep_df[right] + 1.0
            pmi = max(0.0, math.log2((count * episode_count) / denominator))
            if pmi >= min_pmi:
                accrued[left].append((pmi, right))
                accrued[right].append((pmi, left))

    neighbors: dict[str, tuple[tuple[str, float], ...]] = {}
    for atom_id, rows in sorted(accrued.items()):
        rows.sort(key=lambda item: (-item[0], id_atoms[item[1]]))
        atom = id_atoms[atom_id]
        neighbors[atom] = tuple((id_atoms[other], pmi) for pmi, other in rows[:max_neighbors])
    return CoOccurrenceField(neighbors, episode_count, pair_total)


def associative_query_weights(
    index: ConversationIndex,
    query_weights: dict[str, float],
    *,
    max_seeds: int = 6,
    max_atoms: int = 24,
    total_ratio: float = 0.28,
) -> dict[str, float]:
    """Project salient query atoms through the corpus-induced neighbor field.

    The returned pulse has a fixed total mass bounded relative to the query's
    direct mass.  It is therefore associative evidence, not a replacement for
    exact lexical or entity matches.
    """
    field = index.cooccurrence_field
    if field is None or not field.neighbors or not query_weights:
        return {}

    def salient(item: tuple[str, float]) -> bool:
        atom, weight = item
        if weight <= 0.0 or atom not in field.neighbors:
            return False
        kind = atom_kind(atom)
        if kind in {"ent", "bi"}:
            return True
        return kind == "lex" and feature_surprisal(atom, index) >= 1.5

    seeds = sorted(
        (item for item in query_weights.items() if salient(item)),
        key=lambda item: (-item[1], item[0]),
    )[:max_seeds]
    if not seeds:
        return {}
    seed_total = sum(weight for _atom, weight in seeds) or 1.0
    query_total = sum(query_weights.values()) or 1.0
    accrued: defaultdict[str, float] = defaultdict(float)

    for atom, weight in seeds:
        share = weight / seed_total
        for neighbor, pmi in field.neighbors.get(atom, ()):
            if neighbor in query_weights:
                continue
            accrued[neighbor] += share * min(1.0, pmi / 5.0)

    ranked = sorted(accrued.items(), key=lambda item: (-item[1], item[0]))[:max_atoms]
    total = sum(value for _atom, value in ranked)
    if total <= 0.0:
        return {}
    scale = (total_ratio * query_total) / total
    return {atom: value * scale for atom, value in ranked}
