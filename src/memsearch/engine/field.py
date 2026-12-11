"""Dual-timescale surprisal fields and exchange-coupled resonance."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from memsearch.engine.features import ConversationIndex, FeatureSet, adjacent_indices

KIND_WEIGHTS = {
    "ent": 2.30,
    "year": 2.10,
    "ymd": 2.20,
    "ym": 1.90,
    "season": 1.45,
    "week": 1.90,
    "num": 1.75,
    "id": 2.30,
    "path": 2.50,
    "g1": 0.70,
    "g2": 0.65,
    "g3": 1.00,
    "bi": 1.35,
    "lex": 1.00,
    "pre": 0.45,
}
GAMMA = 1.4
BETA_ADJ = 0.45
BETA_SESS = 0.16
LAMBDA_SYN = 0.85


def atom_kind(atom: str) -> str:
    return atom.split(":", 1)[0]


def kind_weight(atom: str) -> float:
    return KIND_WEIGHTS.get(atom_kind(atom), 1.0)


def poisson_bits(count: float, gamma: float = GAMMA) -> float:
    if count <= 0.0:
        return 0.0
    return 1.0 - math.exp(-gamma * count)


def feature_surprisal(atom: str, index: ConversationIndex) -> float:
    """Code length of the atom's presence under two Krichevsky–Trofimov models."""
    cached = index.surprisal_bits.get(atom)
    if cached is not None:
        return cached
    s = max(1, index.session_count)
    n = max(1, index.turn_count)
    dfs = index.df_session.get(atom, 0)
    dft = index.df_turn.get(atom, 0)
    bits = 0.65 * math.log2((s + 1.0) / (dfs + 0.5)) + 0.35 * math.log2((n + 1.0) / (dft + 0.5))
    if dft:
        index.surprisal_bits[atom] = bits
    return bits


def weighted_query_atoms(features: FeatureSet, index: ConversationIndex) -> dict[str, float]:
    out: dict[str, float] = {}
    for atom in features.atoms:
        if atom.startswith("epoch_day:"):
            continue
        if atom_kind(atom) in {"g1", "g2", "g3", "id", "path"} and atom not in index.postings:
            continue
        weight = feature_surprisal(atom, index) * kind_weight(atom)
        if weight > 0.0:
            out[atom] = weight
    return out


def weighted_atoms(atoms: list[str] | tuple[str, ...] | set[str], index: ConversationIndex) -> dict[str, float]:
    return {
        atom: feature_surprisal(atom, index) * kind_weight(atom)
        for atom in atoms
        if not atom.startswith("epoch_day:") and feature_surprisal(atom, index) > 0.0
    }


@dataclass(slots=True)
class DirectField:
    scores: list[float]
    self_coverage: list[dict[str, float]]
    adjacent_coverage: list[dict[str, float]]
    session_coverage: list[dict[str, float]]
    coverage_fraction: list[float]
    query_weights: dict[str, float]
    total_query_weight: float


def _span_coherence(record_features: FeatureSet, query_weights: dict[str, float]) -> float:
    weighted_positions: list[tuple[float, list[int]]] = []
    for atom, weight in query_weights.items():
        positions = record_features.positions.get(atom)
        if positions:
            weighted_positions.append((weight, positions))
    if len(weighted_positions) < 2:
        return 0.0
    weighted_positions.sort(reverse=True, key=lambda item: item[0])
    best = 0.0
    top = weighted_positions[:8]
    for i, (w1, p1s) in enumerate(top):
        for w2, p2s in top[i + 1 :]:
            span = min((abs(a - b) for a in p1s[:6] for b in p2s[:6]), default=999)
            if span <= 4:
                best = max(best, 0.28)
            elif span <= 10:
                best = max(best, 0.18)
            elif span <= 22:
                best = max(best, 0.08)
    return best


def _stem_overlap(root: str, stem: str) -> bool:
    width = min(4, len(root), len(stem))
    return width >= 4 and root[:width] == stem[:width]


def compute_direct_field(index: ConversationIndex, query_weights: dict[str, float]) -> DirectField:
    """Compute nonlinear direct and exchange-coupled turn coverage."""
    total = sum(query_weights.values()) or 1.0
    n = index.turn_count
    scores = [0.0] * n
    self_cov: list[dict[str, float]] = [dict() for _ in range(n)]
    adj_cov: list[dict[str, float]] = [dict() for _ in range(n)]
    sess_cov: list[dict[str, float]] = [dict() for _ in range(n)]
    fractions = [0.0] * n
    direct_weights = [0.0] * n

    prefix_related = {
        atom: tuple(
            lex_atom
            for lex_atom in query_weights
            if lex_atom.startswith("lex:") and _stem_overlap(lex_atom[4:], atom[4:])
        )
        for atom in query_weights
        if atom.startswith("pre:")
    }

    for atom, weight in query_weights.items():
        postings = index.postings.get(atom, ())
        if not postings:
            continue
        exact = set(postings)
        suppressed: set[int] = set()
        if atom.startswith("pre:"):
            related = prefix_related.get(atom, ())
            if related:
                for i in tuple(exact):
                    own = index.records[i].features.atoms
                    if any(own.get(lex_atom, 0) for lex_atom in related):
                        suppressed.add(i)
                exact -= suppressed

        adjacent = adjacent_indices(index, atom) - exact - suppressed
        session_wide: set[int] = set()
        for source in postings:
            session_wide.update(index.session_records[index.records[source].session_pos])
        session_wide -= exact | adjacent | suppressed

        for i in exact:
            count = index.records[i].features.atoms.get(atom, 0)
            if not count:
                continue
            value = weight * poisson_bits(count)
            scores[i] += value
            direct_weights[i] += weight
            self_cov[i][atom] = value
        for i in suppressed:
            self_cov[i][atom] = 0.0
        for i in adjacent:
            value = weight * BETA_ADJ
            scores[i] += value
            adj_cov[i][atom] = value
        for i in session_wide:
            value = weight * BETA_SESS
            scores[i] += value
            sess_cov[i][atom] = value

    for i, record in enumerate(index.records):
        raw = scores[i]
        if raw <= 0.0:
            continue
        cov = min(1.0, direct_weights[i] / total)
        synergy = 1.0 + LAMBDA_SYN * cov * cov
        coherence = _span_coherence(record.features, query_weights)
        length = max(1, record.features.token_count)
        damp = (60.0 / length) ** 0.15 if length > 60 else 1.0
        scores[i] = raw * synergy * (1.0 + coherence) * damp
        fractions[i] = cov
    return DirectField(scores, self_cov, adj_cov, sess_cov, fractions, query_weights, total)


def coverage_score(counts: Counter[str], weights: dict[str, float]) -> tuple[float, dict[str, float]]:
    raw = 0.0
    detail: dict[str, float] = {}
    for atom, weight in weights.items():
        count = counts.get(atom, 0)
        if count:
            value = weight * poisson_bits(count)
            raw += value
            detail[atom] = value
    return raw, detail
