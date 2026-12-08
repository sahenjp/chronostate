"""Two-pulse causal wavefront scoring."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import timezone

from memsearch.engine.anticipation import active_query_triggers
from memsearch.engine.cooccur import associative_query_weights
from memsearch.engine.features import ConversationIndex, adjacent_indices, extract_features, normalize_space
from memsearch.engine.field import (
    DirectField,
    atom_kind,
    compute_direct_field,
    feature_surprisal,
    kind_weight,
    poisson_bits,
    weighted_query_atoms,
)
from memsearch.engine.state_ledger import detect_query_slots, ensure_state_ledger
from memsearch.engine.stance import (
    is_assistant_recall_query,
    is_first_person_query,
    is_multi_anchor_query,
    is_preference_query,
    is_state_query,
)
from memsearch.engine.temporal import parse_timestamp, resolve_calendar_atoms, temporal_atoms_for_query, temporal_query_intent

_DURATION_QUERY = re.compile(r"\bhow\s+long\b|\b(?:for|since)\s+how\s+(?:much\s+time|long)\b", re.I)
_DURATION_TEXT = re.compile(
    r"\b(?:for|since|over|under|in|after)\s+(?:\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|several)\s+"
    r"(?:day|days|week|weeks|month|months|year|years)\b|"
    r"\b(?:took|takes|take)\s+(?:\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|several)\s+"
    r"(?:day|days|week|weeks|month|months|year|years)\b",
    re.I,
)


@dataclass(slots=True)
class ScoredTurn:
    index: int
    score: float
    direct_score: float
    bridge_score: float
    temporal_score: float
    stance_score: float
    coverage_fraction: float
    self_coverage: dict[str, float]
    adjacent_coverage: dict[str, float]
    session_coverage: dict[str, float]
    bridge_coverage: dict[str, float]
    state_resonance: float = 0.0


@dataclass(slots=True)
class WavefrontResult:
    turns: list[ScoredTurn]
    query_weights: dict[str, float]
    bridge_weights: dict[str, float]
    temporal_query: bool
    preference_query: bool
    state_query: bool
    multi_anchor_query: bool
    first_person_query: bool
    assistant_recall_query: bool
    query_temporal_atoms: frozenset[str]
    anticipatory_weights: dict[str, float] | None = None
    associative_weights: dict[str, float] | None = None
    query_slots: frozenset[str] = frozenset()


def _session_day_atoms(timestamp: str | None) -> frozenset[str]:
    dt = parse_timestamp(timestamp)
    if dt is None:
        return frozenset()
    return frozenset(
        {
            f"year:{dt.year:04d}",
            f"ym:{dt.year:04d}-{dt.month:02d}",
            f"ymd:{dt.year:04d}-{dt.month:02d}-{dt.day:02d}",
        }
    )


def _temporal_specificity(atom: str) -> float:
    if atom.startswith("ymd:"):
        return 3.6
    if atom.startswith("ym:"):
        return 1.8
    if atom.startswith("season:"):
        return 1.0
    if atom.startswith("year:"):
        return 0.4
    return 0.0


def _name_tokens(text: str) -> frozenset[str]:
    normalized = normalize_space(text).replace("’", "'")
    tokens = {normalized} if normalized else set()
    for part in normalized.split():
        clean = part.strip(".,!?;:()[]{}")
        if clean.endswith("'s"):
            clean = clean[:-2]
        elif clean.endswith("'"):
            clean = clean[:-1]
        if len(clean) > 2 and clean.isalpha():
            tokens.add(clean)
    return frozenset(tokens)


def _episodic_diffusion(
    index: ConversationIndex,
    base_scores: list[float],
    user_fact_mode: bool,
) -> list[float]:
    diffused = [0.0] * index.turn_count
    for i, record in enumerate(index.records):
        rows = index.session_records[record.session_pos]
        pos = index.turn_pos_in_session[i]
        contributions: list[float] = []
        long_assistant = (
            user_fact_mode
            and record.turn.speaker.lower() == "assistant"
            and record.token_cost > 320
        )
        for distance in range(1, 5):
            kernel = 0.42 * math.exp(-0.55 * (distance - 1))
            for neighbor_pos in (pos - distance, pos + distance):
                if not (0 <= neighbor_pos < len(rows)):
                    continue
                contribution = kernel * max(0.0, base_scores[rows[neighbor_pos]])
                if long_assistant and distance >= 2:
                    contribution *= 0.25
                if contribution > 0.0:
                    contributions.append(contribution)
        if contributions:
            contributions.sort(reverse=True)
            diffused[i] = contributions[0] + (0.32 * contributions[1] if len(contributions) > 1 else 0.0)
    return diffused


def _select_seed_indices(direct: DirectField, index: ConversationIndex, cap: int = 18) -> list[int]:
    ranked = sorted(range(index.turn_count), key=lambda i: (-direct.scores[i], i))
    if not ranked or direct.scores[ranked[0]] <= 0.0:
        return []
    peak = direct.scores[ranked[0]]
    seeds: list[int] = []
    per_session: Counter[int] = Counter()
    for i in ranked:
        score = direct.scores[i]
        if score <= 0.0 or len(seeds) >= cap:
            break
        if len(seeds) >= 5 and score < peak * 0.12:
            break
        session = index.records[i].session_pos
        if per_session[session] >= 3:
            continue
        seeds.append(i)
        per_session[session] += 1
    return seeds


def harvest_bridge_features(
    index: ConversationIndex,
    direct: DirectField,
    seeds: list[int],
    cap: int = 42,
) -> dict[str, float]:
    """Harvest residual cross-session bridge atoms around high-resonance seeds."""
    if not seeds:
        return {}
    peak = max(direct.scores[i] for i in seeds) or 1.0
    max_df_session = max(8, int(math.ceil(0.30 * index.session_count)))
    accrued: defaultdict[str, float] = defaultdict(float)

    for seed in seeds:
        record = index.records[seed]
        strength = max(0.05, direct.scores[seed] / peak)
        context = [seed]
        rows = index.session_records[record.session_pos]
        pos = index.turn_pos_in_session[seed]
        if pos > 0:
            context.append(rows[pos - 1])
        if pos + 1 < len(rows):
            context.append(rows[pos + 1])
        merged: Counter[str] = Counter()
        for i in dict.fromkeys(context):
            merged.update(index.records[i].features.atoms)
        for atom, count in sorted(merged.items()):
            if atom in direct.query_weights or atom.startswith("epoch_day:"):
                continue
            dfs = index.df_session.get(atom, 0)
            dft = index.df_turn.get(atom, 0)
            kind = atom_kind(atom)
            cross_session = 2 <= dfs <= max_df_session
            within_session = dfs >= 1 and dft >= 2 and kind in {"ent", "lex"}
            if not (cross_session or within_session):
                continue
            if kind not in {"ent", "num", "bi", "lex", "ymd", "ym", "year"}:
                continue
            locality = 1.0 if cross_session else 0.65
            accrued[atom] += locality * strength * poisson_bits(count) * feature_surprisal(atom, index) * kind_weight(atom)

    ranked = sorted(accrued.items(), key=lambda item: (-item[1], item[0]))[:cap]
    if not ranked:
        return {}
    total = sum(value for _, value in ranked) or 1.0
    query_total = direct.total_query_weight or 1.0
    # Bridge evidence is a causal secondary pulse, never louder than the query
    # itself.  Normalizing it makes the pulse robust across short and long queries.
    scale = (0.58 * query_total) / total
    return {atom: value * scale for atom, value in ranked}


def score_wavefront(
    index: ConversationIndex,
    query: str,
    query_time: str | None = None,
) -> WavefrontResult:
    query_features = extract_features(query)
    qtemporal = temporal_atoms_for_query(query, query_time)
    for atom in sorted(qtemporal):
        if not atom.startswith("epoch_day:"):
            query_features.add(atom, -1)
    query_weights = weighted_query_atoms(query_features, index)
    direct = compute_direct_field(index, query_weights)
    seeds = _select_seed_indices(direct, index)
    bridge_weights = harvest_bridge_features(index, direct, seeds)

    trigger_counts, _anticipation_cue, _direct_coverage = active_query_triggers(
        query_features, index, query_text=query,
    )
    anticipatory_weights: dict[str, float] = {}
    if trigger_counts:
        raw_trigger_weights = {
            atom: feature_surprisal(atom, index) * kind_weight(atom) * (0.86 + 0.07 * min(count, 3))
            for atom, count in sorted(trigger_counts.items())
        }
        # Bound each associative family independently.  A single exact entity or
        # content-word hit remains stronger, while a topically rich turn can
        # accumulate a modest multi-family resonance pulse.
        anticipatory_weights = {
            atom: min(0.62, weight)
            for atom, weight in sorted(raw_trigger_weights.items())
            if atom not in query_weights and weight > 0.0
        }

    resonance_weights = associative_query_weights(index, query_weights)
    for atom, weight in sorted(anticipatory_weights.items()):
        bridge_weights[atom] = max(bridge_weights.get(atom, 0.0), weight)
    for atom, weight in sorted(resonance_weights.items()):
        bridge_weights[atom] = max(bridge_weights.get(atom, 0.0), weight)

    temporal = temporal_query_intent(query)
    preference = is_preference_query(query)
    state = is_state_query(query)
    query_entity_count = sum(1 for atom in query_weights if atom.startswith("ent:"))
    multi = is_multi_anchor_query(query) or query_entity_count >= 2
    first_person = is_first_person_query(query)
    assistant_recall = is_assistant_recall_query(query)
    user_evidence_prior = first_person and not assistant_recall

    qdate_atoms = {atom for atom in qtemporal if not atom.startswith("epoch_day:")}
    query_dt = parse_timestamp(query_time)
    if query_dt is not None and query_dt.tzinfo is None:
        query_dt = query_dt.replace(tzinfo=timezone.utc)
    session_atoms_cache: dict[int, frozenset[str]] = {}

    bridge_scores = [0.0] * index.turn_count
    bridge_cov: list[dict[str, float]] = [dict() for _ in range(index.turn_count)]
    if bridge_weights:
        for atom, weight in sorted(bridge_weights.items()):
            exact = set(index.postings.get(atom, ()))
            for i in sorted(exact):
                count = index.records[i].features.atoms.get(atom, 0)
                if not count:
                    continue
                value = weight * poisson_bits(count)
                bridge_scores[i] += value
                bridge_cov[i][atom] = value
            for i in sorted(adjacent_indices(index, atom)):
                if i in exact:
                    continue
                value = weight * 0.38
                bridge_scores[i] += value
                bridge_cov[i][atom] = value

    speaker_token_inventory: set[str] = set()
    speaker_tokens_by_turn: list[frozenset[str]] = []
    for record in index.records:
        tokens = _name_tokens(record.turn.speaker)
        speaker_tokens_by_turn.append(tokens)
        speaker_token_inventory.update(tokens)

    queried_speaker_tokens: set[str] = set()
    query_entity_tokens: set[str] = set()
    for atom in sorted(query_weights):
        if atom.startswith("ent:"):
            tokens = _name_tokens(atom[4:])
            query_entity_tokens.update(tokens)
            if tokens & speaker_token_inventory:
                queried_speaker_tokens.update(tokens)

    query_slots = detect_query_slots(query)
    state_resonance = [0.0] * index.turn_count
    ledger = ensure_state_ledger(index) if query_slots else None
    if query_slots and ledger is not None:
        for i, record in enumerate(index.records):
            entries = tuple(entry for entry in ledger.entries_for_turn(i) if entry.slot in query_slots)
            if not entries:
                continue
            pulse = 0.0
            for entry in entries:
                subject_tokens = _name_tokens(entry.subject)
                speaker_side = bool(subject_tokens & speaker_tokens_by_turn[i])
                explicit_subject = bool(queried_speaker_tokens and subject_tokens & queried_speaker_tokens)
                entity_subject = bool(query_entity_tokens and subject_tokens & query_entity_tokens)
                owner_subject = bool(first_person and not queried_speaker_tokens and subject_tokens & speaker_tokens_by_turn[i])
                if not (explicit_subject or entity_subject or owner_subject or (not query_entity_tokens and speaker_side)):
                    continue
                strength = 1.55
                if explicit_subject or owner_subject:
                    strength += 0.55
                if entry.is_update:
                    strength += 0.28
                if entry.supersedes_turn_idx is not None:
                    strength += 0.18
                overlap = sum(
                    weight for atom, weight in sorted(query_weights.items())
                    if atom in entry.atoms and not atom.startswith("ent:")
                )
                strength += min(2.8, 0.30 * overlap)
                pulse += strength
            state_resonance[i] = min(5.4, pulse)

    duration_resonance = [0.0] * index.turn_count
    if _DURATION_QUERY.search(query):
        for i, record in enumerate(index.records):
            if not _DURATION_TEXT.search(record.turn.text):
                continue
            pulse = 2.60
            if queried_speaker_tokens and speaker_tokens_by_turn[i] & queried_speaker_tokens:
                pulse += 1.00
            elif first_person and record.turn.speaker.casefold() == "user":
                pulse += 0.45
            if record.temporal_atoms:
                pulse += 0.20
            duration_resonance[i] = min(3.80, pulse)

    base_scores = [0.0] * index.turn_count
    temporal_scores = [0.0] * index.turn_count
    stance_scores = [0.0] * index.turn_count
    for i, record in enumerate(index.records):
        session_pos = record.session_pos
        if session_pos not in session_atoms_cache:
            session_atoms_cache[session_pos] = _session_day_atoms(record.turn.timestamp)
        time_overlap = 0.0
        if qdate_atoms:
            turn_atoms = set(record.temporal_atoms) | set(session_atoms_cache[session_pos])
            for atom in sorted(qdate_atoms):
                if atom in turn_atoms:
                    time_overlap += _temporal_specificity(atom)
        elif temporal and record.temporal_atoms:
            time_overlap = 0.12

        speaker_match = bool(queried_speaker_tokens and (speaker_tokens_by_turn[i] & queried_speaker_tokens))
        addressed_match = False
        if queried_speaker_tokens and not speaker_match:
            for entity in sorted(record.features.entities):
                if _name_tokens(entity) & queried_speaker_tokens:
                    addressed_match = True
                    break

        stance_score = 0.0
        if preference:
            stance_score += 0.82 * record.persona_density
        if state:
            stance_score += 0.48 * record.state_update
        if user_evidence_prior and record.turn.speaker.lower() == "user":
            stance_score += 0.45
        elif user_evidence_prior and record.turn.speaker.lower() == "assistant":
            stance_score -= 0.24
        elif first_person and record.turn.speaker.lower() == "user":
            stance_score += 0.14
        elif query_entity_count and speaker_match:
            stance_score += 0.10

        recency_score = 0.0
        if query_dt is not None:
            turn_dt = parse_timestamp(record.turn.timestamp)
            if turn_dt is not None:
                turn_instant = turn_dt if turn_dt.tzinfo else turn_dt.replace(tzinfo=timezone.utc)
                days = max(0.0, (query_dt - turn_instant).total_seconds() / 86400.0)
                # Conversational follow-ups usually refer to the recent working
                # context.  This exponential horizon is intentionally gentle for
                # fact lookups and stronger for preference/state continuity.
                horizon = math.exp(-days / 5.0) if days <= 30.0 else 0.0
                recency_score = horizon * (0.16 + (2.70 if preference else 0.0) + (0.42 if state else 0.0))

        preference_floor = 0.0
        if preference and record.persona_density > 0.0:
            preference_floor = min(0.66, 0.28 + 0.42 * record.persona_density)
            if speaker_match or (first_person and record.turn.speaker.lower() == "user"):
                preference_floor = min(0.78, preference_floor + 0.14)
        speaker_identity_floor = 0.85 if speaker_match else (0.28 if addressed_match else 0.0)
        additive_floor = min(0.90, preference_floor + speaker_identity_floor)

        signal = direct.scores[i] + bridge_scores[i] + time_overlap + recency_score + state_resonance[i] + duration_resonance[i]
        base = signal * (1.0 + min(0.85, stance_score)) + additive_floor
        base_scores[i] = base
        temporal_scores[i] = time_overlap + recency_score
        stance_scores[i] = stance_score

    diffusion = _episodic_diffusion(index, base_scores, user_evidence_prior)
    scored: list[ScoredTurn] = []
    for i, record in enumerate(index.records):
        scored.append(
            ScoredTurn(
                index=i,
                score=base_scores[i] + diffusion[i],
                direct_score=direct.scores[i],
                bridge_score=bridge_scores[i],
                temporal_score=temporal_scores[i],
                stance_score=stance_scores[i],
                coverage_fraction=direct.coverage_fraction[i],
                self_coverage=direct.self_coverage[i],
                adjacent_coverage=direct.adjacent_coverage[i],
                session_coverage=direct.session_coverage[i],
                bridge_coverage=bridge_cov[i],
                state_resonance=state_resonance[i],
            )
        )

    scored.sort(key=lambda item: (-item.score, item.index))
    return WavefrontResult(
        turns=scored,
        query_weights=query_weights,
        bridge_weights=bridge_weights,
        temporal_query=temporal,
        preference_query=preference,
        state_query=state,
        multi_anchor_query=multi,
        first_person_query=first_person,
        assistant_recall_query=assistant_recall,
        query_temporal_atoms=qtemporal,
        anticipatory_weights=anticipatory_weights,
        associative_weights=resonance_weights,
        query_slots=query_slots,
    )
