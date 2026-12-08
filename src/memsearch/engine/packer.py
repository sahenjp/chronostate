"""Submodular bit-saturation knapsack and exchange-aware packing."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from math import sqrt
from statistics import median
from typing import Callable

from memsearch.context import (
    compact_session_header,
    excerpt_header,
    render_selected_turns,
    render_sessions,
    session_header,
    session_timestamp,
)
from memsearch.engine.features import ConversationIndex, TurnRecord, extract_features, normalize_space
from memsearch.engine.micro_extract import MIN_EXCERPT_TOKENS, extract_excerpt, speaker_label
from memsearch.engine.state_ledger import ensure_state_ledger
from memsearch.engine.temporal import annotate_relative_dates
from memsearch.engine.wavefront import ScoredTurn, WavefrontResult
from memsearch.types import Conversation, RetrievalResult, RetrievedTurn, Turn

RHO = 0.30
FILL_RHO = 0.05
COVERAGE_DECAY = 0.45
PASS1_FRACTION = 0.58
COMPACT_FRACTION = 0.30
COMPACT_ANCHOR_FRACTION = 0.48
MIN_EPISODE_SPAN_TOKENS = 320
EPISODE_SPAN_FRACTION = 0.14
SHORT_SESSION_TURN_MEDIAN = 12
SHORT_TURN_TOKEN_MEDIAN = 45
DIALOGUE_EVIDENCE_RESERVE = 0.94
TIGHT_DIALOGUE_ANCHOR_FRACTION = 0.68
SPARSE_EVIDENCE_RESERVE = 0.78
GROUNDING_ANCHOR_LIMIT = 12
GROUNDING_HEADROOM = 32
GROUNDING_TAIL_TRIM_CAP = 48
TIGHT_BUDGET_MAX = 1000
TIGHT_CANDIDATE_LIMIT = 120
TIGHT_COVERAGE_FRACTION = 0.70


def token_session_saturation(tokens_used: float, budget_tokens: int) -> float:
    scale = max(220.0, 0.14 * budget_tokens)
    return 1.0 / (1.0 + (max(0.0, tokens_used) / scale) ** 1.35)


@dataclass(slots=True)
class PackedContext:
    selected_indices: list[int]
    scored_turns: dict[int, ScoredTurn]
    context: str
    used_tokens: int


def _render_chrono_turn(turn: Turn, timestamp: str | None) -> str:
    return f"{turn.speaker}: {annotate_relative_dates(turn.text, turn.timestamp or timestamp)}"


def ensure_token_costs(index: ConversationIndex, token_counter) -> None:
    """Cache per-turn and header cost estimates for the active tokenizer."""
    backend = getattr(token_counter, "backend", None)
    if backend is not None and backend == index.token_cost_backend:
        return
    for record in index.records:
        record.token_cost = max(1, token_counter.count(record.turn.display_text + "\n"))
    for pos, session in enumerate(index.conversation.sessions):
        header = session_header(pos, session_timestamp(session))
        index.session_header_costs[pos] = max(1, token_counter.count(header + "\n") + 1)
    index.token_cost_backend = backend


def _coverage_fraction(detail: dict[str, float], weights: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for atom, value in sorted(detail.items()):
        base = weights.get(atom, 0.0)
        if base > 0.0:
            out[atom] = min(1.0, value / base)
    return out


def _fractional_coverages(
    scored: ScoredTurn,
    query_weights: dict[str, float],
    bridge_weights: dict[str, float],
) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
    return (
        _coverage_fraction(scored.self_coverage, query_weights),
        _coverage_fraction(scored.adjacent_coverage, query_weights),
        _coverage_fraction(scored.session_coverage, query_weights),
        _coverage_fraction(scored.bridge_coverage, bridge_weights),
    )


def _marginal_gain_from_fractions(
    self_frac: dict[str, float],
    adj_frac: dict[str, float],
    sess_frac: dict[str, float],
    bridge_frac: dict[str, float],
    residual_query: dict[str, float],
    residual_bridge: dict[str, float],
) -> float:
    gain = 0.0
    for atom, frac in sorted(self_frac.items()):
        gain += residual_query.get(atom, 0.0) * frac
    for atom, frac in sorted(adj_frac.items()):
        gain += 0.24 * residual_query.get(atom, 0.0) * frac
    for atom, frac in sorted(sess_frac.items()):
        gain += 0.07 * residual_query.get(atom, 0.0) * frac
    for atom, frac in sorted(bridge_frac.items()):
        gain += 0.42 * residual_bridge.get(atom, 0.0) * frac
    return gain


def _marginal_gain(
    scored: ScoredTurn,
    residual_query: dict[str, float],
    residual_bridge: dict[str, float],
    query_weights: dict[str, float],
    bridge_weights: dict[str, float],
) -> float:
    self_frac, adj_frac, sess_frac, bridge_frac = _fractional_coverages(scored, query_weights, bridge_weights)
    return _marginal_gain_from_fractions(
        self_frac,
        adj_frac,
        sess_frac,
        bridge_frac,
        residual_query,
        residual_bridge,
    )


def _decay_residuals(
    scored: ScoredTurn,
    residual_query: dict[str, float],
    residual_bridge: dict[str, float],
    query_weights: dict[str, float],
    bridge_weights: dict[str, float],
) -> list[tuple[bool, str, float, float]]:
    events: list[tuple[bool, str, float, float]] = []
    for atom in sorted(scored.self_coverage):
        if atom in residual_query:
            old = residual_query[atom]
            residual_query[atom] *= COVERAGE_DECAY
            events.append((False, atom, old, residual_query[atom]))
    for atom in sorted(scored.adjacent_coverage):
        if atom in residual_query:
            old = residual_query[atom]
            residual_query[atom] *= 0.82
            events.append((False, atom, old, residual_query[atom]))
    for atom in sorted(scored.bridge_coverage):
        if atom in residual_bridge:
            old = residual_bridge[atom]
            residual_bridge[atom] *= COVERAGE_DECAY
            events.append((True, atom, old, residual_bridge[atom]))
    return events


def _estimated_cost(record: TurnRecord, index: ConversationIndex, active_sessions: set[int]) -> int:
    cost = record.token_cost
    if record.session_pos not in active_sessions:
        cost += index.session_header_costs[record.session_pos]
    return cost


def _group_chronological(index: ConversationIndex, selected_indices: list[int]) -> dict[int, list[int]]:
    grouped: dict[int, list[int]] = defaultdict(list)
    for i in selected_indices:
        record = index.records[i]
        grouped[record.session_pos].append(i)
    for rows in grouped.values():
        rows.sort(key=lambda i: (index.records[i].turn.turn_index, i))
    return dict(sorted(grouped.items()))


def render_context(
    index: ConversationIndex,
    selected_indices: list[int],
    *,
    render_turn: Callable[[Turn, str | None], str] | None = None,
    separate_excerpts: bool = False,
) -> str:
    """Render selected turns chronologically with compact session headers."""
    return render_sessions(
        (
            (session_pos, session_timestamp(index.conversation.sessions[session_pos]), (index.records[i].turn for i in rows))
            for session_pos, rows in _group_chronological(index, selected_indices).items()
        ),
        render_turn=render_turn,
        separate_excerpts=separate_excerpts,
    )


def _exact_context_and_tokens(
    index: ConversationIndex,
    selected: list[int],
    token_counter,
    *,
    render_turn: Callable[[Turn, str | None], str] | None = None,
    separate_excerpts: bool = False,
) -> tuple[str, int]:
    context = render_context(index, selected, render_turn=render_turn, separate_excerpts=separate_excerpts)
    return context, token_counter.count(context) if context else 0


def _grounding_headroom(
    index: ConversationIndex,
    ranked_anchors: list[int],
    budget_tokens: int,
    token_counter,
) -> int:
    """Reserve a small portion of the budget for dates on selected anchors."""
    limit = min(GROUNDING_HEADROOM, budget_tokens // 75)
    extra = 0
    for i in ranked_anchors[:GROUNDING_ANCHOR_LIMIT]:
        if extra >= limit:
            break
        record = index.records[i]
        timestamp = session_timestamp(index.conversation.sessions[record.session_pos])
        grounded = _render_chrono_turn(record.turn, timestamp)
        if grounded != record.turn.display_text:
            extra += max(0, token_counter.count(grounded + "\n") - record.token_cost)
    return min(limit, extra)


def _ground_selected_context(
    index: ConversationIndex,
    packed: PackedContext,
    budget_tokens: int,
    token_counter,
    *,
    allow_tail_trim: bool,
    span_cap: int | None = None,
    separate_excerpts: bool = False,
) -> PackedContext:
    """Greedily add calendar dates to the strongest selected evidence.

    Sparse contexts may contain gaps, so their tail trim candidates are simply
    the lowest-priority additions in reverse selection order.  Compact contexts
    instead trim only edges of contiguous episode windows, which preserves the
    no-internal-gap invariant while still releasing low-value capacity.
    """
    selected = list(packed.selected_indices)
    if not selected:
        packed.context, packed.used_tokens = "", 0
        return packed

    grouped = _group_chronological(index, selected)
    timestamps = {pos: session_timestamp(index.conversation.sessions[pos]) for pos in grouped}
    grounded_turns: dict[int, str] = {}

    def render_grounded(turn: Turn, _timestamp: str | None) -> str:
        return grounded_turns.get(id(turn), turn.display_text)

    def exact_context(rows: list[int] | None = None) -> tuple[str, int]:
        return _exact_context_and_tokens(
            index, selected if rows is None else rows, token_counter,
            render_turn=render_grounded, separate_excerpts=separate_excerpts,
        )

    context, exact_used = exact_context()
    while selected and exact_used > budget_tokens:
        victim = selected.pop()
        grounded_turns.pop(id(index.records[victim].turn), None)
        context, exact_used = exact_context()
    if not selected:
        packed.selected_indices = []
        packed.context, packed.used_tokens = "", 0
        return packed

    def resonance(i: int) -> float:
        return packed.scored_turns[i].score if i in packed.scored_turns else 0.0

    ranked = sorted(selected, key=lambda i: (-resonance(i), i))
    anchor_set = set(ranked[:GROUNDING_ANCHOR_LIMIT])
    trim_spent = 0

    def session_span_fits(pos: int) -> bool:
        if span_cap is None:
            return True
        rows = [i for i in selected if index.records[i].session_pos == pos]
        _, span = exact_context(rows)
        return span <= span_cap

    def compact_edge_candidates(target: int) -> list[int]:
        edges: set[int] = set()
        for rows in _group_chronological(index, selected).values():
            if not rows:
                continue
            run = [rows[0]]
            runs: list[list[int]] = []
            previous_pos = index.turn_pos_in_session[rows[0]]
            for i in rows[1:]:
                turn_pos = index.turn_pos_in_session[i]
                if turn_pos == previous_pos + 1:
                    run.append(i)
                else:
                    runs.append(run)
                    run = [i]
                previous_pos = turn_pos
            runs.append(run)
            for contiguous in runs:
                edges.add(contiguous[0])
                edges.add(contiguous[-1])
        insertion_order = {i: pos for pos, i in enumerate(selected)}
        return sorted(
            (
                i for i in edges
                if i != target and i not in anchor_set
            ),
            key=lambda i: (resonance(i), -insertion_order.get(i, -1), i),
        )

    def sparse_tail_candidates(target: int) -> list[int]:
        return [i for i in reversed(selected) if i != target and i not in anchor_set]

    def trim_tail_for(target: int) -> bool:
        nonlocal context, exact_used, trim_spent
        original_selected = list(selected)
        original_grounded = dict(grounded_turns)
        original_trim_spent = trim_spent
        target_session = index.records[target].session_pos

        while trim_spent < GROUNDING_TAIL_TRIM_CAP:
            candidates = compact_edge_candidates(target) if span_cap is not None else sparse_tail_candidates(target)
            span_fits = session_span_fits(target_session)
            candidates = [
                i for i in candidates
                if (span_fits or index.records[i].session_pos == target_session)
                and trim_spent + max(1, index.records[i].token_cost) <= GROUNDING_TAIL_TRIM_CAP
            ]
            if not candidates:
                break
            victim = candidates[0]
            selected.remove(victim)
            grounded_turns.pop(id(index.records[victim].turn), None)
            trim_spent += max(1, index.records[victim].token_cost)
            trial_context, trial_tokens = exact_context()
            if trial_tokens <= budget_tokens and session_span_fits(target_session):
                context, exact_used = trial_context, trial_tokens
                return True

        selected[:] = original_selected
        grounded_turns.clear()
        grounded_turns.update(original_grounded)
        trim_spent = original_trim_spent
        return False

    for i in ranked:
        if i not in selected:
            continue
        record = index.records[i]
        turn, pos = record.turn, record.session_pos
        grounded = _render_chrono_turn(turn, timestamps[pos])
        if grounded == turn.display_text:
            continue
        key = id(turn)
        grounded_turns[key] = grounded
        if session_span_fits(pos):
            trial_context, trial_tokens = exact_context()
            if trial_tokens <= budget_tokens:
                context, exact_used = trial_context, trial_tokens
                continue
        if allow_tail_trim and i in anchor_set and trim_tail_for(i):
            continue
        del grounded_turns[key]

    packed.selected_indices = selected
    packed.context, packed.used_tokens = context, exact_used
    return packed


def _episode_window(
    index: ConversationIndex,
    rows: list[int],
    anchors: list[int],
    existing: list[int],
    scores: dict[int, ScoredTurn],
    selected: list[int],
    limit: int,
    available: int,
    episode_span_cap: int,
    token_counter,
) -> tuple[list[int], str, int] | None:
    """Grow a contiguous range around the strongest anchor that fits."""
    header_cost = 0 if existing else index.session_header_costs[index.records[rows[0]].session_pos]
    positions = {i: pos for pos, i in enumerate(rows)}

    def strength(i: int) -> float:
        return scores[i].score if i in scores else 0.0

    if existing:
        left, right = positions[existing[0]], positions[existing[-1]]
        estimated = 0
        additions = []
    else:
        for anchor in anchors:
            estimated = index.records[anchor].token_cost + header_cost
            if estimated <= available:
                break
        else:
            return None
        left = right = positions[anchor]
        additions = [anchor]
    while left > 0 or right + 1 < len(rows):
        neighbors = []
        if left > 0:
            neighbors.append(left - 1)
        if right + 1 < len(rows):
            neighbors.append(right + 1)
        fitting = [pos for pos in neighbors if estimated + index.records[rows[pos]].token_cost <= available]
        if not fitting:
            break
        pos = max(fitting, key=lambda pos: (strength(rows[pos]), -pos))
        left, right = min(left, pos), max(right, pos)
        additions.append(rows[pos])
        estimated += index.records[rows[pos]].token_cost

    while additions:
        _, span_tokens = _exact_context_and_tokens(index, existing + additions, token_counter)
        if span_tokens <= episode_span_cap:
            context, exact = _exact_context_and_tokens(index, selected + additions, token_counter)
            if exact <= limit:
                return additions, context, exact
        # Each addition is at an edge, so rolling it back preserves contiguity.
        additions.pop()
    return None


def _compact_anchor_windows(
    index: ConversationIndex,
    rows_by_session: dict[int, list[int]],
    anchors: list[int],
    limit: int,
    episode_span_cap: int,
    token_counter,
) -> tuple[dict[int, list[int]], dict[int, int]]:
    """Preserve independent evidence through short windows before adding episodes."""
    positions = {i: pos for rows in rows_by_session.values() for pos, i in enumerate(rows)}
    windows: dict[int, list[int]] = {}
    window_costs: dict[int, int] = {}
    used = 0
    for i in anchors:
        session_pos = index.records[i].session_pos
        pos = positions[i]
        existing = windows.get(session_pos)
        rows = rows_by_session[session_pos]
        if existing:
            left, right = positions[existing[0]], positions[existing[-1]]
            if left <= pos <= right:
                continue
            additions = rows[pos:left] if pos < left else rows[right + 1:pos + 1]
            cost = sum(index.records[j].token_cost for j in additions)
            if cost > 2 * index.records[i].token_cost:
                continue
            window = rows[min(left, pos):max(right, pos) + 1]
        else:
            cost = index.session_header_costs[session_pos] + index.records[i].token_cost
            window = [i]
        window_cost = window_costs.get(session_pos, 0) + cost
        if used + cost > limit or window_cost > episode_span_cap:
            continue
        _, span_tokens = _exact_context_and_tokens(index, window, token_counter)
        if span_tokens <= episode_span_cap:
            windows[session_pos] = window
            window_costs[session_pos] = window_cost
            used += cost
    return windows, window_costs


def _pack_compact_episodes(
    index: ConversationIndex,
    wave: WavefrontResult,
    by_index: dict[int, ScoredTurn],
    anchors: list[int],
    session_mass: dict[int, int],
    episode_span_cap: int,
    budget_tokens: int,
    token_counter,
) -> PackedContext:
    """Pack contiguous episode arcs with diminishing bit coverage."""
    if sum(session_mass.values()) <= budget_tokens:
        all_turns = list(range(index.turn_count))
        context, used = _exact_context_and_tokens(index, all_turns, token_counter)
        if used <= budget_tokens:
            return PackedContext(all_turns, by_index, context, used)

    anchor_ranks = {i: rank for rank, i in enumerate(anchors)}
    candidates: dict[int, list[int]] = defaultdict(list)
    for item in wave.turns:
        if item.score > 0 or item.index in anchor_ranks:
            candidates[index.records[item.index].session_pos].append(item.index)
    rows_by_session = {
        pos: sorted(index.session_records[pos], key=lambda i: (index.records[i].turn.turn_index, i))
        for pos in sorted(candidates.keys() | {index.records[i].session_pos for i in anchors})
    }

    energy = {}
    coverage = {}
    for session_pos, ranked in candidates.items():
        anchor_energy = sum(
            by_index[i].score * math.exp(-0.08 * anchor_ranks[i]) for i in ranked if i in anchor_ranks
        )
        # Reward sustained evidence while tempering the advantage of long sessions.
        score_mass = sum(by_index[i].score ** 2 for i in ranked)
        session_energy = sqrt(score_mass / sqrt(len(rows_by_session[session_pos])))
        energy[session_pos] = by_index[ranked[0]].score + 0.70 * anchor_energy + 0.38 * session_energy
        maxima: tuple[dict[str, float], ...] = ({}, {}, {}, {})
        for i in ranked:
            fractions = _fractional_coverages(by_index[i], wave.query_weights, wave.bridge_weights)
            for target, source in zip(maxima, fractions):
                for atom, fraction in sorted(source.items()):
                    target[atom] = max(target.get(atom, 0.0), fraction)
        coverage[session_pos] = maxima

    # Seed a few high-value anchors before allocating most of the budget to arcs.
    peak = wave.turns[0].score
    strong_turns = [item.index for item in wave.turns if item.index not in anchor_ranks and item.score > 0.20 * peak]
    windows, window_costs = _compact_anchor_windows(
        index, rows_by_session, anchors + strong_turns, int(COMPACT_ANCHOR_FRACTION * budget_tokens),
        episode_span_cap, token_counter,
    )
    selected = [i for rows in windows.values() for i in rows]
    context, used = _exact_context_and_tokens(index, selected, token_counter)
    if used > budget_tokens:
        windows, window_costs, selected, context, used = {}, {}, [], "", 0
    if wave.temporal_query:
        grounding_anchors = sorted(selected, key=lambda i: (-by_index[i].score if i in by_index else 0.0, i))
        headroom = _grounding_headroom(index, grounding_anchors, budget_tokens, token_counter)
        budget_tokens = max(used, budget_tokens - headroom)
    residual_query = dict(wave.query_weights)
    residual_bridge = dict(wave.bridge_weights)
    for i in selected:
        if i in by_index:
            _decay_residuals(by_index[i], residual_query, residual_bridge, wave.query_weights, wave.bridge_weights)

    span_costs = {pos: min(session_mass[pos], episode_span_cap) for pos in candidates}
    remaining_costs = {pos: cost - window_costs.get(pos, 0) for pos, cost in span_costs.items()}

    def priority(session_pos: int) -> tuple[float, float, int]:
        gain = _marginal_gain_from_fractions(*coverage[session_pos], residual_query, residual_bridge)
        cost = max(1, remaining_costs[session_pos])
        return (energy[session_pos] + 3.0 * gain) / cost ** RHO, energy[session_pos], -session_pos

    while candidates and used < budget_tokens:
        session_pos = max(candidates, key=priority)
        ranked = candidates.pop(session_pos)
        rows = rows_by_session[session_pos]
        existing = windows.get(session_pos, [])
        remaining = budget_tokens - used
        # At tight budgets, leave small remainders for extending seeded arcs.
        if episode_span_cap <= MIN_EPISODE_SPAN_TOKENS and not existing and remaining < 0.55 * span_costs[session_pos]:
            continue
        additions = []
        if session_mass[session_pos] <= episode_span_cap:
            existing_set = set(existing)
            additions = [i for i in rows if i not in existing_set]
            if not additions:
                continue
            trial_context, exact = _exact_context_and_tokens(index, selected + additions, token_counter)
            _, span_tokens = _exact_context_and_tokens(index, rows, token_counter)
            if exact <= budget_tokens and span_tokens <= episode_span_cap:
                selected.extend(additions)
                context, used = trial_context, exact
            else:
                additions = []
        if not additions:
            available = min(remaining_costs[session_pos], remaining)
            window = _episode_window(
                index, rows, ranked, existing, by_index, selected, used + available, available,
                episode_span_cap, token_counter,
            )
            if window is None:
                continue
            additions, context, used = window
            selected.extend(additions)

        for i in additions:
            if i in by_index:
                _decay_residuals(by_index[i], residual_query, residual_bridge, wave.query_weights, wave.bridge_weights)

    return PackedContext(selected, by_index, context, used)


def _named_subject(query: str, speakers: set[str]) -> str | None:
    mentions = []
    for speaker in sorted(speakers - {"user", "assistant"}):
        if len(speaker) < 2:
            continue
        match = re.search(rf"(?<!\w){re.escape(speaker)}(?!\w)", query)
        if match:
            mentions.append((match.start(), -len(speaker), speaker))
    return min(mentions)[2] if mentions else None


def _tight_resonance(
    index: ConversationIndex,
    item: ScoredTurn,
    by_index: dict[int, ScoredTurn],
    wave: WavefrontResult,
    named_subject: str | None,
    speaker_atoms: set[str],
) -> float:
    record = index.records[item.index]
    role = normalize_space(record.turn.speaker)
    own_signal = sum(value for atom, value in sorted(item.self_coverage.items()) if atom not in speaker_atoms)
    resonance = item.score + 0.62 * own_signal
    if wave.temporal_query and record.temporal_atoms and own_signal:
        resonance += 0.12 * own_signal
    if wave.assistant_recall_query:
        if role == "assistant":
            pos = index.turn_pos_in_session[item.index]
            if pos > 0:
                preceding = index.session_records[record.session_pos][pos - 1]
                prompt = by_index.get(preceding)
                if prompt and index.records[preceding].turn.speaker.casefold() == "user":
                    # A response can contain the answer even when only its prompt
                    # mentions the topic. Borrow its direct evidence once.
                    return 1.10 * resonance + 0.65 * sum(prompt.self_coverage.values())
        if role == "user":
            return 0.84 * resonance
    elif wave.first_person_query and role == "assistant":
        return (0.68 if record.token_cost > 160 else 0.85) * resonance
    if named_subject is not None and role == named_subject:
        return 1.15 * resonance
    return resonance


def _pack_tight_budget(
    index: ConversationIndex,
    wave: WavefrontResult,
    budget_tokens: int,
    token_counter,
    query: str,
) -> PackedContext:
    by_index = {item.index: item for item in wave.turns}
    speakers = {normalize_space(record.turn.speaker) for record in index.records}
    speaker_atoms = {f"ent:{speaker}" for speaker in speakers}
    subject = _named_subject(normalize_space(query), speakers)
    resonance = {
        i: _tight_resonance(index, item, by_index, wave, subject, speaker_atoms)
        for i, item in by_index.items()
    }
    ranked = sorted((i for i in resonance if resonance[i] > 0), key=lambda i: (-resonance[i], i))[:TIGHT_CANDIDATE_LIMIT]
    timestamps: dict[int, str | None] = {}
    headers = {}
    excerpts: dict[int, str] = {}
    snippets: dict[int, str] = {}
    costs = {}
    coverages = {}
    # Compact dialogues need many independently selectable verbatim atoms.
    # Tighten smoothly only under candidate pressure; when just a few turns are
    # plausible, the same budget can retain a fuller source clause.
    if len(ranked) >= 12:
        tight_target = 6
    elif len(ranked) >= 6:
        tight_target = 10
    else:
        tight_target = 16
    target = min(40, tight_target + max(0, budget_tokens - 600) // 100)
    count = token_counter.count

    for i in ranked:
        row = index.records[i]
        pos = row.session_pos
        if pos not in timestamps:
            timestamp = session_timestamp(index.conversation.sessions[pos])
            timestamps[pos] = timestamp
            headers[pos] = count(compact_session_header(pos, timestamp) + "\n")
        prefix = f"{speaker_label(row.turn.speaker)}: "
        limit = min(target, budget_tokens - headers[pos] - count(prefix.rstrip()))
        if limit < MIN_EXCERPT_TOKENS and row.token_cost > budget_tokens - headers[pos]:
            continue
        if wave.assistant_recall_query and row.turn.speaker.casefold() == "assistant":
            limit = min(target + 6, budget_tokens - headers[pos] - count(prefix.rstrip()))
        excerpt = extract_excerpt(row.turn, wave, limit, count, timestamps[pos])
        if excerpt is None:
            continue
        excerpts[i] = excerpt.body
        snippets[id(row.turn)] = prefix + excerpt.body
        costs[i] = count(prefix + excerpt.body + "\n")
        item = by_index[i]
        atoms = excerpt.atoms | {f"ent:{row.turn.speaker.casefold()}"}
        scored_excerpt = ScoredTurn(
            i, item.score, item.direct_score, item.bridge_score, item.temporal_score, item.stance_score,
            item.coverage_fraction,
            # Selection scores the evidence turn as a whole, while rendering
            # remains a compact verbatim window.  Otherwise clipping a long turn
            # would artificially erase query coverage that was the reason the
            # turn was chosen in the first place.
            item.self_coverage,
            item.adjacent_coverage,
            {},
            item.bridge_coverage,
        )
        coverages[i] = scored_excerpt

    selected: list[int] = []
    available = dict.fromkeys(costs)
    used = 0
    context = ""
    mass: dict[int, int] = defaultdict(int)
    residual_query = dict(wave.query_weights)
    residual_bridge = dict(wave.bridge_weights)
    fractions = {
        i: _fractional_coverages(item, wave.query_weights, wave.bridge_weights)
        for i, item in coverages.items()
    }
    sat_scale = max(90.0, 0.20 * budget_tokens)

    def render(rows: list[int]) -> str:
        return render_sessions(
            (
                (pos, timestamps[pos], (index.records[i].turn for i in indices))
                for pos, indices in _group_chronological(index, rows).items()
            ),
            render_turn=lambda turn, _: snippets[id(turn)],
            render_header=compact_session_header,
            gap_markers=False,
        )

    def estimated_cost(i: int) -> int:
        pos = index.records[i].session_pos
        return costs[i] + (0 if mass[pos] else headers[pos])

    def add(i: int, limit: int) -> bool:
        nonlocal context, used
        # Allow small tokenizer boundary and gap savings before exact counting.
        if estimated_cost(i) > limit - used + 4:
            return False
        trial = render(selected + [i])
        tokens = count(trial)
        if tokens > limit:
            return False
        selected.append(i)
        del available[i]
        context, used = trial, tokens
        mass[index.records[i].session_pos] += costs[i]
        return True

    peak_resonance = max(resonance.values(), default=0.0)
    peaks_by_session: dict[int, list[int]] = defaultdict(list)
    if peak_resonance > 0.0:
        for i in ranked:
            if resonance[i] < 0.28 * peak_resonance:
                continue
            pos = index.records[i].session_pos
            turn_pos = index.turn_pos_in_session[i]
            if len(peaks_by_session[pos]) < 3 and all(abs(turn_pos - other) >= 2 for other in peaks_by_session[pos]):
                peaks_by_session[pos].append(turn_pos)

    def utility(i: int, coverage: bool) -> tuple[float, float, int]:
        pos = index.records[i].session_pos
        cost = estimated_cost(i)
        if coverage:
            independent_peaks = max(1, len(peaks_by_session.get(pos, ())))
            # Token-normalized saturation still applies, but a session with two
            # or more separated strong peaks is treated as multi-evidence rather
            # than as redundant mass.  This keeps the second and third peaks
            # competitive without removing the diminishing-return pressure.
            effective_mass = mass[pos] / (1.0 + 0.55 * (independent_peaks - 1))
            saturation = 1.0 / (1.0 + (effective_mass / sat_scale) ** 1.35)
            gain = _marginal_gain_from_fractions(*fractions[i], residual_query, residual_bridge)
            multiplicative_boost = 1.0 + 0.10 * (independent_peaks - 1)
            priority = multiplicative_boost * saturation * (gain + 0.48 * resonance[i]) / (cost ** RHO)
        else:
            priority = resonance[i] / (cost ** FILL_RHO)
        return priority, resonance[i], -i

    pass1_limit = max(1, int(TIGHT_COVERAGE_FRACTION * budget_tokens))
    deferred: set[int] = set()
    while used < pass1_limit:
        best = max((i for i in available if i not in deferred), key=lambda i: utility(i, True), default=None)
        if best is None:
            break
        if add(best, pass1_limit):
            _decay_residuals(coverages[best], residual_query, residual_bridge, wave.query_weights, wave.bridge_weights)
        else:
            deferred.add(best)

    for i in sorted(available, key=lambda i: utility(i, False), reverse=True):
        if used == budget_tokens:
            break
        add(i, budget_tokens)

    # Tight evidence excerpts stay strictly verbatim; calendar resolution is
    # available through indexing and wide-context grounding, but is not spliced
    # into a source substring at this scale.
    return PackedContext(selected, by_index, context, used)


def _query_entity_tokens(query_weights: dict[str, float]) -> set[str]:
    return {
        token
        for atom in query_weights
        if atom.startswith("ent:")
        for token in normalize_space(atom[4:]).split()
        if len(token) > 1
    }


_SLOT_QUERY_ATOMS = {
    "location": {"lex:locat", "pre:locat", "lex:city", "lex:live", "lex:move", "lex:mov"},
    "occupation_edu": {"lex:job", "lex:work", "lex:career", "lex:occupat", "pre:occup", "lex:education", "lex:study"},
    "relationship_status": {"lex:relationship", "pre:relat", "lex:marry", "lex:single", "lex:engag", "lex:divorc", "lex:partner"},
}


def _render_state_card(
    index: ConversationIndex,
    wave: WavefrontResult,
    selected_indices: list[int],
    token_counter,
) -> str:
    """Render at most three explicit causal updates from selected evidence turns."""
    if not selected_indices:
        return ""
    ledger = ensure_state_ledger(index)
    selected = set(selected_indices)
    query_entities = _query_entity_tokens(wave.query_weights)
    scored_rows: list[tuple[float, object]] = []
    seen_lines: set[str] = set()
    for i in sorted(selected):
        for entry in ledger.entries_for_turn(i):
            if entry.supersedes_turn_idx is None:
                continue
            overlap = set(extract_features(entry.value).atoms.keys() & wave.query_weights.keys())
            subject_tokens = set(normalize_space(entry.subject).split())
            subject_hit = bool(subject_tokens & query_entities)
            slot_hit = bool(wave.query_slots and entry.slot in wave.query_slots) or bool(
                _SLOT_QUERY_ATOMS.get(entry.slot, frozenset()) & wave.query_weights.keys()
            )
            if not (slot_hit or overlap or subject_hit):
                continue
            score = (2.4 if slot_hit else 0.0) + min(2.0, sum(wave.query_weights.get(atom, 0.0) for atom in sorted(overlap)))
            score += (0.55 if subject_hit else 0.0) + (0.35 if entry.is_update else 0.0) + 0.30
            if score <= 0.0:
                continue
            line = ledger.transition_line(entry)
            if line in seen_lines:
                continue
            seen_lines.add(line)
            scored_rows.append((score, entry))

    if not scored_rows:
        return ""
    by_identity: dict[tuple[str, str], tuple[float, object]] = {}
    for row in scored_rows:
        entry = row[1]
        identity = (entry.subject.casefold(), " ".join(entry.value.lower().split()))
        if identity not in by_identity or row[0] > by_identity[identity][0]:
            by_identity[identity] = row
    rows = list(by_identity.values())
    superseded = {entry.supersedes_turn_idx for _score, entry in rows if entry.supersedes_turn_idx is not None}
    rows = [row for row in rows if row[1].turn_idx not in superseded or row[1].supersedes_turn_idx is not None]
    strongest = sorted(rows, key=lambda row: (-row[0], row[1].turn_idx, row[1].slot))[:3]
    chronological = sorted((entry for _score, entry in strongest), key=lambda entry: (entry.event_date or "9999", entry.session_pos, entry.turn_idx, entry.slot))
    lines = ["[State Updates]"]
    for entry in chronological:
        if len(lines) >= 3:
            break
        candidate_lines = lines + ["- " + ledger.transition_line(entry)]
        candidate = "\n".join(candidate_lines)
        if token_counter.count(candidate) <= 90:
            lines = candidate_lines
    return "\n".join(lines) if len(lines) > 1 else ""


def pack_wavefront(
    index: ConversationIndex,
    wave: WavefrontResult,
    budget_tokens: int,
    token_counter,
    *,
    query: str = "",
    include_state_card: bool = False,
) -> PackedContext:
    """Pack high-value turns under an exact rendered-context token budget."""
    if budget_tokens <= 0 or not wave.turns:
        return PackedContext([], {}, "", 0)
    ensure_token_costs(index, token_counter)
    if budget_tokens <= TIGHT_BUDGET_MAX:
        return _pack_tight_budget(index, wave, budget_tokens, token_counter, query)

    if include_state_card:
        probe = pack_wavefront(index, wave, budget_tokens, token_counter, query=query, include_state_card=False)
        card = _render_state_card(index, wave, probe.selected_indices, token_counter)
        if card:
            prefix = card + "\n\n"
            card_cost = token_counter.count(prefix)
            inner_budget = budget_tokens - card_cost
            if inner_budget > 0:
                for _attempt in range(3):
                    inner = pack_wavefront(index, wave, inner_budget, token_counter, query=query, include_state_card=False)
                    card = _render_state_card(index, wave, inner.selected_indices, token_counter)
                    if not card:
                        return inner
                    prefix = card + "\n\n"
                    combined = prefix + inner.context
                    exact = token_counter.count(combined)
                    if exact <= budget_tokens:
                        return PackedContext(inner.selected_indices, inner.scored_turns, combined, exact)
                    inner_budget -= exact - budget_tokens
                    if inner_budget <= 0:
                        break
        return probe

    compact_limit = int(COMPACT_FRACTION * budget_tokens)
    session_mass = {
        session_pos: index.session_header_costs[session_pos] + sum(index.records[i].token_cost for i in rows)
        for session_pos, rows in enumerate(index.session_records)
        if rows
    }
    session_turn_counts = [len(rows) for rows in index.session_records if rows]
    median_session_turns = median(session_turn_counts) if session_turn_counts else 0
    median_session_mass = median(session_mass.values()) if session_mass else 0
    short_sessions = 0 < median_session_turns <= SHORT_SESSION_TURN_MEDIAN
    short_turn_dialogue = (
        median_session_turns > SHORT_SESSION_TURN_MEDIAN
        and median(mass / len(index.session_records[pos]) for pos, mass in session_mass.items()) <= SHORT_TURN_TOKEN_MEDIAN
    )
    # Give scattered hits in long sessions their own excerpts when the budget
    # fits only a few full sessions and individual turns are inexpensive.
    tight_dialogue = short_turn_dialogue and 0.20 * budget_tokens < median_session_mass <= 0.40 * budget_tokens
    compact_mode = short_sessions and median_session_mass <= compact_limit
    by_index = {item.index: item for item in wave.turns}
    ranked = [item.index for item in wave.turns if index.records[item.index].token_cost <= budget_tokens]
    user_fact_mode = wave.first_person_query and not wave.assistant_recall_query
    selected: list[int] = []
    selected_set: set[int] = set()
    active_sessions: set[int] = set()
    session_tokens_used: defaultdict[int, float] = defaultdict(float)
    estimated_used = 0
    selection_budget = budget_tokens
    excerpt_header_costs = {
        pos: token_counter.count(excerpt_header(pos) + "\n") + 1 for pos in session_mass
    } if tight_dialogue else {}

    def selection_cost(i: int) -> int:
        record = index.records[i]
        cost = _estimated_cost(record, index, active_sessions)
        session_pos = record.session_pos
        if session_pos not in excerpt_header_costs or session_pos not in active_sessions:
            return cost
        rows = index.session_records[session_pos]
        pos = index.turn_pos_in_session[i]
        touching = sum(
            0 <= neighbor_pos < len(rows)
            and rows[neighbor_pos] in selected_set
            and abs(index.records[rows[neighbor_pos]].turn.turn_index - record.turn.turn_index) == 1
            for neighbor_pos in (pos - 1, pos + 1)
        )
        return cost + (1 - touching) * excerpt_header_costs[session_pos]

    def fits(i: int, limit: int | None = None) -> bool:
        nonlocal estimated_used
        limit = selection_budget if limit is None else min(limit, selection_budget)
        return estimated_used + selection_cost(i) <= limit

    def add(i: int) -> bool:
        nonlocal estimated_used
        if i in selected_set or not fits(i):
            return False
        record = index.records[i]
        cost = selection_cost(i)
        selected.append(i)
        selected_set.add(i)
        estimated_used += cost
        session_tokens_used[record.session_pos] += cost
        active_sessions.add(record.session_pos)
        return True

    if ranked:
        anchor = ranked[0]
        add(anchor)
        # Protect the immediate exchange partner when it is concise or itself
        # strongly resonant; question/answer evidence often crosses one turn.
        record = index.records[anchor]
        rows = index.session_records[record.session_pos]
        partners: list[int] = []
        pos = index.turn_pos_in_session[anchor]
        if pos > 0:
            partners.append(rows[pos - 1])
        if pos + 1 < len(rows):
            partners.append(rows[pos + 1])
        if partners:
            partner = max(partners, key=lambda i: by_index.get(i, ScoredTurn(i, 0, 0, 0, 0, 0, 0, {}, {}, {}, {})).score)
            pscore = by_index.get(partner)
            concise = index.records[partner].token_cost <= 280
            coupled = pscore is not None and anchor in by_index and pscore.score >= 0.48 * by_index[anchor].score
            reasonable = index.records[partner].token_cost <= max(280, int(0.14 * budget_tokens))
            if concise or (coupled and reasonable):
                add(partner)

    residual_query = dict(wave.query_weights)
    residual_bridge = dict(wave.bridge_weights)
    anchor_fraction = TIGHT_DIALOGUE_ANCHOR_FRACTION if tight_dialogue else PASS1_FRACTION
    pass1_limit = max(1, int(budget_tokens * anchor_fraction))

    # Refresh residuals after protected core selections.
    for i in selected:
        item = by_index.get(i)
        if item:
            _decay_residuals(item, residual_query, residual_bridge, wave.query_weights, wave.bridge_weights)

    coverage_cache = {
        i: _fractional_coverages(by_index[i], wave.query_weights, wave.bridge_weights)
        for i in ranked
        if i in by_index
    }
    term_postings: defaultdict[tuple[bool, str], list[tuple[int, float]]] = defaultdict(list)
    for i, (self_frac, adj_frac, sess_frac, bridge_frac) in coverage_cache.items():
        for atom, frac in sorted(self_frac.items()):
            term_postings[(False, atom)].append((i, frac))
        for atom, frac in sorted(adj_frac.items()):
            term_postings[(False, atom)].append((i, 0.24 * frac))
        for atom, frac in sorted(sess_frac.items()):
            term_postings[(False, atom)].append((i, 0.07 * frac))
        for atom, frac in sorted(bridge_frac.items()):
            term_postings[(True, atom)].append((i, 0.42 * frac))
    gain_cache = {i: 0.0 for i in ranked}
    for (is_bridge, atom), rows in sorted(term_postings.items()):
        residual = residual_bridge.get(atom, 0.0) if is_bridge else residual_query.get(atom, 0.0)
        if residual:
            for i, coefficient in rows:
                gain_cache[i] += residual * coefficient

    dead_candidates: set[int] = set()
    while estimated_used < pass1_limit:
        best_i = None
        best_key = (0.0, 0.0, 0)
        for i in ranked:
            if i in selected_set or i in dead_candidates:
                continue
            item = by_index[i]
            gain = gain_cache.get(i, 0.0)
            if gain <= 1e-9:
                dead_candidates.add(i)
                continue
            if not fits(i, pass1_limit):
                continue
            record = index.records[i]
            saturation = token_session_saturation(session_tokens_used[record.session_pos], budget_tokens)
            cost = max(1, selection_cost(i))
            resonance_floor = 0.30 * item.score
            utility = ((gain + resonance_floor) / (cost ** RHO)) * saturation
            if user_fact_mode and record.turn.speaker.lower() == "assistant" and record.token_cost > 300:
                utility *= 0.32
            # Resonance breaks ties among equal-coverage atoms but does not
            # overwhelm the explicit bit-saturation objective.
            key = (utility, item.score, -i)
            if key > best_key:
                best_key = key
                best_i = i
        if best_i is None:
            break
        if add(best_i):
            events = _decay_residuals(by_index[best_i], residual_query, residual_bridge, wave.query_weights, wave.bridge_weights)
            for is_bridge, atom, old, new in events:
                delta = new - old
                for i, coefficient in term_postings.get((is_bridge, atom), ()):
                    gain_cache[i] += delta * coefficient
        else:
            break

    # Lift the evidence anchors into episode weights when full sessions fit at
    # this scale. Spread evidence across sessions with the same residual bits.
    if compact_mode:
        episode_span_cap = min(compact_limit, max(MIN_EPISODE_SPAN_TOKENS, int(EPISODE_SPAN_FRACTION * budget_tokens)))
        packed = _pack_compact_episodes(
            index, wave, by_index, selected, session_mass, episode_span_cap, budget_tokens, token_counter,
        )
        if len(packed.selected_indices) == index.turn_count:
            episode_span_cap = budget_tokens
        return _ground_selected_context(
            index, packed, budget_tokens, token_counter,
            allow_tail_trim=wave.temporal_query, span_cap=episode_span_cap,
        )

    # Wide dialogue retrieval can use the remaining exact capacity for dates.
    if wave.temporal_query and (tight_dialogue or not short_turn_dialogue):
        grounding_anchors = [i for i in ranked if i in selected_set]
        headroom = _grounding_headroom(index, grounding_anchors, budget_tokens, token_counter)
        selection_budget = max(estimated_used, budget_tokens - headroom)

    # Pass 2a: expand the immediate exchange neighborhood around strong
    # selected anchors first.  Weak-tail neighborhoods are deferred until after
    # high-resonance fill so context cannot crowd out independently resonant evidence.
    session_energy = [0.0] * index.session_count
    session_score_acc: list[list[float]] = [[] for _ in range(index.session_count)]
    for item in wave.turns:
        if item.score > 0.0:
            session_score_acc[index.records[item.index].session_pos].append(item.score)
    for session_pos, scores in enumerate(session_score_acc):
        session_energy[session_pos] = sum(sorted(scores, reverse=True)[:2])
    peak_energy = max(session_energy, default=0.0)
    high_energy_sessions = {
        session_pos
        for session_pos, energy in enumerate(session_energy)
        if peak_energy > 0.0 and energy >= 0.18 * peak_energy
    }

    def expansion_order(centers: list[int]) -> list[tuple[float, int]]:
        out: list[tuple[float, int]] = []
        for center in centers:
            record = index.records[center]
            rows = index.session_records[record.session_pos]
            pos = index.turn_pos_in_session[center]
            center_score = by_index[center].score if center in by_index else 0.0
            for step in (-1, 1, -2, 2):
                jpos = pos + step
                if 0 <= jpos < len(rows):
                    neighbor = rows[jpos]
                    if neighbor not in selected_set:
                        nscore = by_index[neighbor].score if neighbor in by_index else 0.0
                        ncost = index.records[neighbor].token_cost
                        verbose_assistant = (
                            user_fact_mode
                            and index.records[neighbor].turn.speaker.lower() == "assistant"
                            and ncost > 300
                        )
                        if abs(step) == 2 and not (ncost <= 110 and nscore > 0.0 and record.session_pos in high_energy_sessions):
                            continue
                        if not verbose_assistant and (ncost <= 300 or nscore >= max(2.5, 0.42 * center_score)):
                            out.append((nscore + 0.18 * center_score, neighbor))
        out.sort(reverse=True)
        return out

    ordered_centers = sorted(selected, key=lambda i: by_index.get(i).score if by_index.get(i) else 0.0, reverse=True)
    peak_selected = by_index[ordered_centers[0]].score if ordered_centers and ordered_centers[0] in by_index else 0.0
    strong_cutoff = max(0.20 * peak_selected, 0.0)
    strong_centers = [i for i in ordered_centers if (by_index[i].score if i in by_index else 0.0) >= strong_cutoff][:14]
    strong_set = set(strong_centers)
    for _priority, neighbor in expansion_order(strong_centers):
        if neighbor not in selected_set:
            add(neighbor)

    # Restore short exchanges in strong sessions before filling with weaker hits.
    strong_sessions = {index.records[i].session_pos for i in strong_centers} & high_energy_sessions
    for session_pos, rows in _group_chronological(index, selected).items():
        if session_pos not in strong_sessions:
            continue
        for left, right in zip(rows, rows[1:]):
            left_pos = index.turn_pos_in_session[left]
            if index.turn_pos_in_session[right] - left_pos == 2:
                middle = index.session_records[session_pos][left_pos + 1]
                if index.records[middle].token_cost <= 90:
                    add(middle)

    # Pass 2b: no precision penalty exists in recall-only use, so prefer the
    # highest-resonance unselected evidence before spending on weak context.
    lookup_time_evidence = short_turn_dialogue and not tight_dialogue and wave.temporal_query and not wave.query_temporal_atoms

    def fill_effective_score(i: int) -> float:
        score = by_index[i].score
        record = index.records[i]
        if user_fact_mode and record.turn.speaker.lower() == "assistant" and record.token_cost > 300:
            score *= 0.32
        if lookup_time_evidence and record.temporal_atoms and by_index[i].self_coverage:
            score *= 1.15
        return score

    fill_scores = {i: fill_effective_score(i) for i in ranked}
    fill_rho = RHO if wave.temporal_query else FILL_RHO
    fill_ranked = sorted(
        ranked,
        key=lambda i: (
            -(fill_scores[i] / (max(1, index.records[i].token_cost) ** fill_rho)),
            -fill_scores[i],
            i,
        ),
    )
    if short_turn_dialogue:
        reserve_fraction = 1.0 if wave.temporal_query else DIALOGUE_EVIDENCE_RESERVE
    elif short_sessions:
        reserve_fraction = 1.0 if wave.temporal_query else 0.82
    else:
        reserve_fraction = SPARSE_EVIDENCE_RESERVE
    initial_fill_limit = max(pass1_limit, int(budget_tokens * reserve_fraction))
    for i in fill_ranked:
        if estimated_used >= initial_fill_limit:
            break
        if i not in selected_set:
            add(i)

    refreshed_centers = sorted(selected, key=lambda i: by_index.get(i).score if by_index.get(i) else 0.0, reverse=True)
    new_centers: list[int] = []
    centers_per_session: defaultdict[int, int] = defaultdict(int)
    center_sessions: set[int] = set()
    for i in refreshed_centers:
        if i in strong_set:
            continue
        session_pos = index.records[i].session_pos
        if centers_per_session[session_pos] >= 2:
            continue
        centers_per_session[session_pos] += 1
        center_sessions.add(session_pos)
        new_centers.append(i)
        if len(center_sessions) >= 12:
            break
    for _priority, neighbor in expansion_order(new_centers):
        if estimated_used >= selection_budget:
            break
        if neighbor not in selected_set:
            add(neighbor)

    # Pass 2c: if capacity remains, broaden neighborhoods around the residual
    # lower-confidence anchors in resonance order.
    remaining_centers = [i for i in ordered_centers if i not in strong_set]
    for _priority, neighbor in expansion_order(remaining_centers):
        if estimated_used >= selection_budget:
            break
        if neighbor not in selected_set:
            add(neighbor)
    for i in fill_ranked:
        if estimated_used >= selection_budget:
            break
        if i not in selected_set:
            add(i)

    # Sparse retrieval preserves its evidence turns and uses spare capacity
    # for calendar references.  Grounding is greedy per turn rather than an
    # all-or-nothing render, with a tightly bounded tail sacrifice available
    # only when the query itself is temporal.
    return _ground_selected_context(
        index, PackedContext(selected, by_index, "", 0), budget_tokens, token_counter,
        allow_tail_trim=wave.temporal_query, span_cap=None, separate_excerpts=tight_dialogue,
    )


def retrieval_result(
    conversation: Conversation,
    index: ConversationIndex,
    packed: PackedContext,
    budget_tokens: int,
    retriever_name: str,
) -> RetrievalResult:
    chronological = sorted(
        packed.selected_indices,
        key=lambda i: (index.records[i].session_pos, index.records[i].turn.turn_index, i),
    )
    score_rank = {item.index: rank for rank, item in enumerate(sorted(packed.scored_turns.values(), key=lambda x: (-x.score, x.index)), start=1)}
    turns = conversation.turns
    retrieved = tuple(
        RetrievedTurn(
            turn=turns[i],
            score=packed.scored_turns.get(i).score if i in packed.scored_turns else 0.0,
            rank=score_rank.get(i, len(score_rank) + 1),
            unit_id=turns[i].id,
            unit="turn",
        )
        for i in chronological
    )
    return RetrievalResult(
        question_id="",
        retrieved=retrieved,
        budget_tokens=budget_tokens,
        used_tokens=packed.used_tokens,
        retriever=retriever_name,
        unit="turn",
        rendered_context=packed.context,
    )


def format_context(result: RetrievalResult, conversation: Conversation | None = None) -> str:
    """Return the exact context counted against the retrieval budget."""
    if result.rendered_context is not None:
        return result.rendered_context
    return render_selected_turns((item.turn for item in result.retrieved), conversation)
