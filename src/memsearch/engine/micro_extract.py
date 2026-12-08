"""Extract source excerpts for contexts with a small token budget."""

from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass, replace
from functools import lru_cache

from memsearch.engine.features import _WORD_RE, extract_features
from memsearch.engine.stance import persona_density, state_update_signal
from memsearch.engine.temporal import resolve_calendar_atoms
from memsearch.engine.wavefront import WavefrontResult
from memsearch.types import Turn

MIN_EXCERPT_TOKENS = 6
_CAPTION = re.compile(r"\[(?:Photo:\s*|shared\s+)[^\]\n]+\]", re.IGNORECASE)
_BOUNDARY = re.compile(r"(?<=[.!?;])\s+|\n+")
_WORD = re.compile(r"\S+")
_CONTENT = re.compile(r"[^\W_]", re.UNICODE)


@dataclass(frozen=True, slots=True)
class Excerpt:
    body: str
    atoms: frozenset[str]


def speaker_label(speaker: str) -> str:
    return {"user": "U", "assistant": "A"}.get(speaker.casefold(), speaker)


@lru_cache(maxsize=8192)
def _atoms(text: str) -> frozenset[str]:
    return frozenset(extract_features(text).atoms)


def _sentences(text: str) -> list[tuple[int, int]]:
    """Return source ranges, keeping bracketed photo captions atomic."""
    ranges = []
    start = 0
    for caption in _CAPTION.finditer(text):
        ranges.extend(_sentence_ranges(text, start, caption.start()))
        ranges.append(caption.span())
        start = caption.end()
    ranges.extend(_sentence_ranges(text, start, len(text)))
    return ranges


def _sentence_ranges(text: str, start: int, stop: int) -> list[tuple[int, int]]:
    ranges = []
    for boundary in _BOUNDARY.finditer(text, start, stop):
        if text[start:boundary.start()].strip():
            ranges.append((start, boundary.start()))
        start = boundary.end()
    if text[start:stop].strip():
        ranges.append((start, stop))
    return ranges


def _window(text: str, weights: dict[str, float], limit: int, count) -> str:
    """Find a word-aligned source span around the strongest local atom cluster."""
    words = list(_WORD.finditer(text))
    if not words:
        return ""
    starts = [word.start() for word in words]
    hits = [0.0] * len(words)
    features = extract_features(text)
    feature_words = list(_WORD_RE.finditer(text))
    for atom, weight in sorted(weights.items()):
        for pos in features.positions.get(atom, ()):
            word = bisect_right(starts, feature_words[pos].start()) - 1
            hits[word] += weight

    width = max(1, min(len(words), round(limit * len(words) / max(1, count(text)))))
    prefix = [0.0]
    for hit in hits:
        prefix.append(prefix[-1] + hit)

    def density(start: int) -> tuple[float, float, int]:
        end = start + width
        mass = prefix[end] - prefix[start]
        if not mass:
            return 0.0, 0.0, -start
        center = (start + end - 1) / 2
        distance = sum(hits[pos] * abs(center - pos) for pos in range(start, end))
        return round(mass, 9), -distance, -start

    start = max(range(len(words) - width + 1), key=density)
    end = start + width

    def span(left: int, right: int) -> str:
        return text[words[left].start():words[right - 1].end()]

    while count(span(start, end)) > limit:
        if end - start == 1:
            return ""
        if hits[start] < hits[end - 1]:
            start += 1
        else:
            end -= 1

    while start > 0 or end < len(words):
        neighbors = []
        if end < len(words) and count(span(start, end + 1)) <= limit:
            neighbors.append((hits[end], start, end + 1))
        if start > 0 and count(span(start - 1, end)) <= limit:
            neighbors.append((hits[start - 1], start - 1, end))
        if not neighbors:
            break
        _, start, end = max(neighbors)

    # Tokenization is granular: one hyphenated or quoted word can cost several
    # tokens.  If the largest in-target window is below the evidentiary floor,
    # permit a small deterministic overflow rather than dropping a top-ranked
    # evidence turn entirely.  Exact rendered-budget accounting happens later.
    if count(span(start, end)) < MIN_EXCERPT_TOKENS:
        while start > 0 or end < len(words):
            neighbors = []
            if end < len(words) and count(span(start, end + 1)) <= limit + 3:
                neighbors.append((hits[end], start, end + 1))
            if start > 0 and count(span(start - 1, end)) <= limit + 3:
                neighbors.append((hits[start - 1], start - 1, end))
            if not neighbors:
                break
            _, start, end = max(neighbors)
            if count(span(start, end)) >= MIN_EXCERPT_TOKENS:
                break
    return span(start, end)


def extract_excerpt(
    turn: Turn,
    wave: WavefrontResult,
    max_tokens: int,
    count,
    timestamp: str | None,
) -> Excerpt | None:
    """Keep concise turns whole and select one substantive span from longer turns."""
    text = turn.text.strip()
    if not _CONTENT.search(text):
        return None
    timestamp = turn.timestamp or timestamp
    caption = next((match for match in _CAPTION.finditer(text) if not text[match.end():].strip()), None)
    if caption:
        caption_atoms = _atoms(caption.group())
        main = text[:caption.start()].rstrip()
        if (
            not (caption_atoms.intersection(wave.query_weights) or caption_atoms.intersection(wave.bridge_weights))
            and count(main) >= MIN_EXCERPT_TOKENS
            and count(main) < count(text)
        ):
            text = main

    def atoms(body: str) -> frozenset[str]:
        out = _atoms(body)
        if wave.temporal_query:
            out = out | resolve_calendar_atoms(body, timestamp)
        return out

    if count(text) <= max_tokens:
        return Excerpt(text, atoms(text))

    weights = {
        atom: 0.42 * weight
        for atom, weight in sorted(wave.bridge_weights.items())
    }
    for atom, weight in sorted(wave.query_weights.items()):
        weights[atom] = weights.get(atom, 0.0) + weight
    scale = max(weights.values(), default=1.0)
    # Quantities are compact, high-value evidence atoms in tight contexts.
    # Give them a modest universal extraction prior so duration/count answers
    # are not clipped away merely because their numeric surface form cannot be
    # anticipated lexically by the question.
    for atom in sorted(extract_features(text).atoms):
        if atom.startswith("num:"):
            weights[atom] = max(weights.get(atom, 0.0), 0.34 * scale)

    def strength(body: str) -> float:
        body_atoms = atoms(body)
        value = sum(weights[atom] for atom in sorted(body_atoms.intersection(weights)))
        if wave.temporal_query and body_atoms.intersection(wave.query_temporal_atoms):
            value += 0.35 * scale
        if wave.preference_query or wave.state_query:
            portion = replace(turn, text=body)
            if wave.preference_query:
                value += 0.28 * scale * persona_density(portion)
            if wave.state_query:
                value += 0.24 * scale * state_update_signal(portion)
        return value

    ranges = _sentences(text)
    if not ranges:
        return None
    bodies = [text[start:stop].strip() for start, stop in ranges]
    signals = [strength(body) for body in bodies]
    scores = [
        signal + scale * (0.055 / (1 + pos) + (0.035 if not body.endswith("?") else 0.0))
        for pos, (body, signal) in enumerate(zip(bodies, signals))
    ]
    for pos in sorted(range(len(ranges)), key=lambda pos: (-scores[pos], pos)):
        start, stop = ranges[pos]
        body = bodies[pos]
        cost = count(body)
        if cost > max_tokens:
            body = _window(body, weights, max_tokens, count)
        else:
            neighbors = []
            for other in (pos - 1, pos + 1):
                if 0 <= other < len(ranges) and (cost < MIN_EXCERPT_TOKENS or signals[other] > 0.08 * scale):
                    first = min(start, ranges[other][0])
                    last = max(stop, ranges[other][1])
                    combined = text[first:last].strip()
                    if count(combined) <= max_tokens:
                        neighbors.append((scores[other], combined))
            if neighbors:
                body = max(neighbors)[1]
        compact_atomic = body.startswith("[") and signals[pos] > 0.0 and count(body) >= 4
        if (count(body) >= MIN_EXCERPT_TOKENS or compact_atomic) and _CONTENT.search(body):
            return Excerpt(body, atoms(body))

    # Several adjacent short statements can still form one substantive excerpt.
    for fallback_weights in (weights, {}):
        body = _window(text, fallback_weights, max_tokens, count)
        if count(body) >= MIN_EXCERPT_TOKENS and _CONTENT.search(body):
            return Excerpt(body, atoms(body))
    return None
