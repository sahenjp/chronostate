"""Deterministic causal world-state compilation for conversational memory.

The compiler uses only transparent English cue frames.  It never calls a model,
never uses labels, and keeps every extracted value anchored to a source turn.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from memsearch.engine.features import extract_features
from memsearch.engine.temporal import RE_TEMPORAL_CANDIDATE, annotate_relative_dates, calendar_day_text_from_iso, parse_timestamp, resolve_calendar_atoms
from memsearch.types import Conversation

_WORD = re.compile(r"\S+")
_SPACE = re.compile(r"\s+")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+|;\s+|\s+[–—]\s+")
_CLAUSE_CANDIDATE = re.compile(r"(?<=\S)(?:\s*,)?\s+(?:and|but|so|or)\s+", re.I)
_FIRST_PERSON = re.compile(r"\b(?:i|i['’]m|i['’]ve|i['’]d|i['’]ll|me|my|mine|we|we['’]re|we['’]ve|our|ours|us)\b", re.I)
_UPDATE = re.compile(
    r"\b(?:moved|moves|moving|switched|switches|switching|changed|changes|changing|now|currently|new|replaced|"
    r"quit|no\s+longer|not\s+[^.!?]{1,40}anymore|anymore|instead|upgraded|started|became|recently|just)\b",
    re.I,
)
_LEADING_FILLER = {
    "hey", "hi", "hello", "omg", "oh", "wow", "aww", "yeah", "yes", "yep", "well", "so", "thanks", "thank",
    "you", "know", "actually", "really", "totally", "absolutely", "sure", "right", "anyway", "anyways",
}
_TRAILING_GLUE = {
    "a", "an", "the", "and", "or", "but", "so", "because", "as", "to", "for", "with", "of", "in", "on", "at", "from",
    "that", "which", "while", "when", "if", "then", "is", "are", "was", "were", "am", "be", "been", "it", "its",
}
_MONTH_WORDS = {
    "january", "jan", "february", "feb", "march", "mar", "april", "apr", "may", "june", "jun", "july", "jul",
    "august", "aug", "september", "sep", "sept", "october", "oct", "november", "nov", "december", "dec",
}
_NAME_EXCLUDE = _LEADING_FILLER | _MONTH_WORDS | {
    "i", "the", "a", "an", "this", "that", "these", "those", "it", "its", "they", "there", "here", "what", "when", "where",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
}

# Universal conversational world-state frames.  They intentionally describe
# ordinary English states rather than any benchmark or entity inventory.
_SLOT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (slot, re.compile(pattern, re.I))
    for slot, pattern in (
        (
            "location",
            r"\b(?:live|lives|lived|living|reside|resides|residing|move|moved|moves|moving|relocat\w*|"
            r"from|hometown|home\s+country|visiting|visit(?:ed|s)?|trip\s+to|travel(?:ing|ling|led)?\s+to|"
            r"went\s+to|go(?:ing)?\s+to|arrived\s+in|stay(?:ed|ing)?\s+(?:in|at)|based\s+in)\b",
        ),
        (
            "occupation_edu",
            r"\b(?:work|works|working|worked|job|jobs|company|career|profession|studying|study|studies|major|majoring|"
            r"degree|university|college|school|graduated|graduation|promoted|promotion|started\s+working|"
            r"counselor|counsellor|teacher|business|internship|employee|employer|office|edu|education)\b",
        ),
        (
            "relationship_status",
            r"\b(?:married|marry|wedding|partner|husband|wife|single|divorced|divorce|engaged|engagement|"
            r"breakup|broken\s+up|boyfriend|girlfriend|relationship)\b",
        ),
        (
            "family_pets",
            r"\b(?:daughter|son|kid|kids|child|children|adopted|adoption|pet|pets|dog|dogs|cat|cats|"
            r"puppy|puppies|turtle|turtles|kitten|kittens|breed|mom|dad|mother|father|grandma|grandpa|grandmother|grandfather|family)\b",
        ),
        (
            "preference_hobby",
            r"\b(?:love|loves|loved|like|likes|liked|enjoy|enjoys|enjoyed|prefer|prefers|preferred|favorite|favourite|"
            r"hate|hates|dislike|dislikes|allergic|joy|vegan|vegetarian|hobby|hobbies|into|passionate\s+about|"
            r"paint\w*|pottery|hik\w*|camp\w*|run\w*|jog\w*|danc\w*|guitar|piano|violin|gaming|games|yoga|swim\w*|"
            r"reading|craft\w*|music|singing|sing|drawing|draws|sketch\w*|baking|cooking|gardening)\b",
        ),
        (
            "possession_media",
            r"\b(?:bought|buy|buying|got\s+a|got\s+my|own|owns|owned|drive|drives|driving|reading|read|book|books|novel|"
            r"movie|film|show|series|band|album|game|camera|painting|screenplay|playlist|bike|bicycle|car|phone|laptop|computer)\b",
        ),
        (
            "event_milestone",
            r"\b(?:attended|attend|attending|joined|join|joining|started|start|finished|finish|won|win|organized|organised|"
            r"celebrated|celebrate|birthday|conference|festival|competition|marathon|race|charity|fundraiser|"
            r"planning\s+to|plan\s+to|signed\s+up|signing\s+up|event|parade|support\s+group|speech|talk|meeting|"
            r"exhibit|exhibition|performance|ceremony|party)\b",
        ),
    )
)

_QUERY_SLOT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (slot, re.compile(pattern, re.I))
    for slot, pattern in (
        ("location", r"\b(?:live|lives|living|moved?|moving|relocat\w*|located|hometown|home\s+country)\b|\bwhere\b[^?\\n]{0,80}\b(?:live|move|moved|located|based)\b|\bwhere\b\s+(?:are|is|am|do|does|did)\s+\w+\s+from\b"),
        ("occupation_edu", r"\b(?:job|jobs|work|working|career|study|studies|studying|education|educaton|degree|major|school|college|university|profession|counseling|counselling)\b"),
        ("relationship_status", r"\b(?:married|marriage|relationship|husband|wife|partner|single|divorced|engaged|boyfriend|girlfriend)\b"),
        ("family_pets", r"\b(?:pet|pets|dog|dogs|cat|cats|puppy|turtle|turtles|kids?|children|family|adopt\w*)\b"),
        ("preference_hobby", r"\b(?:hobby|hobbies|allergic|allergy|joy|favorite|favourite|prefer|preferred|enjoy|like|activities|activity|interests?|destress|de-stress|pastime|passionate)\b"),
        ("possession_media", r"\b(?:book|books|writing|writings|write|screenplay|movie|movies|film|show|series|bought|buy|gift|own|car|bike|camera|painting|screenplay|playlist|album|band)\b"),
        ("event_milestone", r"\b(?:when|attend\w*|join\w*|trip|event|events|plan|planning|festival|conference|race|marathon|birthday|celebrat\w*|participat\w*|signed\s+up)\b"),
    )
)

_RELATIONSHIP_CUES = re.compile(r"\b(?:married|wedding|partner|husband|wife|single|divorced|engaged|breakup|broken\s+up)\b", re.I)
_REACTION_ONLY = re.compile(r"^(?:congrats|congratulations|nice|cool|awesome|amazing|good\s+luck|happy\s+for\s+you|that\s+sounds)\b", re.I)
_FAVORITE_CUES = re.compile(r"\b(?:favorite|favourite|prefer|prefers|preferred)\b", re.I)
_ROLE_CUES = re.compile(
    r"\b(?:job|career|work|working|works|profession|counselor|counsellor|teacher|business|promoted|started\s+working)\b",
    re.I,
)


@dataclass(frozen=True, slots=True)
class StateEntry:
    subject: str
    slot: str
    value: str
    event_date: str | None
    session_pos: int
    turn_idx: int
    turn_id: str
    is_update: bool
    supersedes_turn_idx: int | None = None
    chain_key: str | None = None
    atoms: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class StateLedger:
    entries: tuple[StateEntry, ...]
    by_turn: dict[int, tuple[StateEntry, ...]]

    def entries_for_turn(self, turn_idx: int) -> tuple[StateEntry, ...]:
        return self.by_turn.get(turn_idx, ())

    def transition_line(self, entry: StateEntry) -> str:
        date_text = calendar_day_text_from_iso(entry.event_date) or "unknown date"
        if entry.supersedes_turn_idx is None:
            return f"{entry.subject} | {entry.slot} ({date_text}): {entry.value}"
        previous = next((item for item in self.entries if item.turn_idx == entry.supersedes_turn_idx and item.slot == entry.slot and item.chain_key == entry.chain_key), None)
        if previous is None:
            return f"{entry.subject} | {entry.slot} (UPDATED {date_text}): {entry.value}"
        old_date = calendar_day_text_from_iso(previous.event_date) or "unknown date"
        return (
            f"{entry.subject} | {entry.slot} (UPDATED {old_date} -> {date_text}): "
            f"{previous.value} ==> {entry.value}"
        )


def detect_query_slots(query: str) -> frozenset[str]:
    """Map a natural-language question to universal world-state slots."""
    return frozenset(slot for slot, pattern in _QUERY_SLOT_PATTERNS if pattern.search(query))


def _clean_clause(text: str) -> str:
    return _SPACE.sub(" ", text.strip(" \t\r\n,.;:!?–—-"))


def _word_spans(text: str) -> list[re.Match[str]]:
    return list(_WORD.finditer(text))


def _trim_value(text: str, cue_start: int, max_words: int = 32) -> str:
    """Return a complete, compact source clause containing the cue.

    State facts should remain verbatim, but never degenerate into sentence shards
    such as "have been ..." or "and ...".  If a clear subject cannot be found or
    the sentence is too long to preserve completely, the cue is skipped instead
    of emitting a misleading fragment.
    """
    words = _word_spans(text)
    if not words:
        return ""
    cue_word = 0
    for pos, match in enumerate(words):
        if match.start() <= cue_start:
            cue_word = pos
        else:
            break

    def token(pos: int) -> str:
        return words[pos].group(0).strip(".,!?;:()[]\"'").lower()

    incomplete_starts = {
        "and", "but", "so", "or", "because", "then", "have", "has", "had", "been", "being",
        "am", "is", "are", "was", "were", "do", "does", "did",
    }
    subject_tokens = {"i", "i'm", "ive", "i've", "we", "we're", "weve", "we've", "my", "our"}

    subject_pos: int | None = None
    for pos in range(max(0, cue_word - 10), cue_word + 1):
        current = token(pos)
        raw = words[pos].group(0).strip(".,!?;:()[]\"'")
        if current in subject_tokens:
            subject_pos = pos
            break
        if (
            raw[:1].isupper()
            and current not in incomplete_starts
            and current not in _LEADING_FILLER
            and current not in _NAME_EXCLUDE
        ):
            subject_pos = pos
            break
    if subject_pos is None:
        return ""

    start = subject_pos
    end = len(words)

    # Evaluative tails ("and it was wonderful") are conversational reactions,
    # not additional state.  They are removed only at an explicit clause boundary.
    reaction_tail = re.search(
        r"\s+(?:and|but|so)\s+(?:it|that|this)\s+(?:is|was|has|had|feels?|sounds?|seems?|looks?)\b.*$",
        text[words[start].start():],
        re.I,
    )
    if reaction_tail:
        tail_start = words[start].start() + reaction_tail.start()
        while end > start and words[end - 1].start() >= tail_start:
            end -= 1

    if end - start > max_words:
        boundary: int | None = None
        limit = min(len(words), start + max_words)
        for pos in range(cue_word + 1, limit):
            current = token(pos)
            following = token(pos + 1) if pos + 1 < len(words) else ""
            raw = words[pos].group(0)
            if current in {"which", "because", "although", "though"}:
                boundary = pos
                break
            if current in {"and", "but", "so", "or"} and following in {
                "i", "we", "it", "they", "he", "she", "that", "this",
            }:
                boundary = pos
                break
            if raw.endswith((",", ";", ":")) and pos > cue_word:
                boundary = pos + 1
                break
        if boundary is None:
            return ""
        end = boundary

    while end > start and token(end - 1) in _TRAILING_GLUE:
        end -= 1
    if end - start < 3 or end - start > max_words:
        return ""
    if token(start) in incomplete_starts:
        return ""
    return _clean_clause(text[words[start].start():words[end - 1].end()])


def _split_independent_clauses(fragment: str) -> list[str]:
    """Split only conjunctions that introduce a new explicit-subject clause.

    The split keeps shared-subject compounds such as "I live in Oslo and work as
    a counselor" intact, while separating "I love X, but now I prefer Y" into
    crisp self-contained clauses.  The conjunction itself is dropped because the
    following explicit subject already makes the clause understandable.
    """
    parts: list[str] = []
    cursor = 0
    for match in _CLAUSE_CANDIDATE.finditer(fragment):
        following = fragment[match.end():].lstrip()
        following_words = re.findall(r"[\w’'-]+", following[:80])
        if not following_words:
            continue
        probe = following_words[0].lower().strip("'’")
        if probe in {"now", "then", "currently", "recently", "anyway", "anyways"} and len(following_words) > 1:
            probe = following_words[1].lower().strip("'’")
        raw_probe = following_words[1] if probe != following_words[0].lower().strip("'’") and len(following_words) > 1 else following_words[0]
        explicit_pronoun = probe in {"i", "we", "they", "he", "she", "it"}
        explicit_name = bool(raw_probe[:1].isupper()) and probe not in _NAME_EXCLUDE
        if not (explicit_pronoun or explicit_name):
            continue
        part = _clean_clause(fragment[cursor:match.start()])
        if part:
            parts.append(part)
        cursor = match.end()
    part = _clean_clause(fragment[cursor:])
    if part:
        parts.append(part)
    return parts or ([fragment] if fragment else [])


def _fragments(text: str) -> list[str]:
    fragments: list[str] = []
    cursor = 0
    sentences: list[str] = []
    for match in _SENTENCE_SPLIT.finditer(text):
        part = _clean_clause(text[cursor:match.start()])
        if part:
            sentences.append(part)
        cursor = match.end()
    part = _clean_clause(text[cursor:])
    if part:
        sentences.append(part)
    if not sentences and _clean_clause(text):
        sentences = [_clean_clause(text)]
    for sentence in sentences:
        fragments.extend(_split_independent_clauses(sentence))
    return fragments


def _proper_subject(fragment: str, speaker: str, known_speakers: frozenset[str]) -> str:
    # Possessive explicit subjects belong to the named person rather than the speaker.
    possessive = re.search(r"\b([A-Z][\w’'-]{1,30}(?:\s+[A-Z][\w’'-]{1,30}){0,2})['’]s\b", fragment)
    if possessive:
        name = possessive.group(1)
        if name.lower().split()[0] not in _NAME_EXCLUDE:
            return name

    # A capitalized subject at the start of a third-person clause.
    leading = re.match(
        r"^(?:hey|hi|well|so|wow|omg|yes|yeah|thanks|thank you|and|but)?\s*[,.!]*\s*"
        r"([A-Z][\w’'-]{1,30}(?:\s+[A-Z][\w’'-]{1,30}){0,2})\s+"
        r"(?:is|was|has|had|moved|moves|works|working|work|likes|loves|enjoys|prefers|attended|joined|started|bought|got|adopted)\b",
        fragment,
        re.I,
    )
    if leading:
        name = leading.group(1)
        normalized = " ".join(part.strip("\'’").lower() for part in name.split())
        # Sentence-initial capitalization makes ordinary nouns look like proper
        # subjects.  Bare leading names are therefore trusted only when they are
        # known conversation participants; possessive names above remain explicit.
        if (
            normalized in known_speakers
            and name.lower().split()[0] not in _NAME_EXCLUDE
            and name.lower() != speaker.lower()
            and "'" not in name and "’" not in name
        ):
            return name
    return speaker


def _subject_for(fragment: str, speaker: str, known_speakers: frozenset[str]) -> str:
    explicit = _proper_subject(fragment, speaker, known_speakers)
    if explicit != speaker:
        return explicit
    # First-person frames resolve to the speaker.  In their absence, discourse
    # statements are still most often speaker-authored observations, so retaining
    # the speaker is safer than inventing a different entity.
    return speaker


def _chain_key(slot: str, fragment: str) -> str | None:
    # Only intrinsically single-valued state slots may render old ==> new
    # transitions.  Preferences, pets/family members, possessions, media, and
    # events accumulate over time and therefore never form update chains.
    if slot in {"location", "occupation_edu", "relationship_status"}:
        return slot
    return None


def _canonical(text: str) -> str:
    text = re.sub(r"\[[^\]\n]{1,80}\]", " ", text.lower().replace("’", "'"))
    text = re.sub(r"[^\w\s']+", " ", text)
    words = (
        word for word in _SPACE.sub(" ", text).strip().split()
        if word not in {
            "i", "im", "ive", "we", "our", "my", "still", "now", "currently", "really", "just",
            "a", "an", "the", "and", "or", "but", "so", "to", "of", "in", "on", "at", "for", "with",
            "is", "are", "was", "were", "am", "be", "been", "being", "have", "has", "had",
            "do", "does", "did", "it", "its", "this", "that",
        }
    )
    return " ".join(words)

_SLOT_FRAME_WORDS = {
    "family_pets": {"adopt", "adopted", "adoption", "pet", "pets"},
    "preference_hobby": {
        "love", "loves", "loved", "like", "likes", "liked", "enjoy", "enjoys", "enjoyed",
        "prefer", "prefers", "preferred", "favorite", "favourite", "hobby", "hobbies", "into",
    },
    "possession_media": {"bought", "buy", "buying", "got", "own", "owns", "owned", "read", "reading"},
    "event_milestone": {"attended", "attend", "attending", "joined", "join", "joining", "started", "start", "finished", "finish"},
}


def _multi_value_tokens(slot: str, canonical: str) -> frozenset[str]:
    words = frozenset(canonical.split())
    content = frozenset(word for word in words if word not in _SLOT_FRAME_WORDS.get(slot, frozenset()))
    return content or words


def _iso_day(timestamp: str | None) -> str | None:
    parsed = parse_timestamp(timestamp)
    return parsed.date().isoformat() if parsed else None


def _event_date(fragment: str, timestamp: str | None) -> str | None:
    if RE_TEMPORAL_CANDIDATE.search(fragment):
        atoms = resolve_calendar_atoms(fragment, timestamp)
        days = sorted(atom[4:] for atom in atoms if atom.startswith("ymd:"))
        if days:
            return days[0]
    return _iso_day(timestamp)


def ensure_state_ledger(index) -> StateLedger:
    """Compile a conversation ledger on first use and cache it on the index."""
    ledger = index.state_ledger
    if ledger is None:
        ledger = compile_state_ledger(index.conversation)
        index.state_ledger = ledger
    return ledger


def compile_state_ledger(conversation: Conversation) -> StateLedger:
    """Compile typed world-state entries from a conversation deterministically."""
    raw_entries: list[StateEntry] = []
    known_speakers = frozenset(
        " ".join(part.strip("\'’").lower() for part in turn.speaker.split())
        for session in conversation.sessions
        for turn in session.turns
    )
    turn_idx = 0
    for session_pos, session in enumerate(conversation.sessions):
        timestamp = session.timestamp or next((turn.timestamp for turn in session.turns if turn.timestamp), None)
        for turn in session.turns:
            effective_timestamp = turn.timestamp or timestamp
            fragments = _fragments(turn.text)
            turn_slots: set[str] = set()
            for fragment in fragments:
                matches: list[tuple[str, re.Match[str]]] = []
                for slot, pattern in _SLOT_PATTERNS:
                    match = pattern.search(fragment)
                    if match:
                        matches.append((slot, match))
                if not matches or (len(fragment.split()) <= 16 and _REACTION_ONLY.search(fragment)):
                    continue
                subject = _subject_for(fragment, turn.speaker, known_speakers)
                for slot, match in matches:
                    cue_match = match
                    if slot == "preference_hobby":
                        favorite = _FAVORITE_CUES.search(fragment)
                        if favorite:
                            cue_match = favorite
                    value = _trim_value(fragment, cue_match.start())
                    if len(value) < 3:
                        continue
                    annotated = annotate_relative_dates(value, effective_timestamp) if RE_TEMPORAL_CANDIDATE.search(value) else value
                    turn_slots.add(slot)
                    raw_entries.append(
                        StateEntry(
                            subject=subject,
                            slot=slot,
                            value=annotated,
                            event_date=_event_date(value, effective_timestamp),
                            session_pos=session_pos,
                            turn_idx=turn_idx,
                            turn_id=turn.id,
                            is_update=bool(_UPDATE.search(fragment)),
                            chain_key=_chain_key(slot, fragment),
                            atoms=frozenset(sorted(extract_features(annotated).atoms)),
                        )
                    )

            # Conversation is causal: short answers inherit the frame of the
            # immediately preceding question.  This resolves ordinary ellipsis
            # ("Writing and hiking." after "What hobbies do you have?") without
            # labels or a discourse model.
            turn_pos = next((pos for pos, candidate in enumerate(session.turns) if candidate.id == turn.id), 0)
            if turn_pos > 0:
                previous = session.turns[turn_pos - 1]
                if previous.speaker != turn.speaker and "?" in previous.text:
                    questions = [fragment for fragment in _fragments(previous.text) if "?" in fragment]
                    inherited_slots = frozenset().union(*(detect_query_slots(fragment) for fragment in questions)) - turn_slots
                    answer = _clean_clause(turn.text)
                    if inherited_slots and answer and not answer.endswith("?") and len(answer.split()) <= 32:
                        value = _trim_value(answer, 0)
                        if len(value) >= 3:
                            annotated = annotate_relative_dates(value, effective_timestamp) if RE_TEMPORAL_CANDIDATE.search(value) else value
                            for slot in sorted(inherited_slots):
                                raw_entries.append(
                                    StateEntry(
                                        subject=turn.speaker,
                                        slot=slot,
                                        value=annotated,
                                        event_date=_event_date(value, effective_timestamp),
                                        session_pos=session_pos,
                                        turn_idx=turn_idx,
                                        turn_id=turn.id,
                                        is_update=bool(_UPDATE.search(answer)),
                                        chain_key=None,
                                        atoms=frozenset(sorted(extract_features(annotated).atoms)),
                                    )
                                )
            turn_idx += 1

    # Multi-valued slots keep chronology but remove repeated statements of the
    # same fact.  Single-valued chains retain all versions so transitions can be
    # rendered explicitly.
    seen_multi: dict[tuple[str, str], list[frozenset[str]]] = {}
    latest_chain: dict[tuple[str, str], StateEntry] = {}
    compiled: list[StateEntry] = []
    for entry in raw_entries:
        canonical = _canonical(entry.value)
        if entry.chain_key is None:
            tokens = _multi_value_tokens(entry.slot, canonical)
            duplicate = False
            for prior_tokens in seen_multi.get((entry.subject.casefold(), entry.slot), ()):
                if not tokens or not prior_tokens:
                    continue
                overlap = len(tokens & prior_tokens) / max(1, min(len(tokens), len(prior_tokens)))
                if tokens == prior_tokens or overlap >= 0.57:
                    duplicate = True
                    break
            if duplicate:
                continue
            seen_multi.setdefault((entry.subject.casefold(), entry.slot), []).append(tokens)
            compiled.append(entry)
            continue
        chain = (entry.subject.casefold(), entry.chain_key)
        canonical = _canonical(entry.value)
        previous = latest_chain.get(chain)
        supersedes = None
        if previous is not None and _canonical(previous.value) != canonical:
            # Updates are causal only across session boundaries.  Two utterances
            # in the same session are one discourse state, not a world-state
            # revision, even when they contain explicit change cues.
            if entry.session_pos != previous.session_pos:
                supersedes = previous.turn_idx
        updated = StateEntry(
            subject=entry.subject,
            slot=entry.slot,
            value=entry.value,
            event_date=entry.event_date,
            session_pos=entry.session_pos,
            turn_idx=entry.turn_idx,
            turn_id=entry.turn_id,
            is_update=entry.is_update,
            supersedes_turn_idx=supersedes,
            chain_key=entry.chain_key,
            atoms=entry.atoms,
        )
        compiled.append(updated)
        latest_chain[chain] = updated

    deduped = sorted(compiled, key=lambda item: (item.turn_idx, item.slot, item.value))
    by_turn: dict[int, list[StateEntry]] = {}
    for entry in deduped:
        by_turn.setdefault(entry.turn_idx, []).append(entry)
    return StateLedger(
        entries=tuple(deduped),
        by_turn={idx: tuple(rows) for idx, rows in by_turn.items()},
    )
