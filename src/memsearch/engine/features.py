"""Multiscale lexical and entity features for ChronoResonance.

Only the Python standard library is used in this package.
"""

from __future__ import annotations

import re
from functools import lru_cache
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable

from memsearch.types import Conversation, Turn

_WORD_RE = re.compile(
    r"[$€£]?\d+(?:,\d{3})*(?:\.\d+)?(?:%| percent)?|[A-Za-z]+(?:['’][A-Za-z]+)?|\d+(?:[/:-]\d+)+",
    re.UNICODE,
)
_QUOTED_RE = re.compile(r"(?<!\w)[\"'‘“]([^\"'”’\n]{2,120})[\"'”’](?!\w)")
_SPACE_RE = re.compile(r"\s+")

STOPWORDS = frozenset(
    """
    a an the and or but if then than so because as while of at by for with about into through during before after
    above below to from up down in out on off over under again further once here there when where why how all any
    both each few more most other some such no nor not only own same too very can will just don should now i me my
    myself we our ours ourselves you your yours yourself yourselves he him his himself she her hers herself it its
    itself they them their theirs themselves what which who whom this that these those am is are was were be been
    being have has had having do does did doing would could ought im ive id ill youre youve youll youd hes shes
    its were theyre theyve theyll theyd isnt arent wasnt werent dont doesnt didnt wont wouldnt shouldnt couldnt
    mustnt lets let yes yeah yep nope okay ok hi hello hey thanks thank please really actually basically literally
    kind sort lot lots much many much anyway anyways thing things something anything everything nothing someone
    anyone everyone one ones way ways get gets got getting make makes made making take takes took taking go goes
    went going come comes came coming know knows knew knowing think thinks thought thinking want wants wanted
    wanting see sees saw seeing look looks looked looking say says said saying tell tells told telling use uses used
    using well also even still yet already maybe perhaps probably definitely certainly right left good great nice
    bad new old little big long short high low early late first last next previous every always never often sometimes
    usually today tomorrow yesterday tonight morning afternoon evening night week weekend month year day days time times
    """.split()
)

_QUESTION_FILLER = frozenset(
    "what when where which who whom why how did do does is are was were can could would should many much".split()
)

_NUMBER_WORDS = {
    "zero": "0", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
    "thirteen": "13", "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30", "forty": "40",
    "fifty": "50", "sixty": "60", "seventy": "70", "eighty": "80", "ninety": "90",
    "hundred": "100", "thousand": "1000", "million": "1000000", "half": "0.5", "quarter": "0.25",
    # "one" is intentionally omitted: it is heavily ambiguous in ordinary prose.
}

_ENTITY_LEAD_DROP = {
    "hey", "hi", "hello", "wow", "well", "yes", "yeah", "yep", "no", "thanks", "thank",
    "sure", "okay", "ok", "what", "how", "when", "where", "which", "who", "whom", "why",
    "did", "do", "does", "is", "are", "was", "were", "can", "could", "would", "should",
    "have", "has", "had", "the", "a", "an", "this", "that", "these", "those", "it", "its",
    "i", "im", "ive", "you", "your", "we", "our", "they", "their", "there", "here", "so",
    "and", "but", "or", "if", "then", "also", "just", "really", "actually", "oh", "aww",
}

_IRREGULAR_ROOTS = {
    "children": "child", "childs": "child", "men": "man", "women": "woman", "people": "person",
    "mice": "mouse", "teeth": "tooth", "feet": "foot", "geese": "goose", "lives": "life",
    "wives": "wife", "knives": "knife", "leaves": "leaf", "wolves": "wolf", "bought": "buy",
    "brought": "bring", "caught": "catch", "taught": "teach", "driven": "drive", "drove": "drive",
    "ridden": "ride", "rode": "ride", "written": "write", "wrote": "write", "spoken": "speak",
    "spoke": "speak", "broken": "break", "broke": "break", "chosen": "choose", "chose": "choose",
    "ate": "eat", "eaten": "eat", "drank": "drink", "drunk": "drink", "ran": "run", "won": "win",
    "lost": "lose", "spent": "spend", "kept": "keep", "left": "leave", "felt": "feel", "slept": "sleep",
    "met": "meet", "grew": "grow", "grown": "grow", "flew": "fly", "flown": "fly", "began": "begin",
    "begun": "begin", "became": "become", "became": "become", "found": "find", "held": "hold",
    "heard": "hear", "paid": "pay", "read": "read", "said": "say", "saw": "see", "sold": "sell",
    "sent": "send", "stood": "stand", "took": "take", "taken": "take", "went": "go", "gone": "go",
}


def normalize_space(text: str) -> str:
    return _SPACE_RE.sub(" ", text.strip().lower())


@lru_cache(maxsize=65536)
def morphological_root(word: str) -> str:
    """Small deterministic English inflection normalizer.

    This is intentionally conservative for short words and is not a Porter or
    Snowball stemmer implementation.
    """
    w = word.lower().replace("’", "'")
    if w.endswith("'s"):
        w = w[:-2]
    elif w.endswith("'"):
        w = w[:-1]
    if not w or not w.isalpha():
        return w
    if w in _IRREGULAR_ROOTS:
        return _IRREGULAR_ROOTS[w]
    if w == "edu" or w.startswith("educa"):
        return "education"
    if len(w) <= 3:
        return w

    original = w
    if len(w) > 5 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 5 and w.endswith("ied"):
        w = w[:-3] + "y"
    elif len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
        if len(w) >= 2 and w[-1] == w[-2] and w[-1] not in "aeiou":
            w = w[:-1]
        if len(w) > 2 and w.endswith("e"):
            w = w[:-1]
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
        if len(w) >= 2 and w[-1] == w[-2] and w[-1] not in "aeiou":
            w = w[:-1]
        if len(w) > 2 and w.endswith("e"):
            w = w[:-1]
    elif len(w) > 6 and w.endswith("ly"):
        w = w[:-2]
    elif len(w) > 6 and w.endswith("ful"):
        w = w[:-3]
    elif len(w) > 7 and w.endswith("ion"):
        w = w[:-3]
    elif len(w) > 7 and w.endswith("ment"):
        w = w[:-4]
    elif len(w) > 4 and w.endswith("es") and (
        w[:-2].endswith(("s", "x", "z", "ch", "sh")) or w[:-2].endswith("o")
    ):
        w = w[:-2]
    elif len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]

    if w.endswith("e") and len(w) > 3 and original.endswith(("ing", "ed")):
        w = w[:-1]
    return w or original


@lru_cache(maxsize=16384)
def normalize_number(text: str) -> str | None:
    t = text.strip().lower().replace("percent", "%").replace(" ", "")
    t = t.lstrip("$€£").rstrip("%")
    t = t.replace(",", "")
    if not re.fullmatch(r"\d+(?:\.\d+)?(?:[/:-]\d+)*", t):
        return None
    if "/" in t or ":" in t or "-" in t:
        return t
    try:
        value = float(t)
    except ValueError:
        return None
    if value.is_integer():
        return str(int(value))
    return ("%f" % value).rstrip("0").rstrip(".")


@dataclass(slots=True)
class FeatureSet:
    atoms: Counter[str] = field(default_factory=Counter)
    positions: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))
    roots: tuple[str, ...] = ()
    token_count: int = 0
    entities: frozenset[str] = frozenset()

    def add(self, atom: str, position: int, amount: int = 1) -> None:
        self.atoms[atom] += amount
        if position >= 0 and len(self.positions[atom]) < 12:
            self.positions[atom].append(position)

    def copy(self) -> "FeatureSet":
        return FeatureSet(Counter(self.atoms), defaultdict(list, {k: list(v) for k, v in self.positions.items()}), self.roots, self.token_count, self.entities)


def _entity_spans(tokens: list[tuple[str, str, int]]) -> list[tuple[str, int]]:
    spans: list[tuple[str, int]] = []
    i = 0
    while i < len(tokens):
        raw, lower, pos = tokens[i]
        if raw[:1].isupper() and lower != "i" and len(lower) > 1 and lower.isalpha():
            parts = [raw]
            start = pos
            j = i + 1
            while j < len(tokens):
                nxt_raw, nxt_lower, _ = tokens[j]
                connector = nxt_lower in {"of", "the", "and", "for", "de", "del", "van", "von"}
                if nxt_raw[:1].isupper() and len(nxt_lower) > 1:
                    parts.append(nxt_raw)
                    j += 1
                    continue
                if connector and j + 1 < len(tokens) and tokens[j + 1][0][:1].isupper():
                    parts.append(nxt_raw)
                    j += 1
                    continue
                break
            while parts and morphological_root(parts[0].lower().strip(".,")) in _ENTITY_LEAD_DROP:
                parts.pop(0)
            phrase = normalize_space(" ".join(parts))
            # Reject one-off sentence-opening noise.  A genuinely named entity is
            # normally multiword, recurrently capitalized, quoted, or not in the
            # discourse-opener inventory handled above.
            if len(phrase) > 1 and phrase not in {"i", "the", "a", "an"} and (
                len(parts) > 1 or morphological_root(phrase) not in STOPWORDS
            ):
                spans.append((phrase, start))
            i = max(j, i + 1)
        else:
            i += 1
    return spans


def extract_features(text: str, speaker: str | None = None) -> FeatureSet:
    """Extract canonical lexeme, entity, numeric, and compressed bigram atoms."""
    fs = FeatureSet()
    matches = list(_WORD_RE.finditer(text))
    match_starts = [match.start() for match in matches]
    fs.token_count = len(matches)
    tokens: list[tuple[str, str, int]] = []
    content_roots: list[tuple[str, int]] = []

    for pos, match in enumerate(matches):
        raw = match.group(0)
        lower = raw.lower().replace("’", "'")
        tokens.append((raw, lower, pos))
        if raw[:1].isdigit() or raw[:1] in "$€£":
            number = normalize_number(raw)
            if number is not None:
                fs.add(f"num:{number}", pos)
                continue
        if lower in _NUMBER_WORDS:
            fs.add(f"num:{_NUMBER_WORDS[lower]}", pos)
        if lower.isalpha():
            root = morphological_root(lower)
            if root and root not in STOPWORDS and len(root) > 1:
                fs.add(f"lex:{root}", pos)
                if len(lower) >= 6:
                    fs.add(f"pre:{root[:5]}", pos)
                content_roots.append((root, pos))

    for (r1, p1), (r2, _p2) in zip(content_roots, content_roots[1:]):
        if r1 != r2:
            fs.add(f"bi:{r1}_{r2}", p1)

    entities: set[str] = set()
    for phrase, pos in _entity_spans(tokens):
        entities.add(phrase)
        fs.add(f"ent:{phrase}", pos)
    for match in _QUOTED_RE.finditer(text):
        phrase = normalize_space(match.group(1))
        words = [w for w in re.findall(r"[A-Za-z0-9]+", phrase) if w]
        if 1 <= len(words) <= 8:
            entities.add(phrase)
            prefix_pos = bisect_left(match_starts, match.start(1))
            fs.add(f"ent:{phrase}", prefix_pos)

    if speaker:
        speaker_phrase = normalize_space(speaker)
        if speaker_phrase:
            entities.add(speaker_phrase)
            fs.add(f"ent:{speaker_phrase}", -1)
    fs.entities = frozenset(entities)
    fs.roots = tuple(root for root, _ in content_roots)
    fs.positions = defaultdict(list, {k: v for k, v in fs.positions.items()})
    return fs


@dataclass(slots=True)
class TurnRecord:
    turn: Turn
    global_index: int
    session_pos: int
    session_index: int
    features: FeatureSet
    temporal_atoms: frozenset[str] = frozenset()
    persona_density: float = 0.0
    state_update: float = 0.0
    token_cost: int = 0


@dataclass(slots=True)
class ConversationIndex:
    conversation: Conversation
    records: list[TurnRecord]
    df_turn: Counter[str]
    df_session: Counter[str]
    feature_turns: dict[str, list[int]]
    postings: dict[str, tuple[int, ...]]
    turn_pos_in_session: list[int]
    adjacent_atoms: list[frozenset[str]]
    session_feature_sets: list[set[str]]
    session_records: list[list[int]]
    session_ids: list[str]
    session_header_costs: dict[int, int]
    token_cost_backend: str | None = None
    cooccurrence_field: object | None = None
    state_ledger: object | None = None

    @property
    def turn_count(self) -> int:
        return len(self.records)

    @property
    def session_count(self) -> int:
        return len(self.session_ids)


def adjacent_indices(index: ConversationIndex, atom: str) -> set[int]:
    """Return turns whose immediate same-session exchange neighbor contains ``atom``."""
    out: set[int] = set()
    for source in index.postings.get(atom, ()):
        rows = index.session_records[index.records[source].session_pos]
        pos = index.turn_pos_in_session[source]
        if pos > 0:
            out.add(rows[pos - 1])
        if pos + 1 < len(rows):
            out.add(rows[pos + 1])
    return out


def add_atoms(fs: FeatureSet, atoms: Iterable[str]) -> None:
    for atom in atoms:
        fs.add(atom, -1)


def build_conversation_index(conversation: Conversation, temporal_resolver=None, stance_functions=None) -> ConversationIndex:
    """Build the per-conversation inverted index used by all resonance pulses."""
    records: list[TurnRecord] = []
    df_turn: Counter[str] = Counter()
    df_session: Counter[str] = Counter()
    feature_turns: dict[str, list[int]] = defaultdict(list)
    session_feature_sets: list[set[str]] = []
    session_records: list[list[int]] = []
    session_ids: list[str] = []
    global_index = 0

    for session_pos, session in enumerate(conversation.sessions):
        session_ids.append(session.id)
        session_feature_sets.append(set())
        session_records.append([])
        for turn in session.turns:
            fs = extract_features(turn.text, speaker=turn.speaker)
            temporal_atoms = frozenset(temporal_resolver(turn.text, turn.timestamp or session.timestamp)) if temporal_resolver else frozenset()
            add_atoms(fs, temporal_atoms)
            persona = state = 0.0
            if stance_functions is not None:
                persona_fn, state_fn = stance_functions
                persona = persona_fn(turn)
                state = state_fn(turn)
            from memsearch.engine.anticipation import add_trigger_atoms, is_self_utterance

            add_trigger_atoms(
                fs,
                persona_density=persona,
                state_update=state,
                self_utterance=is_self_utterance(turn.text),
            )
            record = TurnRecord(
                turn=turn,
                global_index=global_index,
                session_pos=session_pos,
                session_index=turn.turn_index,
                features=fs,
                temporal_atoms=temporal_atoms,
                persona_density=persona,
                state_update=state,
            )
            records.append(record)
            for atom in fs.atoms:
                df_turn[atom] += 1
                feature_turns[atom].append(global_index)
                session_feature_sets[session_pos].add(atom)
            session_records[session_pos].append(global_index)
            global_index += 1

    for atoms in session_feature_sets:
        for atom in atoms:
            df_session[atom] += 1

    turn_pos_in_session = [0] * len(records)
    for rows in session_records:
        for pos_in_session, turn_index in enumerate(rows):
            turn_pos_in_session[turn_index] = pos_in_session

    adjacent_atoms: list[frozenset[str]] = []
    for i, record in enumerate(records):
        rows = session_records[record.session_pos]
        pos_in_session = turn_pos_in_session[i]
        atoms: set[str] = set()
        if pos_in_session > 0:
            atoms.update(records[rows[pos_in_session - 1]].features.atoms)
        if pos_in_session + 1 < len(rows):
            atoms.update(records[rows[pos_in_session + 1]].features.atoms)
        frozen = frozenset(atoms)
        adjacent_atoms.append(frozen)

    index = ConversationIndex(
        conversation=conversation,
        records=records,
        df_turn=df_turn,
        df_session=df_session,
        feature_turns=dict(feature_turns),
        postings={atom: tuple(rows) for atom, rows in feature_turns.items()},
        turn_pos_in_session=turn_pos_in_session,
        adjacent_atoms=adjacent_atoms,
        session_feature_sets=session_feature_sets,
        session_records=session_records,
        session_ids=session_ids,
        session_header_costs={},
    )
    from memsearch.engine.cooccur import build_cooccurrence_field

    index.cooccurrence_field = build_cooccurrence_field(index)
    from memsearch.engine.state_ledger import compile_state_ledger

    index.state_ledger = compile_state_ledger(conversation)
    return index
