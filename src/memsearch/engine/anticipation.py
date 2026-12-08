"""Universal anticipatory concept triggers for associative memory retrieval.

The trigger inventory is deliberately small, deterministic, and domain-general.
It uses ordinary English activity, relationship, and lifestyle concepts only;
no model calls, trained weights, or benchmark-specific terms are involved.
"""

from __future__ import annotations

import re
from collections import Counter

from memsearch.engine.features import ConversationIndex, FeatureSet, morphological_root

TRIGGER_LEXEMES: dict[str, tuple[str, ...]] = {
    "art_craft": (
        "paint", "watercolor", "draw", "sketch", "pottery", "clay", "sculpt", "photo", "camera",
        "gallery", "museum", "craft", "knit", "sew", "origami", "jewelry", "canvas",
        "studio", "exhibition",
    ),
    "outdoor_nature": (
        "hike", "camp", "trail", "mountain", "forest", "park", "lake", "beach",
        "kayak", "climb", "garden", "plant", "bird", "wildlife", "tent", "backpack",
        "nature",
    ),
    "fitness_sport": (
        "run", "marathon", "gym", "yoga", "swim", "bike", "cycle", "workout",
        "basketball", "soccer", "tennis", "dance", "ballet", "martial", "bootcamp",
        "coach", "team",
    ),
    "food_diet": (
        "cook", "bake", "recipe", "vegan", "vegetarian", "allergic", "gluten",
        "restaurant", "cafe", "coffee", "tea", "wine", "beer", "sushi", "pasta",
        "spicy", "kitchen", "meal",
    ),
    "pets_animals": (
        "dog", "cat", "puppy", "kitten", "adopt", "shelter", "vet", "pet", "breed",
        "parrot", "hamster", "fish", "rescue", "walk",
    ),
    "family_rel": (
        "married", "wedding", "partner", "husband", "wife", "boyfriend", "girlfriend",
        "daughter", "son", "kids", "children", "mom", "dad", "sister", "brother",
        "aunt", "uncle", "parent", "single", "divorce", "baby",
    ),
    "career_edu": (
        "job", "work", "career", "company", "startup", "office", "interview",
        "promotion", "degree", "university", "college", "major", "study", "class",
        "course", "mentor", "counselor", "teacher", "engineer", "doctor", "lawyer",
        "business",
    ),
    "books_media": (
        "book", "novel", "read", "author", "movie", "film", "cinema", "series",
        "show", "anime", "comic", "podcast", "documentary", "fantasy", "sci",
        "mystery", "screenplay", "write", "script",
    ),
    "music_perf": (
        "music", "song", "band", "concert", "guitar", "piano", "violin", "drum",
        "sing", "album", "vinyl", "playlist", "festival", "orchestra", "jazz", "rock",
    ),
    "travel_place": (
        "travel", "trip", "flight", "vacation", "hotel", "city", "country", "state",
        "island", "abroad", "passport", "roadtrip", "visit", "move", "relocate",
        "apartment", "house",
    ),
    "tech_gaming": (
        "game", "gaming", "console", "pc", "laptop", "phone", "app", "code",
        "software", "camera", "gadget", "vr", "headset", "keyboard", "stream",
    ),
    "charity_comm": (
        "volunteer", "charity", "donate", "fundraiser", "activist", "community",
        "support", "group", "shelter", "nonprofit", "cause", "pride", "lgbtq",
        "mental", "therapy",
    ),
    "fashion_style": (
        "clothes", "dress", "fashion", "outfit", "shoes", "style", "boutique",
        "design", "jewelry", "hair", "tattoo", "vintage",
    ),
    "finance_buy": (
        "buy", "bought", "price", "budget", "cost", "save", "invest", "rent",
        "mortgage", "gift", "present", "shop", "store", "brand", "subscription",
    ),
    "health_med": (
        "doctor", "dentist", "hospital", "checkup", "medicine", "surgery", "injury",
        "sleep", "stress", "anxiety", "therapy", "diet", "clinic",
    ),
    "values_traits": (
        "kind", "creative", "determined", "supportive", "ambitious", "introverted",
        "extroverted", "adventurous", "empathetic", "patient", "disciplined",
        "organized", "generous", "passionate",
    ),
}

# Abstract associative-query words are universal forward references: an
# "activity" question is asking for instances of ordinary life-concept families
# even when the query does not name any one instance.  Direct family lexemes
# remain stronger because inferred priors receive only one count below.
EXPERIENCE_FAMILIES = frozenset({
    "art_craft", "outdoor_nature", "fitness_sport", "food_diet", "pets_animals",
    "books_media", "music_perf", "travel_place", "tech_gaming", "charity_comm",
    "fashion_style", "values_traits",
})
_ACTIVITY_CUE_RE = re.compile(
    r"\b(?:activities|activity|hobb(?:y|ies)|interests?|favou?rite|gifts?|"
    r"recommend(?:ation)?s?|suggest(?:ion)?s?|enjoy|like|prefer|leisure|pastime)\b",
    re.IGNORECASE,
)
_IDENTITY_CUE_RE = re.compile(
    r"\b(?:identity|personality|character|kind\s+of\s+person|type\s+of\s+person|values?|leaning|political|belief|opinion|viewpoint)\b",
    re.IGNORECASE,
)
_RELATIONSHIP_CUE_RE = re.compile(r"\b(?:relationship|relational|status)\b", re.IGNORECASE)


def prior_trigger_families(query_text: str) -> frozenset[str]:
    """Infer broad universal concept families named only abstractly by a query."""
    families: set[str] = set()
    if _ACTIVITY_CUE_RE.search(query_text):
        families.update(EXPERIENCE_FAMILIES)
    if _IDENTITY_CUE_RE.search(query_text):
        families.update({"values_traits", "charity_comm", "career_edu", "art_craft"})
    if _RELATIONSHIP_CUE_RE.search(query_text):
        families.add("family_rel")
    return frozenset(families)


def _trigger_key(root: str) -> str:
    # The shared morphology normalizer intentionally keeps final-e stems in a
    # few inflection paths.  Collapse that last ambiguity only inside this
    # trigger inventory so "hike" and "hiking" remain the same concept while
    # the primary lexical atoms keep their established canonical form.
    return root[:-1] if len(root) > 3 and root.endswith("e") else root


def _root_lexeme(lexeme: str) -> str:
    return _trigger_key(morphological_root(lexeme.lower().replace("-", " ").split()[0]))


TRIGGER_ROOTS: dict[str, frozenset[str]] = {
    family: frozenset(root for root in (_root_lexeme(lexeme) for lexeme in lexemes) if root)
    for family, lexemes in TRIGGER_LEXEMES.items()
}

_SELF_RE = re.compile(r"\b(?:i|me|my|mine|myself|we|our|ours|us)\b", re.IGNORECASE)
_ANTICIPATION_CUE_RE = re.compile(
    r"\b(?:likely|recommend(?:ation|ations)?s?|suggest(?:ion|ions)?s?|gifts?|advice|"
    r"personality|identity|relationship|status|leaning|political|suitable|prefer(?:ence|ences)?s?|favou?rite|hobb(?:y|ies)|activities|"
    r"interested\s+in|kind\s+of\s+person|type\s+of\s+person|best\s+suite?d?|"
    r"fields?|open\s+ended|what\s+kind|which\s+kind|probably|inference)\b|"
    r"\bwould\b[^\n.!?]{0,90}\b(?:like|enjoy|prefer)\b",
    re.IGNORECASE,
)


def has_anticipation_cue(query: str) -> bool:
    """Whether a query asks for associative, preference, or inference evidence."""
    return bool(_ANTICIPATION_CUE_RE.search(query))


def is_self_utterance(text: str) -> bool:
    return bool(_SELF_RE.search(text))


def trigger_atoms_from_features(
    features: FeatureSet,
    *,
    persona_density: float = 0.0,
    state_update: float = 0.0,
    self_utterance: bool = False,
) -> Counter[str]:
    """Return concept-trigger atoms present in an already featurized text.

    Every matching lexeme adds one count.  A personally expressive or stateful
    utterance receives one additional count per matching family, making the
    trigger slightly more visible without changing its identity or meaning.
    """
    roots = {
        _trigger_key(atom[4:])
        for atom in features.atoms
        if atom.startswith("lex:")
    }
    if not roots:
        return Counter()
    emphasis = 1 + int(persona_density > 0.0 or state_update > 0.0 or self_utterance)
    out: Counter[str] = Counter()
    for family, lexemes in TRIGGER_ROOTS.items():
        matches = len(roots & lexemes)
        if matches:
            out[f"trig:{family}"] = matches + (emphasis - 1)
    return out


def add_trigger_atoms(
    features: FeatureSet,
    *,
    persona_density: float = 0.0,
    state_update: float = 0.0,
    self_utterance: bool = False,
) -> Counter[str]:
    """Add present concept triggers to ``features`` and return them."""
    atoms = trigger_atoms_from_features(
        features,
        persona_density=persona_density,
        state_update=state_update,
        self_utterance=self_utterance,
    )
    for atom, count in sorted(atoms.items()):
        features.add(atom, -1, count)
    return atoms


def direct_lexical_coverage(query_features: FeatureSet, index: ConversationIndex) -> float:
    """Fraction of non-entity query lexemes observed anywhere in the index."""
    lexemes = [atom for atom in query_features.atoms if atom.startswith("lex:")]
    if not lexemes:
        return 0.0
    covered = sum(1 for atom in lexemes if index.df_turn.get(atom, 0) > 0)
    return covered / len(lexemes)


def active_query_triggers(
    query_features: FeatureSet,
    index: ConversationIndex,
    *,
    query_text: str = "",
    low_coverage_threshold: float = 0.25,
) -> tuple[Counter[str], bool, float]:
    """Return gated query triggers, cue state, and direct lexical coverage.

    The channel is deliberately strict: it activates for explicit associative
    query cues, or as a fallback when the corpus has little direct coverage of
    the query's ordinary lexemes.  Otherwise exact lexical evidence remains the
    only primary retrieval channel.
    """
    coverage = direct_lexical_coverage(query_features, index)
    cue = has_anticipation_cue(query_text)
    if not (cue or coverage <= low_coverage_threshold):
        return Counter(), cue, coverage
    atoms = trigger_atoms_from_features(query_features, self_utterance=is_self_utterance(query_text))
    for family in sorted(prior_trigger_families(query_text)):
        atom = f"trig:{family}"
        if atom not in atoms:
            atoms[atom] = 1
    return atoms, cue, coverage
