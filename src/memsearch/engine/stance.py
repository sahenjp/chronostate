"""Deterministic discourse stance and state-transition signals."""

from __future__ import annotations

import re

from memsearch.types import Turn

PERSONA_RE = re.compile(
    r"\b(i\s+(?:prefer|like|love|enjoy|hate|dislike|avoid|adore|collect|favor)|"
    r"i['’]m\s+(?:a|an|into|allergic|vegan|vegetarian|passionate|obsessed)|"
    r"i\s+am\s+(?:a|an|into|allergic|vegan|vegetarian|passionate|obsessed)|"
    r"my\s+(?:favorite|favourite|hobby|hobbies|passion|preference|taste|collection|pet|pets|dream|goal)|"
    r"i\s+(?:usually|always|never|rarely|often)\b|allergic\s+to|vegan|vegetarian|"
    r"passionate\s+about|into\s+|hobby|hobbies|collect(?:s|ing)?\b|fan\s+of|afraid\s+of|"
    r"look\s+forward\s+to|enjoy(?:ed|ing)?|love(?:d|s)?\s+(?:it|them|going|being|to)|"
    r"(?:highlight|best\s+part|favorite\s+part|most\s+memorable|never\s+forget|so\s+amazing|"
    r"special\s+to|meaningful\s+to|passion|therapy|sanctuary)|"
    r"\b(?:caring|thoughtful|kind|helpful|creative|adventurous|passionate|driven|patient|honest|supportive|compassionate)\b|"
    r"can['’]t\s+eat|cannot\s+eat|don['’]t\s+eat|do\s+not\s+eat)\b",
    re.I,
)

STATE_UPDATE_RE = re.compile(
    r"\b(moved\s+to|moving\s+to|switched\s+to|switch\s+to|changed?|updated?|bought|got\s+a\s+new|"
    r"used\s+to|no\s+longer|not\s+.*anymore|anymore|instead|now\s+i|currently|recently|just\s+started|"
    r"started|quit|quitting|upgraded?|replaced?|new\s+(?:job|car|phone|apartment|house|laptop|computer)|"
    r"former|previously|before\s+i|im\s+thinking\s+of|i['’]m\s+thinking\s+of|became|became\s+a|joined|"
    r"adopted?|sold|finished|completed?)\b",
    re.I,
)

PREFERENCE_QUERY_RE = re.compile(
    r"\b(recommend(?:ation)?s?|suggest(?:ion)?s?|tips?|ideas?|gifts?|advice|would\s+.*\s+(?:like|enjoy|prefer)|"
    r"likely|might\s+enjoy|would\s+.*(?:enjoy|prefer|pursue)|be\s+considered|prefer|kind\s+of\s+person|personality|interested\s+in|"
    r"plan\s+for\s+me|what\s+should\s+i|what\s+do\s+you\s+think|hobby|hobbies|favorite|favourite)\b",
    re.I,
)

STATE_QUERY_RE = re.compile(
    r"\b(currently|now|still|lately|recently|presently|these\s+days|at\s+the\s+moment|"
    r"where\s+do\s+i\s+(?:live|work)|what\s+is\s+my|what['’]s\s+my|do\s+i\s+(?:live|work|drive|use|have)|"
    r"my\s+(?:current|new|favorite|favourite)|more\s+than|less\s+than|changed?|update|previously|used\s+to)\b",
    re.I,
)

MULTI_ANCHOR_QUERY_RE = re.compile(
    r"\b(how\s+many|all|both|total|combined|altogether|compare|comparison|difference|between|"
    r"list|every|each|and|or|times|percentage|percent|in\s+total)\b",
    re.I,
)

ASSISTANT_RECALL_RE = re.compile(
    r"\b(remind|previous\s+(?:conversation|chat|discussion)|our\s+(?:conversation|chat)|"
    r"earlier\s+(?:conversation|chat)|you\s+(?:said|mentioned|told|recommended|provided|suggested|shared|gave|wrote|made)|"
    r"what\s+did\s+(?:you|the)|according\s+to)\b",
    re.I,
)

FIRST_PERSON_RE = re.compile(r"\b(?:i|me|my|mine|we|our|ours)\b", re.I)
_JA_PERSONA = re.compile(r"好み|好き|苦手|趣味|お気に入り|アレルギー")
_JA_UPDATE = re.compile(r"変更|更新|移行|引っ越し|切り替|代わりに|やめた|今は")
_JA_STATE = re.compile(r"現在|今は|今の|最新|以前|変更|更新|切り替|前の")
_JA_MULTI = re.compile(r"両方|比較|違い|合計|それぞれ|以前と|前後")
_JA_FIRST_PERSON = re.compile(r"私|僕|わたし|自分|うちの")
_JA_RECALL = re.compile(r"前の会話|前回の会話|教えてくれた|提案してくれた|あなたが(?:言|教)")
_HISTORY = re.compile(r"\b(?:formerly|previously|before|used\s+to|former)\b|以前|前の|変更前|従来", re.I)


def _scaled_count(pattern: re.Pattern[str], text: str, cap: int = 4) -> float:
    return min(1.0, len(pattern.findall(text)) / cap)


def persona_density(turn: Turn) -> float:
    return min(1.0, _scaled_count(PERSONA_RE, turn.text) + _scaled_count(_JA_PERSONA, turn.text))


def state_update_signal(turn: Turn) -> float:
    return min(1.0, _scaled_count(STATE_UPDATE_RE, turn.text) + _scaled_count(_JA_UPDATE, turn.text))


def is_preference_query(query: str) -> bool:
    return bool(PREFERENCE_QUERY_RE.search(query) or _JA_PERSONA.search(query))


def is_state_query(query: str) -> bool:
    return bool(STATE_QUERY_RE.search(query) or _JA_STATE.search(query))


def is_historical_query(query: str) -> bool:
    return bool(_HISTORY.search(query))


def is_multi_anchor_query(query: str) -> bool:
    return bool(MULTI_ANCHOR_QUERY_RE.search(query) or _JA_MULTI.search(query))


def is_first_person_query(query: str) -> bool:
    return bool(FIRST_PERSON_RE.search(query) or _JA_FIRST_PERSON.search(query))


def is_assistant_recall_query(query: str) -> bool:
    return bool(ASSISTANT_RECALL_RE.search(query) or _JA_RECALL.search(query))
