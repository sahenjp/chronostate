"""Deterministic timestamp parsing and calendar resolution."""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from functools import lru_cache

MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9, "october": 10, "oct": 10,
    "november": 11, "nov": 11, "december": 12, "dec": 12,
}
WEEKDAYS = {
    "monday": 0, "mon": 0, "tuesday": 1, "tue": 1, "tues": 1, "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3, "thur": 3, "thurs": 3, "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5, "sunday": 6, "sun": 6,
}
NUM_WORD = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}

_MONTH = "|".join(sorted(MONTHS, key=len, reverse=True))
_WEEKDAY = "|".join(sorted(WEEKDAYS, key=len, reverse=True))
_NUMWORD = "|".join(sorted(NUM_WORD, key=len, reverse=True))
_SEASONS = ("spring", "summer", "fall", "autumn", "winter")
_SEASON = "|".join(_SEASONS)
_DURATION_UNIT = r"days?|weeks?|months?|years?"
_PERIOD_OFFSETS = {"last": -1, "this": 0, "next": 1}

RE_LOCOMO = re.compile(
    r"(?P<hour>\d{1,2}):(?P<minute>\d{2})\s*(?P<ampm>am|pm)?\s+on\s+"
    r"(?P<day>\d{1,2})(?:st|nd|rd|th)?\s+(?P<month>[A-Za-z]+),?\s+(?P<year>\d{4})(?!\d)",
    re.I,
)
RE_LME = re.compile(r"(?<!\d)(?P<year>\d{4})/(?P<month>\d{1,2})/(?P<day>\d{1,2})(?!\d)")
RE_HYPHEN_DATE = re.compile(r"(?<!\d)(?P<year>\d{4})-(?P<month>\d{1,2})-(?P<day>\d{1,2})(?!\d)")
RE_ISO = re.compile(r"(?<!\d)(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})(?!\d)")
RE_RELATIVE_DAY = re.compile(r"\b(day\s+before\s+yesterday|yesterday|tomorrow|last\s+night)\b")
RELATIVE_DAYS = {"day before yesterday": -2, "yesterday": -1, "tomorrow": 1, "last night": -1}
RE_JA_DATE = re.compile(r"(?<!\d)(?P<year>\d{4})年\s*(?P<month>\d{1,2})月(?:\s*(?P<day>\d{1,2})日)?")
_JA_PERIODS = {
    "一昨日": ("day", -2), "昨日": ("day", -1), "今日": ("day", 0), "明日": ("day", 1), "明後日": ("day", 2),
    "先週": ("week", -1), "今週": ("week", 0), "来週": ("week", 1),
    "先月": ("month", -1), "今月": ("month", 0), "来月": ("month", 1),
}
RE_JA_RELATIVE = re.compile("|".join(sorted(_JA_PERIODS, key=len, reverse=True)))
RE_JA_ANNOTATION = re.compile(r"\s*\[\d{4}-\d{2}(?:-\d{2})?(?:〜\d{4}-\d{2}-\d{2})?\]")
RE_JA_TEMPORAL_INTENT = re.compile(r"いつ|何日|何月|何年|日付|時期|順番|どちらが先|どちらが後")
RE_MONTH_D_Y = re.compile(rf"\b(?P<month>{_MONTH})\.?\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(?P<year>\d{{4}}))?\b", re.I)
RE_D_MONTH_Y = re.compile(rf"\b(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<month>{_MONTH})\.?(?:,?\s+(?P<year>\d{{4}}))?\b", re.I)
RE_MONTH_YEAR = re.compile(rf"\b(?:in\s+)?(?P<month>{_MONTH})\.?\s+(?P<year>\d{{4}})\b", re.I)
RE_BARE_IN_MONTH = re.compile(rf"\bin\s+(?P<month>{_MONTH})\b(?!\s+\d{{4}})", re.I)
RE_NUMERIC_DATE = re.compile(r"\b(?P<m>\d{1,2})/(?P<d>\d{1,2})(?:/(?P<y>\d{2,4}))?\b")
RE_YEAR = re.compile(r"\b(?:in\s+)?(?P<year>(?:19|20)\d{2})\b")
RE_AGO = re.compile(rf"\b(?P<n>\d+|{_NUMWORD})\s+(?P<unit>day|days|week|weeks|month|months|year|years)\s+ago\b", re.I)
RE_LATER = re.compile(rf"\b(?:in\s+)?(?P<n>\d+|{_NUMWORD})\s+(?P<unit>{_DURATION_UNIT})\s+later\b", re.I)
RE_LAST_WEEKDAY = re.compile(rf"\b(?P<which>last|this|next)?\s*(?P<weekday>{_WEEKDAY})\b", re.I)
RE_SEASON_YEAR = re.compile(rf"\b(?P<season>{_SEASON})\s+(?P<year>\d{{4}})\b", re.I)
RE_INDEX_INLINE_HINT = re.compile(
    rf"\b(?:(?:last|this|next)\s+(?:{_SEASON})|a[-\s]+couple|from\s+now|"
    rf"in\s+\w+(?:[-\s]+\w+){{0,2}}\s+(?:{_DURATION_UNIT}))\b"
)
RE_TEMPORAL_CANDIDATE = re.compile(
    rf"\d|\b(?:{_MONTH}|{_WEEKDAY}|today|tonight|yesterday|tomorrow|ago|later)\b|"
    r"\b(?:last\s+(?:night|week|month|year)|next\s+(?:week|month|year)|this\s+(?:morning|afternoon|evening|year)|"
    r"day\s+before\s+yesterday|from\s+now)\b",
    re.I,
)

_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_AGO_WORDS = {
    **NUM_WORD,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
    **_TENS,
    **{
        f"{tens} {ones}": tens_value + ones_value
        for tens, tens_value in _TENS.items()
        for ones, ones_value in NUM_WORD.items()
        if ones not in {"a", "an"} and ones_value < 10
    },
    "a few": 3,
    "a couple": 2,
    "a couple of": 2,
}
_AGO_NUMBER = "|".join(
    re.escape(word).replace(r"\ ", r"[-\s]+") for word in sorted(_AGO_WORDS, key=len, reverse=True)
)
RE_INLINE_RELATIVE = re.compile(
    rf"\b(?:(?P<day>(?:the\s+)?day\s+before\s+yesterday|yesterday|tomorrow|last\s+night)"
    rf"|(?P<direction>last|this|next)\s+(?P<period>weekend|week|month|year|{_SEASON}|{_WEEKDAY})(?!\s+of\b)"
    rf"|(?P<from_anchor>in\s+)?(?<![.\-])(?<!\d,)(?P<count>\d+|{_AGO_NUMBER})\s+(?P<unit>{_DURATION_UNIT})"
    r"(?(from_anchor)(?:\s+from\s+now)?(?!\s+(?:ago|later)\b)|\s+(?P<suffix>ago|from\s+now)))"
    r"\b(?:['’]s\b)?",
    re.I,
)
_INLINE_EXISTING_DATE = (
    rf"(?:\d{{4}}(?:[-/]\d{{1,2}}[-/]\d{{1,2}})?"
    rf"|(?:\d{{1,2}}\s+)?(?:{_MONTH}),?\s+\d{{4}}|(?:{_MONTH})\s+\d{{1,2}},?\s+\d{{4}}"
    rf"|(?:{_SEASON})\s+\d{{4}})"
)
RE_INLINE_ANNOTATION = re.compile(
    rf"\s*(?:\[|\()\s*(?:around\s+)?(?:week(?:end)?\s+(?:before|after|of)\s+)?"
    rf"{_INLINE_EXISTING_DATE}\s*(?:\]|\))",
    re.I,
)
_ENGLISH_MONTHS = ("", "January", "February", "March", "April", "May", "June",
                   "July", "August", "September", "October", "November", "December")

TEMPORAL_QUERY_RE = re.compile(
    r"\b(when|what\s+(?:date|day|time)|how\s+(?:long|many\s+(?:days|weeks|months|years)|often)|"
    r"before|after|earlier|later|first|last|earliest|latest|most\s+recent|recently|currently|"
    r"previously|since|until|duration|frequency|order|chronological|which\s+event\s+happened)\b|"
    rf"\b(?:{_MONTH})\b|\b(?:19|20)\d{{2}}\b",
    re.I,
)


@lru_cache(maxsize=4096)
def parse_timestamp(value: str | None) -> datetime | None:
    if not value:
        return None
    text = str(value).strip()
    match = RE_LOCOMO.search(text)
    if match:
        month = MONTHS.get(match.group("month").lower())
        if month:
            hour = int(match.group("hour"))
            ampm = (match.group("ampm") or "").lower()
            if ampm == "pm" and hour != 12:
                hour += 12
            elif ampm == "am" and hour == 12:
                hour = 0
            try:
                return datetime(int(match.group("year")), month, int(match.group("day")), hour, int(match.group("minute")))
            except ValueError:
                return None
    iso_text = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        return datetime.fromisoformat(iso_text)
    except ValueError:
        pass
    match = RE_LME.search(text) or RE_HYPHEN_DATE.search(text)
    if match:
        try:
            return datetime(int(match.group("year")), int(match.group("month")), int(match.group("day")))
        except ValueError:
            return None
    match = RE_D_MONTH_Y.fullmatch(text)
    if match and match.group("year"):
        try:
            return datetime(int(match.group("year")), MONTHS[match.group("month").lower()], int(match.group("day")))
        except ValueError:
            return None
    match = RE_JA_DATE.fullmatch(text)
    if match and match["day"]:
        try:
            return datetime(int(match["year"]), int(match["month"]), int(match["day"]))
        except ValueError:
            return None
    return None


def _atoms_for_day(day: date) -> set[str]:
    return {
        f"year:{day.year:04d}",
        f"ym:{day.year:04d}-{day.month:02d}",
        f"ymd:{day.year:04d}-{day.month:02d}-{day.day:02d}",
        f"epoch_day:{day.toordinal()}",
    }


def _coerce_year(y: str | None, anchor: date) -> int:
    if not y:
        return anchor.year
    value = int(y)
    if value < 100:
        value += 2000 if value < 70 else 1900
    return value


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except (ValueError, OverflowError):
        return None


def _shift_day(anchor: date, days: int) -> date | None:
    try:
        return anchor + timedelta(days=days)
    except OverflowError:
        return None


def _shift_month(anchor: date, months: int) -> date | None:
    year, month = divmod(anchor.year * 12 + anchor.month - 1 + months, 12)
    return _safe_date(year, month + 1, 1)


def _ja_period(anchor: date, period: str) -> tuple[str, date, date] | None:
    unit, offset = _JA_PERIODS[period]
    if unit == "week":
        start = _shift_day(anchor, 7 * offset - anchor.weekday())
        end = _shift_day(start, 6) if start else None
    else:
        start = end = _shift_month(anchor, offset) if unit == "month" else _shift_day(anchor, offset)
    return (unit, start, end) if start and end else None


def week_atom(day: date) -> str:
    year, week, _ = day.isocalendar()
    return f"week:{year:04d}-{week:02d}"


def _calendar_day_text(day: date | None) -> str:
    return f"{day.day} {_ENGLISH_MONTHS[day.month]} {day.year:04d}" if day else ""


def _calendar_month_text(month: date | None) -> str:
    return f"{_ENGLISH_MONTHS[month.month]} {month.year:04d}" if month else ""


def resolve_weekday_shift(anchor: date, weekday: int, which: str) -> int:
    """Return the day offset shared by indexing and inline calendar rendering."""
    if which == "this":
        return weekday - anchor.weekday()
    if which == "last":
        return -((anchor.weekday() - weekday) % 7 or 7)
    if which == "next":
        return (weekday - anchor.weekday()) % 7 or 7
    return -((anchor.weekday() - weekday) % 7)


def _inline_period(anchor: date, direction: str, period: str) -> str:
    offset = _PERIOD_OFFSETS[direction]
    if period == "month":
        return _calendar_month_text(_shift_month(anchor, offset))
    if period in WEEKDAYS:
        days = resolve_weekday_shift(anchor, WEEKDAYS[period], direction)
        return _calendar_day_text(_shift_day(anchor, days))
    if period not in {"week", "weekend"}:
        year = anchor.year + offset
        if not date.min.year <= year <= date.max.year:
            return ""
        return f"{year:04d}" if period == "year" else f"{period} {year:04d}"
    if not _shift_day(anchor, 7 * offset):
        return ""
    relation = {-1: "before", 0: "of", 1: "after"}[offset]
    return f"{period} {relation} {_calendar_day_text(anchor)}"


def _matched_duration(match: re.Match[str]) -> tuple[str, str, int]:
    amount = " ".join(match.group("count").lower().replace("-", " ").split())
    if amount.isdecimal():
        digits = amount.lstrip("0")
        count = int(digits) if 0 < len(digits) <= 2 else 0
    else:
        count = _AGO_WORDS[amount]
    if not 1 <= count <= 31:
        count = 0
    if (match.group("suffix") or "").lower() == "ago":
        count = -count
    return amount, match.group("unit").lower().rstrip("s"), count


def _shift_duration(anchor: date, unit: str, count: int) -> date | None:
    if unit in {"day", "week"}:
        return _shift_day(anchor, count * (7 if unit == "week" else 1))
    if unit == "month":
        return _shift_month(anchor, count)
    return _safe_date(anchor.year + count, 1, 1)


@lru_cache(maxsize=4096)
def annotate_relative_dates(text: str, session_timestamp: str | None) -> str:
    """Append a calendar reference at the precision supplied by each phrase."""
    anchor_time = parse_timestamp(session_timestamp)
    if anchor_time is None:
        return text
    anchor = anchor_time.date()

    def annotate(match: re.Match[str]) -> str:
        original = match.group()
        if RE_INLINE_ANNOTATION.match(text, match.end()):
            return original
        if phrase := match.group("day"):
            phrase = " ".join(phrase.lower().split()).removeprefix("the ")
            resolved = _calendar_day_text(_shift_day(anchor, RELATIVE_DAYS[phrase]))
        elif direction := match.group("direction"):
            resolved = _inline_period(anchor, direction.lower(), match.group("period").lower())
        else:
            amount, unit, count = _matched_duration(match)
            shifted = _shift_duration(anchor, unit, count) if count else None
            if shifted is None:
                return original
            if unit == "year":
                resolved = f"{shifted.year:04d}"
            elif unit == "month":
                resolved = _calendar_month_text(shifted)
            else:
                resolved = _calendar_day_text(shifted)
            if amount in {"a few", "a couple", "a couple of"}:
                resolved = f"around {resolved}"
        return f"{original} [{resolved}]" if resolved else original

    text = RE_INLINE_RELATIVE.sub(annotate, text)

    def annotate_japanese(match: re.Match[str]) -> str:
        original = match.group()
        period = _ja_period(anchor, original)
        if period is None or RE_JA_ANNOTATION.match(text, match.end()):
            return original
        unit, start, end = period
        if unit == "week":
            label = f"{start.isoformat()}〜{end.isoformat()}"
        elif unit == "month":
            label = f"{start.year:04d}-{start.month:02d}"
        else:
            label = start.isoformat()
        return f"{original} [{label}]"

    return RE_JA_RELATIVE.sub(annotate_japanese, text)


def _offset_days(match: re.Match[str]) -> int | None:
    value = match.group("n").lstrip("0").lower() or "0"
    if len(value) > 7:  # Even the full supported calendar spans under ten million days.
        return None
    try:
        count = NUM_WORD[value] if value in NUM_WORD else int(value)
    except ValueError:
        return None
    return count * {"day": 1, "week": 7, "month": 30, "year": 365}[match.group("unit").rstrip("s")]


def resolve_calendar_atoms(text: str, anchor_time: str | datetime | date | None) -> frozenset[str]:
    """Resolve explicit and relative calendar language into canonical atoms."""
    anchor_dt = anchor_time if isinstance(anchor_time, datetime) else None
    if anchor_dt is None and isinstance(anchor_time, date):
        anchor_dt = datetime(anchor_time.year, anchor_time.month, anchor_time.day)
    if anchor_dt is None:
        anchor_dt = parse_timestamp(anchor_time if isinstance(anchor_time, str) else None)
    anchor = anchor_dt.date() if anchor_dt else date(2000, 1, 1)
    atoms: set[str] = set()
    lower = text.lower()
    inline_candidate = RE_INDEX_INLINE_HINT.search(lower)
    japanese_relative = list(RE_JA_RELATIVE.finditer(lower)) if anchor_dt is not None else []
    if not japanese_relative and not inline_candidate and not RE_TEMPORAL_CANDIDATE.search(lower):
        return frozenset()

    def add_day(day: date | None) -> None:
        if day is not None:
            atoms.update(_atoms_for_day(day))

    def add_season(season: str, year: int) -> None:
        if date.min.year <= year <= date.max.year:
            season = "autumn" if season == "fall" else season
            atoms.update((f"year:{year:04d}", f"season:{year:04d}-{season}"))

    for match in RE_JA_DATE.finditer(lower):
        first = _safe_date(int(match["year"]), int(match["month"]), int(match["day"] or 1))
        if first and match["day"]:
            add_day(first)
        elif first:
            atoms.update((f"year:{first.year:04d}", f"ym:{first.year:04d}-{first.month:02d}"))
    for match in japanese_relative:
        period = _ja_period(anchor, match.group())
        if period:
            unit, start, end = period
            if unit == "day":
                add_day(start)
            else:
                for day in (start, end):
                    atoms.update((f"year:{day.year:04d}", f"ym:{day.year:04d}-{day.month:02d}"))
                if unit == "week":
                    atoms.add(week_atom(start))

    for regex in (RE_MONTH_D_Y, RE_D_MONTH_Y):
        for match in regex.finditer(lower):
            month = MONTHS[match.group("month").rstrip(".").lower()]
            year = _coerce_year(match.group("year"), anchor)
            add_day(_safe_date(year, month, int(match.group("day"))))
    for match in RE_MONTH_YEAR.finditer(lower):
        month = MONTHS[match.group("month").rstrip(".").lower()]
        year = int(match.group("year"))
        atoms.add(f"year:{year:04d}")
        atoms.add(f"ym:{year:04d}-{month:02d}")
    for match in RE_BARE_IN_MONTH.finditer(lower):
        month = MONTHS[match.group("month").rstrip(".").lower()]
        atoms.add(f"ym:{anchor.year:04d}-{month:02d}")
        atoms.add(f"year:{anchor.year:04d}")
    for match in RE_NUMERIC_DATE.finditer(lower):
        month = int(match.group("m"))
        day = int(match.group("d"))
        if month <= 12 and day <= 31:
            add_day(_safe_date(_coerce_year(match.group("y"), anchor), month, day))
    for match in RE_ISO.finditer(lower):
        add_day(_safe_date(int(match.group("year")), int(match.group("month")), int(match.group("day"))))
    for match in RE_YEAR.finditer(lower):
        atoms.add(f"year:{int(match.group('year')):04d}")
    for match in RE_SEASON_YEAR.finditer(lower):
        add_season(match.group("season"), int(match.group("year")))

    if re.search(r"\b(?:today|tonight|this morning|this afternoon|this evening)\b", lower):
        add_day(anchor)
    for match in RE_RELATIVE_DAY.finditer(lower):
        phrase = " ".join(match.group().split())
        add_day(_shift_day(anchor, RELATIVE_DAYS[phrase]))

    for pattern, direction in ((RE_AGO, -1), (RE_LATER, 1)):
        for match in pattern.finditer(lower):
            days = _offset_days(match)
            if days is not None:
                add_day(_shift_day(anchor, direction * days))

    for match in RE_INLINE_RELATIVE.finditer(lower) if inline_candidate else ():
        period = match.group("period")
        if period in _SEASONS:
            add_season(period, anchor.year + _PERIOD_OFFSETS[match.group("direction")])
        if not match.group("count"):
            continue
        amount, unit, count = _matched_duration(match)
        if count <= 0 and amount not in {"a couple", "a couple of"}:
            continue
        shifted = _shift_duration(anchor, unit, count)
        if shifted is None:
            continue
        if unit in {"day", "week"}:
            add_day(shifted)
        else:
            atoms.add(f"year:{shifted.year:04d}")
            if unit == "month":
                atoms.add(f"ym:{shifted.year:04d}-{shifted.month:02d}")

    for match in re.finditer(r"\b(last|next) week\b", lower):
        day = _shift_day(anchor, -7 if match.group(1) == "last" else 7)
        if day is not None:
            atoms.add(f"ym:{day.year:04d}-{day.month:02d}")
            atoms.add(f"year:{day.year:04d}")
    if re.search(r"\blast month\b", lower):
        year = anchor.year - (1 if anchor.month == 1 else 0)
        month = 12 if anchor.month == 1 else anchor.month - 1
        if year >= date.min.year:
            atoms.add(f"ym:{year:04d}-{month:02d}")
            atoms.add(f"year:{year:04d}")
    if re.search(r"\bnext month\b", lower):
        year = anchor.year + (1 if anchor.month == 12 else 0)
        month = 1 if anchor.month == 12 else anchor.month + 1
        if year <= date.max.year:
            atoms.add(f"ym:{year:04d}-{month:02d}")
            atoms.add(f"year:{year:04d}")
    if anchor.year > date.min.year and re.search(r"\blast year\b", lower):
        atoms.add(f"year:{anchor.year - 1:04d}")
    if anchor.year < date.max.year and re.search(r"\bnext year\b", lower):
        atoms.add(f"year:{anchor.year + 1:04d}")
    if re.search(r"\bthis year\b", lower):
        atoms.add(f"year:{anchor.year:04d}")

    for match in RE_LAST_WEEKDAY.finditer(lower):
        which = (match.group("which") or "").lower()
        target = WEEKDAYS[match.group("weekday").lower()]
        add_day(_shift_day(anchor, resolve_weekday_shift(anchor, target, which)))

    return frozenset(atoms)


def temporal_query_intent(query: str) -> bool:
    return bool(
        TEMPORAL_QUERY_RE.search(query) or RE_JA_TEMPORAL_INTENT.search(query)
        or RE_JA_RELATIVE.search(query) or RE_JA_DATE.search(query)
    )


def temporal_atoms_for_query(query: str, query_time: str | None) -> frozenset[str]:
    return resolve_calendar_atoms(query, query_time)
