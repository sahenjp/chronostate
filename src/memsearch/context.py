"""Shared chronological context format for token-budgeted retrieval."""

from collections import defaultdict
from typing import Callable, Iterable

from memsearch.types import Conversation, Session, Turn

GAP_MARKER = "..."


def session_header(session_pos: int, timestamp: str | None) -> str:
    return f"[Session {session_pos + 1} | {timestamp or 'unknown time'}]"


def compact_session_header(session_pos: int, timestamp: str | None) -> str:
    from memsearch.engine.temporal import parse_timestamp

    parsed = parse_timestamp(timestamp)
    if parsed:
        date = f"|{parsed.day} {parsed.strftime('%b')} {parsed.year % 100:02d}"
    else:
        date = ""
    return f"[S{session_pos + 1}{date}]"


def session_timestamp(session: Session) -> str | None:
    return session.timestamp or next((turn.timestamp for turn in session.turns if turn.timestamp), None)


def excerpt_header(session_pos: int) -> str:
    return f"[Session {session_pos + 1} excerpt]"


def render_sessions(
    sessions: Iterable[tuple[int, str | None, Iterable[Turn]]],
    *,
    render_turn: Callable[[Turn, str | None], str] | None = None,
    separate_excerpts: bool = False,
    render_header: Callable[[int, str | None], str] = session_header,
    gap_markers: bool = True,
) -> str:
    """Render chronological sessions, with optional blocks for separate excerpts."""
    blocks: list[str] = []
    for session_pos, timestamp, turns in sessions:
        lines = [render_header(session_pos, timestamp)]
        previous = None
        for turn in sorted(turns, key=lambda turn: turn.turn_index):
            if previous is not None and turn.turn_index > previous + 1:
                if separate_excerpts:
                    blocks.append("\n".join(lines))
                    lines = [excerpt_header(session_pos)]
                elif gap_markers:
                    lines.append(GAP_MARKER)
            lines.append(turn.display_text if render_turn is None else render_turn(turn, timestamp))
            previous = turn.turn_index
        if previous is not None:
            blocks.append("\n".join(lines))
    return "\n\n".join(blocks).rstrip()


def render_selected_turns(turns: Iterable[Turn], conversation: Conversation | None = None) -> str:
    """Render turns from an externally constructed result without stored context."""
    grouped: dict[str, list[Turn]] = defaultdict(list)
    for turn in turns:
        grouped[turn.session_id].append(turn)
    if conversation is None:
        return render_sessions((pos, group[0].timestamp, group) for pos, group in enumerate(grouped.values()))
    return render_sessions(
        (pos, session_timestamp(session), grouped[session.id])
        for pos, session in enumerate(conversation.sessions)
        if session.id in grouped
    )
