"""wget-style progress and ETA math for a candle download.

Pure arithmetic over an immutable :class:`CandleProgress` snapshot. The clock is
sampled at the I/O boundary and handed in as ``elapsed_s``, so every function
here is deterministic and testable without a terminal, a network or a database;
the line formatter lives here too, so the CLI only owns the terminal.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

#: Characters drawn in the progress bar.
BAR_WIDTH = 20

#: Seconds of run time a rate needs before it is shown: a chunk landing inside
#: the first second measures timer noise, not throughput.
MIN_ELAPSED_S = 1.0


@dataclass(frozen=True)
class CandleProgress:
    """Measured state of a candle download.

    ``completed`` is the candles that have landed, ``elapsed_s`` the run time
    since the first request, and ``total`` the planned candle count — ``None``
    when no plan could be made, in which case percent and ETA are unknown rather
    than invented. The total is an ESTIMATE (see :func:`plan_total`), so
    ``completed`` may pass it, and a run that ends below it reads short of 100%
    because it really is short: nothing rewrites the total to make the bar full.
    """

    completed: int = 0
    total: int | None = None
    elapsed_s: float = 0.0


def advance(state: CandleProgress, added: int, elapsed_s: float) -> CandleProgress:
    """New state after *added* candles landed, *elapsed_s* into the run."""
    assert added >= 0, added
    assert elapsed_s >= 0.0, elapsed_s
    return replace(state, completed=state.completed + added, elapsed_s=elapsed_s)


def fraction(state: CandleProgress) -> float | None:
    """Completed share in ``0..1``, or ``None`` when the total is unknown.

    A zero total is a finished run, not a division by zero; an estimated total
    that has been passed is clamped, because the bar cannot hold more than a
    full run.
    """
    if state.total is None:
        return None
    if state.total <= 0:
        return 1.0
    return min(1.0, state.completed / state.total)


def rate(state: CandleProgress) -> float | None:
    """Candles per second over the run so far, or ``None`` before it is measurable.

    The cumulative mean — wget's own choice — so one slow chunk cannot whipsaw
    the ETA the way an instantaneous rate would.
    """
    if state.completed <= 0 or state.elapsed_s < MIN_ELAPSED_S:
        return None
    return state.completed / state.elapsed_s


def eta_s(state: CandleProgress) -> float | None:
    """Seconds left at the run's average per-candle time, or ``None`` when unknown.

    ``elapsed / completed × (total - completed)``, folded to ``remaining / rate``.
    Unknown without a total or a measurable rate; zero once nothing remains.
    """
    if state.total is None:
        return None
    remaining = state.total - state.completed
    if remaining <= 0:
        return 0.0
    current = rate(state)
    if current is None or current <= 0.0:
        return None
    return remaining / current


def format_duration(seconds: float) -> str:
    """Compact clock string: ``45s``, ``3m05s``, ``1h02m``."""
    total = max(0, round(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def format_progress(
    state: CandleProgress, *, label: str, max_width: int | None = None
) -> str:
    """One wget-style line: label, percent, bar, candles, rate, elapsed, ETA.

    Anything needing a total or a measurable rate renders as ``--``. The line is
    cut at *max_width* so a redraw can never wrap the terminal.
    """
    share = fraction(state)
    percent = "--%" if share is None else f"{share * 100:.0f}%"
    counted = f"{state.completed}/{'--' if state.total is None else state.total}"
    current = rate(state)
    pace = "--" if current is None else f"{current:.1f}"
    left = eta_s(state)
    eta = "--" if left is None else format_duration(left)
    line = "  ".join(
        (
            f"{label} {percent:>4} [{_bar(share)}] {counted}",
            f"{pace}/s",
            format_duration(state.elapsed_s),
            f"eta {eta}",
        )
    )
    return line if max_width is None else line[: max(1, max_width)]


def plan_total(spans: Sequence[tuple[float, float | None]]) -> int | None:
    """Planned candle count from per-symbol ``(gap sessions, bars per session)``.

    Both halves are counted in the same unit — one trading session on the venue's
    calendar — so a holiday inside a gap is not priced and an internal gap is not
    undercounted (see :func:`src.data.ibkr.candles.gap_sessions` and
    :func:`src.data.ibkr.candles.stored_bars_per_session`).

    A symbol with no measurable density borrows the run's average, so one fresh
    listing in an otherwise populated universe stays countable. When no symbol in
    the run has a density the total is unknown (``None``) rather than invented.
    A run with nothing to fetch is a known zero.
    """
    if spans and all(sessions <= 0.0 for sessions, _ in spans):
        return 0
    known = [density for _, density in spans if density is not None]
    if not known:
        return None
    fallback = sum(known) / len(known)
    return sum(
        _planned_bars(sessions, fallback if density is None else density)
        for sessions, density in spans
    )


def _planned_bars(sessions: float, density: float) -> int:
    """Planned bars for a span. A non-empty gap never plans zero bars: rounding
    0.4 bars down to 0 would open the line at 100% with the work still to fetch.
    """
    exact = sessions * density
    if exact <= 0.0:
        return 0
    return max(1, round(exact))


def _bar(share: float | None) -> str:
    """Bar body: ``=`` fill with a ``>`` head, wget's own look."""
    filled = 0 if share is None else int(share * BAR_WIDTH)
    head = ">" if share is not None and filled < BAR_WIDTH else ""
    return ("=" * filled + head).ljust(BAR_WIDTH)
