"""Point-in-time fundamentals amplifier, shared by every strategy that sizes on
one fundamental (or an equal-weight blend of several).

Conserved re-rank: each name's multiplier is its percentile mapped through
``fund_mult`` and then divided by the mean multiplier of the divisor population
(``fund_score``), so the factor re-ranks the cross-section instead of levering
it. The divisor is the readable cross-section by default; a caller that knows its
sized book passes it as ``cohort`` and gets the mean over THAT set's readable
names, a pure renormalisation. Conservation is in EXPECTATION, over the divisor
population -- not exactly over the sized book when the default is used: the
selected cohort is a subset (top-k / top-35), so its mean can sit away from 1.0
and ``Scaled``/``Rejected`` drift with the sampling of who got read. What the
divisor buys is no SYSTEMATIC inflation as coverage or strength changes.

Four rules are load-bearing, each with its reason written at the code:

1. DELTAS ARE PERCENTAGE POINTS, never relative percent (``_ratio_roc``).
   Dividing by a near-zero or negative prior margin turns a sign flip into a
   fake +900% "improvement", so a non-positive base in EITHER window is
   ``None``.
2. POINT-IN-TIME DISCIPLINE: only ``SeriesPIT.values()``/``spans()``/``forms()``/
   ``last()`` are cursor-safe. ``SeriesPIT.window`` holds rows filed AFTER the
   cursor, so it is never read here. No DB I/O: every read comes off series held
   in ``ctx.shared``, because a per-call DB load is infeasible at that scale.
3. ``None`` => NEUTRAL 1.0, never 0, never a guess. A name with no closeable
   window is absent from the cross-section, which makes its multiplier exactly
   1.0 and keeps it out of the divisor as well.
4. TWO MEASURES SHARE ONE WINDOW (``_same_period``). A ratio, a ROC or a
   flow-over-stock read is only defined when both windows END on the same fiscal
   period, in EVERY window it compares (current and prior). Each series is
   anchored on its own newest period, so without the test an FY2023 cash-flow
   figure divides happily into TTM-2026 revenue and emits a plausible number.
   Never substitute the nearest available window, never fall back to a stale
   annual: an unalignable pair is ``None``.

The fiscal-span constants are COPIED here rather than imported from a
DB-loading module: that shape cannot run inside ``on_candle``. Only the
RULES travel, applied to the cursor-safe accessors.

ONE KIND IS NOT A FILING-STEP READ (``turnover``): 20-day average dollar volume
(``close * volume``, daily bars) over TTM revenue. Its dollar-volume leg moves
every bar, so it is read from the cursor-truncated candle feed at the bar and
cached per cursor (``fund_cross_section``) rather than per visible filing. The
ratio is split-invariant, which is why it is used instead of market cap:
``shares_outstanding`` is as-filed (not split-adjusted) while candles are, and
several names carry no shares rows at all. Revenue is the same ``_ttm`` window
the other metrics use, so the read stays point-in-time.
"""

from __future__ import annotations

import bisect
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import timedelta
from typing import Literal, cast

import numpy as np
import pandas as pd

from src.bt.strategies.dsl import StrategyContext
from src.bt.strategies.fundamentals_context import Fundamentals, SeriesPIT


def pct_rank(vals: dict[str, float], sym: str) -> float:
    """Fraction of the cross-section strictly below ``vals[sym]`` (0..1).

    The ONE ranking rule: the fundamentals factor and every other
    cross-sectional factor (dollar volume, trend, K-way selection blends) rank
    through this function, so two factors can never disagree on a tie.
    """
    v = vals[sym]
    below = sum(1 for u in vals.values() if u < v)
    ties = sum(1 for u in vals.values() if u == v) - 1
    return (below + 0.5 * ties) / max(1, len(vals) - 1)


#: The fiscal-span constants are COPIED here rather than imported from a
#: DB-loading module: that shape cannot run inside ``on_candle`` (per-call DB
#: I/O -- 140 symbols x 1464 bars of round trips), and ``SeriesPIT.window`` is the
#: RAW row set, future filings included. Only the RULES travel, applied to the
#: cursor-safe ``values()``/``spans()``.
_ANNUAL_SPAN_MIN_DAYS: int = 350
_SPAN_TOLERANCE_DAYS: int = 10
_YOY_LAG_DAYS: int = 350
_YEAR_SHIFT_DAYS: int = 365
#: Slack on a LAGGED window's period end (see ``_ends_a_lag_before``): the lag pin
#: undershoots a calendar year by ``_YEAR_SHIFT_DAYS - _YOY_LAG_DAYS`` days so a
#: leap year cannot skip a report, and a 52/53-week filer drifts by
#: ``_SPAN_TOLERANCE_DAYS`` per fiscal year on top of that.
#: Clamp on the multiplier. The percentile already bounds ``1 + str*(2r - 1)`` to
#: ``[1-str, 1+str]`` at a strength of 1; the floor is what stops a larger strength
#: from driving a name's size to zero (or below) and the ceiling what stops one
#: name from owning the book.
_FUND_MULT_LO: float = 0.05
_FUND_MULT_HI: float = 4.0
_FUND_SERIES_KEY = "_fund_amp_series"
_FUND_READ_KEY = "_fund_amp_read"
_FUND_XS_KEY = "_fund_amp_xs"

#: The fundamentals ``risk_fund`` can select. ``"off"`` never reaches the read;
#: every other member is read by exactly one entry of ``_FUND_READERS``.
FundMetric = Literal[
    "revyoy",
    "opmarg",
    "netmargin",
    "revaccel",
    "opmargd",
    "roa",
    "accruals",
    "fcfmargin",
    "netmarg_roc",
    "fcfmarg_roc",
    "roa_roc",
    "eps_yoy",
]
#: The one candle-derived metric: it moves every bar, so it is never a
#: filing-step reader (see ``_turnover``).
TurnoverMetric = Literal["turnover"]
#: Any metric a strategy may rank on (filing-step or candle-derived).
MetricKind = FundMetric | TurnoverMetric
#: The single source of truth for allowed modes: the dataclass field and every
#: reader are typed off this alias, so a mode cannot exist in one place only.
FundKind = Literal["off", FundMetric, TurnoverMetric]
#: Any ``risk_fund`` spec a strategy may set: one mode, or a sequence of modes
#: whose amp budget is SPLIT EQUALLY (the mean of the component scores). A
#: leading ``-`` on a name inverts THAT factor's rank only; the sign multiplies
#: the global ``risk_fund_str`` strength, so a mixed-direction pair needs no
#: extra parameter.
FundSpec = FundKind | Sequence[str]
#: Bound on a split spec: a wider one is a config error, not a blend.
_MAX_FUND_TERMS: int = 4
#: Parsed spec term: one metric mode and its own sign.
FundTerm = tuple[MetricKind, float]
#: Daily bars in the turnover proxy's dollar-volume average (one month).
_TURNOVER_WIN: int = 20
#: The completed daily feed the turnover average reads, whatever base bar the run
#: uses; a run without a daily feed reads neutral rather than intraday bars.
_TURNOVER_INTERVAL: str = "1d"
#: The one mode where a LOWER value is the better company (high accruals = cash
#: earnings the cash flow never backed), so the cross-section ranks it inverted.
_INVERTED_METRIC: FundMetric = "accruals"


@dataclass(frozen=True)
class _Span:
    """One VISIBLE as-first-stated fiscal fact over a single span."""

    value: float
    start: pd.Timestamp
    end: pd.Timestamp

    @property
    def days(self) -> int:
        return (self.end - self.start).days

    @property
    def annual(self) -> bool:
        """A fiscal year, form-agnostic: 10-K, 20-F, 40-F, 52/53-week."""
        return self.days >= _ANNUAL_SPAN_MIN_DAYS


@dataclass(frozen=True)
class _Window:
    """One CLOSED window: the value it measures and the period end it describes.

    The end travels with the value because two measures can only be divided when
    their windows end together, and a caller cannot recover the period from the
    number (``_same_period``).
    """

    value: float
    end: pd.Timestamp


@dataclass(frozen=True)
class _FundPIT:
    """The point-in-time series the fundamentals amplifier can read, per symbol.

    Held for the run rather than rebuilt per bar: the series carries a cursor
    CALLABLE, so holding it cannot freeze a point-in-time read (see
    ``_fund_pit``). Every ``risk_fund`` mode draws from this one struct, so the
    read surface is declared once instead of per metric.
    """

    revenue: SeriesPIT
    operating_income: SeriesPIT
    net_income: SeriesPIT
    operating_cash_flow: SeriesPIT
    free_cash_flow: SeriesPIT
    assets: SeriesPIT
    eps_diluted: SeriesPIT

    @property
    def visible_count(self) -> int:
        """Visible rows summed over all seven series -- the per-metric cache key.

        Monotone in the cursor: it steps exactly when ANY of the statements gains
        a filing, and a metric can never change on a bar where none did.
        """
        return (
            self.revenue.visible
            + self.operating_income.visible
            + self.net_income.visible
            + self.operating_cash_flow.visible
            + self.free_cash_flow.visible
            + self.assets.visible
            + self.eps_diluted.visible
        )


@dataclass(frozen=True)
class _FundRead:
    """One symbol's cached fundamental and the visible-row count it was read at."""

    count: int
    value: float | None


@dataclass(frozen=True)
class FundCross:
    """One bucket's cross-section: the percentile per readable symbol, plus the
    MEAN multiplier the factor is divided by -- the conservation divisor."""

    pct: dict[str, float]
    mean_mult: float


def _visible_spans(series: SeriesPIT) -> tuple[_Span, ...]:
    """The series' visible spans, ascending by end and then by LENGTH.

    Built from ``values()``/``spans()`` -- the two accessors that are cursor-safe.
    ``SeriesPIT.window`` is NOT one of them: it holds every row on file, filings
    after the cursor included, so reading it here would leak the future straight
    into the size multiplier.

    Ordering by length last is what makes the newest period's LONGEST span win: a
    10-Q states a discrete quarter and a year-to-date figure on the same
    period_end, and only the YTD figure can be added to a fiscal year.
    """
    return tuple(
        sorted(
            (
                _Span(value=value, start=start, end=end)
                for value, (start, end) in zip(series.values(), series.spans())
            ),
            key=lambda span: (span.end, span.days),
        )
    )


def _opens_the_fiscal_year(fiscal_year: _Span, interim: _Span) -> bool:
    """Whether ``interim`` starts where the NEXT fiscal year starts.

    Length cannot decide it -- a first-quarter YTD span IS three months long, so a
    discrete quarter is indistinguishable from it by days alone -- yet
    ``FY + Q1 - Q1_prior`` is a true twelve months while ``FY + Q - Q`` repeats a
    quarter. So the start date decides, with ``_SPAN_TOLERANCE_DAYS`` of slack for
    52/53-week calendars.
    """
    expected = fiscal_year.start + timedelta(days=_YEAR_SHIFT_DAYS)
    return abs((interim.start - expected).days) <= _SPAN_TOLERANCE_DAYS


def _prior_year_ytd(spans: Sequence[_Span], ytd: _Span) -> _Span | None:
    """The interim span a year before ``ytd``, matched on dates AND on length."""
    target_start = ytd.start - timedelta(days=_YEAR_SHIFT_DAYS)
    target_end = ytd.end - timedelta(days=_YEAR_SHIFT_DAYS)
    matches = [
        span
        for span in spans
        if not span.annual
        and abs((span.start - target_start).days) <= _SPAN_TOLERANCE_DAYS
        and abs((span.end - target_end).days) <= _SPAN_TOLERANCE_DAYS
        and abs(span.days - ytd.days) <= _SPAN_TOLERANCE_DAYS
    ]
    return matches[-1] if matches else None


def _same_period(one: pd.Timestamp, other: pd.Timestamp) -> bool:
    """Whether two windows END on the same fiscal period (52/53-week slack)."""
    return abs((one - other).days) <= _SPAN_TOLERANCE_DAYS


def _ends_a_lag_before(later: _Window, earlier: _Window, years: int) -> bool:
    """Whether ``earlier`` really ends ``years`` fiscal years before ``later``.

    A lagged window is pinned with ``_YOY_LAG_DAYS`` per year, which deliberately
    undershoots a calendar year, so its end is expected within that undershoot
    plus ``years`` of 52/53-week drift. A window picked OLDER than that is a
    substituted neighbour (the annual a sparse filer leaves behind), not the
    year-ago comparable, so the caller returns ``None`` rather than a
    three-year-apart "growth".
    """
    target = later.end - timedelta(days=years * _YEAR_SHIFT_DAYS)
    slack = (_YEAR_SHIFT_DAYS - _YOY_LAG_DAYS) + years * _SPAN_TOLERANCE_DAYS
    return abs((earlier.end - target).days) <= slack


def _ttm_window(
    spans: Sequence[_Span], period_cut: pd.Timestamp | None
) -> _Window | None:
    """True trailing-twelve-month window over spans ending at/before ``period_cut``.

    ``period_cut=None`` is the CURRENT window: cursor visibility alone bounds it.
    The rule is the indicators module's -- an annual newest span IS the window, an
    interim one rolls forward as ``last_FY + YTD_now - YTD_prior``. When the roll
    cannot be closed (no annual base, no prior-year interim, or an interim that
    does not open the fiscal year) the answer is ``None``, NOT the last fiscal
    year: an up-to-15-month-old annual figure is not a trailing twelve months, and
    missing is neutral whereas stale is a silent factor.
    """
    eligible = tuple(
        span for span in spans if period_cut is None or span.end <= period_cut
    )
    if not eligible:
        return None
    latest = eligible[-1]
    if latest.annual:
        return _Window(value=latest.value, end=latest.end)
    last_fy = next(
        (span for span in reversed(eligible) if span.annual and span.end < latest.end),
        None,
    )
    if last_fy is None:
        return None
    prior = _prior_year_ytd(eligible, latest)
    if prior is None or not _opens_the_fiscal_year(last_fy, latest):
        return None
    # The rolled window covers the twelve months to the interim's period end.
    return _Window(value=last_fy.value + latest.value - prior.value, end=latest.end)


def _rev_yoy(revenue: SeriesPIT) -> float | None:
    """TTM revenue growth year over year, as a fraction (never a percent string).

    The prior window is pinned a year back on the PERIOD axis (the indicators
    module's ``_YOY_LAG_DAYS`` shift), so a stale newest report still compares
    like with like; WHICH facts are visible stays the cursor's call.
    """
    spans = _visible_spans(revenue)
    if not spans:
        return None
    now = _ttm_window(spans, None)
    prior = _ttm_window(spans, spans[-1].end - timedelta(days=_YOY_LAG_DAYS))
    if now is None or prior is None or prior.value <= 0:
        return None
    if not _ends_a_lag_before(later=now, earlier=prior, years=1):
        return None
    return (now.value - prior.value) / prior.value


def _eps_yoy(eps: SeriesPIT) -> float | None:
    """TTM diluted-EPS growth year over year, as a fraction.

    Mirror of ``_rev_yoy``: the prior window is pinned a year back on the PERIOD
    axis, and a non-positive prior base is ``None`` -- a loss-to-profit swing
    has no percentage growth, so a sign flip is never reported as one.
    """
    spans = _visible_spans(eps)
    if not spans:
        return None
    now = _ttm_window(spans, None)
    prior = _ttm_window(spans, spans[-1].end - timedelta(days=_YOY_LAG_DAYS))
    if now is None or prior is None or prior.value <= 0:
        return None
    if not _ends_a_lag_before(later=now, earlier=prior, years=1):
        return None
    return (now.value - prior.value) / prior.value


def _operating_margin(revenue: SeriesPIT, operating_income: SeriesPIT) -> float | None:
    """TTM operating income over TTM revenue on ONE shared window, or ``None``."""
    return _ttm_ratio(operating_income, revenue)


def _ttm(series: SeriesPIT, years_back: int = 0) -> _Window | None:
    """TTM window over ``series``' own visible spans, ``years_back`` years before
    the newest window.

    The shift mirrors ``_rev_yoy``: the prior window is pinned on period dates,
    so a stale newest report still compares like with like, while WHICH facts are
    visible stays the cursor's call. Its END must actually land a year (or two)
    before the current window's end -- a substituted neighbour is ``None``. A
    window that cannot be closed is ``None`` too, never the last annual figure,
    which could be 15 months old and is not a trailing twelve months.
    """
    spans = _visible_spans(series)
    if not spans:
        return None
    now = _ttm_window(spans, None)
    if years_back == 0:
        return now
    prior = _ttm_window(
        spans, spans[-1].end - timedelta(days=years_back * _YOY_LAG_DAYS)
    )
    if now is None or prior is None:
        return None
    if not _ends_a_lag_before(later=now, earlier=prior, years=years_back):
        return None
    return prior


def _ttm_ratio(
    numerator: SeriesPIT, denominator: SeriesPIT, years_back: int = 0
) -> float | None:
    """TTM ``numerator / denominator`` over ONE shared window, or ``None``.

    ``None`` unless both windows close, both END on the same fiscal period
    (``_same_period``) and the base is positive: a ratio on a zero/negative sales
    base has no meaning and is not invented here. The alignment test is the
    ratio's validity -- an FY2023 cash flow over TTM-2026 revenue is not a margin
    -- and no nearest-available window is substituted to manufacture one.
    """
    top = _ttm(numerator, years_back)
    base = _ttm(denominator, years_back)
    if top is None or base is None:
        return None
    if not _same_period(top.end, base.end):
        return None
    if base.value <= 0:
        return None
    return top.value / base.value


def _stock_at(stock: SeriesPIT, as_of: pd.Timestamp) -> _Window | None:
    """The balance-sheet value whose OWN span ends on ``as_of``, or ``None``.

    A stock is a point in time, so it is read AT the flow window's end, never at
    "the newest visible" report: assets reported for a different period would
    make a return-on-assets pair describe two dates at once. A balance sheet
    whose period end misses ``as_of`` by more than ``_SPAN_TOLERANCE_DAYS`` is a
    miss, not something to approximate -- the caller treats ``None`` as neutral.
    """
    matches = tuple(
        span for span in _visible_spans(stock) if _same_period(span.end, as_of)
    )
    # Longest span at that period end wins (``_visible_spans`` orders by length).
    return _Window(value=matches[-1].value, end=matches[-1].end) if matches else None


def _ttm_over_stock(numerator: SeriesPIT, stock: SeriesPIT) -> float | None:
    """TTM ``numerator`` over ``stock`` as of that flow window's END.

    The stock is NOT a TTM window -- total assets on the balance sheet is a point
    in time, so averaging it would be a different (and unasked-for) metric.
    """
    top = _ttm(numerator)
    if top is None:
        return None
    base = _stock_at(stock, top.end)
    if base is None or base.value <= 0 or not np.isfinite(base.value):
        return None
    return top.value / base.value


def _ratio_roc(numerator: SeriesPIT, denominator: SeriesPIT) -> float | None:
    """TTM ``numerator/denominator`` now MINUS the same ratio one TTM ago.

    A DIFFERENCE of ratios in ratio units (percentage points as a fraction), never
    a relative change: dividing by a near-zero or negative prior margin turns a
    sign flip into a fake "+900% improvement". Sign-agnostic by construction -- a
    cash-negative name with a shrinking loss reads positive, which is exactly the
    read a level metric cannot give on a pre-profit issuer.

    ``None`` unless BOTH windows of BOTH ratios are aligned on one period end and
    close on a positive base, and never a stale annual: each window goes through
    ``_ttm``'s lag check and ``_ttm_ratio``'s ``_same_period`` test.
    """
    now = _ttm_ratio(numerator, denominator)
    ago = _ttm_ratio(numerator, denominator, 1)
    if now is None or ago is None:
        return None
    return now - ago


def _net_margin(pit: _FundPIT) -> float | None:
    """TTM net income over TTM revenue -- the profitability sign.

    ``None`` when either window is unreadable, the two windows disagree on the
    period end, or revenue is not positive: a name losing money ranks LOW on a
    small positive margin, and unreadable ranks mid.
    """
    return _ttm_ratio(pit.net_income, pit.revenue)


def _rev_accel(pit: _FundPIT) -> float | None:
    """TTM revenue growth now MINUS the same growth a year ago.

    Acceleration, not level: three TTM windows (now, one year back, two years
    back) give two YoY growths, and the difference is the second derivative. Any
    window that cannot be closed or cannot be placed where it belongs, or a
    non-positive base, is ``None`` -- a half-built growth pair is not an
    acceleration, and a two-year gap is not a one-year growth.
    """
    now = _ttm(pit.revenue)
    prior = _ttm(pit.revenue, 1)
    older = _ttm(pit.revenue, 2)
    if now is None or prior is None or older is None:
        return None
    if prior.value <= 0 or older.value <= 0:
        return None
    return (now.value - prior.value) / prior.value - (
        prior.value - older.value
    ) / older.value


def _op_margin_delta(pit: _FundPIT) -> float | None:
    """TTM operating margin now MINUS the prior-year TTM operating margin.

    Operating leverage: the same margin arithmetic as ``_operating_margin``, read
    once per window. ``None`` when either margin is unreadable.
    """
    return _ratio_roc(pit.operating_income, pit.revenue)


def _roa_roc(pit: _FundPIT) -> float | None:
    """TTM return on assets now MINUS the same one TTM ago, in ratio units.

    Unlike the flow ratios, the asset base is a STOCK, so each window divides its
    TTM net income by the assets reported for THAT window's period end
    (``_stock_at``): rolling assets forward with FY+YTD-YTD would be arithmetic
    on two different points in time, and reading "the newest balance sheet" for
    the prior window would pair a 2026 asset base with 2025 earnings.

    ``None`` if either flow is unclosable, either flow window failed its lag
    check, or either asset base is missing or not positive.
    """
    now = _ttm(pit.net_income)
    ago = _ttm(pit.net_income, 1)
    if now is None or ago is None:
        return None
    now_assets = _stock_at(pit.assets, now.end)
    ago_assets = _stock_at(pit.assets, ago.end)
    if now_assets is None or ago_assets is None:
        return None
    if now_assets.value <= 0 or ago_assets.value <= 0:
        return None
    return now.value / now_assets.value - ago.value / ago_assets.value


def _roa(pit: _FundPIT) -> float | None:
    """TTM net income over total assets reported for that same period end."""
    return _ttm_over_stock(pit.net_income, pit.assets)


def _accruals(pit: _FundPIT) -> float | None:
    """TTM (operating cash flow - net income) over assets at that window's end.

    LOWER is the better company -- earnings the cash flow actually backed -- so
    ``fund_cross_section`` ranks this mode INVERTED. The value itself stays the
    honest ratio; only the percentile flips. ``None`` unless the two flows end on
    the same period AND the balance sheet is reported for that same period end.
    """
    cash = _ttm(pit.operating_cash_flow)
    net = _ttm(pit.net_income)
    if cash is None or net is None or not _same_period(cash.end, net.end):
        return None
    base = _stock_at(pit.assets, cash.end)
    if base is None or base.value <= 0:
        return None
    return (cash.value - net.value) / base.value


def _fcf_margin(pit: _FundPIT) -> float | None:
    """TTM free cash flow over TTM revenue on ONE shared window, or ``None``.

    ``free_cash_flow`` is a derived field (absent when capex was never tagged),
    so this mode degrades to neutral on the many names with a stale or missing
    fiscal year rather than guessing one.
    """
    return _ttm_ratio(pit.free_cash_flow, pit.revenue)


#: Metric -> reader. One table, so a new ``risk_fund`` mode is one Literal member
#: plus one entry here and nowhere else; the test pins the two sets equal.
_FUND_READERS: dict[FundMetric, Callable[[_FundPIT], float | None]] = {
    "revyoy": lambda pit: _rev_yoy(pit.revenue),
    "opmarg": lambda pit: _operating_margin(pit.revenue, pit.operating_income),
    "netmargin": _net_margin,
    "revaccel": _rev_accel,
    "opmargd": _op_margin_delta,
    "roa": _roa,
    "accruals": _accruals,
    "fcfmargin": _fcf_margin,
    "netmarg_roc": lambda pit: _ratio_roc(pit.net_income, pit.revenue),
    "fcfmarg_roc": lambda pit: _ratio_roc(pit.free_cash_flow, pit.revenue),
    "roa_roc": _roa_roc,
    "eps_yoy": lambda pit: _eps_yoy(pit.eps_diluted),
}

#: Every legal non-``"off"`` mode name: a bad ``risk_fund`` fails at parse time
#: instead of silently dropping a leg.
_FUND_MODES: frozenset[str] = frozenset(_FUND_READERS) | {"turnover"}


def fund_pit(store: Fundamentals, sym: str) -> _FundPIT:
    """``sym``'s PIT series read off a fundamentals store (no ctx, no cache).

    The ctx-free core behind ``_fund_pit`` and the ``ctx.fundamentals``
    metric accessors: visibility still comes from each series' bound cursor (or the
    fixed stamp a caller binds), never from this snapshot of the series.
    """
    income = store.income(sym)
    cashflow = store.cashflow(sym)
    return _FundPIT(
        revenue=income.revenue,
        operating_income=income.operating_income,
        net_income=income.net_income,
        operating_cash_flow=cashflow.operating_cash_flow,
        free_cash_flow=cashflow.free_cash_flow,
        assets=store.balance(sym).assets,
        eps_diluted=income.eps_diluted,
    )


def metric_segments(
    pit: _FundPIT, kind: FundMetric
) -> tuple[tuple[pd.Timestamp, ...], tuple[float | None, ...]]:
    """``kind``'s value per visible-filing step, as ``(filed stamps, values)``.

    A metric can only change when a filing becomes visible, so evaluating the
    reader once per distinct ``filed`` stamp (each bound as the cursor) gives
    its whole step function: a bar at ``t`` reads the last segment filed at or
    before ``t``. ``None`` segments (unreadable windows) stay ``None`` -- the
    caller maps them to its own neutral (NaN on a series, 1.0 on the score).
    """
    readers = _FUND_READERS
    assert kind in readers, f"unknown fundamental metric {kind!r}"
    stamps = tuple(
        sorted(
            {
                stamp
                for series in (
                    pit.revenue,
                    pit.operating_income,
                    pit.net_income,
                    pit.operating_cash_flow,
                    pit.free_cash_flow,
                    pit.assets,
                    pit.eps_diluted,
                )
                for stamp in series.filed
            }
        )
    )
    values: list[float | None] = []
    for stamp in stamps:
        bound = replace(
            pit,
            revenue=pit.revenue.bind(lambda s=stamp: s),
            operating_income=pit.operating_income.bind(lambda s=stamp: s),
            net_income=pit.net_income.bind(lambda s=stamp: s),
            operating_cash_flow=pit.operating_cash_flow.bind(lambda s=stamp: s),
            free_cash_flow=pit.free_cash_flow.bind(lambda s=stamp: s),
            assets=pit.assets.bind(lambda s=stamp: s),
            eps_diluted=pit.eps_diluted.bind(lambda s=stamp: s),
        )
        values.append(readers[kind](bound))
    return stamps, tuple(values)


def metric_at(
    segments: tuple[tuple[pd.Timestamp, ...], tuple[float | None, ...]],
    stamp: pd.Timestamp,
) -> float | None:
    """Segment value visible at ``stamp`` (last filing at/before it), or None."""
    stamps, values = segments
    idx = bisect.bisect_right(stamps, stamp)
    return values[idx - 1] if idx > 0 else None


def _fund_pit(ctx: StrategyContext, sym: str) -> _FundPIT:
    """``sym``'s PIT series for the run, held in ``ctx.shared``.

    Safe to hold because visibility is derived from the engine cursor at READ
    time -- what is cached is the cursor CALLABLE, never the visible window, so a
    held series cannot freeze a point-in-time read. What it saves is rebuilding
    the statements' field series on every bar.
    """
    cache: dict[str, _FundPIT] = ctx.shared.setdefault(_FUND_SERIES_KEY, {})
    hit = cache.get(sym)
    if hit is not None:
        return hit
    held = fund_pit(ctx.fundamentals, sym)
    cache[sym] = held
    return held


def _fund_value(ctx: StrategyContext, sym: str, kind: FundMetric) -> float | None:
    """``sym``'s chosen fundamental, cached on (metric, symbol, visible rows).

    Visibility only GROWS with the cursor, so an unchanged visible-row count means
    an unchanged string of filings and the derived number still stands: the TTM
    arithmetic runs once per name per FILING, not once per bar. The cache is a
    ``ctx.shared`` dict of two scalars per (universe x metric), so it is bounded
    and reset per run by construction -- no module-level state.

    ``None`` means unreadable, and the caller must treat that as NEUTRAL: never 0,
    never a guess.
    """
    cache: dict[tuple[str, str], _FundRead] = ctx.shared.setdefault(_FUND_READ_KEY, {})
    key = (kind, sym)
    pit = _fund_pit(ctx, sym)
    # One monotone counter over ALL the series this enum can read: it steps
    # exactly when any statement gains a filing, which is exactly when the
    # derived number must be recomputed.
    count = pit.visible_count
    hit = cache.get(key)
    if hit is not None and hit.count == count:
        return hit.value
    value = _FUND_READERS[kind](pit)
    cache[key] = _FundRead(count=count, value=value)
    return value


def _turnover(ctx: StrategyContext, sym: str) -> float | None:
    """20-day average dollar volume over TTM revenue, or ``None`` unreadable.

    ``close * volume`` off the cursor-truncated daily feed, averaged over
    ``_TURNOVER_WIN`` bars and divided by the symbol's TTM revenue window
    (``_ttm`` over the visible spans). Split-invariant by construction, so no
    market-cap read is needed; both legs are point-in-time. ``None`` when the
    daily feed is short or absent, the candle read fails, revenue's window does
    not close, or revenue is not positive.
    """
    try:
        o = ctx.ohlcv(sym, _TURNOVER_INTERVAL)
    except KeyError:
        return None
    close = o.close.to_array()
    volume = o.volume.to_array()
    if close.size < _TURNOVER_WIN or volume.size < _TURNOVER_WIN:
        return None
    adv = float(np.mean(close[-_TURNOVER_WIN:] * volume[-_TURNOVER_WIN:]))
    if not np.isfinite(adv):
        return None
    win = _ttm(_fund_pit(ctx, sym).revenue)
    if win is None or win.value <= 0.0:
        return None
    return adv / win.value


def _metric_value(ctx: StrategyContext, sym: str, kind: MetricKind) -> float | None:
    """``kind``'s raw value for ``sym`` at the cursor, or ``None`` unreadable.

    The filing-step metrics go through ``_fund_value``'s per-filing cache; the
    candle-derived turnover cannot (its value moves every bar and its cache is
    ``fund_cross_section``'s per-cursor one).
    """
    if kind == "turnover":
        return _turnover(ctx, sym)
    return _fund_value(ctx, sym, kind)


def fund_mult(strength: float, r: float) -> float:
    """Clamped ``1 + strength*(2r - 1)``: percentile ``r`` in [0,1], neutral 1.0."""
    raw = 1.0 + strength * (2.0 * r - 1.0)
    return float(min(_FUND_MULT_HI, max(_FUND_MULT_LO, raw)))


def _ranked(kind: FundKind, value: float) -> float:
    """The value a mode RANKS on: ``accruals`` negated so LOWER ranks better.

    High accruals mean earnings the cash flow did not back, so the quality sign is
    the opposite of every other mode here. The flip lives at the rank, not in the
    metric, so the cached value stays the honest ratio.
    """
    return -value if kind == _INVERTED_METRIC else value


def fund_cross_section(
    ctx: StrategyContext,
    kind: MetricKind,
    strength: float,
    cohort: frozenset[str] | None = None,
) -> FundCross:
    """One bucket's fundamentals cross-section, cached in ``ctx.shared``.

    ``pct`` is the fraction of readable names strictly below each symbol (ties
    split) -- ``pct_rank``'s rule, so this ranks exactly like the dollar-volume
    factor -- and ``mean_mult`` is the mean multiplier at ``strength`` over
    ``cohort``'s readable names when a cohort is given, else over the whole
    readable universe. ``cohort=None`` keeps the old universe divisor, so
    callers that do not know their sized book are unchanged; passing the sized
    cohort makes the divisor match the book the factor actually sizes.
    Names with no read are ABSENT, which is what makes their multiplier exactly
    1.0 and keeps them out of the divisor as well.

    Ranking stays over the whole readable universe, not just the selected names: the
    selection gate already decides who may open, and re-ranking 35 names that stay
    picked for 126 bars would be a near-static factor on a thin cross-section.
    """
    cache: dict[tuple[str, float, object, object], FundCross] = ctx.shared.setdefault(
        _FUND_XS_KEY, {}
    )
    # Keyed on the CURSOR as well as the read: visibility grows bar by bar, so a
    # cross-section is only valid for the timestamp it was built on. The cohort
    # changes the divisor, so it is part of the key too.
    key = (kind, strength, ctx.candle.timestamp, cohort)
    if key in cache:
        return cache[key]
    vals: dict[str, float] = {}
    for sym in ctx.symbols:
        if sym.startswith("GATE_"):
            continue
        v = _metric_value(ctx, sym, kind)
        if v is not None and np.isfinite(v):
            vals[sym] = _ranked(kind, v)
    pct = {sym: pct_rank(vals, sym) for sym in vals}
    names = list(pct) if cohort is None else [s for s in pct if s in cohort]
    mean = (
        float(np.mean([fund_mult(strength, pct[s]) for s in names])) if names else 1.0
    )
    out = FundCross(pct=pct, mean_mult=mean)
    if len(cache) > 8:  # keep the per-run cache bounded
        cache.clear()
    cache[key] = out
    return out


def fund_spec(spec: FundSpec) -> tuple[FundTerm, ...]:
    """Parse a ``risk_fund`` spec into ``(mode, sign)`` terms.

    A bare string is a one-term spec, so every single-mode config behaves
    exactly as before, and ``"off"`` (or an empty sequence) yields no terms.
    A sequence is split equally by ``fund_score``. A leading ``-`` inverts THAT
    factor's rank only: the parsed sign multiplies the global ``risk_fund_str``
    strength, so a mixed-direction pair costs one ``-`` and no new parameter.
    """
    tokens = (spec,) if isinstance(spec, str) else tuple(spec)
    terms: list[FundTerm] = []
    for token in tokens:
        negated = token.startswith("-")
        name = token[1:] if negated else token
        if name == "off":
            continue
        assert name in _FUND_MODES, f"unknown risk_fund mode {token!r}"
        terms.append((cast(MetricKind, name), -1.0 if negated else 1.0))
    assert len(terms) <= _MAX_FUND_TERMS, f"risk_fund split too wide: {tokens!r}"
    return tuple(terms)


def _leg_score(
    ctx: StrategyContext,
    kind: MetricKind,
    strength: float,
    sym: str,
    cohort: frozenset[str] | None = None,
) -> float:
    """One factor's conserved score for ``sym``; neutral 1.0 when unreadable."""
    cross = fund_cross_section(ctx, kind, strength, cohort)
    r = cross.pct.get(sym)
    if r is None or not np.isfinite(cross.mean_mult) or cross.mean_mult <= 0.0:
        return 1.0
    return fund_mult(strength, r) / cross.mean_mult


def fund_score(
    ctx: StrategyContext,
    spec: FundSpec,
    strength: float,
    sym: str,
    cohort: frozenset[str] | None = None,
) -> float:
    """CONSERVED-IN-EXPECTATION fundamentals amplifier: the multiplier over its
    readable cohort's mean, or the equal-weight mean of several such scores.

    A single mode is the old behaviour verbatim. A sequence of modes SPLITS the
    amp budget equally: each leg is conserved over its own readable cohort and
    the scores are averaged, so ``risk_amp`` multiplies the average. A name
    unreadable on one leg takes the neutral 1.0 for that leg.

    Dividing each leg by ``mean_mult`` is the point of the term: the factor then
    re-RANKS the cohort instead of levering it, so nothing inflates
    SYSTEMATICALLY merely because every name got bigger (the same construction as
    the dollar-volume concentration score, which compensates by cutting the rest).

    ``cohort`` selects the divisor population. ``None`` divides by the mean over
    every READABLE symbol in ``ctx.symbols`` -- the historical contract, kept for
    callers with no sized book to name. A caller that passes its sized cohort
    (the selected picks) gets the divisor over THAT set's readable names, a pure
    renormalisation that removes the cohort-sampling leak where the selected
    names' mean multiplier differs from the universe mean. Callers that do not
    pass ``cohort`` are unchanged by construction.

    Neutral (1.0, and never 0) when the spec is off, the strength is 0, or the
    name has no readable fundamental: a missing filing is not a weak company.
    """
    if strength == 0.0:
        return 1.0
    terms = fund_spec(spec)
    if not terms:
        return 1.0
    legs = tuple(
        _leg_score(ctx, mode, strength * sign, sym, cohort) for mode, sign in terms
    )
    return sum(legs) / len(legs)
