"""Point-in-time fundamentals amplifier, shared by every strategy that sizes on
one fundamental.

``fund_score`` re-ranks the cross-section instead of levering it: a name's
percentile maps through ``fund_mult`` and is divided by the mean multiplier of
the names that were READ. Conservation is in EXPECTATION over the readable
cohort, not exactly over the sized book, so sampling drift is the ceiling.

Four rules are load-bearing, each with its reason at the code:

1. DELTAS ARE PERCENTAGE POINTS, never relative percent: a near-zero or negative
   prior base turns a sign flip into a fake +900% "improvement", so a
   non-positive base in EITHER window is ``None``.
2. POINT-IN-TIME: only ``SeriesPIT.values()``/``spans()`` are cursor-safe
   (``SeriesPIT.window`` holds rows filed after the cursor). No DB I/O: series
   live in ``ctx.shared`` and their cursor stays a callable.
3. ``None`` => NEUTRAL 1.0, never 0, never a guess: a name with no closeable
   window is absent from the cross-section and from its divisor as well.
4. TWO MEASURES SHARE ONE WINDOW (``_same_period``): never substitute the
   nearest available window, never fall back to a stale annual.
"""

from __future__ import annotations

import bisect
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Literal, NamedTuple, cast, get_args

import numpy as np
import pandas as pd

from src.bt.strategies.dsl import StrategyContext
from src.bt.strategies.fundamentals_context import Fundamentals, SeriesPIT


def pct_rank(vals: Mapping[str, float], sym: str) -> float:
    """Fraction of the cross-section strictly below ``vals[sym]`` (0..1).

    The ONE ranking rule, so two factors can never disagree on a tie.
    """
    v = vals[sym]
    below = sum(1 for u in vals.values() if u < v)
    ties = sum(1 for u in vals.values() if u == v) - 1
    return (below + 0.5 * ties) / max(1, len(vals) - 1)


#: Fiscal-span constants, COPIED here: a DB-loading import cannot run inside
#: ``on_candle``.
_ANNUAL_SPAN_MIN_DAYS: int = 350
_SPAN_TOLERANCE_DAYS: int = 10
_YOY_LAG_DAYS: int = 350
_YEAR_SHIFT_DAYS: int = 365
#: Clamp on the multiplier: the floor stops a large strength from driving a
#: name's size to zero, the ceiling stops one name owning the book.
_FUND_MULT_LO: float = 0.05
_FUND_MULT_HI: float = 4.0
_FUND_SERIES_KEY = "_fund_amp_series"
_FUND_CURVE_KEY = "_fund_amp_curve"
_FUND_READ_KEY = "_fund_amp_read"
_FUND_XS_KEY = "_fund_amp_xs"
_FUND_FILED_KEY = "_fund_amp_filed"

#: The fundamentals a strategy can select. ``"off"`` never reaches a read; every
#: other member is read by exactly one entry of ``_METRIC_RULES``.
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
    "sharesgrowth",
    "fcfyield",
]
FundKind = Literal["off", FundMetric]
#: Fiscal series a rule may name (``_series_map`` supplies every one of them).
SeriesName = Literal[
    "revenue",
    "operating_income",
    "net_income",
    "operating_cash_flow",
    "free_cash_flow",
    "assets",
    "eps_diluted",
    "shares_outstanding",
]
#: Lower is the better company: high accruals are earnings the cash flow never
#: backed, high share growth is dilution. Ranked inverted, value stays honest.
_INVERTED_METRICS: frozenset[FundMetric] = frozenset({"accruals", "sharesgrowth"})
#: Depends on the CURSOR close, so the cache entry must carry the price read at.
_PRICE_METRICS: frozenset[FundMetric] = frozenset({"fcfyield"})


class _Fact(NamedTuple):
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


class _Window(NamedTuple):
    """One CLOSED window: the value and the period end it describes, because two
    measures can only be divided when their windows end together."""

    value: float
    end: pd.Timestamp


def _same_period(one: pd.Timestamp, other: pd.Timestamp) -> bool:
    """Whether two windows END on the same fiscal period (52/53-week slack)."""
    return abs((one - other).days) <= _SPAN_TOLERANCE_DAYS


def _lagged_ok(later_end: pd.Timestamp, earlier_end: pd.Timestamp, years: int) -> bool:
    """Whether ``earlier_end`` lands ``years`` fiscal years before ``later_end``.

    The lag pin undershoots a calendar year, so the slack is that undershoot
    plus ``years`` of 52/53-week drift; a window picked OLDER is a substituted
    neighbour, not the comparable.
    """
    target = later_end - timedelta(days=years * _YEAR_SHIFT_DAYS)
    slack = (_YEAR_SHIFT_DAYS - _YOY_LAG_DAYS) + years * _SPAN_TOLERANCE_DAYS
    return abs((earlier_end - target).days) <= slack


class _Curve:
    """One ``SeriesPIT``'s VISIBLE facts, parsed once per read (the ONLY
    ``SeriesPIT`` reader here: ``values()``/``spans()``). Ordered by end then by
    LENGTH, so the newest period's LONGEST span wins -- a 10-Q states a discrete
    quarter and a YTD figure on one period_end, and only YTD rolls a year."""

    __slots__ = ("_facts",)

    def __init__(self, series: SeriesPIT) -> None:
        self._facts = tuple(
            sorted(
                (
                    _Fact(value=value, start=start, end=end)
                    for value, (start, end) in zip(series.values(), series.spans())
                ),
                key=lambda fact: (fact.end, fact.days),
            )
        )

    def ttm(self, lag: int = 0) -> _Window | None:
        """Trailing-twelve-month FLOW window ``lag`` years back, or None.

        An annual newest span IS the window; an interim rolls forward as
        ``last_FY + YTD_now - YTD_prior``. An unclosable roll is ``None``, never
        the last fiscal year: a stale annual is not a trailing twelve months.
        """
        if not self._facts:
            return None
        now = self._roll(None)
        if lag == 0:
            return now
        prior = self._roll(self._facts[-1].end - timedelta(days=lag * _YOY_LAG_DAYS))
        if now is None or prior is None:
            return None
        return prior if _lagged_ok(now.end, prior.end, years=lag) else None

    def stock(self, lag: int = 0) -> _Window | None:
        """Newest BALANCE fact, ``lag`` fiscal years back, or None (lag pinned)."""
        if not self._facts:
            return None
        now = self._facts[-1]
        if lag == 0:
            return _Window(value=now.value, end=now.end)
        cut = now.end - timedelta(days=lag * _YOY_LAG_DAYS)
        prior = next((f for f in reversed(self._facts) if f.end <= cut), None)
        if prior is None or not _lagged_ok(now.end, prior.end, years=lag):
            return None
        return _Window(value=prior.value, end=prior.end)

    def at(self, end: pd.Timestamp) -> _Window | None:
        """Balance fact reported for period ``end``, or None: a stock is a point in
        time, never "the newest visible" sheet for another period's flow."""
        matches = tuple(f for f in self._facts if _same_period(f.end, end))
        if not matches:
            return None
        last = matches[-1]
        return _Window(value=last.value, end=last.end)

    def _roll(self, cut: pd.Timestamp | None) -> _Window | None:
        """TTM window over facts ending at/before ``cut`` (None = newest)."""
        eligible = tuple(f for f in self._facts if cut is None or f.end <= cut)
        if not eligible:
            return None
        latest = eligible[-1]
        if latest.annual:
            return _Window(value=latest.value, end=latest.end)
        last_fy = next(
            (f for f in reversed(eligible) if f.annual and f.end < latest.end), None
        )
        if last_fy is None:
            return None
        prior = self._prior_ytd(eligible, latest)
        if prior is None or not self._opens_year(last_fy, latest):
            return None
        return _Window(value=last_fy.value + latest.value - prior.value, end=latest.end)

    @staticmethod
    def _opens_year(fiscal_year: _Fact, interim: _Fact) -> bool:
        """Whether ``interim`` starts where the NEXT fiscal year starts.

        Length cannot decide it (a first-quarter YTD span IS three months long),
        yet ``FY + Q1 - Q1_prior`` is twelve months while ``FY + Q - Q`` repeats a
        quarter -- so the start date decides, with 52/53-week slack.
        """
        expected = fiscal_year.start + timedelta(days=_YEAR_SHIFT_DAYS)
        return abs((interim.start - expected).days) <= _SPAN_TOLERANCE_DAYS

    @staticmethod
    def _prior_ytd(eligible: Sequence[_Fact], ytd: _Fact) -> _Fact | None:
        """The interim span a year before ``ytd``, matched on dates AND length."""
        target_start = ytd.start - timedelta(days=_YEAR_SHIFT_DAYS)
        target_end = ytd.end - timedelta(days=_YEAR_SHIFT_DAYS)
        matches = [
            fact
            for fact in eligible
            if not fact.annual
            and abs((fact.start - target_start).days) <= _SPAN_TOLERANCE_DAYS
            and abs((fact.end - target_end).days) <= _SPAN_TOLERANCE_DAYS
            and abs(fact.days - ytd.days) <= _SPAN_TOLERANCE_DAYS
        ]
        return matches[-1] if matches else None


class _CachedCurve(NamedTuple):
    """A parsed curve and the visible-row count it was parsed at."""

    count: int
    curve: _Curve


class _CurveView(Mapping[SeriesName, _Curve]):
    """Lazy per-cursor view of one symbol's curves.

    A series is parsed on first lookup and reused while its visible-row count is
    unchanged, so a curve is built once per filing and shared across every metric
    and read: a rule touches only the two or three series it names.
    """

    __slots__ = ("_cache", "_series", "_sym")

    def __init__(
        self,
        cache: dict[tuple[str, SeriesName], _CachedCurve],
        sym: str,
        series: Mapping[SeriesName, SeriesPIT],
    ) -> None:
        self._cache = cache
        self._sym = sym
        self._series = series

    def __getitem__(self, name: SeriesName) -> _Curve:
        series = self._series[name]
        count = series.visible
        hit = self._cache.get((self._sym, name))
        if hit is None or hit.count != count:
            hit = _CachedCurve(count=count, curve=_Curve(series))
            self._cache[(self._sym, name)] = hit
        return hit.curve

    def __iter__(self) -> Iterator[SeriesName]:
        return iter(self._series)

    def __len__(self) -> int:
        return len(self._series)


_Curves = Mapping[SeriesName, _Curve]
_Rule = Callable[[_Curves, float | None], float | None]


class _FundRead(NamedTuple):
    """One cached read: the visible-row count and price it was read at, so an
    unchanged filing string reuses it and a moved close recomputes."""

    count: int
    price: float | None
    value: float | None


@dataclass(frozen=True)
class FundCross:
    """One bucket's cross-section: the percentile per readable symbol, plus the
    MEAN multiplier the factor is divided by -- the conservation divisor."""

    pct: dict[str, float]
    mean_mult: float


@dataclass(frozen=True)
class FundTilt:
    """A strategy's fundamentals tilt: which metric to read and how hard."""

    kind: FundKind = "off"
    strength: float = 0.0


@dataclass(frozen=True)
class _RatioSpec:
    """A numerator/denominator series pair for one ratio rule."""

    num: SeriesName
    den: SeriesName


@dataclass(frozen=True)
class FundQuery:
    """One TTM flow read: symbol, series and optional year lag."""

    sym: str
    series: SeriesName
    lag: int = 0


@dataclass(frozen=True)
class FundSeriesRequest:
    """One filing-step series read: store, symbol, metric and bar stamps."""

    store: Fundamentals
    sym: str
    kind: FundMetric
    stamps: Sequence[pd.Timestamp]


def _ratio(num: _Window | None, den: _Window | None) -> float | None:
    """``num / den`` on ONE period, or None.

    None unless both windows close, both END on the same fiscal period and the
    base is positive: an FY2023 cash flow over TTM-2026 revenue is not a margin.
    """
    if num is None or den is None:
        return None
    if not _same_period(num.end, den.end) or den.value <= 0.0:
        return None
    value = num.value / den.value
    return value if np.isfinite(value) else None


def _flow_ratio(c: _Curves, spec: _RatioSpec, lag: int = 0) -> float | None:
    """TTM ``spec.num / spec.den`` on one shared window, ``lag`` years back."""
    return _ratio(c[spec.num].ttm(lag), c[spec.den].ttm(lag))


def _flow_roc(c: _Curves, num: SeriesName, den: SeriesName) -> float | None:
    """TTM ``num/den`` now MINUS the same ratio one TTM ago, in ratio units.

    A DIFFERENCE of ratios (percentage points as a fraction), never a relative
    change: a cash-negative name with a shrinking loss reads positive.
    """
    spec = _RatioSpec(num, den)
    now = _flow_ratio(c, spec)
    ago = _flow_ratio(c, spec, 1)
    if now is None or ago is None:
        return None
    return now - ago


def _flow_growth(c: _Curves, series: SeriesName) -> float | None:
    """TTM flow growth YoY, as a fraction; a non-positive prior base is None."""
    now = c[series].ttm(0)
    prior = c[series].ttm(1)
    if now is None or prior is None or prior.value <= 0.0:
        return None
    growth = (now.value - prior.value) / prior.value
    return growth if np.isfinite(growth) else None


def _flow_accel(c: _Curves, series: SeriesName) -> float | None:
    """TTM growth now MINUS a year ago; both prior bases must be positive."""
    now, prior, older = c[series].ttm(0), c[series].ttm(1), c[series].ttm(2)
    if now is None or prior is None or older is None:
        return None
    if prior.value <= 0.0 or older.value <= 0.0:
        return None
    accel = (now.value - prior.value) / prior.value - (
        prior.value - older.value
    ) / older.value
    return accel if np.isfinite(accel) else None


def _flow_over_stock(c: _Curves, spec: _RatioSpec, lag: int = 0) -> float | None:
    """TTM ``spec.num`` over ``spec.den`` at that flow window's END (a stock
    is not a TTM)."""
    top = c[spec.num].ttm(lag)
    if top is None:
        return None
    return _ratio(top, c[spec.den].at(top.end))


def _flow_over_stock_roc(
    c: _Curves, num: SeriesName, stock: SeriesName
) -> float | None:
    """TTM ``num/stock`` now MINUS the same one TTM ago, in ratio units."""
    spec = _RatioSpec(num, stock)
    now = _flow_over_stock(c, spec)
    ago = _flow_over_stock(c, spec, 1)
    if now is None or ago is None:
        return None
    return now - ago


def _stock_growth(c: _Curves, series: SeriesName) -> float | None:
    """YoY growth of a balance-sheet stock.

    A non-positive count on EITHER leg is None: a zero base would read as -100%
    growth and rank top under inversion, turning bad data into the strongest buy.
    """
    now = c[series].stock(0)
    prior = c[series].stock(1)
    if now is None or prior is None:
        return None
    if now.value <= 0.0 or prior.value <= 0.0:
        return None
    growth = (now.value - prior.value) / prior.value
    return growth if np.isfinite(growth) else None


def _accruals(c: _Curves) -> float | None:
    """TTM (operating cash flow - net income) over assets at that window's end."""
    cash = c["operating_cash_flow"].ttm(0)
    net = c["net_income"].ttm(0)
    if cash is None or net is None or not _same_period(cash.end, net.end):
        return None
    assets = c["assets"].at(cash.end)
    if assets is None:
        return None
    return _ratio(_Window(value=cash.value - net.value, end=cash.end), assets)


def _fcf_yield(c: _Curves, price: float | None) -> float | None:
    """TTM free cash flow over market cap ``shares * close``.

    The close is the CURSOR's latest bar (bound by the caller); the filing-step
    path binds no bar, so it answers None rather than inventing a price.
    """
    flow = c["free_cash_flow"].ttm(0)
    if flow is None or price is None:
        return None
    shares = c["shares_outstanding"].at(flow.end)
    if shares is None:
        return None
    market_cap = shares.value * price
    if not np.isfinite(market_cap) or market_cap <= 0.0:
        return None
    return _ratio(flow, _Window(value=market_cap, end=flow.end))


#: Metric -> rule. One table, so a new mode is one Literal member plus one entry
#: here; the assert pins the two sets equal at import time.
_METRIC_RULES: dict[FundMetric, _Rule] = {
    "revyoy": lambda c, _: _flow_growth(c, "revenue"),
    "opmarg": lambda c, _: _flow_ratio(c, _RatioSpec("operating_income", "revenue")),
    "netmargin": lambda c, _: _flow_ratio(c, _RatioSpec("net_income", "revenue")),
    "revaccel": lambda c, _: _flow_accel(c, "revenue"),
    "opmargd": lambda c, _: _flow_roc(c, "operating_income", "revenue"),
    "roa": lambda c, _: _flow_over_stock(c, _RatioSpec("net_income", "assets")),
    "accruals": lambda c, _: _accruals(c),
    "fcfmargin": lambda c, _: _flow_ratio(c, _RatioSpec("free_cash_flow", "revenue")),
    "netmarg_roc": lambda c, _: _flow_roc(c, "net_income", "revenue"),
    "fcfmarg_roc": lambda c, _: _flow_roc(c, "free_cash_flow", "revenue"),
    "roa_roc": lambda c, _: _flow_over_stock_roc(c, "net_income", "assets"),
    "eps_yoy": lambda c, _: _flow_growth(c, "eps_diluted"),
    "sharesgrowth": lambda c, _: _stock_growth(c, "shares_outstanding"),
    "fcfyield": lambda c, p: _fcf_yield(c, p),
}
assert set(_METRIC_RULES) == set(get_args(FundMetric)), "FundMetric drift"
#: Every selectable metric, in ``_METRIC_RULES`` order.
FUND_METRICS: tuple[FundMetric, ...] = tuple(_METRIC_RULES)
#: Metrics that HAVE a value without a price, i.e. on the filing-step series
#: path (``fund_series_at`` / ``ctx.fundamentals.<metric>``): ``FUND_METRICS``
#: minus the price-dependent ones, which only the cursor path can read.
FUND_SERIES_METRICS: tuple[FundMetric, ...] = tuple(
    kind for kind in FUND_METRICS if kind not in _PRICE_METRICS
)


def _require_series_metric(kind: FundMetric) -> None:
    """Raise unless ``kind`` has a value without a cursor close."""
    if kind in _PRICE_METRICS:
        raise ValueError(
            f"{kind!r} is price-dependent: it is read per cursor bar via "
            "fund_score/_metric_value, never on the filing-step series path"
        )


def _series_map(store: Fundamentals, sym: str) -> dict[SeriesName, SeriesPIT]:
    """``sym``'s PIT series off a fundamentals store (no ctx, no cache)."""
    income = store.income(sym)
    balance = store.balance(sym)
    cashflow = store.cashflow(sym)
    return {
        "revenue": income.revenue,
        "operating_income": income.operating_income,
        "net_income": income.net_income,
        "operating_cash_flow": cashflow.operating_cash_flow,
        "free_cash_flow": cashflow.free_cash_flow,
        "assets": balance.assets,
        "eps_diluted": income.eps_diluted,
        "shares_outstanding": balance.shares_outstanding,
    }


def _series_for(ctx: StrategyContext, sym: str) -> dict[SeriesName, SeriesPIT]:
    """``sym``'s PIT series for the run, held in ``ctx.shared``: what is cached is
    the cursor CALLABLE, never the visible window, so it cannot freeze a read."""
    cache: dict[str, dict[SeriesName, SeriesPIT]] = ctx.shared.setdefault(
        _FUND_SERIES_KEY, {}
    )
    hit = cache.get(sym)
    if hit is not None:
        return hit
    held = _series_map(ctx.fundamentals, sym)
    cache[sym] = held
    return held


def _curves(ctx: StrategyContext, sym: str) -> _Curves:
    """Lazy curve view for ``sym``, cached per (symbol, series) in ``ctx.shared``."""
    cache: dict[tuple[str, SeriesName], _CachedCurve] = ctx.shared.setdefault(
        _FUND_CURVE_KEY, {}
    )
    return _CurveView(cache, sym, _series_for(ctx, sym))


def fund_ttm(ctx: StrategyContext, query: FundQuery) -> float | None:
    """``query.sym``'s TTM flow value for ``query.series`` ``query.lag`` years back,
    or None."""
    window = _curves(ctx, query.sym)[query.series].ttm(query.lag)
    return None if window is None else window.value


def fund_series_at(query: FundSeriesRequest) -> np.ndarray:
    """``query.kind``'s value at each bar stamp on the filing-step axis, else NaN.

    A metric can only change when a filing becomes visible, so the rule runs once
    per distinct ``filed`` stamp and a bar reads the last step at or before it.
    Raises ``ValueError`` for a price-dependent kind (``_PRICE_METRICS``): it has
    no value without a cursor close, so it never belongs on this axis.
    """
    _require_series_metric(query.kind)
    series = _series_map(query.store, query.sym)
    steps = tuple(sorted({s for pit in series.values() for s in pit.filed}))
    out = np.full(len(query.stamps), np.nan, dtype=np.float64)
    if not steps:
        return out
    # One bind per series: the probe slot carries the step, so a step costs a
    # list write instead of rebinding every series.
    probe: list[pd.Timestamp | None] = [None]
    bound = {name: pit.bind(lambda: probe[0]) for name, pit in series.items()}
    rule = _METRIC_RULES[query.kind]
    values: list[float | None] = []
    for step in steps:
        probe[0] = step
        value = rule({name: _Curve(pit) for name, pit in bound.items()}, None)
        values.append(value if value is not None and np.isfinite(value) else None)
    for i, stamp in enumerate(query.stamps):
        idx = bisect.bisect_right(steps, stamp)
        value = values[idx - 1] if idx > 0 else None
        if value is not None:
            out[i] = value
    return out


def _latest_close(ctx: StrategyContext, sym: str) -> float | None:
    """``sym``'s cursor close, or None when no usable bar is visible."""
    try:
        view = ctx.ta.close(sym, ctx.interval)
    except KeyError:
        return None
    if len(view) == 0:
        return None
    price = float(view[-1])
    return price if np.isfinite(price) and price > 0.0 else None


def _visibility_count(ctx: StrategyContext, sym: str) -> int:
    """Cache token for ``sym``: readable filing dates at/before the cursor.

    The union of the symbol's per-series ``filed`` stamps, so the count steps at
    exactly the boundaries the per-series visible-count sum does -- resolved
    once per symbol per read, not once per metric series.
    """
    cache: dict[str, tuple[pd.Timestamp, ...]] = ctx.shared.setdefault(
        _FUND_FILED_KEY, {}
    )
    filed = cache.get(sym)
    if filed is None:
        filed = tuple(
            sorted({d for pit in _series_for(ctx, sym).values() for d in pit.filed})
        )
        cache[sym] = filed
    return ctx.fundamentals.filed_visible(filed)


def _metric_value(ctx: StrategyContext, sym: str, kind: FundMetric) -> float | None:
    """``sym``'s chosen fundamental, cached on (metric, symbol, rows, price).

    Visibility only GROWS with the cursor, so an unchanged visible-row count means
    an unchanged string of filings: the arithmetic runs once per FILING, not per
    bar. A price-dependent mode is keyed on the close too, since a moved close
    does not step the count. ``None`` means unreadable, which is NEUTRAL.
    """
    cache: dict[tuple[str, str], _FundRead] = ctx.shared.setdefault(_FUND_READ_KEY, {})
    key = (kind, sym)
    count = _visibility_count(ctx, sym)
    price = _latest_close(ctx, sym) if kind in _PRICE_METRICS else None
    hit = cache.get(key)
    if hit is not None and hit.count == count and hit.price == price:
        return hit.value
    value = _METRIC_RULES[kind](_curves(ctx, sym), price)
    cache[key] = _FundRead(count=count, price=price, value=value)
    return value


def fund_mult(strength: float, r: float) -> float:
    """Clamped ``1 + strength*(2r - 1)``: percentile ``r`` in [0,1], neutral 1.0."""
    raw = 1.0 + strength * (2.0 * r - 1.0)
    return float(min(_FUND_MULT_HI, max(_FUND_MULT_LO, raw)))


def _ranked(kind: FundMetric, value: float) -> float:
    """The value a mode RANKS on: inverted modes negated so LOWER ranks better."""
    return -value if kind in _INVERTED_METRICS else value


def fund_cross_section(ctx: StrategyContext, tilt: FundTilt) -> FundCross:
    """One bucket's fundamentals cross-section, cached in ``ctx.shared``.

    ``pct`` is the percentile per readable name and ``mean_mult`` the mean
    multiplier over that same population. Unreadable names are ABSENT, which
    keeps their multiplier exactly 1.0 and keeps them out of the divisor too.
    The ranking covers the whole readable universe, not just the selected names:
    a re-rank of the few names that stay picked would be near-static.
    """
    cache: dict[tuple[str, float, object], FundCross] = ctx.shared.setdefault(
        _FUND_XS_KEY, {}
    )
    kind, strength = tilt.kind, tilt.strength
    # A concrete metric only: callers gate the ``"off"`` mode before reading, so
    # an ``"off"`` reach here stays a loud lookup failure, not an empty section.
    metric: FundMetric = cast("FundMetric", kind)
    # Keyed on the CURSOR as well: visibility grows bar by bar, so a cross-section
    # is only valid for the timestamp it was built on.
    key = (kind, strength, ctx.candle.timestamp)
    if key in cache:
        return cache[key]
    vals: dict[str, float] = {}
    for sym in ctx.symbols:
        if sym.startswith("GATE_"):
            continue
        v = _metric_value(ctx, sym, metric)
        if v is not None and np.isfinite(v):
            vals[sym] = _ranked(metric, v)
    pct = {sym: pct_rank(vals, sym) for sym in vals}
    mean = (
        float(np.mean([fund_mult(strength, r) for r in pct.values()])) if pct else 1.0
    )
    out = FundCross(pct=pct, mean_mult=mean)
    if len(cache) > 8:  # keep the per-run cache bounded
        cache.clear()
    cache[key] = out
    return out


def fund_score(ctx: StrategyContext, sym: str, tilt: FundTilt) -> float:
    """CONSERVED-IN-EXPECTATION fundamentals amplifier: multiplier / cohort mean.

    Dividing by ``mean_mult`` re-RANKS the cohort instead of levering it, so
    nothing inflates SYSTEMATICALLY merely because every name got bigger. The
    mean is over every READABLE symbol in ``ctx.symbols``, not the sized subset,
    so a subset mean sits around 1.0 but not exactly at it -- the honest ceiling.

    Neutral (1.0, never 0) when the mode is off, the strength is 0, or the name
    has no readable fundamental: a missing filing is not a weak company.
    """
    if tilt.kind == "off" or tilt.strength == 0.0:
        return 1.0
    cross = fund_cross_section(ctx, tilt)
    r = cross.pct.get(sym)
    if r is None or not np.isfinite(cross.mean_mult) or cross.mean_mult <= 0.0:
        return 1.0
    return fund_mult(tilt.strength, r) / cross.mean_mult
