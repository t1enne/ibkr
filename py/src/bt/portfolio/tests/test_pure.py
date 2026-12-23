"""Tests for pure portfolio functions — critical paths only."""

from dataclasses import dataclass

import pytest

from src.bt.portfolio.pure import (
    apply_fill,
)
from src.bt.portfolio.tests.support import (
    FillSpec,
    LotSpec,
    TradeSpec,
    position,
    trade,
)
from src.bt.portfolio.tests.support import fill as make_fill
from src.bt.portfolio.tests.support import ts as _ts
from src.bt.state import (
    ActionType,
    EquityPoint,
    FillEvent,
    PortfolioState,
    Position,
    TradeStatus,
    create_initial_portfolio,
)


def test_open_long_position():
    portfolio = create_initial_portfolio(
        initial_capital=10000, start_timestamp=_ts("2024-01-01")
    )
    fill_event = make_fill(
        FillSpec(when="2024-01-01", sl=95.0, tp=110.0, commission=1.0)
    )
    new = apply_fill(portfolio, fill_event)
    assert "AAPL" in new.positions
    assert len(new.trades) == 1
    assert portfolio.cash == 10000  # immutable


def test_close_long_position():
    pid = "AAPL_close"
    lot = LotSpec(pid, sl=95.0, tp=110.0)
    portfolio = PortfolioState(
        cash=5000,
        positions={"AAPL": (position(lot),)},
        trades=(trade(TradeSpec(lot)),),
        equity_curve=(
            EquityPoint(
                timestamp=_ts("2024-01-01"),
                equity=6000,
                cash=5000,
                positions_value=1000,
            ),
        ),
        initial_capital=10000,
    )
    event = make_fill(
        FillSpec(
            action=ActionType.close,
            when="2024-01-02",
            price=110.0,
            signal_qty=0.0,
            pid=pid,
            commission=1.0,
        )
    )
    new = apply_fill(portfolio, event)
    assert "AAPL" not in new.positions
    assert new.trades[0].status == TradeStatus.closed
    assert new.trades[0].pnl == 99.0  # (110-100)*10 - 1 close commission
    assert "AAPL" in portfolio.positions  # immutable


def test_close_requires_position_id():
    portfolio = create_initial_portfolio(
        initial_capital=10000, start_timestamp=_ts("2024-01-01")
    )
    portfolio = apply_fill(
        portfolio,
        make_fill(FillSpec(pid="AAPL_open", when="2024-01-01", commission=1.0)),
    )
    event = make_fill(
        FillSpec(
            action=ActionType.close,
            when="2024-01-02",
            price=110.0,
            signal_qty=0.0,
            commission=1.0,
        )
    )
    with pytest.raises(ValueError, match="requires position_id"):
        apply_fill(portfolio, event)


# ---------------------------------------------------------------------------
# multi-position: tag propagation, lot resolution, net reads
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _FillSpec:
    qty: float
    price: float
    position_id: str
    tag: str = ""


def _long_position(spec: _FillSpec) -> Position:
    return position(
        LotSpec(spec.position_id, qty=spec.qty, price=spec.price, tag=spec.tag)
    )


def _fill_long(spec: _FillSpec) -> FillEvent:
    return make_fill(
        FillSpec(
            qty=spec.qty,
            price=spec.price,
            when="2024-01-01",
            pid=spec.position_id,
            commission=1.0,
            tag=spec.tag,
        )
    )


def _fill_short(spec: _FillSpec) -> FillEvent:
    return make_fill(
        FillSpec(
            action=ActionType.short,
            qty=spec.qty,
            price=spec.price,
            when="2024-01-01",
            pid=spec.position_id,
            commission=1.0,
            tag=spec.tag,
        )
    )


def test_open_stores_tag_on_position():
    from src.bt.portfolio.pure import get_symbol_positions, resolve_lot

    portfolio = create_initial_portfolio(
        initial_capital=10000, start_timestamp=_ts("2024-01-01")
    )
    portfolio = apply_fill(
        portfolio, _fill_long(_FillSpec(10.0, 100.0, "AAPL_1", tag="spy-r1"))
    )
    pos = get_symbol_positions(portfolio, "AAPL")[0]
    assert pos.tag == "spy-r1"
    assert resolve_lot((pos,), tag="spy-r1") is pos
    assert resolve_lot((pos,), lot="AAPL_1") is pos


def test_short_partial_then_full_cover_mirror_equity():
    from src.bt.portfolio.pure import calculate_equity

    portfolio = create_initial_portfolio(
        initial_capital=100000, start_timestamp=_ts("2024-01-01")
    )
    portfolio = apply_fill(portfolio, _fill_short(_FillSpec(10.0, 100.0, "SNPS_1")))
    partial = make_fill(
        FillSpec(
            action=ActionType.rebalance,
            when="2024-01-02",
            price=90.0,
            qty=4.0,
            signal_qty=-4.0,
            pid="SNPS_1",
            commission=1.0,
            reason="partial-cover",
        )
    )
    portfolio = apply_fill(portfolio, partial)
    assert calculate_equity(portfolio) == pytest.approx(100098.0)

    final = make_fill(
        FillSpec(
            action=ActionType.rebalance,
            when="2024-01-03",
            price=90.0,
            qty=6.0,
            signal_qty=-6.0,
            pid="SNPS_1",
            commission=1.0,
            reason="full-cover",
        )
    )
    portfolio = apply_fill(portfolio, final)
    assert "AAPL" not in portfolio.positions
    assert portfolio.cash == pytest.approx(100097.0)
    assert calculate_equity(portfolio) == pytest.approx(100097.0)


def test_long_partial_reduce_cash_and_equity():
    from src.bt.portfolio.pure import calculate_equity

    portfolio = create_initial_portfolio(
        initial_capital=100000, start_timestamp=_ts("2024-01-01")
    )
    portfolio = apply_fill(portfolio, _fill_long(_FillSpec(10.0, 100.0, "AAPL_1")))
    reduce = make_fill(
        FillSpec(
            action=ActionType.rebalance,
            when="2024-01-02",
            price=110.0,
            qty=4.0,
            signal_qty=-4.0,
            pid="AAPL_1",
            commission=1.0,
            reason="partial",
        )
    )
    portfolio = apply_fill(portfolio, reduce)
    # cash = 100000 - open (10*100+1) + cover (4*110-1) = 99438.
    assert portfolio.cash == pytest.approx(99438.0)
    # remaining 6@100 last 110 -> value 660; equity = 99438 + 660 = 100098.
    assert calculate_equity(portfolio) == pytest.approx(100098.0)
