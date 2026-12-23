from __future__ import annotations

import pytest

from src.bt.portfolio.pure import apply_fill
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
    PortfolioState,
    TradeStatus,
)

SYMBOL = "DXCM"
LIVE_PID = "DXCM_live"
STALE_PID = "DXCM_gone"


def _portfolio() -> PortfolioState:
    lot = LotSpec(LIVE_PID, symbol=SYMBOL, when="2021-01-04", sl=95.0, tp=120.0)
    return PortfolioState(
        cash=99_000.0,
        positions={SYMBOL: (position(lot),)},
        trades=(trade(TradeSpec(lot)),),
        equity_curve=(
            EquityPoint(
                timestamp=_ts("2021-01-04"),
                equity=100_000.0,
                cash=99_000.0,
                positions_value=1_000.0,
            ),
        ),
        initial_capital=100_000.0,
    )


@pytest.mark.parametrize(
    ("action", "qty"),
    [
        (ActionType.close, 10.0),
        (ActionType.rebalance, -5.0),
        (ActionType.rebalance, 5.0),
    ],
)
def test_stale_position_id_is_a_noop(action: ActionType, qty: float) -> None:
    before = _portfolio()
    fill = make_fill(
        FillSpec(
            action=action,
            symbol=SYMBOL,
            when="2021-01-05",
            price=110.0,
            qty=abs(qty),
            signal_qty=qty,
            pid=STALE_PID,
        )
    )

    after = apply_fill(before, fill)

    assert after == before, "a stale-target fill must not mutate the portfolio"


def test_live_position_id_still_closes() -> None:
    before = _portfolio()
    fill = make_fill(
        FillSpec(
            action=ActionType.close,
            symbol=SYMBOL,
            when="2021-01-05",
            price=110.0,
            pid=LIVE_PID,
            commission=1.0,
        )
    )

    after = apply_fill(before, fill)

    assert SYMBOL not in after.positions
    assert after.cash > before.cash
    assert after.trades[0].status == TradeStatus.closed
