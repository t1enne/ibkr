"""Shared wiring for the ``IbkrBroker`` critical-path tests.

Real client + respx over JSON fixtures; no live call, no inline payload.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import httpx
import pandas as pd
import pytest
import respx

from src.bt.state import ActionType, ExecutionParams, PortfolioState, Position
from src.data.ibkr.client import IbkrClient, IbkrClientConfig
from src.exec.types import FixedCommission
from src.live.adapters.ibkr.broker import ConidLookup, IbkrBroker, IbkrBrokerConfig
from src.live.adapters.ibkr.mapping import SeriesSymbols
from src.live.ports import BookExposure
from src.live.pure import OrderResult
from src.live.result import Err, Ok, Result
from src.live.types import FeedError, OrderIntent

BASE = "https://localhost:5000/v1/api/"
ACCOUNT = "DU452563"
SCOPE = "momentum"
CYCLE_TS = cast("pd.Timestamp", pd.Timestamp("2024-06-03T14:30:00Z"))
ORDER_ID = "979320001"
#: The conid the injected ``_conid`` resolves every ticker to (the lot handle).
CONID = 265598

SUBMIT = f"{BASE}iserver/account/{ACCOUNT}/orders"
STATUS = f"{BASE}iserver/account/order/status/{ORDER_ID}"
REPLY = f"{BASE}iserver/reply/"
POSITIONS = f"{BASE}portfolio/{ACCOUNT}/positions/0"
OPEN_ORDERS = f"{BASE}iserver/account/orders"
TRADES = f"{BASE}iserver/account/trades"

_FIXTURES = Path(__file__).parent / "fixtures"

#: Zero friction/commission: the cohort-scale tests reduce to raw arithmetic.
FLAT_PARAMS = ExecutionParams(
    spread_bps=0.0, slippage_bps=0.0, commission_model=FixedCommission(0.0)
)


def fixture(name: str, key: str | None = None) -> object:
    body = json.loads((_FIXTURES / name).read_text())
    return body if key is None else cast("dict[str, object]", body)[key]


def json_response(body: object, status: int = 200) -> httpx.Response:
    return httpx.Response(status, json=body)


def response(name: str, key: str | None = None, status: int = 200) -> httpx.Response:
    return json_response(fixture(name, key), status)


def orders_response(*rows: object, status: int = 200) -> httpx.Response:
    body: dict[str, object] = {"orders": list(rows)}
    return json_response(body, status)


def trades_response(*trades: object) -> httpx.Response:
    body: dict[str, object] = {"trades": list(trades)}
    return json_response(body)


def captured_working_order(ref: str, order_id: str = ORDER_ID) -> dict[str, object]:
    rows = cast(
        "list[dict[str, object]]", fixture("gateway_working_orders.json", "orders")
    )
    ours = dict(rows[0])
    ours["order_ref"] = ref
    ours["orderId"] = int(order_id)
    return ours


def captured_trade(ref: str) -> dict[str, object]:
    row = dict(cast("dict[str, object]", fixture("account.json", "trade_row")))
    row["order_ref"] = ref
    return row


@pytest.fixture(autouse=True)
def _default_empty_executions():
    respx.get(TRADES).mock(return_value=response("responses.json", "empty_trades"))
    respx.get(POSITIONS).mock(return_value=response("responses.json", "empty_list"))
    yield


def working_order_appears(ref: str) -> None:
    """Working-orders read: empty BEFORE the POST, then OURS lands (filled)."""
    respx.get(OPEN_ORDERS).mock(
        side_effect=[
            response("responses.json", "empty_orders"),
            orders_response(captured_working_order(ref)),
        ]
    )
    respx.get(STATUS).mock(return_value=json_response(filled_status()))


def mock_portfolio_reads(
    summary: str = "summary_zero",
    positions: tuple[str, str] = ("responses.json", "empty_list"),
) -> None:
    """The gateway's account read over captured fixtures (either body overridable)."""
    respx.get(f"{BASE}portfolio/DU1/summary").mock(
        return_value=response("responses.json", summary)
    )
    respx.post(f"{BASE}portfolio/DU1/positions/invalidate").mock(
        return_value=response("responses.json", "empty")
    )
    respx.get(f"{BASE}portfolio/DU1/positions/0").mock(
        return_value=response(*positions)
    )


def mock_no_working_orders() -> None:
    respx.get(OPEN_ORDERS).mock(return_value=response("responses.json", "empty_orders"))


def submit_ok() -> respx.Route:
    return respx.post(SUBMIT).mock(
        return_value=response("responses.json", "submit_accepted")
    )


def status_filled() -> respx.Route:
    return respx.get(STATUS).mock(return_value=response("responses.json", "filled"))


def mock_flip_positions() -> None:
    respx.get(POSITIONS).mock(
        side_effect=[
            response("positions.json", "long_aapl"),
            response("responses.json", "empty_list"),
        ]
    )


class FakeExposure:
    def __init__(self, net: float = 0.0) -> None:
        self._net = net

    def booked_net(self, lot: str) -> float:
        return self._net


async def _conid(_ticker: str, _venue: str | None = None) -> int:
    return CONID


async def _no_sleep(_seconds: float) -> None:
    """Never really sleep: the deadline is simulated through ``monotonic``."""


@dataclass(frozen=True)
class BrokerCase:
    """Per-test overrides over the captured-fixture broker wiring."""

    dry_run: bool = False
    allow_oth: bool = False
    timeout_s: float = 0.0
    monotonic: Callable[[], float] | None = None
    now: Callable[[], pd.Timestamp] | None = None
    log: Callable[[str], None] | None = None
    exposure: BookExposure | None = None
    params: ExecutionParams | None = None
    conid_lookup: ConidLookup | None = None
    exchange: str | None = None
    symbols: SeriesSymbols | None = None


DEFAULT_BROKER = BrokerCase()


def broker(case: BrokerCase = DEFAULT_BROKER) -> IbkrBroker:
    return IbkrBroker(
        IbkrBrokerConfig(
            client=IbkrClient(IbkrClientConfig(base_url=BASE, account=ACCOUNT)),
            scope=SCOPE,
            params=case.params if case.params is not None else FLAT_PARAMS,
            account=ACCOUNT,
            exposure=case.exposure if case.exposure is not None else FakeExposure(),
            dry_run=case.dry_run,
            allow_oth=case.allow_oth,
            conid_lookup=case.conid_lookup if case.conid_lookup is not None else _conid,
            exchange=case.exchange,
            symbols=case.symbols,
            poll_interval_s=0.0,
            timeout_s=case.timeout_s,
            sleep=_no_sleep,
            monotonic=(case.monotonic if case.monotonic is not None else lambda: 100.0),
            now=case.now if case.now is not None else (lambda: CYCLE_TS),
            log=case.log,
        )
    )


def open_intent(decision_ts: pd.Timestamp | None = None) -> OrderIntent:
    return OrderIntent(
        symbol="AAPL",
        action=ActionType.long,
        qty=1.0,
        ref_price=100.0,
        reason="open long (flat->long)",
        decision_ts=decision_ts,
        cash_bound=1000.0,
    )


def sized_open(symbol: str, qty: float, bound: float) -> OrderIntent:
    return OrderIntent(
        symbol=symbol,
        action=ActionType.long,
        qty=qty,
        ref_price=100.0,
        reason="open long (flat->long)",
        cash_bound=bound,
    )


def close_intent(
    *, qty: float = 1.0, price: float = 100.0, position_id: str = "555000111"
) -> OrderIntent:
    return OrderIntent(
        symbol="AAPL",
        action=ActionType.close,
        qty=qty,
        ref_price=price,
        reason="close lot",
        position_id=position_id,
    )


def long_lot(position_id: str = "555000111", qty: float = 1.0) -> PortfolioState:
    return PortfolioState(
        cash=1000.0,
        positions={
            "AAPL": (
                Position(
                    symbol="AAPL",
                    qty=qty,
                    entry_price=100.0,
                    entry_time=CYCLE_TS,
                    stop_loss=None,
                    take_profit=None,
                    last_price=100.0,
                    type=ActionType.long,
                    position_id=position_id,
                ),
            )
        },
        trades=(),
        equity_curve=(),
        initial_capital=1000.0,
    )


def filled_status(qty: str = "1", price: str = "100.5") -> dict[str, object]:
    return {
        "order_id": int(ORDER_ID),
        "symbol": "AAPL",
        "order_status": "Filled",
        "cum_fill": qty,
        "total_size": "1",
        "average_price": price,
    }


def failure(error: object) -> FeedError:
    assert isinstance(error, Err)
    return cast("FeedError", error.error)


def ok_result(result: Result[OrderResult, FeedError]) -> OrderResult:
    assert isinstance(result, Ok)
    return cast("OrderResult", result.value)


def cohort_ok(
    result: Result[tuple[OrderResult, ...], FeedError],
) -> tuple[OrderResult, ...]:
    assert isinstance(result, Ok)
    return cast("tuple[OrderResult, ...]", result.value)
