"""Per-scope book reconciliation: open/add/reduce/close/reopen/flip — all pure."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pandas as pd

from src.exec.refs import scope_tag
from src.exec.types import OrderSide
from src.live.adapters.ibkr.trades import Execution, StrategyBook, is_ours, reconcile
from src.live.identity import ref_is_ours

SCOPE = "momentum"


def _ref(scope: str, seq: int = 0) -> str:
    """A 2-part live ref minted by *scope*: ``scope_tag-<hex>`` (no attempt tail)."""
    return f"{scope_tag(scope)}-{seq:02x}"


@dataclass(frozen=True)
class _ExecCase:
    """One synthetic execution row's facts (defaults: AAPL/USD/one bar)."""

    order_id: str
    side: OrderSide
    qty: float
    price: float
    ref: str = _ref(SCOPE)
    ts: str = "2024-01-02T09:30:00Z"
    commission: float = 1.0
    symbol: str = "AAPL"
    conid: int = 265598
    execution_id: str | None = None


def _exec(case: _ExecCase) -> Execution:
    return Execution(
        execution_id=case.execution_id or f"exec-{case.order_id}-{case.ts}",
        order_id=case.order_id,
        order_ref=case.ref,
        conid=case.conid,
        symbol=case.symbol,
        side=case.side,
        qty=case.qty,
        price=case.price,
        commission=case.commission,
        ts=cast("pd.Timestamp", pd.Timestamp(case.ts)),
    )


def test_is_ours_attributes_both_live_ref_shapes() -> None:
    # cOID = {scope_tag}-{key_token}-{bar_token} (or the legacy one-token shape).
    # is_ours delegates to identity.ref_is_ours, so both live shapes are ours.
    legacy = f"{scope_tag(SCOPE)}-ffb76999"
    bar_scoped = f"{scope_tag(SCOPE)}-ffb76999-kf2a"
    assert is_ours(SCOPE, _exec(_ExecCase("o", OrderSide.BUY, 1, 1, ref=legacy)))
    assert is_ours(SCOPE, _exec(_ExecCase("o", OrderSide.BUY, 1, 1, ref=bar_scoped)))
    # A sibling scope with the same slug but a different hash owns a different ref.
    other = f"{scope_tag('momentum-v2')}-1a2b3c4d"
    assert is_ours("momentum-v2", _exec(_ExecCase("o", OrderSide.BUY, 1, 1, ref=other)))
    assert not is_ours(
        "momentum", _exec(_ExecCase("o", OrderSide.BUY, 1, 1, ref=other))
    )
    # A 3+ token tail is not a live ref shape.
    too_long = _exec(
        _ExecCase("o", OrderSide.BUY, 1, 1, ref=f"{scope_tag(SCOPE)}-ffb76999-00-00")
    )
    assert not is_ours(SCOPE, too_long)


def test_round_trip_leaves_one_closed_row_not_two_lots() -> None:
    executions = (
        _exec(_ExecCase("o1", OrderSide.BUY, 10, 100, ts="2024-01-02T09:30:00Z")),
        _exec(_ExecCase("o2", OrderSide.SELL, 10, 110, ts="2024-01-02T15:00:00Z")),
    )
    book, _ = reconcile(SCOPE, executions, StrategyBook())
    assert len(book.rows) == 1
    (row,) = book.rows
    assert row.qty == 0
    assert not row.is_open
    assert row.closed_at == pd.Timestamp("2024-01-02T15:00:00Z")
    assert row.entry_price == 100


def test_flip_is_reported_and_resets_the_interval() -> None:
    executions = (
        _exec(_ExecCase("o1", OrderSide.BUY, 10, 100, ts="2024-01-02T09:30:00Z")),
        _exec(_ExecCase("o2", OrderSide.SELL, 15, 110, ts="2024-01-02T10:00:00Z")),
    )
    book, warnings = reconcile(SCOPE, executions, StrategyBook())
    (row,) = book.rows
    assert row.side == "short" and row.qty == 5 and row.entry_price == 110
    assert any("flip" in w for w in warnings)


def test_empty_scope_is_rejected() -> None:
    import pytest

    with pytest.raises(ValueError, match="scope"):
        reconcile("", (), StrategyBook())


def test_a_captured_pre_upgrade_order_ref_is_not_ours() -> None:
    """A ref from the OLD (pre-identity-layer) scheme is never considered ours.

    The captured trade carries ``511350df-7f3f2b38-20261005T1749-000`` — a shape
    the current identity layer cannot mint, so neither the trades attribution nor
    the identity helpers may claim it.
    """
    raw = json.loads(
        (Path(__file__).parent / "fixtures" / "gateway_trades.json").read_text()
    )
    ref = raw["trades"][0]["order_ref"]
    assert ref == "511350df-7f3f2b38-20261005T1749-000"  # the captured value
    assert not ref_is_ours(SCOPE, ref)
    assert not is_ours(SCOPE, _exec(_ExecCase("o", OrderSide.BUY, 1, 1, ref=ref)))
