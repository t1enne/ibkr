import pytest

from src.bt.portfolio.pure import (
    ScaleRecord,
    SettlementOptions,
    _scale_opens,
    apply_fills,
    next_position_id,
)
from src.bt.portfolio.tests.support import FillSpec
from src.bt.portfolio.tests.support import fill as make_fill
from src.bt.portfolio.tests.support import ts as _ts
from src.bt.state import (
    ActionType,
    FillEvent,
    FixedCommission,
    PortfolioState,
    create_initial_portfolio,
)

#: Flat commission model the scale-reserve tests exercise.
_MODEL = FixedCommission(0.5)


def _portfolio(cash: float = 10_000.0) -> PortfolioState:
    return create_initial_portfolio(
        initial_capital=cash, start_timestamp=_ts("2024-01-01")
    )


def _open(symbol: str, qty: float, price: float) -> FillEvent:
    return make_fill(FillSpec(symbol=symbol, qty=qty, price=price))


def _close(pid: str, qty: float) -> FillEvent:
    return make_fill(
        FillSpec(
            action=ActionType.close,
            symbol="AAA",
            qty=qty,
            signal_qty=0.0,
            when="2024-01-03",
            pid=pid,
        )
    )


def test_empty_cohort_is_a_noop():
    portfolio = _portfolio()
    result, rejections, scales = apply_fills(portfolio, ())
    assert result == portfolio
    assert rejections == ()
    assert scales == ()


def test_single_open_is_bit_identical_to_apply_fill():
    from src.bt.portfolio.pure import apply_fill

    portfolio = _portfolio(cash=10_000.0)
    # Requests MORE than cash -> must still be rejected, exactly as before.
    fill = _open("AAPL", 200.0, 100.0)
    legacy = apply_fill(portfolio, fill)
    result, rejections, scales = apply_fills(portfolio, (fill,))
    assert result == legacy
    assert len(rejections) == 1
    assert rejections[0].symbol == "AAPL"
    assert scales == ()  # a lone open is never scaled


def test_two_opens_share_cash_and_both_fill():
    portfolio = _portfolio(cash=10_000.0)
    a = _open("AAA", 100.0, 100.0)  # requests 10_000
    b = _open("BBB", 100.0, 100.0)  # requests 10_000
    # Pin the flat 0.5 model so the scaling arithmetic stays independent of the
    # engine default commission schedule.
    result, rejections, scales = apply_fills(
        portfolio, (a, b), SettlementOptions(commission_model=_MODEL)
    )
    assert rejections == ()
    assert set(result.positions) == {"AAA", "BBB"}
    for lots in result.positions.values():
        assert lots[0].qty == pytest.approx(49.995, abs=1e-4)
    assert result.cash >= 0
    # The cohort WAS scaled — reported, not silent, and counted per member.
    assert len(scales) == 1
    (record,) = scales
    assert record.scale == pytest.approx(0.49995, abs=1e-6)
    assert record.members == ("AAA", "BBB")
    assert record.requested == pytest.approx(20_000.0)
    assert record.budget == pytest.approx(9_999.0)


def test_scale_cohorts_false_rejects_overflow_instead_of_scaling():
    portfolio = _portfolio(cash=10_000.0)
    a = _open("AAA", 100.0, 100.0)  # requests 10_000 -> fills full
    b = _open("BBB", 100.0, 100.0)  # no cash left -> rejected
    result, rejections, scales = apply_fills(
        portfolio, (a, b), SettlementOptions(scale_cohorts=False)
    )
    assert set(result.positions) == {"AAA"}
    assert result.positions["AAA"][0].qty == pytest.approx(100.0, abs=1e-4)
    assert tuple(r.symbol for r in rejections) == ("BBB",)
    assert scales == ()  # counterfactual never scales


def test_scale_cohorts_false_lone_open_unchanged():
    portfolio = _portfolio(cash=10_000.0)
    fill = _open("AAA", 50.0, 100.0)
    on, _, _ = apply_fills(portfolio, (fill,), SettlementOptions(scale_cohorts=True))
    off, _, _ = apply_fills(portfolio, (fill,), SettlementOptions(scale_cohorts=False))
    assert on == off


def test_cohort_order_does_not_change_the_book():
    portfolio = _portfolio(cash=10_000.0)
    fills = (
        _open("AAA", 100.0, 100.0),
        _open("BBB", 80.0, 100.0),
        _open("CCC", 120.0, 100.0),
    )
    forward, rej_f, sc_f = apply_fills(portfolio, fills)
    backward, rej_b, sc_b = apply_fills(portfolio, tuple(reversed(fills)))
    assert forward == backward
    assert rej_f == rej_b
    assert sc_f == sc_b  # members are sorted -> order-invariant record


def _invested(symbol: str, qty: float, price: float) -> PortfolioState:
    portfolio = _portfolio(cash=qty * price + 1.0)
    funded, _, _ = apply_fills(portfolio, (_open(symbol, qty, price),))
    assert symbol in funded.positions
    return funded


def test_close_frees_cash_before_open():
    funded = _invested("AAA", 100.0, 100.0)
    close = _close(funded.positions["AAA"][0].position_id, 100.0)
    later = _open("BBB", 90.0, 100.0)
    # Close listed AFTER the open, yet must settle FIRST and fund it.
    result, rejections, _ = apply_fills(funded, (later, close))
    assert rejections == ()
    assert "BBB" in result.positions
    assert "AAA" not in result.positions


def test_closes_and_rebalances_are_never_scaled():
    funded = _invested("AAA", 100.0, 100.0)
    assert funded.positions["AAA"][0].qty == 100.0

    close = _close(funded.positions["AAA"][0].position_id, 100.0)
    two_opens = (_open("BBB", 100.0, 100.0), _open("CCC", 100.0, 100.0))
    result, _, scales = apply_fills(funded, (close,) + two_opens)
    assert "AAA" not in result.positions  # close applied in full, unscaled
    assert len(result.trades) == 3
    # The close is NOT a member of the scaled cohort; only the two opens are.
    (record,) = scales
    assert record.members == ("BBB", "CCC")


# ---------------------------------------------------------------------------
# ScaleRecord: what ``_scale_opens`` reports (reporting-only, no math change)
# ---------------------------------------------------------------------------


def test_scale_record_members_are_reduced_fills_only():
    portfolio = _portfolio(cash=10_000.0)
    opens = (
        _open("AAA", 100.0, 100.0),
        _open("BBB", 100.0, 100.0),
        _open("CCC", 100.0, 100.0),
    )
    scaled, record = _scale_opens(portfolio, opens, _MODEL)
    assert record is not None
    assert isinstance(record, ScaleRecord)
    assert record.scale == pytest.approx(0.3332833333333333, abs=1e-6)
    assert record.members == ("AAA", "BBB", "CCC")
    assert all(new.signal.qty < old.signal.qty for new, old in zip(scaled, opens))


def test_lone_open_is_unscaled_and_unrecorded():
    portfolio = _portfolio(cash=1_000.0)
    opens = (_open("AAA", 100.0, 100.0),)  # requests 10_000 > cash
    scaled, record = _scale_opens(portfolio, opens, _MODEL)
    assert scaled == opens
    assert record is None


def test_exact_fit_is_scaled_for_commission_reserve():
    portfolio = _portfolio(cash=10_000.0)
    opens = (_open("AAA", 50.0, 100.0), _open("BBB", 50.0, 100.0))  # 5_000 each
    scaled, record = _scale_opens(portfolio, opens, _MODEL)
    assert record is not None
    assert record.scale == pytest.approx(0.9999, abs=1e-6)
    assert scaled[0].signal.qty == pytest.approx(49.995, abs=1e-4)
    assert scaled[1].signal.qty == pytest.approx(49.995, abs=1e-4)


# ---------------------------------------------------------------------------
# position_id collision: same symbol, same fill bar, multi-lot
# ---------------------------------------------------------------------------


def test_close_removes_exactly_one_same_bar_lot():
    portfolio = _portfolio(cash=100_000.0)
    funded, _, _ = apply_fills(
        portfolio, (_open("AAA", 1.0, 100.0), _open("AAA", 2.0, 100.0))
    )
    target, other = funded.positions["AAA"]
    close = _close(target.position_id, target.qty)
    result, _, _ = apply_fills(funded, (close,))
    remaining = result.positions["AAA"]
    assert len(remaining) == 1
    assert remaining[0].position_id == other.position_id
    assert remaining[0].position_id != target.position_id


def test_next_position_id_shape_and_uniqueness():
    ts = _ts("2024-01-02")
    assert next_position_id("SPY", ts, 0) == f"SPY_{ts.timestamp()}_0"
    assert next_position_id("SPY", ts, 0) == next_position_id("SPY", ts, 0)
    assert next_position_id("SPY", ts, 0) != next_position_id("SPY", ts, 1)


# ---------------------------------------------------------------------------
# The cash guard covers net-delta ADDS, not just opens (blocker B2)
# ---------------------------------------------------------------------------


def _add(symbol: str, qty: float, pid: str) -> FillEvent:
    return make_fill(
        FillSpec(
            action=ActionType.rebalance,
            symbol=symbol,
            qty=qty,
            when="2024-01-03",
            pid=pid,
        )
    )


def test_rebalance_add_that_does_not_fit_is_rejected_not_applied():
    funded, _, _ = apply_fills(_portfolio(cash=1_000.0), (_open("AAA", 10.0, 100.0),))
    pid = funded.positions["AAA"][0].position_id
    assert funded.cash == pytest.approx(0.0)
    result, rejections, _ = apply_fills(funded, (_add("AAA", 10.0, pid),))
    assert result.cash == funded.cash, "an unfundable add must not spend cash"
    assert result.cash >= 0.0
    assert result.positions["AAA"][0].qty == 10.0, "the add must not be applied"
    assert len(rejections) == 1
    assert rejections[0].symbol == "AAA"


def test_two_rebalance_adds_share_one_cash_pool():
    funded, _, _ = apply_fills(
        _portfolio(cash=2_100.0),
        (_open("AAA", 10.0, 100.0), _open("BBB", 10.0, 100.0)),
    )
    pid_a = funded.positions["AAA"][0].position_id
    pid_b = funded.positions["BBB"][0].position_id
    # 100 of cash left; each add asks for 75, so the second cannot be funded.
    assert funded.cash == pytest.approx(100.0)
    adds = (_add("AAA", 0.75, pid_a), _add("BBB", 0.75, pid_b))
    result, rejections, _ = apply_fills(funded, adds)
    assert result.cash >= 0.0, "the cohort must not lever the book"
    assert len(rejections) == 1, "one add fits, the second is refused"
    total = sum(p.qty for lots in result.positions.values() for p in lots)
    assert total == pytest.approx(20.75), "exactly one add landed"


def test_reduce_frees_cash_for_an_add_in_the_same_cohort():
    funded, _, _ = apply_fills(
        _portfolio(cash=2_100.0),
        (_open("AAA", 10.0, 100.0), _open("BBB", 10.0, 100.0)),
    )
    pid_a = funded.positions["AAA"][0].position_id
    pid_b = funded.positions["BBB"][0].position_id
    reduce_a = _add("AAA", -10.0, pid_a)  # sells the lot: +1,000 cash
    add_b = _add("BBB", 10.0, pid_b)  # needs 1,000
    result, rejections, _ = apply_fills(funded, (add_b, reduce_a))
    assert rejections == (), "the reduce's proceeds must fund the add"
    assert result.cash >= 0.0
    assert result.positions["BBB"][0].qty == pytest.approx(20.0)
