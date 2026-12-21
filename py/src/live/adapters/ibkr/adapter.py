"""TEMPORARY shim: ``LiveAdapter`` over today's ``IbkrPortfolioSource`` + ``IbkrBroker``.

**Replace this with a native ibkr adapter (next stage).** It exists only to put
the ibkr backend behind the ONE seam without rewriting its read/routing edges in
the same change, so the engine can be adapter-shaped while ibkr behaviour stays
byte-identical.

One consequence of the shim, accepted for now:

- The book travels as an explicit parameter into the broker's
  ``place``/``place_cohort`` (it consults it for a close's lot side); the
  broker holds no book state between calls.
- The wrapped broker instance is constructed PER CYCLE, not per adapter: the
  factory wires one broker the cycle uses and then closes. A native adapter owns
  its client lifetime explicitly.

``resync``/``place``/``close`` are pure delegations — no behaviour is added.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.bt.state import PortfolioState
from src.data.ibkr.client import IbkrClient
from src.live.adapters.ibkr.broker import IbkrBroker, IbkrBrokerConfig
from src.live.adapters.ibkr.mapping import series_symbols
from src.live.adapters.ibkr.portfolio_source import IbkrPortfolioSource
from src.live.book import BookOwnership
from src.live.capabilities import capabilities_of
from src.live.pure import OrderResult
from src.live.result import Result
from src.live.types import (
    AdapterBuildRequest,
    FeedError,
    OrderIntent,
    PortfolioSnapshot,
    exec_params_of,
)


@dataclass(frozen=True)
class IbkrAdapter:
    """Shim ``LiveAdapter``: delegate to the wrapped source + broker, add nothing."""

    scope: str
    source: IbkrPortfolioSource
    broker: IbkrBroker

    @property
    def ownership(self) -> BookOwnership:
        """IBKR's scope book is our fill fold (``BookOwnership.kind='fold'``)."""
        return capabilities_of("ibkr").book_ownership

    async def read_book(self) -> Result[PortfolioSnapshot, FeedError]:
        return await self.source.fetch()

    async def resync(self) -> Result[tuple[OrderResult, ...], FeedError]:
        return await self.broker.resync()

    async def attest_protection(
        self, book: PortfolioState
    ) -> Result[tuple[OrderResult, ...], FeedError]:
        return await self.broker.attest_protection(book)

    async def place(
        self, book: PortfolioState, intent: OrderIntent
    ) -> Result[OrderResult, FeedError]:
        return await self.broker.place(intent, book)

    async def place_cohort(
        self, book: PortfolioState, intents: tuple[OrderIntent, ...]
    ) -> Result[tuple[OrderResult, ...], FeedError]:
        return await self.broker.place_cohort(intents, book)

    async def cancel_order(self, order_id: str) -> Result[None, FeedError]:
        return await self.broker.cancel_order(order_id)

    async def close(self) -> Result[None, FeedError]:
        return await self.broker.close()


def build_ibkr_adapter(
    request: AdapterBuildRequest,
    client: IbkrClient | None,
) -> IbkrAdapter:
    """Wire the ibkr read + routing edges for one cycle (see ``resolve_adapter``).

    ``client`` is required for ibkr: the factory cannot reach the gateway without
    it, and a missing client is a wiring bug rather than a runtime condition.
    ``request.dry_run`` reaches BOTH wrapped edges, so neither can place even if
    the caller's guard were dropped. ``request.allow_oth`` when true, the broker
    may auto-confirm orders placed outside trading hours.

    The config's ``exchange`` and symbols reach BOTH edges as the same pair: the
    broker translates a series key to the bare broker symbol on the way out, the
    source translates it back on the way in, so a non-US lot is booked under the
    key the strategy names. ``series_symbols`` refuses a universe whose keys share
    one broker symbol — a wiring error, not a runtime condition.
    """
    if client is None:
        raise ValueError("the ibkr adapter requires a gateway client")
    cfg = request.cfg
    symbols = series_symbols(cfg.symbols)
    return IbkrAdapter(
        scope=request.scope,
        source=IbkrPortfolioSource(
            client,
            scope=request.scope,
            ledger=request.ledger,
            initial_capital=cfg.initial_capital,
            dry_run=request.dry_run,
            symbols=symbols,
        ),
        broker=IbkrBroker(
            IbkrBrokerConfig(
                client=client,
                scope=request.scope,
                params=exec_params_of(cfg),
                exposure=request.ledger,
                dry_run=request.dry_run,
                log=request.log,
                allow_oth=request.allow_oth,
                exchange=cfg.exchange,
                symbols=symbols,
            )
        ),
    )


__all__ = ["IbkrAdapter", "build_ibkr_adapter"]
