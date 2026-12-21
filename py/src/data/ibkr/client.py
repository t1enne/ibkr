"""The ONE HTTP seam to the IBKR Client Portal Gateway.

Everything that talks to ``https://localhost:5000/v1/api/`` goes through an
:class:`IbkrClient`: one base url, one ``verify=False`` policy (the gateway ships
a self-signed cert), one place that turns a transport/HTTP failure into a typed
:class:`IbkrError`. Before this module, ``shared.py`` held a module-level
``httpx.AsyncClient`` and ``candles.py`` held a second module-level
``ib_rest_api_client.Client`` — two clients, two policies. They now both come
from here.

Failure is a value at the *port* boundary (``Result[.., FeedError]``); at this
module's boundary a failed call raises :class:`IbkrError` so a caller cannot
forget to check. The mapping is exactly::

    401                    -> kind="auth"
    429, 503               -> kind="rate_limit"
    timeout, connect error -> kind="transport"
    any other status       -> kind="transport"

Base url / account come from the repo's env conventions (``IBKR_GATEWAY_URL``,
``IBKR_ACCOUNT``) with the gateway's documented defaults.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

import httpx
from ib_rest_api_client import Client as _RestClient

#: The gateway's documented local endpoint (see docker-compose.yml / .env.example).
DEFAULT_BASE_URL = "https://localhost:5000/v1/api/"
DEFAULT_TIMEOUT_S = 10.0

#: Read timeout for the CANDLE HISTORY endpoint. A history call is not a read of
#: small JSON: the gateway walks its own store, and a multi-year hourly window
#: (the ``period=365d`` chunk a backfill issues) takes far longer than a secdef
#: lookup. Under the short default those calls die as ``ReadTimeout`` — an empty
#: message that looks like a throttle but is only a too-eager timeout.
DEFAULT_HISTORY_TIMEOUT_S = 30.0

#: Failure kinds this seam distinguishes. Kept deliberately small — the live
#: ``FeedError`` vocabulary is mapped from these at the port boundary.
ErrorKind = Literal["auth", "rate_limit", "transport"]

#: HTTP statuses that mean "slow down", not "you are broken".
_RATE_LIMIT_STATUSES = frozenset({429, 503})

#: Positions-per-page the gateway serves; a shorter page ends the walk.
_POSITIONS_PAGE_SIZE = 30

#: Hosts for which the self-signed-cert ``verify=False`` policy is legitimate.
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def is_authenticated(body: object) -> bool:
    """True only when a session body reports an authenticated session.

    Accepts BOTH shapes the gateway serves:

    - flat ``{"authenticated": true}`` — ``/iserver/auth/status`` in this build;
    - nested ``{"iserver": {"authStatus": {"authenticated": true}}}`` — ``/tickle``.

    Strict ``is True`` is deliberate: a string ``"false"`` (or ``"true"``) must
    NOT read as authenticated, so a truthiness check is wrong here.
    """
    if not isinstance(body, Mapping):
        return False
    if body.get("authenticated") is True:
        return True
    iserver = body.get("iserver")
    if isinstance(iserver, Mapping):
        status = iserver.get("authStatus")
        if isinstance(status, Mapping):
            return status.get("authenticated") is True
    return False


class IbkrError(Exception):
    """A typed gateway failure: ``kind`` says what went wrong, ``message`` why."""

    def __init__(self, kind: ErrorKind, message: str, endpoint: str = "") -> None:
        super().__init__(message)
        self.kind = kind
        self.endpoint = endpoint


@dataclass(frozen=True)
class IbkrClientConfig:
    """Connection knobs for :class:`IbkrClient` (env fallbacks apply to ``None``)."""

    base_url: str | None = None
    account: str | None = None
    timeout: float = DEFAULT_TIMEOUT_S
    history_timeout: float = DEFAULT_HISTORY_TIMEOUT_S
    verify: bool = False


def _default_base_url() -> str:
    """The configured gateway url (``IBKR_GATEWAY_URL``), else the local default."""
    return os.environ.get("IBKR_GATEWAY_URL", DEFAULT_BASE_URL)


def _default_account() -> str | None:
    """The configured account id (``IBKR_ACCOUNT``), else ``None`` (gateway picks)."""
    value = os.environ.get("IBKR_ACCOUNT")
    return value or None


class IbkrClient:
    """Async read client for the gateway. Owns the httpx + generated REST clients.

    ``http`` is the raw ``httpx.AsyncClient`` (used by the prose endpoints below);
    ``rest`` is the generated ``ib_rest_api_client.Client`` the secdef lookups
    drive; ``history_rest`` is the same client with the long history read
    timeout, for candle history only. All three share ONE base url / verify
    policy, so a change here moves them all.
    """

    def __init__(self, config: IbkrClientConfig = IbkrClientConfig()) -> None:
        self.base_url = config.base_url or _default_base_url()
        # ``verify=False`` exists ONLY because the local gateway ships a self-signed
        # cert. Make that a code fact, not a silent default: a non-localhost url
        # must not be talked to with TLS verification off.
        if not config.verify:
            host = httpx.URL(self.base_url).host
            assert host in _LOCAL_HOSTS, (
                f"verify=False is localhost-only; refusing {host!r} "
                f"(set verify=True for a remote gateway)"
            )
        self.account = (
            config.account if config.account is not None else _default_account()
        )
        self._verify = config.verify
        self._timeout = config.timeout
        self._http = httpx.AsyncClient(
            base_url=self.base_url, timeout=config.timeout, verify=config.verify
        )
        # The generated client carries its OWN httpx pool, so it needs its own
        # timeout: without one, a saturated gateway (many concurrent history
        # calls) accepts the connection and never answers, and every `rest` call
        # — secdef search, candle history — waits forever instead of failing as a
        # typed `transport` error.
        self._rest = _RestClient(
            base_url=self.base_url,
            verify_ssl=config.verify,
            timeout=httpx.Timeout(config.timeout),
        )
        # Candle history gets its OWN pool with a long read timeout: one history
        # chunk walks years of bars. A separate client keeps the fast fail-closed
        # timeout on secdef lookup while letting a slow backfill finish.
        self._history_timeout = config.history_timeout
        self._history_rest = _RestClient(
            base_url=self.base_url,
            verify_ssl=config.verify,
            timeout=httpx.Timeout(config.history_timeout),
        )

    @property
    def http(self) -> httpx.AsyncClient:
        """The shared httpx client (already base-url + TLS configured)."""
        return self._http

    @property
    def rest(self) -> _RestClient:
        """The generated REST client, on the SAME url/verify/TIMEOUT policy."""
        return self._rest

    @property
    def history_rest(self) -> _RestClient:
        """Generated REST client with the long read timeout, for candle history."""
        return self._history_rest

    @property
    def history_timeout_s(self) -> float:
        """The read timeout the candle-history client was built with."""
        return self._history_timeout

    @property
    def timeout_s(self) -> float:
        """The per-request timeout both clients were built with."""
        return self._timeout

    async def aclose(self) -> None:
        """Close the underlying pool. The generated client holds no socket."""
        await self._http.aclose()

    # -- transport ---------------------------------------------------------

    async def get(self, endpoint: str) -> Any:
        """Public GET: parsed JSON or :class:`IbkrError` (one error policy)."""
        return await self._get(endpoint)

    async def post(self, endpoint: str, json: object | None = None) -> Any:
        """Public POST: parsed JSON or :class:`IbkrError` (one error policy)."""
        return await self._post(endpoint, json)

    async def confirm(self, reply_id: str) -> Any:
        """Confirm an o354-style reply: ``POST /iserver/reply/{reply_id}``.

        The wire contract (spec §0): a stop submission returns a challenge array
        carrying ``id``/``messageIds``; the order does not rest until this call
        confirms it with ``{"confirmed": true}``. Same error mapping as every
        other request.
        """
        return await self._post(f"iserver/reply/{reply_id}", json={"confirmed": True})

    async def cancel_order(self, account: str, order_id: str) -> Any:
        """Cancel a resting order: ``DELETE /iserver/account/{account}/order/{order_id}``.

        Same error mapping as ``get``/``post``; the confirming evidence is a
        follow-up working-orders read showing the ``order_id`` absent (never this
        call's reply alone).
        """
        return await self._delete(f"iserver/account/{account}/order/{order_id}")

    async def _get(self, endpoint: str) -> Any:
        """GET *endpoint* and return the parsed JSON, raising :class:`IbkrError`.

        The single place a transport/HTTP failure becomes typed. A 2xx with a
        non-JSON body is also a transport failure (the gateway answered
        something we cannot read).
        """
        try:
            response = await self._http.get(endpoint)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise IbkrError("transport", f"{endpoint}: {exc}", endpoint) from exc
        return self._check(response, endpoint)

    async def _post(self, endpoint: str, json: object | None = None) -> Any:
        """POST *endpoint* (reply-confirmation style); same error mapping as GET."""
        try:
            response = await self._http.post(endpoint, json=json)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise IbkrError("transport", f"{endpoint}: {exc}", endpoint) from exc
        return self._check(response, endpoint)

    async def _delete(self, endpoint: str) -> Any:
        """DELETE *endpoint* (order cancellation); same error mapping as GET/POST."""
        try:
            response = await self._http.delete(endpoint)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise IbkrError("transport", f"{endpoint}: {exc}", endpoint) from exc
        return self._check(response, endpoint)

    @staticmethod
    def _check(response: httpx.Response, endpoint: str) -> Any:
        """The ONE status/JSON mapping shared by GET/POST/DELETE.

        A 2xx with a non-JSON body is also a transport failure (the gateway
        answered something we cannot read).
        """
        if response.status_code == 401:
            raise IbkrError("auth", f"{endpoint}: 401 unauthenticated", endpoint)
        if response.status_code in _RATE_LIMIT_STATUSES:
            raise IbkrError(
                "rate_limit", f"{endpoint}: {response.status_code}", endpoint
            )
        if response.status_code >= 400:
            raise IbkrError(
                "transport", f"{endpoint}: {response.status_code}", endpoint
            )
        try:
            return response.json()
        except ValueError as exc:
            raise IbkrError(
                "transport", f"{endpoint}: unparseable body", endpoint
            ) from exc

    # -- read endpoints this phase needs ----------------------------------

    async def auth_status(self) -> dict[str, Any]:
        """``/iserver/auth/status`` — connected/authenticated/competing flags.

        GET in this build (spec says POST-only; the fronting server answers a
        POST with 411, so the spec is unenforced). The body is the flat
        ``{"authenticated": ...}`` shape :func:`is_authenticated` reads.
        """
        return cast("dict[str, Any]", await self._get("iserver/auth/status"))

    async def tickle(self) -> dict[str, Any]:
        """``/tickle`` — keepalive; also the canonical session probe.

        This build serves it over GET (a POST returns 411 from the fronting
        server even though ``openapi.spec.json`` declares the endpoint
        POST-only — that declaration is NOT enforced here). GET both keeps the
        session alive and returns the session/``iserver.authStatus`` shape.
        """
        return cast("dict[str, Any]", await self._get("tickle"))

    async def accounts(self) -> list[dict[str, Any] | str]:
        """``/iserver/accounts`` — the accounts this session may read.

        The gateway returns bare account-id strings (some builds wrap them in a
        dict), so the element type is the union rather than a guess.
        """
        body = await self._get("iserver/accounts")
        return cast("list[dict[str, Any] | str]", _as_list(body, "accounts"))

    async def resolve_account(self) -> str:
        """The configured account, else the session's first; a typed failure if none.

        Cached on the instance so a second call is free. Never invents an id: an
        empty account list is an ``auth`` failure, not a guess.
        """
        if self.account:
            return self.account
        for entry in await self.accounts():
            # The gateway returns account ids as bare strings; some builds wrap
            # them in a dict. Accept both, prefer the explicit key.
            if isinstance(entry, str):
                acct = entry
            else:
                acct = entry.get("accountId") or entry.get("account")
            if isinstance(acct, str) and acct:
                self.account = acct
                return acct
        raise IbkrError("auth", "no account available from the gateway", "accounts")

    async def portfolio_summary(self, account: str | None = None) -> dict[str, Any]:
        """``/portfolio/{acct}/summary`` — cash and net liquidation for the book."""
        account = await self._account_for(account)
        return cast("dict[str, Any]", await self._get(f"portfolio/{account}/summary"))

    async def positions(
        self, account: str | None = None, page: int = 0
    ) -> list[dict[str, Any]]:
        """``/portfolio/{acct}/positions/{page}`` — one page of net positions."""
        account = await self._account_for(account)
        body = await self._get(f"portfolio/{account}/positions/{page}")
        return cast("list[dict[str, Any]]", _as_list(body, "positions"))

    async def positions_all(self, account: str | None = None) -> list[dict[str, Any]]:
        """Every page of net positions: walk until a SHORT page ends the book.

        Reading page 0 only silently truncates a book of more than one page, so
        paginate until a page carries fewer than the expected page size (IBKR
        pages ~30 rows). A hard page cap guards against a gateway that never
        returns a short page.
        """
        account = await self._account_for(account)
        out: list[dict[str, Any]] = []
        for page in range(1000):
            rows = await self.positions(account, page)
            out.extend(rows)
            if len(rows) < _POSITIONS_PAGE_SIZE:
                break
        return out

    async def positions_invalidate(self, account: str | None = None) -> None:
        """``/portfolio/{acct}/positions/invalidate`` — discard the cached book.

        The positions endpoint serves a SNAPSHOT the gateway regenerates on its own
        cadence, so ``mktPrice`` sits frozen while the market moves. This asks IB to
        drop it, so the next ``positions`` read is freshly obtained. It discards a
        cache only — no order and no account state is touched.
        """
        account = await self._account_for(account)
        await self._post(f"portfolio/{account}/positions/invalidate")

    async def trades(self) -> list[dict[str, Any]]:
        """``/iserver/account/trades`` — per-execution trade history (7d window)."""
        body = await self._get("iserver/account/trades")
        return cast("list[dict[str, Any]]", _as_list(body, "trades"))

    async def open_orders(self) -> list[dict[str, Any]]:
        """``/iserver/account/orders`` — the account's currently working orders.

        Read before re-sending after an ambiguous submit so a working order is
        seen rather than duplicated (plan §6 phase 3.5 placement hygiene).
        """
        body = await self._get("iserver/account/orders")
        return cast("list[dict[str, Any]]", _as_list(body, "orders"))

    # -- helpers -----------------------------------------------------------

    async def _account_for(self, account: str | None) -> str:
        """The explicit account, the configured one, else the session's own.

        An unset ``IBKR_ACCOUNT`` is NOT an error: the gateway already knows
        which book the authenticated session serves, so fall back to
        :meth:`resolve_account` and read what it names. Only a session that
        serves no account at all is a typed ``auth`` failure.
        """
        resolved = account or self.account
        if resolved:
            return resolved
        return await self.resolve_account()


def _as_list(body: object, field: str) -> list[object]:
    """Coerce an endpoint body to a list, or raise on an unreadable shape.

    Accepts the two shapes the gateway serves — a bare list, or ``{field: [...]}``
    under a wrapper. Anything else (a shape drift, an ``error`` body, a string)
    raises :class:`IbkrError` rather than returning ``[]``: an empty list reads as
    "no trades", which would silently drop the fills that gate duplicate opens.
    """
    if isinstance(body, list):
        return list(body)
    if isinstance(body, dict):
        inner = cast("dict[str, object]", body).get(field)
        if isinstance(inner, list):
            return list(inner)
    raise IbkrError(
        "transport",
        f"unexpected {field} body shape (want a list or {{{field!r}: [...]}}): "
        f"{body!r}",
        field,
    )


_default: IbkrClient | None = None


def default_client() -> IbkrClient:
    """The process-wide client ``shared.py``/``candles.py`` route through."""
    global _default
    if _default is None:
        _default = IbkrClient()
    return _default
