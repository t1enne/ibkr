"""Gateway bring-up + candle sync — the logic ``sync_market_data.py`` now shims.

Moved out of the repo-root script so the gateway lifecycle lives beside the rest
of the IBKR code (plan §5). The root ``sync_market_data.py`` still owns the cron
contract (same env vars, same exit codes, same log shape) but holds no logic: it
delegates here.

Flow, unchanged: probe the session; if the container is down bring it up and wait
for it to answer; if the session is unauthenticated run the Playwright login; then
download 1h candles for every ticker in the local DB.

The bring-up is ``ensure_gateway_session``, which raises a typed
``GatewayStartError`` rather than exiting; only the cron shim
(``ensure_gateway_async``) turns that into ``sys.exit``. ``ibkr gw start``
awaits the same function in-process on its first cycle (and then supervises
the session — see ``src/gw/supervise.py``), so the gateway lifecycle needs no
sibling script.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from datetime import UTC, date, datetime, timedelta, tzinfo
from pathlib import Path
from typing import Literal

from src.data.ibkr.client import IbkrClient, IbkrError, is_authenticated
from src.data.ibkr.login import TradingMode, login_from_env
from src.data.venue import venue_for_key
from src.data.xcal import get_xcal
from src.db.connection import get_connection

# ── Config ────────────────────────────────────────────────────────────────
PY_DIR = Path(__file__).resolve().parents[3]  # .../py
ROOT = PY_DIR.parent  # repo root
ENV_PATH = PY_DIR / ".env"
#: Compose file for the gateway stack (podman-compose's default filename,
#: kept so existing tooling and docs pointing at it stay valid).
COMPOSE_FILE = ROOT / "docker-compose.yml"
GATEWAY_TIMEOUT = 180  # seconds to wait for the healthcheck after up -d
DL_DAYS = 30
DL_BAR = "1h"


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", file=sys.stderr)


def run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    log("=> " + " ".join(cmd))
    return subprocess.run(cmd, check=True, text=True)


async def tickle_auth(client: IbkrClient) -> bool:
    """True if the gateway is up AND reports an authenticated session.

    ``is_authenticated`` accepts both gateway shapes (the flat ``authenticated``
    of /iserver/auth/status and the nested ``iserver.authStatus.authenticated``
    of /tickle) and requires a strict JSON ``true``.
    """
    try:
        body = await client.tickle()
    except IbkrError:
        return False
    return is_authenticated(body)


async def gw_responding(client: IbkrClient) -> bool:
    """True if the endpoint answers at all (unauthenticated gateway returns 401)."""
    try:
        await client.tickle()
        return True
    except IbkrError as exc:
        return exc.kind == "auth"  # 401 = server up, just unauthenticated


#: What the bring-up had to do. ``ready``: nothing. ``started``: the container
#: came up. ``logged-in``: the Playwright login ran.
GatewayAction = Literal["ready", "started", "logged-in"]


class GatewayStartError(RuntimeError):
    """The gateway could not be made reachable/authenticated.

    Typed rather than raised as ``SystemExit`` so a CLI caller owns the exit code:
    the cron shim converts it to ``sys.exit``, ``ibkr gw start`` to a
    ``ClickException``. Nothing here touches the account, the ledger or an order.
    """


def _compose_cmd(*subcommand: str) -> list[str]:
    """``podman compose`` argv for the gateway stack.

    ``podman compose`` delegates to podman-compose, which has no
    ``--project-directory``/``--ansi never`` (the docker spellings): the
    compose file is named with an absolute ``-f`` instead (podman-compose
    resolves a relative ``-f`` against the wrong directory), and ``--no-ansi``
    is its spelling of never-ansi.
    """
    return [
        "podman",
        "compose",
        "--no-ansi",
        "-f",
        str(COMPOSE_FILE),
        *subcommand,
    ]


def _container_healthy() -> bool:
    """True when ``podman ps`` reports the compose gateway container healthy."""
    ps = subprocess.run(
        [
            "podman",
            "ps",
            "--filter",
            "name=^gateway$",
            "--format",
            "{{.Names}} {{.Status}}",
        ],
        capture_output=True,
        check=False,
        text=True,
    ).stdout.strip()
    return "healthy" in ps


def _compose_up() -> None:
    """Start the compose stack detached (the one place `-d` is spelled)."""
    run(_compose_cmd("up", "-d"))


def compose_restart() -> None:
    """Bounce the gateway container (the daily IBKR session reset).

    ``podman compose restart`` re-launches the running container in place; the
    caller (``ibkr gw start``) re-runs ``ensure_gateway_session`` afterwards to
    wait for it and re-log the session in.
    """
    run(_compose_cmd("restart"))


def compose_down() -> None:
    """Tear the gateway stack down (``ibkr gw stop``)."""
    run(_compose_cmd("down"))


async def ensure_gateway_session(
    mode: TradingMode | None = None,
    *,
    timeout: int = GATEWAY_TIMEOUT,
    env_path: Path | str = ENV_PATH,
) -> GatewayAction:
    """Bring the gateway up and log the session in when it is unauthenticated.

    An already-healthy + authenticated gateway is left alone. Otherwise the
    container is started (when ``podman ps`` does not call it healthy) and polled
    until it answers, and the Playwright login runs when ``/tickle`` still reports
    an unauthenticated session. ``mode`` is the session the login should open — a
    live caller passes its config's ``mode`` so a ``paper`` config never opens the
    LIVE session; ``None`` falls back to the environment's ``TRADING_MODE``.

    Raises ``GatewayStartError`` instead of ``sys.exit``: the caller owns the exit
    code. Account-side state is never touched.
    """
    client = IbkrClient()
    try:
        try:
            healthy = _container_healthy()
        except OSError as exc:  # no podman binary on the host
            raise GatewayStartError(f"podman unavailable: {exc}") from exc
        if healthy and await tickle_auth(client):
            log("Gateway healthy + authenticated — nothing to start/login.")
            return "ready"

        if not healthy:
            log("Gateway not healthy — podman compose up -d.")
            try:
                _compose_up()
            except (subprocess.CalledProcessError, OSError) as exc:
                raise GatewayStartError(f"podman compose up failed: {exc}") from exc

        # Wait for the server to answer. ``asyncio.sleep`` (not ``time.sleep``) so
        # the coroutine yields instead of blocking the loop it runs on.
        waited = 0
        while waited < timeout and not await gw_responding(client):
            await asyncio.sleep(2)
            waited += 2
        if not await gw_responding(client):
            raise GatewayStartError(
                f"Gateway did not become reachable within {timeout}s."
            )

        if await tickle_auth(client):
            log("Gateway authenticated after start — skipping login.")
            return "started"

        log("No authenticated session — running the Playwright login.")
        # ``login_from_env`` is a coroutine: AWAIT it. Calling ``asyncio.run`` here
        # would nest event loops inside this running loop and raise RuntimeError.
        await login_from_env(mode=mode, env_path=env_path)
        await asyncio.sleep(5)
        if not await tickle_auth(client):
            await asyncio.sleep(5)
            raise GatewayStartError(
                "Login ran but /tickle still reports unauthenticated."
            )
        log("Session authenticated after login.")
        return "logged-in"
    finally:
        await client.aclose()


def ensure_gateway() -> None:
    """Synchronous entry point: run the (async) gateway bring-up to completion."""
    asyncio.run(ensure_gateway_async())


async def ensure_gateway_async() -> None:
    """Cron shim: the bring-up, with a failure as a non-zero process exit.

    ``sync_market_data.py``'s contract is a non-zero exit on a failed
    gateway/login, so the typed ``GatewayStartError`` is converted HERE and
    nowhere else.
    """
    try:
        await ensure_gateway_session()
    except GatewayStartError as exc:
        sys.exit(str(exc))


def symbols_from_strats(pass_dir: Path = PY_DIR / "strats" / "pass") -> list[str]:
    """Union of the ``symbols`` lists of every strat config in *pass_dir*.

    A config with no ``symbols`` key (or an empty one) is skipped with a logged
    warning; malformed JSON is left to raise — a broken config must be visible,
    never silently dropped. Only ``symbols`` is read: every strat's
    ``benchmark_symbols`` already sits inside it.
    """
    symbols: set[str] = set()
    for path in sorted(pass_dir.glob("*.json")):
        data = json.loads(path.read_text())
        raw = data.get("symbols") if isinstance(data, dict) else None
        if not raw:
            log(f"WARNING: {path.name} has no symbols — skipped.")
            continue
        symbols.update(raw)
    if not symbols:
        sys.exit(f"No symbols found in strat configs under {pass_dir}.")
    return sorted(symbols)


#: How many calendar days back the session-end walk looks before falling back.
#: 15 covers any real exchange closure without an unbounded loop.
_MAX_SESSION_WALK = 15
#: In the weekday-only fallback, a session is assumed open from 09:00 local.
_FALLBACK_OPEN_HOUR = 9


def session_end_for_market(market: str | None, now: datetime | None = None) -> date:
    """Most recent date that has actually traded on *market*'s exchange.

    ``now`` defaults to the current UTC instant and is treated as tz-aware UTC
    (a naive value is assumed UTC). Today only counts once that market's own
    session open has passed, so a pre-open run returns the previous session and
    a weekend/holiday rolls back to the last session before it. ``market=None``
    means the default (US) calendar. If the calendar raises (date outside its
    range, e.g. beyond 2027), a weekday-only fallback runs: today counts only
    after 09:00 in the market's local timezone (UTC if the calendar failed to
    load). No logging in the fallback.
    """
    now_utc = _as_utc(now)
    local_tz: tzinfo = UTC
    try:
        cal = get_xcal(market)
        local_tz = cal.tz
        today_local = now_utc.astimezone(cal.tz).date()
        for offset in range(_MAX_SESSION_WALK):
            d = today_local - timedelta(days=offset)
            if not cal.is_session(d):
                continue
            # Today's session only counts once the exchange has opened; a
            # pre-open run keeps walking back to the previous session.
            if now_utc >= cal.session_open(d):
                return d
        raise LookupError(f"no open session within {_MAX_SESSION_WALK} days")
    except Exception:  # noqa: BLE001  # calendar out of range / load failure
        return _weekday_session_end(now_utc, local_tz)


def _as_utc(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(UTC)
    if now.tzinfo is None:
        return now.replace(tzinfo=UTC)
    return now.astimezone(UTC)


def _weekday_session_end(now_utc: datetime, tz: tzinfo) -> date:
    """Fallback: latest weekday, counting today only once local hour >= 09:00."""
    local = now_utc.astimezone(tz)
    today = local.date()
    if today.weekday() < 5 and local.hour >= _FALLBACK_OPEN_HOUR:
        return today
    for offset in range(1, _MAX_SESSION_WALK):
        d = today - timedelta(days=offset)
        if d.weekday() < 5:
            return d
    raise AssertionError("7 consecutive days always contain a weekday")


def _symbol_markets() -> dict[str, str]:
    """``ticker -> market`` from the ``symbol`` table (one query)."""
    con = get_connection()
    try:
        rows = con.execute("SELECT ticker, market FROM symbol").fetchall()
    finally:
        con.close()
    return {r[0]: r[1] for r in rows}


def download(symbols: list[str], from_d: date, to_d: date) -> None:
    today = to_d.isoformat()
    frm = from_d.isoformat()
    log(f"Downloading {len(symbols)} symbols {frm}..{today} ({DL_BAR}).")
    run(
        [
            "uv",
            "--directory",
            str(PY_DIR),
            "run",
            "ibkr",
            "data",
            "dl",
            *symbols,
            "--from",
            frm,
            "--to",
            today,
            "--bar",
            DL_BAR,
        ]
    )


def main() -> None:
    ensure_gateway()
    symbols = symbols_from_strats()
    markets = _symbol_markets()
    now = datetime.now(UTC)

    # One calendar walk per market, then group symbols by their clamped end
    # date so each distinct end date is one download call.
    end_by_market: dict[str | None, date] = {}
    groups: dict[date, list[str]] = {}
    markets_by_end: dict[date, set[str]] = {}
    for sym in symbols:
        market = markets.get(sym)
        if market is None:
            market = venue_for_key(sym)
        if market not in end_by_market:
            end_by_market[market] = session_end_for_market(market, now)
        end = end_by_market[market]
        groups.setdefault(end, []).append(sym)
        markets_by_end.setdefault(end, set()).add(market or "US")

    for end in sorted(groups):
        log(
            f"clamped end={end} for markets {sorted(markets_by_end[end])}: "
            f"{len(groups[end])} symbols."
        )
        download(groups[end], end - timedelta(days=DL_DAYS), end)


if __name__ == "__main__":
    # ``subprocess`` failures are already surfaced by ``run()`` (``check=True``);
    # nothing here catches ``CalledProcessError`` (the old handler was dead).
    main()
