"""Order identity — the bar-scoped cOID scheme, with NO durable open-state store.

The broker is the single source of truth for whether an order exists or may be
placed again: the union of the broker's orders read and positions read covers
every order we placed (working, session-filled, prior-session-filled, partial),
so an intent absent from both reads does not exist and re-minting is safe. There
is therefore no ``live_order_intent`` row, no attempt counter, no wedged-key
alarm: a pure ref keyed on the intent and the DECISION BAR is all identity
needs:

    cOID = f\"{scope_tag(scope)}-{key_token}-{bar_token}\"

``key_token`` is the full 32-bit crc32 of ``symbol|action|position_id`` rendered
as eight hex digits — the key's identity, unchanged. ``bar_token`` is the
base36 minute index of the decision bar (``decision_ts_ms // 60_000``): one
attempt per decision bar, no counter, no side state. A same-bar re-cycle mints
the SAME ref and our own placement guard refuses the re-POST (the gateway
REFUSES a duplicate ``cOID`` and still mints a NEW dead row for it); the next
bar mints a NEW ref and is a plain retry. The gateway's session cOID registry
is NOT depended on — it is a broker-internal timer, not our rule.

The batch membership and the wall clock are NOT in the ref.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from enum import Enum

import pandas as pd

from src.bt.state import ActionType
from src.exec.refs import scope_tag
from src.live.types import OrderIntent

#: Digits for the bar token: lowercase base36 (a minute index is ~5 chars).
_BASE36 = "0123456789abcdefghijklmnopqrstuvwxyz"


def _base36(value: int) -> str:
    """Lowercase base36 of a non-negative integer (``0`` -> ``"0"``)."""
    assert value >= 0, f"base36 needs a non-negative value, got {value!r}"
    if value == 0:
        return "0"
    digits: list[str] = []
    while value > 0:
        value, rest = divmod(value, 36)
        digits.append(_BASE36[rest])
    return "".join(reversed(digits))


def bar_token(ts: pd.Timestamp | None) -> str:
    """The decision bar's token: base36 of its UTC minute index.

    ``None`` anchors at epoch 0 (bar ``"0"``) so a synthetic intent with no
    decision bar still mints a deterministic ref; the live path always carries
    the bar. No counter and no side state — the same bar always mints the same
    token.
    """
    ms = 0 if ts is None else int(ts.value) // 1_000_000
    return _base36(ms // 60_000)


@dataclass(frozen=True)
class IntentKey:
    """The identity of an order on one decision bar.

    ``position_id`` is ``None`` for an open, the lot's conid for a close.
    ``bar`` is the decision bar's token (:func:`bar_token`): the same key on the
    SAME bar mints the same ``cOID`` (one attempt per bar); the same key on a
    later bar mints a new one.
    """

    scope: str
    symbol: str
    action: ActionType
    position_id: str | None
    bar: str

    def token(self) -> str:
        """Stable eight-hex-digit key token: crc32 of ``symbol|action|position_id``.

        The key's identity, UNCHANGED by the bar: it is what :func:`ref_prefix`
        matches on, so a still-working order from an earlier bar is adopted.
        The full 32-bit crc32 is used (never a ``%`` reduction) so a durable id
        cannot shift with the batch.
        """
        identity = f"{self.symbol}|{self.action.value}|{self.position_id or ''}"
        return f"{zlib.crc32(identity.encode('utf-8')):08x}"

    def bar_token(self) -> str:
        """The decision bar's token this key is scoped to."""
        return self.bar


def intent_key(scope: str, intent: OrderIntent) -> IntentKey:
    """The bar-scoped key for *intent* under *scope* (pure)."""
    return IntentKey(
        scope=scope,
        symbol=intent.symbol,
        action=intent.action,
        position_id=intent.position_id,
        bar=bar_token(intent.decision_ts),
    )


def ref_prefix(key: IntentKey) -> str:
    """The KEY-level prefix every cOID for *key* carries: ``scope_tag-key_token``.

    No bar: a working order from an EARLIER decision bar still matches and is
    adopted (never doubled), and a legacy one-token ``scope_tag-key_token`` ref
    placed before the bar scope matches too. A foreign tag or another key can
    never match.
    """
    return f"{scope_tag(key.scope)}-{key.token()}"


def order_ref(key: IntentKey) -> str:
    """The cOID for *key*: ``scope_tag-key_token-bar_token``.

    The same key AND decision bar always mint the same ref, so a same-bar
    re-cycle re-mints the cOID our own placement guard refuses; the next bar
    mints a NEW ref and is a plain retry (no gateway-registry wait).
    """
    return f"{ref_prefix(key)}-{key.bar_token()}"


def ref_is_tag(order_ref: str, tag: str) -> bool:
    """Whether *order_ref* carries *tag* as its exact scope segment.

    Accepts BOTH live shapes: the bar-scoped ``tag-key_token-bar_token`` (two
    dashless tail tokens) and the legacy ``tag-key_token`` (one) — orders and
    books placed before the bar scope still read as ours, never foreign. A bare
    tag, an empty token or a 3+ token tail never matches. This is THE "ours"
    predicate every caller uses.
    """
    prefix = f"{tag}-"
    if not order_ref.startswith(prefix):
        return False
    parts = order_ref[len(prefix) :].split("-")
    return 1 <= len(parts) <= 2 and all(parts)


def ref_key_token(order_ref: str, tag: str) -> str | None:
    """The key token of *order_ref* if it is ours, else ``None`` (fail closed).

    One tail token -> that token (legacy ref); two -> the FIRST (the bar-scoped
    ``key_token-bar_token``). Any other shape is unparseable for this tag and
    returns ``None`` — a caller deriving a key from a ref never silently
    mis-parses.
    """
    prefix = f"{tag}-"
    if not order_ref.startswith(prefix):
        return None
    parts = order_ref[len(prefix) :].split("-")
    if not (1 <= len(parts) <= 2) or not all(parts):
        return None
    return parts[0]


def ref_is_ours(scope: str, coid: str) -> bool:
    """Whether *coid* was minted by *scope* (its scope segment equals the tag).

    Delegates to :func:`ref_is_tag` over :func:`scope_tag`, so the non-collapsing
    tag keeps two scopes that share a ``slug`` distinct and a sibling ``momentum``
    cannot claim ``momentum-v2``'s refs.
    """
    return ref_is_tag(coid, scope_tag(scope))


@dataclass(frozen=True)
class WorkingOrder:
    """One order read from the broker's open-orders endpoint.

    ``order_type`` is the wire's ``orderType``/``origOrderType`` string (the
    SL-vs-TP discriminator for a protective leg, spec §0); it is set by the
    parse layer, never assumed from our book. ``level`` holds the resting
    trigger/limit (``stop_price`` for an STP, ``price`` for an LMT) once the
    parse layer reads it — the broker is the single source of truth for levels.
    """

    order_ref: str
    order_id: str
    conid: int
    symbol: str
    side: str
    status: str
    filled_qty: float
    order_type: str = ""
    level: float | None = None
    #: The gateway's ``order_status_description`` (``""`` when the row or the
    #: ``orderStatus`` body omits it) — the real reason behind a bare status.
    description: str = ""


class OrderOutcome(Enum):
    """The disposition of a placement attempt, carried on ``OrderResult``.

    There is no durable open-state row, so an ``UNRESOLVED``/``WEDGED`` state is
    a per-cycle report marker resolved by the next read — the broker's rows and
    the account positions are the truth, never a remembered row.
    """

    PLACED = "placed"
    ADOPTED = "adopted"
    #: Accepted by the broker and awaiting execution (queued/resting off-hours
    #: order). NO fill is claimed: safe, exit 0, and the next cycle re-reads it.
    PENDING = "pending"
    REJECTED = "rejected"
    UNFILLED = "unfilled"
    TIMEOUT = "timeout"
    UNRESOLVED = "unresolved"
    WEDGED = "wedged"  # retained for the report vocabulary; never emitted now
    #: An OPEN refused because the account net and the ledger's booked exposure on
    #: the conid disagree: a fill we cannot see may be live, or our book is ahead
    #: of the account. Distinct from a broker ``rejected`` and from an ``unresolved``.
    DIVERGENCE = "divergence"
    #: An OPEN dropped by a STRUCTURAL rule: the cohort cannot state a shared
    #: cash bound, or a scaled qty floors to 0. Unlike a ``REJECTED`` open —
    #: genuine cash exhaustion for THIS bar, re-minted next cycle at exit 0 — this
    #: recurs every cycle forever, so it is UNSAFE.
    UNFUNDED = "unfunded"
    #: A protective bracket that is not PROVEN resting: a refused or unconfirmed
    #: child, or a levelled lot whose wire read shows no submitted pair. The lot
    #: is NAKED — never reported "placed", never a silent exit 0 (F2).
    UNPROTECTED = "unprotected"


__all__ = [
    "IntentKey",
    "OrderOutcome",
    "WorkingOrder",
    "bar_token",
    "intent_key",
    "order_ref",
    "ref_is_ours",
    "ref_is_tag",
    "ref_key_token",
    "ref_prefix",
]
