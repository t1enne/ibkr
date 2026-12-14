"""The series-key ticker grammar: ``<BASE>[@<broker>]``.

``symbol.ticker`` and ``candle.ticker`` hold **tape identity**: the name of one
price history a strategy reads. Two brokers can quote the SAME name on tapes whose
numbers are not comparable — eToro's crypto ``BTC`` beside IBKR's Grayscale Bitcoin
Mini ETF ``BTC`` — so a genuine collision is disambiguated by a broker qualifier
(``BTC@ibkr``, ``BTC@etoro``).

A qualifier is NOT cross-broker instrument identity. It does not merge two tapes
and it does not claim one instrument: it only separates two tapes that would
otherwise share a name. An unqualified ticker therefore stays the NORM, and only a
real collision earns a qualifier.

Rules, all fail-closed:

* the base is upper-cased, like every stored series key;
* the qualifier is a member of :data:`src.shared.brokers.BROKERS`, spelled exactly
  as stored there. It is never case-folded, trimmed, guessed or stripped: a
  silently-normalised qualifier is a silently mislabelled tape;
* at most one ``@``, and a non-empty base before it.

Callers that only need to SPLIT a stored key (venue suffix logic, display) use
:func:`split`, which is lenient by design; anything that WRITES or RESOLVES uses
:func:`parse` / :func:`normalise` / :func:`require_broker`, which validate.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.shared.brokers import BROKERS

#: Separates a series-key base from its broker qualifier.
SEP = "@"


@dataclass(frozen=True)
class Ticker:
    """A validated ticker: an upper-case base plus its exact broker qualifier."""

    base: str
    broker: str | None = None

    @property
    def text(self) -> str:
        """The canonical spelling: ``BASE`` or ``BASE@broker``."""
        return self.base if self.broker is None else f"{self.base}{SEP}{self.broker}"


def split(raw: str) -> tuple[str, str | None]:
    """*raw* split into ``(base, qualifier-or-None)`` without validating either.

    Lenient on purpose: this is what the venue/display helpers use on a stored key,
    and a key that reached storage has already been validated by a write path. The
    base is stripped and upper-cased; the qualifier is returned verbatim, and an
    empty one (``BTC@``) reads as "no qualifier" — :func:`parse` is what refuses it.
    """
    base, _, broker = raw.strip().partition(SEP)
    return base.strip().upper(), (broker if broker else None)


def parse(raw: str) -> Ticker:
    """*raw* as a validated :class:`Ticker`.

    Reads the separator itself rather than reusing :func:`split`: the lenient split
    reports an empty qualifier (``BTC@``) as "no qualifier", which is exactly the
    silent normalisation a write path must not perform.

    Raises:
        ValueError: empty base, empty qualifier, more than one ``@``, or a
            qualifier that is not exactly one member of
            :data:`~src.shared.brokers.BROKERS`.
    """
    base, separator, qualifier = raw.strip().partition(SEP)
    base = base.strip().upper()
    if not base:
        raise ValueError(f"ticker {raw!r} has no base")
    if not separator:
        return Ticker(base)
    if not qualifier:
        raise ValueError(f"ticker {raw!r} has an empty broker qualifier")
    if SEP in qualifier:
        raise ValueError(f"ticker {raw!r} has more than one broker qualifier")
    if qualifier not in BROKERS:
        raise ValueError(
            f"ticker {raw!r} names unknown broker {qualifier!r}; "
            f"known brokers: {', '.join(sorted(BROKERS))}"
        )
    return Ticker(base, qualifier)


def normalise(raw: str) -> str:
    """The canonical spelling of *raw* (see :func:`parse` for what it refuses)."""
    return parse(raw).text


def qualify(base: str, broker: str | None) -> str:
    """*base* with *broker* attached, or *base* alone when there is no qualifier."""
    return base if broker is None else f"{base}{SEP}{broker}"


def broker_of(raw: str) -> str | None:
    """The qualifier on *raw*, or ``None`` when it is unqualified (lenient split)."""
    return split(raw)[1]


def base_of(raw: str) -> str:
    """*raw*'s base without its qualifier (lenient split)."""
    return split(raw)[0]


def require_broker(raw: str, broker: str) -> str:
    """*raw* normalised, refusing a qualifier that names a DIFFERENT broker.

    This is the adapter-scoped rule: a ticker qualified for another broker is a
    configuration error, never a request to fall back to this adapter's tape.

    Raises:
        ValueError: malformed ticker, or a qualifier naming another broker.
    """
    ticker = parse(raw)
    if ticker.broker is not None and ticker.broker != broker:
        raise ValueError(
            f"ticker {raw!r} is qualified for broker {ticker.broker!r}, "
            f"which the {broker} adapter cannot trade"
        )
    return ticker.text


__all__ = [
    "SEP",
    "Ticker",
    "base_of",
    "broker_of",
    "normalise",
    "parse",
    "qualify",
    "require_broker",
    "split",
]
