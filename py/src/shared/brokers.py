"""The broker vocabulary — one spelling, importable from every layer.

``BrokerName`` is THE broker enum (spec §D.4): the adapters a live cycle may run
and the only qualifiers a ticker may carry (see :mod:`src.data.ticker`). It lives
in this leaf module rather than in ``src/live/scope.py`` — which re-exports it and
remains the documented home of the SPEC — because the DATA layer validates the
same vocabulary when it stores a qualified ``symbol.ticker``, and importing
``src.live`` from ``src.data`` would invert the layering.

Two names, one definition: the ``Literal`` gives exhaustive type narrowing, and
:data:`BROKERS` gives the runtime membership test. Both are derived from the same
literal below, so they cannot drift.
"""

from __future__ import annotations

from typing import Literal, get_args

#: Brokers the mapping table may name. Lower-case, exactly as stored.
BrokerName = Literal["ibkr", "etoro"]

#: The same vocabulary as plain strings, for validation and membership tests.
BROKERS: frozenset[str] = frozenset(get_args(BrokerName))

__all__ = ["BROKERS", "BrokerName"]
