"""Typed Click command boundary: one frozen payload instead of N callback params.

Click injects every option and argument as a named callback parameter, so a
command with six options makes a six-parameter handler no matter how related the
values are. Commands above the repo's 3-parameter limit therefore declare a
frozen ``<Command>Cli`` dataclass holding exactly their Click parameter names and
``TypedCommand`` builds it once per invocation, calling the handler with that one
payload:

    @click.command("run", cls=TypedCommand)
    @click.argument("config_path")
    @click.option("--dry-run", is_flag=True)
    def live_run(args: LiveRunCli) -> None: ...

The option/argument declarations are untouched, so flag names, defaults, choice
tuples, and help text cannot drift; only the callback signature changes. The
payload type is read from that signature's single annotation, so there is no
second declaration to keep in sync. Nothing downstream receives the payload: the
command body maps it into the domain options object immediately.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import fields, is_dataclass
from typing import cast, get_type_hints

import click


def args_from_params[T](args_type: type[T], params: Mapping[str, object]) -> T:
    """Build the frozen ``args_type`` payload from Click's ``ctx.params``.

    The key set must match the dataclass fields exactly: a renamed option that
    was not mirrored into the payload is a wiring bug, and raising here beats
    running the command with a half-filled payload. Frozen-ness is enforced too
    — the payload is read-only by contract.
    """
    if not is_dataclass(args_type):
        raise TypeError(f"{args_type!r} is not a dataclass")
    if not _is_frozen(args_type):
        raise TypeError(f"{args_type} must be a frozen dataclass")
    expected = {field.name for field in fields(args_type)}
    actual = set(params)
    if actual != expected:
        raise TypeError(
            f"{args_type.__name__} does not match the click parameters: "
            f"missing={sorted(expected - actual)} "
            f"unexpected={sorted(actual - expected)}"
        )
    # Click hands each value over untyped: ``ctx.params`` is a plain mapping of
    # whatever each ``Param.type`` produced, and the dataclass fields are the
    # declared contract for them. This is the ONE place we narrow it.
    return args_type(**dict(params))


class TypedCommand(click.Command):
    """``click.Command`` whose handler takes one frozen payload parameter.

    ``invoke`` is the only place in the codebase that touches ``ctx.params``.
    """

    def invoke(self, ctx: click.Context) -> object:
        callback = self.callback
        assert callback is not None  # Declared with a handler, always.
        payload = args_from_params(_payload_type(callback), ctx.params)
        return ctx.invoke(callback, payload)


def _payload_type(callback: Callable[..., object]) -> type[object]:
    """The payload type declared by a 1-parameter typed-command handler.

    A handler that is not ``def handler(args: SomeFrozenDataclass)`` is a wiring
    bug, so it raises a named error instead of Click's generic call-time
    ``TypeError``.
    """
    name = getattr(callback, "__name__", "<handler>")
    parameters = list(inspect.signature(callback).parameters.values())
    if len(parameters) != 1:
        raise TypeError(
            f"typed command handler {name!r} must take exactly one "
            f"parameter, got {len(parameters)}"
        )
    annotation = get_type_hints(callback).get(parameters[0].name)
    if annotation is None:
        raise TypeError(
            f"typed command handler {name!r} must annotate its "
            "payload parameter with the <Command>Cli dataclass"
        )
    return cast("type[object]", annotation)


def _is_frozen(args_type: type[object]) -> bool:
    """Whether ``args_type`` is a frozen dataclass (read off its dataclass params)."""
    dataclass_params = getattr(args_type, "__dataclass_params__", None)
    return bool(getattr(dataclass_params, "frozen", False))
