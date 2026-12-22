# bot loop — design (deferred implementation)

Extract the retry rule in `src/bot/loop.py` into one pure function. Minimal variant; a full
phase-machine rewrite was designed and rejected (see § Rejected).

## 1. Problem

The retry rule is written three times in `_loop_body`:

- the bound `failures + 1 > retries` (`loop.py:458`),
- the WARN field `failures + 1` (`loop.py:356`),
- the reset `failures = failures + 1 if code == EXIT_TRANSIENT else 0` (`loop.py:363`).

`_outcome_of(code, failures, retries)` (`loop.py:446-458`) decides stop/continue but leaves the
counter maintenance to the loop, so the two can drift. `failures` and `cycle` are plain locals of
`_loop_body` (`loop.py:333-334`) — carried by hand across iterations.

## 2. Design

```python
@dataclass(frozen=True)
class _Progress:
    """What the loop carries between cycles: transient streak + cycle count."""
    failures: int = 0
    cycles: int = 0

def decide(progress: _Progress, code: int, retries: int) -> tuple[_Progress, int | None]:
    """One cycle code -> (next progress, exit code); None => keep looping."""
    cycles = progress.cycles + 1
    if code == 0:
        return _Progress(0, cycles), None
    if code != EXIT_TRANSIENT:
        return _Progress(progress.failures, cycles), code
    failures = progress.failures + 1
    return _Progress(failures, cycles), code if failures > retries else None
```

- **Three params** — at the `scripts/check_policy.py` arity cap (`check_policy.py:29`).
  `_Progress` carries the counter so the transition stays pure.
- **Frozen, built fresh** — `_Progress(frozen=True)`, never a field of `_Life` / `LoopRequest` /
  `PidRecord`. No persisted phase: liveness authority is the lifetime `flock`
  (`liveness.py:130-140`), which a stored phase would outlive on SIGKILL.
- **Pure** — no I/O, no journal, no registry. Journal-before-row ordering (`loop.py:354-360`)
  is preserved by `_loop_body`, not by `decide`.

### Table `decide` encodes

| code | pre `failures` | condition | next `_Progress` | exit |
|---|---|---|---|---|
| `0` | any | — | `(0, cycles+1)` | `None` |
| `1` | `f` | `f+1 <= retries` | `(f+1, cycles+1)` | `None` |
| `1` | `f` | `f+1 > retries` | `(f+1, cycles+1)` | `1` |
| other (2, 3, unknown) | `f` | — | `(f, cycles+1)` | `code` |

Row-for-row identical to `_outcome_of` (`loop.py:450-458`): terminal codes pass through to the
exit code unchanged, the unknown-cycle-code path is unchanged.

## 3. What changes

- `progress = _Progress()` replaces the `cycle` / `failures` locals (`loop.py:333-334`).
- `initial = progress.cycles == 0` replaces the `cycle == 0` test (`loop.py:337`).
- `progress, exit_code = decide(progress, code, life.options.retries)` replaces the `_outcome_of`
  call (`loop.py:352`); `_cycle_fields(progress.cycles, ...)`; WARN when
  `exit_code == EXIT_TRANSIENT` with `"failures": str(progress.failures)` (terminal codes are
  never 1, so a returned 1 is exactly exhaustion).
- `record_exit_code(life.stamp, code)` stays unconditional **before** `if exit_code is not None:
  return exit_code` — journal-before-row preserved.
- Delete `_outcome_of`, `_Transition` (`loop.py:443-458`). Both private; absent from `__all__`
  (`loop.py:470-482`); imported by no test.
- `_tick`, `_wait`, journaling, the scope assert — untouched.

## 4. Unchanged invariants

| invariant | enforced at | preserved because |
|---|---|---|
| journal before row | `loop.py:353-360` | `decide` does no I/O; the stamp stays after the emits |
| `ScopeMismatchError` stays a raise | `loop.py:392-395`, caught `:348-351` | not on the `decide` path; neither a cycle code nor swallowed |
| exit codes 0/1/2/3 | `loop.py:47`, `:450-458`, `cli.py:893` | `decide` reproduces the mapping row-for-row |
| dry-run writes nothing / no lease | `cli.py:1044-1050` | dry-run never reaches `_loop_body` |
| log-write failure never changes exit code | `journal.py:75-95` | `decide` takes no journal; `emit`'s result is ignored |
| scope never re-minted on a registry row | `cli.py:1064-1088`, `loop.py:282-285` | `decide` never touches `request.scope` / `life.stamp` |

## 5. Tests

Existing coverage (fake seams, no mocks — `test_loop.py:81-173`):

- `test_exit_1_retries_up_to_bound_then_exits_1` (`:330`) — rows 2, 3.
- `test_terminal_exit_returns_immediately` (`:355`) — the `{2,3}` row.
- `test_cycle_scope_mismatch_is_terminal_exit_1` (`:378`) — the raise path.
- `test_each_cycle_stamps_the_pid_row_while_live` (`:407`) — rows 1-2 + per-cycle stamp.

**Gap to close:** no test puts a non-1 code between transient failures, so the reset path is
unpinned. Add one `run_loop` test with codes `[1, 1, 0, 1, 1, 3]`, `retries=2` → 6 cycles, exit 3
(a broken reset would exit 1 at call 4).

## 6. Rollout

1. Add `_Progress` + `decide` beside `_outcome_of`; `make check`.
2. Flip `_loop_body` onto `decide`; delete `_outcome_of`, `_Transition`, the locals; add the
   reset-parity test; `make check` + `make test`.
3. Update the module docstring (`loop.py:1-22`) to name the fold; `make check`.

## 7. Rejected alternatives

| # | option | why not |
|---|---|---|
| A | nothing; keep `_outcome_of` | rule stays tripled (`:356`, `:363`, `:458`) |
| B+ | `_Progress` + `_Decision(failures, cycles, exit_code, exhausted)` + `wait_needed()` | flags a derivable value, names a one-line `if`; no gain over `decide` |
| C | full 4-phase fold (`BotPhase` `starting/waiting/running/exited`, `BotEvent` union, `_act`/`_step`, 4×7 table with a fail-closed DEFAULT) | ~75 LOC + 7 types for what `decide` does in ~15; `starting`/`exited` exist for one `if` (`:337-341`), the DEFAULT cell is unreachable, adds 4 re-proving tests. |

Also rejected outright: a persisted phase (an FSM state that survives SIGKILL where the lock does
not), a separate `machine.py`, retry backoff, an `idle`/`retrying` phase.
