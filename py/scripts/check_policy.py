"""Static policy gate for the repo, wired into ``make check`` as ``make policy``.

Stdlib only (``ast``, ``pathlib``, ``subprocess``). Four rule families:

1. ``test-loc`` — code LOC in test files (any ``tests/`` directory,
   ``test_*.py``, ``conftest.py``) must stay **< 25%** of total Python code
   LOC. Code LOC = non-blank, non-comment lines. The summary also ranks the
   per-package test-loc share so the number says where the fat is.
2. ``arity`` — no function takes more than **3** parameters. ``self``/``cls``
   are excluded; ``*args`` and ``**kwargs`` each count as one parameter.
3. ``no-mock`` / fixtures only — test files must not import mock-object
   libraries (``unittest.mock``, ``pytest_mock``, ``mock``) nor take the
   ``mocker`` or ``monkeypatch`` fixtures. The only allowed test double is
   ``respx`` playback of payloads loaded from a real, non-empty
   ``tests/fixtures/`` directory: inline ``httpx.Response`` or ``respx``
   route payloads, payloads bound to literals in the same function scope, and
   respx tests with no fixtures evidence are violations.
4. ``bar-array`` — strategy modules under ``src/bt/strategies/`` must not
   materialise full history with ``.to_array()`` per bar on a path reachable
   from the ``@strategy`` entry point, unless a per-timestamp cache or daily
   bucket/quantity guard dominates the call.

Violations are compared against a per-rule baseline
(``scripts/policy_baseline.json``): a rule whose count exceeds its accepted
baseline fails, counts at or under it pass and are reported.
``--update-baseline`` writes the current counts; ``--changed <rev>`` limits
violations to files changed against ``<rev>`` while the test-loc ratio stays
tree-wide; ``--report`` lists the largest test files by code LOC.

Prints one ``path:line: rule — detail`` line per violation, a per-package
test-loc breakdown, and one summary line. On a test-loc failure the preferred
remedy is a production-code assertion, not more test lines. Exits 1 on any
regression, a failing ratio, or an empty scan; 0 otherwise.
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

PARAM_LIMIT = 3
TEST_RATIO_LIMIT = 0.25
SCAN_ROOTS = ("src", "tests", "scripts")
SKIP_PARTS = frozenset({"__pycache__", ".venv", ".git", ".ruff_cache"})
BANNED_MODULES = ("unittest.mock", "pytest_mock", "mock")
BANNED_FIXTURES = ("monkeypatch", "mocker")
PAYLOAD_KWARGS = ("json", "content", "data", "text")
RESPX_METHODS = ("get", "post", "put", "patch", "delete", "options", "head", "route")
BAR_ARRAY_RULE = "bar-array"
KNOWN_RULES = (
    "arity",
    "bar-array",
    "inline-response",
    "no-mock",
    "parse",
    "respx-no-fixture",
)
STRATEGY_DIR = ("src", "bt", "strategies")
STRATEGY_DECORATOR = "strategy"
BASELINE_REL = "scripts/policy_baseline.json"
PACKAGE_LIMIT = 5
REPORT_LIMIT = 10
TEST_LOC_HINT = (
    "hint: test-loc limit exceeded — preferred remedy is assertions in "
    "hot/critical production code (fail fast where the invariant can break), "
    'not more test lines; deleting "not eligible" tests is a last resort, '
    "never gut critical-path coverage; see docs/plans/assertions/BRIEF.md"
)


@dataclass(frozen=True)
class Target:
    """One parsed Python file plus the facts the rule checks need."""

    rel: str
    source: str
    tree: ast.Module
    is_test: bool
    has_fixture_context: bool


@dataclass(frozen=True)
class Violation:
    """One policy failure at a source location."""

    rel: str
    line: int
    rule: str
    detail: str


@dataclass(frozen=True)
class FileStat:
    """Code LOC for one scanned file."""

    rel: str
    loc: int
    is_test: bool


@dataclass(frozen=True)
class PackageStat:
    """Code LOC totals for one package bucket."""

    name: str
    test_loc: int
    total_loc: int


@dataclass(frozen=True)
class Report:
    """Everything one scan measured."""

    violations: tuple[Violation, ...]
    test_loc: int
    total_loc: int
    scanned_files: int
    packages: tuple[PackageStat, ...]
    top_tests: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class Health:
    """Ratchet evaluation of a report against a baseline."""

    passed: bool
    regressions: tuple[str, ...]
    counts: tuple[tuple[str, int], ...]
    baseline: tuple[tuple[str, int], ...]
    changed_rev: str | None
    baseline_updated: bool


@dataclass(frozen=True)
class Options:
    """Parsed command-line options."""

    root: Path
    changed: str | None
    update_baseline: bool
    report: bool


def code_loc(source: str) -> int:
    """Count non-blank, non-comment lines."""
    count = 0
    for line in source.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            count += 1
    return count


def is_test_path(path: Path) -> bool:
    """True for files under a ``tests/`` dir, ``test_*.py`` or ``conftest.py``."""
    return (
        "tests" in path.parts
        or path.name.startswith("test_")
        or path.name == "conftest.py"
    )


def package_of(rel: str) -> str:
    """Bucket a repo-relative path into its top-level or ``src/<pkg>`` package."""
    parts = rel.split("/")
    if parts[0] == "src" and len(parts) > 2:
        return f"{parts[0]}/{parts[1]}"
    return parts[0]


def param_count(node: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    """Count a function's parameters; ``self``/``cls`` excluded, varargs count 1."""
    args = node.args
    positional = [*args.posonlyargs, *args.args]
    if positional and positional[0].arg in ("self", "cls"):
        positional = positional[1:]
    varargs = int(args.vararg is not None) + int(args.kwarg is not None)
    return len(positional) + len(args.kwonlyargs) + varargs


def ratio_ok(test_loc: int, total_loc: int) -> bool:
    """True when test code LOC is strictly below the allowed share of total."""
    if total_loc <= 0:
        return True
    return test_loc / total_loc < TEST_RATIO_LIMIT


def ratio_failure_hint(report: Report) -> str | None:
    """Remedy hint when the test-loc ratio fails; None when it passes."""
    if ratio_ok(report.test_loc, report.total_loc):
        return None
    return TEST_LOC_HINT


def package_ratio(stat: PackageStat) -> float:
    """Test share of one package's code LOC."""
    if stat.total_loc <= 0:
        return 0.0
    return stat.test_loc / stat.total_loc


def aggregate_packages(files: Sequence[FileStat]) -> tuple[PackageStat, ...]:
    """Sum test and total LOC per package bucket."""
    buckets: dict[str, tuple[int, int]] = {}
    for file in files:
        name = package_of(file.rel)
        test_loc, total_loc = buckets.get(name, (0, 0))
        next_test = test_loc + (file.loc if file.is_test else 0)
        buckets[name] = (next_test, total_loc + file.loc)
    return tuple(
        PackageStat(name=name, test_loc=test_loc, total_loc=total_loc)
        for name, (test_loc, total_loc) in sorted(buckets.items())
    )


def rank_packages(
    files: Sequence[FileStat], limit: int = PACKAGE_LIMIT
) -> tuple[PackageStat, ...]:
    """Worst test-loc packages first, capped at ``limit``."""
    stats = [stat for stat in aggregate_packages(files) if stat.test_loc > 0]
    stats.sort(key=lambda stat: (-package_ratio(stat), -stat.test_loc, stat.name))
    return tuple(stats[:limit])


def top_test_files(
    files: Sequence[FileStat], limit: int = REPORT_LIMIT
) -> tuple[tuple[str, int], ...]:
    """Largest test files first by code LOC, capped at ``limit``."""
    rows = [(file.rel, file.loc) for file in files if file.is_test]
    rows.sort(key=lambda row: (-row[1], row[0]))
    return tuple(rows[:limit])


def build_report(
    violations: tuple[Violation, ...],
    files: tuple[FileStat, ...],
    scanned_files: int,
) -> Report:
    """Assemble a report from the per-file scan results."""
    total_loc = sum(file.loc for file in files)
    test_loc = sum(file.loc for file in files if file.is_test)
    return Report(
        violations=violations,
        test_loc=test_loc,
        total_loc=total_loc,
        scanned_files=scanned_files,
        packages=rank_packages(files),
        top_tests=top_test_files(files),
    )


def counts_by_rule(violations: Sequence[Violation]) -> dict[str, int]:
    """Count violations per rule name."""
    counts: dict[str, int] = {}
    for violation in violations:
        counts[violation.rule] = counts.get(violation.rule, 0) + 1
    return counts


def baseline_from_counts(counts: Mapping[str, int]) -> dict[str, int]:
    """Build a baseline covering every known rule plus any observed rule."""
    rules = sorted(set(KNOWN_RULES) | set(counts))
    return {rule: counts.get(rule, 0) for rule in rules}


def ratchet_regressions(
    counts: Mapping[str, int], baseline: Mapping[str, int]
) -> tuple[str, ...]:
    """Rules whose observed count exceeded the accepted baseline."""
    rules = sorted(set(counts) | set(baseline))
    return tuple(rule for rule in rules if counts.get(rule, 0) > baseline.get(rule, 0))


def serialize_baseline(baseline: Mapping[str, int]) -> str:
    """Render a baseline as stable, newline-terminated JSON."""
    return json.dumps(dict(sorted(baseline.items())), indent=2) + "\n"


def parse_baseline(text: str) -> dict[str, int]:
    """Parse baseline JSON, rejecting malformed rule counts."""
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc.msg}") from exc
    if not isinstance(raw, dict):
        raise TypeError("baseline must be a JSON object")
    out: dict[str, int] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or isinstance(value, bool):
            raise TypeError("baseline entries must map rule names to integer counts")
        if not isinstance(value, int):
            raise TypeError("baseline entries must map rule names to integer counts")
        out[key] = value
    return out


def load_baseline(path: Path) -> dict[str, int]:
    """Read the baseline file; a missing file means an all-zero baseline."""
    if not path.is_file():
        return {}
    return parse_baseline(path.read_text(encoding="utf-8"))


def write_baseline(path: Path, baseline: Mapping[str, int]) -> None:
    """Persist a baseline file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialize_baseline(baseline), encoding="utf-8")


def evaluate(
    report: Report, baseline: Mapping[str, int], changed_rev: str | None
) -> Health:
    """Compare a report's per-rule counts against the baseline."""
    counts = counts_by_rule(report.violations)
    regressions = ratchet_regressions(counts, baseline)
    passed = ratio_ok(report.test_loc, report.total_loc) and not regressions
    return Health(
        passed=passed,
        regressions=regressions,
        counts=tuple(sorted(counts.items())),
        baseline=tuple(sorted(baseline.items())),
        changed_rev=changed_rev,
        baseline_updated=False,
    )


def _iter_functions(
    tree: ast.Module,
) -> Iterator[ast.FunctionDef | ast.AsyncFunctionDef]:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node


def _iter_args(args: ast.arguments) -> Iterator[ast.arg]:
    yield from args.posonlyargs
    yield from args.args
    yield from args.kwonlyargs


def _arity_violations(target: Target) -> list[Violation]:
    out: list[Violation] = []
    for node in _iter_functions(target.tree):
        count = param_count(node)
        if count > PARAM_LIMIT:
            out.append(
                Violation(
                    target.rel,
                    node.lineno,
                    "arity",
                    f"{node.name} takes {count} params (max {PARAM_LIMIT})",
                )
            )
    return out


def _is_strategy_decorator(decorator: ast.expr) -> bool:
    """True for ``@strategy`` and ``@strategy(...)`` decorators."""
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    if isinstance(target, ast.Name):
        return target.id == STRATEGY_DECORATOR
    return isinstance(target, ast.Attribute) and target.attr == STRATEGY_DECORATOR


def _bar_array_applies(target: Target) -> bool:
    """True for ``src/bt/strategies/*.py`` declaring a ``@strategy`` function."""
    parts = target.rel.split("/")
    if tuple(parts[:3]) != STRATEGY_DIR or len(parts) != 4:
        return False
    return any(
        _is_strategy_decorator(decorator)
        for node in _iter_functions(target.tree)
        for decorator in node.decorator_list
    )


def _function_map(
    tree: ast.Module,
) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    """Map each function name to its definition in the module."""
    return {node.name: node for node in _iter_functions(tree)}


def _strategy_roots(
    tree: ast.Module,
) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...]:
    """Functions decorated ``@strategy``; ``plot`` is post-run and excluded."""
    return tuple(
        node
        for node in _iter_functions(tree)
        if node.name != "plot"
        and any(_is_strategy_decorator(d) for d in node.decorator_list)
    )


def _bare_calls(node: ast.AST) -> Iterator[tuple[str, int]]:
    """Yield ``(callee_name, line)`` for bare-name calls inside ``node``."""
    for child in ast.walk(node):
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Name):
            yield child.func.id, child.lineno


def _closure(
    root_names: Sequence[str],
    funcs: Mapping[str, ast.FunctionDef | ast.AsyncFunctionDef],
) -> frozenset[str]:
    """Transitive callee closure of ``root_names`` within the module."""
    reach = set(root_names)
    stack = list(root_names)
    while stack:
        node = funcs.get(stack.pop())
        if node is None:
            continue
        for callee, _ in _bare_calls(node):
            if callee in funcs and callee != "plot" and callee not in reach:
                reach.add(callee)
                stack.append(callee)
    return frozenset(reach)


@dataclass(frozen=True)
class _Graph:
    """Same-file function map plus the structurally reachable set."""

    funcs: Mapping[str, ast.FunctionDef | ast.AsyncFunctionDef]
    reach: frozenset[str]


def _bound_names(target: ast.AST) -> tuple[str, ...]:
    """Names bound by an assignment target, unpacking tuples/lists."""
    if isinstance(target, ast.Name):
        return (target.id,)
    if isinstance(target, (ast.Tuple, ast.List)):
        return tuple(n for elt in target.elts for n in _bound_names(elt))
    return ()


def _is_shared_setdefault(value: ast.AST | None) -> bool:
    """True for a ``ctx.shared.setdefault(...)`` call."""
    if not isinstance(value, ast.Call):
        return False
    func = value.func
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "setdefault"
        and isinstance(func.value, ast.Attribute)
        and func.value.attr == "shared"
        and isinstance(func.value.value, ast.Name)
        and func.value.value.id == "ctx"
    )


def _setdefault_names(node: ast.AST) -> frozenset[str]:
    """Names in ``node`` bound to a ``ctx.shared.setdefault(...)`` call."""
    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Assign) and _is_shared_setdefault(child.value):
            for target in child.targets:
                names.update(_bound_names(target))
        elif isinstance(child, ast.AnnAssign) and _is_shared_setdefault(child.value):
            names.update(_bound_names(child.target))
    return frozenset(names)


def _is_bar_gate(node: ast.AST) -> bool:
    """True when a helper tests held quantity or a daily bucket/count."""
    for child in ast.walk(node):
        if (
            isinstance(child, ast.Call)
            and isinstance(child.func, ast.Attribute)
            and child.func.attr == "quantity"
        ):
            return True
        if isinstance(child, ast.Name) and (
            "daily" in child.id.lower() or "bucket" in child.id.lower()
        ):
            return True
        if isinstance(child, ast.Attribute) and (
            "daily" in child.attr.lower() or "bucket" in child.attr.lower()
        ):
            return True
    return False


def _gate_flags(node: ast.AST, graph: _Graph) -> frozenset[str]:
    """Names assigned from calls in R whose callee is a bar gate."""
    flags: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Assign):
            value, targets = child.value, child.targets
        elif isinstance(child, ast.AnnAssign):
            value, targets = child.value, [child.target]
        else:
            continue
        if not isinstance(value, ast.Call) or not isinstance(value.func, ast.Name):
            continue
        callee_name = value.func.id
        if callee_name not in graph.reach:
            continue
        callee = graph.funcs.get(callee_name)
        if callee is None or not _is_bar_gate(callee):
            continue
        for target in targets:
            flags.update(_bound_names(target))
    return frozenset(flags)


def _has_cache_guard(if_node: ast.If, names: frozenset[str]) -> bool:
    """True when the test is an ``in`` compare over a cached name."""
    for child in ast.walk(if_node.test):
        if not isinstance(child, ast.Compare):
            continue
        if not any(isinstance(op, ast.In) for op in child.ops):
            continue
        operands = (child.left, *child.comparators)
        if any(isinstance(item, ast.Name) and item.id in names for item in operands):
            return True
    return False


def _is_day_guard(test: ast.expr) -> bool:
    """True when a compare tests a day/bucket/stamp name or attribute."""
    for child in ast.walk(test):
        if not isinstance(child, ast.Compare):
            continue
        for item in ast.walk(child):
            ident = (
                item.id
                if isinstance(item, ast.Name)
                else item.attr
                if isinstance(item, ast.Attribute)
                else ""
            )
            lowered = ident.lower()
            if any(tok in lowered for tok in ("day", "bucket", "stamp")):
                return True
    return False


def _test_names(test: ast.expr) -> frozenset[str]:
    """Names referenced in an expression."""
    return frozenset(
        child.id for child in ast.walk(test) if isinstance(child, ast.Name)
    )


def _guard_before(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    line: int,
    graph: _Graph,
) -> bool:
    """True when a cache or bar-gate guard dominates ``line`` in ``node``."""
    cache_names = _setdefault_names(node)
    flags = _gate_flags(node, graph)
    for child in ast.walk(node):
        if not isinstance(child, ast.If):
            continue
        end = child.end_lineno if child.end_lineno is not None else child.lineno
        if end >= line:
            continue
        if _has_cache_guard(child, cache_names):
            return True
        early_return = any(isinstance(stmt, ast.Return) for stmt in child.body)
        if early_return and (
            _test_names(child.test) & flags or _is_day_guard(child.test)
        ):
            return True
    return False


def _guarded_states(
    roots: Sequence[ast.FunctionDef | ast.AsyncFunctionDef],
    graph: _Graph,
) -> dict[str, set[bool]]:
    """Guard state (True = guarded) each function is reached under."""
    states: dict[str, set[bool]] = {}
    seen: set[tuple[str, bool]] = set()
    stack = [(root.name, False) for root in roots]
    while stack:
        name, guarded = stack.pop()
        if (name, guarded) in seen:
            continue
        seen.add((name, guarded))
        states.setdefault(name, set()).add(guarded)
        node = graph.funcs.get(name)
        if node is None:
            continue
        for callee, line in _bare_calls(node):
            if callee in graph.funcs and callee != "plot":
                edge = guarded or _guard_before(node, line, graph)
                stack.append((callee, edge))
    return states


def _to_array_calls(node: ast.AST) -> Iterator[ast.Call]:
    """Yield ``.to_array()`` calls inside ``node``."""
    for child in ast.walk(node):
        if (
            isinstance(child, ast.Call)
            and isinstance(child.func, ast.Attribute)
            and child.func.attr == "to_array"
        ):
            yield child


def _bar_array_violations(target: Target) -> list[Violation]:
    """Flag per-bar full-history ``.to_array()`` materialisation."""
    if not _bar_array_applies(target):
        return []
    funcs = _function_map(target.tree)
    roots = _strategy_roots(target.tree)
    closures = {root.name: _closure((root.name,), funcs) for root in roots}
    reach = frozenset().union(*closures.values())
    graph = _Graph(funcs, reach)
    states = _guarded_states(roots, graph)
    out: list[Violation] = []
    for name in sorted(states):
        node = funcs.get(name)
        if node is None:
            continue
        paths = sorted(root for root, names in closures.items() if name in names)
        path_exempt = name not in closures and states[name] == {True}
        for call in _to_array_calls(node):
            if path_exempt or _guard_before(node, call.lineno, graph):
                continue
            out.append(
                Violation(
                    target.rel,
                    call.lineno,
                    BAR_ARRAY_RULE,
                    f"{name} calls .to_array() on full history "
                    f"(reachable from {', '.join(paths)})",
                )
            )
    out.sort(key=lambda violation: violation.line)
    return out


def _banned_import(node: ast.AST) -> str | None:
    if isinstance(node, ast.Import):
        for alias in node.names:
            for mod in BANNED_MODULES:
                if alias.name == mod or alias.name.startswith(mod + "."):
                    return alias.name
    if isinstance(node, ast.ImportFrom):
        module = node.module or ""
        for mod in BANNED_MODULES:
            if module == mod or module.startswith(mod + "."):
                return module
        if module == "unittest" and any(a.name == "mock" for a in node.names):
            return "unittest.mock"
    return None


def _mock_import_violations(target: Target) -> list[Violation]:
    out: list[Violation] = []
    for node in ast.walk(target.tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        banned = _banned_import(node)
        if banned is not None:
            out.append(
                Violation(
                    target.rel,
                    node.lineno,
                    "no-mock",
                    f"imports {banned}",
                )
            )
    return out


def _fixture_param_violations(target: Target) -> list[Violation]:
    out: list[Violation] = []
    for node in _iter_functions(target.tree):
        for arg in _iter_args(node.args):
            if arg.arg in BANNED_FIXTURES:
                out.append(
                    Violation(
                        target.rel,
                        node.lineno,
                        "no-mock",
                        f"{node.name}() uses the {arg.arg} fixture",
                    )
                )
    return out


def _is_literal(node: ast.expr) -> bool:
    return isinstance(
        node,
        (ast.Constant, ast.Dict, ast.List, ast.Tuple, ast.Set, ast.JoinedStr),
    )


def _is_plain_literal(node: ast.expr) -> bool:
    """True for values built only from constants and literal containers."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.JoinedStr):
        return all(isinstance(value, ast.Constant) for value in node.values)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return all(_is_plain_literal(element) for element in node.elts)
    if isinstance(node, ast.Dict):
        return all(
            key is not None and _is_plain_literal(key) and _is_plain_literal(value)
            for key, value in zip(node.keys, node.values)
        )
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _is_plain_literal(node.operand)
    return False


def _is_httpx_response(target: Target, func: ast.expr) -> bool:
    if isinstance(func, ast.Attribute) and func.attr == "Response":
        base: ast.expr = func.value
        while isinstance(base, ast.Attribute):
            base = base.value
        return isinstance(base, ast.Name) and base.id == "httpx"
    if isinstance(func, ast.Name) and func.id == "Response":
        return "import httpx" in target.source or "from httpx import" in target.source
    return False


def _respx_route_label(func: ast.expr) -> str | None:
    if not isinstance(func, ast.Attribute) or func.attr not in RESPX_METHODS:
        return None
    base: ast.expr = func.value
    while isinstance(base, ast.Attribute):
        base = base.value
    if isinstance(base, ast.Name) and base.id == "respx":
        return f"respx.{func.attr}"
    return None


def _respx_func_label(func: ast.expr) -> str | None:
    route = _respx_route_label(func)
    if route is not None:
        return route
    if (
        isinstance(func, ast.Attribute)
        and func.attr == "mock"
        and isinstance(func.value, ast.Call)
    ):
        inner = _respx_route_label(func.value.func)
        if inner is not None:
            return f"{inner}().mock"
    return None


def _payload_call_label(target: Target, func: ast.expr) -> str | None:
    if _is_httpx_response(target, func):
        return "httpx.Response"
    return _respx_func_label(func)


def _scope_items(scope: ast.AST) -> Iterator[ast.AST]:
    """Walk one scope without descending into nested function bodies."""
    stack = list(ast.iter_child_nodes(scope))
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        stack.extend(ast.iter_child_nodes(node))


def _literal_bindings(scope: ast.AST) -> frozenset[str]:
    """Names assigned purely literal values in one scope."""
    names: set[str] = set()
    for node in _scope_items(scope):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and _is_plain_literal(node.value)
        ):
            names.add(node.targets[0].id)
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.value is not None
            and _is_plain_literal(node.value)
        ):
            names.add(node.target.id)
    return frozenset(names)


def _payload_kwarg_problem(kw: ast.keyword, literal_names: frozenset[str]) -> bool:
    if kw.arg not in PAYLOAD_KWARGS:
        return False
    if _is_literal(kw.value):
        return True
    return isinstance(kw.value, ast.Name) and kw.value.id in literal_names


def _iter_scopes(tree: ast.Module) -> Iterator[ast.AST]:
    yield tree
    yield from _iter_functions(tree)


def _inline_payload_violations(target: Target) -> list[Violation]:
    out: list[Violation] = []
    for scope in _iter_scopes(target.tree):
        literal_names = _literal_bindings(scope)
        for node in _scope_items(scope):
            if not isinstance(node, ast.Call):
                continue
            label = _payload_call_label(target, node.func)
            if label is None:
                continue
            for kw in node.keywords:
                if not _payload_kwarg_problem(kw, literal_names):
                    continue
                detail = (
                    f"inline {label} {kw.arg}= payload — load it from tests/fixtures/"
                )
                if isinstance(kw.value, ast.Name):
                    detail = (
                        f"inline {label} {kw.arg}={kw.value.id} (literal value) — "
                        "load it from tests/fixtures/"
                    )
                out.append(
                    Violation(target.rel, node.lineno, "inline-response", detail)
                )
                break
    out.sort(key=lambda violation: violation.line)
    return out


def _respx_import_line(target: Target) -> int | None:
    for node in ast.walk(target.tree):
        if isinstance(node, ast.Import) and any(
            alias.name == "respx" for alias in node.names
        ):
            return node.lineno
        if isinstance(node, ast.ImportFrom) and node.module == "respx":
            return node.lineno
    return None


def _respx_violations(target: Target) -> list[Violation]:
    if not target.is_test:
        return []
    line = _respx_import_line(target)
    if line is None:
        return []
    if target.has_fixture_context:
        return []
    return [
        Violation(
            target.rel,
            line,
            "respx-no-fixture",
            "respx used without loading payloads from a tests/fixtures/ dir",
        )
    ]


def check_target(target: Target) -> list[Violation]:
    """Run every rule over one parsed file."""
    violations = _arity_violations(target)
    violations.extend(_bar_array_violations(target))
    if target.is_test:
        violations.extend(_mock_import_violations(target))
        violations.extend(_fixture_param_violations(target))
        violations.extend(_inline_payload_violations(target))
        violations.extend(_respx_violations(target))
    return violations


def _is_fixtures_literal(value: object) -> bool:
    if not isinstance(value, str):
        return False
    normalized = value.replace("\\", "/").rstrip("/")
    return normalized == "fixtures" or normalized.endswith("/fixtures")


def _references_fixtures(source: str) -> bool:
    """True when a source file has a string literal naming a fixtures dir."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    return any(
        isinstance(node, ast.Constant) and _is_fixtures_literal(node.value)
        for node in ast.walk(tree)
    )


def _fixtures_dir_has_files(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    try:
        return any(child.is_file() for child in directory.iterdir())
    except OSError:
        return False


def _nearest_tests_dir(path: Path) -> Path | None:
    for parent in path.parents:
        if parent.name == "tests":
            return parent
    return None


def _has_fixtures_nearby(path: Path) -> bool:
    if _fixtures_dir_has_files(path.parent / "fixtures"):
        return True
    tests_dir = _nearest_tests_dir(path)
    return tests_dir is not None and _fixtures_dir_has_files(tests_dir / "fixtures")


def _imported_conftest_modules(tree: ast.Module) -> tuple[str, ...]:
    modules: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or node.level != 0:
            continue
        module = node.module or ""
        if module == "conftest" or module.endswith(".conftest"):
            modules.append(module)
    return tuple(modules)


def _conftest_has_fixture_evidence(root: Path, module: str) -> bool:
    conftest = root / (module.replace(".", "/") + ".py")
    if not conftest.is_file() or not _fixtures_dir_has_files(
        conftest.parent / "fixtures"
    ):
        return False
    try:
        source = conftest.read_text(encoding="utf-8")
    except OSError, UnicodeDecodeError:
        return False
    return _references_fixtures(source)


def _fixture_context(path: Path, root: Path, tree: ast.Module) -> bool:
    if _has_fixtures_nearby(path):
        return True
    return any(
        _conftest_has_fixture_evidence(root, module)
        for module in _imported_conftest_modules(tree)
    )


def _iter_python_files(root: Path) -> list[Path]:
    out: list[Path] = []
    for name in SCAN_ROOTS:
        base = root / name
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            rel_parts = path.relative_to(root).parts[:-1]
            if any(p in SKIP_PARTS or p.startswith(".") for p in rel_parts):
                continue
            out.append(path)
    return out


def scan(root: Path, *, changed: frozenset[str] | None = None) -> Report:
    """Scan every Python file under the policy roots of ``root``."""
    violations: list[Violation] = []
    files: list[FileStat] = []
    paths = _iter_python_files(root)
    for path in paths:
        rel = path.relative_to(root).as_posix()
        try:
            source = path.read_text(encoding="utf-8")
        except OSError, UnicodeDecodeError:
            continue
        is_test = is_test_path(path)
        loc = code_loc(source)
        files.append(FileStat(rel=rel, loc=loc, is_test=is_test))
        if changed is not None and rel not in changed:
            continue
        try:
            tree = ast.parse(source, filename=rel)
        except SyntaxError as exc:
            violations.append(
                Violation(rel, exc.lineno or 1, "parse", f"syntax error: {exc.msg}")
            )
            continue
        target = Target(
            rel=rel,
            source=source,
            tree=tree,
            is_test=is_test,
            has_fixture_context=_fixture_context(path, root, tree)
            if is_test
            else False,
        )
        violations.extend(check_target(target))
    violations.sort(
        key=lambda violation: (violation.rel, violation.line, violation.rule)
    )
    return build_report(tuple(violations), tuple(files), len(paths))


def render_violation(violation: Violation) -> str:
    """Format one violation as ``path:line: rule — detail``."""
    return f"{violation.rel}:{violation.line}: {violation.rule} — {violation.detail}"


def package_breakdown_line(report: Report) -> str:
    """Render the worst per-package test-loc shares."""
    if not report.packages:
        return "test-loc by package (worst first): none"
    parts = [
        f"{stat.name} {100.0 * package_ratio(stat):.1f}% "
        f"({stat.test_loc}/{stat.total_loc})"
        for stat in report.packages
    ]
    return "test-loc by package (worst first): " + ", ".join(parts)


def top_tests_line(report: Report) -> str:
    """Render the largest test files by code LOC."""
    if not report.top_tests:
        return "top test files by code LOC: none"
    parts = [f"{rel} ({loc})" for rel, loc in report.top_tests]
    return "top test files by code LOC: " + ", ".join(parts)


def _baseline_status(health: Health) -> str:
    counts = dict(health.counts)
    baselines = dict(health.baseline)
    if health.baseline_updated:
        details = [f"{rule}={count}" for rule, count in health.counts if count]
        return "updated (" + (", ".join(details) or "all zero") + ")"
    if health.regressions:
        detail = ", ".join(
            f"{rule} {counts.get(rule, 0)}/{baselines.get(rule, 0)}"
            for rule in health.regressions
        )
        return f"FAIL ({detail})"
    details = []
    for rule in sorted(set(counts) | set(baselines)):
        count = counts.get(rule, 0)
        accepted = baselines.get(rule, 0)
        if count or accepted:
            details.append(f"{rule} {count}/{accepted}")
    if not details:
        return "ok (all zero)"
    return "ok (" + ", ".join(details) + ")"


def summary_line(report: Report, health: Health) -> str:
    """Render the measured ratio plus violation and ratchet counts."""
    counts = dict(health.counts)
    breakdown = ", ".join(f"{rule}={n}" for rule, n in sorted(counts.items())) or "none"
    ratio = 100.0 * report.test_loc / report.total_loc if report.total_loc else 0.0
    status = "PASS" if health.passed else "FAIL"
    scope = ""
    if health.changed_rev is not None:
        scope = f" · changed vs {health.changed_rev} (test-loc ratio is tree-wide)"
    return (
        f"policy {status} — test-loc {ratio:.1f}% "
        f"({report.test_loc}/{report.total_loc} code lines, "
        f"limit <{TEST_RATIO_LIMIT:.0%}) · violations: "
        f"{len(report.violations)} ({breakdown}) · baseline: "
        f"{_baseline_status(health)}{scope}"
    )


def empty_scan_reason(root: Path, report: Report) -> str | None:
    """Explain why a scan is empty, or return None when it is valid."""
    if report.scanned_files == 0:
        roots = ", ".join(f"{name}/" for name in SCAN_ROOTS)
        return f"empty scan: no Python files found under {roots} below {root}"
    if not (root / "src").is_dir():
        return f"empty scan: no src/ directory under {root} — run from the repo root"
    return None


def _git_output(args: Sequence[str], cwd: Path) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or f"exit {completed.returncode}"
        raise RuntimeError(f"git {' '.join(args)} failed: {detail}")
    return completed.stdout


def _repo_top(root: Path) -> Path:
    try:
        top = _git_output(("rev-parse", "--show-toplevel"), root).strip()
    except RuntimeError:
        return root
    return Path(top) if top else root


def changed_paths(rev: str, root: Path) -> frozenset[str]:
    """Paths changed against ``rev``, relative to the scanned ``root``."""
    top = _repo_top(root)
    names = _git_output(("diff", "--name-only", rev), root).splitlines()
    resolved_root = root.resolve()
    out: set[str] = set()
    for name in names:
        if not name:
            continue
        try:
            out.add((top / name).resolve().relative_to(resolved_root).as_posix())
        except ValueError:
            continue
    return frozenset(out)


def parse_args(argv: Sequence[str]) -> Options:
    """Parse CLI flags, keeping a plain invocation root-defaulted to cwd."""
    parser = argparse.ArgumentParser(description="Static policy gate for the repo.")
    parser.add_argument(
        "root", nargs="?", default=None, help="scan root (default: cwd)"
    )
    parser.add_argument(
        "--changed",
        metavar="REV",
        default=None,
        help="only report violations in files changed against REV",
    )
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="write current per-rule counts to the baseline file",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="print the largest test files by code LOC",
    )
    args = parser.parse_args(list(argv))
    return Options(
        root=Path(args.root) if args.root is not None else Path.cwd(),
        changed=args.changed,
        update_baseline=bool(args.update_baseline),
        report=bool(args.report),
    )


def main(argv: Sequence[str] | None = None) -> int:
    options = parse_args(sys.argv[1:] if argv is None else argv)
    root = options.root.resolve()
    if not root.is_dir():
        print(f"policy FAIL — scan root does not exist: {root}")
        return 1
    if options.update_baseline and options.changed is not None:
        print("policy FAIL — --update-baseline cannot be combined with --changed")
        return 1
    changed: frozenset[str] | None = None
    if options.changed is not None:
        try:
            changed = changed_paths(options.changed, root)
        except RuntimeError as exc:
            print(f"policy FAIL — {exc}")
            return 1
    report = scan(root, changed=changed)
    reason = empty_scan_reason(root, report)
    if reason is not None:
        print(f"policy FAIL — {reason}")
        return 1
    baseline_path = root / BASELINE_REL
    updated = False
    if options.update_baseline:
        baseline = baseline_from_counts(counts_by_rule(report.violations))
        try:
            write_baseline(baseline_path, baseline)
        except OSError as exc:
            print(f"policy FAIL — cannot write baseline {baseline_path}: {exc}")
            return 1
        updated = True
    else:
        try:
            baseline = load_baseline(baseline_path)
        except (OSError, ValueError, TypeError) as exc:
            print(f"policy FAIL — cannot read baseline {baseline_path}: {exc}")
            return 1
    health = evaluate(report, baseline, options.changed)
    if updated:
        health = replace(health, baseline_updated=True)
    for violation in report.violations:
        print(render_violation(violation))
    print(package_breakdown_line(report))
    if options.report:
        print(top_tests_line(report))
    print(summary_line(report, health))
    hint = ratio_failure_hint(report)
    if hint is not None:
        print(hint)
    return 0 if health.passed else 1


if __name__ == "__main__":
    sys.exit(main())
