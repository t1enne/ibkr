"""Static policy gate for the repo, wired into ``make check`` as ``make policy``.

Three rules, stdlib only (``ast`` + ``pathlib``):

1. ``test-loc`` — code LOC in test files (any ``tests/`` directory,
   ``test_*.py``, ``conftest.py``) must stay **< 25%** of total Python code
   LOC. Code LOC = non-blank, non-comment lines.
2. ``arity`` — no function takes more than **3** parameters. ``self``/``cls``
   are excluded; ``*args`` and ``**kwargs`` each count as one parameter.
3. ``no-mock`` / fixtures only — test files must not import mock-object
   libraries (``unittest.mock``, ``pytest_mock``, ``mock``) nor take the
   ``mocker`` or ``monkeypatch`` fixtures. The only allowed test double is
   ``respx`` playback of payloads loaded from a ``tests/fixtures/`` directory:
   inline ``httpx.Response(json=...)`` stand-ins and respx tests with no
   fixtures reference are violations.

Prints one ``path:line: rule — detail`` line per violation, then a summary line
with the measured test LOC ratio and per-rule counts. Exits 1 when any rule
fails, 0 otherwise. The gate is allowed to fail on an existing tree.
"""

from __future__ import annotations

import ast
import sys
from dataclasses import dataclass
from pathlib import Path

PARAM_LIMIT = 3
TEST_RATIO_LIMIT = 0.25
SCAN_ROOTS = ("src", "tests", "scripts")
SKIP_PARTS = frozenset({"__pycache__", ".venv", ".git", ".ruff_cache"})
BANNED_MODULES = ("unittest.mock", "pytest_mock", "mock")
BANNED_FIXTURES = ("monkeypatch", "mocker")
PAYLOAD_KWARGS = ("json", "content", "data", "text")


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
class Report:
    """Everything one scan measured."""

    violations: tuple[Violation, ...]
    test_loc: int
    total_loc: int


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


def _iter_functions(tree: ast.Module):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node


def _iter_args(args: ast.arguments):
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


def _is_httpx_response(target: Target, func: ast.expr) -> bool:
    if isinstance(func, ast.Attribute) and func.attr == "Response":
        base: ast.expr = func.value
        while isinstance(base, ast.Attribute):
            base = base.value
        return isinstance(base, ast.Name) and base.id == "httpx"
    if isinstance(func, ast.Name) and func.id == "Response":
        return "import httpx" in target.source or "from httpx import" in target.source
    return False


def _inline_payload_violations(target: Target) -> list[Violation]:
    out: list[Violation] = []
    for node in ast.walk(target.tree):
        if not isinstance(node, ast.Call):
            continue
        if not _is_httpx_response(target, node.func):
            continue
        for kw in node.keywords:
            if kw.arg in PAYLOAD_KWARGS and _is_literal(kw.value):
                out.append(
                    Violation(
                        target.rel,
                        node.lineno,
                        "inline-response",
                        f"inline httpx.Response {kw.arg}= payload — "
                        "load it from tests/fixtures/",
                    )
                )
                break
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
    if target.has_fixture_context or "fixtures" in target.source:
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
    if target.is_test:
        violations.extend(_mock_import_violations(target))
        violations.extend(_fixture_param_violations(target))
        violations.extend(_inline_payload_violations(target))
        violations.extend(_respx_violations(target))
    return violations


def _fixture_context(path: Path) -> bool:
    directory = path.parent
    if (directory / "fixtures").is_dir():
        return True
    for conftest in directory.glob("conftest.py"):
        try:
            if "fixtures" in conftest.read_text(encoding="utf-8"):
                return True
        except OSError:
            continue
    return False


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


def scan(root: Path) -> Report:
    """Scan every Python file under the policy roots of ``root``."""
    violations: list[Violation] = []
    test_loc = 0
    total_loc = 0
    for path in _iter_python_files(root):
        rel = path.relative_to(root).as_posix()
        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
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
            is_test=is_test_path(path),
            has_fixture_context=_fixture_context(path),
        )
        violations.extend(check_target(target))
        loc = code_loc(source)
        total_loc += loc
        if target.is_test:
            test_loc += loc
    violations.sort(key=lambda v: (v.rel, v.line, v.rule))
    return Report(tuple(violations), test_loc, total_loc)


def render_violation(violation: Violation) -> str:
    """Format one violation as ``path:line: rule — detail``."""
    return f"{violation.rel}:{violation.line}: {violation.rule} — {violation.detail}"


def summary_line(report: Report, passed: bool) -> str:
    """Render the measured ratio plus per-rule violation counts."""
    counts: dict[str, int] = {}
    for violation in report.violations:
        counts[violation.rule] = counts.get(violation.rule, 0) + 1
    breakdown = ", ".join(f"{rule}={n}" for rule, n in sorted(counts.items())) or "none"
    ratio = 100.0 * report.test_loc / report.total_loc if report.total_loc else 0.0
    status = "PASS" if passed else "FAIL"
    return (
        f"policy {status} — test-loc {ratio:.1f}% "
        f"({report.test_loc}/{report.total_loc} code lines, "
        f"limit <{TEST_RATIO_LIMIT:.0%}) · violations: "
        f"{len(report.violations)} ({breakdown})"
    )


def main() -> int:
    root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path.cwd()
    report = scan(root)
    passed = not report.violations and ratio_ok(report.test_loc, report.total_loc)
    for violation in report.violations:
        print(render_violation(violation))
    print(summary_line(report, passed))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
