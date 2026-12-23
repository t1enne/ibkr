MAKEFLAGS += --no-print-directory --silent

SRC_DIRS := src/bt src/bot src/data src/exec src/gw src/indicators src/live src/research src/db src/shared scripts
SRC      := $(SRC_DIRS) 
# Root tests dir is optional; drop it from argv when absent so pytest doesn't exit 4.
TEST_DIRS := $(wildcard tests)
.PHONY: help lint format check test test-fast test-db policy run exec

help:
	@echo "Usage:"
	@echo "  make run  <cli-args>  — Run the CLI"
	@echo "  make check            — Lint + format + typecheck + policy + tests"
	@echo "  make policy           — Static policy gate (test LOC ratio, arity, no mocks)"
	@echo "  make test             — Run all non-db tests (fast + slow)"
	@echo "  make test-fast        — Run not-slow, not-db tests"
	@echo "  make test-db          — Run db tests only (never alongside other tests)"
	@echo "  make lint             — Ruff check"
	@echo "  make format           — Ruff format"
	@echo "  make typecheck        — Ty check"
	@echo ""
	@echo "CLI commands via make run/exec:"
	@echo "  make run bt run <json>           — Run backtest"
	@echo "  make run bt run <json> --plot     — Run then open the dashboard"
	@echo "  make run bt run <json> -- --format jsonl  — JSON output"
	@echo ""
	@echo "Cli flags (-F, --help, etc.) must be separated from make args by '--':"
	@echo "  make run bt run strat.json -- --format jsonl"
	@echo "  make run bt optimize <json> '<grid>' --folds 4  — IS-tune → OOS validate"
	@echo "  make run data query <sym>        — Query candles"
	@echo "  make run data dl <sym>...        — Download candles"
	@echo "  make run bt --help               — Click-style help"
	@echo "  make run data --help             — Data subcommand help"

lint:
	uv run ruff check $(SRC)

format:
	uv run ruff format $(SRC)

typecheck:
	uv run ty check $(SRC)

policy:
	uv run python scripts/check_policy.py

test:
	uv run pytest $(SRC_DIRS) $(TEST_DIRS) -v -m 'not db'

# db tests share a process-global peewee binding, so they must never interleave
# with other tests. Keep them in their own target, selected by marker alone.
test-db:
	uv run pytest $(SRC_DIRS) $(TEST_DIRS) --no-header -q -m db

test-fast:
	uv run pytest $(SRC_DIRS) $(TEST_DIRS) --no-header -q -m 'not slow and not db'

check: lint format typecheck policy test-fast

run:
	@if [ -n "$(ARGS)" ]; then \
		uv run ibkr $(ARGS); \
	else \
		uv run ibkr $(wordlist 2,$(words $(MAKECMDGOALS)),$(MAKECMDGOALS)); \
	fi

exec: run

# Swallow extra words passed after make run so Make doesn't error.
# e.g. make run bt run strat.json → args consumed by 'run'; 'bt'/'run'/'strat.json' matched here.
%::
	@true
