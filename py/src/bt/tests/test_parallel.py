from __future__ import annotations

import time

import pytest

from src.bt.parallel import (
    MAX_WORKERS,
    WORKER_STATE,
    ProcessPoolOptions,
    effective_worker_count,
    run_in_processes,
)


def _echo_worker(task: tuple[int, str]) -> tuple[str, int]:
    byte = WORKER_STATE["byte"]
    return (task[1], task[0] + byte)


def _slow_independent(task: tuple[float, int]) -> int:
    delay, ident = task
    time.sleep(delay)
    return ident


def _tasks() -> list[tuple[int, str]]:
    return [(1, "a"), (2, "b"), (3, "c"), (4, "d")]


def _expected(tasks: list[tuple[int, str]], byte: int) -> list[tuple[str, int]]:
    return [(s, payload + byte) for payload, s in tasks]


def test_worker_state_broadcast_to_clean_worker():
    res = run_in_processes(
        _echo_worker,
        _tasks(),
        ProcessPoolOptions(workers=1, init_data={"byte": 5}),
    )
    assert res == _expected(_tasks(), 5)


@pytest.mark.slow  # spawns a process pool (forkserver) — skipped via `-m not slow`.
def test_workers_capped_at_task_count():
    tasks = [(1, "a"), (2, "b")]  # 2 tasks
    # An oversized request is clamped to the task count -> effectively 2 workers.
    res = run_in_processes(
        _echo_worker,
        tasks,
        ProcessPoolOptions(workers=MAX_WORKERS, init_data={"byte": 0}),
    )
    assert res == [("a", 1), ("b", 2)]

    # And equals the sequential result.
    seq = run_in_processes(
        _echo_worker,
        tasks,
        ProcessPoolOptions(workers=1, init_data={"byte": 0}),
    )
    assert res == seq


def test_effective_worker_count_clamps_to_host_budget():
    assert effective_worker_count(999, 1000) == MAX_WORKERS
    assert effective_worker_count(MAX_WORKERS + 1, 1000) == MAX_WORKERS
    assert effective_worker_count(MAX_WORKERS, MAX_WORKERS) == MAX_WORKERS


def test_effective_worker_count_clamps_to_task_count():
    assert effective_worker_count(4, 2) == 2
    assert effective_worker_count(4, 1) == 1


def test_effective_worker_count_floor_is_sequential():
    assert effective_worker_count(0, 10) == 1
    assert effective_worker_count(-3, 10) == 1
