"""evals/src/traces_etl.py against the SmithDB-backed traces query.

The SDK's v2 resources send requests through httpx2, so HTTP-level mocking
does not intercept them; per the migration guide, the resource methods are
replaced with AsyncMock / async iterators on a fake client instead.
"""

import asyncio
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from evals.src.traces_etl import TRACE_SELECTS, TURN_RUN_NAME, TracesETL

PROJECT_ID = "3c0800f5-f9eb-48ff-803e-35ce75300933"
START = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)


class _AsyncPages:
    """Stands in for the AsyncPaginator: `async for` yields every item."""

    def __init__(self, items):
        self._items = list(items)

    def __aiter__(self):
        return self._aiter()

    async def _aiter(self):
        for item in self._items:
            yield item


def _trace(*, thread="t-1", local=True, tokens=180, cost=Decimal("0.0042"),
           latency=0.9, error=None, aggregates=True):
    root_run = SimpleNamespace(
        id="run-1", trace_id="trace-1", name=TURN_RUN_NAME,
        start_time=START, end_time=START + timedelta(seconds=2),
        latency_seconds=latency, error=error,
        inputs={"question": "GitHub?", "messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "GitHub?"},
        ]},
        outputs={"answer": "12 commits.", "model_calls": 2, "stop_reason": "end_turn",
                 "fallback": False,
                 "tool_calls": [{"name": "github_user_stats", "input": {}, "is_error": False}]},
        metadata={"thread_id": thread, "turn_index": 2, "surface": "streamlit",
                  "is_local_testing": local, "model": "claude-opus-4-8",
                  "system_prompt_sha256": "abc"},
    )
    agg = SimpleNamespace(total_tokens=tokens, total_cost=cost, first_token_time=None)
    return SimpleNamespace(root_run=root_run, trace_aggregates=agg if aggregates else None)


def _fake_client(traces):
    client = MagicMock()
    client.aread_project = AsyncMock(return_value=SimpleNamespace(id=PROJECT_ID))
    client.traces.query = MagicMock(return_value=_AsyncPages(traces))
    return client


def test_requires_project_name(monkeypatch):
    monkeypatch.delenv("LANGSMITH_PROJECT", raising=False)
    with pytest.raises(ValueError):
        TracesETL(client=MagicMock())


def test_queries_traces_by_project_id_with_full_window_and_selects():
    client = _fake_client([_trace()])
    etl = TracesETL(project_name="remy", client=client)

    rows = etl.create_eval_lod(is_local_testing=None, lookback_days=7)

    assert len(rows) == 1
    client.aread_project.assert_awaited_once_with(project_name="remy")
    kwargs = client.traces.query.call_args.kwargs
    assert kwargs["project_id"] == PROJECT_ID
    assert kwargs["trace_filter"] == f'eq(name, "{TURN_RUN_NAME}")'
    assert kwargs["selects"] == TRACE_SELECTS
    # Explicit window: the v2 default would silently be the last 24 hours.
    window = kwargs["max_start_time"] - kwargs["min_start_time"]
    assert timedelta(days=7) - timedelta(seconds=5) < window <= timedelta(days=7)
    assert kwargs["max_start_time"].tzinfo is not None


def test_record_reads_trace_wide_aggregates_and_root_fields():
    etl = TracesETL(project_name="remy", client=_fake_client([_trace()]))

    (row,) = etl.create_eval_lod(is_local_testing=True)

    assert row["run_id"] == "run-1" and row["trace_id"] == "trace-1"
    assert row["thread_id"] == "t-1" and row["turn_index"] == 2
    assert row["question"] == "GitHub?"
    assert row["history"] == [{"role": "user", "content": "Hi"},
                              {"role": "assistant", "content": "Hello!"}]
    assert row["answer"] == "12 commits." and row["tool_used"] is True
    assert row["latency_s"] == 0.9
    # Summed over every run in the trace, not the root run's own usage.
    assert row["total_tokens"] == 180
    assert row["total_cost"] == pytest.approx(0.0042)
    assert row["start_time"] == START.isoformat()
    assert row["error"] is None


def test_missing_aggregates_and_latency_fall_back():
    trace = _trace(aggregates=False, latency=None)
    etl = TracesETL(project_name="remy", client=_fake_client([trace]))

    (row,) = etl.create_eval_lod(is_local_testing=True)

    assert row["total_tokens"] is None and row["total_cost"] is None
    assert row["latency_s"] == 2.0  # end_time - start_time


def test_filters_on_is_local_testing():
    traces = [_trace(thread="local", local=True), _trace(thread="prod", local=False)]
    etl = TracesETL(project_name="remy", client=_fake_client(traces))

    assert [r["thread_id"] for r in etl.create_eval_lod(is_local_testing=False)] == ["prod"]
    assert [r["thread_id"] for r in etl.create_eval_lod(is_local_testing=True)] == ["local"]
    assert len(etl.create_eval_lod(is_local_testing=None)) == 2


def test_project_id_resolved_once_across_calls():
    client = _fake_client([_trace()])
    etl = TracesETL(project_name="remy", client=client)

    async def two_calls():
        await etl.acreate_eval_lod()
        client.traces.query.return_value = _AsyncPages([_trace()])
        await etl.acreate_eval_lod()

    asyncio.run(two_calls())
    client.aread_project.assert_awaited_once()


def test_sync_wrapper_refuses_to_nest_in_a_running_loop():
    etl = TracesETL(project_name="remy", client=_fake_client([]))

    async def inside_loop():
        with pytest.raises(RuntimeError, match="acreate_eval_lod"):
            etl.create_eval_lod()

    asyncio.run(inside_loop())


def test_to_jsonl_round_trip(tmp_path):
    etl = TracesETL(project_name="remy", client=_fake_client([_trace()]))
    rows = etl.create_eval_lod(is_local_testing=True)

    path = etl.to_jsonl(rows, tmp_path / "out" / "traces.jsonl")

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and '"answer": "12 commits."' in lines[0]
