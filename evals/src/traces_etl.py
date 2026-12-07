"""Pull Remy's LangSmith traces into eval-ready rows.

The app traces one `remy_turn` chain run per chat turn (see src/tracing.py).
Everything an annotator or an LLM judge needs is on that root run, so this
module queries traces (root runs plus trace-wide token and cost aggregates)
and never has to walk child runs:

    inputs:   question, messages (full history, question last)
    outputs:  answer, tool_calls, model_calls, stop_reason, fallback
    metadata: thread_id, turn_index, surface, model, is_local_testing,
              system_prompt_sha256, system_prompt_chars

Typical use (the Hamel loop: pull traces -> open-code failure modes ->
build judges -> re-check):

    etl = TracesETL()
    rows = await etl.acreate_eval_lod(is_local_testing=False, lookback_days=7)  # notebooks
    rows = etl.create_eval_lod(is_local_testing=False, lookback_days=7)         # plain scripts
    etl.to_jsonl(rows, "data/evals/traces_2026-12-06.jsonl")

Uses the SmithDB-backed `client.traces.query()` (async; the deprecated
`list_runs` stops working on 2027-01-31). Requires LANGSMITH_API_KEY and
LANGSMITH_PROJECT in the environment.
"""

import asyncio
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Optional

from langsmith import Client
from langsmith.types import Trace

TURN_RUN_NAME = "remy_turn"

# v2 queries return only `ID` unless asked; list every field run_to_record
# reads. TOTAL_TOKENS / TOTAL_COST route to trace_aggregates (summed over the
# whole trace), the rest to root_run.
TRACE_SELECTS = [
    "NAME", "START_TIME", "END_TIME", "LATENCY_SECONDS", "ERROR",
    "INPUTS", "OUTPUTS", "METADATA", "TRACE_ID",
    "TOTAL_TOKENS", "TOTAL_COST",
]


class TracesETL:
    def __init__(self, project_name: Optional[str] = None, client: Optional[Client] = None):
        self.project_name = project_name or os.getenv("LANGSMITH_PROJECT")
        if not self.project_name:
            raise ValueError("Set LANGSMITH_PROJECT or pass project_name")
        self.client = client or Client()
        self._project_id: Optional[str] = None

    # --- Fetch ---

    async def aget_project_id(self) -> str:
        """The project UUID: the v2 queries take ids, not names."""
        if self._project_id is None:
            project = await self.client.aread_project(project_name=self.project_name)
            self._project_id = str(project.id)
        return self._project_id

    async def aget_turn_traces(self, lookback_days: int = 1) -> list[Trace]:
        """Every remy_turn trace in the window, newest first, across all pages."""
        now = datetime.now(timezone.utc)
        traces: list[Trace] = []
        async for trace in self.client.traces.query(
            project_id=await self.aget_project_id(),
            min_start_time=now - timedelta(days=lookback_days),
            max_start_time=now,
            trace_filter=f'eq(name, "{TURN_RUN_NAME}")',
            selects=TRACE_SELECTS,
        ):
            traces.append(trace)
        return traces

    # --- Shape ---

    @staticmethod
    def trace_to_record(trace: Trace) -> dict:
        """Flatten one remy_turn trace into a row for annotation or judging."""
        run = trace.root_run
        aggregates = trace.trace_aggregates
        inputs = run.inputs or {}
        outputs = run.outputs or {}
        metadata = run.metadata or {}
        messages = inputs.get("messages") or []
        latency_s = run.latency_seconds
        if latency_s is None and run.end_time and run.start_time:
            latency_s = (run.end_time - run.start_time).total_seconds()
        total_cost = aggregates.total_cost if aggregates else None
        return {
            "run_id": str(run.id),
            "trace_id": str(run.trace_id) if run.trace_id else None,
            "thread_id": metadata.get("thread_id"),
            "turn_index": metadata.get("turn_index"),
            "start_time": run.start_time.isoformat() if run.start_time else None,
            "surface": metadata.get("surface"),
            "is_local_testing": metadata.get("is_local_testing"),
            "model": metadata.get("model"),
            "system_prompt_sha256": metadata.get("system_prompt_sha256"),
            "question": inputs.get("question"),
            "history": messages[:-1],
            "answer": outputs.get("answer"),
            "tool_calls": outputs.get("tool_calls") or [],
            "tool_used": bool(outputs.get("tool_calls")),
            "model_calls": outputs.get("model_calls"),
            "stop_reason": outputs.get("stop_reason"),
            "fallback": outputs.get("fallback"),
            "error": run.error,
            "latency_s": latency_s,
            # Trace-wide (all LLM runs), as the deprecated root-run fields were.
            "total_tokens": aggregates.total_tokens if aggregates else None,
            "total_cost": float(total_cost) if total_cost is not None else None,
        }

    async def acreate_eval_lod(
        self, is_local_testing: Optional[bool] = True, lookback_days: int = 1
    ) -> list[dict]:
        """Rows for every turn in the window; `is_local_testing=None` keeps all."""
        rows = [self.trace_to_record(t) for t in await self.aget_turn_traces(lookback_days)]
        if is_local_testing is not None:
            rows = [r for r in rows if bool(r["is_local_testing"]) == is_local_testing]
        return rows

    def create_eval_lod(
        self, is_local_testing: Optional[bool] = True, lookback_days: int = 1
    ) -> list[dict]:
        """Sync wrapper for plain scripts. In Jupyter or other async code,
        `await acreate_eval_lod(...)` instead (asyncio.run cannot nest)."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.acreate_eval_lod(is_local_testing, lookback_days))
        raise RuntimeError(
            "create_eval_lod() was called while an event loop is running "
            "(e.g. in a notebook). Use `await etl.acreate_eval_lod(...)` instead."
        )

    # --- Export / judge helpers ---

    @staticmethod
    def to_jsonl(rows: Iterable[dict], path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        return path

    @staticmethod
    def create_messages(record: dict) -> list:
        """The turn as LangChain messages (history + question + answer) for a judge."""
        from langchain_core.messages import AIMessage, HumanMessage

        messages = []
        for m in record.get("history") or []:
            cls = HumanMessage if m.get("role") == "user" else AIMessage
            messages.append(cls(content=m.get("content", "")))
        messages.append(HumanMessage(content=record["question"] or ""))
        messages.append(AIMessage(content=record["answer"] or ""))
        return messages
