"""Ask Remy a set of questions and write the answers out for human annotation.

Step one of the eval loop (see vault/sources/skills/llm-evals/hamel_evals.md):
generate traces for a diverse question set, then open-code the answers by
hand before deciding on failure modes. This script does the generation part
in-process (no API server needed) and leaves the annotation columns empty.

    uv run python evals/scripts/build_golden_set.py \
        --questions data/evals/golden_df.csv \
        --out data/evals/golden_df_12_7_26.csv [--limit 1]

Each question is one fresh conversation (its own thread_id). With
LANGSMITH_TRACING=true the turns also land in LangSmith tagged
surface=golden-eval and dataset=<out file stem>, so the same rows can be
pulled back later with evals/src/traces_etl.py.
"""

import argparse
import logging
import sys
import time
import uuid
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
load_dotenv(REPO_ROOT / ".env")

from src import chat, tracing  # noqa: E402

ANNOTATION_COLUMNS = ["annotation_notes", "annotation_pass"]


def read_questions(path: Path, column: str) -> list[str]:
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            df = pd.read_csv(path, encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"Could not decode {path}")
    questions = [q.strip() for q in df[column].dropna().astype(str) if q.strip()]
    # Keep first occurrence; the old set has an exact duplicate.
    return list(dict.fromkeys(questions))


def ask(question: str, dataset: str) -> dict:
    thread_id = str(uuid.uuid4())
    started = time.perf_counter()
    result = chat._run_turn(
        [{"role": "user", "content": question}],
        model=chat.os.getenv("ANTHROPIC_MODEL", chat.DEFAULT_MODEL),
        api_key=chat.os.getenv("ANTHROPIC_API_KEY"),
        langsmith_extra=chat._turn_trace_extra(
            [{"role": "user", "content": question}],
            model=chat.os.getenv("ANTHROPIC_MODEL", chat.DEFAULT_MODEL),
            thread_id=thread_id,
            metadata={"surface": "golden-eval", "dataset": dataset},
        ),
    )
    return {
        "thread_id": thread_id,
        "human_question": question,
        "ai_answer": result["answer"],
        "tool_used": bool(result["tool_calls"]),
        "tool_calls": result["tool_calls"],
        "model_calls": result["model_calls"],
        "stop_reason": result["stop_reason"],
        "fallback": result["fallback"],
        "latency_s": round(time.perf_counter() - started, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path, default=REPO_ROOT / "data/evals/golden_df.csv")
    parser.add_argument("--column", default="human_question")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None, help="only ask the first N questions")
    parser.add_argument("--resume", action="store_true",
                        help="keep rows already in --out and only ask the remaining questions")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    questions = read_questions(args.questions, args.column)[: args.limit]
    dataset = args.out.stem
    prompt_fp = tracing.prompt_fingerprint(chat.get_system_prompt())

    rows: list[dict] = []
    if args.resume and args.out.exists():
        existing = pd.read_csv(args.out, encoding="utf-8")
        rows = existing.drop(columns=ANNOTATION_COLUMNS, errors="ignore").to_dict("records")
        done = {r["human_question"] for r in rows}
        questions = [q for q in questions if q not in done]
        print(f"resuming: {len(rows)} rows kept, {len(questions)} questions left")
    print(f"{len(questions)} questions -> {args.out}  (tracing={'on' if tracing.tracing_enabled() else 'off'})")

    for i, question in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] {question[:90]}")
        try:
            row = ask(question, dataset)
        except Exception as e:  # keep going; the row records the failure
            row = {"thread_id": None, "human_question": question, "ai_answer": None,
                   "tool_used": False, "tool_calls": [], "model_calls": 0,
                   "stop_reason": "error", "fallback": True, "latency_s": None, "error": str(e)}
            print(f"    ERROR: {e}")
        row["model"] = chat.os.getenv("ANTHROPIC_MODEL", chat.DEFAULT_MODEL)
        row["system_prompt_sha256"] = prompt_fp["system_prompt_sha256"]
        rows.append(row)
        # Write after every question so a crash loses nothing.
        df = pd.DataFrame(rows)
        for col in ANNOTATION_COLUMNS:
            df[col] = ""
        args.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False, encoding="utf-8")

    if tracing.tracing_enabled():
        tracing.get_client().flush()
    df = pd.DataFrame(rows)
    print(f"\ndone: {len(df)} rows, {int(df['tool_used'].sum())} used tools, "
          f"{int(df['fallback'].sum())} fallbacks -> {args.out}")


if __name__ == "__main__":
    main()
