"""
traces.py — work with LangSmith traces locally. Two commands:

  python traces.py export    → download every run for the project into
                               'Langsmith data/' as JSON (full detail) + CSV summary
  python traces.py analyze   → load the newest export into a pandas DataFrame and
                               print latency stats (overall / by run type / by node)

LangSmith's UI has no one-click download, so `export` uses the API. `analyze` is
where pandas earns its place: data *analysis* (group/aggregate), while the tables
are still rendered by observability.print_table.

Both read the same LANGSMITH_* values from .env, so they target the right region
automatically (US vs EU via LANGSMITH_ENDPOINT).
"""

import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langsmith import Client

from observability import print_table

load_dotenv()

PROJECT  = os.getenv("LANGSMITH_PROJECT", "email-triage")
DATA_DIR = Path(__file__).resolve().parent / "Langsmith data"


# ===========================================================================
# export — download runs from LangSmith into local files
# ===========================================================================

def _client() -> Client:
    """Build a LangSmith client from .env (works whether or not tracing is on)."""
    api_key = os.getenv("LANGSMITH_API_KEY")
    api_url = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
    if not api_key:
        raise SystemExit("No LANGSMITH_API_KEY found in .env — cannot export.")
    return Client(api_key=api_key, api_url=api_url)


def _run_to_dict(run) -> dict:
    """Turn one LangSmith Run object into a plain, JSON-serialisable dict."""
    has_times = run.start_time and run.end_time
    return {
        "id":            str(run.id),
        "name":          run.name,
        "run_type":      run.run_type,                       # llm / chain / tool / parser
        "start_time":    run.start_time.isoformat() if run.start_time else None,
        "end_time":      run.end_time.isoformat() if run.end_time else None,
        "latency_s":     (run.end_time - run.start_time).total_seconds() if has_times else None,
        "inputs":        run.inputs,
        "outputs":       run.outputs,
        "error":         run.error,
        "parent_run_id": str(run.parent_run_id) if run.parent_run_id else None,
        "trace_id":      str(getattr(run, "trace_id", "") or "") or None,
        "tags":          run.tags,
    }


def export() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    client = _client()

    print(f"Exporting runs from LangSmith project '{PROJECT}' ...")
    try:
        runs = [_run_to_dict(r) for r in client.list_runs(project_name=PROJECT)]
    except Exception as e:
        raise SystemExit(f"Export failed: {e}\n(Does project '{PROJECT}' exist yet? "
                         f"Run the pipeline with tracing ON first.)")

    if not runs:
        print("No runs found. Run 'python run.py --auto' with LANGSMITH_TRACING=true first.")
        return

    runs.sort(key=lambda r: r["start_time"] or "", reverse=True)   # newest first
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    json_path = DATA_DIR / f"runs_{stamp}.json"
    json_path.write_text(json.dumps(runs, indent=2, default=str, ensure_ascii=False),
                         encoding="utf-8")

    csv_path = DATA_DIR / f"runs_{stamp}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "name", "run_type", "start_time",
                                               "latency_s", "error"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(runs)

    print(f"Exported {len(runs)} run(s) to:\n  - {json_path}\n  - {csv_path}")


# ===========================================================================
# analyze — summarise the newest export with pandas
# ===========================================================================

def _latest_export() -> Path:
    """Return the most recent runs_*.json file, or stop with a clear message."""
    files = sorted(DATA_DIR.glob("runs_*.json"))
    if not files:
        raise SystemExit("No exported runs found. Run 'python traces.py export' first.")
    return files[-1]


def _records(df: pd.DataFrame) -> list[dict]:
    """Convert a DataFrame to plain dicts (numpy int64/float64 → native int/float)."""
    return [
        {key: (value.item() if hasattr(value, "item") else value)
         for key, value in row.items()}
        for row in df.to_dict("records")
    ]


def _latency_summary(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Group by one column → count + average/max latency in milliseconds."""
    grouped = df.groupby(group_col).agg(
        count=("id", "count"),
        avg_s=("latency_s", "mean"),
        max_s=("latency_s", "max"),
    ).reset_index()
    grouped["avg (ms)"] = (grouped["avg_s"] * 1000).round(1)
    grouped["max (ms)"] = (grouped["max_s"] * 1000).round(1)
    return grouped[[group_col, "count", "avg (ms)", "max (ms)"]]


def analyze() -> None:
    path = _latest_export()
    df = pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))
    print(f"Loaded {len(df)} runs from {path.name}\n")

    overall = [
        {"metric": "total runs",            "value": int(len(df))},
        {"metric": "runs with errors",      "value": int(df["error"].notna().sum())},
        {"metric": "total traced time (s)", "value": round(float(df["latency_s"].sum()), 2)},
        {"metric": "llm calls",             "value": int((df["run_type"] == "llm").sum())},
    ]
    print_table("Trace Summary", overall)

    by_type = _latency_summary(df, "run_type").sort_values("count", ascending=False)
    print_table("By run type", _records(by_type))

    by_name = _latency_summary(df, "name").sort_values("avg (ms)", ascending=False)
    print_table("By node (slowest first)", _records(by_name))

    out_csv = DATA_DIR / f"{path.stem}_summary.csv"
    by_name.to_csv(out_csv, index=False)
    print(f"\nSaved per-node summary → {out_csv}")


if __name__ == "__main__":
    import sys
    command = sys.argv[1] if len(sys.argv) > 1 else "export"
    if command == "analyze":
        analyze()
    elif command == "export":
        export()
    else:
        print("Usage: python traces.py [export|analyze]")
