"""
observability.py — how we SEE what the system did. Three things:

  1. Structured logging — every node writes a JSON line to email_triage.log
     (via the @trace_node decorator), so runs are machine-readable and auditable.
  2. Metrics — in-memory counters + per-node latencies, summarised at the end.
  3. Pretty tables — colour-coded terminal tables (rich) used for all output.
  Plus setup_tracing(), which turns on optional LangSmith cloud tracing.

@trace_node wraps each LangGraph node to time it, log it, and capture errors.
"""

import json
import logging
import os
import time
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Callable, Optional

# Anchor the log to the project root, so it's found no matter the working directory.
LOG_FILE = Path(__file__).resolve().parent / "email_triage.log"


# ===========================================================================
# LangSmith tracing — optional visual timeline of every LLM call
# ===========================================================================

def setup_tracing() -> bool:
    """
    Turn on LangSmith tracing if a key is configured in .env.

    LangChain traces automatically once it sees the right environment variables —
    no per-call code needed. The catch: LangChain reads the LANGCHAIN_* names,
    while the friendlier LANGSMITH_* names are what people put in .env. We read the
    LANGSMITH_* values and copy them to the LANGCHAIN_* names, so tracing "just works".

    Call once at startup (after load_dotenv, before any LLM call). Returns True if on.
    """
    enabled = os.getenv("LANGSMITH_TRACING", "").lower() == "true"
    api_key = os.getenv("LANGSMITH_API_KEY")

    if not (enabled and api_key):
        print("ℹ️   LangSmith tracing OFF "
              "(set LANGSMITH_TRACING=true and LANGSMITH_API_KEY in .env to enable).")
        return False

    project = os.getenv("LANGSMITH_PROJECT", "email-triage")
    # The endpoint depends on your account's region. EU keys 403 against the US
    # default, so let .env override it (LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com).
    endpoint = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"]    = api_key
    os.environ["LANGCHAIN_PROJECT"]    = project
    os.environ["LANGCHAIN_ENDPOINT"]   = endpoint

    print(f"✅  LangSmith tracing ON → project '{project}' ({endpoint})")
    return True


# ===========================================================================
# Structured logging — one parseable JSON line per event
# ===========================================================================

class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict = {
            "ts":    datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "event": record.getMessage(),
        }
        # "ctx" is our own extra field (added via logging's extra={"ctx": {...}}).
        # It isn't a standard LogRecord attribute, so read it defensively.
        ctx = getattr(record, "ctx", None)
        if isinstance(ctx, dict):
            payload.update(ctx)
        if record.exc_info:
            payload["traceback"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def _build_logger() -> logging.Logger:
    logger = logging.getLogger("email_triage")
    if logger.handlers:
        return logger
    logger.setLevel(logging.DEBUG)
    logger.propagate = False  # don't leak to root logger's console handler
    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fh.setFormatter(_JsonFormatter())
    logger.addHandler(fh)
    return logger


log = _build_logger()


# ===========================================================================
# Pretty tables — colour-coded terminal output via `rich`
#
# Colour as information: critical → red, approved → green, escalations stand out.
# If rich isn't installed we fall back to a plain tabulate grid.
# ===========================================================================

def _cell_style(column: str, value: str) -> Optional[str]:
    """
    Pick a colour for one cell from BOTH the column and the value — the same word
    can mean different things (e.g. "YES" is good in `approved`, a warning in
    `escalated`). Returns a rich style string, or None for plain text.
    """
    col = column.lower()
    val = str(value).lower()

    if "priority" in col or "urgency" in col:   # severity scale
        return {"critical": "bold red", "high": "dark_orange",
                "medium": "yellow", "low": "green"}.get(val)
    if "escalated" in col:                       # YES = needs a human → red
        return "bold red" if val == "yes" else "dim"
    if col in ("approved", "executed"):
        if val == "yes": return "green"
        if val == "no":  return "red"
        return "yellow"
    if "vip" in col:
        return "bold magenta" if val == "yes" else None
    if val == "error":
        return "bold red"
    return None


def print_table(title: str, rows: list[dict]) -> None:
    """
    Print a list of row dicts as a colour-coded table (columns = keys of the first
    row; numeric columns right-aligned). Falls back to tabulate if rich is missing.
    """
    if not rows:
        print(f"\n  {title}: (empty)")
        return

    # Import rich here so a missing install falls back cleanly — and so the names
    # below are guaranteed defined (no "possibly unbound" warnings).
    try:
        from rich.console import Console
        from rich.table import Table
        from rich.text import Text
        from rich import box
    except ImportError:
        from tabulate import tabulate
        print(f"\n{title}")
        print(tabulate(rows, headers="keys", tablefmt="grid"))
        return

    table = Table(title=title, box=box.ROUNDED, title_style="bold cyan",
                  header_style="bold white", title_justify="left")

    first_row = rows[0]
    for column in first_row.keys():
        is_number = isinstance(first_row[column], (int, float))
        table.add_column(str(column), justify="right" if is_number else "left")

    # Wrap each value in a rich Text object (not markup) so brackets in subjects
    # can't break the formatting.
    for row in rows:
        cells = [Text(str(v), style=_cell_style(str(c), v) or "") for c, v in row.items()]
        table.add_row(*cells)

    Console().print(table)


# ===========================================================================
# Metrics — counters and latency samples, kept in memory for the run
# ===========================================================================

class Metrics:
    """Lightweight in-memory store for counters and latency samples."""

    def __init__(self) -> None:
        self._counters:  dict[str, int]         = {}
        self._latencies: dict[str, list[float]] = {}

    def increment(self, name: str, by: int = 1) -> None:
        self._counters[name] = self._counters.get(name, 0) + by

    def record_latency(self, name: str, seconds: float) -> None:
        self._latencies.setdefault(name, []).append(seconds)

    def summary(self) -> dict:
        latency_stats: dict[str, dict] = {}
        for k, samples in self._latencies.items():
            n = len(samples)
            latency_stats[k] = {
                "n":      n,
                "avg_ms": round(sum(samples) / n * 1000, 1),
                "max_ms": round(max(samples) * 1000, 1),
            }
        return {"counters": dict(self._counters), "latencies": latency_stats}

    def log_summary(self) -> None:
        """Persist a summary to the log file and print the metrics tables."""
        data = self.summary()
        log.info("run_complete", extra={"ctx": data})

        counter_rows = [{"metric": k, "value": v} for k, v in sorted(data["counters"].items())]
        print_table("Counters", counter_rows)

        latency_rows = [
            {"node": k, "calls": v["n"], "avg (ms)": v["avg_ms"], "max (ms)": v["max_ms"]}
            for k, v in sorted(data["latencies"].items())
        ]
        print_table("Latencies", latency_rows)


metrics = Metrics()


# ===========================================================================
# trace_node — decorator applied to every LangGraph node function
# ===========================================================================

def trace_node(node_name: str) -> Callable:
    """Wrap a LangGraph node with per-call timing, structured logging, and error capture.

    This is a "decorator that takes an argument", which is why there are THREE
    nested functions — read them inside out:

      trace_node(node_name)  ← you call this with a name, e.g. @trace_node("triage")
        └─ decorator(fn)     ← Python hands it the function being decorated
            └─ wrapper(state)← this replaces the node; it runs every call
    """
    def decorator(fn: Callable) -> Callable:
        @wraps(fn)  # keep the original function's name/docstring on the wrapper
        def wrapper(state: dict) -> dict:
            t0 = time.perf_counter()
            log.debug("node_start", extra={"ctx": {"node": node_name}})
            metrics.increment(f"node.{node_name}.calls")

            try:
                result = fn(state)
                elapsed = time.perf_counter() - t0
                metrics.record_latency(f"node.{node_name}", elapsed)
                log.info("node_ok", extra={"ctx": {
                    "node":       node_name,
                    "elapsed_ms": round(elapsed * 1000, 1),
                    "wrote":      list(result.keys()) if result else [],
                }})
                return result

            except Exception:
                elapsed = time.perf_counter() - t0
                metrics.increment(f"node.{node_name}.errors")
                log.error("node_error", extra={"ctx": {
                    "node":       node_name,
                    "elapsed_ms": round(elapsed * 1000, 1),
                }}, exc_info=True)
                raise

        return wrapper
    return decorator
