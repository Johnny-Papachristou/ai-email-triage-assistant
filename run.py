"""
run.py — demo runner.

Run with:
  python run.py          → INTERACTIVE: a human approves/edits/rejects each reply
  python run.py --auto   → unattended: auto-approves every reply (fast batch run)

Processes one email per thread from SEED_EMAILS in seed_emails.py (20 threads, 21
emails total — THREAD-005 has two messages and we pick the latest one as the trigger).

For each email the pipeline:
  1. Classifies intent + priority (Classifier, rule-based)
  2. Triages with the LLM (category, urgency, confidence)
  3. Summarises if the body is long
  4. Drafts a reply (LLM, RAG with ChromaDB)
  5. Suggests a follow-up schedule
  6. PLANS the actions — the LLM chooses which tools to call (send/label/schedule/escalate)
  7. PAUSES for human approval of the reply AND the planned actions  ← real human, or auto
  8. EXECUTES the approved tool plan (honouring any edit) — see agent.py
  9. Saves the resolved case to ChromaDB for future RAG
"""

import uuid
import time
import re
from datetime import datetime, timedelta, timezone
# cast(T, x) just tells the type checker "treat x as type T". It has NO effect at
# runtime — it's only here to keep the editor's type warnings quiet.
from typing import cast
from dotenv import load_dotenv
load_dotenv()

from langchain_core.runnables import RunnableConfig
from graph import app
from observability import metrics, log, setup_tracing, print_table
from schemas import TriageState
from adapters import mail, calendar, contacts
from seed_emails import SEED_EMAILS   # sample inbox data lives in its own file


# ---------------------------------------------------------------------------
# Pick the latest email from each thread
#
# THREAD-005 has two messages (EMAIL-005A and EMAIL-005B).
# We process EMAIL-005B — the most recent one — as the "trigger" for the
# pipeline, just like a real inbox would show you the newest message.
# ---------------------------------------------------------------------------
def get_latest_per_thread(emails: list[dict]) -> list[dict]:
    """Return one email per thread_id — the most recent message in that thread."""
    latest: dict[str, dict] = {}
    for email in emails:
        tid = email.get("thread_id", email["id"])
        if tid not in latest or email["timestamp"] > latest[tid]["timestamp"]:
            latest[tid] = email
    # Sort by timestamp so the demo processes emails in chronological order
    return sorted(latest.values(), key=lambda e: e["timestamp"])


EMAILS = get_latest_per_thread(SEED_EMAILS)


# ---------------------------------------------------------------------------
# Initial state — every field in TriageState must be present
# ---------------------------------------------------------------------------
def make_state(email: dict) -> TriageState:
    return cast(TriageState, {
        "raw_email":           email,
        "contact_profile":     None,   # filled by mail_adapter from ContactStore (memory.py)
        "entities":            None,   # filled by mail_adapter via spaCy NER
        "orchestrator_plan":   None,
        "intent_result":       None,   # filled by orchestrator (Classifier output)
        "classification":      None,
        "routing_decision":    None,
        "email_summary":       None,
        "similar_cases":       [],
        "draft_response":      None,
        "schedule_suggestion": None,
        "planned_actions":     None,   # filled by plan_actions (the LLM's tool plan)
        "human_decision":      "approve",  # auto-approve in demo mode
        "human_approved":      False,
        "final_response":      None,
        "escalated":           False,
        "action_executed":     False,
        "messages":            [],
    })


# Once the keyboard (stdin) reports EOF it stays closed for the rest of the run.
# On Windows, ending a multi-line edit with Ctrl+Z closes stdin permanently — so we
# remember that here and stop pretending to prompt for the remaining emails.
_input_closed = False


# ---------------------------------------------------------------------------
# Human-in-the-loop — show the draft + planned actions, ask what to do
# ---------------------------------------------------------------------------
def _prompt(text: str) -> str:
    """
    input() that returns "" and flags the keyboard as closed on EOF, so a piped or
    closed stdin never crashes the run — we just stop prompting from then on.
    """
    global _input_closed
    try:
        return input(text)
    except EOFError:
        _input_closed = True
        return ""


def _edit_reply(draft: str) -> str:
    """Let the human retype the reply (multi-line). Empty input keeps the draft."""
    print("  Reply — current text:")
    for line in (draft.splitlines() or [""]):
        print(f"      │ {line}")
    print("  Type a NEW reply below (finish with an empty line), or just press Enter to keep it:")
    lines = []
    while True:
        line = _prompt("      > ")
        if line == "" or _input_closed:
            break
        lines.append(line)
    new = "\n".join(lines).strip()
    print("    → reply kept" if not new else "    → reply replaced")
    return new or draft


def _fmt_dt(value: str) -> str:
    """Format an ISO timestamp for display as 'YYYY-MM-DD HH:MM' (no 'T', seconds, or tz)."""
    try:
        return datetime.fromisoformat(str(value)).strftime("%Y-%m-%d %H:%M")
    except (ValueError, TypeError):
        return str(value)[:16].replace("T", " ")   # fallback for odd/empty values


def _format_when(iso: str) -> str:
    """Turn an ISO timestamp into something readable, e.g. '2026-06-20 10:26 (in ~4h)'."""
    try:
        dt = datetime.fromisoformat(iso)
    except (ValueError, TypeError):
        return str(iso)
    secs = (dt - datetime.now(dt.tzinfo)).total_seconds()
    if secs < 0:
        rel = "in the past"
    elif secs < 3600:
        rel = f"in ~{int(secs // 60)} min"
    elif secs < 48 * 3600:
        rel = f"in ~{round(secs / 3600)}h"
    else:
        rel = f"in ~{round(secs / 86400)} days"
    return f"{dt.strftime('%Y-%m-%d %H:%M')} ({rel})"


def _parse_when(text: str, default_iso: str) -> str:
    """
    Turn easy human input into an ISO timestamp. Accepts:
      'in 2h' · 'in 30m' · 'in 3 days' · 'tomorrow' · '2026-06-21 09:00' · '2026-06-21'
    Empty input keeps the current time; anything unparseable keeps it too (with a note).
    """
    text = text.strip().lower()
    if not text:
        return default_iso
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)  # clean to the minute

    m = re.match(r"in\s+(\d+)\s*(m|min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days)\b", text)
    if m:
        n, unit = int(m.group(1)), m.group(2)
        if unit.startswith("m"):
            return (now + timedelta(minutes=n)).isoformat()
        if unit.startswith("h"):
            return (now + timedelta(hours=n)).isoformat()
        return (now + timedelta(days=n)).isoformat()

    if text == "tomorrow":
        return (now + timedelta(days=1)).isoformat()

    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc).isoformat()
        except ValueError:
            pass
    try:
        return datetime.fromisoformat(text).isoformat()   # already an ISO string
    except ValueError:
        print(f"      (couldn't read '{text}' — keeping the current time)")
        return default_iso


def _edit_plan(planned: list[dict]) -> list[dict]:
    """
    Walk the human through each planned action: change a value, keep it (Enter), or
    remove it. Returns the edited plan. send_email is always kept (its body comes
    from the edited reply).
    """
    edited = []
    for call in planned:
        name, args = call["name"], dict(call.get("args", {}))

        if name == "label_email":
            # Keep the model's label, and let the human ADD their own on top.
            cur = args.get("label", "")
            print(f"  Label — the model chose '{cur}' (kept).")
            extra = _prompt("      Add another label? (Enter to keep just this one): ").strip()
            edited.append({"name": name, "args": args})           # the model's label
            if extra:
                edited.append({"name": name, "args": {**args, "label": extra}})
                print(f"    → labels: '{cur}' + '{extra}'")
            else:
                print(f"    → label: '{cur}'")

        elif name == "create_follow_up_task":
            cur_time = args.get("due_time", "")
            print(f"  Follow-up — currently due {_format_when(cur_time)}.")
            ans = _prompt("      New time? e.g. 'in 2h', 'in 3 days', 'tomorrow', "
                          "'2026-06-21 09:00' (Enter to keep, 'none' to remove): ").strip()
            if ans.lower() == "none":
                print("    → follow-up removed")
                continue
            args["due_time"] = _parse_when(ans, cur_time)
            cur_note = args.get("description", "")
            print(f"  Follow-up note — currently '{cur_note}'.")
            new_note = _prompt("      New note (Enter to keep): ").strip()
            if new_note:
                args["description"] = new_note
            print(f"    → follow-up due {_format_when(args['due_time'])}")
            edited.append({"name": name, "args": args})

        elif name == "escalate_ticket":
            print("  Escalation — this ticket is set to ESCALATE to a human specialist.")
            if _prompt("      Keep escalation? (Enter to keep, or 'n' to remove): ").strip().lower() == "n":
                print("    → escalation removed")
                continue
            print("    → escalation kept")
            edited.append({"name": name, "args": args})

        else:  # send_email (and anything else) — keep as-is
            edited.append({"name": name, "args": args})

    return edited


def show_review_panel(result: dict) -> None:
    """
    Print the full review panel for one email so a reviewer has everything in one
    place: the ORIGINAL email (full body), inbound guardrail flags, the proposed
    actions, the FULL draft reply, and outbound guardrail flags.

    Shown in BOTH modes — interactive (before the prompt) and --auto (before the
    auto-approval) — so the email and the draft are always visible in the output.
    """
    from agent import describe_planned_actions
    from guardrails import flag_incoming_email, flag_risky_content

    draft   = str(result.get("draft_response", ""))
    planned = result.get("planned_actions") or []
    email   = result.get("raw_email") or {}
    summary = result.get("email_summary") or {}

    # 1) The original incoming email, in full.
    print("\n  ── INCOMING EMAIL " + "─" * 46)
    print(f"     From:    {email.get('from_address', '?')}")
    print(f"     Subject: {email.get('subject', '?')}")
    print("  " + "─" * 63)
    for line in (str(email.get("body", "")).splitlines() or [""]):
        print(f"     {line}")
    print("  " + "─" * 63)

    # 2) Inbound guardrail flags (injection / PII / distress).
    inbound = flag_incoming_email(f"{email.get('subject', '')} {email.get('body', '')}")
    if inbound:
        print("  🚩 INCOMING EMAIL FLAGS:")
        for w in inbound:
            print(f"       • {w}")
        print("  " + "─" * 63)

    # 2b) Thread summary (only produced for multi-message threads / long emails).
    if summary.get("summary"):
        print(f"\n  ── THREAD SUMMARY (sentiment: {summary.get('sentiment', '?')}) " + "─" * 28)
        print(f"     {summary['summary']}")
        for point in summary.get("key_points", []):
            print(f"       • {point}")
        print("  " + "─" * 63)

    # 3) The proposed actions.
    if planned:
        print("\n  ── PROPOSED ACTIONS (will run on approval) " + "─" * 21)
        for line in describe_planned_actions(planned):
            print(f"     • {line}")

    # 4) The full draft reply.
    print("\n  ── DRAFT REPLY (full) " + "─" * 42)
    for line in (draft.splitlines() or [""]):
        print(f"     {line}")
    print("  " + "─" * 63)

    # 5) Outbound guardrail flags (risky language in the draft).
    warnings = flag_risky_content(draft)
    if warnings:
        print("  ⚠  REVIEW CAREFULLY — the draft contains:")
        for w in warnings:
            print(f"       • {w}")
        print("  " + "─" * 63)


def ask_human(result: dict) -> dict:
    """
    Show the review panel (email + actions + draft + flags), then ask approve / edit
    / reject. Returns the state update to write back before resuming:
      approve → {"human_decision": "approve"}
      edit    → {"human_decision": "approve", "draft_response": ..., "planned_actions": ...}
      reject  → {"human_decision": "reject"}

    "edit" walks through EVERYTHING — the reply, the label, the follow-up schedule,
    and whether to escalate — pressing Enter at any prompt keeps the current value.
    If the keyboard closes (EOF), we auto-approve the rest instead of crashing.
    """
    global _input_closed

    if _input_closed:
        print("  ▶  (no keyboard input — auto-approving)")
        return {"human_decision": "approve"}

    show_review_panel(result)

    draft   = str(result.get("draft_response", ""))
    planned = result.get("planned_actions") or []

    # Loop until the human types a valid option. Anything that isn't a / e / r
    # (and isn't an empty Enter, which means "default to approve") prints an error
    # and asks again — instead of silently approving an unrecognised answer.
    while True:
        choice = _prompt("  Approve / Edit / Reject?  [a/e/r] (default a): ").strip().lower()
        if _input_closed:
            print("\n  ⚠  Keyboard input closed (EOF) — auto-approving this and all remaining emails.")
            return {"human_decision": "approve"}

        if choice in ("", "a", "approve"):
            print("  ✅ Approved.")
            return {"human_decision": "approve"}

        if choice in ("r", "reject"):
            print("  ❌ Rejected — nothing will be sent.")
            return {"human_decision": "reject"}

        if choice in ("e", "edit"):
            print("\n  ✏️  EDIT — press Enter at any prompt to keep the current value.\n")
            # dict (not dict[str, str]) so it can also hold the planned_actions list below.
            update: dict = {"human_decision": "approve", "draft_response": _edit_reply(draft)}
            if planned:
                print()
                update["planned_actions"] = _edit_plan(planned)
            print("  ✅ Edited and approved.")
            return update

        # Anything else is invalid — tell the human and ask again.
        print(f"  ✖  '{choice}' isn't a valid option. Please type 'a' (approve), "
              f"'e' (edit), or 'r' (reject).")


# ---------------------------------------------------------------------------
# Run one email through the full pipeline
# ---------------------------------------------------------------------------
def run_email(email: dict, interactive: bool = True) -> dict:
    # Each run needs a unique thread_id so MemorySaver keeps states separate.
    # (This is LangGraph's internal thread_id — distinct from the email thread_id.)
    config = cast(RunnableConfig, {"configurable": {"thread_id": str(uuid.uuid4())}})
    start  = time.time()

    # First invoke — runs nodes 1-6, then PAUSES before human_approval
    # (the graph was compiled with interrupt_before=["human_approval"]).
    result = app.invoke(make_state(email), config=config)

    # The graph is now parked. get_state(...).next tells us which node is waiting.
    paused = app.get_state(config).next
    if paused and "human_approval" in paused:
        if interactive:
            # Real human in the loop: show the panel and wait for a decision.
            update = ask_human(result)
        else:
            # Unattended batch mode: still show the full panel (so the email and
            # draft are visible in the output for review), then approve.
            show_review_panel(result)
            print("\n  ⏸  Auto-approving (--auto mode)")
            update = {"human_decision": "approve"}

        # Write the decision into the saved state, then resume from the checkpoint.
        app.update_state(config, update)
        result = app.invoke(None, config=config)  # None = resume, don't restart

    elapsed        = round((time.time() - start) * 1000)
    classification = result.get("classification") or {}   # a plain dict from triage
    plan           = result.get("orchestrator_plan") or {}
    intent_res     = result.get("intent_result")     or {}

    # Update metrics
    metrics.increment("emails.processed")
    if result.get("escalated"):
        metrics.increment("emails.escalated")
    if result.get("action_executed"):
        metrics.increment("emails.executed")
    metrics.record_latency("email.total", elapsed / 1000)

    log.info("email_complete", extra={"ctx": {
        "email_id":  email["id"],
        "intent":    intent_res.get("intent"),
        "priority":  plan.get("priority"),
        "category":  classification.get("category"),
        "urgency":   classification.get("urgency"),
        "escalated": bool(result.get("escalated")),
        "approved":  bool(result.get("human_approved")),
        "executed":  bool(result.get("action_executed")),
        "elapsed_ms": elapsed,
    }})

    # The column names show WHERE each value comes from:
    #   "(rules)" → the rule-based Classifier (text_analysis.py)
    #   "(LLM)"   → the LLM triage node (graph.py)
    return {
        "id":                 email["id"],
        "intent (rules)":     intent_res.get("intent", "?"),     # rule-based Classifier
        # % of the matched intent's keyword list that actually appeared in the email
        "kw match % (rules)": round(intent_res.get("keyword_coverage", 0.0) * 100),
        "priority (rules)":   plan.get("priority", "?"),         # from Classifier priority
        "category (LLM)":   classification.get("category", "ERROR"),
        "urgency (LLM)":    classification.get("urgency", "ERROR"),
        "escalated (LLM)":  "YES" if result.get("escalated")      else "no",
        "approved":         "YES" if result.get("human_approved") else "no",
        "executed":         "YES" if result.get("action_executed") else "no",
        "reply_len":        len(result.get("final_response") or ""),
        "ms":               elapsed,
    }


# ---------------------------------------------------------------------------
# Main — process all emails and print a results table
# ---------------------------------------------------------------------------
def main(interactive: bool = True):
    # Enable LangSmith tracing if configured in .env (before any LLM call runs).
    setup_tracing()

    mode = "INTERACTIVE — you approve/edit/reject each reply" if interactive \
           else "AUTO — every reply is auto-approved"
    print("=" * 65)
    print("  Email Triage System — Demo")
    print(f"  Processing {len(EMAILS)} threads from seed data")
    print(f"  Mode: {mode}")
    print("=" * 65)

    rows = []
    for i, email in enumerate(EMAILS, 1):
        print(f"\n{'─'*65}")
        print(f"[{i}/{len(EMAILS)}] {email['id']}: {email['subject'][:55]}")
        try:
            rows.append(run_email(email, interactive=interactive))
        except Exception as e:
            print(f"  ERROR: {e}")
            rows.append({
                "id": email["id"],
                "intent (rules)": "ERROR", "kw match % (rules)": 0, "priority (rules)": "ERROR",
                "category (LLM)": "ERROR", "urgency (LLM)": "ERROR", "escalated (LLM)": "?",
                "approved": "?", "executed": "?", "reply_len": 0, "ms": 0,
            })

    print_table("RESULTS", rows)

    # Output order: results → inbox → calendar → contact memory → metrics last.
    _print_inbox()
    _print_calendar()
    _print_contacts()
    metrics.log_summary()


def _print_inbox() -> None:
    """Print all emails as a table — seed emails newest-first, then sent replies."""
    rows = [
        {
            "id":      e["id"],
            "from":    e.get("from_address", "?"),
            "subject": e.get("subject", "?"),
            "labels":  ", ".join(e.get("labels", [])) or "—",
            "time":    _fmt_dt(e.get("timestamp", "")),   # friendly 'YYYY-MM-DD HH:MM'
        }
        for e in mail.list_inbox()
    ]
    print_table(f"Inbox ({mail.count()} emails)", rows)


def _print_calendar() -> None:
    """Print all calendar items as a table."""
    items = calendar.list_upcoming()
    rows = [
        {
            "id":    item["id"],
            "type":  item["type"],
            "title": item["title"],
            "due":   _fmt_dt(item.get("due_time") or item.get("start_time") or "?"),
            "email": item.get("email_id") or "—",
        }
        for item in items
    ]
    print_table(f"Calendar ({calendar.count()} item(s))", rows)


def _print_contacts() -> None:
    """Print the long-term contact memory (contacts.json) as a table."""
    people = contacts.all()
    rows = [
        {
            "email":    email[:30],
            "name":     profile.get("name", "—"),
            "vip":      "YES" if profile.get("vip") else "no",
            "category": profile.get("last_category", "—"),
            "facts":    len(profile.get("facts", [])),
            "last_seen": _fmt_dt(profile.get("last_seen", "")),
        }
        for email, profile in people.items()
    ]
    print_table(f"Contact Memory ({len(people)} contact(s))", rows)


if __name__ == "__main__":
    import sys
    # Interactive by default. Pass --auto for an unattended batch run.
    interactive_mode = "--auto" not in sys.argv
    main(interactive=interactive_mode)
