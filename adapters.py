"""
adapters.py — the fake "outside world" the system talks to.

An *adapter* hides HOW something works behind simple methods. The rest of the
code only calls list_inbox(), send_reply(), create_reminder() etc. — so to use a
real Gmail / Google Calendar later, you'd swap the classes here and nothing else
changes.

This file contains:
  - MailAdapter      — an in-memory inbox (read / search / label / send)
  - CalendarAdapter  — an in-memory list of reminders and events
  - shared singletons: mail, calendar, contacts (everyone imports these)
  - @tool functions  — LangChain tools that wrap the adapters (structured JSON I/O)

The sample inbox data lives separately in seed_emails.py (imported below).
"""

import json
import uuid
from datetime import datetime, timezone
from typing import Optional

from langchain_core.tools import tool

from memory import ContactStore   # long-term contact memory lives in memory.py
from seed_emails import SEED_EMAILS   # the sample inbox data lives in seed_emails.py


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _make_id(prefix: str) -> str:
    """Generate a short random ID like 'REPLY-A1B2C3D4'. (uuid4 → 8 hex chars, upper-cased.)"""
    return f"{prefix}-{uuid.uuid4().hex[:8].upper()}"


def _sort_key(item: dict) -> str:
    """Time string used to sort calendar items: reminders by due_time, events by start_time."""
    if item.get("due_time"):
        return item["due_time"]
    if item.get("start_time"):
        return item["start_time"]
    return ""


# ===========================================================================
# MailAdapter — an in-memory email inbox (emails are plain dicts)
# ===========================================================================

class MailAdapter:
    def __init__(self, seed_emails: list[dict] | None = None):
        # Copy the seed list so we never mutate the original SEED_EMAILS.
        self._emails: list[dict] = list(seed_emails) if seed_emails else []

    # ---- Reading ----
    def list_inbox(self, limit: int = 20) -> list[dict]:
        """Return the most recent emails, newest first."""
        # ISO 8601 timestamps sort correctly as plain text.
        all_emails = sorted(self._emails, key=lambda e: e["timestamp"], reverse=True)
        return all_emails[:limit]

    def get_email(self, email_id: str) -> Optional[dict]:
        """Fetch one email by ID, or None if it doesn't exist."""
        for email in self._emails:
            if email["id"] == email_id:
                return email
        return None

    def get_thread(self, thread_id: str) -> list[dict]:
        """Return all emails sharing a thread_id, oldest message first."""
        thread_emails = [e for e in self._emails if e.get("thread_id") == thread_id]
        thread_emails.sort(key=lambda e: e["timestamp"])
        return thread_emails

    def search(self, query: str) -> list[dict]:
        """Return all emails whose subject or body contains the query (case-insensitive)."""
        q = query.lower()
        results = []
        for email in self._emails:
            if q in email.get("subject", "").lower() or q in email.get("body", "").lower():
                results.append(email)
        return results

    # ---- Labelling ----
    def label_email(self, email_id: str, label: str) -> bool:
        """Attach a label to an email. Returns True if found, False otherwise."""
        email = self.get_email(email_id)
        if email is None:
            return False
        if "labels" not in email:
            email["labels"] = []
        if label not in email["labels"]:        # avoid duplicates
            email["labels"].append(label)
        return True

    # ---- Writing ----
    def send_reply(self, thread_id: str, body: str,
                   from_address: str = "support@company.com") -> dict:
        """
        Reply to an existing conversation THREAD and return the new reply email.

        A thread is one back-and-forth conversation: every message in it shares the
        same thread_id. We find the thread, reply to whoever started it, and give
        the reply the SAME thread_id so it joins the conversation.
        """
        # get_thread sorts oldest-first, so thread[0] is the original message.
        thread = self.get_thread(thread_id)

        # If the thread is empty the thread_id is wrong. Fail loudly rather than
        # invent a reply to a fake address (which would silently hide the bug).
        if not thread:
            raise ValueError(
                f"Cannot send reply: no email found for thread_id '{thread_id}'. "
                f"send_reply only replies to threads that already exist."
            )

        original   = thread[0]
        to_address = original["from_address"]   # reply to whoever emailed us

        # Keep the subject consistent, prefixed with "Re: " (but don't stack "Re: Re: ").
        original_subject = original["subject"]
        subject = original_subject if original_subject.startswith("Re: ") else "Re: " + original_subject

        reply = {
            "id":           _make_id("REPLY"),
            "thread_id":    thread_id,   # ← same id → joins the same conversation
            "from_address": from_address,
            "to_address":   to_address,
            "subject":      subject,
            "body":         body,
            "timestamp":    datetime.now(timezone.utc).isoformat(),
            "customer_id":  original.get("customer_id"),
            "labels":       ["sent"],
        }
        self._emails.append(reply)
        return reply

    def add_email(self, email: dict) -> dict:
        """Add a complete, ready-made email dict (a brand-new message, not a reply)."""
        self._emails.append(email)
        return email

    def count(self) -> int:
        return len(self._emails)


# ===========================================================================
# CalendarAdapter — an in-memory list of reminders and events
# ===========================================================================

class CalendarAdapter:
    def __init__(self) -> None:
        # One flat list; each item has a "type" field ("reminder" or "event").
        self._items: list[dict] = []

    def create_reminder(self, title: str, due_time: str,
                        email_id: str = "", notes: str = "") -> dict:
        """Schedule a follow-up reminder (due_time is an ISO 8601 string) and return it."""
        item = {
            "id":         _make_id("REM"),
            "type":       "reminder",
            "title":      title,
            "due_time":   due_time,
            "email_id":   email_id,        # which email triggered this
            "notes":      notes,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "done":       False,
        }
        self._items.append(item)
        return item

    def create_event(self, title: str, start_time: str, end_time: str,
                    attendees: Optional[list[str]] = None, notes: str = "") -> dict:
        """Create a calendar event (e.g. a scheduled support call) and return it."""
        if attendees is None:
            attendees = []   # so the dict always has the key
        item = {
            "id":         _make_id("EVT"),
            "type":       "event",
            "title":      title,
            "start_time": start_time,
            "end_time":   end_time,
            "attendees":  attendees,
            "notes":      notes,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self._items.append(item)
        return item

    def list_upcoming(self, limit: int = 10) -> list[dict]:
        """Return the next N not-yet-done items, soonest first."""
        pending = [i for i in self._items if not i.get("done")]
        pending.sort(key=_sort_key)
        return pending[:limit]

    def mark_done(self, item_id: str) -> bool:
        """Mark a reminder completed. Returns True if found, False otherwise."""
        for item in self._items:
            if item["id"] == item_id:
                item["done"] = True
                return True
        return False

    def count(self) -> int:
        return len(self._items)


# ===========================================================================
# Shared singletons — created once, imported everywhere
#
# Every part of the system uses these SAME objects, so they all see the same
# inbox, calendar, and contact memory.
# ===========================================================================

mail     = MailAdapter(SEED_EMAILS)   # inbox pre-loaded with the seed emails
calendar = CalendarAdapter()          # empty calendar; reminders added at runtime
contacts = ContactStore()             # long-term JSON memory (memory/contacts.json)


# ===========================================================================
# @tool functions — actions exposed to a LangChain agent.
#
# Each is a thin wrapper around an adapter and returns a JSON string (structured
# I/O). The docstring is the description the LLM would see when choosing a tool.
# ===========================================================================

@tool
def fetch_customer_history(customer_email: str) -> str:
    """Fetch past emails from a customer by their email address."""
    emails = mail.search(customer_email)
    if not emails:
        return json.dumps({"found": 0, "emails": []})
    # Return summaries (subject + timestamp), not full bodies, to keep prompts short.
    return json.dumps({
        "found": len(emails),
        "emails": [
            {"id": e["id"], "subject": e["subject"],
             "timestamp": e["timestamp"], "labels": e.get("labels", [])}
            for e in emails
        ],
    })


@tool
def send_email(to: str, body: str, subject: str = "", thread_id: str = "") -> str:
    """Send an email reply. Supply thread_id to reply inside an existing thread.

    subject is OPTIONAL: for a thread reply, send_reply derives the subject from the
    original message (prefixed "Re: ") and ignores this argument, so the model omitting
    it is harmless. It's only used as a fallback for a brand-new (non-thread) email.
    """
    if thread_id:
        reply = mail.send_reply(thread_id=thread_id, body=body)
    else:
        # Brand-new outgoing email: build it, then hand it to add_email().
        reply = {
            "id":           f"SENT-{uuid.uuid4().hex[:8].upper()}",
            "thread_id":    f"THREAD-{uuid.uuid4().hex[:8].upper()}",
            "from_address": "support@company.com",
            "to_address":   to,
            "subject":      subject or "(no subject)",
            "body":         body,
            "timestamp":    datetime.now(timezone.utc).isoformat(),
            "labels":       ["sent"],
        }
        mail.add_email(reply)

    return json.dumps({
        "status":  "sent",
        "id":      reply["id"],
        "to":      reply.get("to_address", to),
        "subject": reply.get("subject", subject),
    })


@tool
def label_email(email_id: str, label: str) -> str:
    """Add a label to an email, e.g. 'urgent', 'billing', 'resolved'."""
    if mail.label_email(email_id, label):
        return json.dumps({"status": "ok", "email_id": email_id, "label": label})
    return json.dumps({"status": "not_found", "email_id": email_id})


@tool
def create_follow_up_task(email_id: str, description: str, due_time: str) -> str:
    """Create a follow-up reminder for an email."""
    reminder = calendar.create_reminder(title=description, due_time=due_time, email_id=email_id)
    return json.dumps({"status": "created", "reminder_id": reminder["id"], "due": due_time})


@tool
def get_contact_profile(email_address: str) -> str:
    """Look up what we already know about a contact (name, VIP status, preferences, facts)."""
    profile = contacts.get(email_address)
    if not profile:
        return json.dumps({"found": False, "email": email_address})
    return json.dumps({"found": True, "email": email_address, "profile": profile})


@tool
def escalate_ticket(ticket_id: str, reason: str) -> str:
    """Escalate a ticket to a human agent for review."""
    # STUB — in production this would open a Zendesk/Jira ticket.
    return json.dumps({
        "status":        "escalated",
        "escalation_id": f"ESC-{uuid.uuid4().hex[:6].upper()}",
        "ticket_id":     ticket_id,
        "assigned_to":   "tier-2-support",
    })
