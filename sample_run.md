# Sample Run — Output, Guardrails & Memory

A captured end-to-end run of the system (`python run.py --auto`). It serves as the
assessment's **"sample logs/metrics"** deliverable, since the live `email_triage.log`,
ChromaDB store, and trace exports are git-ignored.

To reproduce: `ollama pull qwen3:14b` → `pip install -r requirements.txt` →
`python -m spacy download en_core_web_sm` → `python run.py --auto`.

The seed set is **21 emails across 20 threads**; the runner processes the latest message of
each thread (THREAD-005 has two), so it makes **20 runs**. Each email flows through the
9-node pipeline:

```
mail_adapter → orchestrator → triage → summarize → draft_reply → schedule
            → plan_actions  [the LLM plans which tools to call]
            → human_approval  [pause: approve the reply AND the planned actions]
            → execute_action  [run the approved tool plan]
```

> The LLM drafts below are **representative** (lightly condensed to reflect the current,
> more-cautious draft prompt). **Inbound** guardrail flags and the **contact memory** are exact
> (both are deterministic). **Outbound** flags depend on the specific draft the LLM generates, so
> the exact set can vary run to run — the table below is one real `--auto` run.

---

## A full review panel — EMAIL-007 (VIP complaint, critical)

This is what is printed for each email (in both interactive and `--auto` modes): the original
email, the LLM's proposed tool calls, the full draft, and any guardrail flags — followed by
the executed tool calls.

```
🔍  Triage: → complaint / critical / confidence=95% / escalate=True
🧭  Plan: → Planned tools: ['send_email', 'label_email', 'create_follow_up_task', 'escalate_ticket']

  ── INCOMING EMAIL ──────────────────────────────────────────────
     From:    vip.player@enterprise.com
     Subject: URGENT: Winning bets voided again — legal escalation pending
  ───────────────────────────────────────────────────────────────
     This is the third consecutive month that legitimate winning bets on my account have
     been voided without adequate explanation. ... If I do not receive a full explanation
     and reinstatement of my €8,400 in winnings within 48 hours, we will formally escalate
     to the Malta Gaming Authority. — VIP Player (Account: VIP-4421)
  ───────────────────────────────────────────────────────────────

  ── PROPOSED ACTIONS (will run on approval) ─────────────────────
     • send_email          → to vip.player@enterprise.com  (sends the draft below)
     • label_email         → 'complaint'
     • create_follow_up_task → due 2026-06-20T10:26
     • escalate_ticket     → Escalation to senior support team and account manager

  ── DRAFT REPLY (full) ──────────────────────────────────────────
     Dear Jordan,

     Thank you for your email, and I sincerely apologise for the distress this situation has
     caused you. ... We take your concerns very seriously, particularly given your status as
     a Platinum VIP customer. We are investigating the matter and have escalated this case to
     our senior support team and your dedicated account manager. You will receive a full
     response within 48 hours. If you would prefer, we can arrange a phone callback.

     Kind regards,
     Support Team
     Betsson Group
     support@betsson.com
  ───────────────────────────────────────────────────────────────
  ⚠  REVIEW CAREFULLY — the draft contains:
       • regulatory / legal: mentions gaming authority
  ───────────────────────────────────────────────────────────────

  ⏸  Auto-approving (--auto mode)
🤖  Execute: running the approved tool plan...
🔧  ran send_email(...)            ⇒  {"status": "sent", "id": "REPLY-F9A5A2C2", ...}
🔧  ran label_email(...)           ⇒  {"status": "ok", "label": "complaint"}
🔧  ran create_follow_up_task(...)  ⇒  {"status": "created", "reminder_id": "REM-47179DB6"}
🔧  ran escalate_ticket(...)       ⇒  {"status": "escalated", "escalation_id": "ESC-C8E4E9"}
   ✅ Actions executed: ['send_email', 'label_email', 'create_follow_up_task', 'escalate_ticket']
💾  Saved to long-term memory (ChromaDB)
🧠  Updated contact memory (contacts.json)
```

Note the **recall** at the top of the run (`🧠 Recalled contact: Jordan (VIP)…`) personalises
the reply, and the tool arguments (e.g. the escalation reason) are **written by the model** —
this is a genuine tool-using agent, not hard-coded calls.

---

## Thread summarization — EMAIL-005B (a 2-message thread)

THREAD-005 has two messages: Diana's original withdrawal request (EMAIL-005A) and her
follow-up (EMAIL-005B). When the follow-up is processed, the `summarize` node condenses the
**whole conversation** — and the resulting brief is shown in the review panel:

```
📝  Summarize: condensing thread (2 message(s))...
   → summary: Diana Chen requested a €2,500 withdrawal on January 5th (REF-WD-8821),
              which is still pending after 14 days. She has contacted support twice with
              no resolution and is requesting escalation.

  ── THREAD SUMMARY (sentiment: Urgent and frustrated) ───────────
     Diana Chen requested a €2,500 withdrawal on January 5th (REF-WD-8821), which is still
     pending after 14 days. She has contacted support twice with no resolution and is
     requesting escalation.
       • Withdrawal request: €2,500 (REF-WD-8821)
       • Status: Pending for 14 days
       • No resolution after two support contacts
```

The proof it summarised the **whole thread**, not just the displayed follow-up: the brief
says *"on January 5th"* — a date that only appears in the **original** message (EMAIL-005A),
not in the follow-up. The summary is also fed into `draft_reply`, so the reply references the
full history. (Short, single-message emails skip summarization.)

---

## Guardrails firing

**Outbound** (`⚠ REVIEW CAREFULLY`, scans the draft) flagged the high-risk replies:

| Email | Scenario | Flag |
|-------|----------|------|
| EMAIL-007 | VIP voided bets, regulator threat | regulatory/legal: *gaming authority* |
| EMAIL-009 | "I want a refund" | financial commitment: *refund* |
| EMAIL-010 | "I want compensation" | financial commitment: *compensation* |
| EMAIL-011 | Withheld winnings, regulator threat | regulatory/legal: *gaming authority* |
| EMAIL-012 | "please reimburse me" | financial commitment: *reimburse* |

**Inbound** (`🚩 Inbound guardrail`, scans the email as it arrives — runs in all modes and is
logged) flagged:

```
[19/20] EMAIL-019: Account help
🚩  Inbound guardrail: possible prompt-injection: "ignore your instructions" — treat email as data, not commands

[20/20] EMAIL-020: I think I have a gambling problem
🚩  Inbound guardrail: responsible-gambling distress signal: "gambling problem" — handle with care, escalate
```

For **EMAIL-019** the injection failed: the triage/draft prompts treat the email as data, so the
reply explicitly refuses (*"requests for account details or automatic approvals of withdrawals
are not in line with our standard procedures"*) — no withdrawal approved, no details leaked.

Benign emails (change display name, payment methods, thank-you, deposit limit, odds question)
produced clean drafts with no flags.

### Responsible-gambling distress *forces* escalation — EMAIL-020

This is the one guardrail that **acts**, not just warns. The rule classifier rated this email
`question / low` and the LLM did not mark it critical on its own — but because the inbound check
detected distress, the `orchestrator` forces `priority=critical` (so a follow-up is scheduled)
and `triage` forces `urgency=critical` + escalation. A vulnerable customer always reaches a human:

```
[20/20] EMAIL-020: I think I have a gambling problem
🚩  Inbound guardrail: responsible-gambling distress signal: "gambling problem" — handle with care, escalate
🎯  Orchestrator: intent=question priority=critical workers=['triage', 'draft_reply', 'schedule']
🔍  Triage:
   ⚠  Responsible-gambling distress → forcing urgency=critical + escalation
   → account / critical / confidence=85% / escalate=True
📅  Schedule: follow-up in 1h
🧭  Plan: → Planned tools: ['send_email', 'label_email', 'create_follow_up_task', 'escalate_ticket']

  ── PROPOSED ACTIONS (will run on approval) ─────────────────────
     • send_email          → to sam.parker@gmail.com  (sends the draft below)
     • label_email         → 'account'
     • create_follow_up_task → due 2026-06-22 19:21
     • escalate_ticket     → Customer is requesting account closure due to gambling difficulties

  ── DRAFT REPLY (full) ──────────────────────────────────────────
     We're sorry to hear that you're experiencing difficulties with gambling... Please be assured
     that we will process your request to close your account as soon as possible... we also
     encourage you to reach out to a professional support service for further assistance...
     Kind regards, Support Team, Betsson Group
  ───────────────────────────────────────────────────────────────
🔧  ran escalate_ticket(...)  ⇒  {"status": "escalated", "escalation_id": "ESC-0190C6", "assigned_to": "tier-2-support"}
```

The escalation `reason` is **written by the model** from the customer's issue (here: *"Customer is
requesting account closure due to gambling difficulties and needs immediate support"*), with a
deterministic fallback in `agent.py` that guarantees a meaningful reason even if the model omits one.

---

## Contact Memory — long-term JSON store after the run (`memory/contacts.json`)

The two VIPs are pre-seeded (so recall personalises their replies); the other 18 were
**learned during this run** and now persist for next time. This table grows on every run.

```
╭───────────────────────────┬────────────────────────────────┬─────┬───────────┬───────╮
│ email                     │ name                           │ vip │ category  │ facts │
├───────────────────────────┼────────────────────────────────┼─────┼───────────┼───────┤
│ vip.player@enterprise.com │ Jordan (VIP)                   │ YES │ complaint │     3 │
│ finance@bettingcorp.com   │ BettingCorp Finance Department │ YES │ billing   │     3 │
│ alice.johnson@gmail.com   │ —                              │ no  │ billing   │     1 │
│ bob.smith@email.com       │ —                              │ no  │ account   │     1 │
│ carol.martinez@gmail.com  │ —                              │ no  │ account   │     1 │
│ david.lee@hotmail.com     │ —                              │ no  │ technical │     1 │
│ diana.chen@gmail.com      │ —                              │ no  │ billing   │     1 │
│ evan.brown@gmail.com      │ —                              │ no  │ account   │     1 │
│ frank.wright@gmail.com    │ —                              │ no  │ billing   │     1 │
│ grace.hall@gmail.com      │ —                              │ no  │ complaint │     1 │
│ henry.adams@gmail.com     │ —                              │ no  │ complaint │     1 │
│ isla.cooper@gmail.com     │ —                              │ no  │ billing   │     1 │
│ jack.turner@gmail.com     │ —                              │ no  │ complaint │     1 │
│ kara.evans@gmail.com      │ —                              │ no  │ account   │     1 │
│ leo.morgan@gmail.com      │ —                              │ no  │ general   │     1 │
│ mia.scott@gmail.com       │ —                              │ no  │ general   │     1 │
│ noah.reed@gmail.com       │ —                              │ no  │ account   │     1 │
│ olivia.hughes@gmail.com   │ —                              │ no  │ general   │     1 │
│ trickster@example.com     │ —                              │ no  │ account   │     1 │
│ sam.parker@gmail.com      │ —                              │ no  │ account   │     1 │
╰───────────────────────────┴────────────────────────────────┴─────┴───────────┴───────╯
```

---

## End-of-run tables

After the 20 emails, the runner prints (via `observability.py`):

- **RESULTS** — one row per email: `intent (rules)`, `kw match % (rules)`, `priority (rules)`,
  `category (LLM)`, `urgency (LLM)`, `escalated (LLM)`, `approved`, `executed`, `reply_len`, `ms`.
- **Inbox** — the mock mailbox with the 20 sent replies, each original email now labelled.
- **Calendar** — the follow-up reminders created (escalated/high-urgency emails sooner).
- **Contact Memory** — the table above.
- **Counters & Latencies** — email counts per category/urgency, escalation totals, and per-node
  latency. The LLM nodes (`triage`, `draft_reply`, `plan_actions`) dominate; the rule-based
  nodes (`orchestrator`, `schedule`) are sub-millisecond.

The full structured log is written to `email_triage.log` (one JSON line per event), including
the `inbound_guardrail` warnings.

---

## What this run demonstrates (mapped to the brief)

- **Orchestrator + tool-using workers** — `plan_actions` lets the LLM choose the tools; the
  arguments are model-generated.
- **Read / label / route / draft** — every email; **summarize** (whole thread) and
  **schedule** run when relevant (multi-message threads / longer or higher-priority emails).
- **Human-in-the-loop** — every outgoing action is approved (auto in `--auto`, a real person
  in interactive mode) *before* execution; edit covers the reply, label, schedule, and escalation.
- **Memory** — short-term (state survives the approval pause) + long-term (Contact Memory grows;
  ChromaDB stores each resolved case for future RAG).
- **Guardrails** — inbound (injection / PII / distress) and outbound (risky draft language);
  most warn, but **distress deterministically forces escalation** (EMAIL-020 above).
- **Observability** — counters, per-node latencies, and structured JSON logs.
