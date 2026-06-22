"""
agent.py — the tool-USING agent, split into PLAN and EXECUTE.

The brief asks for a tool-using worker agent AND for every outgoing action to be
approved before execution. To satisfy both, we split the agent in two:

  1. plan_tool_calls()  — the LLM DECIDES which tools to call and with what
     arguments, but does NOT run them. This happens BEFORE the human-approval
     pause, so the human can see the proposed actions.
  2. run_planned_actions() — runs the APPROVED tool calls. This happens AFTER
     approval. No new decision is made here; we just carry out the plan.

So the model still chooses the tools (genuine tool use), but nothing leaves the
building until the human has approved the plan.

How LangChain tool-calling works (used in step 1):
  - llm.bind_tools([...]) gives the model the tools + their JSON schemas (built
    automatically from each @tool's signature and docstring in adapters.py).
  - model.invoke(...) returns an AIMessage whose .tool_calls is the list of tools
    the model wants to run, each with arguments.
"""

from langchain_core.messages import SystemMessage, HumanMessage

from adapters import send_email, label_email, create_follow_up_task, escalate_ticket

# Every action tool, keyed by name, so we can look one up when executing the plan.
_TOOLS_BY_NAME = {
    t.name: t for t in (send_email, label_email, create_follow_up_task, escalate_ticket)
}


# ===========================================================================
# STEP 1 — PLAN (before the human-approval pause): the LLM chooses the tools
# ===========================================================================

def plan_tool_calls(llm, email: dict, reply: str, category: str,
                    escalate: bool, follow_up_time: str | None) -> list[dict]:
    """
    Ask the LLM which tools to call (and with what arguments) — but DON'T run them.
    Returns a plain list of planned calls: [{"name": ..., "args": {...}}, ...].
    The human reviews this plan before anything executes.
    """
    thread_id = email.get("thread_id") or email["id"]

    # Give the model ONLY the tools that apply to this email, so it can't plan a
    # spurious action (e.g. a follow-up when none is needed).
    available = [send_email, label_email]
    if follow_up_time:
        available.append(create_follow_up_task)
    if escalate:
        available.append(escalate_ticket)

    # Describe ONLY the tools that apply (matching `available`), each with guidance
    # for its arguments. Listing them dynamically keeps the boolean flags out of the
    # prompt text — previously interpolating "{escalate}" sometimes made the model
    # copy the word "True" into the escalation reason.
    tool_lines = [
        f'- send_email — send the reply. to="{email["from_address"]}", '
        f'thread_id="{thread_id}", subject = "Re: {email.get("subject", "")}", '
        f'body = the reply text below.',
        f'- label_email — add the label "{category}" to email_id "{email["id"]}".',
    ]
    if follow_up_time:
        tool_lines.append(
            f'- create_follow_up_task — email_id="{email["id"]}", due_time="{follow_up_time}", '
            f'description = a short phrase naming the follow-up task.')
    if escalate:
        tool_lines.append(
            f'- escalate_ticket — escalate to a human agent. ticket_id="{email["id"]}", '
            f'reason = a SHORT phrase explaining why this needs a human, based on the '
            f'customer\'s issue (never just "true").')

    instructions = (
        "Plan the actions for this APPROVED reply by calling the matching tools. "
        "Call EVERY tool listed below, with correct arguments:\n\n"
        + "\n".join(tool_lines)
        + f"\n\nReply text:\n{reply}"
    )

    model_with_tools = llm.bind_tools(available)
    ai_message = model_with_tools.invoke([
        SystemMessage(content="You plan email actions by calling tools. Call each tool "
                              "that applies, with correct arguments. Only make tool calls."),
        HumanMessage(content=instructions),
    ])

    if ai_message.tool_calls:
        # Keep just name + args (drop LangChain's internal id) — plain JSON, so it
        # serializes cleanly into the checkpoint across the approval pause.
        planned = [{"name": c["name"], "args": c["args"]} for c in ai_message.tool_calls]
        _fix_escalation_reason(planned, email, category)   # safety net (see below)
        return planned

    # Fallback: some local models don't emit tool calls — build the plan ourselves.
    print("   ⚠  Model returned no tool calls — building the plan directly.")
    return _plan_directly(email, category, escalate, follow_up_time)


def _fix_escalation_reason(planned: list[dict], email: dict, category: str) -> None:
    """
    Guarantee escalate_ticket has a meaningful reason. The LLM occasionally passes a
    useless value (e.g. the literal "True", or leaves it blank); we replace those with
    a short reason built from the email so the escalation is always readable. Edits the
    planned list in place.
    """
    for call in planned:
        if call.get("name") != "escalate_ticket":
            continue
        reason = str(call.setdefault("args", {}).get("reason", "")).strip()
        if not reason or reason.lower() in ("true", "false", "none", "escalate"):
            call["args"]["reason"] = f"{category} requires human review: {email.get('subject', '')[:60]}"


def _plan_directly(email: dict, category: str, escalate: bool,
                   follow_up_time: str | None) -> list[dict]:
    """Fallback plan (same tools, arguments chosen by us) if the model didn't call tools."""
    thread_id = email.get("thread_id") or email["id"]
    plan = [
        {"name": "send_email",
         "args": {"to": email["from_address"], "subject": "", "body": "", "thread_id": thread_id}},
        {"name": "label_email",
         "args": {"email_id": email["id"], "label": category}},
    ]
    if follow_up_time:
        plan.append({"name": "create_follow_up_task",
                     "args": {"email_id": email["id"],
                              "description": f"Follow up: {email.get('subject', 'email')}",
                              "due_time": follow_up_time}})
    if escalate:
        plan.append({"name": "escalate_ticket",
                     "args": {"ticket_id": email["id"], "reason": "Flagged for escalation"}})
    return plan


def describe_planned_actions(planned: list[dict]) -> list[str]:
    """
    Short, human-readable lines describing the plan, shown at the approval step.
    send_email points to the full reply (shown in the DRAFT REPLY box) rather than
    repeating a truncated copy here.
    """
    lines = []
    for call in planned:
        name, args = call["name"], call.get("args", {})
        if name == "send_email":
            lines.append(f"send_email          → to {args.get('to', '?')}  (sends the draft below)")
        elif name == "label_email":
            lines.append(f"label_email         → '{args.get('label', '?')}'")
        elif name == "create_follow_up_task":
            lines.append(f"create_follow_up_task → due {str(args.get('due_time', '?'))[:16].replace('T', ' ')}")
        elif name == "escalate_ticket":
            lines.append(f"escalate_ticket     → {str(args.get('reason', '?'))[:50]}")
        else:
            lines.append(name)
    return lines


# ===========================================================================
# STEP 2 — EXECUTE (after approval): run the approved plan
# ===========================================================================

def run_planned_actions(planned: list[dict], final_reply: str) -> list[str]:
    """
    Run the APPROVED tool calls. For send_email we swap in the final (possibly
    human-edited) reply as the body, so edits made at the approval step are honoured.
    Returns the list of tool names that ran.
    """
    called = []
    for call in planned:
        tool = _TOOLS_BY_NAME.get(call["name"])
        if tool is None:
            continue   # an unknown tool name — ignore it

        args = dict(call["args"])           # copy so we don't mutate the stored plan
        if call["name"] == "send_email":
            args["body"] = final_reply      # honour any human edit to the reply

        result = tool.invoke(args)
        called.append(call["name"])
        print(f"🔧  ran {call['name']}({args})  ⇒  {result}")
    return called
