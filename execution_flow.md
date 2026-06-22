# Execution Flow — one email, end to end

This is the **runtime** view (what actually happens when an email is processed),
as opposed to `Architecture diagram.png` which shows the static structure.

The key idea is the **two-phase run** around the human-approval pause:

1. **`invoke(state)`** runs the graph from the start and **stops** just before
   `human_approval` (`interrupt_before`). The checkpointer saves the full state.
2. A human reviews the draft + planned actions and decides **approve / edit / reject**.
3. **`invoke(None)`** **resumes** from the saved checkpoint and runs the last nodes.

Conditional nodes (`summarize`, `schedule`) are always *visited* but **early-return**
(no-op) when the orchestrator didn't request them — shown below as decision diamonds.

```mermaid
flowchart TD
    Start([python run.py]) --> Load[Load seed emails]
    Load --> Loop{More emails?}
    Loop -->|no| Metrics[Print metrics<br/>+ contact table]
    Metrics --> Done([End])

    Loop -->|yes| Invoke1[["invoke(state)<br/>run graph until the pause"]]
    Invoke1 --> N1

    subgraph PHASE1 ["PHASE 1 — automated pre-processing (runs to the pause)"]
        direction TB
        N1["1. mail_adapter<br/>normalise · recall contact profile · extract entities<br/>🚩 INBOUND guardrail (injection / PII / distress)"]
        N2["2. orchestrator<br/>rule-based classify · select which workers run"]
        N3["3. triage (LLM)<br/>category · urgency · confidence<br/>retrieve top-3 similar cases from ChromaDB"]
        D4{summarize<br/>requested?}
        N4["4. summarize (LLM)<br/>condense the whole thread (all messages)"]
        N5["5. draft_reply (LLM)<br/>write reply using past cases + summary + contact + entities"]
        D6{schedule<br/>requested?}
        N6["6. schedule (rule-based)<br/>follow-up time by urgency"]
        N7["7. plan_actions (tool-using agent — PLAN ONLY)<br/>LLM chooses tools + arguments; does NOT run them"]

        N1 --> N2 --> N3 --> D4
        D4 -->|yes| N4 --> N5
        D4 -->|no — skip| N5
        N5 --> D6
        D6 -->|yes| N6 --> N7
        D6 -->|no — skip| N7
    end

    N7 --> Pause[/"⏸ PAUSE — interrupt_before human_approval<br/>checkpoint saved"/]

    Pause --> Panel["show_review_panel<br/>incoming email · inbound flags · thread summary<br/>proposed actions · FULL draft · 🚩 OUTBOUND guardrail"]
    Panel --> Decision{"Human decision<br/>[a / e / r]"}

    Decision -->|Edit| Edit["edit reply / label /<br/>schedule / escalation"]
    Edit --> Approve
    Decision -->|Approve| Approve["update_state:<br/>human_decision = approve"]
    Decision -->|Reject| Reject["update_state:<br/>human_decision = reject"]

    Approve --> Invoke2[["invoke(None)<br/>resume from checkpoint"]]
    Reject --> Invoke2
    Invoke2 --> N8

    subgraph PHASE2 ["PHASE 2 — resume after the human decision"]
        direction TB
        N8{"8. human_approval<br/>approved?"}
        N9["9. execute_action<br/>run approved plan: send_email · label · follow-up · escalate<br/>then save case to ChromaDB + update contact memory"]
        Skip["skip — nothing is sent"]
        N8 -->|approve / edit| N9
        N8 -->|reject| Skip
    end

    N9 --> Loop
    Skip --> Loop
```

## How to view / export it
- **VS Code**: open this file in the Markdown preview (the Mermaid block renders inline).
- **Browser / PNG**: paste the ` ```mermaid ` block into <https://mermaid.live> and export PNG/SVG.
- **GitHub**: renders automatically in the repo view.
