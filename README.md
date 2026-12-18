# Support Agent

A customer-support AI agent for an online store, built as a **LangGraph** state machine and served with **FastAPI**. It looks up orders, answers policy questions, starts returns **only after the customer confirms** (human-in-the-loop), remembers the conversation, and hands off to a person when needed.

![Chat with an approval step](docs/chat.png)

## What it does

| Customer says | Agent does |
| --- | --- |
| "¿Dónde está mi pedido A1002?" | `lookup_order` → status and tracking number |
| "¿Cuánto tarda el envío?" | `search_faq` → shipping policy |
| "Quiero devolver el A1001" | checks the 30-day window, then **pauses** and asks the customer to confirm; `create_return` runs only after approval |
| "Quiero devolver el A1003" (45 days ago) | explains why it can't, without asking for confirmation |
| "Quiero hablar con una persona" | `escalate_to_human` → creates a ticket |

## How it works

```
START ─► agent (LLM + tools) ──tool call──► tools ─┐
             ▲                                      │
             └──────────────────────────────────────┘
          no tool call ─► END

create_return ─► interrupt() ─► waits for POST /chat/{id}/approval ─► resumes with the decision
```

- **State machine, not a prompt loop.** `StateGraph` with an agent node and a `ToolNode`; `tools_condition` routes between them.
- **Human in the loop.** The return tool calls `interrupt()`. The graph is checkpointed and resumes with `Command(resume=…)` when the customer approves or rejects. Nothing changes before that.
- **Memory per conversation.** A checkpointer keeps each `thread_id`'s messages, so "I want a return" followed by "It's A1001" works.
- **Guardrails.** A recursion limit stops tool loops; business rules (return window, duplicate returns) live in the tools, not in the prompt; the system prompt forbids inventing data.
- **Any model.** `LLM_PROVIDER=anthropic` or `openai` uses a real LLM with tool calling. `offline` (default) uses a small deterministic model so the demo and the tests run without a key.

## Run it

```bash
pip install -r requirements-dev.txt
uvicorn agent.api:app --reload                     # offline model
LLM_PROVIDER=anthropic ANTHROPIC_API_KEY=... uvicorn agent.api:app
# open http://localhost:8000
```

Docker: `docker build -t support-agent . && docker run -p 8000:8000 support-agent`

## API

| Method | Path | Description |
| --- | --- | --- |
| POST | `/chat` | `{message, thread_id?}` → `{thread_id, reply, pending_approval?, tools_used}` |
| POST | `/chat/{thread_id}/approval` | `{approved: true \| false}` resumes a paused action |
| GET | `/chat/{thread_id}` | Conversation history |
| GET | `/` | Small chat page |

## Tests

```bash
pytest     # 15 tests
```

They run the real graph with the offline model: tool routing, the approval pause and resume (approve and reject), the return-window rule, memory across turns, thread isolation, escalation, the recursion guard against a misbehaving model, and the HTTP API.

## Possible next steps

- Persist checkpoints in PostgreSQL (`langgraph-checkpoint-postgres`)
- Evaluation set of real conversations scored automatically on each change
- Connect the tools to a real store API

## License

MIT
