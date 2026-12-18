"""HTTP API around the agent: chat turns, approvals for pending actions, and conversation history."""

from __future__ import annotations

import os
import uuid
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from langgraph.types import Command
from pydantic import BaseModel, Field

from agent.graph import build_graph
from agent.models import make_model
from agent.shop import Shop

app = FastAPI(title="Support Agent", version="1.0.0")
MAX_STEPS = 12  # guardrail: a turn can't loop through tools forever


@lru_cache
def get_shop() -> Shop:
    return Shop.demo()


@lru_cache
def get_graph():
    model = make_model(os.environ.get("LLM_PROVIDER", "offline"), os.environ.get("LLM_MODEL", ""))
    return build_graph(model, get_shop())


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    thread_id: str | None = None


class ApprovalIn(BaseModel):
    approved: bool


class ChatOut(BaseModel):
    thread_id: str
    reply: str | None
    pending_approval: dict | None = None
    tools_used: list[str] = []


def _run(thread_id: str, payload) -> ChatOut:
    graph = get_graph()
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": MAX_STEPS}
    before = len(graph.get_state(config).values.get("messages", [])) if graph.get_state(config).values else 0
    try:
        result = graph.invoke(payload, config)
    except GraphRecursionError:
        return ChatOut(thread_id=thread_id, reply="Sorry, I couldn't solve this. I'll pass it to a person.")
    new_messages = result["messages"][before:]
    tools_used = [m.name for m in new_messages if isinstance(m, ToolMessage)]
    pending = None
    if "__interrupt__" in result and result["__interrupt__"]:
        pending = result["__interrupt__"][0].value
    reply = next((m.content for m in reversed(new_messages) if isinstance(m, AIMessage) and m.content), None)
    if pending:
        reply = f"I can start a return for order {pending['order_id']} ({', '.join(pending['items'])}). Do you confirm?"
    return ChatOut(thread_id=thread_id, reply=reply, pending_approval=pending, tools_used=tools_used)


@app.post("/chat", response_model=ChatOut)
def chat(body: ChatIn) -> ChatOut:
    thread_id = body.thread_id or uuid.uuid4().hex
    state = get_graph().get_state({"configurable": {"thread_id": thread_id}})
    if state.next:
        raise HTTPException(409, "This conversation is waiting for an approval")
    return _run(thread_id, {"messages": [HumanMessage(body.message)]})


@app.post("/chat/{thread_id}/approval", response_model=ChatOut)
def approve(thread_id: str, body: ApprovalIn) -> ChatOut:
    state = get_graph().get_state({"configurable": {"thread_id": thread_id}})
    if not state.next:
        raise HTTPException(409, "Nothing is waiting for approval in this conversation")
    return _run(thread_id, Command(resume={"approved": body.approved}))


@app.get("/chat/{thread_id}")
def history(thread_id: str) -> list[dict]:
    values = get_graph().get_state({"configurable": {"thread_id": thread_id}}).values
    if not values:
        raise HTTPException(404, "Unknown conversation")
    return [
        {"role": "customer" if isinstance(m, HumanMessage) else "assistant", "text": m.content}
        for m in values["messages"]
        if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and m.content)
    ]


@app.get("/")
def page() -> FileResponse:
    return FileResponse(Path(__file__).with_name("chat.html"))
