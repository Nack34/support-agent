"""Chat models: Anthropic/OpenAI for real use, and an offline rule-based model for demos and tests."""

from __future__ import annotations

import re
import uuid
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agent.text import normalize

ORDER_IN_TEXT = re.compile(r"\b([A-Za-z]\d{4})\b")
RETURN_WORDS = {"devolver", "devolucion", "return", "refund", "reembolso"}
HUMAN_WORDS = {"humano", "persona", "agente", "human", "person", "operador"}


class OfflineSupportModel(BaseChatModel):
    """Deterministic stand-in for an LLM: picks a tool from keywords and words the final reply from tool output.

    It lets the whole graph (tools, approvals, memory) run without an API key. It is not meant to be smart.
    """

    @property
    def _llm_type(self) -> str:
        return "offline-support"

    def bind_tools(self, tools: Any, **kwargs: Any) -> OfflineSupportModel:  # noqa: ARG002
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:  # noqa: ARG002
        last = messages[-1]
        if isinstance(last, ToolMessage):
            return self._reply(str(last.content))
        humans = [str(m.content) for m in messages if isinstance(m, HumanMessage)]
        text = humans[-1] if humans else ""
        words = set(normalize(text).split())
        # Remember intent from the previous customer message ("I want a return" → "A1001").
        recent_words = words | (set(normalize(humans[-2]).split()) if len(humans) > 1 else set())
        order = ORDER_IN_TEXT.search(text)

        if words & HUMAN_WORDS:
            return self._call("escalate_to_human", {"summary": text[:300]})
        if order and recent_words & RETURN_WORDS:
            return self._call("create_return", {"order_id": order.group(1).upper(), "reason": text[:200]})
        if order:
            return self._call("lookup_order", {"order_id": order.group(1).upper()})
        if words & RETURN_WORDS:
            return self._reply("Sure, I can help with a return. What's your order number? It looks like A1234.")
        return self._call("search_faq", {"question": text})

    @staticmethod
    def _call(name: str, args: dict) -> ChatResult:
        call = {"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:8]}", "type": "tool_call"}
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=[call]))])

    @staticmethod
    def _reply(text: str) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


def make_model(provider: str, model: str = ""):
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model or "claude-sonnet-5-5", temperature=0)
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model or "gpt-4o-mini", temperature=0)
    if provider == "offline":
        return OfflineSupportModel()
    raise ValueError(f"Unknown LLM_PROVIDER={provider!r}")
