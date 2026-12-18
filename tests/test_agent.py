from datetime import date

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from agent.graph import build_graph
from agent.models import OfflineSupportModel, make_model
from agent.shop import Shop

TODAY = date(2026, 11, 20)


@pytest.fixture
def shop():
    return Shop.demo(TODAY)


@pytest.fixture
def graph(shop):
    return build_graph(OfflineSupportModel(), shop)


def run(graph, text, thread="t1"):
    return graph.invoke({"messages": [HumanMessage(text)]}, {"configurable": {"thread_id": thread}})


def tool_names(result):
    return [m.name for m in result["messages"] if isinstance(m, ToolMessage)]


def test_looks_up_an_order(graph):
    result = run(graph, "¿Dónde está mi pedido a1002?")
    assert tool_names(result) == ["lookup_order"]
    assert "shipped" in result["messages"][-1].content
    assert "CA123456789AR" in result["messages"][-1].content


def test_answers_from_the_faq(graph):
    result = run(graph, "¿Cuánto demora el envío?")
    assert tool_names(result) == ["search_faq"]
    assert "3 to 5 business days" in result["messages"][-1].content


def test_return_waits_for_approval_and_then_creates_it(graph, shop):
    result = run(graph, "Quiero devolver el pedido A1001, no me gustó")
    assert result["__interrupt__"][0].value["order_id"] == "A1001"
    assert shop.returns == []  # nothing happens before the customer confirms

    resumed = graph.invoke(Command(resume={"approved": True}), {"configurable": {"thread_id": "t1"}})
    assert shop.returns == [{"order_id": "A1001", "reason": "Quiero devolver el pedido A1001, no me gustó"}]
    assert "label will be emailed to ana@example.com" in resumed["messages"][-1].content


def test_rejected_approval_changes_nothing(graph, shop):
    run(graph, "Quiero devolver A1001")
    resumed = graph.invoke(Command(resume={"approved": False}), {"configurable": {"thread_id": "t1"}})
    assert shop.returns == []
    assert "did not confirm" in resumed["messages"][-1].content


def test_return_outside_the_window_is_refused_without_asking(graph, shop):
    result = run(graph, "Quiero devolver A1003")
    assert "__interrupt__" not in result or not result["__interrupt__"]
    assert "45 days ago" in result["messages"][-1].content
    assert shop.returns == []


def test_memory_across_turns(graph):
    first = run(graph, "Quiero hacer una devolución", thread="mem")
    assert "order number" in first["messages"][-1].content
    second = run(graph, "Es el A1001", thread="mem")
    assert second["__interrupt__"][0].value["order_id"] == "A1001"


def test_escalates_to_a_person(graph, shop):
    result = run(graph, "Quiero hablar con una persona")
    assert tool_names(result) == ["escalate_to_human"]
    assert len(shop.tickets) == 1


def test_threads_are_isolated(graph):
    run(graph, "Pedido A1002", thread="a")
    other = run(graph, "Hola", thread="b")
    assert all("A1002" not in str(m.content) for m in other["messages"])


class LoopingModel(BaseChatModel):
    """A misbehaving model that calls a tool forever."""

    @property
    def _llm_type(self):
        return "loop"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        call = {"name": "search_faq", "args": {"question": "x"}, "id": f"c{len(messages)}", "type": "tool_call"}
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=[call]))])


def test_recursion_limit_stops_runaway_loops(shop):
    graph = build_graph(LoopingModel(), shop)
    with pytest.raises(GraphRecursionError):
        graph.invoke({"messages": [HumanMessage("hi")]}, {"configurable": {"thread_id": "loop"}, "recursion_limit": 6})


def test_real_providers_are_wired(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    assert type(make_model("anthropic")).__name__ == "ChatAnthropic"
    assert type(make_model("openai")).__name__ == "ChatOpenAI"
    with pytest.raises(ValueError):
        make_model("nope")
