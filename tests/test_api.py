import pytest
from fastapi.testclient import TestClient

from agent import api
from agent.shop import Shop


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "offline")
    api.get_shop.cache_clear()
    api.get_graph.cache_clear()
    return TestClient(api.app)


def test_chat_and_approval_flow(client):
    first = client.post("/chat", json={"message": "Quiero devolver A1001"}).json()
    assert first["pending_approval"]["order_id"] == "A1001"
    assert "Do you confirm?" in first["reply"]
    thread = first["thread_id"]

    blocked = client.post("/chat", json={"message": "hola", "thread_id": thread})
    assert blocked.status_code == 409

    done = client.post(f"/chat/{thread}/approval", json={"approved": True}).json()
    assert done["tools_used"] == ["create_return"]
    assert "Return created" in done["reply"]
    assert client.post(f"/chat/{thread}/approval", json={"approved": True}).status_code == 409

    history = client.get(f"/chat/{thread}").json()
    assert history[0] == {"role": "customer", "text": "Quiero devolver A1001"}
    assert history[-1]["role"] == "assistant"


def test_simple_question(client):
    body = client.post("/chat", json={"message": "¿Qué tarjetas aceptan?"}).json()
    assert body["tools_used"] == ["search_faq"]
    assert "installments" in body["reply"]


def test_validation_and_unknown_thread(client):
    assert client.post("/chat", json={"message": ""}).status_code == 422
    assert client.get("/chat/nope").status_code == 404


def test_page_is_served(client):
    assert "Store support" in client.get("/").text


def test_demo_shop_is_consistent():
    shop = Shop.demo()
    assert {o.id for o in shop.orders.values()} == {"A1001", "A1002", "A1003", "A1004"}
