"""Tools the agent can call. Each returns a short text the model can quote to the customer."""

from __future__ import annotations

import re

from langchain_core.tools import tool
from langgraph.types import interrupt

from agent.shop import FAQ, Shop
from agent.text import normalize

ORDER_ID = re.compile(r"^[A-Z]\d{4}$")


def build_tools(shop: Shop):
    @tool
    def lookup_order(order_id: str) -> str:
        """Get the status, items and total of an order by its id (like A1001)."""
        order = shop.find(order_id)
        if not order:
            return f"No order found with id {order_id}."
        parts = [f"Order {order.id}: {', '.join(order.items)}, total ${order.total:,.0f}, status {order.status}."]
        if order.delivered_on:
            parts.append(f"Delivered on {order.delivered_on.isoformat()}.")
        if order.tracking:
            parts.append(f"Tracking number {order.tracking}.")
        return " ".join(parts)

    @tool
    def search_faq(question: str) -> str:
        """Search the store's help articles about shipping, returns, payment and warranty."""
        words = set(normalize(question).split())
        keywords = {
            "shipping": {"envio", "shipping", "llega", "demora", "ship", "delivery", "entrega"},
            "returns": {"devolucion", "devolver", "return", "refund", "reembolso", "cambio"},
            "payment": {"pago", "pagar", "tarjeta", "cuotas", "payment", "card", "installments"},
            "warranty": {"garantia", "warranty", "roto", "falla", "broken"},
        }
        # Prefix match so plurals and verb forms count ("tarjetas", "devoluciones").
        matches = [FAQ[topic] for topic, keys in keywords.items() if any(w.startswith(k) for w in words for k in keys)]
        return " ".join(matches) if matches else "No help article matches that question."

    @tool
    def create_return(order_id: str, reason: str) -> str:
        """Start a return for a delivered order. Asks the customer to confirm before doing it."""
        order = shop.find(order_id)
        if not order:
            return f"No order found with id {order_id}."
        ok, why = shop.return_eligibility(order)
        if not ok:
            return f"Return not possible for {order.id}: {why}"
        # Human-in-the-loop: the graph pauses here until the customer (or an agent) approves.
        decision = interrupt(
            {"action": "create_return", "order_id": order.id, "items": order.items, "reason": reason, "note": why}
        )
        if not (isinstance(decision, dict) and decision.get("approved")):
            return f"The customer did not confirm the return for {order.id}. Nothing was changed."
        shop.returns.append({"order_id": order.id, "reason": reason})
        return f"Return created for {order.id}. A prepaid shipping label will be emailed to {order.customer_email}."

    @tool
    def escalate_to_human(summary: str) -> str:
        """Hand the conversation to a human agent when the customer asks for it or the issue can't be solved."""
        shop.tickets.append({"summary": summary})
        return f"Ticket #{len(shop.tickets)} created. A person from the support team will reply within 24 hours."

    return [lookup_order, search_faq, create_return, escalate_to_human]


def is_order_id(text: str) -> bool:
    return bool(ORDER_ID.match(text.strip().upper()))
