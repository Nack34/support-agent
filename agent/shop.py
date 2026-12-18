"""A tiny fake shop backend the agent works against (stands in for real order/shipping APIs)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta


@dataclass
class Order:
    id: str
    customer_email: str
    items: list[str]
    total: float
    status: str  # paid, shipped, delivered, cancelled
    delivered_on: date | None = None
    tracking: str | None = None


@dataclass
class Shop:
    today: date = field(default_factory=date.today)
    orders: dict[str, Order] = field(default_factory=dict)
    returns: list[dict] = field(default_factory=list)
    tickets: list[dict] = field(default_factory=list)
    return_window_days: int = 30

    @classmethod
    def demo(cls, today: date | None = None) -> Shop:
        t = today or date.today()
        shop = cls(today=t)
        for order in [
            Order("A1001", "ana@example.com", ["Auriculares inalámbricos"], 45000, "delivered", t - timedelta(days=10)),
            Order("A1002", "beto@example.com", ["Teclado mecánico"], 82000, "shipped", tracking="CA123456789AR"),
            Order("A1003", "ana@example.com", ["Mouse"], 15000, "delivered", t - timedelta(days=45)),
            Order("A1004", "carla@example.com", ["Monitor 27"], 320000, "paid"),
        ]:
            shop.orders[order.id] = order
        return shop

    def find(self, order_id: str) -> Order | None:
        return self.orders.get(order_id.strip().upper())

    def return_eligibility(self, order: Order) -> tuple[bool, str]:
        if order.status != "delivered" or order.delivered_on is None:
            return False, "Only delivered orders can be returned."
        days = (self.today - order.delivered_on).days
        if days > self.return_window_days:
            return False, f"It was delivered {days} days ago; the return window is {self.return_window_days} days."
        if any(r["order_id"] == order.id for r in self.returns):
            return False, "A return for this order already exists."
        return True, f"Delivered {days} days ago, within the {self.return_window_days}-day window."


FAQ = {
    "shipping": "Shipping takes 3 to 5 business days inside Argentina and is free for orders over $60,000.",
    "returns": "You can return delivered products within 30 days. We send a prepaid label by email.",
    "payment": "We accept credit and debit cards and bank transfers. Card payments can be split in up to 6 installments.",
    "warranty": "Electronics have a 12-month manufacturer warranty from the delivery date.",
}
