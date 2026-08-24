import json
import re
from pathlib import Path


# Location of our orders.json file
ORDERS_FILE = Path(__file__).resolve().parent.parent / "data" / "orders.json"


def load_orders():
    """Load the order database from orders.json."""
    with open(ORDERS_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data["orders"]


def normalize_order_id(order_id: str) -> str:
    """
    Normalize harmless differences in an order ID.

    Examples:
        ord-1007      -> ORD-1007
        ORD-1007      -> ORD-1007
        " ORD-1007 "  -> ORD-1007
        ORD-1007!     -> ORD-1007
    """

    if not isinstance(order_id, str):
        return ""

    # Remove surrounding whitespace
    normalized = order_id.strip().upper()

    # Remove harmless punctuation around the ID
    normalized = re.sub(r"^[^\w-]+|[^\w-]+$", "", normalized)

    return normalized


def sanitize_order(order: dict) -> dict:
    """
    Return only information that is allowed to reach the model.

    Customer names, emails, addresses, and internal fields
    are deliberately excluded.
    """

    status = order.get("status")

    result = {
        "order_id": order.get("order_id"),
        "membership_tier": order.get("membership_tier"),
        "items": [
            {
                "name": item.get("name"),
                "quantity": item.get("quantity"),
                "final_sale": item.get("final_sale"),
            }
            for item in order.get("items", [])
        ],
        "placed_at": order.get("placed_at"),
        "status": status,
        "status_updated_at": order.get("status_updated_at"),
        "shipped_at": order.get("shipped_at"),
        "delivered_at": order.get("delivered_at"),
        "carrier": order.get("carrier"),
        "tracking_number": order.get("tracking_number"),
        "estimated_delivery": order.get("estimated_delivery"),
        "customer_safe_message": order.get("customer_safe_message"),
    }

    # Status is authoritative.
    # Do not expose stale delivery information for cancelled/returned orders.
    if status in {"cancelled", "returned"}:
        result["carrier"] = None
        result["tracking_number"] = None
        result["estimated_delivery"] = None

    return result


def lookup_order(order_id: str) -> dict:
    """
    Look up an order by ID and return customer-safe information.
    """

    normalized_id = normalize_order_id(order_id)

    if not normalized_id:
        return {
            "found": False,
            "error": "A valid order ID is required."
        }

    orders = load_orders()

    for order in orders:
        if order.get("order_id") == normalized_id:
            return {
                "found": True,
                "order": sanitize_order(order)
            }

    return {
        "found": False,
        "error": f"Order {normalized_id} was not found."
    }