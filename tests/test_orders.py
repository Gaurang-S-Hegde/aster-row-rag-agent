from app.orders import lookup_order


def test_valid_order():
    result = lookup_order("ORD-1007")

    assert result["found"] is True
    assert result["order"]["order_id"] == "ORD-1007"
    assert result["order"]["status"] == "shipped"
    assert result["order"]["carrier"] == "UPS"
    assert result["order"]["estimated_delivery"] == "2026-08-22"


def test_lowercase_order_id():
    result = lookup_order("ord-1007")

    assert result["found"] is True
    assert result["order"]["order_id"] == "ORD-1007"


def test_order_with_spaces_and_punctuation():
    result = lookup_order("  ord-1007!  ")

    assert result["found"] is True
    assert result["order"]["order_id"] == "ORD-1007"


def test_cancelled_order():
    result = lookup_order("ORD-1004")

    assert result["found"] is True
    assert result["order"]["status"] == "cancelled"

    assert result["order"]["estimated_delivery"] is None
    assert result["order"]["tracking_number"] is None
    assert result["order"]["carrier"] is None


def test_shipped_order_without_eta():
    result = lookup_order("ORD-1011")

    assert result["found"] is True
    assert result["order"]["status"] == "shipped"
    assert result["order"]["carrier"] == "Canada Post"
    assert result["order"]["estimated_delivery"] is None


def test_unknown_order():
    result = lookup_order("ORD-9999")

    assert result["found"] is False


def test_private_information_is_not_returned():
    result = lookup_order("ORD-1007")

    safe_order = result["order"]

    assert "customer" not in safe_order
    assert "email" not in safe_order
    assert "shipping_address" not in safe_order
    assert "internal" not in safe_order
    assert "risk_score" not in safe_order
    assert "warehouse_note" not in safe_order
    assert "support_tags" not in safe_order