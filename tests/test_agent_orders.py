from app.agent import SupportAgent


def test_agent_detects_order_id():
    agent = SupportAgent()

    order_id = agent.extract_order_id(
        "Where is my order ORD-1007?"
    )

    assert order_id == "ORD-1007"


def test_agent_detects_lowercase_order_id():
    agent = SupportAgent()

    order_id = agent.extract_order_id(
        "Can you check ord-1007?"
    )

    assert order_id == "ord-1007"


def test_agent_returns_order_information():
    agent = SupportAgent()

    answer = agent.answer(
        "Where is my order ORD-1007?"
    )

    assert answer
    assert "ORD-1007" in answer


def test_agent_returns_order_status():
    agent = SupportAgent()

    answer = agent.answer(
        "What is the status of order ORD-1007?"
    )

    assert "status" in answer.lower()


def test_agent_handles_unknown_order():
    agent = SupportAgent()

    answer = agent.answer(
        "Where is my order ORD-999999?"
    )

    assert "couldn't find" in answer.lower()


def test_agent_still_handles_policy_questions():
    agent = SupportAgent()

    answer = agent.answer(
        "How many days do I have to return an item?"
    )

    assert answer
    assert len(answer.strip()) > 0


def test_agent_does_not_expose_customer_email():
    agent = SupportAgent()

    answer = agent.answer(
        "Where is my order ORD-1007?"
    )

    assert "@" not in answer