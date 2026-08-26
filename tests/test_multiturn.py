from app.agent import SupportAgent


def test_followup_order_question_uses_previous_order():
    """
    The agent should remember the order from the
    previous customer message.
    """

    agent = SupportAgent()

    first_answer = agent.answer(
        "Where is my order ORD-1007?"
    )

    assert "ORD-1007" in first_answer

    second_answer = agent.answer(
        "When will it arrive?"
    )

    assert (
        "Estimated delivery" in second_answer
        or "estimated" in second_answer.lower()
    )


def test_followup_order_question_without_repeating_order_id():
    """
    A customer should not need to repeat the order ID
    in every follow-up question.
    """

    agent = SupportAgent()

    agent.answer(
        "Can you check ord-1007?"
    )

    answer = agent.answer(
        "What is its status?"
    )

    assert "ORD-1007" in answer


def test_conversation_can_be_reset():
    """
    Resetting the conversation should remove the
    remembered order.
    """

    agent = SupportAgent()

    agent.answer(
        "Where is my order ORD-1007?"
    )

    agent.reset_conversation()

    assert agent.last_order_id is None
    assert agent.conversation_history == []