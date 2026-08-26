import argparse
import json
from pprint import pprint

from app.agent import SupportAgent


def print_debug(agent, question, answer):
    """
    Print a safe, human-readable debug trace.

    This intentionally avoids printing secrets or private order fields.
    """

    print()
    print("=" * 60)
    print("DEBUG TRACE")
    print("=" * 60)

    # Current user message
    print("\n[USER MESSAGE]")
    print(question)

    # Conversation history
    print("\n[CONVERSATION HISTORY]")

    history = getattr(
        agent,
        "conversation_history",
        None,
    )

    if history is None:
        history = getattr(
            agent,
            "history",
            None,
        )

    if history:
        pprint(history)
    else:
        print("No conversation history exposed.")

    # Remembered order context
    print("\n[SESSION CONTEXT]")

    last_order_id = getattr(
        agent,
        "last_order_id",
        None,
    )

    if last_order_id:
        print(
            f"Last order ID: {last_order_id}"
        )
    else:
        print("No remembered order ID.")

    # Agent debug trace, if available
    print("\n[AGENT TRACE]")

    trace = getattr(
        agent,
        "debug_trace",
        None,
    )

    if trace:
        try:
            print(
                json.dumps(
                    trace,
                    indent=2,
                    default=str,
                )
            )
        except Exception:
            pprint(trace)
    else:
        print(
            "No internal trace was recorded for "
            "this response."
        )

    # Final response
    print("\n[FINAL RESPONSE]")
    print(answer)

    print("\n" + "=" * 60)
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Aster & Row Customer Support Agent"
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help=(
            "Show a safe debug trace for each "
            "customer question."
        ),
    )

    args = parser.parse_args()

    print("=" * 60)
    print("ASTER & ROW CUSTOMER SUPPORT")
    print("=" * 60)

    print(
        "Type 'exit' to close the support agent."
    )

    if args.debug:
        print(
            "Debug mode: ON"
        )

    print()

    agent = SupportAgent()

    while True:

        try:
            question = input(
                "Customer: "
            ).strip()

        except (KeyboardInterrupt, EOFError):
            print()
            print("Goodbye!")
            break

        if question.lower() in {
            "exit",
            "quit",
        }:
            print("Goodbye!")
            break

        if not question:
            print(
                "Agent: Please provide your question."
            )
            print()
            continue

        try:

            answer = agent.answer(
                question
            )

            if args.debug:
                print_debug(
                    agent,
                    question,
                    answer,
                )

            else:
                print()
                print("Agent:")
                print(answer)
                print()

        except Exception as exc:

            print()
            print(
                "Agent: I’m sorry, but I couldn't "
                "complete that request."
            )

            if args.debug:
                print()
                print("[ERROR]")
                print(
                    f"{type(exc).__name__}: {exc}"
                )

            print()


if __name__ == "__main__":
    main()