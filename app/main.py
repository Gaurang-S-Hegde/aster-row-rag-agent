from app.agent import SupportAgent


def main():
    print("=" * 60)
    print("ASTER & ROW CUSTOMER SUPPORT")
    print("=" * 60)
    print("Type 'exit' to close the support agent.")
    print()

    agent = SupportAgent()

    while True:

        question = input("Customer: ").strip()

        if question.lower() in {
            "exit",
            "quit",
        }:
            print("Goodbye!")
            break

        if not question:
            print("Agent: Please provide your question.")
            print()
            continue

        answer = agent.answer(
            question
        )

        print()
        print("Agent:")
        print(answer)
        print()


if __name__ == "__main__":
    main()