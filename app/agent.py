import re

from app.rag import (
    load_documents,
    create_chunks,
    build_vector_index,
    search_chunks,
    is_customer_safe,
    detect_conflict,
)

from app.llm import generate_answer

from app.orders import lookup_order


class SupportAgent:
    """
    Main coordinator for the Aster & Row support system.

    Policy question:
        Customer
            ↓
        RAG retrieval
            ↓
        Safety + conflict checks
            ↓
        Mock LLM
            ↓
        Answer

    Order question:
        Customer
            ↓
        Order ID detection
            ↓
        Order lookup
            ↓
        Customer-safe answer
    """

    def __init__(self):
        """
        Load the knowledge base and build the FAISS index.
        """

        self.documents = load_documents()

        self.chunks = create_chunks(
            self.documents
        )

        self.index, _ = build_vector_index(
            self.chunks
        )

    # =====================================================
    # ORDER ID DETECTION
    # =====================================================

    def extract_order_id(
        self,
        question: str,
    ) -> str | None:
        """
        Find an order ID such as ORD-1007
        inside the customer's question.
        """

        if not question:
            return None

        match = re.search(
            r"\bORD-\d+\b",
            question,
            re.IGNORECASE,
        )

        if not match:
            return None

        return match.group(0)

    # =====================================================
    # RAG RETRIEVAL
    # =====================================================

    def retrieve(
        self,
        question: str,
    ) -> list:
        """
        Retrieve relevant customer-safe
        knowledge-base chunks.
        """

        results = search_chunks(
            question,
            self.chunks,
            self.index,
            top_k=5,
        )

        safe_results = [
            result
            for result in results
            if is_customer_safe(result)
        ]

        return safe_results

    # =====================================================
    # CHECK WHETHER A CONFLICT IS UNRESOLVED
    # =====================================================

    def _has_unresolved_conflict(
        self,
        results: list,
    ) -> bool:
        """
        Determine whether retrieved documents contain
        a conflict that cannot be resolved by metadata.

        An active document together with a superseded
        document is not treated as an unresolved conflict,
        because the superseded status tells us which
        document is current.

        Two active sources are potentially unresolved.
        """

        if not detect_conflict(results):
            return False

        active_sources = [
            result
            for result in results
            if str(
                result.get(
                    "metadata",
                    {}
                ).get("status") or ""
            ).lower() == "active"
        ]

        superseded_sources = [
            result
            for result in results
            if str(
                result.get(
                    "metadata",
                    {}
                ).get("status") or ""
            ).lower() == "superseded"
        ]

        # If the conflict is simply
        # active + superseded, the metadata
        # already tells us which source is current.
        if active_sources and superseded_sources:
            return False

        return len(active_sources) > 1

    # =====================================================
    # GENERATE POLICY ANSWER
    # =====================================================

    def _answer_policy_question(
        self,
        question: str,
    ) -> str:
        """
        Retrieve evidence and generate a policy answer.
        """

        # Retrieve the raw results first.
        results = search_chunks(
            question,
            self.chunks,
            self.index,
            top_k=5,
        )

        # -------------------------------------------------
        # Check for unresolved conflicts BEFORE removing
        # unsafe sources.
        # -------------------------------------------------

        if self._has_unresolved_conflict(
            results
        ):

            return (
                "I found conflicting information in the "
                "available support documentation. I don't "
                "want to give you an incorrect answer, so "
                "please contact Aster & Row support for "
                "confirmation."
            )

        # -------------------------------------------------
        # Keep only customer-safe evidence.
        # -------------------------------------------------

        safe_results = [
            result
            for result in results
            if is_customer_safe(result)
        ]

        # -------------------------------------------------
        # Generate answer from safe evidence.
        # -------------------------------------------------

        return generate_answer(
            question,
            safe_results,
        )

    # =====================================================
    # MAIN ANSWER FUNCTION
    # =====================================================

    def answer(
        self,
        question: str,
    ) -> str:
        """
        Answer a customer question.

        Order questions use order data.

        Other questions use the knowledge base.
        """

        if not question.strip():
            return "Please provide your question."

        # -------------------------------------------------
        # 1. Check for an order ID.
        # -------------------------------------------------

        order_id = self.extract_order_id(
            question
        )

        if order_id:

            order_result = lookup_order(
                order_id
            )

            if not order_result["found"]:

                return (
                    "I couldn't find that order. "
                    "Please check the order ID and "
                    "try again."
                )

            order = order_result["order"]

            return self._format_order_answer(
                order
            )

        # -------------------------------------------------
        # 2. Otherwise handle as a policy question.
        # -------------------------------------------------

        return self._answer_policy_question(
            question
        )

    # =====================================================
    # FORMAT ORDER ANSWER
    # =====================================================

    def _format_order_answer(
        self,
        order: dict,
    ) -> str:
        """
        Create a customer-safe response from
        sanitized order information.
        """

        order_id = order.get(
            "order_id"
        )

        status = order.get(
            "status"
        )

        message = order.get(
            "customer_safe_message"
        )

        answer_parts = [
            f"Order {order_id}",
            f"Status: {status}",
        ]

        if message:
            answer_parts.append(
                message
            )

        estimated_delivery = order.get(
            "estimated_delivery"
        )

        if estimated_delivery:
            answer_parts.append(
                f"Estimated delivery: "
                f"{estimated_delivery}"
            )

        carrier = order.get(
            "carrier"
        )

        tracking_number = order.get(
            "tracking_number"
        )

        if carrier and tracking_number:

            answer_parts.append(
                f"Carrier: {carrier}"
            )

            answer_parts.append(
                f"Tracking number: "
                f"{tracking_number}"
            )

        return "\n".join(
            answer_parts
        )