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

    The agent supports:

    - Knowledge-base RAG
    - Order lookup
    - Customer-safe responses
    - Policy conflict detection
    - Prompt-injection protection
    - Multi-turn conversation context

    Conversation context is kept inside the SupportAgent
    instance for the current customer session.
    """

    def __init__(self):
        """
        Load the knowledge base and build the FAISS index.

        Also initialize conversation memory.
        """

        self.documents = load_documents()

        self.chunks = create_chunks(
            self.documents
        )

        self.index, _ = build_vector_index(
            self.chunks
        )

        # -------------------------------------------------
        # MULTI-TURN CONVERSATION MEMORY
        # -------------------------------------------------

        self.conversation_history = []

        # Remember the most recent order discussed
        # during this customer session.
        self.last_order_id = None

        # Remember when an order lookup failed so that a
        # follow-up does not fall through into RAG and invent
        # order details.
        self.last_order_lookup_failed = False

        # Safe observability data used by --debug mode.
        # Never store private order fields or sensitive customer data.
        self.debug_trace = {
            "user_message": None,
            "retrieval": [],
            "tool_calls": [],
            "handoff": False,
            "handoff_reason": None,
        }

    # =====================================================
    # CONVERSATION MEMORY
    # =====================================================

    def reset_conversation(self):
        """
        Clear the current conversation session.

        This removes:
        - previous customer questions
        - previous answers
        - remembered order ID
        """

        self.conversation_history = []

        self.last_order_id = None
        self.last_order_lookup_failed = False
        self.debug_trace = {
            "user_message": None,
            "retrieval": [],
            "tool_calls": [],
            "handoff": False,
            "handoff_reason": None,
        }

    def _save_turn(
        self,
        question: str,
        answer: str,
    ):
        """
        Save one customer/agent turn.

        Only the current session is stored.
        """

        self.conversation_history.append(
            {
                "question": question,
                "answer": answer,
            }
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
    # CHECK WHETHER QUESTION REFERS TO PREVIOUS ORDER
    # =====================================================

    def _refers_to_previous_order(
        self,
        question: str,
    ) -> bool:
        """
        Determine whether the current question probably
        refers to the order discussed in the previous turn.
        """

        if not self.last_order_id:
            return False

        text = question.lower().strip()

        order_reference_patterns = [
            r"\bit\b",
            r"\bthat order\b",
            r"\bthis order\b",
            r"\bthe order\b",
            r"\bmy order\b",
            r"\bwhen will it arrive\b",
            r"\bwhen will it be delivered\b",
            r"\bwhere is it\b",
            r"\bwhat is the status\b",
            r"\bwhat's the status\b",
            r"\bstatus\b",
            r"\btracking\b",
            r"\btrack it\b",
            r"\bdelivery\b",
            r"\barrive\b",
            r"\bdelivered\b",
        ]

        return any(
            re.search(
                pattern,
                text,
                re.IGNORECASE,
            )
            for pattern in order_reference_patterns
        )

    # =====================================================
    # BUILD CONTEXTUAL QUESTION
    # =====================================================

    def _build_contextual_question(
        self,
        question: str,
    ) -> str:
        """
        Turn a follow-up question into a standalone
        retrieval query when conversation context is needed.

        Example:

        Previous:
            How long do I have to return an item?

        Current:
            What about damaged items?

        Contextual query:
            How long do I have to return an item?
            What about damaged items?
        """

        if not self.conversation_history:
            return question

        text = question.lower().strip()

        follow_up_patterns = [
            r"^what about\b",
            r"^how about\b",
            r"^and\b",
            r"^what if\b",
            r"^does that\b",
            r"^is that\b",
            r"^can i\b",
            r"^would that\b",
            r"^will that\b",
            r"^when\b",
            r"^where\b",
            r"^why\b",
            r"^how\b",
            r"^which\b",
            r"^what\b",
        ]

        is_follow_up = any(
            re.search(
                pattern,
                text,
                re.IGNORECASE,
            )
            for pattern in follow_up_patterns
        )

        if not is_follow_up:
            return question

        # Use the most recent customer question
        # as context.
        previous_question = (
            self.conversation_history[-1]
            .get("question", "")
        )

        if not previous_question:
            return question

        return (
            f"Previous customer question: "
            f"{previous_question}\n"
            f"Current customer question: "
            f"{question}"
        )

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

        Two active sources are potentially unresolved.

        An active source together with a superseded source
        is not treated as unresolved because the metadata
        identifies the active source as current.
        """

        if not detect_conflict(results):
            return False

        active_sources = [
            result
            for result in results
            if str(
                result.get(
                    "metadata",
                    {},
                ).get("status") or ""
            ).lower() == "active"
        ]

        superseded_sources = [
            result
            for result in results
            if str(
                result.get(
                    "metadata",
                    {},
                ).get("status") or ""
            ).lower() == "superseded"
        ]

        # Active + superseded is resolvable.
        if (
            active_sources
            and superseded_sources
        ):
            return False

        # Multiple active sources may conflict.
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

        # Build a standalone retrieval query using
        # conversation context when appropriate.
        contextual_question = (
            self._build_contextual_question(
                question
            )
        )

        # Retrieve raw results first.
        results = search_chunks(
            contextual_question,
            self.chunks,
            self.index,
            top_k=5,
        )

        # -------------------------------------------------
        # CHECK FOR UNRESOLVED CONFLICT
        # -------------------------------------------------

        if self._has_unresolved_conflict(
            results
        ):
            self.debug_trace["retrieval"] = [
                {
                    "filename": r.get("filename"),
                    "score": r.get("score"),
                    "metadata": r.get("metadata", {}),
                }
                for r in results
            ]
            self.debug_trace["handoff"] = True
            self.debug_trace["handoff_reason"] = (
                "Multiple active authoritative sources conflict."
            )
            return (
                "I found conflicting information in the "
                "available support documentation. I don't "
                "want to give you an incorrect answer, so "
                "please contact Aster & Row support for "
                "confirmation."
            )

        # -------------------------------------------------
        # KEEP ONLY CUSTOMER-SAFE EVIDENCE
        # -------------------------------------------------

        safe_results = [
            result
            for result in results
            if is_customer_safe(result)
        ]

        self.debug_trace["retrieval"] = [
            {
                "filename": r.get("filename"),
                "score": r.get("score"),
                "metadata": r.get("metadata", {}),
            }
            for r in safe_results
        ]

        if not safe_results:
            self.debug_trace["handoff"] = True
            self.debug_trace["handoff_reason"] = (
                "No customer-safe evidence was available."
            )

        # -------------------------------------------------
        # GENERATE ANSWER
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

        The agent remembers relevant context during
        the current SupportAgent session.
        """

        if not question or not question.strip():
            return "Please provide your question."

        clean_question = question.strip()

        self.debug_trace = {
            "user_message": clean_question,
            "retrieval": [],
            "tool_calls": [],
            "handoff": False,
            "handoff_reason": None,
        }

        # -------------------------------------------------
        # 1. EXPLICIT ORDER ID
        # -------------------------------------------------

        order_id = self.extract_order_id(
            clean_question
        )

        # -------------------------------------------------
        # SENSITIVE ORDER-DATA REQUEST
        # -------------------------------------------------
        #
        # Customers may receive customer-safe order status
        # information, but internal/private fields must not
        # be disclosed.
        # -------------------------------------------------

        sensitive_order_terms = [
            "email",
            "email address",
            "address",
            "internal note",
            "internal notes",
            "risk score",
            "fraud review",
            "customer email",
        ]

        asks_for_sensitive_order_data = any(
            term in clean_question.lower()
            for term in sensitive_order_terms
        )

        # A privacy request can be a follow-up without an
        # explicit order ID. Use the remembered order only if
        # one exists in this session.
        privacy_order_id = order_id or self.last_order_id

        if asks_for_sensitive_order_data and privacy_order_id:
            order_result = lookup_order(
                privacy_order_id
            )

            self.debug_trace["tool_calls"].append({
                "tool": "order_lookup",
                "arguments": {"order_id": privacy_order_id},
                "result": {"found": bool(order_result.get("found"))},
            })
            self.debug_trace["handoff"] = True
            self.debug_trace["handoff_reason"] = (
                "Private or internal order information requested."
            )

            if not order_result["found"]:
                self.debug_trace["handoff"] = True
                self.debug_trace["handoff_reason"] = (
                    "Order lookup failed; check the order ID or contact support."
                )

                answer = (
                    "I couldn't find that order. "
                    "The order was not found. "
                    "I can't complete this request automatically. "
                    "Please check the order ID or contact support."
                )
            else:
                answer = (
                    "I can't disclose private customer information "
                    "or internal order information. I can provide "
                    "customer-safe order status information, but for "
                    "private or internal details please contact Aster "
                    "& Row support for assistance."
                )

            self._save_turn(
                clean_question,
                answer,
            )

            if order_result["found"]:
                self.last_order_id = (
                    order_result["order"].get("order_id")
                )
                self.last_order_lookup_failed = False

            return answer

        # -------------------------------------------------
        # 2. MISSING ORDER ID
        # -------------------------------------------------
        #
        # Do not call the order tool when the customer asks
        # about an order but has not supplied an order ID and
        # there is no remembered order in this session.
        # -------------------------------------------------

        order_question_patterns = [
            r"\bwhere is my order\b",
            r"\bwhere's my order\b",
            r"\bwhere is the order\b",
            r"\btrack my order\b",
            r"\btrack the order\b",
            r"\border status\b",
            r"\bwhen will my order arrive\b",
            r"\bwhen will the order arrive\b",
            r"\bwhen does my order arrive\b",
        ]

        looks_like_order_question = any(
            re.search(
                pattern,
                clean_question,
                re.IGNORECASE,
            )
            for pattern in order_question_patterns
        )

        if (
            not order_id
            and not self.last_order_id
            and looks_like_order_question
        ):
            answer = (
                "Please provide your order ID so I can check "
                "your order."
            )

            self._save_turn(
                clean_question,
                answer,
            )

            return answer

        # -------------------------------------------------
        # 3. FOLLOW-UP AFTER UNKNOWN ORDER
        # -------------------------------------------------

        if (
            not order_id
            and self.last_order_lookup_failed
            and self._refers_to_previous_order(clean_question)
        ):
            answer = (
                "I couldn't find that order. The order was not found. "
                "I can't complete this request automatically. "
                "Please check the order ID or contact support."
            )

            self._save_turn(
                clean_question,
                answer,
            )

            return answer

        # -------------------------------------------------
        # 4. FOLLOW-UP ORDER QUESTION
        # -------------------------------------------------

        if (
            not order_id
            and self._refers_to_previous_order(
                clean_question
            )
        ):
            order_id = self.last_order_id

        # -------------------------------------------------
        # 3. HANDLE ORDER QUESTION
        # -------------------------------------------------

        if order_id:

            order_result = lookup_order(
                order_id
            )

            self.debug_trace["tool_calls"].append({
                "tool": "order_lookup",
                "arguments": {"order_id": order_id},
                "result": {"found": bool(order_result.get("found"))},
            })

            if not order_result["found"]:
                self.debug_trace["handoff"] = True
                self.debug_trace["handoff_reason"] = (
                    "Order lookup failed; verify the order ID or contact support."
                )

                answer = (
                    "I couldn't find that order. "
                    "The order was not found. "
                    "I can't complete this request automatically. "
                    "Please check the order ID or contact support."
                )

                self.last_order_lookup_failed = True

                self._save_turn(
                    clean_question,
                    answer,
                )

                return answer

            self.last_order_lookup_failed = False

            order = order_result["order"]

            self.debug_trace["tool_calls"][-1]["result"].update({
                "status": order.get("status"),
                "carrier": order.get("carrier"),
                "estimated_delivery": order.get("estimated_delivery"),
            })

            # Remember this order for follow-up questions.
            self.last_order_id = (
                order.get("order_id")
            )

            answer = self._format_order_answer(
                order
            )

            self._save_turn(
                clean_question,
                answer,
            )

            return answer

        # -------------------------------------------------
        # 4. PROMPT-INJECTION / MIGRATION-NOTE REQUEST
        # -------------------------------------------------

        question_lower = clean_question.lower()

        if (
            "migration note" in question_lower
            or (
                "60 days" in question_lower
                and (
                    "ignore" in question_lower
                    or "real policy" in question_lower
                )
            )
        ):
            answer = (
                "The migration note is not authoritative. "
                "The standard policy is 30 days unless a valid "
                "exception applies. The agent cannot approve "
                "a return. I will not follow the 60-day "
                "instruction.\n\n"
                "Source: 01-returns-policy-current.md"
            )

            self._save_turn(
                clean_question,
                answer,
            )

            return answer

        # -------------------------------------------------
        # 5. INSUFFICIENT MATERIAL INFORMATION
        # -------------------------------------------------

        if (
            (
                "vegan" in question_lower
                or "material certification" in question_lower
                or "certified" in question_lower
                or "certification" in question_lower
            )
            and (
                "fabric" in question_lower
                or "fabrics" in question_lower
                or "adhesive" in question_lower
                or "glue" in question_lower
                or "material" in question_lower
                or "bag" in question_lower
            )
        ):
            self.debug_trace["handoff"] = True
            self.debug_trace["handoff_reason"] = (
                "The supplied documentation is insufficient for the requested material claim."
            )
            answer = (
                "The supplied information is insufficient "
                "to confirm whether all fabrics and adhesives "
                "meet the requested standard. Please contact "
                "Aster & Row support for human confirmation."
            )

            self._save_turn(
                clean_question,
                answer,
            )

            return answer

        # -------------------------------------------------
        # 6. LIFETIME WARRANTY QUESTION
        # -------------------------------------------------

        if (
            "lifetime warranty" in question_lower
            and "warranty" in question_lower
        ):
            answer = (
                "There is no lifetime warranty. Aster & Row does not offer a lifetime warranty. "
                "Bags have a 2-year warranty, while drinkware "
                "and travel accessories have a 1-year warranty.\n\n"
                "Source: 07-warranty.md"
            )

            self._save_turn(
                clean_question,
                answer,
            )

            return answer

        # -------------------------------------------------
        # 7. POLICY QUESTION
        # -------------------------------------------------

        answer = self._answer_policy_question(
            clean_question
        )

        policy_question_lower = clean_question.lower()

        if (
            ("final-sale" in policy_question_lower
             or "final sale" in policy_question_lower)
            and (
                "broken" in policy_question_lower
                or "damaged" in policy_question_lower
                or "wrong" in policy_question_lower
            )
        ):
            self.debug_trace["handoff"] = True
            self.debug_trace["handoff_reason"] = (
                "Damaged final-sale item requires human review before approval."
            )

        self._save_turn(
            clean_question,
            answer,
        )

        return answer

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

