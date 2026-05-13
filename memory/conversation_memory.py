from dataclasses import dataclass
from typing import Optional


@dataclass
class _Turn:
    question: str
    answer: str
    question_type: str


class ConversationMemory:
    """Conversational memory limited to the current session.

    Purpose: maintain conversation continuity (what was discussed, clarifications given).
    NOT a source of factual knowledge — every factual answer must come from ChromaDB via RAG.
    """

    def __init__(self, max_turns: int = 10) -> None:
        self._max = max_turns
        self._turns: list[_Turn] = []

    # ── Write ─────────────────────────────────────────────────────────────────

    def add_turn(self, question: str, answer: str, analysis: dict) -> None:
        turn = _Turn(
            question=question,
            answer=answer,
            question_type=analysis.get("question_type", "general"),
        )
        self._turns.append(turn)
        if len(self._turns) > self._max:
            self._turns.pop(0)

    def clear(self) -> None:
        self._turns.clear()

    # ── Read ──────────────────────────────────────────────────────────────────

    def get_context_summary(self) -> str:
        """Short text injected into the analyzer prompt for conversation continuity."""
        if not self._turns:
            return ""
        parts = [f"Q précédente : {t.question[:100]}" for t in self._turns[-3:]]
        return "\n".join(parts)

    def get_messages_for_llm(self) -> list[dict]:
        """Last N turns formatted as OpenAI message history for the responder."""
        messages: list[dict] = []
        for t in self._turns[-4:]:  # last 2 turns = 4 messages
            messages.append({"role": "user", "content": t.question})
            messages.append({"role": "assistant", "content": t.answer})
        return messages

    def turn_count(self) -> int:
        return len(self._turns)
