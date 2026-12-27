"""Offline adapter for tests and demos. It calls no network and needs no key.

As a model under test, it answers from a fixed `knowledge` table: when a table
key appears in the prompt, it returns that key's answer, and otherwise it says
it does not know. As a judge (a system prompt that names a grader), it marks an
answer CORRECT when a reference answer appears in it. As an answer-key auditor (a
system prompt that names the answer key), it reports no problem.
"""

from __future__ import annotations

import re

from .base import GenerationResult, Message, Provider, content_text, record_call

UNKNOWN = "I don't know."


class MockProvider(Provider):
    """Offline adapter for tests and demos: answers from a substring-to-answer map and grades by substring."""

    name = "mock"

    def __init__(
        self,
        *,
        knowledge: dict[str, str] | None = None,
        model: str = "mock-1",
        fail_on: tuple[str, ...] = (),
    ) -> None:
        """Answers prompts containing a `knowledge` key with its value; prompts containing a `fail_on` string fail."""
        self.knowledge = {k.lower(): v for k, v in (knowledge or {}).items()}
        self.model = model
        self.fail_on = tuple(s.lower() for s in fail_on)
        self.calls = 0

    def generate(
        self, messages: list[Message], *, system: str | None = None, max_tokens: int | None = None
    ) -> GenerationResult:
        """Returns a canned auditor reply, a substring grade, or the mapped answer (otherwise \"I don't know.\")."""
        self.calls += 1
        prompt = "\n".join(content_text(m.get("content", "")) for m in messages)
        low = prompt.lower()
        if any(s in low for s in self.fail_on):
            return GenerationResult(text="", model=self.model, provider=self.name, ok=False, error="mock failure")
        if system and "answer key" in system.lower():
            text = "OK\nmock auditor finds no problem"
        elif system and "grader" in system.lower():
            text = self._grade(prompt)
        else:
            text = next((ans for key, ans in self.knowledge.items() if key in low), UNKNOWN)
        result = GenerationResult(
            text=text,
            model=self.model,
            provider=self.name,
            input_tokens=len(prompt) // 4,
            output_tokens=max(1, len(text) // 4),
            latency_ms=1.0,
            stop_reason="end_turn",
        )
        request = {"model": self.model, "messages": messages, "system": system, "max_tokens": max_tokens}
        record_call(self, request, result)
        return result

    def count_tokens(self, text: str) -> int | None:
        """Returns one token per four characters, at least one."""
        return max(1, len(text) // 4)

    @staticmethod
    def _grade(prompt: str) -> str:
        """Returns CORRECT when a reference answer in the grading prompt occurs in the model answer."""
        refs = re.search(r"REFERENCE ANSWERS?: (.*)", prompt)
        ans = re.search(r"MODEL ANSWER: (.*)", prompt)
        if not refs or not ans:
            return "INCORRECT"
        answer = ans.group(1).lower()
        options = [r.strip().lower() for r in refs.group(1).split("|") if r.strip()]
        return "CORRECT" if any(o in answer for o in options) else "INCORRECT"
