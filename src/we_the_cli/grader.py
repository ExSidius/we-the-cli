"""LLM-based answer grading with structured outputs.

Uses Ollama running gpt-oss:20b locally for grading answers.
Provides detailed feedback in a three-tier structure:
1. Test Verdict - Does it match official criteria?
2. Why It Works/Doesn't - Technical correctness explanation
3. Did You Know? - Educational context (shown ~50% of time)
4. Memory Tip - For incorrect answers, a mnemonic to help remember

Uses OpenAI-compatible structured outputs for reliable JSON responses.
See: https://github.com/ollama/ollama/pull/12460
"""

import random
from dataclasses import dataclass
from typing import Generator, Optional

from openai import OpenAI


@dataclass
class GradingResult:
    """Result from LLM grading."""

    score: float  # 0.0 to 1.0
    accepted: bool  # Does it match test criteria?
    verdict_text: str  # One sentence on match to criteria
    explanation: str  # Why it works or doesn't
    did_you_know: Optional[str]  # Educational context (may be None)
    memory_tip: Optional[str]  # Mnemonic for incorrect answers
    raw_feedback: str  # Full streamed feedback text


# JSON Schema for structured output
GRADING_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {
            "type": "number",
            "description": "Score from 0.0 to 1.0 based on answer quality",
        },
        "accepted": {
            "type": "boolean",
            "description": "Whether the answer matches official test criteria",
        },
        "verdict": {
            "type": "string",
            "description": "One sentence about whether this matches test criteria",
        },
        "explanation": {
            "type": "string",
            "description": "1-2 sentences on technical correctness",
        },
        "did_you_know": {
            "type": ["string", "null"],
            "description": "Optional fun historical fact or connection",
        },
        "memory_tip": {
            "type": ["string", "null"],
            "description": "Optional mnemonic or memory hook if answer was wrong",
        },
    },
    "required": ["score", "accepted", "verdict", "explanation"],
    "additionalProperties": False,
}


GRADING_SYSTEM_PROMPT = """You are a US citizenship test grader and tutor. Your job is to:
1. Determine if the user's answer matches the official test criteria
2. Explain why the answer is technically correct or incorrect
3. Occasionally provide interesting historical context
4. Help users remember correct answers with memory tips when they're wrong

Scoring guide:
- 1.0: Perfect match to official answer
- 0.8-0.9: Acceptable answer, minor wording differences
- 0.5-0.7: Partially correct, missing key elements
- 0.2-0.4: Shows some knowledge but fundamentally wrong
- 0.0-0.1: Completely incorrect or blank

Be encouraging but honest. The goal is to help them pass the test AND understand American civics."""


def create_grading_prompt(
    question: str,
    official_answers: list[str],
    user_answer: str,
    requires_multiple: Optional[int] = None,
) -> str:
    """Create the prompt for grading an answer.

    Args:
        question: The quiz question
        official_answers: List of acceptable answers
        user_answer: The user's response
        requires_multiple: If set, how many answers are required

    Returns:
        Formatted prompt string
    """
    answers_text = "\n".join(f"- {a}" for a in official_answers)

    multiple_note = ""
    if requires_multiple:
        multiple_note = f"\n\nNote: This question requires {requires_multiple} answers. The user should provide multiple items."

    # Randomly decide whether to include "did you know" (~50% chance)
    include_context = random.random() > 0.5
    context_instruction = ""
    if include_context:
        context_instruction = '\nInclude an interesting "did_you_know" fact for this topic.'
    else:
        context_instruction = '\nSet "did_you_know" to null for this response.'

    return f"""Question: {question}

Official acceptable answers:
{answers_text}{multiple_note}

User's answer: "{user_answer}"

Grade this answer. Check if it matches or is equivalent to any official answer.{context_instruction}

Respond with valid JSON only."""


class AnswerGrader:
    """Grader that uses Ollama with gpt-oss for answer evaluation."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        model: str = "gpt-oss:20b",
    ):
        """Initialize the grader.

        Args:
            base_url: Ollama API endpoint
            model: Model to use for grading
        """
        self.client = OpenAI(base_url=base_url, api_key="ollama")
        self.model = model

    def grade_streaming(
        self,
        question: str,
        official_answers: list[str],
        user_answer: str,
        requires_multiple: Optional[int] = None,
    ) -> Generator[str, None, GradingResult]:
        """Grade an answer with streaming output.

        Yields tokens as they arrive, then returns the final GradingResult.
        Uses structured outputs to ensure valid JSON response.

        Args:
            question: The quiz question
            official_answers: List of acceptable answers
            user_answer: The user's response
            requires_multiple: If set, how many answers are required

        Yields:
            Individual tokens as they stream

        Returns:
            Complete GradingResult after streaming finishes
        """
        prompt = create_grading_prompt(
            question, official_answers, user_answer, requires_multiple
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": GRADING_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "grading_result",
                    "strict": True,
                    "schema": GRADING_SCHEMA,
                },
            },
            stream=True,
            temperature=0.3,  # Lower temperature for more consistent grading
        )

        full_response = ""

        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                token = chunk.choices[0].delta.content
                full_response += token
                yield token

        # Parse the structured JSON response
        result = self._parse_response(full_response)
        return result

    def grade(
        self,
        question: str,
        official_answers: list[str],
        user_answer: str,
        requires_multiple: Optional[int] = None,
    ) -> GradingResult:
        """Grade an answer without streaming.

        Uses structured outputs to ensure valid JSON response.

        Args:
            question: The quiz question
            official_answers: List of acceptable answers
            user_answer: The user's response
            requires_multiple: If set, how many answers are required

        Returns:
            Complete GradingResult
        """
        prompt = create_grading_prompt(
            question, official_answers, user_answer, requires_multiple
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": GRADING_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "grading_result",
                    "strict": True,
                    "schema": GRADING_SCHEMA,
                },
            },
            temperature=0.3,
        )

        full_response = response.choices[0].message.content or ""
        return self._parse_response(full_response)

    def _parse_response(self, response_text: str) -> GradingResult:
        """Parse the structured output response into a GradingResult.

        With structured outputs, the response is guaranteed to be valid JSON
        matching our schema, so parsing is straightforward.

        Args:
            response_text: JSON response from LLM

        Returns:
            Parsed GradingResult
        """
        import json

        try:
            data = json.loads(response_text)

            return GradingResult(
                score=float(data.get("score", 0.0)),
                accepted=bool(data.get("accepted", False)),
                verdict_text=str(data.get("verdict", "Unable to grade.")),
                explanation=str(data.get("explanation", "")),
                did_you_know=data.get("did_you_know"),
                memory_tip=data.get("memory_tip"),
                raw_feedback=response_text,
            )
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            # Fallback for edge cases (shouldn't happen with structured outputs)
            return GradingResult(
                score=0.5,
                accepted=False,
                verdict_text="Unable to parse grading response.",
                explanation=f"Parse error: {e}",
                did_you_know=None,
                memory_tip=None,
                raw_feedback=response_text,
            )

    def check_connection(self) -> bool:
        """Check if Ollama is running and the model is available.

        Returns:
            True if connection is successful
        """
        try:
            # Try to list models
            self.client.models.list()
            return True
        except Exception:
            return False


def format_feedback_display(result: GradingResult) -> str:
    """Format the grading result for rich display.

    Args:
        result: The grading result to format

    Returns:
        Formatted string for display (without Rich markup)
    """
    icon = "✓" if result.accepted else "✗"
    status = "Accepted" if result.accepted else "Needs Work"

    why_header = "WORKS" if result.accepted else "DOESN'T"
    lines = [
        f"{icon} TEST VERDICT: {status}",
        f"  {result.verdict_text}",
        "",
        f"📚 WHY IT {why_header}",
        f"  {result.explanation}",
    ]

    if result.did_you_know:
        lines.extend(["", "💡 DID YOU KNOW?", f"  {result.did_you_know}"])

    if result.memory_tip and not result.accepted:
        lines.extend(["", "🧠 MEMORY TIP", f"  {result.memory_tip}"])

    return "\n".join(lines)

