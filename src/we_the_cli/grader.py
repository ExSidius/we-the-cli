"""LLM-based answer grading with structured outputs.

Uses OpenAI for grading answers with detailed feedback:
1. Test Verdict - Does it match official criteria?
2. Why It Works/Doesn't - Technical correctness explanation
3. Did You Know? - Educational context (shown ~50% of time)
4. Memory Tip - For incorrect answers, a mnemonic to help remember
"""

import os
import random
from collections.abc import Generator
from dataclasses import dataclass

from openai import OpenAI  # type: ignore[import-untyped]

# =============================================================================
# Model Configuration
# =============================================================================
# Add new models here. Single source of truth for all model-specific settings.


@dataclass
class ModelConfig:
    """Configuration for an LLM model."""

    name: str  # Model identifier for API
    base_url: str  # API endpoint
    supports_temperature: bool = True  # Some models don't support custom temp
    max_tokens_param: str = 'max_tokens'  # Param name varies by model
    default_max_tokens: int = 400


# Available model presets - add new ones here
MODELS: dict[str, ModelConfig] = {
    'gpt-4o-mini': ModelConfig(
        name='gpt-4o-mini',
        base_url='https://api.openai.com/v1',
        supports_temperature=True,
        max_tokens_param='max_tokens',
        default_max_tokens=400,
    ),
    'gpt-4o': ModelConfig(
        name='gpt-4o',
        base_url='https://api.openai.com/v1',
        supports_temperature=True,
        max_tokens_param='max_tokens',
        default_max_tokens=400,
    ),
    'gpt-5-nano': ModelConfig(
        name='gpt-5-nano',
        base_url='https://api.openai.com/v1',
        supports_temperature=False,  # GPT-5 doesn't support custom temp
        max_tokens_param='max_completion_tokens',  # Different param name
        default_max_tokens=400,
    ),
    'gpt-5-mini': ModelConfig(
        name='gpt-5-mini',
        base_url='https://api.openai.com/v1',
        supports_temperature=False,
        max_tokens_param='max_completion_tokens',
        default_max_tokens=400,
    ),
    'gpt-5': ModelConfig(
        name='gpt-5',
        base_url='https://api.openai.com/v1',
        supports_temperature=False,
        max_tokens_param='max_completion_tokens',
        default_max_tokens=400,
    ),
}

DEFAULT_MODEL = 'gpt-4o-mini'


def get_model_config(model: str) -> ModelConfig:
    """Get config for a model, with fallback for unknown models."""
    if model in MODELS:
        return MODELS[model]

    # Fallback: assume OpenAI-compatible with standard params
    # Check if it's a newer model based on naming
    is_new_model = any(x in model for x in ['gpt-5', 'o1-', 'o3', 'o4'])
    return ModelConfig(
        name=model,
        base_url='https://api.openai.com/v1',
        supports_temperature=not is_new_model,
        max_tokens_param='max_completion_tokens' if is_new_model else 'max_tokens',
        default_max_tokens=400,
    )


def list_available_models() -> list[str]:
    """Return list of available model names."""
    return list(MODELS.keys())


# =============================================================================
# Grading Types and Schema
# =============================================================================


@dataclass
class GradingResult:
    """Result from LLM grading."""

    score: float  # 0.0 to 1.0
    accepted: bool  # Does it match test criteria?
    verdict_text: str  # One sentence on match to criteria
    explanation: str  # Why it works or doesn't
    did_you_know: str | None  # Educational context (may be None)
    memory_tip: str | None  # Mnemonic for incorrect answers
    raw_feedback: str  # Full streamed feedback text


# JSON Schema for structured output (OpenAI requires all props in 'required')
GRADING_SCHEMA = {
    'type': 'object',
    'properties': {
        'score': {
            'type': 'number',
            'description': 'Score from 0.0 to 1.0 based on answer quality',
        },
        'accepted': {
            'type': 'boolean',
            'description': 'Whether the answer matches official test criteria',
        },
        'verdict': {
            'type': 'string',
            'description': 'One sentence about whether this matches test criteria',
        },
        'explanation': {
            'type': 'string',
            'description': '1-2 sentences on technical correctness',
        },
        'did_you_know': {
            'type': ['string', 'null'],
            'description': 'Fun historical fact or connection (null if none)',
        },
        'memory_tip': {
            'type': ['string', 'null'],
            'description': 'Mnemonic or memory hook if answer was wrong (null if correct)',
        },
    },
    'required': ['score', 'accepted', 'verdict', 'explanation', 'did_you_know', 'memory_tip'],
    'additionalProperties': False,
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
    requires_multiple: int | None = None,
) -> str:
    """Create the prompt for grading an answer."""
    answers_text = '\n'.join(f'- {a}' for a in official_answers)

    multiple_note = ''
    if requires_multiple:
        multiple_note = f'\n\nNote: This question requires {requires_multiple} answers. The user should provide multiple items.'

    # Randomly decide whether to include "did you know" (~50% chance)
    include_context = random.random() > 0.5
    context_instruction = (
        '\nInclude an interesting "did_you_know" fact for this topic.'
        if include_context
        else '\nSet "did_you_know" to null for this response.'
    )

    return f"""Question: {question}

Official acceptable answers:
{answers_text}{multiple_note}

User's answer: "{user_answer}"

Grade this answer. Check if it matches or is equivalent to any official answer.{context_instruction}

Respond with valid JSON only."""


# =============================================================================
# Grader Class
# =============================================================================


class AnswerGrader:
    """Grader using OpenAI models for answer evaluation."""

    def __init__(self, model: str = DEFAULT_MODEL, max_tokens: int | None = None):
        """Initialize the grader.

        Args:
            model: Model name (see MODELS dict for options)
            max_tokens: Max response tokens (None = use model default)
        """
        self.config = get_model_config(model)
        self.max_tokens = max_tokens or self.config.default_max_tokens

        api_key = os.environ.get('OPENAI_API_KEY', '')
        if not api_key:
            raise ValueError('OPENAI_API_KEY environment variable not set')

        self.client = OpenAI(base_url=self.config.base_url, api_key=api_key)

    def _build_request_kwargs(self, prompt: str, stream: bool = False) -> dict:
        """Build the kwargs dict for an API request."""
        kwargs = {
            'model': self.config.name,
            'messages': [
                {'role': 'system', 'content': GRADING_SYSTEM_PROMPT},
                {'role': 'user', 'content': prompt},
            ],
            'response_format': {
                'type': 'json_schema',
                'json_schema': {
                    'name': 'grading_result',
                    'strict': True,
                    'schema': GRADING_SCHEMA,
                },
            },
        }

        if stream:
            kwargs['stream'] = True

        if self.config.supports_temperature:
            kwargs['temperature'] = 0.3

        if self.max_tokens:
            kwargs[self.config.max_tokens_param] = self.max_tokens

        return kwargs

    def grade_streaming(
        self,
        question: str,
        official_answers: list[str],
        user_answer: str,
        requires_multiple: int | None = None,
    ) -> Generator[str, None, GradingResult]:
        """Grade an answer with streaming output."""
        prompt = create_grading_prompt(question, official_answers, user_answer, requires_multiple)
        kwargs = self._build_request_kwargs(prompt, stream=True)

        response = self.client.chat.completions.create(**kwargs)

        full_response = ''
        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                token = chunk.choices[0].delta.content
                full_response += token
                yield token

        return self._parse_response(full_response)

    def grade(
        self,
        question: str,
        official_answers: list[str],
        user_answer: str,
        requires_multiple: int | None = None,
    ) -> GradingResult:
        """Grade an answer without streaming."""
        prompt = create_grading_prompt(question, official_answers, user_answer, requires_multiple)
        kwargs = self._build_request_kwargs(prompt, stream=False)

        response = self.client.chat.completions.create(**kwargs)
        full_response = response.choices[0].message.content or ''
        return self._parse_response(full_response)

    def _parse_response(self, response_text: str) -> GradingResult:
        """Parse the structured output response into a GradingResult."""
        import json

        try:
            data = json.loads(response_text)
            return GradingResult(
                score=float(data.get('score', 0.0)),
                accepted=bool(data.get('accepted', False)),
                verdict_text=str(data.get('verdict', 'Unable to grade.')),
                explanation=str(data.get('explanation', '')),
                did_you_know=data.get('did_you_know'),
                memory_tip=data.get('memory_tip'),
                raw_feedback=response_text,
            )
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            return GradingResult(
                score=0.5,
                accepted=False,
                verdict_text='Unable to parse grading response.',
                explanation=f'Parse error: {e}',
                did_you_know=None,
                memory_tip=None,
                raw_feedback=response_text,
            )

    def check_connection(self) -> bool:
        """Check if OpenAI API is accessible."""
        try:
            self.client.models.list()
            return True
        except Exception:
            return False


def format_feedback_display(result: GradingResult) -> str:
    """Format the grading result for rich display."""
    icon = '✓' if result.accepted else '✗'
    status = 'Accepted' if result.accepted else 'Needs Work'

    why_header = 'WORKS' if result.accepted else "DOESN'T"
    lines = [
        f'{icon} TEST VERDICT: {status}',
        f'  {result.verdict_text}',
        '',
        f'📚 WHY IT {why_header}',
        f'  {result.explanation}',
    ]

    if result.did_you_know:
        lines.extend(['', '💡 DID YOU KNOW?', f'  {result.did_you_know}'])

    if result.memory_tip and not result.accepted:
        lines.extend(['', '🧠 MEMORY TIP', f'  {result.memory_tip}'])

    return '\n'.join(lines)
