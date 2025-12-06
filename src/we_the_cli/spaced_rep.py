"""SM-2 Spaced Repetition Algorithm implementation.

The SM-2 algorithm was created by Piotr Wozniak and is used by systems like Anki.
It calculates optimal review intervals based on how well the user recalls information.

Key concepts:
- E-Factor (easiness): A measure of how easy a card is (min 1.3, starts at 2.5)
- Quality (0-5): How well the user recalled the answer
- Interval: Days until next review

Quality mapping from LLM scores:
- 0.9+ → quality 5 (perfect)
- 0.7+ → quality 4 (correct with hesitation)
- 0.5+ → quality 3 (correct with difficulty)
- 0.3+ → quality 2 (incorrect, but close)
- 0.0+ → quality 0-1 (incorrect)
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

from .db import SM2State, QuizDatabase


@dataclass
class SM2Result:
    """Result of SM-2 calculation."""

    new_easiness: float
    new_interval: int
    new_repetitions: int
    next_review: datetime
    quality: int  # 0-5 quality score used


def score_to_quality(score: float) -> int:
    """Convert LLM score (0.0-1.0) to SM-2 quality (0-5).

    Args:
        score: LLM grading score from 0.0 to 1.0

    Returns:
        Quality rating from 0 to 5
    """
    if score >= 0.9:
        return 5  # Perfect response
    elif score >= 0.7:
        return 4  # Correct with hesitation
    elif score >= 0.5:
        return 3  # Correct with difficulty
    elif score >= 0.3:
        return 2  # Incorrect, but showed some knowledge
    elif score >= 0.15:
        return 1  # Completely incorrect
    else:
        return 0  # Complete blackout


def calculate_sm2(
    easiness: float,
    interval: int,
    repetitions: int,
    quality: int,
) -> SM2Result:
    """Calculate the next SM-2 state after a review.

    Args:
        easiness: Current E-Factor (starts at 2.5)
        interval: Current interval in days
        repetitions: Number of successful reviews
        quality: Quality of recall (0-5)

    Returns:
        SM2Result with new state values
    """
    # If quality < 3, reset repetitions (failed recall)
    if quality < 3:
        new_repetitions = 0
        new_interval = 1  # Review again tomorrow
    else:
        # Successful recall
        new_repetitions = repetitions + 1

        if new_repetitions == 1:
            new_interval = 1
        elif new_repetitions == 2:
            new_interval = 6
        else:
            new_interval = round(interval * easiness)

    # Update E-Factor
    # EF' = EF + (0.1 - (5 - q) * (0.08 + (5 - q) * 0.02))
    new_easiness = easiness + (0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02))

    # E-Factor minimum is 1.3
    if new_easiness < 1.3:
        new_easiness = 1.3

    # Calculate next review date
    next_review = datetime.now() + timedelta(days=new_interval)

    return SM2Result(
        new_easiness=new_easiness,
        new_interval=new_interval,
        new_repetitions=new_repetitions,
        next_review=next_review,
        quality=quality,
    )


class SpacedRepetitionScheduler:
    """Scheduler for spaced repetition reviews."""

    def __init__(self, db: QuizDatabase):
        """Initialize the scheduler.

        Args:
            db: Database connection for storing SM-2 state
        """
        self.db = db

    def process_response(self, question_id: int, llm_score: float) -> SM2Result:
        """Process a response and update the question's SM-2 state.

        Args:
            question_id: The question that was answered
            llm_score: Score from LLM grading (0.0 to 1.0)

        Returns:
            SM2Result with the new state
        """
        # Get current state or use defaults for new questions
        current_state = self.db.get_sm2_state(question_id)

        if current_state is None:
            easiness = 2.5
            interval = 0
            repetitions = 0
        else:
            easiness = current_state.easiness
            interval = current_state.interval
            repetitions = current_state.repetitions

        # Convert LLM score to SM-2 quality
        quality = score_to_quality(llm_score)

        # Calculate new state
        result = calculate_sm2(easiness, interval, repetitions, quality)

        # Save to database
        new_state = SM2State(
            question_id=question_id,
            easiness=result.new_easiness,
            interval=result.new_interval,
            repetitions=result.new_repetitions,
            next_review=result.next_review,
        )
        self.db.update_sm2_state(new_state)

        return result

    def get_review_queue(
        self,
        all_question_ids: list[int],
        include_new: bool = False,
        limit: Optional[int] = None,
    ) -> list[int]:
        """Get the queue of questions to review.

        Args:
            all_question_ids: List of all available question IDs
            include_new: Whether to include unseen questions
            limit: Maximum number of questions to return

        Returns:
            List of question IDs to review, in priority order
        """
        queue: list[int] = []

        # First, add due questions (highest priority)
        due_questions = self.db.get_due_questions()
        queue.extend(due_questions)

        # Then add new questions if requested
        if include_new:
            unseen = self.db.get_unseen_questions(all_question_ids)
            queue.extend(unseen)

        # Apply limit if specified
        if limit and len(queue) > limit:
            queue = queue[:limit]

        return queue

    def get_mastery_level(self, question_id: int) -> str:
        """Get a human-readable mastery level for a question.

        Args:
            question_id: The question ID

        Returns:
            Mastery level string
        """
        state = self.db.get_sm2_state(question_id)

        if state is None:
            return "New"

        if state.interval >= 21:
            return "Mastered"
        elif state.interval >= 7:
            return "Learning"
        elif state.repetitions >= 1:
            return "Reviewing"
        else:
            return "Struggling"

