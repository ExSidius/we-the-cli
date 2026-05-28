"""DuckDB persistence layer for quiz state and history."""

import contextlib
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import duckdb


def get_db_path() -> Path:
    """Get the path to the quiz database."""
    cache_dir = Path.home() / '.cache' / 'we-the-cli'
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / 'quiz.db'


@dataclass
class Response:
    """A single user response to a question."""

    id: int
    question_id: int
    user_answer: str
    llm_score: float
    llm_feedback: str
    timestamp: datetime


@dataclass
class SM2State:
    """SM-2 spaced repetition state for a question."""

    question_id: int
    easiness: float  # E-Factor (2.5 default)
    interval: int  # Days until next review
    repetitions: int  # Number of successful reviews
    next_review: datetime

    @property
    def is_due(self) -> bool:
        """Check if this question is due for review."""
        return datetime.now() >= self.next_review


@dataclass
class DailyStats:
    """Aggregated daily statistics."""

    date: date
    questions_answered: int
    avg_score: float
    streak: int


class QuizDatabase:
    """Database manager for quiz state."""

    def __init__(self, db_path: Path | None = None):
        """Initialize the database connection.

        Args:
            db_path: Path to database file. Defaults to ~/.cache/we-the-cli/quiz.db
        """
        self.db_path = db_path or get_db_path()
        self.conn = duckdb.connect(str(self.db_path))
        self._init_schema()

    def _init_schema(self) -> None:
        """Initialize database schema."""
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS responses (
                id INTEGER PRIMARY KEY,
                question_id INTEGER NOT NULL,
                user_answer TEXT NOT NULL,
                llm_score FLOAT NOT NULL,
                llm_feedback TEXT NOT NULL,
                timestamp TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS sm2_state (
                question_id INTEGER PRIMARY KEY,
                easiness FLOAT NOT NULL DEFAULT 2.5,
                interval INTEGER NOT NULL DEFAULT 1,
                repetitions INTEGER NOT NULL DEFAULT 0,
                next_review TIMESTAMP NOT NULL
            )
        """)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS daily_stats (
                date DATE PRIMARY KEY,
                questions_answered INTEGER NOT NULL DEFAULT 0,
                avg_score FLOAT NOT NULL DEFAULT 0.0,
                streak INTEGER NOT NULL DEFAULT 0
            )
        """)

        # Create sequence for response IDs if it doesn't exist
        with contextlib.suppress(duckdb.CatalogException):
            self.conn.execute('CREATE SEQUENCE IF NOT EXISTS response_id_seq START 1')

    def record_response(self, question_id: int, user_answer: str, llm_score: float, llm_feedback: str) -> Response:
        """Record a user's response to a question.

        Args:
            question_id: The question that was answered
            user_answer: The user's answer text
            llm_score: Score from LLM grading (0.0 to 1.0)
            llm_feedback: Detailed feedback from LLM

        Returns:
            The recorded Response object
        """
        timestamp = datetime.now()

        result = self.conn.execute(
            """
            INSERT INTO responses (id, question_id, user_answer, llm_score, llm_feedback, timestamp)
            VALUES (nextval('response_id_seq'), ?, ?, ?, ?, ?)
            RETURNING id
        """,
            [question_id, user_answer, llm_score, llm_feedback, timestamp],
        ).fetchone()

        response_id = result[0] if result else 0

        return Response(
            id=response_id,
            question_id=question_id,
            user_answer=user_answer,
            llm_score=llm_score,
            llm_feedback=llm_feedback,
            timestamp=timestamp,
        )

    def get_sm2_state(self, question_id: int) -> SM2State | None:
        """Get the SM-2 state for a question.

        Args:
            question_id: The question ID

        Returns:
            SM2State if exists, None if question hasn't been seen
        """
        result = self.conn.execute(
            """
            SELECT question_id, easiness, interval, repetitions, next_review
            FROM sm2_state
            WHERE question_id = ?
        """,
            [question_id],
        ).fetchone()

        if result is None:
            return None

        return SM2State(
            question_id=result[0],
            easiness=result[1],
            interval=result[2],
            repetitions=result[3],
            next_review=result[4],
        )

    def update_sm2_state(self, state: SM2State) -> None:
        """Update or insert SM-2 state for a question.

        Args:
            state: The SM2State to save
        """
        self.conn.execute(
            """
            INSERT INTO sm2_state (question_id, easiness, interval, repetitions, next_review)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT (question_id) DO UPDATE SET
                easiness = EXCLUDED.easiness,
                interval = EXCLUDED.interval,
                repetitions = EXCLUDED.repetitions,
                next_review = EXCLUDED.next_review
        """,
            [
                state.question_id,
                state.easiness,
                state.interval,
                state.repetitions,
                state.next_review,
            ],
        )

    def get_due_questions(self, limit: int | None = None) -> list[int]:
        """Get question IDs that are due for review.

        Args:
            limit: Maximum number of questions to return

        Returns:
            List of question IDs due for review, ordered by next_review
        """
        query = """
            SELECT question_id
            FROM sm2_state
            WHERE next_review <= CURRENT_TIMESTAMP
            ORDER BY next_review ASC
        """
        if limit:
            query += f' LIMIT {limit}'

        results = self.conn.execute(query).fetchall()
        return [row[0] for row in results]

    def get_unseen_questions(self, all_question_ids: list[int]) -> list[int]:
        """Get question IDs that haven't been seen yet.

        Args:
            all_question_ids: List of all possible question IDs

        Returns:
            List of question IDs not in sm2_state
        """
        seen_ids = set(row[0] for row in self.conn.execute('SELECT question_id FROM sm2_state').fetchall())
        return [qid for qid in all_question_ids if qid not in seen_ids]

    def get_weakest_questions(self, limit: int = 10) -> list[int]:
        """Get the weakest questions (lowest easiness factor) for reinforcement.

        These are questions the user struggles with most. Used when nothing
        is technically "due" but we want to give them practice material.

        Args:
            limit: Maximum number of questions to return

        Returns:
            List of question IDs sorted by weakness (lowest easiness first)
        """
        results = self.conn.execute(
            """
            SELECT question_id
            FROM sm2_state
            ORDER BY easiness ASC, next_review ASC
            LIMIT ?
        """,
            [limit],
        ).fetchall()
        return [row[0] for row in results]

    def update_daily_stats(self, score: float) -> None:
        """Update daily statistics with a new response.

        Args:
            score: The score from the latest response (0.0 to 1.0)
        """
        today = date.today()

        # Get existing stats for today
        result = self.conn.execute(
            'SELECT questions_answered, avg_score FROM daily_stats WHERE date = ?',
            [today],
        ).fetchone()

        if result is None:
            # First response today - check yesterday for streak
            yesterday = self.conn.execute(
                'SELECT streak FROM daily_stats WHERE date = ? - INTERVAL 1 DAY',
                [today],
            ).fetchone()
            streak = (yesterday[0] + 1) if yesterday else 1

            self.conn.execute(
                """
                INSERT INTO daily_stats (date, questions_answered, avg_score, streak)
                VALUES (?, 1, ?, ?)
            """,
                [today, score, streak],
            )
        else:
            # Update existing stats
            old_count, old_avg = result
            new_count = old_count + 1
            new_avg = ((old_avg * old_count) + score) / new_count

            self.conn.execute(
                """
                UPDATE daily_stats
                SET questions_answered = ?, avg_score = ?
                WHERE date = ?
            """,
                [new_count, new_avg, today],
            )

    def get_overall_stats(self) -> dict:
        """Get overall performance statistics.

        Returns:
            Dictionary with stats: total_seen, total_mastered, avg_score, current_streak
        """
        # Total questions seen
        total_seen = self.conn.execute('SELECT COUNT(*) FROM sm2_state').fetchone()[0] or 0

        # Mastered = 5+ consecutive correct answers with good easiness
        mastered = self.conn.execute('SELECT COUNT(*) FROM sm2_state WHERE repetitions >= 5 AND easiness >= 2.3').fetchone()[0] or 0

        # Average score from all responses
        avg_result = self.conn.execute('SELECT AVG(llm_score) FROM responses').fetchone()
        avg_score = avg_result[0] if avg_result and avg_result[0] else 0.0

        # Current streak
        today_stats = self.conn.execute('SELECT streak FROM daily_stats WHERE date = CURRENT_DATE').fetchone()
        streak = today_stats[0] if today_stats else 0

        # Questions due today
        due_count = self.conn.execute('SELECT COUNT(*) FROM sm2_state WHERE next_review <= CURRENT_TIMESTAMP').fetchone()[0] or 0

        return {
            'total_seen': total_seen,
            'mastered': mastered,
            'avg_score': avg_score,
            'streak': streak,
            'due_count': due_count,
        }

    def get_session_stats(self, session_start: datetime) -> dict:
        """Get statistics for the current session.

        Args:
            session_start: When this session started

        Returns:
            Dictionary with session stats
        """
        result = self.conn.execute(
            """
            SELECT COUNT(*), AVG(llm_score), SUM(CASE WHEN llm_score >= 0.7 THEN 1 ELSE 0 END)
            FROM responses
            WHERE timestamp >= ?
        """,
            [session_start],
        ).fetchone()

        if result and result[0]:
            return {
                'answered': result[0],
                'avg_score': result[1] or 0.0,
                'correct': result[2] or 0,
            }

        return {'answered': 0, 'avg_score': 0.0, 'correct': 0}

    def get_weekly_trend(self) -> list[float]:
        """Get the 7-day score trend.

        Returns:
            List of 7 average scores (oldest to newest), 0.0 for days with no data
        """
        results = self.conn.execute("""
            WITH last_7_days AS (
                SELECT CURRENT_DATE - INTERVAL (i || ' days') AS day
                FROM generate_series(6, 0, -1) AS t(i)
            )
            SELECT COALESCE(d.avg_score, 0.0)
            FROM last_7_days l
            LEFT JOIN daily_stats d ON l.day = d.date
            ORDER BY l.day ASC
        """).fetchall()

        return [row[0] for row in results] if results else [0.0] * 7

    def get_category_stats(self) -> dict[str, dict]:
        """Get statistics broken down by category.

        Returns:
            Dict mapping category name to stats dict
        """
        # This requires joining with question data, which we don't have in DB
        # We'll compute this at the application level
        return {}

    def reset(self) -> None:
        """Reset all quiz progress."""
        self.conn.execute('DELETE FROM responses')
        self.conn.execute('DELETE FROM sm2_state')
        self.conn.execute('DELETE FROM daily_stats')

    def close(self) -> None:
        """Close the database connection."""
        self.conn.close()
