"""Rich terminal UI components.

Provides:
- Split-screen layout with quiz on left, stats on right
- Live updating stats panel
- Streaming LLM feedback display
- Progress bars and sparklines
"""

from datetime import datetime
from typing import Optional

from rich.console import Console, Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.progress import Progress, BarColumn, TextColumn, SpinnerColumn
from rich.style import Style
from rich.table import Table
from rich.text import Text

from .db import QuizDatabase
from .questions import Question


# Color scheme
COLORS = {
    "correct": "#4CAF50",  # Green
    "incorrect": "#FF5722",  # Orange
    "info": "#2196F3",  # Blue
    "question": "#9C27B0",  # Purple
    "gold": "#FFD700",  # Gold for streaks/achievements
    "muted": "#666666",  # Muted text
}


def create_sparkline(values: list[float], width: int = 7) -> str:
    """Create a sparkline from values.

    Args:
        values: List of values (0.0 to 1.0)
        width: Number of characters

    Returns:
        Sparkline string
    """
    if not values:
        return "░" * width

    blocks = "▁▂▃▄▅▆▇█"

    # Normalize values to 0-1 range
    max_val = max(values) if max(values) > 0 else 1
    normalized = [v / max_val for v in values]

    # Take last 'width' values
    recent = normalized[-width:] if len(normalized) >= width else normalized

    # Pad with empty blocks if needed
    while len(recent) < width:
        recent.insert(0, 0)

    result = ""
    for v in recent:
        idx = min(int(v * (len(blocks) - 1)), len(blocks) - 1)
        result += blocks[idx]

    return result


def create_progress_bar(current: int, total: int, width: int = 10) -> str:
    """Create a simple progress bar.

    Args:
        current: Current value
        total: Maximum value
        width: Bar width in characters

    Returns:
        Progress bar string
    """
    if total == 0:
        return "░" * width

    filled = int((current / total) * width)
    empty = width - filled

    return "━" * filled + "░" * empty


class StatsPanel:
    """Live-updating statistics panel."""

    def __init__(self, db: QuizDatabase, total_questions: int = 128):
        """Initialize the stats panel.

        Args:
            db: Database connection
            total_questions: Total number of questions in the bank
        """
        self.db = db
        self.total_questions = total_questions
        self.session_start = datetime.now()
        self.session_correct = 0
        self.session_answered = 0
        self.current_streak = 0

    def update_session(self, correct: bool) -> None:
        """Update session statistics after an answer.

        Args:
            correct: Whether the answer was accepted
        """
        self.session_answered += 1
        if correct:
            self.session_correct += 1
            self.current_streak += 1
        else:
            self.current_streak = 0

    def render(self) -> Panel:
        """Render the stats panel.

        Returns:
            Rich Panel containing stats display
        """
        overall = self.db.get_overall_stats()
        weekly_trend = self.db.get_weekly_trend()

        # Session stats
        session_pct = (
            int((self.session_correct / self.session_answered) * 100)
            if self.session_answered > 0
            else 0
        )

        session_bar = create_progress_bar(self.session_correct, max(self.session_answered, 1))

        # Overall stats
        overall_pct = int(overall["avg_score"] * 100)
        mastery_pct = (
            int((overall["mastered"] / self.total_questions) * 100)
            if self.total_questions > 0
            else 0
        )

        # Build the display
        content = Text()

        # Session section
        content.append("SESSION\n", style=f"bold {COLORS['info']}")
        content.append(f"{session_bar} ", style=COLORS["correct"])
        content.append(f"{self.session_correct}/{self.session_answered}\n")
        content.append(f"Correct: {self.session_correct}  ({session_pct}%)\n")

        # Streak with fire emoji
        streak_style = COLORS["gold"] if self.current_streak >= 3 else COLORS["muted"]
        streak_icon = "🔥 " if self.current_streak >= 3 else ""
        content.append(f"Streak: {streak_icon}{self.current_streak}\n", style=streak_style)

        content.append("\n")

        # Overall section
        content.append("OVERALL\n", style=f"bold {COLORS['info']}")
        overall_bar = create_progress_bar(overall_pct, 100)
        content.append(f"{overall_bar} {overall_pct}%\n", style=COLORS["correct"])
        content.append(f"Mastered: {overall['mastered']}/{self.total_questions}\n")
        content.append(f"Due today: {overall['due_count']}\n")

        content.append("\n")

        # Weekly trend
        sparkline = create_sparkline(weekly_trend)
        trend_direction = ""
        if len(weekly_trend) >= 2 and weekly_trend[-1] > weekly_trend[-2]:
            trend_direction = " ↑"
        elif len(weekly_trend) >= 2 and weekly_trend[-1] < weekly_trend[-2]:
            trend_direction = " ↓"

        content.append("7-DAY TREND\n", style=f"bold {COLORS['info']}")
        content.append(f"{sparkline}{trend_direction}\n", style=COLORS["gold"])

        return Panel(
            content,
            title="[bold]Stats[/bold]",
            border_style=COLORS["info"],
            padding=(0, 1),
        )


class QuizUI:
    """Main quiz user interface."""

    def __init__(self, db: QuizDatabase, total_questions: int = 128):
        """Initialize the quiz UI.

        Args:
            db: Database connection
            total_questions: Total questions in bank
        """
        self.console = Console()
        self.db = db
        self.stats_panel = StatsPanel(db, total_questions)
        self.current_question: Optional[Question] = None
        self.question_number = 0
        self.total_in_session = 0
        self.feedback_text = ""

    def create_layout(self) -> Layout:
        """Create the split-screen layout.

        Returns:
            Rich Layout object
        """
        layout = Layout()
        layout.split_row(
            Layout(name="quiz", ratio=2),
            Layout(name="stats", ratio=1),
        )
        return layout

    def render_question_panel(self) -> Panel:
        """Render the current question panel.

        Returns:
            Rich Panel with question display
        """
        if self.current_question is None:
            return Panel(
                Text("No question loaded.", style="dim"),
                title="[bold]Quiz[/bold]",
                border_style=COLORS["question"],
            )

        content = Text()

        # Header with question number and difficulty
        q = self.current_question
        starred = "⭐ " if q.starred else ""
        difficulty_color = {
            1: COLORS["correct"],
            2: COLORS["correct"],
            3: COLORS["gold"],
            4: COLORS["incorrect"],
            5: COLORS["incorrect"],
        }.get(q.difficulty, COLORS["muted"])

        content.append(
            f"Question {self.question_number} of {self.total_in_session}",
            style="bold",
        )
        content.append(f"  {starred}", style=COLORS["gold"])
        content.append(f"{q.difficulty_label}\n\n", style=difficulty_color)

        # Category
        content.append(f"{q.section}\n", style=f"dim italic")

        # Question text
        content.append(f"\n{q.question}\n", style=f"bold {COLORS['question']}")

        # Feedback area
        if self.feedback_text:
            content.append("\n" + "─" * 40 + "\n\n")
            content.append(self.feedback_text)

        return Panel(
            content,
            title="[bold]We The CLI[/bold]",
            subtitle=f"[dim]{q.category}[/dim]" if q else None,
            border_style=COLORS["question"],
            padding=(1, 2),
        )

    def render(self) -> Layout:
        """Render the complete UI.

        Returns:
            Rich Layout with quiz and stats
        """
        layout = self.create_layout()
        layout["quiz"].update(self.render_question_panel())
        layout["stats"].update(self.stats_panel.render())
        return layout

    def set_question(self, question: Question, number: int, total: int) -> None:
        """Set the current question.

        Args:
            question: The question to display
            number: Question number in session
            total: Total questions in session
        """
        self.current_question = question
        self.question_number = number
        self.total_in_session = total
        self.feedback_text = ""

    def set_feedback(self, feedback: str) -> None:
        """Set the feedback text.

        Args:
            feedback: Feedback text to display
        """
        self.feedback_text = feedback

    def append_feedback(self, text: str) -> None:
        """Append to the feedback text (for streaming).

        Args:
            text: Text to append
        """
        self.feedback_text += text

    def record_answer(self, correct: bool) -> None:
        """Record an answer in session stats.

        Args:
            correct: Whether the answer was accepted
        """
        self.stats_panel.update_session(correct)


def display_welcome() -> None:
    """Display the welcome screen."""
    console = Console()

    title = Text()
    title.append("╭─────────────────────────────────────────╮\n", style=COLORS["question"])
    title.append("│         ", style=COLORS["question"])
    title.append("WE THE CLI", style=f"bold {COLORS['gold']}")
    title.append("                   │\n", style=COLORS["question"])
    title.append("│   ", style=COLORS["question"])
    title.append("US Citizenship Test Prep", style="italic")
    title.append("            │\n", style=COLORS["question"])
    title.append("╰─────────────────────────────────────────╯", style=COLORS["question"])

    console.print()
    console.print(title)
    console.print()


def display_stats_dashboard(db: QuizDatabase, total_questions: int = 128) -> None:
    """Display the full statistics dashboard.

    Args:
        db: Database connection
        total_questions: Total questions in bank
    """
    console = Console()
    overall = db.get_overall_stats()
    weekly_trend = db.get_weekly_trend()

    # Create the dashboard
    console.print()
    console.print(
        Panel(
            "[bold]We The CLI Stats[/bold]",
            style=COLORS["question"],
            padding=(0, 2),
        )
    )
    console.print()

    # Overall progress
    mastery_pct = int((overall["mastered"] / total_questions) * 100)
    overall_pct = int(overall["avg_score"] * 100)

    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Label", style="bold")
    table.add_column("Value")

    table.add_row(
        "Overall Mastery:",
        f"{create_progress_bar(mastery_pct, 100)} {mastery_pct}%",
    )
    table.add_row(
        "Questions Seen:",
        f"{overall['total_seen']}/{total_questions}",
    )
    table.add_row(
        "Average Score:",
        f"{overall_pct}%",
    )
    table.add_row(
        "Due for Review:",
        str(overall["due_count"]),
    )
    table.add_row(
        "Current Streak:",
        f"🔥 {overall['streak']} days" if overall["streak"] > 0 else "0 days",
    )

    console.print(table)
    console.print()

    # Weekly trend
    sparkline = create_sparkline(weekly_trend, width=14)
    trend_msg = ""
    if len(weekly_trend) >= 2:
        diff = weekly_trend[-1] - weekly_trend[0]
        if diff > 0.1:
            trend_msg = " (improving!)"
        elif diff < -0.1:
            trend_msg = " (keep practicing!)"

    console.print(f"  7-Day Trend: {sparkline}{trend_msg}", style=COLORS["gold"])
    console.print()


def display_error(message: str) -> None:
    """Display an error message.

    Args:
        message: Error message to display
    """
    console = Console()
    console.print(f"\n[bold {COLORS['incorrect']}]Error:[/bold {COLORS['incorrect']}] {message}\n")


def display_success(message: str) -> None:
    """Display a success message.

    Args:
        message: Success message to display
    """
    console = Console()
    console.print(f"\n[bold {COLORS['correct']}]✓[/bold {COLORS['correct']}] {message}\n")

