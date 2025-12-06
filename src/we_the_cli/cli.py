"""Click CLI for we-the-cli quiz application."""

import sys
from typing import Optional

import click
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.prompt import Prompt
from rich.text import Text

from .db import QuizDatabase
from .grader import AnswerGrader, format_feedback_display
from .questions import load_questions, Question
from .spaced_rep import SpacedRepetitionScheduler
from .ui import (
    QuizUI,
    display_welcome,
    display_stats_dashboard,
    display_error,
    display_success,
    COLORS,
)


console = Console()


@click.group()
@click.version_option(version="0.1.0", prog_name="we-the-cli")
def main():
    """We The CLI - US Citizenship Test Prep with Spaced Repetition.

    A quiz app that uses LLM-powered grading and spaced repetition
    to help you master the US citizenship test.
    """
    pass


@main.command()
@click.option(
    "--new",
    is_flag=True,
    help="Include new/unseen questions in addition to due reviews",
)
@click.option(
    "-n",
    "--limit",
    type=int,
    default=None,
    help="Limit the number of questions to quiz",
)
@click.option(
    "--model",
    default="gpt-oss:20b",
    help="Ollama model to use for grading",
)
@click.option(
    "--ollama-url",
    default="http://localhost:11434/v1",
    help="Ollama API URL",
)
def start(new: bool, limit: Optional[int], model: str, ollama_url: str):
    """Start a quiz session.

    Quizzes you on questions that are due for review based on the SM-2
    spaced repetition algorithm. Use --new to also include unseen questions.
    """
    display_welcome()

    # Initialize components
    db = QuizDatabase()
    questions = load_questions()
    scheduler = SpacedRepetitionScheduler(db)
    grader = AnswerGrader(base_url=ollama_url, model=model)

    # Check Ollama connection
    console.print("[dim]Checking Ollama connection...[/dim]", end=" ")
    if not grader.check_connection():
        console.print(f"[{COLORS['incorrect']}]Failed[/{COLORS['incorrect']}]")
        display_error(
            f"Cannot connect to Ollama at {ollama_url}\n"
            "Make sure Ollama is running and the model is pulled:\n"
            f"  ollama pull {model}"
        )
        sys.exit(1)
    console.print(f"[{COLORS['correct']}]Connected[/{COLORS['correct']}]")
    console.print()

    # Get questions to review
    all_ids = [q.id for q in questions]
    queue = scheduler.get_review_queue(all_ids, include_new=new, limit=limit)

    if not queue:
        if new:
            display_success("No questions available. You've mastered everything!")
        else:
            console.print(
                f"[{COLORS['info']}]No questions due for review.[/{COLORS['info']}]\n"
                "Use [bold]--new[/bold] to practice with unseen questions.\n"
            )
        return

    total = len(queue)
    console.print(f"[bold]Starting quiz with {total} questions[/bold]\n")
    console.print("[dim]Type your answer and press Enter. Type 'q' to quit.[/dim]\n")

    # Initialize UI
    ui = QuizUI(db, len(questions))

    # Quiz loop
    for i, question_id in enumerate(queue, 1):
        question = questions.get(question_id)
        if question is None:
            continue

        ui.set_question(question, i, total)

        # Display using live layout
        with Live(ui.render(), console=console, refresh_per_second=10) as live:
            # Wait for display to settle
            live.update(ui.render())

        # Get user input (outside of Live context to avoid input issues)
        console.print()
        try:
            user_answer = Prompt.ask(
                f"[{COLORS['question']}]Your answer[/{COLORS['question']}]"
            )
        except (KeyboardInterrupt, EOFError):
            console.print("\n")
            break

        if user_answer.lower() == "q":
            console.print("\n[dim]Quiz ended.[/dim]\n")
            break

        if not user_answer.strip():
            console.print(f"[{COLORS['incorrect']}]Please provide an answer.[/{COLORS['incorrect']}]\n")
            continue

        # Grade the answer
        console.print(f"\n[dim]Grading...[/dim]")

        try:
            # Use streaming grading
            feedback_buffer = ""
            result = None

            # Collect streaming response
            gen = grader.grade_streaming(
                question.question,
                question.answers,
                user_answer,
                question.requires_multiple,
            )

            # Stream tokens
            try:
                while True:
                    token = next(gen)
                    feedback_buffer += token
            except StopIteration as e:
                result = e.value

            if result is None:
                # Fallback to non-streaming
                result = grader.grade(
                    question.question,
                    question.answers,
                    user_answer,
                    question.requires_multiple,
                )

            # Format and display feedback
            feedback_display = format_feedback_display(result)

            # Color based on result
            status_color = COLORS["correct"] if result.accepted else COLORS["incorrect"]
            status_icon = "✓" if result.accepted else "✗"

            console.print()
            console.print(
                Panel(
                    feedback_display,
                    title=f"[{status_color}]{status_icon} Feedback[/{status_color}]",
                    border_style=status_color,
                    padding=(1, 2),
                )
            )
            console.print()

            # Update statistics
            ui.record_answer(result.accepted)

            # Record in database
            db.record_response(
                question_id=question.id,
                user_answer=user_answer,
                llm_score=result.score,
                llm_feedback=result.raw_feedback,
            )
            db.update_daily_stats(result.score)

            # Update spaced repetition
            sm2_result = scheduler.process_response(question.id, result.score)

            # Show next review info
            if result.accepted:
                console.print(
                    f"[dim]Next review in {sm2_result.new_interval} day(s)[/dim]\n"
                )
            else:
                console.print(
                    f"[dim]This question will appear again soon for practice[/dim]\n"
                )

        except Exception as e:
            display_error(f"Grading failed: {e}")
            continue

        # Separator between questions
        if i < total:
            console.print("─" * 50)
            console.print()

    # End of quiz summary
    console.print()
    session_stats = db.get_session_stats(ui.stats_panel.session_start)
    if session_stats["answered"] > 0:
        pct = int((session_stats["correct"] / session_stats["answered"]) * 100)
        console.print(
            Panel(
                f"[bold]Session Complete![/bold]\n\n"
                f"Questions: {session_stats['answered']}\n"
                f"Correct: {session_stats['correct']} ({pct}%)\n"
                f"Average Score: {int(session_stats['avg_score'] * 100)}%",
                title="[bold]Summary[/bold]",
                border_style=COLORS["gold"],
                padding=(1, 2),
            )
        )
    console.print()

    db.close()


@main.command()
def stats():
    """Show your quiz statistics and progress."""
    display_welcome()

    db = QuizDatabase()
    questions = load_questions()

    display_stats_dashboard(db, len(questions))

    db.close()


@main.command()
@click.confirmation_option(
    prompt="Are you sure you want to reset all progress?"
)
def reset():
    """Reset all quiz progress.

    This will delete all response history, SM-2 state, and statistics.
    Your progress cannot be recovered.
    """
    db = QuizDatabase()
    db.reset()
    db.close()

    display_success("All progress has been reset.")


@main.command()
@click.option(
    "--model",
    default="gpt-oss:20b",
    help="Ollama model to check",
)
@click.option(
    "--ollama-url",
    default="http://localhost:11434/v1",
    help="Ollama API URL",
)
def check(model: str, ollama_url: str):
    """Check if Ollama is running and configured correctly."""
    display_welcome()

    console.print("[bold]Checking setup...[/bold]\n")

    # Check Ollama
    console.print(f"  Ollama URL: {ollama_url}")
    grader = AnswerGrader(base_url=ollama_url, model=model)

    if grader.check_connection():
        console.print(f"  Status: [{COLORS['correct']}]Connected[/{COLORS['correct']}]")
        console.print(f"  Model: {model}")
    else:
        console.print(f"  Status: [{COLORS['incorrect']}]Not connected[/{COLORS['incorrect']}]")
        console.print(f"\n  To fix this:")
        console.print(f"    1. Start Ollama: [bold]ollama serve[/bold]")
        console.print(f"    2. Pull model: [bold]ollama pull {model}[/bold]")
        sys.exit(1)

    console.print()

    # Check database
    db = QuizDatabase()
    overall = db.get_overall_stats()
    console.print(f"  Database: {db.db_path}")
    console.print(f"  Questions seen: {overall['total_seen']}")
    db.close()

    console.print()

    # Check questions
    questions = load_questions()
    console.print(f"  Question bank: {len(questions)} questions loaded")

    console.print()
    display_success("Everything looks good!")


if __name__ == "__main__":
    main()

