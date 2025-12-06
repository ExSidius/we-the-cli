"""Click CLI for we-the-cli quiz application."""

import sys

import click
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.prompt import Prompt

from .db import QuizDatabase
from .grader import (
    DEFAULT_MODEL,
    AnswerGrader,
    format_feedback_display,
    list_available_models,
)
from .questions import load_questions
from .spaced_rep import SpacedRepetitionScheduler
from .ui import (
    COLORS,
    QuizUI,
    display_error,
    display_stats_dashboard,
    display_success,
    display_welcome,
)

console = Console()


@click.group()
@click.version_option(version='0.1.0', prog_name='we-the-cli')
def main():
    """We The CLI - US Citizenship Test Prep with Spaced Repetition.

    A quiz app that uses LLM-powered grading and spaced repetition
    to help you master the US citizenship test.
    """
    pass


@main.command()
@click.option(
    '--new',
    is_flag=True,
    help='Include new/unseen questions in addition to due reviews',
)
@click.option(
    '-n',
    '--limit',
    type=int,
    default=None,
    help='Limit the number of questions to quiz',
)
@click.option(
    '--model',
    '-m',
    default=DEFAULT_MODEL,
    help=f'Model to use for grading (default: {DEFAULT_MODEL})',
)
def start(new: bool, limit: int | None, model: str):
    """Start a quiz session.

    Quizzes you on questions that are due for review based on spaced
    repetition. Use --new to also include unseen questions.
    """
    display_welcome()

    # Initialize components
    db = QuizDatabase()
    questions = load_questions()
    scheduler = SpacedRepetitionScheduler(db)

    try:
        grader = AnswerGrader(model=model)
    except ValueError as e:
        display_error(str(e))
        sys.exit(1)

    # Check API connection
    console.print(f'[dim]Connecting to OpenAI ({model})...[/dim]', end=' ')
    if not grader.check_connection():
        console.print(f"[{COLORS['incorrect']}]Failed[/{COLORS['incorrect']}]")
        display_error('Cannot connect to OpenAI API. Check your OPENAI_API_KEY.')
        sys.exit(1)
    console.print(f"[{COLORS['correct']}]Connected[/{COLORS['correct']}]")
    console.print()

    # Get questions to review
    all_ids = [q.id for q in questions]

    # Auto-include new questions if this is first run (no questions seen yet)
    overall_stats = db.get_overall_stats()
    is_first_run = overall_stats['total_seen'] == 0
    include_new = new or is_first_run

    # Build difficulty map - unseen questions always go hardest first
    difficulty_map = {q.id: q.difficulty for q in questions}

    queue = scheduler.get_review_queue(
        all_ids,
        include_new=include_new,
        limit=limit,
        question_difficulties=difficulty_map,
    )

    if not queue:
        display_error('No questions available. Check that questions.yaml is loaded correctly.')
        return

    if is_first_run:
        console.print(f"[{COLORS['info']}]Welcome! Let's get started with your first questions.[/{COLORS['info']}]\n")

    total = len(queue)
    console.print(f'[bold]Starting quiz with {total} questions[/bold]\n')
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
            live.update(ui.render())

        # Get user input (outside of Live context to avoid input issues)
        console.print()
        try:
            user_answer = Prompt.ask(f"[{COLORS['question']}]Your answer[/{COLORS['question']}]")
        except (KeyboardInterrupt, EOFError):
            console.print('\n')
            break

        if user_answer.lower() == 'q':
            console.print('\n[dim]Quiz ended.[/dim]\n')
            break

        if not user_answer.strip():
            console.print(f"[{COLORS['incorrect']}]Please provide an answer.[/{COLORS['incorrect']}]\n")
            continue

        # Grade the answer
        console.print('\n[dim]Grading...[/dim]')

        try:
            # Use streaming grading
            feedback_buffer = ''
            result = None

            gen = grader.grade_streaming(
                question.question,
                question.answers,
                user_answer,
                question.requires_multiple,
            )

            try:
                while True:
                    token = next(gen)
                    feedback_buffer += token
            except StopIteration as e:
                result = e.value

            if result is None:
                result = grader.grade(
                    question.question,
                    question.answers,
                    user_answer,
                    question.requires_multiple,
                )

            # Format and display feedback
            feedback_display = format_feedback_display(result)
            status_color = COLORS['correct'] if result.accepted else COLORS['incorrect']
            status_icon = '✓' if result.accepted else '✗'

            console.print()
            console.print(
                Panel(
                    feedback_display,
                    title=f'[{status_color}]{status_icon} Feedback[/{status_color}]',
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
                if sm2_result.new_repetitions >= 5:
                    console.print('[dim]Great! This one is well learned.[/dim]')
                else:
                    console.print(f'[dim]Will cycle back after ~{sm2_result.new_interval} other questions[/dim]')
            else:
                console.print('[dim]This question will come back soon for more practice[/dim]')

            # Wait for user to acknowledge before moving on
            if i < total:
                console.print()
                try:
                    Prompt.ask(f'[{COLORS["muted"]}]Press Enter to continue[/{COLORS["muted"]}]')
                except (KeyboardInterrupt, EOFError):
                    console.print('\n')
                    break

        except Exception as e:
            display_error(f'Grading failed: {e}')
            continue

        # Separator between questions
        if i < total:
            console.print('─' * 50)
            console.print()

    # End of quiz summary
    console.print()
    session_stats = db.get_session_stats(ui.stats_panel.session_start)
    if session_stats['answered'] > 0:
        pct = int((session_stats['correct'] / session_stats['answered']) * 100)
        console.print(
            Panel(
                f"[bold]Session Complete![/bold]\n\n"
                f"Questions: {session_stats['answered']}\n"
                f"Correct: {session_stats['correct']} ({pct}%)\n"
                f"Average Score: {int(session_stats['avg_score'] * 100)}%",
                title='[bold]Summary[/bold]',
                border_style=COLORS['gold'],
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
@click.confirmation_option(prompt='Are you sure you want to reset all progress?')
def reset():
    """Reset all quiz progress.

    This will delete all response history, SM-2 state, and statistics.
    Your progress cannot be recovered.
    """
    db = QuizDatabase()
    db.reset()
    db.close()

    display_success('All progress has been reset.')


@main.command()
@click.option(
    '--model',
    '-m',
    default=DEFAULT_MODEL,
    help=f'Model to check (default: {DEFAULT_MODEL})',
)
def check(model: str):
    """Check if OpenAI API is configured correctly."""
    display_welcome()

    console.print('[bold]Checking setup...[/bold]\n')

    # Check OpenAI
    console.print(f'  Model: {model}')
    try:
        grader = AnswerGrader(model=model)
        if grader.check_connection():
            console.print(f"  API Status: [{COLORS['correct']}]Connected[/{COLORS['correct']}]")
        else:
            console.print(f"  API Status: [{COLORS['incorrect']}]Not connected[/{COLORS['incorrect']}]")
            console.print('\n  Check that OPENAI_API_KEY is set correctly.')
            sys.exit(1)
    except ValueError as e:
        console.print(f"  API Status: [{COLORS['incorrect']}]{e}[/{COLORS['incorrect']}]")
        sys.exit(1)

    console.print()

    # Check database
    db = QuizDatabase()
    overall = db.get_overall_stats()
    console.print(f'  Database: {db.db_path}')
    console.print(f"  Questions seen: {overall['total_seen']}")
    db.close()

    console.print()

    # Check questions
    questions = load_questions()
    console.print(f'  Question bank: {len(questions)} questions loaded')

    console.print()
    display_success('Everything looks good!')


@main.command()
@click.option(
    '--models',
    '-m',
    multiple=True,
    default=[DEFAULT_MODEL],
    help='Models to benchmark (can specify multiple)',
)
@click.option(
    '--max-tokens',
    type=int,
    default=300,
    help='Max tokens for response',
)
@click.option(
    '--runs',
    '-n',
    type=int,
    default=3,
    help='Number of runs per model',
)
def benchmark(models: tuple[str, ...], max_tokens: int, runs: int):
    """Benchmark different models for grading speed and quality.

    Examples:
        we-the-cli benchmark -m gpt-4o-mini -m gpt-4o --runs 3
        we-the-cli benchmark -m gpt-5-nano -m gpt-5-mini --runs 5
    """
    import time

    from rich.table import Table

    display_welcome()

    console.print('[bold]Using OpenAI API[/bold]')
    console.print(f'[dim]Available models: {", ".join(list_available_models())}[/dim]\n')

    # Test data
    test_cases = [
        {
            'question': 'What is the supreme law of the land?',
            'answers': ['the Constitution'],
            'user_answer': 'The Constitution',
            'expected': True,
        },
        {
            'question': 'How many U.S. Senators are there?',
            'answers': ['one hundred (100)'],
            'user_answer': '100 senators',
            'expected': True,
        },
        {
            'question': 'What are two rights in the Declaration of Independence?',
            'answers': ['life', 'liberty', 'pursuit of happiness'],
            'user_answer': 'freedom and the right to bear arms',
            'expected': False,
        },
    ]

    console.print(f'[bold]Benchmarking {len(models)} model(s) with {runs} runs each[/bold]')
    console.print(f'[dim]Max tokens: {max_tokens}[/dim]\n')

    results: dict[str, dict] = {}

    for model in models:
        console.print(f'[bold cyan]Testing: {model}[/bold cyan]')

        try:
            grader = AnswerGrader(model=model, max_tokens=max_tokens)
        except ValueError as e:
            console.print(f"  [{COLORS['incorrect']}]✗ {e}[/{COLORS['incorrect']}]")
            continue

        if not grader.check_connection():
            console.print(f"  [{COLORS['incorrect']}]✗ Cannot connect[/{COLORS['incorrect']}]")
            continue

        times: list[float] = []
        correct_grades = 0
        total_grades = 0

        for _run in range(runs):
            for tc in test_cases:
                start = time.time()
                try:
                    result = grader.grade(
                        tc['question'],
                        tc['answers'],
                        tc['user_answer'],
                        requires_multiple=None,
                    )
                    elapsed = time.time() - start
                    times.append(elapsed)

                    if result.accepted == tc['expected']:
                        correct_grades += 1
                    total_grades += 1

                except Exception as e:
                    console.print(f"  [{COLORS['incorrect']}]Error: {e}[/{COLORS['incorrect']}]")

        if times:
            avg_time = sum(times) / len(times)
            min_time = min(times)
            max_time = max(times)
            accuracy = (correct_grades / total_grades * 100) if total_grades > 0 else 0

            results[model] = {
                'avg': avg_time,
                'min': min_time,
                'max': max_time,
                'accuracy': accuracy,
                'runs': len(times),
            }

            console.print(f'  ✓ Avg: {avg_time:.2f}s | Range: {min_time:.2f}s - {max_time:.2f}s | Accuracy: {accuracy:.0f}%')
        console.print()

    # Summary table
    if results:
        table = Table(title='Benchmark Results', border_style=COLORS['gold'])
        table.add_column('Model', style='bold')
        table.add_column('Avg Time', justify='right')
        table.add_column('Min', justify='right')
        table.add_column('Max', justify='right')
        table.add_column('Accuracy', justify='right')
        table.add_column('Runs', justify='right')

        sorted_models = sorted(results.items(), key=lambda x: x[1]['avg'])

        for i, (model, stats) in enumerate(sorted_models):
            speed_indicator = '🥇' if i == 0 else ('🥈' if i == 1 else '')
            table.add_row(
                f'{speed_indicator} {model}',
                f"{stats['avg']:.2f}s",
                f"{stats['min']:.2f}s",
                f"{stats['max']:.2f}s",
                f"{stats['accuracy']:.0f}%",
                str(stats['runs']),
            )

        console.print(table)

        if len(sorted_models) > 1:
            winner = sorted_models[0][0]
            speedup = sorted_models[-1][1]['avg'] / sorted_models[0][1]['avg']
            console.print(f'\n[bold green]Winner: {winner}[/bold green] ({speedup:.1f}x faster)')


@main.command('models')
def list_models():
    """List available models for grading."""
    display_welcome()

    console.print('[bold]Available Models:[/bold]\n')
    for model in list_available_models():
        default_marker = ' [dim](default)[/dim]' if model == DEFAULT_MODEL else ''
        console.print(f'  • {model}{default_marker}')

    console.print('\n[dim]Use --model/-m to select a different model.[/dim]')


if __name__ == '__main__':
    main()
