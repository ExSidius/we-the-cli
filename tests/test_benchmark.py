"""Benchmark tests for model grading performance.

Run with: uv run pytest tests/test_benchmark.py -v
Run parallel: uv run pytest tests/test_benchmark.py -v -n auto

Results are saved to tests/benchmark_results.json
"""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import pytest

from we_the_cli.grader import AnswerGrader, list_available_models

# Test cases with known expected outcomes
TEST_CASES = [
    {
        'id': 'constitution',
        'question': 'What is the supreme law of the land?',
        'answers': ['the Constitution'],
        'user_answer': 'The Constitution',
        'expected': True,
        'description': 'Exact match with different casing',
    },
    {
        'id': 'senators',
        'question': 'How many U.S. Senators are there?',
        'answers': ['one hundred (100)'],
        'user_answer': '100 senators',
        'expected': True,
        'description': 'Numeric answer with unit',
    },
    {
        'id': 'declaration_wrong',
        'question': 'What are two rights in the Declaration of Independence?',
        'answers': ['life', 'liberty', 'pursuit of happiness'],
        'user_answer': 'freedom and the right to bear arms',
        'expected': False,
        'description': 'Wrong answer (2nd Amendment not in Declaration)',
    },
    {
        'id': 'president_paraphrase',
        'question': 'What is the name of the President of the United States now?',
        'answers': ['Donald Trump', 'Trump'],
        'user_answer': 'Donald J. Trump',
        'expected': True,
        'description': 'Paraphrased correct answer',
    },
    {
        'id': 'branches_partial',
        'question': 'What are the three branches of government?',
        'answers': ['legislative', 'executive', 'judicial'],
        'user_answer': 'executive and legislative',
        'expected': False,
        'description': 'Partial answer (missing one branch)',
    },
]


@dataclass
class BenchmarkResult:
    """Result from a single benchmark run."""

    model: str
    test_id: str
    elapsed_seconds: float
    expected: bool
    actual: bool
    correct: bool
    timestamp: str


@dataclass
class ModelSummary:
    """Summary statistics for a model."""

    model: str
    avg_time: float
    min_time: float
    max_time: float
    accuracy: float
    total_runs: int
    timestamp: str


def get_results_path() -> Path:
    """Get path to benchmark results file."""
    return Path(__file__).parent / 'benchmark_results.json'


def load_results() -> dict:
    """Load existing benchmark results."""
    path = get_results_path()
    if path.exists():
        return json.loads(path.read_text())
    return {'runs': [], 'summaries': []}


def save_results(results: dict) -> None:
    """Save benchmark results to JSON."""
    path = get_results_path()
    path.write_text(json.dumps(results, indent=2))


def run_single_benchmark(model: str, test_case: dict, max_tokens: int = 300) -> BenchmarkResult:
    """Run a single benchmark for a model and test case."""
    grader = AnswerGrader(model=model, max_tokens=max_tokens)

    start = time.time()
    result = grader.grade(
        test_case['question'],
        test_case['answers'],
        test_case['user_answer'],
    )
    elapsed = time.time() - start

    return BenchmarkResult(
        model=model,
        test_id=test_case['id'],
        elapsed_seconds=elapsed,
        expected=test_case['expected'],
        actual=result.accepted,
        correct=(result.accepted == test_case['expected']),
        timestamp=datetime.now().isoformat(),
    )


def run_model_benchmarks_parallel(model: str, runs: int = 1, max_tokens: int = 300) -> list[BenchmarkResult]:
    """Run all test cases for a model in parallel."""
    results = []

    # Run each test case 'runs' times
    tasks = [(model, tc, max_tokens) for _ in range(runs) for tc in TEST_CASES]

    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = {executor.submit(run_single_benchmark, *task): task for task in tasks}

        for future in as_completed(futures):
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                print(f'Benchmark failed: {e}')

    return results


def calculate_summary(model: str, results: list[BenchmarkResult]) -> ModelSummary:
    """Calculate summary statistics for a model's results."""
    times = [r.elapsed_seconds for r in results]
    correct = sum(1 for r in results if r.correct)

    return ModelSummary(
        model=model,
        avg_time=sum(times) / len(times),
        min_time=min(times),
        max_time=max(times),
        accuracy=correct / len(results) * 100,
        total_runs=len(results),
        timestamp=datetime.now().isoformat(),
    )


# =============================================================================
# Pytest Fixtures and Tests
# =============================================================================


@pytest.fixture(scope='module')
def api_available():
    """Check if OpenAI API is available."""
    if not os.environ.get('OPENAI_API_KEY'):
        pytest.skip('OPENAI_API_KEY not set')
    return True


class TestModelBenchmarks:
    """Benchmark tests for grading models."""

    @pytest.mark.parametrize('model', ['gpt-4o-mini', 'gpt-4o'])
    def test_model_accuracy(self, model: str, api_available):
        """Test that model achieves acceptable accuracy on grading tasks."""
        results = run_model_benchmarks_parallel(model, runs=1)
        summary = calculate_summary(model, results)

        # Save results
        all_results = load_results()
        all_results['runs'].extend([asdict(r) for r in results])
        all_results['summaries'].append(asdict(summary))
        save_results(all_results)

        # Assert minimum accuracy threshold
        assert summary.accuracy >= 80, f'{model} accuracy {summary.accuracy}% below 80% threshold'

        print(f'\n{model}: {summary.avg_time:.2f}s avg, {summary.accuracy:.0f}% accuracy')

    @pytest.mark.parametrize('test_case', TEST_CASES, ids=[tc['id'] for tc in TEST_CASES])
    def test_grading_correctness(self, test_case: dict, api_available):
        """Test individual grading cases with default model."""
        grader = AnswerGrader(model='gpt-4o-mini', max_tokens=300)

        result = grader.grade(
            test_case['question'],
            test_case['answers'],
            test_case['user_answer'],
        )

        assert result.accepted == test_case['expected'], (
            f"Test '{test_case['id']}' failed: "
            f"expected {test_case['expected']}, got {result.accepted}. "
            f"Description: {test_case['description']}"
        )


class TestBenchmarkInfrastructure:
    """Tests for the benchmark infrastructure itself."""

    def test_results_file_writable(self):
        """Ensure we can write to results file."""
        results = load_results()
        results['_test'] = datetime.now().isoformat()
        save_results(results)

        loaded = load_results()
        assert '_test' in loaded

        # Clean up
        del loaded['_test']
        save_results(loaded)

    def test_available_models(self):
        """Test that model list is populated."""
        models = list_available_models()
        assert len(models) >= 2
        assert 'gpt-4o-mini' in models


# =============================================================================
# Standalone Benchmark Runner
# =============================================================================


def run_full_benchmark(models: list[str] | None = None, runs: int = 3):
    """Run full benchmark suite and save results.

    Can be run directly: python -m tests.test_benchmark
    """
    if models is None:
        models = ['gpt-4o-mini', 'gpt-4o']

    print(f'Running benchmarks for {len(models)} models with {runs} runs each...\n')

    all_summaries = []

    for model in models:
        print(f'Benchmarking {model}...')
        results = run_model_benchmarks_parallel(model, runs=runs)
        summary = calculate_summary(model, results)
        all_summaries.append(summary)

        # Save incrementally
        all_results = load_results()
        all_results['runs'].extend([asdict(r) for r in results])
        all_results['summaries'].append(asdict(summary))
        save_results(all_results)

        print(f'  {model}: {summary.avg_time:.2f}s avg, {summary.accuracy:.0f}% accuracy')

    # Print comparison
    print('\n' + '=' * 60)
    print('BENCHMARK RESULTS')
    print('=' * 60)

    sorted_summaries = sorted(all_summaries, key=lambda s: s.avg_time)
    for i, s in enumerate(sorted_summaries):
        medal = '🥇' if i == 0 else ('🥈' if i == 1 else '  ')
        print(f'{medal} {s.model}: {s.avg_time:.2f}s avg | {s.accuracy:.0f}% accuracy')

    if len(sorted_summaries) > 1:
        fastest = sorted_summaries[0]
        slowest = sorted_summaries[-1]
        speedup = slowest.avg_time / fastest.avg_time
        print(f'\nWinner: {fastest.model} ({speedup:.1f}x faster than {slowest.model})')

    print(f'\nResults saved to: {get_results_path()}')


if __name__ == '__main__':
    run_full_benchmark()
