# We The CLI

A spaced repetition quiz app for US citizenship test prep, powered by local LLM grading.

```
╭─────────────────────────────────────────╮
│         WE THE CLI                      │
│   US Citizenship Test Prep              │
╰─────────────────────────────────────────╯
```

## Features

- **128 official USCIS questions** with difficulty ratings
- **LLM-powered grading** using local Ollama (gpt-oss:20b)
- **Detailed feedback** with test verdict, explanations, and fun facts
- **SM-2 spaced repetition** for optimal learning
- **Live stats panel** showing session and overall progress
- **Beautiful terminal UI** with Rich

## Quick Start

### 1. Install Ollama and pull the model

```bash
# Install Ollama (macOS)
brew install ollama

# Start Ollama
ollama serve

# Pull the model (in another terminal)
ollama pull gpt-oss:20b
```

### 2. Install dependencies

```bash
uv sync
```

### 3. Start quizzing

```bash
uv run we-the-cli start --new
```

## Commands

```bash
# Start a quiz (reviews due cards)
uv run we-the-cli start

# Include new/unseen questions
uv run we-the-cli start --new

# Limit to 10 questions
uv run we-the-cli start -n 10

# View your statistics
uv run we-the-cli stats

# Check Ollama setup
uv run we-the-cli check

# Reset all progress
uv run we-the-cli reset
```

## How It Works

### Spaced Repetition (SM-2)

Questions are scheduled using the SM-2 algorithm (same as Anki):
- **Correct answers** → reviewed at increasing intervals (1 day → 6 days → weeks)
- **Incorrect answers** → reviewed again soon until learned

### LLM Grading

Each answer is graded by gpt-oss:20b running locally:

```
✓ TEST VERDICT: Accepted
  Your answer matches the official criteria.

📚 WHY IT WORKS
  "Republic" is correct because the US is governed by
  elected representatives, not direct popular vote.

💡 DID YOU KNOW?
  The Founders deliberately avoided "democracy" - they
  feared mob rule. Madison wrote in Federalist 10 that
  republics filter public opinion through representatives.
```

### Live Stats

See your progress update in real-time as you answer:

```
SESSION
━━━━━━━━░░ 6/10
Correct: 5  (83%)
Streak: 🔥 3

OVERALL
━━━━━━━░░░ 67%
Mastered: 42/128
Due today: 8

7-DAY TREND
▁▂▃▅▆▇█ ↑
```

## Configuration

### Custom Ollama URL

```bash
uv run we-the-cli start --ollama-url http://192.168.1.100:11434/v1
```

### Different model

```bash
uv run we-the-cli start --model gpt-oss:120b
```

## Data Storage

- **Quiz database**: `~/.cache/we-the-cli/quiz.db` (DuckDB)
- **Questions**: `data/questions.yaml`

## Requirements

- Python 3.12+
- [Ollama](https://ollama.ai) with gpt-oss:20b
- ~16GB RAM (for gpt-oss:20b)

