"""Question loading and management."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ruamel.yaml import YAML


@dataclass
class Question:
    """A single quiz question."""

    id: int
    question: str
    answers: list[str]
    difficulty: int
    starred: bool = False
    section: str = ""
    category: str = ""
    location_specific: bool = False
    current_events: bool = False
    requires_multiple: Optional[int] = None

    @property
    def difficulty_label(self) -> str:
        """Human-readable difficulty label."""
        labels = {1: "Easy", 2: "Medium", 3: "Hard", 4: "Challenging", 5: "Expert"}
        return labels.get(self.difficulty, "Unknown")


@dataclass
class QuestionBank:
    """Collection of all quiz questions."""

    questions: list[Question] = field(default_factory=list)
    _by_id: dict[int, Question] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        """Build the ID lookup index."""
        self._by_id = {q.id: q for q in self.questions}

    def get(self, question_id: int) -> Optional[Question]:
        """Get a question by ID."""
        return self._by_id.get(question_id)

    def __len__(self) -> int:
        return len(self.questions)

    def __iter__(self):
        return iter(self.questions)

    @property
    def starred(self) -> list[Question]:
        """Get commonly asked (starred) questions."""
        return [q for q in self.questions if q.starred]

    def by_difficulty(self, difficulty: int) -> list[Question]:
        """Get questions by difficulty level."""
        return [q for q in self.questions if q.difficulty == difficulty]

    def by_category(self, category: str) -> list[Question]:
        """Get questions by category."""
        return [q for q in self.questions if q.category == category]


def load_questions(yaml_path: Optional[Path] = None) -> QuestionBank:
    """Load questions from YAML file.

    Args:
        yaml_path: Path to questions YAML. Defaults to bundled data/questions.yaml.

    Returns:
        QuestionBank with all loaded questions.
    """
    if yaml_path is None:
        # Default to the bundled questions file
        yaml_path = Path(__file__).parent.parent.parent / "data" / "questions.yaml"

    yaml = YAML()
    yaml.preserve_quotes = True

    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.load(f)

    questions: list[Question] = []

    for section in data.get("sections", []):
        section_name = section.get("name", "")
        category = section.get("category", "")

        for q_data in section.get("questions", []):
            question = Question(
                id=q_data["id"],
                question=q_data["question"],
                answers=q_data["answers"],
                difficulty=q_data.get("difficulty", 2),
                starred=q_data.get("starred", False),
                section=section_name,
                category=category,
                location_specific=q_data.get("location_specific", False),
                current_events=q_data.get("current_events", False),
                requires_multiple=q_data.get("requires_multiple"),
            )
            questions.append(question)

    bank = QuestionBank(questions=questions)
    return bank

