"""Questions that name another country's law are declined before the classifier (#99)."""

import pytest

from themis.agent.jurisdiction import foreign_jurisdiction


@pytest.mark.parametrize(
    ("question", "named"),
    [
        # seen on the demo recording: classed as Indian law, declined after 184 s
        ("What is the punishment for shoplifting in California?", "in California"),
        ("What is the punishment for drunk driving in the United Kingdom?",
         "in the United Kingdom"),
        ("What did the US Supreme Court decide in Dobbs v. Jackson?", "the US Supreme Court"),
        ("How does English law treat res judicata?", "English law"),
        ("Is divorce by mutual consent allowed in the UAE?", "in the UAE"),
        ("What does the California Penal Code say about theft?", "California Penal Code"),
    ],
)  # fmt: skip
def test_a_question_under_another_countrys_law_is_caught(question: str, named: str) -> None:
    assert foreign_jurisdiction(question) == named


@pytest.mark.parametrize(
    "question",
    [
        # Indian law that compares or borrows: the classifier decides
        "Is the basic structure doctrine borrowed from Germany?",
        "Does Indian law follow the US rule on Miranda warnings?",
        "Can an NRI in California inherit property in Kerala?",
        # something that happened abroad; whether India recognises it is Indian law
        "Is a foreign divorce obtained in the US valid?",
        "Is a marriage registered in Nepal valid?",
        # "us" is not "US"; "Indiana" is not "India"
        "Can police arrest us without a warrant?",
        "Can the federal government dissolve a state assembly?",
    ],
)
def test_indian_law_questions_that_mention_abroad_are_left_to_the_classifier(
    question: str,
) -> None:
    assert foreign_jurisdiction(question) is None
