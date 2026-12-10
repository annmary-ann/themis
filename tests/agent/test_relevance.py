import pytest

from themis.agent.relevance import off_topic, only_context, reports_another_view, topic_terms

BNS = "How has the Supreme Court applied the offence of snatching under the Bharatiya Nyaya Sanhita, 2023?"  # noqa: E501
CHEATING = (
    "The court emphasizes that despite the IPC having been in force for over 160 years, "
    "courts still struggle to distinguish between these two offenses [S3]."
)
LEASE = "If a lease says the lessor 'shall' renew it, must the lease be renewed?"
PHARMACY = (
    "Does the Star India decision mean the Pharmacy Council's power to 'regulate' includes "
    "a power to prohibit new pharmacy colleges by resolution?"
)


def test_generic_legal_words_are_not_topic_terms() -> None:
    assert topic_terms(BNS) == {"offen", "snatc", "bhara", "nyaya", "sanhi", "2023"}


def test_one_stray_true_sentence_left_from_a_long_draft_is_off_topic() -> None:
    # u02 in the #72 eval: 1 sentence kept of 33, about a different offence
    assert off_topic(BNS, CHEATING, kept=1, removed=32)


def test_a_context_less_survivor_is_off_topic() -> None:
    # s11: "shall renew" question, the kept sentence is about arbitration
    kept = "If they can't agree, they must refer it to arbitration [S1]."
    assert off_topic(LEASE, kept, kept=1, removed=8)


def test_a_short_answer_on_the_topic_is_kept_even_when_most_was_removed() -> None:
    kept = (
        "The Star India decision [S1] decided that the Pharmacy Council of India's power to "
        "regulate does not include a power to prohibit new pharmacy colleges by resolution."
    )
    assert not off_topic(PHARMACY, kept, kept=1, removed=9)


def test_answers_that_kept_most_of_the_draft_are_never_second_guessed() -> None:
    assert not off_topic(BNS, CHEATING, kept=3, removed=2)


# t03 on the Space (#101): the one sentence the verifier kept, shown as the answer.
HIGH_COURT = (
    "The High Court in this case ruled that since the appellant was an unmarried woman and "
    "her pregnancy came about through a voluntary relationship, she did not fall under any "
    "sub-clauses of Rule 3B [S1]."
)


@pytest.mark.parametrize(
    "sentence",
    [
        HIGH_COURT,
        "The trial court held that the dying declaration was reliable [S2].",
        "The learned Single Judge had ruled that the lease could not be renewed [S1].",
        "The Tribunal rejected the claim for want of evidence [S3].",
        "Learned counsel for the appellant argued that the arrest was illegal [S1].",
        "The respondents contended that Section 24(2) did not apply [S2].",
        "The prosecution submitted that the accused had absconded [S1].",
    ],
)
def test_a_lower_court_ruling_or_a_party_argument_is_context(sentence: str) -> None:
    assert reports_another_view(sentence)


@pytest.mark.parametrize(
    "sentence",
    [
        "The Supreme Court set aside the High Court's ruling [S1].",
        "The court held that the High Court erred in refusing bail [S2].",
        "An unmarried woman has the same right to choose as a married woman [S1].",
        "The High Court correctly set aside the endorsement [S3].",
        "In other words, no other test would be necessary [S1].",
    ],
)
def test_the_courts_own_holding_is_not_context(sentence: str) -> None:
    assert not reports_another_view(sentence)


def test_an_answer_of_only_lower_court_rulings_is_only_context() -> None:
    assert only_context(HIGH_COURT)
    assert only_context(f"- {HIGH_COURT}\n- The respondents argued it was untimely [S2].")


def test_an_answer_with_the_courts_own_holding_is_not_only_context() -> None:
    holding = "The Supreme Court held that the distinction is unconstitutional [S2]."

    assert not only_context(f"{HIGH_COURT} {holding}")
    assert not only_context("")
