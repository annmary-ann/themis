from themis.agent.relevance import off_topic, topic_terms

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
