from themis.agent.anchors import label_by_anchor
from themis.agent.state import Passage

MANOJ = "MANOJ & ORS v. STATE OF MADHYA PRADESH"
MANOJ_191 = Passage(1, "[MANOJ & ORS v. STATE OF MADHYA PRADESH, 2022 INSC 606, para 191]", "t")
FIROZ_39 = Passage(2, "[MOHD. FIROZ v. STATE OF MADHYA PRADESH, 2022 INSC 429, para 39]", "t")
MANOJ_204 = Passage(3, "[MANOJ & ORS v. STATE OF MADHYA PRADESH, 2022 INSC 606, para 204]", "t")
AISHAT = Passage(4, "[AISHAT SHIFA v. STATE OF KARNATAKA, 2022 INSC 1085, para 43, Opinion 1]", "t")
SOURCES = [MANOJ_191, FIROZ_39, MANOJ_204, AISHAT]


def test_a_copied_heading_becomes_its_label() -> None:
    text = f"Mitigation must be weighed [{MANOJ}, 2022 INSC 606, para 191]."

    assert label_by_anchor(text, SOURCES) == "Mitigation must be weighed [S1]."


def test_a_heading_with_an_opinion_suffix_still_matches() -> None:
    text = "The ban was struck down [AISHAT SHIFA v. STATE OF KARNATAKA, 2022 INSC 1085, para 43, Opinion 1]."  # noqa: E501

    assert label_by_anchor(text, SOURCES) == "The ban was struck down [S4]."


def test_a_judgment_without_a_paragraph_gets_every_given_paragraph_of_it() -> None:
    text = f"In cases such as [{MANOJ}, 2022 INSC 606] the court held so."

    assert label_by_anchor(text, SOURCES) == "In cases such as [S1] [S3] the court held so."


def test_an_inline_citation_keeps_its_words_and_gains_the_label() -> None:
    text = "The holding in Firoz, 2022 INSC 429, para 39, is that the sentence stands."

    assert label_by_anchor(text, SOURCES) == (
        "The holding in Firoz, 2022 INSC 429, para 39 [S2], is that the sentence stands."
    )


def test_paragraphs_and_judgments_never_given_get_no_label() -> None:
    text = (
        "One point [MANOJ & ORS v. STATE OF MADHYA PRADESH, 2022 INSC 606, para 12]. "
        "Another [Vasanta Sampat Dupare v. State of Maharashtra, (2015) 1 SCC 253]. "
        "A third, 2021 INSC 5, para 3."
    )

    assert label_by_anchor(text, SOURCES) == text


def test_labels_and_other_brackets_are_left_alone() -> None:
    text = "Already cited [S2]. A report [2022] 3 SCR 101 is not a source."

    assert label_by_anchor(text, SOURCES) == text
