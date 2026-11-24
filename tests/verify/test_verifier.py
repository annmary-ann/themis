"""The citation verifier (#19): every planted fake citation is caught, real ones survive."""

import json
from collections.abc import Sequence

import pytest

from tests.fakes import OverlapNLI, content_words
from themis.agent.state import Passage
from themis.llm.base import Message, Params
from themis.llm.fake import FakeProvider
from themis.verify.nli import windows
from themis.verify.verifier import Verifier, split_sentences

ARREST = Passage(1, "[A v. State, 2022 INSC 1, para 20]",
                 "Section 41 lets police arrest without warrant.")  # fmt: skip
REASONS = Passage(2, "[A v. State, 2022 INSC 1, para 21]",
                  "The officer must record reasons for arrest.")  # fmt: skip
BAIL = Passage(3, "[B v. C, 2022 INSC 2, para 9]",
               "Bail is the rule and jail the exception for an undertrial.")  # fmt: skip
SOURCES = [ARREST, REASONS, BAIL]

GOOD = [
    "Section 41 lets police arrest without a warrant [S1].",
    "The officer must record reasons for the arrest [S2].",
    "Bail is the rule and jail the exception [S3].",
]


def strict_judge(messages: Sequence[Message], _params: Params) -> str:
    """Supports a sentence only if nearly all its words are in the paragraphs."""
    paragraphs, _, sentence = messages[1].content.partition("\n\nSentence:\n")
    words = content_words(sentence)
    share = len(words & content_words(paragraphs)) / len(words)
    return json.dumps({"supported": share >= 0.9, "reason": f"{share:.0%} of words found"})


def verify(draft: str, judge: FakeProvider | None = None, **thresholds: float):  # type: ignore[no-untyped-def]
    judge = judge or FakeProvider(strict_judge)
    return Verifier(OverlapNLI(), **thresholds).verify(draft, SOURCES, judge), judge


# Each is a fabricated or mismatched citation an LLM really produces.
PLANTED = {
    "a source that doesn't exist": ("Bail is the rule and jail the exception [S9].", "[S9]"),
    "source zero": ("Bail is the rule and jail the exception [S0].", "[S0]"),
    "the wrong source": ("Bail is the rule and jail the exception [S1].", "exception [S1]"),
    "an invented holding": ("The court awarded ten lakh rupees as compensation [S2].", "lakh"),
    "an overstated holding": (
        "Police may arrest without warrant for any offence whatsoever, even a minor fine [S1].",
        "whatsoever",
    ),
    "a real citation next to a fake one": (
        "Section 41 lets police arrest without a warrant [S1] [S7].",
        "[S7]",
    ),
    "no citation at all": ("Bail is never refused to an undertrial.", "never refused"),
}


@pytest.mark.parametrize("name", PLANTED)
def test_every_planted_fake_citation_is_caught(name: str) -> None:
    fake, telltale = PLANTED[name]
    draft = " ".join([GOOD[0], fake, GOOD[1], GOOD[2]])

    result, _ = verify(draft)

    assert telltale not in result.text
    for good in GOOD:
        assert good in result.text  # verification doesn't cost the real citations
    assert any(not c.supported for c in result.checks)


def test_all_planted_fakes_in_one_draft_are_caught_together() -> None:
    draft = "\n".join([*GOOD, *(fake for fake, _ in PLANTED.values())])

    result, _ = verify(draft)

    for fake, telltale in PLANTED.values():
        assert telltale not in result.text, fake
    assert result.kept == len(GOOD) + 1  # + the [S1] half of "real next to fake"
    assert result.citations_removed == 6  # S9, S0, S1, S2, S1 (overstated), S7


def test_supported_sentences_keep_their_citations_and_wording() -> None:
    result, judge = verify(" ".join(GOOD))

    assert result.text == " ".join(GOOD)
    assert result.removed == []
    assert [c.method for c in result.checks] == ["nli", "nli", "nli"]
    assert [c.paragraph_id for c in result.checks] == [1, 2, 3]
    assert judge.calls == []  # clear cases never reach the LLM


def test_only_the_uncertain_band_goes_to_the_judge() -> None:
    lenient = FakeProvider([json.dumps({"supported": True, "reason": "close enough"})])
    draft = "Police may arrest without warrant for any offence whatsoever, even a minor fine [S1]."

    result, judge = verify(draft, lenient)

    assert len(judge.calls) == 1
    (check,) = result.checks
    assert check.method == "judge"
    assert check.supported
    assert check.entailment == pytest.approx(0.4)
    assert check.reason == "close enough"
    assert result.text == draft  # the judge's yes keeps it, wording untouched


def test_a_sentence_built_from_two_sources_is_checked_against_both_together() -> None:
    draft = "Police may arrest without warrant [S1] but must record reasons [S2]."

    result, _ = verify(draft)

    assert result.text == draft
    assert {(c.label, c.method) for c in result.checks} == {("S1", "joint"), ("S2", "joint")}


def test_joint_support_needs_the_cited_sources_to_cover_the_sentence() -> None:
    draft = "Police may arrest without warrant [S1] and pay compensation of ten lakh [S2]."

    result, _ = verify(draft)

    assert result.text == ""
    assert result.empty


def test_saying_what_the_sources_dont_settle_is_kept_without_a_citation() -> None:
    draft = f"{GOOD[0]} The sources do not settle whether this applies to minors."

    result, _ = verify(draft)

    assert result.text == draft
    assert result.checks[-1].method == "uncited"
    assert result.checks[-1].supported


def test_nothing_supported_leaves_an_empty_result() -> None:
    result, _ = verify("The court awarded ten lakh rupees [S1]. Appeals lie to the moon [S2].")

    assert result.empty
    assert result.text == ""
    assert len(result.removed) == 2


def test_lines_and_bullets_keep_their_layout() -> None:
    draft = (
        "In short:\n"
        f"- {GOOD[0]}\n"
        "- The court awarded ten lakh rupees [S2].\n"
        f"- {GOOD[1]}\n\n"
        f"{GOOD[2]}"
    )

    result, _ = verify(draft)

    assert result.text == f"- {GOOD[0]}\n- {GOOD[1]}\n\n{GOOD[2]}"


def test_thresholds_must_be_ordered() -> None:
    with pytest.raises(ValueError, match="fail_below"):
        Verifier(OverlapNLI(), pass_at=0.3, fail_below=0.5)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "In Arnesh Kumar v. State of Bihar the court limited arrests [S1]. Reasons matter.",
            ["In Arnesh Kumar v. State of Bihar the court limited arrests [S1].",
             "Reasons matter."],
        ),
        (
            "Under s. 41 and Art. 21 arrest is limited. [S1] [S2] Bail follows.",
            ["Under s. 41 and Art. 21 arrest is limited. [S1] [S2]", "Bail follows."],
        ),
        ("See para. 12 of Joginder Kumar v. State of U.P. [S3]", None),
    ],
)  # fmt: skip
def test_sentences_dont_break_at_legal_abbreviations(text: str, expected: list[str] | None) -> None:
    assert split_sentences(text) == (expected or [text])


def test_long_paragraphs_are_read_in_overlapping_windows() -> None:
    words = [f"w{i}" for i in range(700)]

    parts = windows(" ".join(words), size=300, overlap=60)

    assert [len(p.split()) for p in parts] == [300, 300, 220]
    assert parts[1].split()[0] == "w240"  # 60 words shared with the window before
    assert parts[-1].split()[-1] == "w699"


def test_support_anywhere_in_a_long_paragraph_counts() -> None:
    filler = " ".join(["unrelated"] * 1000)
    long = Passage(1, "[X v. Y, 2022 INSC 3, para 1]", f"{filler} police arrest warrant {filler}")
    verifier = Verifier(OverlapNLI())

    result = verifier.verify("Police arrest warrant [S1].", [long], FakeProvider([]))

    assert result.kept == 1
