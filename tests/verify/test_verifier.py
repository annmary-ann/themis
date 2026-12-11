"""The citation verifier (#19): every planted fake citation is caught, real ones survive."""

import json
from collections.abc import Callable, Sequence

import pytest

from tests.fakes import OverlapNLI, content_words
from themis.agent.state import Passage
from themis.llm.base import Message, Params
from themis.llm.fake import FakeProvider
from themis.verify.nli import Entailment, closest, units, windows
from themis.verify.sentences import split_sentences
from themis.verify.verifier import Verifier, is_quote, normalise_citations, unattributed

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


def verify(draft: str, judge: FakeProvider | None = None):  # type: ignore[no-untyped-def]
    judge = judge or FakeProvider(strict_judge)
    return Verifier(OverlapNLI()).verify(draft, SOURCES, judge), judge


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
        # #81: a label with a possessive stays in its sentence, not on the one before
        (
            "Poppy straw is covered. [S1]'s conditions and exceptions are wide [S2].",
            ["Poppy straw is covered.", "[S1]'s conditions and exceptions are wide [S2]."],
        ),
        ("Bail follows. [S1] [S2]", ["Bail follows. [S1] [S2]"]),
        ("Arrest is limited. [S1]. Bail follows.", ["Arrest is limited. [S1].", "Bail follows."]),
        # #97: labels that are the next sentence's subject stay with it
        (
            "Execution is signing. [S3] and [S4] further clarify it. [S5] reiterates it.",
            ["Execution is signing.", "[S3] and [S4] further clarify it.", "[S5] reiterates it."],
        ),
    ],
)  # fmt: skip
def test_sentences_dont_break_at_legal_abbreviations(text: str, expected: list[str] | None) -> None:
    assert split_sentences(text) == (expected or [text])


def test_support_anywhere_in_a_long_paragraph_counts() -> None:
    filler = " ".join(["unrelated"] * 1000)
    long = Passage(1, "[X v. Y, 2022 INSC 3, para 1]", f"{filler} police arrest warrant {filler}")
    verifier = Verifier(OverlapNLI())

    result = verifier.verify("Police arrest warrant [S1].", [long], FakeProvider([]))

    assert result.kept == 1


# ---------- sentence windows (#59) ----------

PARAGRAPH = (
    "12. The appellant was arrested on 3 March 2019. He has been in custody since then "
    "as an undertrial. In Satender Kumar Antil v. CBI this Court held that bail is the "
    "rule. It cannot be said that the police may arrest without warrant in every case."
)


def test_paragraphs_are_read_two_sentences_at_a_time() -> None:
    parts = windows(PARAGRAPH)

    assert len(parts) == 3
    assert parts[0].startswith("12. The appellant was arrested")
    assert parts[0].endswith("as an undertrial.")
    assert "Antil v. CBI this Court held" in parts[1]  # "v." doesn't end a sentence


def test_a_very_long_sentence_is_cut_into_overlapping_pieces() -> None:
    words = [f"w{i}" for i in range(300)]

    pieces = units(" ".join(words), max_words=120)

    assert [len(p.split()) for p in pieces] == [120, 120, 100]
    assert pieces[1].split()[0] == "w100"  # 20 words shared with the piece before


def test_a_long_paragraph_is_read_where_it_shares_words_with_the_sentence() -> None:
    parts = [f"Filler sentence number {i}." for i in range(100)] + ["Bail is the rule."]

    chosen = closest(parts, "Bail is the rule for undertrials", limit=5)

    assert len(chosen) == 5
    assert "Bail is the rule." in chosen


def test_whole_sentences_quoted_word_for_word_are_supported_without_the_model() -> None:
    nli = OverlapNLI()
    source = Passage(1, "[A v. B, 2022 INSC 1, para 12]", PARAGRAPH)
    draft = "The appellant was arrested on 3 March 2019 [S1]."

    result = Verifier(nli).verify(draft, [source], FakeProvider([]))

    assert result.text == draft
    assert [c.method for c in result.checks] == ["quote"]
    assert nli.pairs == []


@pytest.mark.parametrize(
    ("claim", "quoted"),
    [
        ("The appellant was arrested on 3 March 2019.", True),  # its number "12." ignored
        ("the appellant was ARRESTED on 3 march 2019", True),  # case and punctuation
        ("He has been in custody since then as an undertrial. In Satender Kumar Antil v. "
         "CBI this Court held that bail is the rule.", True),  # consecutive sentences
        ("The police may arrest without warrant in every case.", False),  # meaning reversed
        ("He has been in custody.", False),  # part of a sentence
        ("Bail is the rule.", False),  # too short to count as a quote
    ],
)  # fmt: skip
def test_only_whole_sentences_count_as_a_quote(claim: str, quoted: bool) -> None:
    source = Passage(1, "[A v. B, 2022 INSC 1, para 12]", PARAGRAPH)

    assert is_quote(claim, [source]) is quoted


def test_a_reversed_partial_quote_isnt_a_quote_and_the_frame_guard_removes_it() -> None:
    # "It cannot be said that the police may arrest without warrant in every case."
    # Not a whole-sentence quote (#59), so it goes to NLI, which the word-overlap stand-in
    # passes; the frame guard (#68) then sees the claim sits inside "cannot be said".
    nli = OverlapNLI()
    source = Passage(1, "[A v. B, 2022 INSC 1, para 12]", PARAGRAPH)

    result = Verifier(nli).verify(
        "The police may arrest without warrant in every case [S1].", [source], FakeProvider([])
    )

    assert nli.pairs
    assert result.checks[0].method == "frame"
    assert result.text == ""


# ---------- citations given once for several sentences (#65) ----------


def test_an_uncited_sentence_is_checked_against_the_next_citation_in_its_line() -> None:
    draft = "Section 41 lets police arrest without warrant. The officer must record reasons [S2]."

    result, _ = verify(draft)

    # The first sentence borrows [S2], which doesn't support it; it can't borrow [S1],
    # because the draft never cited S1 on that line.
    assert result.text == "The officer must record reasons [S2]."


def test_a_borrowed_citation_that_supports_the_sentence_keeps_it_and_is_shown() -> None:
    draft = (
        "The officer must record reasons for the arrest. Section 41 lets police arrest [S1] [S2]."
    )

    result, _ = verify(draft)

    assert result.text.startswith("The officer must record reasons for the arrest [S2].")
    borrowed = [c for c in result.checks if c.inherited]
    assert [(c.label, c.supported) for c in borrowed] == [("S1", False), ("S2", True)]
    assert all("borrowed" in c.reason for c in borrowed)


def test_the_last_sentence_of_a_line_borrows_from_the_one_before() -> None:
    draft = "Bail is the rule and jail the exception [S3]. Jail is the exception for an undertrial."

    result, _ = verify(draft)

    assert result.text == (
        "Bail is the rule and jail the exception [S3]. "
        "Jail is the exception for an undertrial [S3]."
    )


def test_citations_are_never_borrowed_across_lines() -> None:
    draft = "The officer must record reasons for arrest.\n- Section 41 lets police arrest [S2]."

    result, _ = verify(draft)

    assert "record reasons" not in result.text
    assert not any(c.inherited for c in result.checks)


def test_borrowed_checks_dont_count_as_the_drafts_own_citations() -> None:
    draft = "Bail is never refused to anyone. The officer must record reasons [S2]."

    result, _ = verify(draft)

    assert result.citations_removed == 0  # the draft's only citation, S2, was supported
    assert [c.cites for c in result.checks] == [False, True]


@pytest.mark.parametrize(
    ("written", "plain"),
    [
        ("Held so [S1, para 27].", "Held so [S1]."),
        ("Held so [S1, S3].", "Held so [S1] [S3]."),
        ("Held so [S2; S2, para 4].", "Held so [S2]."),
        ("Reported in [2022] 3 SCR 101 [S1].", "Reported in [2022] 3 SCR 101 [S1]."),
        ("See [Annexure A] [S2].", "See [Annexure A] [S2]."),
    ],
)
def test_citation_variants_models_write_are_read_as_plain_markers(written: str, plain: str) -> None:
    assert normalise_citations(written) == plain


def test_a_sentence_cited_as_s_with_a_paragraph_number_is_verified() -> None:
    result, _ = verify("The officer must record reasons for the arrest [S2, para 21].")

    assert result.text == "The officer must record reasons for the arrest [S2]."


@pytest.mark.parametrize(
    ("claim", "tested"),
    [
        ("The court held that bail is the rule.", "Bail is the rule."),
        ("The Court further clarified that the proviso is mandatory.", "The proviso is mandatory."),
        ("In Arnesh Kumar v. State, the Supreme Court observed that arrest is not routine.",
         "In Arnesh Kumar v. State, the Supreme Court observed that arrest is not routine."),
        ("The court in Palvinder Kaur held that hostile evidence counts.",
         "The court in Palvinder Kaur held that hostile evidence counts."),
        ("It was held that bail is the rule.", "It was held that bail is the rule."),
        ("The court held that.", "The court held that."),  # nothing left to check
        ("Courts held sway.", "Courts held sway."),
        ("The holding of the judgment is that no further test is needed.",
         "No further test is needed."),  # #100
        ("The finding of the trial court was that he fled.",
         "The finding of the trial court was that he fled."),  # another court's view
    ],
)  # fmt: skip
def test_attributions_are_stripped_before_checking(claim: str, tested: str) -> None:
    assert unattributed(claim) == tested


def test_the_reader_still_sees_the_attribution() -> None:
    result, _ = verify("The court held that the officer must record reasons for the arrest [S2].")

    assert result.text == "The court held that the officer must record reasons for the arrest [S2]."


def test_indian_name_abbreviations_dont_end_a_sentence() -> None:
    text = "The court in MD. Anowar Hussain applied Section 106 [S2]. Motive matters [S2]."

    assert split_sentences(text) == [
        "The court in MD. Anowar Hussain applied Section 106 [S2].",
        "Motive matters [S2].",
    ]


def test_the_models_own_conclusions_never_borrow_a_citation() -> None:
    # t08 (#67): "Therefore, ..." was uncited, borrowed [S1] and passed a weak NLI score.
    draft = "Therefore section 41 lets police arrest without warrant. Bail is the rule [S3]."

    result, _ = verify(draft)

    assert "Therefore" not in result.text
    assert result.checks[0].method == "uncited"


class FixedNLI:
    """Scores every pair the same, to test thresholds."""

    name = "test/fixed"

    def __init__(self, score: float) -> None:
        self.value = score

    def score(self, pairs):  # type: ignore[no-untyped-def]
        from themis.verify.nli import Entailment

        return [Entailment(self.value, 1 - self.value, 0.0) for _ in pairs]


@pytest.mark.parametrize(("score", "kept"), [(0.95, True), (0.8, False), (0.5, False)])
def test_a_borrowed_citation_needs_a_clear_pass_and_never_asks_the_judge(
    score: float, kept: bool
) -> None:
    judge = FakeProvider(lambda _m, _p: json.dumps({"supported": False, "reason": "no"}))
    draft = "Some uncited claim about arrest. Another claim about arrest [S1]."

    result = Verifier(FixedNLI(score)).verify(draft, SOURCES, judge)

    borrowed = next(c for c in result.checks if c.inherited)
    assert borrowed.supported is kept
    assert borrowed.method == "nli"
    assert all(c.method != "judge" for c in result.checks if c.inherited)


@pytest.mark.parametrize("heading", ["#### S1: [S1]", "[S2]", "### Holding [S3]", "S1: [S1]."])
def test_a_heading_or_bare_label_is_never_kept_as_a_supported_claim(heading: str) -> None:
    # The NLI model scored "#### S1:" as entailed (0.98) on a real answer (#74)
    result, _ = verify("\n\n".join([heading, GOOD[0]]))

    assert result.text == GOOD[0]
    assert result.kept == 1
    assert [c.method for c in result.checks] == ["empty", "nli"]
    assert result.removed == []  # not an unsupported claim, just not a claim


# ---------- second reading by a larger model (#100) ----------

HOLDING = (
    "91. In the result, we hold that once the seized poppy straw tests positive for "
    "morphine and meconic acid, no further test is necessary. "
    "In other words, no other test is needed to bring home the guilt of the accused."
)
INVERTED = "The prosecution must prove that the plant is papaver somniferum [S1]."


class ScriptedNLI:
    """Scores each (premise, hypothesis) pair with ``rule``; records the pairs."""

    name = "test/scripted-nli"

    def __init__(self, rule: Callable[[str, str], Entailment]) -> None:
        self.rule = rule
        self.pairs: list[tuple[str, str]] = []

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[Entailment]:
        self.pairs.extend(pairs)
        return [self.rule(p, h) for p, h in pairs]


PASSES = ScriptedNLI(lambda _p, _h: Entailment(0.95, 0.05, 0.0))


def _veto(first: Entailment, second: Entailment) -> ScriptedNLI:
    return ScriptedNLI(lambda p, _h: first if p.startswith("91.") else second)


def test_a_pass_one_sentence_contradicts_is_removed() -> None:
    veto = _veto(Entailment(0.01, 0.02, 0.97), Entailment(0.05, 0.9, 0.05))

    result = Verifier(PASSES, veto=veto).verify(INVERTED, [Passage(1, "[A]", HOLDING)],
                                                 FakeProvider([]))  # fmt: skip

    assert result.text == ""
    assert result.checks[0].method == "contradiction"
    assert "91. In the result" in result.checks[0].reason
    assert len(veto.pairs) == 2  # each sentence of the window, alone


def test_a_pass_another_sentence_supports_is_kept() -> None:
    veto = _veto(Entailment(0.01, 0.02, 0.97), Entailment(0.8, 0.1, 0.1))

    result = Verifier(PASSES, veto=veto).verify(INVERTED, [Passage(1, "[A]", HOLDING)],
                                                 FakeProvider([]))  # fmt: skip

    assert result.kept == 1


def test_a_weak_contradiction_does_not_remove() -> None:
    veto = _veto(Entailment(0.05, 0.1, 0.85), Entailment(0.05, 0.9, 0.05))

    result = Verifier(PASSES, veto=veto).verify(INVERTED, [Passage(1, "[A]", HOLDING)],
                                                 FakeProvider([]))  # fmt: skip

    assert result.kept == 1


def test_a_one_sentence_window_is_not_reread() -> None:
    veto = _veto(Entailment(0.01, 0.02, 0.97), Entailment(0.01, 0.02, 0.97))
    one = "91. No further test is necessary once morphine is found."

    result = Verifier(PASSES, veto=veto).verify(INVERTED, [Passage(1, "[A]", one)],
                                                 FakeProvider([]))  # fmt: skip

    assert result.kept == 1
    assert veto.pairs == []


def test_a_clear_fail_is_not_reread() -> None:
    fails = ScriptedNLI(lambda _p, _h: Entailment(0.05, 0.9, 0.05))
    veto = _veto(Entailment(0.01, 0.02, 0.97), Entailment(0.05, 0.9, 0.05))

    Verifier(fails, veto=veto).verify(INVERTED, [Passage(1, "[A]", HOLDING)], FakeProvider([]))

    assert veto.pairs == []


# #97: a removed citation that was a word of its sentence. Only ARREST supports anything.
ONLY_ARREST = ScriptedNLI(
    lambda p, _h: Entailment(0.95, 0.05, 0.0) if "arrest without" in p else Entailment(0, 1, 0)
)


def _only_arrest(draft: str):  # type: ignore[no-untyped-def]
    return Verifier(ONLY_ARREST).verify(draft, SOURCES, FakeProvider([]))


@pytest.mark.parametrize(
    ("draft", "shown"),
    [
        # the case seen on the demo: "The Court in and [S2] have referred to ..."
        ("The Court in [S2] and [S1] have referred to arrest without warrant.",
         "The Court in [S1] have referred to arrest without warrant."),
        ("Arrest without warrant was upheld in [S2], [S1] and [S3].",
         "Arrest without warrant was upheld in [S1]."),
        ("Arrest without warrant was upheld in [S1], [S2], [S1] or [S3].",
         "Arrest without warrant was upheld in [S1]."),
        ("Arrest without warrant was upheld [S1] [S2].",
         "Arrest without warrant was upheld [S1]."),
    ],
)  # fmt: skip
def test_a_citation_removed_from_a_list_leaves_a_readable_list(draft: str, shown: str) -> None:
    result = _only_arrest(draft)

    assert result.text == shown


def test_only_the_connective_of_a_list_is_rewritten() -> None:
    sources = [ARREST, REASONS, Passage(3, "[C]", "Police may arrest without warrant again.")]

    result = Verifier(ONLY_ARREST).verify(
        "Arrest without warrant was upheld in [S1], [S2] and [S3].", sources, FakeProvider([])
    )

    assert result.text == "Arrest without warrant was upheld in [S1] and [S3]."


@pytest.mark.parametrize(
    "draft",
    [
        "In [S2], the court allowed arrest without warrant [S1].",
        "Arrest without warrant was allowed (see [S2]) [S1].",
        "[S2] holds that police may arrest without warrant [S1].",
        "Joginder Kumar and [S2] allow arrest without warrant [S1].",
    ],
)
def test_a_sentence_whose_removed_citation_was_a_word_of_it_is_removed_whole(draft: str) -> None:
    result = _only_arrest(draft)

    assert result.text == ""
    assert result.empty
    fragment = next(c for c in result.checks if c.label == "S1")
    assert fragment.method == "fragment"
    assert not fragment.supported
    assert "hole" in fragment.reason


def test_a_citation_printed_after_the_claim_still_goes_without_a_trace() -> None:
    result = _only_arrest("Police may arrest without warrant [S2] once reasons exist [S1].")

    assert result.text == "Police may arrest without warrant once reasons exist [S1]."


def test_a_citation_removed_before_a_case_name_leaves_the_name_in_place() -> None:
    # recite-v2 t10: "In [S5] SATHYANATH & ANR. v. SAROJAMANI (...), the court reiterated"
    named = Passage(1, "[A]", "In Joginder Kumar v. State police may arrest without warrant.")
    draft = "In [S2] Joginder Kumar v. State, arrest without warrant is allowed [S1]."

    result = Verifier(ONLY_ARREST).verify(draft, [named, REASONS], FakeProvider([]))

    assert result.text == "In Joginder Kumar v. State, arrest without warrant is allowed [S1]."
