from themis.agent.tidy import collapse_repeated_citations, drop_repeats, tidy

LOOP = "The ratio is that the plant must be opium poppy [S1] [S2]."


def test_a_looping_draft_keeps_each_paragraph_once() -> None:
    # practitioner, reports/audiences-2026-12-02.md: one paragraph written four times
    draft = "The holding is X [S1].\n\n" + "\n\n".join([LOOP, LOOP, LOOP, LOOP])

    assert tidy(draft) == f"The holding is X [S1].\n\n{LOOP}"


def test_a_repeat_with_other_citations_is_still_a_repeat() -> None:
    assert drop_repeats("Bail is the rule [S1]. Bail is the rule [S3].") == "Bail is the rule [S1]."


def test_lists_and_line_breaks_survive() -> None:
    draft = "Conditions:\n- the material tests positive [S1].\n- it is notified [S2]."

    assert tidy(draft) == draft


def test_a_label_repeated_in_one_group_is_dropped() -> None:
    # student: "The court's decision in [1] [2] [3] [1] supports ..."
    assert (
        collapse_repeated_citations("in [S1] [S2] [S3] [S1] supports")
        == "in [S1] [S2] [S3] supports"
    )
    assert collapse_repeated_citations("[S1], [S1]; [S2]") == "[S1] [S2]"


def test_the_same_label_in_separate_sentences_is_kept() -> None:
    draft = "Bail is the rule [S1]. Jail is the exception [S1]."

    assert tidy(draft) == draft
