import gzip
from pathlib import Path

import pytest

from themis.ingest.paragraphs import (
    Line,
    Paragraph,
    best_sequence,
    choose_sequence,
    citation_anchor,
    clean_pages,
    split_judgment,
)

JUDGMENTS = Path(__file__).parent.parent / "fixtures" / "judgments"


def load(source_path: str) -> str:
    with gzip.open(JUDGMENTS / f"{source_path}.txt.gz", "rt", encoding="utf-8") as f:
        return f.read()


def page(*lines: str) -> str:
    return "\n".join(lines)


def doc(*pages: str) -> str:
    return "\f".join(pages)


def numbered(text: str) -> dict[str, str]:
    return {p.label: p.text for p in split_judgment(text).paragraphs if p.label is not None}


# ---------- ten real judgments, checked by hand ----------

GOLDEN = [
    # (source_path, method, max_number, first labels, last label, opening text)
    ("2022_2_969_989", "numbered", 45, ["1", "2", "3"], "45", None),
    ("2022_13_1064_1072", "numbered", 21, ["1", "2", "3"], "21", None),
    ("2022_18_311_325", "numbered", 26, ["1", "2", "3"], "26", None),
    ("2022_1_182_196", "numbered", 10, ["1", "2", "2.1", "2.2", "3", "3.1"], "10", None),
    ("2022_3_101_106", "numbered", 11, ["1", "2", "3"], "11", "Leave granted."),
    ("2022_9_1162_1178", "numbered", 43, ["2", "3", "4"], "43", "Leave granted."),
    ("2022_2_601_646", "numbered", 47, ["1", "2a", "2b", "2c"], "47", None),
    ("2022_2_13_101", "numbered", 47, ["1", "1.1", "2", "2.1"], "47", "Table of Contents"),
    ("2022_3_128_133", "fallback", 0, [], None, "Leave granted. The challenge herein"),
    ("2022_2_819_819", "fallback", 0, [], None, "In terms of the office report"),
]


@pytest.mark.parametrize(
    ("source_path", "method", "max_number", "first", "last", "opening"), GOLDEN
)
def test_real_judgments_split_as_checked_by_hand(
    source_path: str,
    method: str,
    max_number: int,
    first: list[str],
    last: str | None,
    opening: str | None,
) -> None:
    result = split_judgment(load(source_path))
    labels = [p.label for p in result.paragraphs if p.kind == "numbered"]
    unnumbered = [p for p in result.paragraphs if p.kind == "unnumbered"]

    assert result.method == method
    assert result.max_number == max_number
    assert labels[: len(first)] == first
    assert (labels[-1] if labels else None) == last
    if opening:
        assert unnumbered[0].text.startswith(opening)
    if method == "numbered":
        assert result.warnings == []
    # The reporter's closing line never survives at the end.
    assert "Appeal allowed" not in result.paragraphs[-1].text[-40:]
    assert "Assisted by" not in result.text


def test_quoted_paragraphs_stay_inside_the_paragraph_that_quotes_them() -> None:
    # Para 6 quotes a lower court's order numbered 5, 6, 7, 8, 11 ... 31; para 7 is real.
    paras = numbered(load("2022_2_969_989"))

    assert "Lokayukta, Bangalore Urban under Section 156(3)" in paras["6"]
    assert paras["7"].startswith("7. The Appellant is neither a vehicle dealer")
    assert paras["45"].endswith("shall remain stayed.")


def test_a_quoted_number_just_before_the_real_one_is_skipped() -> None:
    # A quoted "8." sits just before the real "7."; the real one must win.
    paras = numbered(load("2022_13_1064_1072"))

    assert "Therefore, the prosecution of Padmanabhan Kishore" in paras["6"]
    assert paras["7"].startswith("7. The High Court thus allowed")


def test_numbering_resumes_after_a_quote_that_ends_just_below_it() -> None:
    # A quoted complaint ends at "06."; the real 7, 8, 9 must resume the sequence.
    paras = numbered(load("2022_18_311_325"))

    assert paras["7"].startswith("7. Therole ascribed to each of the accused")


def test_headnote_holdings_are_not_the_judgments_paragraphs() -> None:
    # The headnote numbers its holdings 2..19; the judgment's own paragraphs come later.
    result = split_judgment(load("2022_2_601_646"))
    first = next(p for p in result.paragraphs if p.kind == "numbered")

    assert first.text.startswith("1. From amongst these four appeals")
    assert first.page_start == 13


# ---------- cleaning ----------


def test_cleaning_removes_page_furniture() -> None:
    raw = doc(
        page("A", "B", "C", "[2022] 2 S.C.R. 969 969", "969", "1. First paragraph text."),
        page("970 SUPREME COURT REPORTS [2022] 2 S.C.R.", "continues here.", "D", "E"),
    )

    lines = [line.text for line in clean_pages(raw)]

    assert lines == ["1. First paragraph text.", "continues here."]


def test_running_titles_repeated_across_pages_are_removed() -> None:
    title = "SRI A v. THE STATE OF B [X, J.]"
    bodies = [
        "Facts.",
        "Submissions.",
        "Analysis.",
        "Precedent.",
        "Statute.",
        "Held.",
        "Costs.",
        "End.",
    ]
    pages = [page(title, body) for body in bodies]

    lines = [line.text for line in clean_pages(doc(*pages))]

    assert lines == bodies


def test_split_ordinals_are_rejoined() -> None:
    raw = page("1. The order dated 7", "th August 2012 was set aside.")

    assert numbered(raw + "\n2. Next.\n3. Last.")["1"] == (
        "1. The order dated 7th August 2012 was set aside."
    )


def test_pages_are_tracked() -> None:
    raw = doc(page("1. Starts on one", "page and"), page("ends on the next.", "2. Two."))
    para = next(p for p in split_judgment(raw + "\n3. Three.").paragraphs if p.label == "1")

    assert (para.page_start, para.page_end) == (1, 2)


@pytest.mark.parametrize(
    "closing",
    [
        ["Devika Gujral Appeal allowed."],
        ["Nidhi Jain and Amarendra Kumar Appeals partly allowed.", "(Assisted by : X, LCRA)"],
        ["Nidhi Jain, Anurag Bhaskar and Amarendra Kumar Appeal dismissed."],
        ["Devika Gujral Appeals disposed of.", "(Assisted by : Y, LCRA)", "62 see Footnote No.5"],
    ],
)
def test_reporters_closing_note_is_removed(closing: list[str]) -> None:
    raw = page("1. One.", "2. Two.", "3. The appeal is allowed.", *closing)

    result = split_judgment(raw)

    assert result.paragraphs[-1].text == "3. The appeal is allowed."


def test_hyphenated_line_ends_are_rejoined() -> None:
    raw = page("1. A long judg-", "ment text.", "2. Two.", "3. Three.")

    assert numbered(raw)["1"] == "1. A long judgment text."


# ---------- finding the sequence ----------


def seq(numbers: list[int]) -> list[int]:
    """Run choose_sequence on candidates at line indices 0..n and return chosen numbers."""
    chosen = choose_sequence(list(enumerate(numbers)))
    return [n for _, n in chosen.starts]


def test_quote_opened_by_a_drop_and_closed_by_a_drop() -> None:
    #           real 1-6        quoted run             real 7, 8
    numbers = [1, 2, 3, 4, 5, 6, 5, 6, 7, 8, 11, 31, 7, 8]
    assert seq(numbers) == [1, 2, 3, 4, 5, 6, 7, 8]
    assert choose_sequence(list(enumerate(numbers))).starts[6] == (12, 7)


def test_quote_ending_just_below_resumes_after_three_in_a_row() -> None:
    #           real 1-6     quoted 3, 6   real 7, 8, 9, 10
    assert seq([1, 2, 3, 4, 5, 6, 3, 6, 7, 8, 9, 10]) == list(range(1, 11))


def test_repeated_number_does_not_open_a_quote() -> None:
    assert seq([1, 2, 3, 3, 4, 5]) == [1, 2, 3, 4, 5]


def test_small_gaps_are_bridged_and_recorded() -> None:
    chosen = choose_sequence(list(enumerate([1, 2, 4, 5, 6])))

    assert [n for _, n in chosen.starts] == [1, 2, 4, 5, 6]
    assert chosen.gaps == [3]


def test_a_list_that_carries_on_the_numbering_is_read_as_a_quote() -> None:
    # 2022 INSC 1075: para 14 lists exhibits "15." to "44.", then the real 15 ... 44 follow,
    # and short quoted lists (1, 2) keep the usual three-in-a-row resumption from firing.
    #          real 1-14          exhibit list 15-44   real 15-44
    numbers = [*range(1, 15), *range(15, 45), *range(15, 45), 45, 1, 2, 46, 1, 2, 47, 1, 2, 48]

    chosen = choose_sequence(list(enumerate(numbers)))

    assert [n for _, n in chosen.starts] == list(range(1, 49))
    assert chosen.starts[14] == (44, 15)  # the real 15, after the 30-item list


def test_longest_sequence_wins_over_a_short_headnote_run() -> None:
    # Headnote 1-3, then the judgment's own 1-6.
    assert seq([1, 2, 3, 1, 2, 3, 4, 5, 6]) == [1, 2, 3, 4, 5, 6]


def test_parenthesised_numbering_is_recognised() -> None:
    lines = [Line(t, 1) for t in ["(1) One.", "(2) Two.", "(3) Three."]]

    sequence, _ = best_sequence(lines)

    assert [n for _, n in sequence.starts] == [1, 2, 3]


def test_dates_and_headnote_holdings_are_not_paragraph_starts() -> None:
    raw = page(
        "1. One.", "07.04.2021 passed by the court.", "5.1 A holding.", "2. Two.", "3. Three."
    )

    assert set(numbered(raw)) == {"1", "2", "3"}


# ---------- assembling ----------


def test_dotted_and_lettered_sub_paragraphs_are_separate_units() -> None:
    raw = page("1.0. One.", "2.0. Two:", "2.1. First part.", "2.2. Second part.",
               "3a. Lettered start.", "3b. Second letter.", "4. Four.")  # fmt: skip

    assert list(numbered(raw)) == ["1", "2", "2.1", "2.2", "3a", "3b", "4"]


def test_headnote_is_preamble_and_unnumbered_opening_is_kept_apart() -> None:
    raw = page(
        "Headnote text about the case.",
        "The Judgment of the Court was delivered by",
        "NAGARATHNA, J.",
        "Leave granted.",
        "2. Facts.",
        "3. Analysis.",
        "4. Conclusion.",
    )

    kinds = [(p.kind, p.label, p.text) for p in split_judgment(raw).paragraphs]

    assert kinds[0][0] == "preamble"
    assert "NAGARATHNA" in kinds[0][2]
    assert kinds[1] == ("unnumbered", None, "Leave granted.")
    assert [k[1] for k in kinds[2:]] == ["2", "3", "4"]


def test_unnumbered_order_falls_back_to_size_based_parts() -> None:
    sentence = "This order has no paragraph numbers at all. "
    raw = page("The following Order of the Court was passed:", *([sentence] * 80))

    result = split_judgment(raw)

    assert result.method == "fallback"
    assert {p.kind for p in result.paragraphs} == {"preamble", "unnumbered"}
    assert len([p for p in result.paragraphs if p.kind == "unnumbered"]) > 1


# ---------- separate opinions ----------


def paras(prefix: str, count: int, start: int = 1) -> list[str]:
    return [
        f"{n}. {prefix} paragraph {n} discusses the question." for n in range(start, start + count)
    ]


def opinions(raw: str) -> list[tuple[int, str | None, str | None]]:
    result = split_judgment(raw)
    return [
        (p.opinion, p.opinion_label, p.label) for p in result.paragraphs if p.kind == "numbered"
    ]


INTRO = ["The Judgment of the Court was delivered by", "A. B. SINGH, J."]


def test_a_concurring_opinion_restarts_its_numbering() -> None:
    raw = page(*INTRO, *paras("Main", 6), "C. D. RAO, J. (Concurring)", *paras("Concurring", 5))

    result = split_judgment(raw)

    assert result.opinion_count == 2
    assert result.warnings == []
    assert opinions(raw) == [(1, "A. B. Singh, J.", str(n)) for n in range(1, 7)] + [
        (2, "C. D. Rao, J.", str(n)) for n in range(1, 6)
    ]


def test_order_of_the_court_is_its_own_opinion_even_when_short() -> None:
    raw = page(*INTRO, *paras("Main", 6), "ORDER OF THE COURT", "1. Appeal allowed.", "2. Costs.")

    assert opinions(raw)[-2:] == [(2, "Order of the Court", "1"), (2, "Order of the Court", "2")]


def test_mixed_case_author_lines_are_recognised() -> None:
    raw = page("The Judgment of the Court was delivered by", "A. B. Singh, J.", *paras("Main", 6),
               "Dr Dhananjaya Y Chandrachud, CJI", *paras("Other", 5))  # fmt: skip

    result = split_judgment(raw)

    assert result.opinion_count == 2
    assert result.paragraphs[0].kind == "preamble"  # the author line isn't body text
    assert opinions(raw)[-1] == (2, "Dr Dhananjaya Y Chandrachud, CJI", "5")


def test_a_restart_without_an_author_line_stays_in_the_paragraph_quoting_it() -> None:
    raw = page(
        *INTRO, *paras("Main", 4), "The rules provide:", *paras("Rule", 6), *paras("Main", 3, 5)
    )

    result = split_judgment(raw)

    assert result.opinion_count == 1
    assert [label for _, _, label in opinions(raw)] == [str(n) for n in range(1, 8)]


def test_a_quoted_list_after_a_judges_name_is_not_a_new_opinion() -> None:
    # The old numbering carries on afterwards (5, 6, 7, 8), so "E. F. KHAN, J." was quoted.
    raw = page(
        *INTRO, *paras("Main", 4), "E. F. KHAN, J.", *paras("Quoted", 6), *paras("Main", 4, 5)
    )

    assert split_judgment(raw).opinion_count == 1


def test_old_numbering_resuming_across_a_gap_is_not_swallowed_by_a_short_list() -> None:
    raw = page(
        *INTRO, *paras("Main", 4), "C. D. RAO, J.", *paras("Question", 3), *paras("Main", 4, 5)
    )

    assert split_judgment(raw).opinion_count == 1


def test_a_bracketed_running_header_names_the_opinion_it_sits_in() -> None:
    raw = page("1. Main paragraph one.", "[A. B. SINGH, J.]", *paras("Main", 5, 2),
               "C. D. RAO, J.", *paras("Concurring", 5))  # fmt: skip

    labels = {(o, label) for o, label, _ in opinions(raw)}

    assert labels == {(1, "A. B. Singh, J."), (2, "C. D. Rao, J.")}


def test_margin_letters_glued_to_paragraph_numbers_are_stripped() -> None:
    raw = page("1. One.", "2. Two.", "3. Three.", "B 4. Four, after a margin letter.", "5. Five.")

    assert numbered(raw)["4"] == "4. Four, after a margin letter."


def test_an_annexure_heading_ends_the_last_paragraph() -> None:
    raw = page("1. One.", "2. Two.", "3. Three.", "ANNEXURE A", "Schedule of properties.")

    result = split_judgment(raw)

    assert result.paragraphs[-2].text == "3. Three."
    assert (result.paragraphs[-1].kind, result.paragraphs[-1].text) == (
        "unnumbered",
        "ANNEXURE A Schedule of properties.",
    )


def test_a_paragraph_over_ten_thousand_words_is_reported() -> None:
    raw = page("1. One.", "2. " + "word " * 10_001, "3. Three.")

    assert any("10,000" in w or "10000" in w for w in split_judgment(raw).warnings)


def test_an_overlong_paragraph_ends_at_the_next_line_that_looks_like_a_paragraph() -> None:
    # Numbering lost after 2: the appendix's own "(1)" is where para 2 really ends.
    appendix = ["(1) The first clause of the appendix."] + ["text " * 20] * 600
    raw = page("1. One.", "2. Two.", *appendix)

    result = split_judgment(raw)
    two = next(p for p in result.paragraphs if p.label == "2")

    assert two.text == "2. Two."
    assert all(len(p.text.split()) < 10_000 for p in result.paragraphs)
    assert result.paragraphs[-1].kind == "unnumbered"
    assert any("paragraph 2 ran to" in w for w in result.warnings)


def test_an_overlong_paragraph_with_no_line_to_end_at_keeps_only_its_first_part() -> None:
    raw = page("1. One.", "2. Two begins.", *(["text " * 20] * 600))

    result = split_judgment(raw)
    two = next(p for p in result.paragraphs if p.label == "2")

    assert two.text.startswith("2. Two begins.")
    assert len(two.text) < 10_000  # one chunk at most (8 x 1,200 characters with no sentence end)
    assert [p.kind for p in result.paragraphs].count("unnumbered") > 5


def test_offsets_index_into_the_cleaned_text() -> None:
    result = split_judgment(load("2022_2_969_989"))

    for p in result.paragraphs:
        assert result.text[p.char_start : p.char_end] == p.text


@pytest.mark.parametrize(
    ("kind", "label", "ordinal", "expected"),
    [
        ("numbered", "12", 14, "[A v. B, 2022 INSC 300, para 12]"),
        ("numbered", "2.1", 3, "[A v. B, 2022 INSC 300, para 2.1]"),
        ("unnumbered", None, 2, "[A v. B, 2022 INSC 300, part 2]"),
        ("preamble", None, 1, "[A v. B, 2022 INSC 300, headnote, part 1]"),
    ],
)
def test_citation_anchor(kind: str, label: str | None, ordinal: int, expected: str) -> None:
    paragraph = Paragraph(ordinal, kind, None, label, "text", 1, 1, 0, 4)  # type: ignore[arg-type]

    assert citation_anchor("A versus B", paragraph, "2022 INSC 300") == expected


def test_citation_anchor_names_the_opinion_when_there_are_several() -> None:
    paragraph = Paragraph(9, "numbered", 12, "12", "text", 1, 1, 0, 4, 2, "R. F. Nariman, J.")

    assert citation_anchor("A versus B", paragraph, "2018 INSC 790") == (
        "[A v. B, 2018 INSC 790, para 12, R. F. Nariman, J.]"
    )


def test_citation_anchor_without_neutral_citation() -> None:
    paragraph = Paragraph(1, "numbered", 7, "7", "text", 1, 1, 0, 4)

    assert citation_anchor("A  versus  B", paragraph) == "[A v. B, para 7]"
