"""Reference extraction rules. Examples are adapted from 2022 judgments.

Several tests pin errors found in the precision review (docs/data.md), so they can't
come back unnoticed.
"""

import pytest

from themis.references.extract import (
    ProvisionRef,
    citation_key,
    extract_citations,
    extract_judgment,
)


def provisions(*paragraphs: str) -> list[tuple[str, str | None, str]]:
    """(provision, statute id, resolution) for every provision in a one-judgment text."""
    return [
        (ref.provision, ref.statute.id, ref.statute.resolution)
        for refs in extract_judgment(list(paragraphs))
        for ref in refs.provisions
    ]


def refs_of(text: str) -> list[ProvisionRef]:
    return extract_judgment([text])[0].provisions


# ---------- provisions and how their statute is named ----------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("convicted under Sections 302 and 34 IPC.", [("302", "ipc"), ("34", "ipc")]),
        ("under Section 302 IPC, Section 307 IPC", [("302", "ipc"), ("307", "ipc")]),
        ("u/s 302/149/IPC and", [("302", "ipc"), ("149", "ipc")]),
        ("Sections 156(3) and/or 173(8) CrPC", [("156(3)", "crpc"), ("173(8)", "crpc")]),
        ("Section 482 Cr.P.C. only", [("482", "crpc")]),
        (
            "Section 13(1)(d) of the Prevention of Corruption Act, 1988",
            [("13(1)(d)", "pc-act-1988")],
        ),
        ("Section 120-B of the Indian Penal Code", [("120B", "ipc")]),
        ("Section 498A IPC", [("498A", "ipc")]),
        ("Section 9 of the Arbitration Act provides", [("9", "arbitration-act-1996")]),
        ("Section 3 of the Kerala Land Reforms Act, 1963", [("3", "kerala-land-reforms-act-1963")]),
        ("Section 123 (2) of the 1951 RP Act provides", [("123(2)", "rp-act-1951")]),
        ("section 37 of the NDPS Act, 1985", [("37", "ndps-act-1985")]),
        ("Sec.20 of the Land Acquisition Act, 1894", [("20", "land-acquisition-act-1894")]),
    ],
)
def test_named_statutes(text: str, expected: list[tuple[str, str]]) -> None:
    assert [(r.provision, r.statute.id) for r in refs_of(text)] == expected


def test_base_is_the_section_without_its_subsections() -> None:
    (ref,) = refs_of("Section 13(1)(d) of the PC Act")

    assert (ref.provision, ref.base) == ("13(1)(d)", "13")


def test_surface_and_offsets_cover_the_statute_name() -> None:
    text = "He was charged under Section 302 IPC."
    (ref,) = refs_of(text)

    assert text[ref.char_start : ref.char_end] == ref.surface == "Section 302 IPC"


def test_a_chain_shares_one_statute() -> None:
    assert provisions("Sections 120-B, 302 and 201 read with Section 34 of the IPC.") == [
        ("120B", "ipc", "inherited"),
        ("302", "ipc", "inherited"),
        ("201", "ipc", "inherited"),
        ("34", "ipc", "named"),
    ]


def test_to_links_a_chain() -> None:
    text = "alteration of the charge under Section 25(1-B)(a) to Section 27(3) of the Arms Act."

    assert provisions(text) == [
        ("25(1B)(a)", "arms-act-1959", "inherited"),
        ("27(3)", "arms-act-1959", "named"),
    ]


def test_a_chain_never_overwrites_a_differently_named_statute() -> None:
    text = "as per Section 126 of the Companies Act, 1956 and Section 80 of the 2013 Act, the"

    assert provisions(text) == [
        ("126", "companies-act-1956", "named"),
        ("80", None, "unresolved"),
    ]


def test_a_glued_footnote_number_is_not_a_section() -> None:
    assert refs_of("cannot widen the ambit of the Section145 . The next contention") == []


def test_amendment_act_sections_are_the_parents() -> None:
    text = "a claim petition under Section 166 of the Motor Vehicles (Amendment) Act, 2019"

    assert provisions(text) == [("166", "mv-act-1988", "named")]


def test_a_list_of_statutes_is_not_one_statute() -> None:
    text = (
        "under Section 6 of Commission of Inquiry Act, The Gujarat Police Act and the "
        "Protection of Human Rights Act, 1991"
    )

    assert provisions(text) == [("6", None, "unresolved")]


def test_constitution_only_for_its_own_name() -> None:
    text = "In the scheme of the IBC, Section 21 of the IBC contemplates the constitution of"

    assert provisions(text) == [("21", "ibc-2016", "named")]


# ---------- the judgment's own shorthand ----------


def test_definitions_resolve_the_act() -> None:
    assert provisions(
        "under the Arbitration and Conciliation Act, 1996 (hereinafter referred to as “the Act”)",
        "an application under Section 34 of the Act was filed.",
    ) == [("34", "arbitration-act-1996", "defined")]


def test_year_shorthand_resolves_without_a_definition() -> None:
    assert provisions(
        "A notification under the Land Acquisition Act, 1894 lapsed under the Right to Fair "
        "Compensation and Transparency in Land Acquisition, Rehabilitation and Resettlement "
        "Act, 2013.",
        "a declaration under Section 6 of the 1894 Act; Section 24(2) of the 2013 Act.",
    )[-2:] == [
        ("6", "land-acquisition-act-1894", "defined"),
        ("24(2)", "rfctlarr-act-2013", "defined"),
    ]


def test_act_of_year_form() -> None:
    assert provisions(
        "The Punjab Village Common Lands (Regulation) Act, 1961 governs shamlat land.",
        "Section 2(g) of the Act of 1961 defines it.",
    ) == [("2(g)", "punjab-village-common-lands-regulation-act-1961", "defined")]


def test_yearless_name_takes_the_year_the_judgment_gave_it() -> None:
    assert provisions(
        "The Companies Act, 2013 replaced the earlier law.",
        "Section 212 of the Companies Act imposes twin conditions.",
    ) == [("212", "companies-act-2013", "defined")]


def test_ambiguous_name_without_a_year_stays_unresolved() -> None:
    assert provisions("Section 10 of the Companies Act applies.") == [("10", None, "unresolved")]


def test_undefined_act_stays_unresolved_without_a_dominant_statute() -> None:
    assert provisions("Section 22 of the Act provides an appeal.") == [("22", None, "unresolved")]


# ---------- articles and orders ----------


def test_bare_article_is_the_constitutions() -> None:
    assert provisions("invoking Article 226. Article 16(4-A) was inserted") == [
        ("226", "constitution", "default"),
        ("16(4A)", "constitution", "default"),
    ]


def test_article_of_another_document_is_not_the_constitutions() -> None:
    assert provisions("Articles 1 and 5 of the Vienna Convention and Article 21.") == [
        ("1", None, "unresolved"),
        ("5", None, "unresolved"),
        ("21", "constitution", "default"),
    ]


def test_bare_article_numbered_like_a_schedule_article_is_left_alone() -> None:
    assert provisions(
        "the case was decided under Article 54 of the Schedule to the Limitation Act.",
        "the word 'date' in Article 54 need not be mentioned. Article 14 applies.",
    ) == [
        ("54", None, "unresolved"),
        ("54", None, "unresolved"),
        ("14", "constitution", "default"),
    ]


def test_order_and_rule() -> None:
    assert provisions(
        "an application under Order VII Rule 11 of CPC; Order XXI Rule 90 of the said Code."
    ) == [("Order 7 Rule 11", "cpc", "named"), ("Order 21 Rule 90", "cpc", "default")]


# ---------- inference ----------

NI = "the complaint under Section 138 of the Negotiable Instruments Act, 1881 was filed."


def test_dominant_statute_stands_in_for_the_act() -> None:
    found = provisions(NI, NI, NI, "a cheque covered by Section 138 of the Act. Section 139 too.")

    assert found[-2:] == [("138", "ni-act-1881", "inferred"), ("139", "ni-act-1881", "inferred")]


def test_no_dominant_statute_when_the_judgment_is_split() -> None:
    ipc = "convicted under Section 302 of the Indian Penal Code."
    arms = "and under Section 27 of the Arms Act, 1959."

    found = provisions(ipc, ipc, arms, arms, "Section 22 of the Act applies.")

    assert found[-1] == ("22", None, "unresolved")


def test_the_code_is_never_inferred_to_be_the_ipc() -> None:
    ipc = "convicted under Section 302 of the IPC."

    found = provisions(ipc, ipc, ipc, "compounding under Section 320 of the Code.")

    assert found[-1] == ("320", None, "unresolved")


def test_bare_section_after_a_named_one_takes_its_statute() -> None:
    text = "permissible under Section 73 of the Evidence Act. Ordinarily, Sections 45 and 73 are"

    assert provisions(text) == [
        ("73", "evidence-act-1872", "named"),
        ("45", "evidence-act-1872", "inferred"),
        ("73", "evidence-act-1872", "inferred"),
    ]


# ---------- citations ----------


@pytest.mark.parametrize(
    ("text", "reporter", "citation"),
    [
        ("Kartar Singh [(1994) 3 SCC 569", "SCC", "(1994) 3 SCC 569"),
        ("(2013) 1 SCC (Civ) 491]", "SCC (Civ)", "(2013) 1 SCC (Civ) 491"),
        ("1994 SCC (Cri) 899]", "SCC (Cri)", "1994 SCC (Cri) 899"),
        ("2010 SCC (L&S) 12", "SCC (L & S)", "2010 SCC (L & S) 12"),
        ("2019 SCC Online Del 6428;", "SCC OnLine", "2019 SCC OnLine Del 6428"),
        ("AIR 1939 PC 47.", "AIR", "AIR 1939 PC 47"),
        ("[2022] 11 S.C.R. 273", "SCR", "[2022] 11 SCR 273"),
        ("(1978) 2 SCR 621", "SCR", "[1978] 2 SCR 621"),
        ("[1950] SCR 88", "SCR", "[1950] SCR 88"),
        ("2022 INSC 952", "INSC", "2022 INSC 952"),
        ("(2020) 5 SCALE 1", "SCALE", "(2020) 5 SCALE 1"),
        ("2001 Cri LJ 4060", "CriLJ", "2001 Cri LJ 4060"),
    ],
)
def test_citations(text: str, reporter: str, citation: str) -> None:
    (found,) = extract_citations(text)

    assert (found.reporter, found.citation) == (reporter, citation)


def test_scc_online_is_not_also_a_plain_scc_citation() -> None:
    assert [c.citation for c in extract_citations("2021 SCC OnLine SC 1002")] == [
        "2021 SCC OnLine SC 1002"
    ]


def test_parallel_citations_are_both_found() -> None:
    found = extract_citations("(2013) 1 SCC 353 : (2013) 1 SCC (Civ) 491")

    assert [c.citation for c in found] == ["(2013) 1 SCC 353", "(2013) 1 SCC (Civ) 491"]


def test_headnote_citations_are_found_too_but_runner_decides() -> None:
    (refs,) = extract_judgment(["Followed: AIR 1978 SC 597"])

    assert [c.citation for c in refs.citations] == ["AIR 1978 SC 597"]


@pytest.mark.parametrize(
    ("raw", "key"),
    [("[2022] 11 S.C.R. 273", "[2022] 11 SCR 273"), ("2022 INSC 952", "2022 INSC 952"), ("", None)],
)
def test_citation_key_for_our_judgments(raw: str, key: str | None) -> None:
    assert citation_key(raw) == key
