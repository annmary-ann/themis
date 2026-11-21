"""Query analysis and planning for full-text search; no database needed."""

import re

from themis.retrieval.fulltext import Analysed, analyse, at_least, phrase_query, plan

STEMS = {
    "anticipatory": "anticipatori",
    "interrogation": "interrog",
    "custodial": "custodi",
    "supreme": "suprem",
    "learned": "learn",
    "the": "",  # English stop words
    "of": "",
}


def fake_lexemes(value: str) -> dict[str, list[int]]:
    """A tiny stand-in for Postgres: lowercase words, a few stems, English stop words."""
    found: dict[str, list[int]] = {}
    for position, word in enumerate(re.findall(r"[a-z0-9]+", value.lower()), start=1):
        lexeme = STEMS.get(word, word)
        if lexeme:
            found.setdefault(lexeme, []).append(position)
    return found


def test_loose_terms_drop_legal_stop_words_and_keep_order() -> None:
    analysed = analyse("Learned counsel argued bail for the undertrial, bail again", fake_lexemes)

    assert analysed.terms == ("argued", "bail", "for", "undertrial", "again")
    assert analysed.phrases == ()


def test_quoted_text_is_a_phrase() -> None:
    analysed = analyse('"anticipatory bail" custodial interrogation', fake_lexemes)

    assert analysed.phrases == ((("anticipatori", 1), ("bail", 2)),)
    assert analysed.terms == ("custodi", "interrog")


def test_a_dropped_word_keeps_its_gap_in_a_phrase() -> None:
    (phrase,) = analyse("“Supreme Court of India”", fake_lexemes).phrases

    assert phrase == (("suprem", 1), ("india", 4))
    assert phrase_query(phrase) == "('suprem' <3> 'india')"


def test_only_stop_words_is_empty() -> None:
    assert analyse("the learned counsel", fake_lexemes).empty


def test_at_least_k_of_n() -> None:
    assert at_least(["a", "b", "c"], 3) == "('a' & 'b' & 'c')"
    assert at_least(["a", "b", "c"], 2) == "(('a' & 'b') | ('a' & 'c') | ('b' & 'c'))"


def test_quotes_inside_lexemes_are_escaped() -> None:
    assert at_least(["o'neil"], 1) == "('o''neil')"


def test_levels_go_from_all_terms_down_to_half() -> None:
    query_plan = plan(Analysed(("a", "b", "c", "d", "e"), ()))

    assert [k for k, _ in query_plan.levels] == [5, 4, 3]
    assert query_plan.rank == "'a' | 'b' | 'c' | 'd' | 'e'"


def test_two_terms_may_relax_to_one() -> None:
    assert [k for k, _ in plan(Analysed(("a", "b"), ())).levels] == [2, 1]


def test_phrases_are_always_required_and_let_loose_terms_go() -> None:
    phrase = (("anticipatori", 1), ("bail", 2))
    query_plan = plan(Analysed(("custodi", "interrog"), (phrase,)))

    assert query_plan.levels == [
        (2, "('anticipatori' <-> 'bail') & ('custodi' & 'interrog')"),
        (1, "('anticipatori' <-> 'bail') & (('custodi') | ('interrog'))"),
        (0, "('anticipatori' <-> 'bail')"),
    ]
    assert query_plan.rank == "('anticipatori' <-> 'bail') | 'custodi' | 'interrog'"


def test_only_a_phrase() -> None:
    query_plan = plan(Analysed((), ((("res", 1), ("judicata", 2)),)))

    assert query_plan.levels == [(0, "('res' <-> 'judicata')")]


def test_long_queries_match_on_their_first_terms_but_rank_on_all() -> None:
    terms = tuple(f"t{i}" for i in range(12))

    query_plan = plan(Analysed(terms, ()))

    assert query_plan.levels[0][1].count("&") == 7  # 8 terms required at the strictest
    assert "'t11'" in query_plan.rank
    assert [k for k, _ in query_plan.levels] == [8, 7, 6, 5, 4]
