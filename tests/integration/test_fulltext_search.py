"""Full-text search against a real, migrated Postgres. Run with THEMIS_RUN_INTEGRATION=1."""

import hashlib
import importlib.util
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import Engine, insert, select, text

from themis.db import make_engine
from themis.ingest.references import ingest_references
from themis.ingest.runs import start_run
from themis.references.filters import StatuteFilter
from themis.retrieval.base import SearchFilters
from themis.retrieval.fulltext import FullTextRetriever
from themis.retrieval.stopwords import LEGAL_STOP_LEXEMES, LEGAL_STOP_WORDS
from themis.storage.tables import judgments, paragraphs

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("THEMIS_RUN_INTEGRATION") != "1",
        reason="set THEMIS_RUN_INTEGRATION=1 with a migrated database",
    ),
]

# (year, bench, [(kind, text)])
CORPUS = [
    (
        2019,
        ["INDIRA BANERJEE"],
        [
            ("preamble", "Headnote: anticipatory bail under Section 438 of the CrPC refused."),
            ("numbered", "Anticipatory bail under Section 438 CrPC was refused by the court."),
            ("numbered", "The learned counsel for the appellant argued at length."),
        ],
    ),
    (
        2022,
        ["UDAY UMESH LALIT", "S. RAVINDRA BHAT"],
        [
            ("numbered", "Prolonged incarceration of an undertrial violates Article 21."),
            ("numbered", "Bail is the rule; the undertrial was in jail for years."),
            ("numbered", "Custodial interrogation was not needed, so bail was granted."),
            ("numbered", "The Supreme Court of India decided the land dispute."),
        ],
    ),
]


@pytest.fixture(scope="module")
def engine() -> Iterator[Engine]:
    engine = make_engine()
    with engine.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE paragraph_references, judgment_references, paragraph_embeddings, "
                "paragraphs, judgment_splits, judgment_texts, judgments, ingest_source_files, "
                "ingest_runs RESTART IDENTITY CASCADE"
            )
        )
    run_id = start_run(engine, "fixture", {})
    with engine.begin() as conn:
        for n, (year, bench, rows) in enumerate(CORPUS):
            judgment_id = conn.execute(
                insert(judgments)
                .values(source_path=f"j{n}", year=year, title=f"Case {n}", bench=bench, raw={},
                        record_hash="x", first_run_id=run_id, last_changed_run_id=run_id)
                .returning(judgments.c.id)
            ).scalar_one()  # fmt: skip
            conn.execute(
                insert(paragraphs),
                [
                    {"judgment_id": judgment_id, "ordinal": i, "kind": kind,
                     "number": i if kind == "numbered" else None,
                     "label": str(i) if kind == "numbered" else None, "text": body,
                     "page_start": 1, "page_end": 1, "char_start": 0, "char_end": len(body),
                     "content_hash": hashlib.sha256(body.encode()).hexdigest()}
                    for i, (kind, body) in enumerate(rows, start=1)
                ],
            )  # fmt: skip
    ingest_references(engine, [2019, 2022])
    yield engine
    engine.dispose()


def texts(engine: Engine, query: str, filters: SearchFilters | None = None) -> list[str]:
    with engine.connect() as conn:
        hits = FullTextRetriever().search(conn, query, filters or SearchFilters(), limit=10)
        by_id = {r.id: r.text for r in conn.execute(select(paragraphs.c.id, paragraphs.c.text))}
    return [by_id[h.paragraph_id] for h in hits]


def test_stop_words_still_stem_to_the_listed_lexemes(engine: Engine) -> None:
    with engine.connect() as conn:
        for word, lexemes in LEGAL_STOP_WORDS.items():
            found = conn.scalar(
                text("SELECT tsvector_to_array(to_tsvector('english', :w))"), {"w": word}
            )
            assert tuple(sorted(found)) == lexemes, word


def test_migration_froze_the_same_stop_list() -> None:
    path = Path(__file__).parents[2] / "migrations" / "versions" / "0007_paragraph_search_vector.py"
    spec = importlib.util.spec_from_file_location("m0007", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.LEGAL_STOP_LEXEMES == LEGAL_STOP_LEXEMES


def test_index_leaves_out_legal_stop_words(engine: Engine) -> None:
    with engine.connect() as conn:
        lexemes = conn.scalar(
            select(text("tsvector_to_array(search_vector)"))
            .select_from(paragraphs)
            .where(paragraphs.c.text.like("The learned counsel%"))
        )

    assert sorted(lexemes) == ["argu", "length"]


def test_ranked_matches_and_no_headnotes(engine: Engine) -> None:
    found = texts(engine, "anticipatory bail Section 438")

    assert found[0] == "Anticipatory bail under Section 438 CrPC was refused by the court."
    assert not any(t.startswith("Headnote") for t in found)


def test_relaxes_to_half_the_terms_but_no_further(engine: Engine) -> None:
    # No paragraph has all four terms; the best have two of them.
    found = texts(engine, "undertrial incarceration jail years")

    assert found == [
        "Bail is the rule; the undertrial was in jail for years.",
        "Prolonged incarceration of an undertrial violates Article 21.",
    ]


def test_a_phrase_must_appear_in_order(engine: Engine) -> None:
    assert texts(engine, '"bail was granted"') == [
        "Custodial interrogation was not needed, so bail was granted."
    ]
    assert texts(engine, '"granted bail"') == []


def test_a_phrase_with_a_dropped_word_still_matches(engine: Engine) -> None:
    assert texts(engine, '"Supreme Court of India"') == [
        "The Supreme Court of India decided the land dispute."
    ]


def test_filters(engine: Engine) -> None:
    query = "bail"
    years = texts(engine, query, SearchFilters(year_from=2020))
    judge = texts(engine, query, SearchFilters(judges=("Indira Banerjee",)))
    statute = texts(engine, query, SearchFilters(statute=StatuteFilter("crpc", "438")))

    assert len(years) == 2
    assert all("Anticipatory" not in t for t in years)
    assert judge == ["Anticipatory bail under Section 438 CrPC was refused by the court."]
    assert statute == judge


def test_nothing_to_search_for(engine: Engine) -> None:
    assert texts(engine, "the learned counsel") == []
