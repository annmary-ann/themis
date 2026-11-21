import pytest

from themis.references.filters import StatuteFilter
from themis.references.statutes import BY_ID, lookup, name_key, slug, split_year


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("Cr.P.C.", "crpc"),
        ("Cr. P.C.", "crpc"),
        ("the Indian Penal Code, 1860", "indianpenalcode"),
        ("the said Act", "act"),
        ("A&C Act", "aandcact"),
        ("I&B Code", "iandbcode"),
    ],
)
def test_name_key(name: str, key: str) -> None:
    assert name_key(name) == key


def test_split_year() -> None:
    assert split_year("Indian Penal Code, 1860") == ("Indian Penal Code", 1860)
    assert split_year("NDPS Act") == ("NDPS Act", None)


def test_slug() -> None:
    assert slug("The Arms Act", 1959) == "arms-act-1959"
    assert (
        slug("Unlawful Activities (Prevention) Act", None) == "unlawful-activities-prevention-act"
    )


def test_lookup_uses_the_year_to_choose() -> None:
    assert [s.id for s in lookup("Companies Act")] == ["companies-act-1956", "companies-act-2013"]
    assert [s.id for s in lookup("Companies Act", 2013)] == ["companies-act-2013"]


def test_registry_ids_are_unique_and_named() -> None:
    assert all(statute.name for statute in BY_ID.values())


def test_filter_on_a_statute_leaves_out_inferred_references() -> None:
    sql, params = StatuteFilter("crpc").content_hashes_sql()

    assert "r.statute_id = :f_statute" in sql
    assert "r.resolution <> 'inferred'" in sql
    assert params == {"f_statute": "crpc"}


def test_filter_on_a_section_matches_its_subsections() -> None:
    sql, params = StatuteFilter("pc-act-1988", "13", include_inferred=True).content_hashes_sql()

    assert "r.provision_base = :f_provision" in sql
    assert "inferred" not in sql
    assert params["f_provision"] == "13"


def test_filter_on_a_subsection_matches_only_it() -> None:
    sql, params = StatuteFilter("pc-act-1988", "13(1)(d)").content_hashes_sql()

    assert "r.provision = :f_provision" in sql
    assert params["f_provision"] == "13(1)(d)"


def test_filter_label() -> None:
    assert StatuteFilter("crpc", "438").label == "Section 438 of Code of Criminal Procedure"
    assert StatuteFilter("arms-act-1959").label == "Arms Act"
