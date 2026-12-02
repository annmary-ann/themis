import pytest

from themis.agent.statutes import (
    drop_invented_sections,
    mentions,
    missing_statute,
    named_statutes,
)


@pytest.mark.parametrize(
    ("question", "names"),
    [
        ("How has the Supreme Court interpreted the Telecommunications Act, 2023?",
         ["Telecommunications Act"]),
        ("To convict for poppy straw under the NDPS Act, must the prosecution prove it?",
         ["NDPS Act"]),
        ("What did the Supreme Court decide about the Waqf (Amendment) Act, 2025?",
         ["Waqf (Amendment) Act"]),
        ("Is the Online Gaming (Promotion and Regulation) Act, 2025 constitutional?",
         ["Online Gaming (Promotion and Regulation) Act"]),
        ("How has the Court applied snatching under the Bharatiya Nyaya Sanhita, 2023?",
         ["Bharatiya Nyaya Sanhita"]),
        ("Did the Supreme Court uphold Uttarakhand's Uniform Civil Code?",
         ["Uttarakhand's Uniform Civil Code"]),
        ("How wide is 'deposit' in the Maharashtra Protection of Interest of Depositors Act?",
         ["Maharashtra Protection of Interest of Depositors Act"]),
        ("Can a purchaser claim the acquisition lapsed under Section 24(2) of the 2013 Act?", []),
        ("Can the police arrest someone without a warrant?", []),
    ],
)  # fmt: skip
def test_named_statutes(question: str, names: list[str]) -> None:
    assert named_statutes(question) == names


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("Domestic Violence Act", "the Protection of Women from Domestic Violence Act, 2005"),
        ("NDPS Act", "under the Narcotic Drugs and Psychotropic Substances Act, 1985"),
        ("NDPS Act", "an offence under the NDPS Act"),
        ("Maharashtra Protection of Interest of Depositors Act",
         "the Maharashtra Protection of Interest of Depositors (in Financial "
         "Establishments) Act, 1999"),
        ("Bharatiya Nyaya Sanhita", "repealed and replaced by the BNS in December 2023"),
        ("Digital Personal Data Protection Act", "obligations under the DPDP Act"),
        ("Uttarakhand's Uniform Civil Code", "a Uniform Civil Code for the State"),
        ("Telecommunications Act", "the Telecommunication Act governs licences"),
    ],
)  # fmt: skip
def test_a_judgment_mentions_the_statute_in_other_words(name: str, text: str) -> None:
    assert mentions(name, text)


@pytest.mark.parametrize(
    ("name", "text"),
    [
        # u08: "telecom" in a list of services is not the Telecommunications Act
        ("Telecommunications Act",
         "supply of electrical or other energy, telecom, boarding or lodging"),
        ("Domestic Violence Act", "violence in the home is a crime under the Penal Code"),
        ("NDPS Act", "the Act"),
    ],
)  # fmt: skip
def test_other_statutes_and_loose_words_are_not_a_mention(name: str, text: str) -> None:
    assert not mentions(name, text)


def test_missing_statute_names_the_act_no_judgment_mentions() -> None:
    question = "How has the Supreme Court interpreted the Telecommunications Act, 2023?"
    judgments = ["consumer fora under the Consumer Protection Act, 2019", "telecom services"]

    assert missing_statute(question, judgments) == "Telecommunications Act"


def test_one_judgment_mentioning_any_named_statute_is_enough() -> None:
    question = "Does the IPC or the Bharatiya Nyaya Sanhita apply to snatching?"
    judgments = ["nothing relevant", "the Indian Penal Code was replaced by the BNS"]

    assert missing_statute(question, judgments) is None


def test_a_question_naming_no_statute_is_never_declined() -> None:
    assert missing_statute("Can the police arrest without a warrant?", []) is None


QUESTION = "Can a drunk and drive case get a bail"


@pytest.mark.parametrize(
    ("query", "kept"),
    [
        ("Can a person accused of Section 305 IPC obtain bail in India?",
         "Can a person accused of IPC obtain bail in India?"),
        ("tariff revision under Section 12 of the Electricity Act",
         "tariff revision under the Electricity Act"),
        ("Sections 12 and 25 of the Act", "the Act"),
        ("S. 41A CrPC notice", "CrPC notice"),
        ("deduction u/s 37(1) Income Tax Act", "deduction Income Tax Act"),
        ("bail for drunk driving under the Motor Vehicles Act",
         "bail for drunk driving under the Motor Vehicles Act"),
    ],
)  # fmt: skip
def test_section_numbers_the_question_does_not_give_are_dropped(query: str, kept: str) -> None:
    assert drop_invented_sections(query, QUESTION) == kept


def test_section_numbers_from_the_question_are_kept() -> None:
    question = "Can a purchaser claim the acquisition lapsed under Section 24(2) of the 2013 Act?"
    query = "lapse of acquisition Section 24(2) of the 2013 Act subsequent purchaser"

    assert drop_invented_sections(query, question) == query
