"""Known statutes and how judgments name them.

Every statute gets a stable id (``ipc``, ``crpc``, ``constitution``). The registry holds
the central statutes cited most often in the 2022 corpus. Any other statute named in
full with its year ("the Arms Act, 1959") gets an id made from its name and year
(``arms-act-1959``), so it can still be filtered on.

Names are compared by ``name_key``: lowercase, letters and digits only, no leading
"the", no trailing year. "Cr.P.C.", "Cr. P.C." and "CrPC" all become ``crpc``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_YEAR_SUFFIX = re.compile(r"[\s,]*\(?\b(1[89]\d\d|20\d\d)\)?\s*$")
_LEADING_THE = re.compile(r"^\s*(?:the|this|that|said|aforesaid|present)\s+", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Statute:
    id: str
    name: str
    year: int | None
    aliases: tuple[str, ...] = ()


def split_year(name: str) -> tuple[str, int | None]:
    """ "Indian Penal Code, 1860" -> ("Indian Penal Code", 1860)."""
    match = _YEAR_SUFFIX.search(name)
    if not match:
        return name.strip(), None
    return name[: match.start()].strip(), int(match.group(1))


def name_key(name: str) -> str:
    """Comparable form of a statute name or abbreviation, without its year."""
    bare, _ = split_year(name)
    while True:
        stripped = _LEADING_THE.sub("", bare)
        if stripped == bare:
            break
        bare = stripped
    return re.sub(r"[^a-z0-9]", "", bare.lower().replace("&", "and"))


def slug(name: str, year: int | None) -> str:
    """Id for a statute outside the registry: "Arms Act", 1959 -> "arms-act-1959"."""
    words = re.sub(r"[^a-z0-9]+", "-", name.lower().replace("&", "and")).strip("-")
    words = re.sub(r"^the-", "", words)
    return f"{words}-{year}" if year else words


_REGISTRY = (
    Statute("constitution", "Constitution of India", 1950, ("Constitution", "Indian Constitution")),
    Statute("ipc", "Indian Penal Code", 1860, ("IPC", "Penal Code", "I.P.C.")),
    Statute(
        "crpc",
        "Code of Criminal Procedure",
        1973,
        ("CrPC", "Cr.P.C.", "Criminal Procedure Code", "Code of Criminal Procedure"),
    ),
    Statute("cpc", "Code of Civil Procedure", 1908, ("CPC", "C.P.C.", "Civil Procedure Code")),
    Statute("evidence-act-1872", "Indian Evidence Act", 1872, ("Evidence Act",)),
    Statute(
        "arbitration-act-1996",
        "Arbitration and Conciliation Act",
        1996,
        ("Arbitration Act", "A&C Act"),
    ),
    Statute("ibc-2016", "Insolvency and Bankruptcy Code", 2016, ("IBC", "I&B Code", "IB Code")),
    Statute(
        "sarfaesi-act-2002",
        "Securitisation and Reconstruction of Financial Assets and Enforcement of "
        "Security Interest Act",
        2002,
        (
            "SARFAESI Act",
            "SARFAESI",
            "Security Interest Act",
            "Securitization and Reconstruction of Financial Assets "
            "and Enforcement of Security Interest Act",
        ),
    ),
    Statute("ni-act-1881", "Negotiable Instruments Act", 1881, ("NI Act", "N.I. Act")),
    Statute("limitation-act-1963", "Limitation Act", 1963),
    Statute("contract-act-1872", "Indian Contract Act", 1872, ("Contract Act",)),
    Statute("companies-act-1956", "Companies Act", 1956),
    Statute("companies-act-2013", "Companies Act", 2013),
    Statute("income-tax-act-1961", "Income Tax Act", 1961, ("Income-tax Act", "I.T. Act")),
    Statute("it-act-2000", "Information Technology Act", 2000),
    Statute("cgst-act-2017", "Central Goods and Services Tax Act", 2017, ("CGST Act",)),
    Statute("igst-act-2017", "Integrated Goods and Services Tax Act", 2017, ("IGST Act",)),
    Statute(
        "pocso-act-2012",
        "Protection of Children from Sexual Offences Act",
        2012,
        ("POCSO Act", "POCSO"),
    ),
    Statute("pmla-2002", "Prevention of Money Laundering Act", 2002, ("PMLA", "PML Act")),
    Statute(
        "ndps-act-1985",
        "Narcotic Drugs and Psychotropic Substances Act",
        1985,
        ("NDPS Act", "NDPS"),
    ),
    Statute("arms-act-1959", "Arms Act", 1959),
    Statute("land-acquisition-act-1894", "Land Acquisition Act", 1894, ("L.A. Act", "LA Act")),
    Statute(
        "rfctlarr-act-2013",
        "Right to Fair Compensation and Transparency in Land Acquisition, Rehabilitation "
        "and Resettlement Act",
        2013,
        ("2013 Land Acquisition Act", "Rehabilitation and Resettlement Act", "RFCTLARR Act"),
    ),
    Statute("tpa-1882", "Transfer of Property Act", 1882, ("TP Act", "T.P. Act")),
    Statute("general-clauses-act-1897", "General Clauses Act", 1897),
    Statute("pc-act-1988", "Prevention of Corruption Act", 1988, ("PC Act", "P.C. Act")),
    Statute("specific-relief-act-1963", "Specific Relief Act", 1963),
    Statute("mv-act-1988", "Motor Vehicles Act", 1988, ("MV Act", "M.V. Act")),
    Statute("customs-act-1962", "Customs Act", 1962),
    Statute("central-excise-act-1944", "Central Excise Act", 1944),
    Statute(
        "sc-st-act-1989",
        "Scheduled Castes and the Scheduled Tribes (Prevention of Atrocities) Act",
        1989,
        ("SC/ST Act", "SC/ST (Prevention of Atrocities) Act", "Atrocities Act"),
    ),
    Statute("uapa-1967", "Unlawful Activities (Prevention) Act", 1967, ("UAPA", "UAP Act")),
    Statute("id-act-1947", "Industrial Disputes Act", 1947, ("ID Act", "I.D. Act")),
    Statute("registration-act-1908", "Registration Act", 1908),
    Statute("stamp-act-1899", "Indian Stamp Act", 1899, ("Stamp Act",)),
    Statute("hindu-succession-act-1956", "Hindu Succession Act", 1956, ("HSA",)),
    Statute("hindu-marriage-act-1955", "Hindu Marriage Act", 1955, ("HMA",)),
    Statute(
        "dv-act-2005",
        "Protection of Women from Domestic Violence Act",
        2005,
        ("DV Act", "D.V. Act"),
    ),
    Statute("electricity-act-2003", "Electricity Act", 2003),
    Statute(
        "mmdr-act-1957",
        "Mines and Minerals (Development and Regulation) Act",
        1957,
        ("MMDR Act", "MMRD Act"),
    ),
    Statute("rera-2016", "Real Estate (Regulation and Development) Act", 2016, ("RERA",)),
    Statute(
        "rp-act-1951",
        "Representation of the People Act",
        1951,
        ("RP Act", "R.P. Act"),
    ),
    Statute("competition-act-2002", "Competition Act", 2002),
    Statute("mcoca-1999", "Maharashtra Control of Organised Crime Act", 1999, ("MCOCA",)),
    Statute("consumer-protection-act-1986", "Consumer Protection Act", 1986),
    Statute("consumer-protection-act-2019", "Consumer Protection Act", 2019),
    Statute(
        "juvenile-justice-act-2015",
        "Juvenile Justice (Care and Protection of Children) Act",
        2015,
        ("JJ Act",),
    ),
    Statute(
        "juvenile-justice-act-2000", "Juvenile Justice (Care and Protection of Children) Act", 2000
    ),
    Statute("trade-marks-act-1999", "Trade Marks Act", 1999),
    Statute("sebi-act-1992", "Securities and Exchange Board of India Act", 1992, ("SEBI Act",)),
    Statute("army-act-1950", "Army Act", 1950),
    Statute("ep-act-1986", "Environment (Protection) Act", 1986, ("EP Act", "E.P. Act")),
    Statute("nh-act-1956", "National Highways Act", 1956, ("NH Act",)),
    Statute(
        "tada-1987",
        "Terrorist and Disruptive Activities (Prevention) Act",
        1987,
        ("TADA", "TADA Act"),
    ),
    Statute("ngt-act-2010", "National Green Tribunal Act", 2010, ("NGT Act",)),
    Statute("bns-2023", "Bharatiya Nyaya Sanhita", 2023, ("BNS",)),
    Statute("bnss-2023", "Bharatiya Nagarik Suraksha Sanhita", 2023, ("BNSS",)),
    Statute("bsa-2023", "Bharatiya Sakshya Adhiniyam", 2023, ("BSA",)),
)

BY_ID = {s.id: s for s in _REGISTRY}


def _index() -> dict[str, list[Statute]]:
    index: dict[str, list[Statute]] = {}
    for statute in _REGISTRY:
        for name in (statute.name, *statute.aliases):
            bucket = index.setdefault(name_key(name), [])
            if statute not in bucket:
                bucket.append(statute)
    return index


# name key -> statutes it can mean (several when the name is reused, e.g. Companies Act)
BY_KEY = _index()


def lookup(name: str, year: int | None = None) -> list[Statute]:
    """Registry statutes ``name`` can refer to; one when it's unambiguous."""
    candidates = BY_KEY.get(name_key(name), [])
    if year is not None:
        dated = [s for s in candidates if s.year == year]
        # A year that matches none (a typo, or an amendment year) keeps the candidates.
        return dated or candidates
    return candidates
