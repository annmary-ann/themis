"""Questions that name another country's law, caught before the classifier (#99).

The classifier is told to choose indian_law when unsure (#65): a wrong "out of scope"
loses an answer, a wrong "in scope" costs only a search that finds nothing. But "What is
the punishment for shoplifting in California?" isn't an unsure case, and qwen2.5:3b
still classed it as Indian law. It was searched, drafted and declined after 184 s with a
reason that said Themis had found judgments on it.

This check needs no model call. It fires only when the question puts the law in a named
foreign place ("in California", "under UK law", "the US Supreme Court", "California's
penal code") and names nothing Indian. A foreign place mentioned any other way ("Is the
basic structure doctrine borrowed from Germany?") is left to the classifier, because
Indian judgments discuss foreign law all the time.
"""

from __future__ import annotations

import re

_US_STATES = (
    "Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|"
    "Georgia|Hawaii|Idaho|Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|"
    "Massachusetts|Michigan|Minnesota|Mississippi|Missouri|Montana|Nebraska|Nevada|"
    "New Hampshire|New Jersey|New Mexico|New York|North Carolina|North Dakota|Ohio|"
    "Oklahoma|Oregon|Pennsylvania|Rhode Island|South Carolina|South Dakota|Tennessee|"
    "Texas|Utah|Vermont|Virginia|Washington|West Virginia|Wisconsin|Wyoming"
)
# Case-sensitive: "in US" names a country, "in us" doesn't.
_ABBREVIATION = r"(?-i:U\.?S\.?A?\.?|U\.?K\.?|UAE|EU)\b"
_COUNTRIES = (
    rf"the\s+United\s+States(?:\s+of\s+America)?|(?:the\s+)?{_ABBREVIATION}|America|"
    r"the\s+United\s+Kingdom|Britain|Great\s+Britain|England|"
    r"Scotland|Wales|Northern\s+Ireland|Ireland|Canada|Australia|New\s+Zealand|"
    r"Singapore|Malaysia|Pakistan|Bangladesh|Sri\s+Lanka|Nepal|Bhutan|China|Japan|"
    r"Korea|South\s+Korea|Germany|France|Italy|Spain|Netherlands|Switzerland|Sweden|"
    r"Norway|Denmark|Russia|Brazil|Mexico|South\s+Africa|Nigeria|Kenya|"
    r"Dubai|Saudi\s+Arabia|Qatar|Israel|the\s+European\s+Union"
)
_PLACE = rf"(?:{_COUNTRIES}|{_US_STATES})"
_ADJECTIVE = (
    rf"{_ABBREVIATION}|American|British|English|Scottish|Irish|Canadian|Australian|"
    r"Singaporean|Malaysian|Pakistani|Bangladeshi|Sri\s+Lankan|Nepali|Nepalese|Chinese|"
    r"Japanese|Korean|German|French|Italian|Spanish|Dutch|Swiss|Swedish|Russian|"
    r"Brazilian|Mexican|South\s+African|European"
)
_LAW = (
    r"(?:law|laws|courts?|supreme\s+court|high\s+court|penal\s+code|criminal\s+code|"
    r"code|statutes?|constitution|legislation|government|judges?|judiciary)"
)
_FOREIGN = re.compile(
    # "in California", "under UK law", "of the United States"
    rf"\b(?:in|under|of|within)\s+(?:{_PLACE})\b(?!\s+v\.?\s)"
    # "California law", "the UK Supreme Court", "California's penal code"
    rf"|\b(?:{_PLACE})(?:'s)?\s+(?:[A-Za-z]+\s+)?{_LAW}\b"
    # "American law", "the US Supreme Court", "English courts"
    rf"|\b(?:{_ADJECTIVE})\s+{_LAW}\b",
    re.IGNORECASE,
)
_INDIAN_STATES = (
    "Andhra|Arunachal|Assam|Bihar|Chhattisgarh|Goa|Gujarat|Haryana|Himachal|Jharkhand|"
    "Karnataka|Kerala|Madhya Pradesh|Maharashtra|Manipur|Meghalaya|Mizoram|Nagaland|"
    "Odisha|Orissa|Punjab|Rajasthan|Sikkim|Tamil Nadu|Telangana|Tripura|Uttar Pradesh|"
    "Uttarakhand|West Bengal|Delhi|Jammu|Kashmir|Ladakh|Puducherry|Chandigarh|"
    "Mumbai|Bombay|Chennai|Madras|Kolkata|Calcutta|Bengaluru|Bangalore|Hyderabad|Pune"
)
_INDIAN = re.compile(
    rf"\b(?:India|Indian|Bharat|IPC|CrPC|CPC|BNS|BNSS|BSA|NRI|OCI|rupees?|Rs\.?|lakhs?|"
    rf"crores?|Lok\s+Sabha|Rajya\s+Sabha|Panchayat|{_INDIAN_STATES})\b",
    re.IGNORECASE,
)


# "A divorce obtained in the US", "a marriage registered in Nepal": something that
# happened abroad, which Indian law may still decide (is it recognised here?).
_EVENT_ABROAD = re.compile(
    r"\b(?:obtained|registered|married|solemni[sz]ed|born|executed|signed|granted|issued|"
    r"made|living|residing|settled|working|studying|employed|abroad)\s*$",
    re.IGNORECASE,
)


def foreign_jurisdiction(question: str) -> str | None:
    """The words that put the question under another country's law, or None."""
    if _INDIAN.search(question):
        return None
    for found in _FOREIGN.finditer(question):
        if not _EVENT_ABROAD.search(question[: found.start()]):
            return found.group(0)
    return None
