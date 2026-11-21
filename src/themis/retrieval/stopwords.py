"""Legal stop words: procedural filler removed from the full-text index and queries.

Postgres ranking (ts_rank_cd) has no notion of how rare a word is, so a word found in
half of all paragraphs counts as much as "anticipatory". These words are that common in
judgments and carry no meaning for search. Substantive words that are also common
("section", "act", "high", "right", "law") are kept: "High Court" and "right to
privacy" need them.

Document frequency in the 2022 court paragraphs: court 52%, case 35%, appellant 29%,
also 26%, would 24%, respondent 22%, said 21%, may 20%, judgment 20%, made 20%,
learned 18%, therefore 17%; the rest are honorifics and drafting words.

The index stores stemmed lexemes, so the list is kept stemmed too. An integration test
checks that each word still stems to its lexeme, and that migration 0007 froze the
same list.
"""

# word -> its English-stemmed lexeme(s) in Postgres
LEGAL_STOP_WORDS: dict[str, tuple[str, ...]] = {
    "aforesaid": ("aforesaid",),
    "also": ("also",),
    "appellant": ("appel",),  # also covers "appellants" and "appellate"
    "case": ("case",),
    "counsel": ("counsel",),
    "court": ("court",),
    "dr": ("dr",),
    "herein": ("herein",),
    "hereinafter": ("hereinaft",),
    "hon'ble": ("ble", "hon"),
    "honble": ("honbl",),
    "however": ("howev",),
    "judgment": ("judgment",),
    "learned": ("learn",),
    "made": ("made",),
    "may": ("may",),
    "mr": ("mr",),
    "ms": ("ms",),
    "respondent": ("respond",),
    "said": ("said",),
    "shri": ("shri",),
    "smt": ("smt",),
    "sri": ("sri",),
    "supra": ("supra",),
    "therefore": ("therefor",),
    "thereof": ("thereof",),
    "upon": ("upon",),
    "v": ("v",),
    "versus": ("versus",),
    "vs": ("vs",),
    "wherein": ("wherein",),
    "would": ("would",),
}

LEGAL_STOP_LEXEMES: tuple[str, ...] = tuple(
    sorted({lexeme for lexemes in LEGAL_STOP_WORDS.values() for lexeme in lexemes})
)
