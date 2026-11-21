# ADR-0009: Extract references with rules and judgment context, and label how each statute was found

- **Status:** Accepted
- **Date:** 2026-11-21

## Context

Legal questions are often about a provision: "anticipatory bail under Section 438 CrPC", "Article 21". ADR-0002 notes that embeddings blur "Section 438" and "Section 439", so retrieval needs to filter on provisions exactly, and that needs every provision a paragraph cites, attached to the right statute. Case citations ("(2014) 3 SCC 273") matter too: they link the corpus into a citation graph.

In the 2022 corpus (34,021 court paragraphs):

- Provisions are written in many ways: "Sections 302 and 34 IPC", "Section 302 read with Section 34 of the IPC", "u/s 302/149 IPC", "Section 13(1)(d) of the PC Act", "Order VII Rule 11 CPC", "Article 16(4-A)".
- **"Section 34 of the Act" occurs about 2,600 times.** Which Act is decided by the judgment, not the sentence: about 1,100 paragraphs define shorthand ("(hereinafter 'the Act')", "(for short 'the 1996 Act')"), and many judgments never define it at all because "the Act" is simply the statute the case is about.
- Some names are ambiguous without a year: the Companies Act (1956 or 2013), the Consumer Protection Act (1986 or 2019), "IT Act" (Income Tax or Information Technology).
- Citations are regular: SCC, SCC (Cri/Civ/L&S), SCC OnLine, AIR, SCR and INSC cover nearly all of them. Every judgment in the corpus has a unique SCR citation, so a cited SCR or INSC citation can be linked to the judgment it names.

## Decision

1. **Rules, not a model.** Regular expressions and a small resolver in `themis.references.extract`, pure and unit-tested like the splitter (ADR-0007). A registry (`themis.references.statutes`) gives the ~60 most cited statutes stable ids (`ipc`, `crpc`, `arbitration-act-1996`) and their common names and abbreviations. Any other statute named in full with its year gets an id made from its name (`kerala-land-reforms-act-1963`).
2. **Per-judgment context first.** Before reading provisions, every paragraph of the judgment (headnote included) is scanned for full statute names with years and for definitions. These become aliases for that judgment: "the Act", "the 1996 Act", "the said Code", and a yearless "Companies Act" once the judgment has said "Companies Act, 2013".
3. **Every reference records how its statute was found** (`resolution`):
   - `named`: the text names it ("Section 438 CrPC");
   - `defined`: through the judgment's own shorthand ("Section 34 of the Act", where the judgment defined "the Act");
   - `inherited`: from its chain ("Section 302 read with Section 34 IPC");
   - `default`: an article with no statute is the Constitution's; an Order/Rule is the CPC's;
   - `inferred`: the judgment's dominant statute (at least 60% of its named sections) standing in for an undefined "the Act" or a bare "Section 74", or a named statute just before a bare section in the same paragraph;
   - `unresolved`: no statute attached.
4. **Unclear means unresolved.** An undefined "the Act" with no dominant statute, an ambiguous name, an article of a treaty, or a list of several Acts get no statute. A wrong statute filter silently hides the right paragraphs; a missing one doesn't.
5. **Statute filters leave out inferred references by default** (`StatuteFilter(include_inferred=False)`), because inference measured 74% precision against 97% for explicit references (docs/data.md). They're stored, so a caller can opt in.
6. **Only the court's paragraphs are stored.** Headnotes are read for context but their references aren't kept: Themis never cites them (ADR-0007).
7. **Citations are normalised** ("[2022] 11 S.C.R. 273" → `[2022] 11 SCR 273`) and SCR/INSC citations are linked to the cited judgment when it's in the corpus. Linking re-runs over all unlinked citations each time, so a judgment ingested later still gets linked.
8. **One `paragraph_references` table** for provisions and citations ("references" is reserved in SQL), indexed on `(statute_id, provision_base)` so "Section 13" matches 13(1)(d). `judgment_references` records a signature of each judgment's paragraphs, so re-runs skip unchanged judgments and re-split ones are redone.

## Alternatives considered

- **An NER model (e.g. a legal-domain spaCy or transformer model).** Would need labelled Indian legal text we don't have, would still need the same judgment-level resolution of "the Act", and its errors would be harder to explain or pin with tests. Rules got 97% on explicit references.
- **An LLM pass over each paragraph.** Expensive at corpus scale, nondeterministic, and against ADR-0003 (indexing doesn't depend on a hosted model). Possibly useful later for the unresolved 20%, checked against these rules.
- **Resolve "the Act" only through explicit definitions.** Simpler and precise, but leaves most "Section N of the Act" unresolved, since many judgments never define it. Inference is kept, labelled and excluded from filters by default instead.
- **Always default "the Code" to the CrPC.** Wrong for civil and insolvency cases (CPC, IBC); inference picks the judgment's dominant Code, and never infers the IPC, which judgments call "IPC" rather than "the Code".

## Consequences

- Retrieval can filter on a statute or provision with high precision (#14, #13), and the eval set (#16) can measure what filtering adds.
- About 20% of provisions stay unresolved: bare sections in judgments that discuss several statutes, and Acts named only by an unfamiliar abbreviation. They're still stored with their text, for later rules.
- Precision is measured, not assumed: 50 held-out paragraphs reviewed by hand, kept in `evals/references/review-2022.jsonl` with `scripts/reference_precision.py` to recompute. The review should be repeated after significant rule changes.
- The registry needs occasional additions; unknown statutes still work through slugs, but a statute named once by abbreviation and once in full gets two ids unless the judgment links them.
