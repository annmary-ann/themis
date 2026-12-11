# Results

Measured numbers, with how they were produced. Each section names the command that reproduces it.

## Retrieval (#16)

**Question:** which search strategy finds the paragraphs that answer a legal question, and at what cost?

### The test set

50 questions over the 2022 judgments (the year with embeddings), in [`evals/retrieval/`](../evals/retrieval/README.md):

- **25 known-item questions.** 25 paragraphs were drawn at random (seeded, one per judgment, 80-600 words), and a question was written for each without reusing its distinctive words. The seed paragraph is gold before any search runs, so these also catch paragraphs that no strategy finds.
- **25 topic questions** on common legal subjects (arrest, anticipatory bail, res judicata, s.138 NI Act, default bail, …), graded only from what the strategies retrieved.
- **Audiences** (ADR-0005): 18 general, 14 student, 18 practitioner.
- **Grades:** 2 = answers the question, 1 = helps answer it (the law involved, the argument, the facts in issue), 0 = doesn't. Unjudged paragraphs count as 0.
- **Pooling:** the top 10 of every strategy, including reranking with and without its time budget, were graded: 1,129 paragraphs, 634 relevant.
- **Excluded:** the 13 judgments from 2022 that still have a paragraph over 10,000 words are left out, because #51 will re-split them and change their keys.

**Who graded:** Claude drafted the questions and every grade, with a one-line reason each. **These grades have not yet been reviewed by a person** (`reviewed: false` in `judgments.jsonl`; the eval prints how many have been). Read the numbers as a well-documented first pass, not as an independent benchmark.

### Results

`uv run poe eval-retrieval` (2022 corpus, top 20 per question, laptop CPU, default settings):

| Strategy | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@10 | Judged@20 | p50 | p95 |
|---|---|---|---|---|---|---|---|---|
| fulltext | 0.169 | 0.319 | 0.512 | 0.629 | 0.365 | 0.68 | 287 ms | 594 ms |
| vector | 0.342 | 0.588 | 0.766 | 0.953 | 0.713 | 0.69 | 43 ms | 77 ms |
| hybrid | 0.328 | 0.545 | 0.803 | 0.899 | 0.661 | 0.84 | 382 ms | 863 ms |
| **hybrid-rerank** (default) | **0.359** | 0.580 | **0.804** | **0.957** | **0.729** | 0.84 | 1.39 s | 1.57 s |
| hybrid-rerank, no time budget | 0.385 | 0.638 | 0.828 | 0.950 | 0.778 | 0.71 | 5.3 s | 9.6 s |

Differences from hybrid-rerank over the same 50 questions (mean, 95% paired bootstrap interval; an interval that contains 0 is not a reliable difference):

| Strategy | nDCG@10 | Recall@10 | MRR |
|---|---|---|---|
| fulltext | -0.364 [-0.432, -0.299] | -0.262 [-0.320, -0.207] | -0.328 [-0.432, -0.226] |
| vector | -0.016 [-0.057, +0.026] | +0.008 [-0.034, +0.047] | -0.004 [-0.011, +0.000] |
| hybrid | -0.068 [-0.102, -0.034] | -0.035 [-0.058, -0.015] | -0.058 [-0.103, -0.020] |
| hybrid-rerank, no budget (separate run, vs vector) | +0.065 [+0.020, +0.110] | +0.050 [+0.004, +0.102] | -0.003 [-0.030, +0.021] |

By audience (nDCG@10): hybrid-rerank 0.718 general / 0.803 student / 0.683 practitioner; vector 0.702 / 0.737 / 0.704. The full tables by kind and audience are printed by the eval.

### What the numbers say

1. **Full-text alone is far behind** on every measure, for every audience. Plain-language questions rarely share words with the judgment that answers them. It stays in the system as the exact-term leg of hybrid search, and for years without embeddings.
2. **Vector search is the bargain.** Its first relevant result is almost always at rank 1 (MRR 0.95), and it takes 43 ms.
3. **Fusing full-text into vector hurts the top of the list** (hybrid's nDCG@10 is 0.05 below vector's) and helps only deeper down (Recall@20). Reranking recovers the top.
4. **The reranker is good, but the CPU budget holds it back.** With no time limit, reranking is clearly the best (nDCG@10 0.778, significantly above vector). Inside the 1.5 s budget it scores only part of its candidates, and the gain over vector shrinks to within noise. Reranking 20 candidates instead of 50 fits the budget better at no measurable loss, so the default depth is now 20. Because the budget cuts by time, reranked results vary slightly from run to run: two runs of the same settings gave nDCG@10 0.748 and 0.729.
5. **Pooling matters.** A first comparison made the unbudgeted reranker look worse than vector (0.682 vs 0.744). That was an artefact: its results came from a list that hadn't been pooled, and unjudged paragraphs count as misses. After its top 10 were graded too, it came out best. Judged@20 shows how much each score rests on graded paragraphs. Recall@20 is the least reliable column, because only each strategy's top 10 was pooled.

### Decision

**Default: `hybrid-rerank`**, rerank depth 20, 1.5 s budget.

- **Best numbers:** it has the best point estimates on the fully graded measures and meets the Recall@20 ≥ 0.80 target in [architecture.md](architecture.md).
- **Works for every year:** it covers years that have no embeddings yet (only 2022 has them; vector search finds nothing elsewhere).
- **Fits the answer path:** the answer pipeline (M3) spends seconds on the LLM anyway, so 1.4 s of retrieval fits.
- **`vector` is the fast alternative**, at 1/50 of the latency (tied with hybrid-rerank in the first run, slightly behind it after #51), for search-as-you-type or once the whole decade is embedded.
- **The reranker has headroom:** a GPU, a faster CPU or a hosted reranker behind the same interface (ADR-0012) would deliver the unbudgeted quality.

### After splitter v3 (#51, 6 December 2026)

Re-splitting removed every paragraph over 10,000 words (25 judgments in 2022 changed) and the stale labels were fixed ([data.md](data.md#measured-no-more-giant-paragraphs-51-splitter-v3)): 1,115 graded paragraphs, 633 relevant. Same 50 questions, same settings:

| Strategy | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@10 | Judged@20 | p50 | p95 |
|---|---|---|---|---|---|---|---|---|
| vector | 0.342 | 0.586 | 0.765 | 0.953 | 0.710 | 0.69 | 27 ms | 64 ms |
| **hybrid-rerank** (default) | **0.375** | **0.607** | **0.809** | **0.970** | **0.761** | 0.79 | 1.36 s | 1.53 s |

Hybrid-rerank's nDCG@10 rose from 0.729 to 0.761, and its lead over vector (-0.051 [-0.089, -0.013]) is now a reliable difference rather than a tie. Giant paragraphs had been crowding the fused list and were cut to 256 tokens before the reranker read them; vector search was barely affected. The unbudgeted reranker and the other strategies weren't re-run.

### Limits

- **Small and unreviewed.** 50 questions; differences under about 0.04 nDCG@10 are within noise. The grades are Claude's until reviewed.
- **Only 2022:** the decade isn't embedded yet, so this says nothing about cross-year search.
- **Pool depth 10:** Recall@20 is understated for strategies whose ranks 11-20 weren't pooled (see Judged@20).
- **Same author for questions and grades:** the 25 known-item seeds limit this, since their gold was fixed before any search.

## Answers (#24)

**Question:** how often does Themis answer correctly, with correct citations, and decline when it should? And what does the citation verifier change?

### How it's measured

`uv run poe eval-answers run [--sample N]` asks the questions of the answer set ([docs/evals.md](evals.md)) through the same agent the API uses. It saves one record per question (resumable) and writes `scores.json` and `report.md` under `.cache/evals/answers/<run>/`. `report <run>` re-scores a saved run. Everything is local: the configured model, the dev database, and the verifier's NLI model.

| Metric | Meaning |
|---|---|
| Answered / wrongly declined / correctly declined | Behaviour on the 85 answerable and the 15 decline questions |
| Key points covered | Share of a question's key points the answer entails, scored by the local NLI model (entailment ≥ 0.5). A proxy for answer quality: an answer can make a point in words the model misses |
| Citation precision vs gold | Share of cited paragraphs that are gold. A **lower bound**: gold isn't exhaustive, so a correct citation outside gold counts against it. Also reported at judgment level |
| Citation recall vs gold | Share of gold paragraphs (and gold judgments) cited. A wrong decline scores 0 |
| Draft vs final | The same metrics on the model's raw draft, as if shipped without the verifier, and on the verified answer: the "with and without the verifier" comparison |
| Groundedness | Share of the draft's citations the verifier found supported; sentences removed per answer; citations to sources never given |
| Cost | Latency p50/p95, model calls, tokens and cost per question |

LangSmith export (optional in #24) is left out on purpose: it would send questions, answers and judgments to an outside service, and nothing needs it yet.

### Baseline (25 Nov 2026): `baseline-v1`

**Setup:** 20 questions (stratified sample of answer set v1, seed 24: 17 answerable, 3 to decline), qwen2.5:3b through local Ollama on a laptop CPU, hybrid-rerank search over 2015-2024, verifier `nli-deberta-v3-xsmall` (pass ≥ 0.7, fail < 0.2), commit `a1d9f60` (after #65, #67, #68). Two questions (s05, t16) hit the 120 s model-call timeout while the laptop was short of memory. They were rerun with `THEMIS_LLM_TIMEOUT_S=300` and the run has no errors.

| Behaviour | |
|---|---|
| Answerable questions answered | 59% (10/17) |
| Answerable questions wrongly declined | 41% (7/17) |
| Out-of-scope / not-in-corpus questions declined | 100% (3/3) |

| Answer quality (answerable questions) | Draft (no verifier) | Final (verified) |
|---|---|---|
| Key points covered | 45% | 10% |
| Citation precision vs gold (lower bound) | 26% | 25% |
| Citation precision, same judgment as gold | 84% | 81% |
| Citation recall vs gold | 38% | 27% |
| Gold judgments cited | 56% | 50% |

| Grounding and cost | |
|---|---|
| Draft citations the verifier found supported | 36% |
| Drafted sentences removed per answer | 10.5 |
| Citations to sources never given | 81, all in one answer (see below) |
| Gold paragraphs among the sources the draft saw | 52% |
| Latency p50 / p95 | 283 s / 397 s |
| Model calls / tokens per question | 5.2 / 5,764 |
| Cost per question | $0 (local model) |

| By type | n | Answered | Key points (final) |
|---|---|---|---|
| comparison | 3 | 67% | 22% |
| doctrine | 3 | 0% | 0% |
| facts | 4 | 75% | 8% |
| holding | 4 | 50% | 17% |
| statute | 3 | 100% | 0% |
| unanswerable | 3 | declined 100% | - |

With n = 20, differences between types and audiences are anecdotes, not findings. Full breakdown, including by audience: `uv run poe eval-answers report baseline-v1`.

### What the baseline says

1. **Every wrong decline is a draft with no citations at all.** All 7 wrongly declined questions (c02, h03, h11, k24, t10, t16, t24) got a full draft of 170-620 words that cited no source. The verifier removes uncited sentences, nothing was left, and Themis declined. None was declined by the scope check. In the stopped first run (24 Nov, before #65), 2 of 7 were wrongly classified as out of scope; here, after #65's reason-first scope prompt, none of 17 were. This is the biggest lever. The model needs to be made to cite, or asked again when it doesn't. Further verifier changes won't fix it.
2. **The verifier is doing its job, and that's expensive with this model.** It found only 36% of draft citations supported, so key points covered fall from 45% to 10%. Part of that is unsupported text removed correctly. Part is correct sentences lost because the model cited them badly or not at all (the pattern #65 fixed for sentences that borrow a citation).
3. **"81 fabricated citations" is one runaway answer.** On k11 the model got stuck in a loop and wrote `[S1] [S2] … [S88]` with only 7 sources. The existence check removed all 81. No fabricated citation reached a final answer in this run.
4. **Retrieval caps everything above it.** Only 52% of gold paragraphs were among the sources the draft saw. Citation recall can't beat that, whatever the model does.
5. **Citations land in the right judgment much more often than on the right paragraph** (81% vs 25%). Gold isn't exhaustive, so paragraph-level precision is a lower bound.
6. **Declining is reliable** (3/3), and no unsupported sentence was shown to the reader.

**Next:** when a draft has no citations, ask the model once more to cite before declining. Measure the change against this baseline, using the same 20 questions and seed.

### Fixing uncited drafts (#72): `recite-v2`

**What changed:**
1. **Headings become labels.** Looking at the first partial run (`recite-v1`) showed that many "uncited" drafts *did* cite. The model copied a source's heading (`[MANOJ v. STATE OF M.P., 2022 INSC 606, para 191]`, or an inline "2022 INSC 1105, para 55") instead of its `[S4]` label, and the verifier only reads labels. `agent/anchors.py` now maps such citations to the labels of sources the draft was given. A judgment cited without a paragraph gets all its given paragraphs, and a paragraph that wasn't given gets nothing. The verifier then checks them like any other citation.
2. **Ask once more.** If a paragraph or list item of 12 or more words still has no valid citation, the model is asked once to rewrite the draft with citations, and the better-cited version goes to the unchanged verifier.

Same 20 questions and seed as `baseline-v1`, same model and settings (except a 300 s model-call timeout), 0 errors:

| | baseline-v1 | recite-v2 |
|---|---|---|
| Answerable questions answered | 59% (10/17) | **88% (15/17)** |
| Answerable questions wrongly declined | 41% (7/17) | 12% (2/17) |
| Out-of-scope / not-in-corpus questions declined | 100% (3/3) | 67% (2/3), see u02 below |
| Key points covered, final | 10% | 14% |
| Citation precision vs gold, final (lower bound) | 25% | 35% |
| Citation precision, same judgment as gold, final | 81% | 73% |
| Citation recall vs gold, final | 27% | 38% |
| Gold judgments cited, final | 50% | 55% |
| Draft citations the verifier found supported | 36% | 37% |
| Drafted sentences removed per answer | 10.5 | 8.0 |
| Citations to sources never given | 81 (one runaway answer) | 0 |
| Drafts re-asked for citations | - | 11/20 |
| Gold paragraphs among the sources the draft saw | 52% | 59% |
| Latency p50 / p95 | 283 s / 397 s | 257 s / 509 s |
| Model calls / tokens per question | 5.2 / 5,764 | 6.9 / 8,815 |

**What it says:**
1. **6 of the 7 wrong declines are now answered** (c02, h03, h11, t10, t16, t24). k24 is still declined, even after asking again. s01, answered in the baseline, was declined this time (point 4).
2. **Some of the change is the model's own randomness.** h03 wasn't re-asked: this time the model wrote a cited draft on its own (in the baseline, its draft cited nothing). c03 swung the other way in `recite-v1`. The share of gold paragraphs retrieved also moved (52% → 59%) with no change to search, because the model writes the search queries. With n = 20 and a sampling model, treat single questions as anecdotes. The direction is clear, but the exact sizes aren't.
3. **One not-in-corpus question got a non-answer (u02).** It asks about snatching under the Bharatiya Nyaya Sanhita, 2023, which no judgment in the corpus applies. The verifier removed 32 sentences and kept one true but irrelevant sentence about cheating versus criminal breach of trust. Nothing unsupported was shown, but an answer that doesn't answer the question should be a decline. Follow-up: #74.
4. **A trailing citation for a whole paragraph still loses correct answers (s01).** The draft (Domestic Violence Act, right to reside) put one `[S1, S2, S7, S8]` at the end of a 5-sentence paragraph. That counts as cited, so it wasn't re-asked. The verifier then rejected every sentence, although it reads as a fair plain-language paraphrase. This is a verifier-recall problem, separate from #72.
5. **The cost is one extra model call on half the questions:** +1.7 calls, +53% tokens, and p95 up by about 2 minutes on a laptop CPU.

**Correction (27 Nov, from #74):** two of the 15 answers above aren't real answers. t16's kept text is only `#### S1: [S1] #### S3: [S3]`, and s11's is one sentence that doesn't address the question. The baseline has the same problem: k11 kept only "The Court's ruling [S…" and s11 the same stray sentence. Counting only real answers, answerable questions answered go from **8/17 (47%) in the baseline to 13/17 (76%) after #72**. The rate dropped in both runs, but the gain from #72 holds.

### Answers that don't answer (#74)

**Problem:** the verifier keeps only supported sentences, so what's shown is true, but it can be beside the point. u02, a not-in-corpus question about snatching under the Bharatiya Nyaya Sanhita, kept 1 sentence of 33, about cheating versus breach of trust, and was shown as an answer. Two verifier and agent gaps let these through:

1. **Empty claims passed the NLI check.** In t16, a heading line `#### S1:` with its label was checked as a "sentence". The NLI model scores an empty hypothesis as entailed (0.98), so it was kept. Now a sentence with fewer than 3 words, once labels and markup are removed, is no claim. It's dropped with the new check method `empty`, never counted as supported, and not counted as an unsupported sentence either.
2. **Stray survivors were shown.** If the verifier removed at least 75% of the drafted sentences *and* the kept text shares fewer than 2 topic words with the question, the agent now declines ("found related judgments, but the little it could check doesn't answer this question"). Topic words are the question's words of 4 or more letters minus generic legal words, compared on their first five letters (`agent/relevance.py`). It needs no model call. It's a narrow heuristic on purpose: answers that kept a quarter or more of their draft are never second-guessed.

**Measured** by replaying both rules over every saved eval record: 12 runs, every answered question, using the stored verifier checks. The rules depend only on those checks, the kept text and the question, so the replay gives the same decisions a live run would on the same drafts.

| Run | Question | What was kept | Now |
|---|---|---|---|
| recite-v2 | u02 (not in corpus) | the cheating-vs-breach sentence | declined |
| recite-v2 | t16 | headings and labels only | declined |
| baseline-v1, recite-v2 | s11 | "If they can't agree, they must refer it to arbitration." | declined |
| baseline-v1 | k11 | "The Court's ruling [S…" | declined |
| recite-v1 | c05 | the circumstantial-evidence rule, for a question about hostile witnesses | declined |

Every other answered record is unchanged: no answer that addresses its question is lost. For `recite-v2`, out-of-scope / not-in-corpus questions declined go back to **3/3**, and answerable questions answered become 13/17 (76%). The two lost (s11, t16) weren't answers.

**Limit:** the topic-word check can't tell a relevant paraphrase that shares no words with the question from an irrelevant sentence. It only acts after heavy pruning, which is why a short on-topic survivor (c02: "the Pharmacy Council's power to regulate does not include a power to prohibit…") is kept. A live run on all 15 decline questions would add the model's own variation; the replay covers the decisions.

### Answers made only of another court's view (#101)

**Problem:** in the first live question on the Space image (t03, "Can an unmarried woman have an abortion?"), search found only para 5 of *X v. Principal Secretary* (2022 INSC 740), which recounts the High Court's ruling. The draft concluded "No, an unmarried woman cannot have an abortion", which is wrong, and the verifier removed it. It kept the one true sentence: "The High Court in this case ruled that … she did not fall under any sub-clauses of Rule 3B". The Supreme Court reversed that ruling in the same judgment, so shown alone it told the reader the opposite of the law. The #74 rule didn't fire, because the kept sentence shares the question's topic words.

**Fix:** a sentence that only reports a lower court's ruling ("The High Court held …", "The Tribunal rejected …") or a party's argument ("Counsel for the appellant argued …", "The respondents contended …") is context, not an answer (`agent/relevance.py`). If every sentence that survives verification is context, the agent declines: "Themis found a judgment on this, but all it could check against it is what a lower court or a party said, not what the Supreme Court decided". A sentence about the Supreme Court's own view of the lower court ("The court held that the High Court erred …") isn't context. Like #74, it needs no model call.

**Measured** on every distinct answered text in eight saved eval runs (62 answers): the rule declines none of them. The sentences in them that mention a High Court, a tribunal or a party all sit in answers that also state the holding, and none of them is matched as context. So no saved answer is lost. The case it catches, an answer made only of another court's view, came up in the live Space run, not in the saved evals, so it's covered by unit tests with that sentence.

**Also fixed:** the progress message ("N of M citations are supported") and the page's summary counted different checks. The page also counted citations borrowed for an uncited sentence (#65). Both now count only the citations the draft made.

**Limit:** sentences that open with a lead-in ("In Bank of Baroda, the High Court held …") aren't recognised, so an answer made only of those would still be shown. The rule declines only on whole-answer context; an answer that states the overturned view next to an unrelated true sentence still shows both.

### Holes left where a citation was removed (#97)

**Problem:** recording the demo examples, the verified answer to "Is a dying declaration enough to convict without other evidence?" opened with "The Court in and [S2] have referred to the decisions in …". The draft said "The Court in [S1] and [S2] …". The verifier removed [S1] as unsupported and kept the sentence, so the reader got a hole where the citation had been. The saved eval runs have the same thing: "The sources [S1] and provide …", "in cases such as [S1] and is that …", "The court in distinguished [S4] …", and sentences opening with "and further clarify …" or "and [S8] held …".

**Two causes:**
1. **Pruning.** Removing a citation is harmless when it's printed after the claim ("… warrant [S1]."). It isn't when the citation is a word of the sentence: the object of "in", "such as" or "see", or one item in a list joined by "and".
2. **Sentence splitting.** A citation that opens a sentence was always moved to the end of the sentence before, so "… thereto. [S3] and [S4] further clarify …" became "… thereto. [S3]" plus "and [S4] further clarify …". That was right for a citation placed after the full stop. It was wrong when the citation is the next sentence's subject.

**Fix:**
- The splitter leaves an opening citation where it is when a lower-case word follows it ("[S5] reiterates …").
- The pruner treats citations listed together as one unit. If some survive, only the connective is rewritten ("in [S1] and [S2]" becomes "in [S2]"; "[S1], [S2] and [S3]" becomes "[S1] and [S3]").
- If none survive and the citation was a word of the sentence (after "in", "of", "see", "such as", "and" and similar, or opening the sentence), and what follows isn't a name, the sentence is removed whole. The check is recorded as `fragment`, so the trace shows why a supported sentence went. A citation right before a case name ("In [S5] Sathyanath v. Sarojamani, …") can still go without a trace, because the name stays as the object. The claim's own words are never changed.

**Measured** on the 90 distinct saved drafts (eight eval runs plus the gate cases), against `main` with the same NLI models and cached judge replies. 67 drafts have no citation in such a position, so their answers can't change. Of the other 23, 7 answers changed:

| | Answers |
|---|---|
| Hole repaired by rewriting the list or keeping the subject with its sentence | 4 (baseline-v1 s05; qwen2.5:3b s05, two holes; qwen2.5:3b t24; sections-v1 k24, also a gate case) |
| Sentence removed whole because it was unreadable ("The court in distinguished [S4], …") | 1 (sections-v1 t10, also a gate case) |
| Duplicate labels or a space before ")" tidied, same text | 2 (qwen2.5:3b h07, sections-v2 k24) |
| Answers lost or declined | 0 (declined 3 before and after) |

A first version also removed "In SATHYANATH & ANR. v. SAROJAMANI (…), the court reiterated …" (recite-v2 t10), a sentence that reads fine once the label is gone. That is why a name after the citation now counts. After that fix, no readable sentence is removed in the replay.

Four phrases in the replayed answers still look like holes ("a degree or diploma in and practicing pharmacy …"). All four are in the model's draft word for word, so the verifier didn't make them.

**Gate (#25):** on the 18 gate drafts, precision against gold rises from 47.0% to 48.5%, and judgment precision from 83.3% to 86.4%. Key points fall from 22.9% to 20.8% and groundedness from 33.0% to 32.3%. Both moves come from t10: the removed sentence carried a key point, but as shown it was "The court in distinguished, where the appellant contended …", which a reader can't use. The baseline was re-recorded.

**Not covered:** the dying-declaration draft from the demo recording wasn't saved, so it isn't a gate case; its exact form is a unit test. A citation used as a verb's object ("the court followed [S1].") isn't recognised as a word of the sentence, so removing it would still leave "the court followed."; it looks the same as a citation printed after a claim.

### Questions about another country's law (#99)

**Problem:** recording the demo examples, "What is the punishment for shoplifting in California?" was classed as Indian law. It was searched, drafted, and declined 184 s later with "Themis found judgments on this, but couldn't check any sentence of its answer against them". Declining was right, but the wait and the reason were both wrong: the judgments it had found weren't about the question. The classifier is told to choose Indian law when unsure (#65), because a wrong "out of scope" loses an answer, and that stays.

**Fix:**
- **A check before the classifier** (`agent/jurisdiction.py`) needs no model call. It fires when the question puts the law in a named foreign place ("in California", "under UK law", "the US Supreme Court", "English law", "the California Penal Code") and names nothing Indian (India, IPC, CrPC, an Indian state or city, rupees, NRI, …). The agent then declines at once: "This is about another country's law ("in California")".
- **Left to the classifier:** a foreign place mentioned any other way, because Indian judgments discuss foreign law all the time. That covers borrowing ("borrowed from Germany"), comparison ("Does Indian law follow the US rule …"), and something that happened abroad ("a divorce obtained in the US", "a marriage registered in Nepal"), where whether India recognises it is Indian law. "US", "UK", "UAE" and "EU" only count in capitals, so "arrest us" doesn't fire.
- **The "couldn't check" decline** no longer claims the judgments were about the question: "Themis couldn't check any sentence of its answer against the judgments it found … The judgments may not be about this question at all."

**Measured:**
- **No question lost:** run over every question in the project's sets (100 answer-eval questions, 50 retrieval questions and 50 latency queries, some shared between sets), the check fires on exactly two, o01 ("… in the United Kingdom") and o05 ("the US Supreme Court …"). Both are out-of-scope questions about another country.
- **How often the classifier misses:** qwen2.5:3b (temperature 0, local Ollama) was given 8 foreign-law questions 5 times each, plus the California question 10 more times. It chose Indian law once in 50 tries, for California. That's rare, but each miss costs minutes and ends in a misleading answer. With the check, these questions never reach the model, which also saves the classifier call (3 to 14 s on the laptop).

**The answer set isn't changed.** The issue suggested adding the California question to it. Doing that would change the stratified sample with seed 24 that every run above was drawn from: o05, u02 and u08 would be replaced by o02, u01 and u04. The documented runs would then no longer reproduce. The question is a unit test instead, through the whole agent.

**Limit:** the place lists are fixed: about 40 countries and regions, and the 50 US states. A question about a place not on them ("in Ontario") still goes to the classifier, as before.

### Reporter citations the model writes out (#98)

**Problem:** recording the demo examples, the verified answer to the dying-declaration question kept "… referred to the decisions in [Munnu Raja & Anr. v. State of M.P., 1992 SCC 474] and [Paniben v. State of Gujarat, 1992 SCC 474] …". Two cases can't share one report, and Munnu Raja is a 1975 decision. The cited paragraph names both cases, so the case-name check (#67) passed them, but it gives their reports only as footnote numbers ("Paniben (Smt.) v. State of Gujarat16"). The model wrote "1992 SCC 474" itself. The NLI model reads a citation as part of a name and never checks its year or page, so a wrong one reached the reader looking verified.

**Fix:** before NLI, every reporter citation a sentence writes out ("(2014) 3 SCC 273", "1992 SCC 474", "AIR 1953 SC 65", "[1967] 2 SCR 762", "2022 INSC 105", SCC OnLine, SCALE, Cri LJ) must appear in the cited paragraph or in its judgment's title, which carries the judgment's own neutral citation. Citations are read with the extractor that already links references (`references/extract.py`), plus "1992 SCC 474" (an SCC report without its volume), which judgments don't write but models do. Two citations match on report series, year and page; the volume and the SCC sub-series ("(Cri)") don't have to agree. A citation the paragraph doesn't give fails the check like a case the paragraph doesn't name (method `case`, reason "writes a citation the cited paragraph doesn't give (…)"), and the sentence goes unless another of its citations supports it. A citation that is right but sits in a different paragraph from the one the sentence cites also fails; cited together, they pass.

**Measured** on the saved drafts (every eval run with its paragraphs saved, plus the gate cases): 84 distinct drafted sentences write out a reporter citation. Most are the cited judgment's own neutral citation, copied from its title. Counted against every paragraph each draft was given:

| | Reporter citations |
|---|---|
| In drafts, given by no paragraph the draft saw | 6, all in c03 and c02: "(1967) 1 SCC 1643" and "1967 SCC 1643" for Golak Nath, which the paragraph gives as AIR 1967 SC 1643 (baseline-v1, recite-v2, sections-v1); "2022 SCC 96" for 2022 SCC OnLine SC 96 (baseline-v1, recite-v2); "2015 SCC Online Jammu 100" (recite-v2 c02) |
| In final answers before this change, given by no paragraph | 0 |

So in the saved runs, the sentences with a wrong citation were already removed by the other checks, and the demo answer is the only one known to have reached a reader. That draft wasn't saved; its sentence and the real paragraph are a unit test. One right citation is now rejected because it sits in the wrong paragraph: recite-v2 t10 writes "Mohanlal Goenka v. Benoy Kishna Mukherjee (AIR 1953 SC 65)" against [S2], but only [S1] gives it.

**Eval and gate:** the answer eval now reports "Reporter citations written out that no source gives" for the draft and the final answer. Like a fabricated label, any such citation in a final answer fails the gate. On the 18 gate drafts nothing moves: answer rate 68.8%, precision 48.5%, judgment precision 86.4%, key points 20.8%, groundedness 32.3%, and 0 such citations in final answers.

**Not covered:** a citation written without its reporter ("Munnu Raja (1975)") or with a reporter the extractor doesn't know ("1975 Cri LJ" is known; "(1975) 4 SCC (Jour) 1" isn't) isn't checked. Case names keep the #67 check: they must appear in the paragraph or title, fuzzily matched.

### Paragraphs next to the best hits (#77): `neighbours-v1`, `neighbours-v2`

**Problem:** the draft only sees what search and the grader pick, and the paragraph that settles a point is often the one just before or after a hit. In s01 the right judgment was found, but not the paragraph with the holding.

**Change:** after grading, the paragraphs at ±1 in the same judgment as the top 3 new hits (preamble excluded, 37 ms) go through one more grade call. The relevant ones are placed right after the hit they sit next to.

**First version, `neighbours-v1`: worse.** Neighbours were inserted after their parent and the list was then cut at the 8-source limit, so they pushed lower-ranked graded hits out. t16 lost 4 gold paragraphs this way, and t24 and t10 one each. The neighbours themselves found 3 (h03, t16). Gold paragraphs among the sources the draft saw fell from 23/60 to 17/60. (Three short lists, c03, h11 and k07, also lost a gold hit because the first grade call kept fewer hits that time. That's sampling, not the change: the code only adds to that list.)

**Fix, `neighbours-v2`:** neighbours only fill the source slots the graded hits leave free. With no free slot there is no lookup and no extra model call.

Same 20 questions and seed as `recite-v2`, same model and settings, 0 errors:

| | recite-v2 | neighbours-v1 | neighbours-v2 |
|---|---|---|---|
| Gold paragraphs among the sources the draft saw (mean per question) | 59% | 45% | **65%** |
| Same, pooled over all 60 gold paragraphs | 23/60 | 17/60 | 24/60 |
| Answerable questions with a real answer | 13/17 (with #74, replayed) | - | 13/17 |
| Out-of-scope / not-in-corpus questions declined | 3/3 (with #74, replayed) | 2/3 | 2/3, see u08 below |
| Key points covered, final | 14% | 16% | 25% |
| Citation precision vs gold, final (lower bound) | 35% | 21% | 43% |
| Citation precision, same judgment as gold, final | 73% | 81% | 81% |
| Citation recall vs gold, final | 38% | 23% | 38% |
| Drafts re-asked for citations | 11/20 | 8/20 | 6/20 |
| Latency p50 / p95 | 257 s / 509 s | 338 s / 651 s | 215 s / 404 s |
| Model calls / tokens per question | 6.9 / 8,815 | 6.75 / 8,148 | 5.55 / 6,795 |

**What it says:**
1. **The fix removed the harm. The gain is small.** Pooled, the draft saw one more gold paragraph than in `recite-v2` (24 vs 23 of 60), and only one came from a neighbour: in h03, para 39 was offered as the neighbour of para 40, and the draft had seen no gold paragraph before. t03 gained one and t10 lost one through the grader keeping different hits, not through neighbours. The per-question mean moves more (59% → 65%) because h03 has a single gold paragraph.
2. **Final citation quality went up** (precision 35% → 43%, key points 14% → 25%) with recall unchanged. With n = 20 and a sampling model, that's a direction, not a measured effect. The model writes the search queries, and they differed from `recite-v2` in 6 of 17 questions.
3. **Real answers are unchanged at 13/17**, but they aren't the same 13. s01 and k24 are now answered (s01 is the question that motivated #77, though no neighbour was added there). c03, h03, t10 and t16 were declined. In c03 and t16 the draft saw exactly the same gold paragraphs as before, and in h03 one more, so these declines come from drafting and verification, not from this change.
4. **No extra cost.** The extra grade call only runs when there's room, and this run happened to need fewer citation re-asks, so calls, tokens and latency all came out lower.
5. **One not-in-corpus question got a non-answer (u08).** It asks about the Telecommunications Act, 2023. The kept sentence is about the jurisdiction of consumer forums. #74's topic-word check didn't run: it only acts when the verifier removed at least 75% of the draft, and here it removed 2 of 4 sentences. (An earlier version of this note blamed "interpretation"/"interpreted" sharing a stem; the saved checks show the gate was never reached.) Fixed by #79, below.

**Running note:** the three runs span 25 Nov to 2 Dec. `neighbours-v1` was resumed twice, and 8 questions that failed while Ollama was updating were removed and re-asked. Ollama went from the version used for `recite-v2` to 0.40.19 during `neighbours-v1`. The model weights (`qwen2.5:3b`) and all settings are the same.

### Answers from judgments about another statute (#79)

**Problem:** u08 asks how the Supreme Court interpreted the Telecommunications Act, 2023. No judgment in the corpus applies it. The draft cited two paragraphs about consumer forums, the verifier kept the 2 true sentences of 4, and the answer was shown. #74's topic check didn't run, because it only acts when most of the draft was removed.

**Change:** when the question names a statute ("the NDPS Act", "the Bharatiya Nyaya Sanhita, 2023"), at least one judgment the kept answer cites must mention it somewhere. If none does, the agent declines and says which statute it couldn't find. It checks the whole judgment, not the cited paragraph: deep in a judgment the statute is "the Act" or "the 1985 Act". This runs on every answer, whatever share the verifier removed, but only does anything when the question names a statute (`agent/statutes.py`). It needs no model call, just one database query.

Names are matched loosely so a correct answer isn't lost to wording. The name's words must appear in order with up to four words between them ("Domestic Violence Act" matches "Protection of Women from Domestic Violence Act"). An acronym matches its expansion ("NDPS Act" matches "Narcotic Drugs and Psychotropic Substances Act"), and a full name matches its acronym ("Bharatiya Nyaya Sanhita" matches "BNS"). Words are matched whole, so "telecom" in a list of services isn't the Telecommunications Act.

**Measured** with the real code against the dev database, no model calls:

1. **No correct answer is lost.** All 13 answerable questions in the answer set that name a statute pass the check on their own gold judgments (k14's "the 2013 Act" names none).
2. **Replay over the saved runs.** In all 70 answered records across 12 runs, the check declines only u08's non-answers (`neighbours-v1`, `neighbours-v2`). Every answer to an answerable question is kept. u02's `recite-v2` non-answer is kept, rightly for this check: its source says the IPC "was repealed and replaced by the Bharatiya Nyaya Sanhita". #74 declines that one.

**Limit:** it only knows names that end in Act, Code, Sanhita or Adhiniyam and start with a capital: "the Constitution", "the CrPC" or "Section 24(2) of the 2013 Act" name nothing, and the check stays out of the way. A judgment that only mentions the statute in passing still passes.

### One question, three audiences (#37)

`poe audience-demo` asks one question for every audience with the real model. Question h07: *"To convict for poppy straw under the NDPS Act, must the prosecution prove the plant was papaver somniferum L?"* Model qwen2.5:3b on a laptop CPU, 2 Dec 2026.

**First run: three differently written answers, all verified.**

| | general | student | practitioner |
|---|---|---|---|
| Status | answered | answered | answered |
| Citations supported | 2 of 6 | 3 of 8 | 14 of 44 |
| Words | 102 | 140 | 467 |
| Model calls / time | 5 / 161 s | 7 / 550 s | 18 / 552 s |

The general answer opens with "No, the prosecution does not need to prove the plant is papaver somniferum L." and lists one source. The student answer gives the holding and the reasoning from the definition of "opium poppy" in Section 2(xvii). The practitioner answer gives the holding with full pinpoints, but **repeated the same paragraph four times**. Every copy was true, so the verifier kept them all and checked the same citations again each time, which is why it took 18 calls. The student answer also showed "[1] [2] [3] [1]".

**Fix:** `agent/tidy.py` drops, before verification, any sentence whose words (citations aside) repeat an earlier one, and any label repeated within one group of adjacent citations. It only deletes, never rewords.

**Second run, with the fix:** the practitioner answer had no repeats (7 calls, 239 s). But general and student were declined, because no sentence was supported. That didn't come from the fix. Search had already found different paragraphs before any draft was written (the general run read 1,442 more input tokens over the same 5 calls), and the fix only touches the draft. Even at temperature 0, Ollama on a CPU doesn't repeat itself exactly, the same run-to-run variation the answer evals show. The second practitioner answer also starts with a fragment ("'s conditions and exceptions are…"), filed as #81.

**Status of the done-when:** the first run shows the same question getting three differently written answers that all pass the same verification, and `tests/agent/test_audiences.py` proves the evidence rules are identical. Whether a given question is answered for every audience on a given run depends on the small model.

### Section numbers the model makes up (#83): `sections-v1`, `sections-v2`

**Problem:** on the demo page, "Can a drunk and drive case get a bail" found nothing on the first search. The retry prompt asked for "the statute and section involved", and qwen2.5:3b searched for "Section 305 IPC" (abetment of a child's suicide). That pulled in general bail paragraphs, the draft cited them 24 times, and only one citation held up. Across every saved run, 7 questions had a search with a section number the question didn't give, and none of those numbers was right ("Section 220(2)" for Permanent Lok Adalats, "Section 12" for electricity tariffs, "Section 1234" for the Telecommunications Act).

**Change:** `drop_invented_sections` (`agent/statutes.py`) removes from every search any section number the question doesn't contain, and leaves the statute's name: "Section 305 IPC" becomes "IPC", "under Section 12 of the Electricity Act" becomes "under the Electricity Act". The retry prompt no longer asks for a section.

**First version, `sections-v1`: worse.** It also told the first-round prompt not to write section numbers. On the same 20 questions as `neighbours-v2`, no search had an invented section (4 before) and the draft saw 25/60 gold paragraphs (24 before), but only 9 of 17 answerable questions were answered (13 before). Re-running the 6 questions that flipped on unchanged `main` code answered 5 of them, so this wasn't run-to-run noise. The cause: at temperature 0 the first-round queries are nearly fixed for a given prompt (`main`'s matched `neighbours-v2` word for word in 4 of the 6), and the extra sentence changed *every* question's queries, not only those with a section. In t24 it produced "刑法第49条" (Chinese for "Criminal Law Article 49").

**Fix, `sections-v2`:** the first-round prompt is unchanged. The code removes invented numbers after the model writes them, so a question whose queries carry none searches exactly as before. Rerun on the 10 questions that `sections-v1` changed or that had invented sections:

| Same 10 questions | neighbours-v2 | sections-v1 | sections-v2 |
|---|---|---|---|
| Answerable questions answered | 7/9 | 2/9 | **8/9** |
| … with at least one key point | 3 | 1 | **5** |
| Key points covered, final (mean) | 15% | 4% | **22%** |
| Gold paragraphs among the sources the draft saw | 13/45 | 15/45 | 13/45 |
| Searches with a section number the question didn't give | 4 | 0 | **0** |
| Model calls | 57 | 56 | 62 |
| Latency median | 256 s | 323 s | 201 s |

The demo question, asked again with `sections-v2`: the retry still wrote "Section 305 IPC", and the search ran as "Can a person accused of IPC obtain bail in India?". It was still declined after 8 model calls (400 s), because the grader still kept general bail paragraphs and the draft cited them. So this change keeps wrong sections out of search; it doesn't make an out-of-corpus question decline sooner.

u02 (snatching under the BNS, not in the corpus) was declined in all three. Section numbers the question does give are kept (t16's "Section 34", k24's "Section 4").

**What it says:** removing invented sections costs nothing in retrieval, and the narrower change keeps the answers `sections-v1` lost. The gains in key points (h03, s01) come from different drafts, not from search: gold paragraphs seen are the same 13/45. With 9 answerable questions and a model that doesn't repeat itself exactly, treat them as "no harm", not as an improvement.

**Running note:** 5 Dec 2026. Ollama updated itself to 0.40.21 during the first attempt at `sections-v1`. Those 10 error records were deleted and the run restarted from the beginning. `main-recheck` ran in a separate worktree of `main` at 7ccbac0.

### Which local model (#32): `models-qwen25-3b`, `models-qwen3-4b`, `models-qwen3-4b-instruct-final`

**Setup:** the same 10 questions for each model (stratified sample of answer set v1, seed 24: 9 answerable, 1 to decline), hybrid-rerank search, verifier `nli-deberta-v3-xsmall`, Ollama 0.40.21 on a laptop CPU, 6 to 9 Dec 2026. Every model is free and runs locally, so cost is $0 throughout. A hosted model hasn't been measured: the harness supports any OpenAI-compatible API (`THEMIS_LLM_PROVIDER=hosted`), but Themis uses only free services.

| Same 10 questions | qwen2.5:3b | qwen3:4b (thinking) | qwen3:4b-instruct |
|---|---|---|---|
| Answerable questions answered | 6/9 | 1/9 | **8/9** |
| Answerable questions wrongly declined | 3/9 | 7/9 | **1/9** |
| Out-of-scope question declined | yes | yes | yes |
| Key points covered: draft / final | 30% / **30%** | 21% / 8% | **48%** / 15% |
| Citation precision vs gold (lower bound), final | 24% | 100% (one answer) | **44%** |
| Citation precision, same judgment as gold, final | 69% | 100% (one answer) | 71% |
| Citation recall vs gold, final | 38% | 12% | 38% |
| Draft citations the verifier found supported | 27% | 3% | **38%** |
| Drafted sentences removed per answer | 9.0 | 19.1 | **5.7** |
| Citations to sources never given | 0 | 4 | 0 |
| Drafts re-asked for citations | 5 | 4 | **0** |
| Model calls / tokens per question | 6.7 / 8,838 | 4.4 / 6,607 | 5.3 / 6,009 |
| Latency p50 / p95 | **276 s / 554 s** | 249 s / 1,373 s | 340 s / 788 s |
| Model download (Q4_K_M) | **1.9 GB** | 2.5 GB | 2.5 GB |

**qwen3:4b, the thinking model, didn't get a fair test, and the reason is worth knowing.** Ollama's `qwen3:4b` tag is Qwen3-4B-Thinking-2507, which always reasons first. `THEMIS_OLLAMA_THINK=false` can't switch that off; Ollama just stops returning the reasoning separately, so it lands in the answer. Drafts opened with "Okay, the user is asking about…", the verifier removed those sentences (19 per answer), and 7 of 9 answerable questions were declined. Called directly on a one-line question, it put its reasoning in the answer with thinking off (48 s), and gave a clean two-sentence answer with the reasoning in its own field with thinking on (39 s). The fair comparison is `qwen3:4b-instruct` (Qwen3-4B-Instruct-2507), which answers directly: 7 s on the same question.

**Two failures along the way were Themis's, not the model's.**

- *The context window.* Themis never set one, so Ollama used 4,096 tokens. Three qwen3:4b-instruct questions failed with HTTP 400, at 4,546 to 4,765 tokens. `THEMIS_OLLAMA_NUM_CTX` now sets it, default 8192, and k11 and k24 then answered.
- *Uncapped sources.* t24 still failed, at 10,502 tokens. The grader reads 700 characters of each paragraph, but the draft and the re-ask carried all 8 sources in full, and after #51 a paragraph can still run to 10,000 words (the longest in the corpus is 59,838 characters). So no window is safe. Draft sources now have a 20,000-character budget (about 5k tokens). Whole paragraphs go in by rank, the first that doesn't fit is cut to the room left, labels keep their numbers, and the verifier still checks the full paragraph. t24 then answered.

Ollama's log shows every qwen2.5:3b request was under 4,096 tokens, so neither change affects its numbers. qwen3's grader keeps different, longer paragraphs. In `models-qwen3-4b-instruct-final`, 7 questions come from the first run (default window, before both fixes), k11 and k24 from a re-run with the 8192 window, and t24 from a re-run with the budget too.

**What the numbers say.** qwen3:4b-instruct answers more (8/9 against 6/9). It cites better first time (no re-asks, 38% of draft citations supported against 27%). It loses fewer sentences to the verifier, and cites the gold paragraphs more precisely. But its *final* answers cover half the key points of qwen2.5's (15% against 30%), even though its drafts cover more (48%). The verifier removes the sentences that carry them. qwen2.5's key points survive verification intact (30% / 30%). Why this happens isn't measured yet. One possibility: qwen3 paraphrases the holding where qwen2.5 stays close to the paragraph's words, and a small NLI model passes close wording more readily. Each qwen3 call is also slower on a CPU (p50 340 s against 276 s), and the model is larger (2.5 GB against 1.9 GB; loaded with a 4,096-token window, Ollama reported 3.2 GB for it).

**Decision:** qwen2.5:3b stays the default. For a reader, the final answer is what counts, and qwen2.5's carry twice the key points. It is faster and lighter, which matters on the free 2-vCPU Space. qwen3:4b-instruct is a supported alternative (`THEMIS_LLM_MODEL=qwen3:4b-instruct`). Thinking-only models are not supported. Ten questions is a small sample: one question moves "answered" by 11 points. So this settles the default, not which model is better in general.

**Reproduce:** `THEMIS_LLM_MODEL=<model> uv run poe eval-answers run --sample 10 --seed 24 --run-id <id>`, with `THEMIS_OLLAMA_THINK=false`.

### Earlier partial runs (24 Nov 2026)

A 3-question smoke run and a first 20-question run (stopped after 7 when the laptop ran out of memory) found the problems #65 fixed. The model cited one paragraph per group of sentences, so correct drafts were declined (s04) or lost key points (k13), and the 3B scope check sometimes wrongly called answerable questions out of scope. They aren't comparable to the baseline: older code, and too few questions.

**Running on a laptop:** a 20-question run takes about 1.5-2 hours on CPU, and with less than about 2 GB of free memory, model calls time out. Close other heavy apps first, or raise `THEMIS_LLM_TIMEOUT_S`.

## The verifier's NLI model (#68)

**Question:** do the verifier's NLI checks keep claims the source states only to deny, reject or reverse them? And would a larger model help?

`uv run poe nli-compare` scores each model on `evals/nli/probes.jsonl`. That's 30 hand-written (paragraph, claim) pairs:
- 16 false claims, each a proposition the paragraph contains only inside a frame. The frames are negation ("it cannot be laid down that X", "it is not the law that X", "there is no rule that X"), a rejected submission ("the contention that X is misconceived"), an argument the court refused, or a decision reversed on appeal. There are also three plain fakes.
- 14 true claims: the same propositions stated correctly, plus the paraphrases from #59.

A claim passes at entailment ≥ 0.7, as in the verifier.

| Model | Size | Wrong claims passed | … with frame guard | True claims kept | … with frame guard | ms per probe |
|---|---|---|---|---|---|---|
| **nli-deberta-v3-xsmall** (default) | 87 MB | 3/16 | **0/16** | 11/14 | 10/14 | 94 |
| nli-deberta-v3-small | 172 MB | 7/16 | **0/16** | 12/14 | 11/14 | 116 |
| nli-deberta-v3-base | 244 MB | 8/16 | **0/16** | 12/14 | 11/14 | 223 |
| DeBERTa-v3-base-mnli-fever-anli | 244 MB | 6/16 | **0/16** | 12/14 | 11/14 | 233 |

- **Larger models pass more framed claims, not fewer.** Every model passed "a dying declaration cannot form the sole basis of conviction unless corroborated" at 0.99 or more, against Kushal Rao's statement that this is *not* the law. The source contains the proposition word for word, and NLI models match the proposition, not the frame around it.
- **The frame guard** (`themis.verify.frames`) runs after an NLI pass. It reads the paragraph's sentence that best matches the claim. If that sentence frames its content as denied, argued, rejected or reversed, and the claim doesn't carry the frame itself, the claim fails. With it, no model passes a wrong probe claim. It costs one true probe (n07b: "a conviction can rest on a hostile witness's evidence", restating "there is no rule that a conviction cannot rest on …").
- **Held-out check.** The probes were written alongside the guard, so they can't show its cost on unseen text. Against the answer set's key points (true statements written for #23, before the guard existed), 163 of 255 pass NLI against their gold paragraphs. The guard blocks 7 of those (4.3%). Some of the 7 restate a party's submission or a lower court's view, which is arguably right to block. The rest are true points lost because the best-matching sentence carries a frame.
- **Decision:** keep xsmall. With the guard it is as safe as the larger models on these probes, at less than half the latency.

### A holding stated backwards (#100)

**What happened:** recording demo answers (#31), question h07 got a verified answer opening "The holding of the judgment is that to convict for poppy straw under the NDPS Act, the prosecution must prove that the plant is papaver somniferum L [S1]". [S1] is *State of Himachal Pradesh v. Nirmal Kaur*, 2022 INSC 1121, para 91, which holds the opposite: once morphine and meconic acid are found, "no further test would be necessary". This is the worst error Themis can make: a wrong statement of law with a verified citation.

**Cause:** paragraph 91 is two long sentences (about 120 words), so the verifier's two-sentence window was the whole paragraph. xsmall scored the claim 0.96 entailed against it. Read one sentence at a time, xsmall gets it right: the first sentence **contradicts** the claim at 0.94, and three correct paraphrases score 0.93 to 0.98. The frame guard doesn't apply, because nothing in the paragraph is framed.

**Two fixes that didn't work**, measured by replaying all 90 distinct saved drafts (eight eval runs plus the gate cases, 1,261 citation checks) with and without each change, then reading every decision that flipped:
- **Shorter windows** (two sentences share a window only within 60 words): 101 decisions flipped and supported citations fell from 332 to 283. Many of the losses were true: the definition of civil contempt (0.81 to 0.04), "execution is not defined in any statute" (0.98 to 0.02), a near-verbatim quote (0.99 to 0.02). Support that spans two sentences was lost.
- **xsmall rereading the passing window sentence by sentence** and failing a claim any sentence contradicts: 62 citations removed, about half of them true. xsmall's contradiction scores on single sentences are noise. It scored the h11 holding (a regulator can't revise a past period's tariff in a true-up) as contradicted at 0.97 by the very sentence that states it. No threshold separated right from wrong.

**Fix:** a larger model, DeBERTa-v3-base-mnli-fever-anli (235 MB), as a second reading that can only remove. When xsmall passes a multi-sentence window, or scores it in the uncertain band, the larger model reads that window one sentence at a time. If one sentence contradicts the claim at ≥ 0.9 and no sentence supports it at ≥ 0.5, the citation fails with method `contradiction`. The rule was chosen on all 365 such windows from the 90 drafts, scored by the larger model. The candidate rule "the larger model gives the whole window < 0.2" also removed true claims ("execution means signing, sealing and delivering in English law"). The sentence rule fired only on the five backwards poppy-straw claims, one fragment and "No, an unmarried woman cannot have an abortion",; each of those is a correct removal. The attribution "The holding of the judgment is that …" is now stripped before checking, like "The court held that …".

**Results:**
- **Saved drafts:** with the second reading, 3 drafted sentences change across all 90 drafts, all removed, and all three state the h07 holding backwards ("the prosecution must prove/establish that the genus … is papaver somniferum L"). They had passed through joint support across up to 8 citations, so 17 citation decisions flip; supported citations go from 332 to 315. No other decision changed.
- **Probes:** four h07 probes added (`kind: inverted`, 34 in all). Every false probe is removed, and 11 of 16 true probes are kept (the CI floor is 10).
- **Gate:** the 18 saved drafts score exactly as before on every metric.
- **Cost:** 728 s against 567 s to verify the 90 drafts (judge replies cached), about 1.8 s per answer, plus the 235 MB download.
- **Not caught:** "unmarried women in a consensual relationship aren't covered by the rules", the High Court's view the Supreme Court reversed. The larger model doesn't contradict it sentence by sentence; that pattern is #101.

## Load test (#27)

**Question:** how many people can use one Themis server at once, and where does it slow down?

`uv run poe load-test` runs [k6](https://k6.io) from its Docker image against the API on a laptop (8 logical CPUs, 15 GB RAM, Docker Desktop on Windows), with the full 2015-2024 corpus. Each stage keeps N users sending requests back to back for 60 s (30 s for vector), cycling through the 50 queries in `evals/search-latency-queries.txt`. Rate limits were raised for the test. How to run it: [`loadtest/README.md`](../loadtest/README.md).

### `/search`

| Strategy | Users | Requests/s | p50 | p95 | p99 | Errors |
|---|---|---|---|---|---|---|
| hybrid-rerank (default) | 1 | 0.95 | 1.04 s | 1.23 s | 1.33 s | 0 |
| | 2 | 1.6 | 1.26 s | 1.59 s | 1.66 s | 0 |
| | 4 | 3.2 | 1.24 s | 1.58 s | 1.79 s | 0 |
| | 8 | 3.9 | 2.16 s | 2.52 s | 2.70 s | 0 |
| vector | 1 | 29 | 32 ms | 43 ms | 77 ms | 0 |
| | 4 | 35 | 113 ms | 155 ms | 201 ms | 0 |
| | 16 | 30 | 529 ms | 737 ms | 804 ms | 0 |

### `/ask`, without the language model

The preview server's stand-in model (`poe preview-page`) drafts instantly by quoting the top paragraphs, so these numbers are everything except the model: classification and query plumbing, search, grading, the citation verifier (NLI on every cited sentence) and streaming.

| Users | Answers/s | p50 | p95 | p99 | Errors |
|---|---|---|---|---|---|
| 1 | 0.52 | 1.27 s | 3.41 s | 7.17 s | 0 |
| 2 | 0.53 | 2.75 s | 15.8 s | 20.9 s | 0 |
| 4 | 0.57 | 4.44 s | 25.6 s | 30.6 s | 0 |
| 8 | 0.92 | 4.70 s | 39.2 s | 49.8 s | 0 |

### What the numbers say

1. **Search scales to the CPU, then queues.** Hybrid-rerank throughput grows almost linearly to 4 users (3.2 requests/s) and flattens at 8 (3.9/s), where the latency added is waiting time. The reranker's 1.5 s budget keeps p99 under 3 s; under load it caps quality rather than time, since fewer candidates get reranked inside the budget.
2. **Vector search is ~30x cheaper**, about 30 requests/s from one laptop, flat from 1 to 16 users.
3. **Without the model, an answer costs about a second of CPU**, but the verifier and reranker models are shared, so extra users mostly wait: throughput stays near 0.5-0.9 answers/s and the tail grows (p95 39 s at 8 users). Questions whose drafts cite many sentences cost the most.
4. **The model dominates everything.** With qwen2.5:3b on this laptop's CPU an answer takes minutes (p50 283 s in the answer eval), and one Ollama server works on one request at a time. So one laptop serves one person asking at a time; the rest of the pipeline only matters once the model is on a GPU or a hosted API.
5. **No errors** at any level: no timeouts, 5xx or dropped streams.

### Limits

- One machine, no network between client and server: real deployments add network time and would run several API workers.
- The `/ask` stand-in drafts short extracts, so the verifier checks fewer and shorter sentences than with a real model's answers.
