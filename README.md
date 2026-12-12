# Themis

[![CI](https://github.com/annmary-ann/themis/actions/workflows/ci.yml/badge.svg)](https://github.com/annmary-ann/themis/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Data: CC-BY-4.0](https://img.shields.io/badge/data-CC--BY--4.0-lightgrey)](DATA_LICENSE.md)

**A legal research agent over Indian Supreme Court judgments that never shows a citation it can't back up.**

Ask a legal question in plain words. Themis searches ten years of Supreme Court judgments (2015-2024), drafts an answer in which every sentence cites a numbered paragraph, then checks each sentence against the paragraph it cites. Sentences the paragraph doesn't support are removed before you see anything. If nothing supported is left, Themis says it couldn't find an answer instead of guessing. Every citation opens the paragraph it points to.

It runs entirely on your own laptop, with a free local model, and costs nothing to use.

**Write-up:** [Themis: a legal research agent that won't fabricate citations](https://annmaryvinod.vercel.app/blog/themis-legal-research-agent-that-wont-fabricate-citations): how the verifier works, what broke along the way, and how it's measured.

![Themis answering an advocate's question about electricity tariffs: the steps appear, the verified answer cites paragraph 55 of BSES Rajdhani v. DERC, and the cited paragraph opens beside it](docs/img/demo.gif)

*A real run with the local 3B model, recorded by a script ([how](docs/development.md#recording-the-demo-gif)). The 2 min 12 s wait for the answer is sped up; nothing else is edited.*

## Why not just ask ChatGPT?

A general chatbot writes fluent answers about Indian law, and for a first orientation that's often fine. The trouble starts when you rely on its citations. Language models invent case names, attach real cases to holdings they never made, and cite paragraph numbers that don't exist, all with the same confidence as their correct answers. Courts have already sanctioned lawyers for filing briefs that cited judgments a chatbot made up. Checking every citation by hand defeats the point of the tool.

Themis is built the other way round:

| | General chatbot | Themis |
|---|---|---|
| Where answers come from | Whatever the model remembers | Only paragraphs retrieved from the judgments, given to the model with labels |
| Citations | Case names, sometimes invented | A specific numbered paragraph you can open and read |
| Unsupported claims | Shown like any other | Checked sentence by sentence and removed before you see the answer |
| When it doesn't know | Usually answers anyway | Declines and says what it searched |
| Your question | Sent to a company's servers | Stays on your machine (local model), unless you choose a hosted one |
| Cost | Subscription or API fees | Free: open-source models on your own laptop |

Themis isn't a replacement for a bigger model's knowledge: with the small local model it answers fewer questions, more slowly. What it adds is the guarantee, and that guarantee works with any model. The verifier sits between the model and the reader, so pointing Themis at a stronger model (a bigger local one, or any OpenAI-compatible API) gives better answers under the same checks.

## Try it

You need [Docker](https://docs.docker.com/get-docker/) and [Ollama](https://ollama.com/download), about 8 GB of free RAM and 10 GB of free disk. No account and no API key.

```bash
ollama pull qwen2.5:3b                     # the default local model (1.9 GB)
git clone https://github.com/annmary-ann/themis && cd themis
docker compose --profile demo up           # first run: downloads a 330 MB corpus snapshot and loads it (~5 min)
```

Open http://localhost:8000, pick who the answer is for (general public, law student or practitioner) and ask, for example:

- *Can an undertrial prisoner be released on bail after serving half the maximum sentence?*
- *To convict for poppy straw under the NDPS Act, must the prosecution prove the plant was papaver somniferum L?*
- *When can a High Court quash a criminal case because the parties have settled?*

With the 3B model on a laptop CPU an answer takes 1 to 5 minutes; the page shows each step as it works. Traces of every request are at http://localhost:16686.

- The snapshot holds the 2015-2024 judgments (7,858 judgments split into 263,910 paragraphs, with statute and case references) and vector embeddings for 2022. It loads only into an empty database, so later runs start in seconds.
- **Linux:** Ollama listens on 127.0.0.1 by default, which containers can't reach. Start it with `OLLAMA_HOST=0.0.0.0 ollama serve`.
- **Another model:** pull it, then `THEMIS_LLM_MODEL=qwen3:4b docker compose --profile demo up`. Any OpenAI-compatible server works too ([docs/development.md](docs/development.md#language-model)).
- Stop with `Ctrl+C`. `docker compose --profile demo down -v` removes everything, including the database.

## How it works

```mermaid
flowchart LR
    Q([Question + audience]) --> C[Classify:<br/>in scope?]
    C --> R[Rewrite into<br/>search queries]
    R --> S[Hybrid search<br/>full-text + vector<br/>+ cross-encoder rerank]
    S --> G{Enough relevant<br/>paragraphs?}
    G -- "no: retry once" --> R
    G -- yes --> D[Draft: every sentence<br/>cites a paragraph]
    D --> V[Verify each sentence<br/>against its paragraphs]
    V --> A([Answer with<br/>clickable citations])
    V -- "nothing supported" --> X([Decline, saying<br/>what was searched])
    G -- "no, after retry" --> X
```

1. **Corpus.** Judgments come from the public [Indian Supreme Court Judgments](https://registry.opendata.aws/indian-supreme-court-judgments/) dataset on AWS Open Data. An offline pipeline extracts their text, splits it into the judgments' own numbered paragraphs (handling quoted paragraphs, separate opinions and OCR damage), extracts statute and case references, and embeds paragraphs with a local model. Everything lives in Postgres with pgvector.
2. **Search.** Full-text and vector search run side by side, are merged by reciprocal rank fusion, and a local cross-encoder rereads the top 20 within a 1.5 s budget.
3. **Agent.** A LangGraph pipeline classifies the question (one that names another country's law is declined without a model call), writes search queries, grades what comes back (retrying once with new queries), and drafts an answer in the chosen audience's style. The sources are labelled S1, S2, …, and the model may cite only those.
4. **Citation verifier.** Every sentence is checked against the paragraphs it cites: citations to sources the model wasn't given are dropped; a local NLI model scores entailment; a frame guard catches claims the paragraph mentions only to reject; a larger NLI model rereads passing passages sentence by sentence and removes claims one of them contradicts; exact quotes, case names, reporter citations ("1992 SCC 474") and statute names are checked; the language model judges only the uncertain middle. Unsupported sentences are removed whole. This step is the same for every audience and every model.
5. **API and page.** FastAPI streams each step's progress, then the verified answer. The draft itself is never streamed, so nothing unchecked reaches the reader. A small plain-HTML page with a strict Content-Security-Policy is served by the API.
6. **Observability.** OpenTelemetry traces every request, agent step, search, model call, citation check and SQL statement, exported to Jaeger. Here is one real question, answered by qwen2.5:3b on a laptop:

![Jaeger trace of one /ask request](docs/img/ask-trace.svg)

The full design is in [docs/architecture.md](docs/architecture.md).

## Results

All numbers are measured on a laptop CPU and reproducible with one command each; [docs/results.md](docs/results.md) has the method, every run and the caveats.

**Retrieval** (50 questions over the 2022 judgments, 1,115 graded paragraphs):

| Strategy | Recall@10 | Recall@20 | MRR | nDCG@10 | p50 |
|---|---|---|---|---|---|
| vector | 0.586 | 0.765 | 0.953 | 0.710 | 27 ms |
| **hybrid-rerank** (default) | **0.607** | **0.809** | **0.970** | **0.761** | 1.36 s |

**Answers** (20-question stratified sample of the 100-question answer set, qwen2.5:3b):

| | First baseline | Now |
|---|---|---|
| Answerable questions given a real answer | 47% (8/17) | 76% (13/17) |
| Out-of-scope and not-in-corpus questions declined | 3/3 | 3/3 (with #79, replayed) |
| Unsupported sentences shown to the reader | **0** | **0** |
| Citations to sources the model wasn't given | 81 (all removed) | 0 |
| Latency median | 283 s | 215 s |

**The verifier**, on 34 hand-written probes and every saved draft: all 7 kinds of planted fake citation are caught, and the NLI model with its frame guard and second reading passes 0 of 18 wrong-but-plausible claims, including a holding stated backwards that the small model alone passed at 0.96. A CI job replays saved drafts through the current verifier and fails the build if quality drops.

**Load** (one laptop): search serves about 3.9 requests/s at p95 2.5 s with 8 users (hybrid-rerank) or ~30 requests/s (vector). Without the model, an answer costs about a second; with the local 3B model, the model's minutes per answer dominate.

## Design decisions

Each one is an ADR in [docs/adr](docs/adr/), with the alternatives and why they lost:

[Postgres + pgvector](docs/adr/0001-postgres-pgvector.md) ·
[hybrid retrieval](docs/adr/0002-hybrid-retrieval.md) ·
[one interface for hosted and local models](docs/adr/0003-llm-provider-interface.md) ·
[the citation verification gate](docs/adr/0004-citation-verification-gate.md) ·
[audience-tailored answers, same checks](docs/adr/0005-audience-tailored-answers.md) ·
[PDF text extraction](docs/adr/0006-pdf-text-extraction.md) ·
[paragraph splitting](docs/adr/0007-paragraph-splitting.md) ·
[paragraph embeddings](docs/adr/0008-paragraph-embeddings.md) ·
[reference extraction](docs/adr/0009-reference-extraction.md) ·
[full-text search](docs/adr/0010-full-text-search.md) ·
[vector and hybrid search](docs/adr/0011-vector-and-hybrid-search.md) ·
[cross-encoder reranking](docs/adr/0012-cross-encoder-reranking.md) ·
[separate opinions](docs/adr/0013-separate-opinions.md) ·
[stream progress, never drafts](docs/adr/0014-stream-progress-not-drafts.md)

## Limitations

- **Small model, slow answers.** The default local model is small enough for any laptop, so answers take minutes and cover fewer key points than a large model's would. The verifier keeps them honest, not complete.
- **The verifier checks support, not completeness.** A kept sentence is backed by its paragraph; an answer can still leave out a relevant judgment that search didn't find.
- **Supreme Court only, English only, 2015-2024.** Vector embeddings cover 2022 so far; other years are found by full-text search.
- **The eval sets are drafted by Claude and not yet reviewed by a lawyer** (every label says `reviewed: false`). Read the numbers as a careful first pass.
- **Not legal advice.** Themis is a research tool. Read the paragraphs it cites before relying on them.

## Roadmap

- Embed the remaining years (about 15 hours of CPU), so vector search covers the whole decade.
- Compare more models in the answer eval, including free hosted ones.
- A free hosted demo.
- High Court judgments.

## Development

Setup, the local stack, building the corpus from scratch, the CLI, the API, evals and tracing: [docs/development.md](docs/development.md). Contributions: [CONTRIBUTING.md](CONTRIBUTING.md).

## Data, license and credits

- **Code:** [Apache-2.0](LICENSE).
- **Data:** the Indian Supreme Court Judgments dataset by Dattam Labs on AWS Open Data, under CC-BY-4.0 ([DATA_LICENSE.md](DATA_LICENSE.md)).
- **Models:** all open-weight and run locally: [qwen2.5:3b](https://ollama.com/library/qwen2.5) via Ollama, [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) for embeddings, [ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) for reranking, [nli-deberta-v3-xsmall](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall) for citation checks and [DeBERTa-v3-base-mnli-fever-anli](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli) for the second reading.
- **History and credit:** Themis grew out of our 2024 final-year project, a simpler legal research prototype built together by [Annmary Vinod](https://github.com/annmary-ann), [Sivanie Nejukumar](https://github.com/sivanienejukumar) and [Richa Teresa Mohan](https://github.com/RichaTeresa). The idea and that first version were joint work. We now each work independently. This repository is Annmary's: a ground-up rebuild whose pipeline, verifier and evaluation were written from scratch in 2026.
