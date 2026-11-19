# Data licence and attribution

Themis's code is licensed under [Apache-2.0](LICENSE). The data it works with is not part of this repository and is licensed separately.

## Indian Supreme Court Judgments

Themis ingests the **Indian Supreme Court Judgments** dataset from the Registry of Open Data on AWS:

- **Publisher:** [Dattam Labs](https://dattam.in) (project page: https://dattam.in/projects/supreme-court-judgments)
- **Collection code:** https://github.com/vanga/indian-supreme-court-judgments
- **Licence:** [Creative Commons Attribution 4.0 International (CC-BY-4.0)](https://creativecommons.org/licenses/by/4.0/)
- **Source:** https://registry.opendata.aws/indian-supreme-court-judgments
- **Original source of the judgments:** the Supreme Court of India, through the eCourts services

Citation, in the form the registry asks for:

> Indian Supreme Court Judgments was accessed on 19 November 2026 from https://registry.opendata.aws/indian-supreme-court-judgments.

## What this repository contains

- **No judgments, PDFs or extracted text.** The pipeline downloads them from the source on each run, into git-ignored folders.
- **Evaluation files** (`evals/`) contain questions written for Themis, and short quotations of judgment paragraphs used as gold answers, each with its source citation.
- Judgments are public court records. Section 52(1)(q)(iv) of the Indian Copyright Act, 1957 provides that reproducing or publishing a judgment of a court is not an infringement of copyright.

## Not legal advice

Themis is a research tool. Its answers are not legal advice and must not be relied on as such. Always read the cited judgment itself, and consult a qualified advocate for advice on a specific matter.
