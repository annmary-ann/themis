# Contributing

## Workflow

1. Every change starts from an issue. Plan and progress live on the [Themis project board](https://github.com/users/annmary-ann/projects/6).
2. Create a branch from `main` named after the issue: `feat/<issue>-<short-slug>`, for example `feat/7-ingest-metadata`. Use `fix/` for bugs and `docs/` for documentation only.
3. Open a pull request that says `Closes #<issue>` and fill in the template.
4. CI must pass. Pull requests are squash-merged, and the branch is deleted after merge.

## Commit messages

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
feat(ingest): load judgment metadata from S3
fix(retrieval): apply year filter to vector search
docs: add ADR-002 on hybrid search
test(agent): cover the citation verifier with planted fake citations
chore(ci): cache uv dependencies
```

Scopes match the code packages: `ingest`, `retrieval`, `agent`, `api`, `evals`, plus `ci`, `infra` and `docs`.

## Code standards

- Python 3.12, type hints everywhere, `mypy --strict` on `src/`.
- `ruff` for linting and formatting.
- New behaviour comes with tests. Bugs get a test that fails before the fix.
- No secrets in the repo. Configuration comes from environment variables, documented in `.env.example`.

## Data

The corpus is the Indian Supreme Court judgments dataset on AWS Open Data, licensed CC-BY-4.0. Raw data and generated reports are never committed; the pipeline rebuilds them.
