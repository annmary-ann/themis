"""Command-line entry point: ``themis``."""

import argparse
import sys
from collections.abc import Sequence

from themis import __version__
from themis.config import get_settings
from themis.ingest.pipeline import STAGES


def parse_years(spec: str) -> list[int]:
    """Parse "2022", "2015-2024" or "2015,2017,2020-2022" into a sorted list of years."""
    years: set[int] = set()
    for part in (p.strip() for p in spec.split(",")):
        if not part:
            continue
        start_text, sep, end_text = part.partition("-")
        try:
            start = int(start_text)
            end = int(end_text) if sep else start
        except ValueError:
            msg = f"invalid year or range: {part!r}"
            raise argparse.ArgumentTypeError(msg) from None
        if start > end:
            msg = f"range starts after it ends: {part!r}"
            raise argparse.ArgumentTypeError(msg)
        years.update(range(start, end + 1))
    if not years:
        msg = "no years given"
        raise argparse.ArgumentTypeError(msg)
    return sorted(years)


STAGE_HELP = {
    "metadata": "Load judgment metadata into Postgres",
    "text": "Download PDF archives and extract judgment text (needs metadata)",
    "paragraphs": "Split extracted text into citable paragraphs (needs text)",
    "references": "Extract statute and case references (needs paragraphs)",
    "embeddings": "Embed paragraphs with the local model (needs paragraphs)",
}
# Kept in step with themis.retrieval.strategies.STRATEGIES (a test checks); not imported
# so that `themis --version` loads no database code.
SEARCH_STRATEGIES = ("fulltext", "vector", "hybrid", "hybrid-rerank")
YEARS_HELP = 'Years to process, e.g. "2022" or "2015-2024" (default: the configured corpus)'


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="themis",
        description="Legal research agent over Indian Supreme Court judgments.",
    )
    parser.add_argument("--version", action="version", version=f"themis {__version__}")
    commands = parser.add_subparsers(dest="command")

    ask = commands.add_parser(
        "ask",
        help="Answer a legal question from the judgments, with citations (the agent, #18)",
        description="Uses THEMIS_LLM_PROVIDER (local Ollama by default). Every model call "
        "is logged to the llm_calls table.",
    )
    ask.add_argument("question")
    ask.add_argument(
        "--audience", choices=["general", "student", "practitioner"], default="general"
    )
    ask.add_argument("--strategy", choices=SEARCH_STRATEGIES, default="hybrid-rerank")

    ingest = commands.add_parser(
        "ingest",
        help="Build the corpus: every stage in order, or one stage",
        description="With no stage, run every stage in order: " + " -> ".join(STAGES) + ".",
    )
    # dest differs from the stages' own --years, which would otherwise overwrite it.
    ingest.add_argument("--years", dest="pipeline_years", type=parse_years, help=YEARS_HELP)
    ingest.add_argument(
        "--skip",
        action="append",
        choices=STAGES,
        default=[],
        metavar="STAGE",
        help="Leave a stage out (repeatable), e.g. --skip embeddings",
    )
    stages = ingest.add_subparsers(dest="stage", metavar="STAGE")
    for name in STAGES:
        stage = stages.add_parser(name, help=STAGE_HELP[name])
        stage.add_argument("--years", type=parse_years, default=None, help=YEARS_HELP)

    search = commands.add_parser("search", help="Search paragraphs")
    search.add_argument("query", help='Words, and "quoted phrases" that must appear as written')
    search.add_argument("--years", type=parse_years, help="Only judgments from these years")
    search.add_argument(
        "--judge", action="append", default=[], help="A judge on the bench (repeatable)"
    )
    search.add_argument("--statute", help='Statute id, e.g. "crpc" or "arms-act-1959"')
    search.add_argument("--section", help='Provision of that statute, e.g. "438" or "13(1)(d)"')
    search.add_argument(
        "--include-inferred",
        action="store_true",
        help="Also count references whose statute was inferred (less precise, ADR-0009)",
    )
    search.add_argument(
        "--strategy",
        choices=SEARCH_STRATEGIES,
        default="hybrid-rerank",
        help="hybrid-rerank (default, chosen by the retrieval eval in #16: hybrid reordered "
        "by a cross-encoder), vector (nearly as good and ~40x faster), hybrid (both, fused "
        "by rank) or fulltext. Vector search only finds embedded years.",
    )
    search.add_argument("--limit", type=int, default=10)

    serve = commands.add_parser(
        "serve",
        help="Run the API (#20); OpenAPI docs at /docs",
        description="Search strategy for /ask and the /search default: THEMIS_SEARCH_STRATEGY.",
    )
    serve.add_argument("--host", default="127.0.0.1", help="0.0.0.0 inside a container")
    serve.add_argument("--port", type=int, default=8000)
    return parser


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from themis.logs import configure_logging

    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    uvicorn.run(
        "themis.api.app:create_default",
        factory=True,
        host=args.host,
        port=args.port,
        log_config=None,  # keep Themis's logging setup
    )
    return 0


def _search(args: argparse.Namespace) -> int:
    import time

    from sqlalchemy import select

    from themis.db import make_engine
    from themis.ingest.paragraphs import Paragraph, citation_anchor
    from themis.references.filters import StatuteFilter
    from themis.retrieval.base import SearchFilters
    from themis.retrieval.strategies import build_retriever
    from themis.storage.tables import judgments, paragraphs

    if args.section and not args.statute:
        print("--section needs --statute", file=sys.stderr)
        return 2
    statute = (
        StatuteFilter(args.statute, args.section, args.include_inferred) if args.statute else None
    )
    filters = SearchFilters(
        year_from=min(args.years) if args.years else None,
        year_to=max(args.years) if args.years else None,
        judges=tuple(args.judge),
        statute=statute,
    )
    settings = get_settings()
    retriever = build_retriever(args.strategy, settings)
    with make_engine(settings).connect() as conn:
        started = time.perf_counter()
        hits = retriever.search(conn, args.query, filters, args.limit)
        elapsed = (time.perf_counter() - started) * 1000
        for rank, hit in enumerate(hits, start=1):
            row = conn.execute(
                select(
                    paragraphs, judgments.c.title, judgments.c.neutral_citation, judgments.c.year
                )
                .join(judgments, judgments.c.id == paragraphs.c.judgment_id)
                .where(paragraphs.c.id == hit.paragraph_id)
            ).one()
            paragraph = Paragraph(
                row.ordinal, row.kind, row.number, row.label, row.text,
                row.page_start, row.page_end, row.char_start, row.char_end,
                row.opinion, row.opinion_label,
            )  # fmt: skip
            anchor = citation_anchor(row.title, paragraph, row.neutral_citation)
            snippet = " ".join(row.text.split())[:220]
            how = " ".join(
                f"{key}={hit.details[key]}"
                for key in ("base_rank", "ranks", "reranked")
                if key in hit.details
            )
            print(f"{rank:>2}. {hit.score:.3f} {anchor} {how}".rstrip())
            print(f"    {snippet}")
    print(f"{len(hits)} hits in {elapsed:.1f} ms", file=sys.stderr)
    return 0


def _ask(args: argparse.Namespace) -> int:
    # Imported here: langgraph is heavy, and other commands don't need it.
    from themis.agent.graph import Agent
    from themis.agent.search import DatabaseSearch
    from themis.db import make_engine
    from themis.llm.factory import build_llm
    from themis.llm.usage import DatabaseRecorder
    from themis.llm.wrappers import Fanout, MemoryRecorder
    from themis.retrieval.strategies import build_retriever
    from themis.verify.verifier import build_verifier

    settings = get_settings()
    engine = make_engine(settings)
    totals = MemoryRecorder()
    search = DatabaseSearch(engine, build_retriever(args.strategy, settings))
    agent = Agent(
        build_llm(settings, Fanout(totals, DatabaseRecorder(engine))),
        search,
        build_verifier(settings),
        neighbours=search.neighbours,
        judgment_texts=search.judgment_texts,
    )
    from themis import tracing

    provider = tracing.configure("themis-cli")
    result = agent.ask(args.question, args.audience)
    if provider:
        provider.shutdown()  # send the trace before exiting
    print(result.display)  # laid out for the audience, sources included
    tokens_in, tokens_out = totals.tokens
    print(
        f"{result.status}; {len(totals.calls)} model calls, {tokens_in}+{tokens_out} tokens, "
        f"${totals.cost_usd:.4f}; searched: {'; '.join(result.queries) or '-'}",
        file=sys.stderr,
    )
    if result.reason:
        print(f"note: {result.reason}", file=sys.stderr)
    return 0


def _ingest(stage_names: list[str], years: list[int] | None) -> int:
    # Imported here so `themis --version` doesn't need the database driver.
    from themis.ingest.pipeline import build_stages, run_pipeline, write_report
    from themis.logs import configure_logging

    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    chosen = years or list(settings.corpus_years)
    report = run_pipeline(build_stages(settings, stage_names), chosen)
    single = stage_names[0] if len(stage_names) == 1 else ""
    path = write_report(report, settings.reports_dir, suffix=single)
    print(report.to_markdown())
    print(f"Report written to {path}", file=sys.stderr)
    return 0 if report.succeeded else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "search":
        return _search(args)
    if args.command == "ask":
        return _ask(args)
    if args.command == "serve":
        return _serve(args)
    if args.command == "ingest":
        if args.stage:
            return _ingest([args.stage], args.years or args.pipeline_years)
        return _ingest([s for s in STAGES if s not in args.skip], args.pipeline_years)
    parser.print_help(sys.stdout)
    return 0
