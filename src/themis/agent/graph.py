"""The agent graph (#18, #19): classify, rewrite, retrieve, grade, draft, verify.

    classify -> rewrite -> retrieve -> grade -> draft -> verify -> finish
                   ^                     |                 |
                   +---- retry once -----+--> decline <----+

Each step is a plain function of the state, so it's unit-tested on its own; LangGraph
wires them together. Retrieval is retried once with rewritten queries when grading
keeps fewer than ``min_relevant`` paragraphs, and the agent declines if nothing
relevant was found after the retry. Every draft then goes through the citation
verifier (ADR-0004); if no supported sentence is left, the agent declines too. A draft
that leaves a substantial paragraph uncited is asked for once more, with citations,
before verification (#72).
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, cast

from langgraph.graph import END, START, StateGraph
from opentelemetry.context import Context
from opentelemetry.trace import set_span_in_context

from themis import tracing
from themis.agent import present, prompts
from themis.agent.anchors import label_by_anchor
from themis.agent.jurisdiction import foreign_jurisdiction
from themis.agent.relevance import off_topic, only_context
from themis.agent.state import (
    AgentResult,
    AgentState,
    Audience,
    Citation,
    JudgmentTexts,
    Neighbours,
    Passage,
    Search,
)
from themis.agent.statutes import drop_invented_sections, missing_statute, named_statutes
from themis.agent.tidy import tidy
from themis.llm.base import Params, structured
from themis.llm.wrappers import Recording
from themis.retrieval.base import SearchFilters
from themis.verify.verifier import Verified, Verifier, normalise_citations

_CITE = re.compile(r"\[S(\d+)\]")
_CORPUS = "It only has Supreme Court of India judgments from 2015 to 2024."
_TRY = "Naming the statute or section, or asking about one narrower point, may help."
log = logging.getLogger("themis.verify")


@dataclass(frozen=True, slots=True)
class AgentConfig:
    per_query: int = 8  # hits per search query
    max_candidates: int = 12  # paragraphs the grader reads
    max_sources: int = 8  # relevant paragraphs the draft sees
    min_relevant: int = 2  # fewer than this on the first try triggers one retry
    max_attempts: int = 2  # first try + one rewrite
    # The paragraphs either side of this many of the best new hits are offered to the
    # grader too (#77): the paragraph that settles a point often sits next to the one
    # search found.
    neighbours_of: int = 3


class Agent:
    def __init__(
        self,
        llm: Recording,
        search: Search,
        verifier: Verifier,
        config: AgentConfig | None = None,
        neighbours: Neighbours | None = None,
        judgment_texts: JudgmentTexts | None = None,
    ) -> None:
        # The verifier is required: no setting, audience or provider switches it off.
        self.llm = llm
        self.search = search
        self.verifier = verifier
        self.config = config or AgentConfig()
        self.neighbours = neighbours
        self.judgment_texts = judgment_texts
        self._trace_context: Context | None = None  # the current run's span, for its steps
        self.graph = self._build()

    # ---------- nodes ----------

    def classify(self, state: AgentState) -> AgentState:
        if named := foreign_jurisdiction(state["question"]):  # #99: no model call needed
            reason = f"asks about another country's law ('{named}')"
            return {"in_scope": False, "scope_reason": reason, "foreign": named,
                    "attempt": 0, "tried": []}  # fmt: skip
        reply, _ = structured(
            self.llm.for_purpose("classify"), prompts.classify(state["question"]),
            prompts.Classification,
        )  # fmt: skip
        return {
            "in_scope": reply.in_scope,
            "scope_reason": reply.reason,
            "filters": SearchFilters(year_from=reply.year_from, year_to=reply.year_to),
            "attempt": 0,
            "tried": [],
        }

    def rewrite(self, state: AgentState) -> AgentState:
        tried = state.get("tried", [])
        found = len(state.get("relevant", []))
        reply, _ = structured(
            self.llm.for_purpose("rewrite"), prompts.rewrite(state["question"], tried, found),
            prompts.Queries,
        )  # fmt: skip
        question = state["question"]
        queries = list(dict.fromkeys(drop_invented_sections(q, question) for q in reply.queries))
        queries = [q for q in queries if q and q not in tried]
        if not queries and not tried:
            queries = [question]
        return {"queries": queries, "attempt": state.get("attempt", 0) + 1}

    def retrieve(self, state: AgentState) -> AgentState:
        """Search each query and interleave the lists, so every query gets a fair share."""
        filters = state.get("filters", SearchFilters())
        lists = [self.search(q, filters, self.config.per_query) for q in state["queries"]]
        seen = {p.paragraph_id for p in state.get("relevant", [])}
        merged: list[Passage] = []
        for rank in range(self.config.per_query):
            for hits in lists:
                if rank < len(hits) and hits[rank].paragraph_id not in seen:
                    seen.add(hits[rank].paragraph_id)
                    merged.append(hits[rank])
        return {
            "candidates": merged[: self.config.max_candidates],
            "tried": [*state.get("tried", []), *state["queries"]],
        }

    def grade(self, state: AgentState) -> AgentState:
        candidates = state.get("candidates", [])
        kept = list(state.get("relevant", []))
        if candidates:
            new = self._grade(state["question"], candidates)
            room = self.config.max_sources - len(kept) - len(new)
            kept += self._with_neighbours(state["question"], new, [*kept, *candidates], room)
        return {"relevant": kept[: self.config.max_sources]}

    def _grade(self, question: str, passages: Sequence[Passage]) -> list[Passage]:
        reply, _ = structured(
            self.llm.for_purpose("grade"), prompts.grade(question, passages), prompts.Grades
        )
        chosen = {label.strip().upper() for label in reply.relevant}
        return [p for i, p in enumerate(passages, start=1) if f"S{i}" in chosen]

    def _with_neighbours(
        self, question: str, kept: list[Passage], seen: Sequence[Passage], room: int
    ) -> list[Passage]:
        """``kept`` with the relevant neighbours of its best hits placed right after them
        (#77). The neighbours go through the grader like any candidate, so only the ones it
        judges relevant are added. They only fill ``room``, the source slots the graded hits
        leave free: a neighbour never pushes a graded hit out of the draft's sources.
        Measured in ``neighbours-v1``, letting them crowd out lower-ranked hits lost more
        gold paragraphs than the neighbours found."""
        parents = kept[: self.config.neighbours_of]
        if self.neighbours is None or not parents or room <= 0:
            return kept
        ids = {p.paragraph_id for p in seen}
        offered: dict[int, list[Passage]] = {}
        found = self.neighbours([p.paragraph_id for p in parents])
        for parent in parents:
            for n in found.get(parent.paragraph_id, ()):
                if n.paragraph_id not in ids:
                    ids.add(n.paragraph_id)
                    offered.setdefault(parent.paragraph_id, []).append(n)
        extra = [n for ns in offered.values() for n in ns]
        if not extra:
            return kept
        relevant = {p.paragraph_id for p in self._grade(question, extra)}
        merged: list[Passage] = []
        for p in kept:
            merged.append(p)
            for n in offered.get(p.paragraph_id, []):
                if n.paragraph_id in relevant and room > 0:
                    merged.append(n)
                    room -= 1
        return merged

    def draft(self, state: AgentState) -> AgentState:
        sources = state["relevant"]
        audience = state.get("audience", "general")
        params = Params(max_tokens=prompts.STYLES[audience].max_tokens)
        raw = (
            self.llm.for_purpose("draft")
            .complete(prompts.draft(state["question"], audience, sources), params)
            .text
        )
        text = tidy(label_by_anchor(raw, sources))  # "[A v. B, … para 4]" -> "[S2]", no repeats
        missing = uncited_blocks(text, len(sources))
        if not missing:
            return {"draft": text}
        # Small models often write a whole answer without a single citation, and the
        # verifier then (rightly) keeps nothing (#72). Ask once more; keep whichever
        # version leaves fewer substantial blocks uncited.
        again = tidy(
            label_by_anchor(
                self.llm.for_purpose("recite")
                .complete(prompts.recite(state["question"], audience, sources, text), params)
                .text,
                sources,
            )
        )
        n = len(sources)
        better = len(uncited_blocks(again, n)) < len(missing) and _cites(again, n)
        return {"draft": again if better else text, "first_draft": raw}

    def verify(self, state: AgentState) -> AgentState:
        sources = state["relevant"]
        audience = state.get("audience", "general")
        started = time.perf_counter()
        verified = self.verifier.verify(state["draft"], sources, self.llm.for_purpose("verify"))
        _log(verified, (time.perf_counter() - started) * 1000)
        if verified.empty:
            return {"checks": verified.checks}
        if off_topic(state["question"], verified.text, verified.kept, len(verified.removed)):
            return {"checks": verified.checks, "off_topic": True}
        if only_context(verified.text):
            return {"checks": verified.checks, "context_only": True}
        text, citations, _ = _resolve_citations(verified.text, sources)
        if self.judgment_texts is not None and named_statutes(state["question"]):
            cited = sorted({c.paragraph_id for c in citations})
            statute = missing_statute(state["question"], self.judgment_texts(cited))
            if statute:
                return {"checks": verified.checks, "missing_statute": statute}
        note = _note(verified)
        result = AgentResult(
            "answered", text, citations, state.get("tried", []), note, verified.checks,
            display=present.render(text, citations, audience),
        )  # fmt: skip
        return {"checks": verified.checks, "result": result}

    def decline(self, state: AgentState) -> AgentState:
        tried = state.get("tried", [])
        if state.get("foreign"):
            text = f'This is about another country\'s law ("{state["foreign"]}"). {prompts.SCOPE}'
            reason = state.get("scope_reason", "")
        elif not state.get("in_scope", True):
            text = f"This is outside what Themis can answer. {prompts.SCOPE}"
            reason = state.get("scope_reason", "")
        # One plain sentence first; the searches it tried go in result.queries, which the
        # page shows folded away, not in the text (#84).
        elif state.get("off_topic"):
            text = (
                f"Themis couldn't find a judgment that answers this. {_CORPUS} The "
                "judgments it found are about related points, and what it could check "
                f"against them doesn't answer your question, so it won't answer. {_TRY}"
            )
            reason = "what the sources support doesn't answer the question"
        elif state.get("context_only"):
            text = (
                "Themis found a judgment on this, but all it could check against it is "
                "what a lower court or a party said, not what the Supreme Court decided, "
                f"and the Court may have reversed it. So it won't answer. {_TRY}"
            )
            reason = "only a lower court's ruling or a party's argument was supported"
        elif statute := state.get("missing_statute"):
            text = (
                f"Themis couldn't find a judgment on the {statute}. {_CORPUS} The "
                "judgments it found don't mention it, so it won't answer from them."
            )
            reason = f"no cited judgment mentions the {statute}"
        elif "draft" in state:
            text = (
                "Themis couldn't check any sentence of its answer against the judgments "
                "it found, so it won't answer rather than risk a wrong citation. The "
                f"judgments may not be about this question at all. {_TRY}"
            )
            reason = "no sentence of the draft was supported by its cited paragraphs"
        else:
            text = (
                f"Themis couldn't find a judgment that answers this, so it won't guess. "
                f"{_CORPUS} {_TRY}"
            )
            reason = "no relevant paragraphs after retrying the search"
        checks = state.get("checks", [])
        return {"result": AgentResult("declined", text, [], tried, reason, checks)}

    # ---------- edges ----------

    @staticmethod
    def _after_classify(state: AgentState) -> str:
        return "rewrite" if state["in_scope"] else "decline"

    def _after_grade(self, state: AgentState) -> str:
        relevant = len(state.get("relevant", []))
        if relevant >= self.config.min_relevant:
            return "draft"
        if state["attempt"] < self.config.max_attempts:
            return "rewrite"
        return "draft" if relevant else "decline"

    @staticmethod
    def _after_verify(state: AgentState) -> str:
        return END if "result" in state else "decline"

    def _build(self) -> Any:
        graph = StateGraph(AgentState)
        for name in ("classify", "rewrite", "retrieve", "grade", "draft", "verify", "decline"):
            graph.add_node(name, self._traced(name))
        graph.add_edge(START, "classify")
        graph.add_conditional_edges("classify", self._after_classify, ["rewrite", "decline"])
        graph.add_edge("rewrite", "retrieve")
        graph.add_edge("retrieve", "grade")
        graph.add_conditional_edges("grade", self._after_grade, ["draft", "rewrite", "decline"])
        graph.add_edge("draft", "verify")
        graph.add_conditional_edges("verify", self._after_verify, [END, "decline"])
        graph.add_edge("decline", END)
        return graph.compile()

    def _traced(self, name: str) -> Any:  # a LangGraph node function
        """The step, as a child span of this run's agent span (#26). The parent is passed
        explicitly: LangGraph and the API's thread pool may run steps on other threads."""
        step: Callable[[AgentState], AgentState] = getattr(self, name)

        def run(state: AgentState) -> AgentState:
            with tracing.span(f"agent.{name}", context=self._trace_context) as span:
                update = step(state)
                tracing.annotate(span, _step_attributes(update))
                return update

        return run

    # ---------- entry point ----------

    def ask(self, question: str, audience: Audience = "general") -> AgentResult:
        result = None
        for _step, update in self.steps(question, audience):
            result = update.get("result", result)
        if result is None:  # every path through the graph ends with a result
            raise RuntimeError("the agent graph finished without a result")
        return result

    def steps(
        self, question: str, audience: Audience = "general"
    ) -> Iterator[tuple[str, AgentState]]:
        """Run the graph, yielding (step name, what it changed) as each step finishes.
        The last update carries the result. Used by the API to stream progress (#20)."""
        start: AgentState = {"question": question, "audience": audience}
        # Not made current: a generator resumed on other threads can't detach it cleanly.
        attributes = {"themis.audience": audience, "themis.question_chars": len(question)}
        run = tracing.tracer.start_span("agent.ask", attributes=attributes)
        self._trace_context = set_span_in_context(run)
        try:
            for chunk in self.graph.stream(start, stream_mode="updates"):
                for step, update in chunk.items():
                    changed = cast("AgentState", update or {})  # a no-op step sends None
                    if "result" in changed:
                        result = changed["result"]
                        outcome = {"themis.status": result.status,
                                   "themis.citations": len(result.citations)}  # fmt: skip
                        tracing.annotate(run, outcome)
                    yield str(step), changed
        except Exception as exc:
            tracing.fail(run, exc)
            raise
        finally:
            run.end()

    def mermaid(self) -> str:
        diagram: str = self.graph.get_graph().draw_mermaid()
        return diagram


def _note(verified: Verified) -> str:
    parts = []
    if verified.removed:
        parts.append(f"removed {len(verified.removed)} unsupported sentence(s)")
    if verified.citations_removed:
        parts.append(f"removed {verified.citations_removed} unsupported citation(s)")
    return "; ".join(parts)


def _log(verified: Verified, elapsed_ms: float) -> None:
    """One event per answer for evals and traces, and one per decision at DEBUG."""
    checks = verified.checks
    log.info(
        "verified",
        extra={
            "kept": verified.kept,
            "removed": len(verified.removed),
            "citations_checked": sum(1 for c in checks if c.cites),
            "citations_removed": verified.citations_removed,
            "fabricated": sum(1 for c in checks if c.method == "existence"),
            "judge_calls": sum(1 for c in checks if c.method == "judge"),
            "verify_ms": round(elapsed_ms, 1),
        },
    )
    for c in checks:
        log.debug(
            "check",
            extra={"label": c.label, "paragraph_id": c.paragraph_id, "method": c.method,
                   "supported": c.supported, "entailment": c.entailment, "reason": c.reason,
                   "sentence": c.sentence},
        )  # fmt: skip


# A line this long states something; shorter ones are headings, "Key points:" and the like.
MIN_BLOCK_WORDS = 12


def _labels(text: str, sources: int) -> set[int]:
    """Valid source numbers cited in the text, whatever citation form the model used."""
    return {
        n for n in (int(m) for m in _CITE.findall(normalise_citations(text))) if 1 <= n <= sources
    }


def _cites(text: str, sources: int) -> bool:
    return bool(_labels(text, sources))


def uncited_blocks(text: str, sources: int) -> list[str]:
    """Substantial lines (paragraphs or list items) with no valid citation (#72). The
    verifier would remove every sentence in them, so a draft with these is re-asked."""
    return [
        line
        for line in (raw.strip() for raw in text.splitlines())
        if len(line.split()) >= MIN_BLOCK_WORDS and not _labels(line, sources)
    ]


def _resolve_citations(text: str, sources: list[Passage]) -> tuple[str, list[Citation], int]:
    """Map [S3] markers to paragraphs. The verifier has already removed markers for
    sources the draft wasn't given; this drops any left, as a second line of defence."""
    citations: dict[int, Citation] = {}
    dropped = 0

    def keep(match: re.Match[str]) -> str:
        nonlocal dropped
        number = int(match.group(1))
        if 1 <= number <= len(sources):
            passage = sources[number - 1]
            citations.setdefault(
                number, Citation(f"S{number}", passage.paragraph_id, passage.anchor)
            )
            return match.group(0)
        dropped += 1
        return ""

    cleaned = _CITE.sub(keep, text)
    cleaned = re.sub(r" +([.,;:])", r"\1", re.sub(r"  +", " ", cleaned)).strip()
    return cleaned, [citations[n] for n in sorted(citations)], dropped


def _step_attributes(update: AgentState) -> dict[str, Any]:
    """Counts a trace should show for a step; never the question or answer text."""
    checks = update.get("checks", [])
    cited = [c for c in checks if c.cites]
    result = update.get("result")
    return {
        "themis.in_scope": update.get("in_scope"),
        "themis.queries": len(update["queries"]) if "queries" in update else None,
        "themis.candidates": len(update["candidates"]) if "candidates" in update else None,
        "themis.relevant": len(update["relevant"]) if "relevant" in update else None,
        "themis.draft_chars": len(update["draft"]) if "draft" in update else None,
        "themis.citations_checked": len(cited) if checks else None,
        "themis.citations_supported": sum(1 for c in cited if c.supported) if checks else None,
        "themis.citations_fabricated": (
            sum(1 for c in cited if c.method == "existence") if checks else None
        ),
        "themis.judge_calls": sum(1 for c in checks if c.method == "judge") if checks else None,
        "themis.status": result.status if result else None,
    }
