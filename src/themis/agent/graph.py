"""The agent graph (#18): classify, rewrite, retrieve, grade, draft, or decline.

    classify -> rewrite -> retrieve -> grade -> draft -> finish
                   ^                     |
                   +---- retry once -----+--> decline

Each step is a plain function of the state, so it's unit-tested on its own; LangGraph
wires them together. Retrieval is retried once with rewritten queries when grading
keeps fewer than ``min_relevant`` paragraphs, and the agent declines only if nothing
relevant was found after the retry. Citation verification (#19) slots in between
draft and finish.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from langgraph.graph import END, START, StateGraph

from themis.agent import prompts
from themis.agent.state import AgentResult, AgentState, Audience, Citation, Passage, Search
from themis.llm.base import Params, structured
from themis.llm.wrappers import Recording
from themis.retrieval.base import SearchFilters

_CITE = re.compile(r"\[S(\d+)\]")


@dataclass(frozen=True, slots=True)
class AgentConfig:
    per_query: int = 8  # hits per search query
    max_candidates: int = 12  # paragraphs the grader reads
    max_sources: int = 8  # relevant paragraphs the draft sees
    min_relevant: int = 2  # fewer than this on the first try triggers one retry
    max_attempts: int = 2  # first try + one rewrite
    draft_tokens: int = 900


class Agent:
    def __init__(self, llm: Recording, search: Search, config: AgentConfig | None = None) -> None:
        self.llm = llm
        self.search = search
        self.config = config or AgentConfig()
        self.graph = self._build()

    # ---------- nodes ----------

    def classify(self, state: AgentState) -> AgentState:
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
        queries = [q.strip() for q in reply.queries if q.strip() and q.strip() not in tried]
        if not queries and not tried:
            queries = [state["question"]]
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
            reply, _ = structured(
                self.llm.for_purpose("grade"), prompts.grade(state["question"], candidates),
                prompts.Grades,
            )  # fmt: skip
            chosen = {label.strip().upper() for label in reply.relevant}
            kept += [p for i, p in enumerate(candidates, start=1) if f"S{i}" in chosen]
        return {"relevant": kept[: self.config.max_sources]}

    def draft(self, state: AgentState) -> AgentState:
        sources = state["relevant"]
        completion = self.llm.for_purpose("draft").complete(
            prompts.draft(state["question"], state.get("audience", "general"), sources),
            Params(max_tokens=self.config.draft_tokens),
        )
        text, citations, dropped = _resolve_citations(completion.text, sources)
        note = f"removed {dropped} citation(s) to sources that weren't provided" if dropped else ""
        result = AgentResult("answered", text, citations, state.get("tried", []), note)
        return {"result": result}

    def decline(self, state: AgentState) -> AgentState:
        if not state.get("in_scope", True):
            text = f"This is outside what Themis can answer. {prompts.SCOPE}"
            reason = state.get("scope_reason", "")
        else:
            tried = state.get("tried", [])
            text = (
                "The judgments don't settle this question, so Themis won't guess. "
                f"It searched for: {'; '.join(tried)}, and found no paragraph that answers it."
            )
            reason = "no relevant paragraphs after retrying the search"
        return {"result": AgentResult("declined", text, [], state.get("tried", []), reason)}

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

    def _build(self) -> Any:
        graph = StateGraph(AgentState)
        for name in ("classify", "rewrite", "retrieve", "grade", "draft", "decline"):
            graph.add_node(name, getattr(self, name))
        graph.add_edge(START, "classify")
        graph.add_conditional_edges("classify", self._after_classify, ["rewrite", "decline"])
        graph.add_edge("rewrite", "retrieve")
        graph.add_edge("retrieve", "grade")
        graph.add_conditional_edges("grade", self._after_grade, ["draft", "rewrite", "decline"])
        graph.add_edge("draft", END)
        graph.add_edge("decline", END)
        return graph.compile()

    # ---------- entry point ----------

    def ask(self, question: str, audience: Audience = "general") -> AgentResult:
        state = self.graph.invoke({"question": question, "audience": audience})
        result: AgentResult = state["result"]
        return result

    def mermaid(self) -> str:
        diagram: str = self.graph.get_graph().draw_mermaid()
        return diagram


def _resolve_citations(text: str, sources: list[Passage]) -> tuple[str, list[Citation], int]:
    """Map [S3] markers to paragraphs; markers for sources the draft wasn't given are
    removed (the first, deterministic half of ADR-0004's existence check)."""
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
