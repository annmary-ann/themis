"""Draw one trace from Jaeger as an SVG waterfall, for the README (#26).

    python scripts/trace_svg.py --out docs/img/ask-trace.svg            # latest POST /ask
    python scripts/trace_svg.py --trace-id 4bf92f3577b34da6 --out x.svg  # a given trace

Reads Jaeger's HTTP API (the UI's own, default http://localhost:16686), so the picture is
drawn from the recorded spans, not mocked up. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any

ROW = 22
LABEL_W = 330
BAR_W = 560
PAD = 16
COLOURS = {  # by the span's layer, so the eye finds the model calls and the verifier
    "llm": "#d97706",
    "verify": "#059669",
    "search": "#2563eb",
    "db": "#64748b",
    "agent": "#7c3aed",
    "http": "#0f172a",
}


@dataclass
class Span:
    span_id: str
    parent: str | None
    name: str
    start: int  # microseconds
    duration: int
    depth: int = 0


def _get(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=30) as response:  # noqa: S310 (local Jaeger)
        return json.load(response)


def latest_trace(jaeger: str, service: str, operation: str) -> dict[str, Any]:
    query = urllib.parse.urlencode({"service": service, "operation": operation, "limit": 20})
    traces = _get(f"{jaeger}/api/traces?{query}")["data"]
    if not traces:
        raise SystemExit(f"no {operation!r} traces for service {service!r} in {jaeger}")
    return max(traces, key=lambda t: min(s["startTime"] for s in t["spans"]))


def spans_of(trace: dict[str, Any]) -> list[Span]:
    spans = {}
    for s in trace["spans"]:
        parents = [r["spanID"] for r in s.get("references", []) if r["refType"] == "CHILD_OF"]
        spans[s["spanID"]] = Span(
            s["spanID"], parents[0] if parents else None, s["operationName"],
            s["startTime"], s["duration"],
        )  # fmt: skip
    children: dict[str | None, list[Span]] = {}
    for span in spans.values():
        parent = span.parent if span.parent in spans else None
        children.setdefault(parent, []).append(span)
    ordered: list[Span] = []

    def walk(parent: str | None, depth: int) -> None:
        # Consecutive SQL statements under one parent become one row, so the picture shows
        # the steps rather than dozens of SELECTs.
        run: list[Span] = []

        def flush() -> None:
            if run:
                first, last = run[0], max(run, key=lambda s: s.start + s.duration)
                name = run[0].name if len(run) == 1 else f"db: {len(run)} SQL statements"
                ordered.append(
                    Span(first.span_id, parent, name, first.start,
                         last.start + last.duration - first.start, depth)
                )  # fmt: skip
                run.clear()

        for child in sorted(children.get(parent, []), key=lambda s: s.start):
            if child.name.startswith("db ") and child.span_id not in children:
                run.append(child)
                continue
            flush()
            child.depth = depth
            ordered.append(child)
            walk(child.span_id, depth + 1)
        flush()

    walk(None, 0)
    return ordered


def colour(name: str) -> str:
    lowered = name.lower()
    for key, layer in (
        ("llm", "llm"), ("verify", "verify"), ("nli", "verify"), ("search", "search"),
        ("retriev", "search"), ("rerank", "search"), ("select", "db"), ("insert", "db"),
        ("sql", "db"), ("agent", "agent"), ("node", "agent"),
    ):  # fmt: skip
        if key in lowered:
            return COLOURS[layer]
    return COLOURS["http"]


def seconds(us: int) -> str:
    return f"{us / 1e6:.1f} s" if us >= 100_000 else f"{us / 1000:.0f} ms"


def render(spans: list[Span], title: str, max_rows: int) -> str:
    shown = spans[:max_rows]
    t0 = min(s.start for s in spans)
    total = max(s.start + s.duration for s in spans) - t0
    width = PAD * 2 + LABEL_W + BAR_W
    height = PAD * 2 + 30 + ROW * len(shown) + (ROW if len(spans) > max_rows else 0)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="ui-monospace, Menlo, Consolas, monospace" '
        'font-size="12">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{PAD}" y="{PAD + 12}" font-size="14" font-weight="bold" fill="#0f172a">'
        f"{escape(title)}  ({seconds(total)}, {len(spans)} spans)</text>",
    ]
    for i, span in enumerate(shown):
        y = PAD + 30 + i * ROW
        name = span.name if len(span.name) < 40 else span.name[:38] + "…"
        x = PAD + LABEL_W + BAR_W * (span.start - t0) / total
        w = max(1.5, BAR_W * span.duration / total)
        out.append(
            f'<text x="{PAD + span.depth * 12}" y="{y + 14}" fill="#334155">{escape(name)}</text>'
        )
        out.append(
            f'<rect x="{x:.1f}" y="{y + 4}" width="{w:.1f}" height="{ROW - 8}" rx="2" '
            f'fill="{colour(span.name)}"><title>{escape(span.name)}: '
            f"{seconds(span.duration)}</title></rect>"
        )
        label_x = x + w + 4 if x + w + 70 < width else x - 4
        anchor = "start" if x + w + 70 < width else "end"
        out.append(
            f'<text x="{label_x:.1f}" y="{y + 14}" fill="#64748b" text-anchor="{anchor}">'
            f"{seconds(span.duration)}</text>"
        )
    if len(spans) > max_rows:
        y = PAD + 30 + len(shown) * ROW
        out.append(
            f'<text x="{PAD}" y="{y + 14}" fill="#64748b">… {len(spans) - max_rows} more spans '
            "in Jaeger</text>"
        )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--jaeger", default="http://localhost:16686")
    parser.add_argument("--service", default="themis-api")
    parser.add_argument("--operation", default="POST /ask")
    parser.add_argument("--trace-id")
    parser.add_argument("--max-rows", type=int, default=45)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.trace_id:
        trace = _get(f"{args.jaeger}/api/traces/{args.trace_id}")["data"][0]
    else:
        trace = latest_trace(args.jaeger, args.service, args.operation)
    spans = spans_of(trace)
    title = f"Jaeger trace {trace['traceID'][:16]}: {spans[0].name}"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(spans, title, args.max_rows), encoding="utf-8")
    print(f"{args.out}: {len(spans)} spans", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
