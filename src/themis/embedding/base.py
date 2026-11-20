"""The embedding interface, and how long paragraphs are cut into windows.

An embedding model reads at most a fixed number of tokens (512 for the BGE family) and
silently ignores the rest. About 9% of paragraphs are longer than that, so they're cut
into overlapping windows that each fit. Every window gets its own vector, but a search
hit on any window cites the whole paragraph.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

Vectors = npt.NDArray[np.float32]
Span = tuple[int, int]  # [start, end) character offsets

# Tokens shared by neighbouring windows, so a sentence cut at a window edge is still
# whole in one of them.
WINDOW_OVERLAP = 64


class Embedder(Protocol):
    """A text embedding model. Vectors are L2-normalised, so cosine = dot product."""

    @property
    def name(self) -> str:
        """Stored with every vector, e.g. "BAAI/bge-small-en-v1.5"."""
        ...

    @property
    def dim(self) -> int: ...

    @property
    def max_tokens(self) -> int:
        """Content tokens per input, not counting the model's special tokens."""
        ...

    def token_spans(self, texts: Sequence[str]) -> list[list[Span]]:
        """Character span of every token in each text, with no truncation."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        """One row per text, in input order."""
        ...

    def embed_query(self, text: str) -> Vectors:
        """A single row; models that use a query instruction add it here."""
        ...


@dataclass(frozen=True, slots=True)
class Window:
    index: int  # 0 for the first (or only) window of a paragraph
    char_start: int
    char_end: int
    tokens: int


def plan_windows(
    text_length: int, spans: Sequence[Span], max_tokens: int, overlap: int = WINDOW_OVERLAP
) -> list[Window]:
    """Cut a text into windows of at most ``max_tokens`` tokens.

    A text that fits is one window covering all of it. Otherwise windows advance by
    ``max_tokens - overlap`` tokens, and the last one is aligned to the end of the text so
    it's full-sized instead of a short tail.
    """
    if max_tokens <= overlap:
        msg = f"max_tokens ({max_tokens}) must be larger than overlap ({overlap})"
        raise ValueError(msg)
    if len(spans) <= max_tokens:
        return [Window(0, 0, text_length, len(spans))]
    step = max_tokens - overlap
    starts = [*range(0, len(spans) - max_tokens, step), len(spans) - max_tokens]
    return [
        Window(i, spans[first][0], spans[first + max_tokens - 1][1], max_tokens)
        for i, first in enumerate(starts)
    ]
