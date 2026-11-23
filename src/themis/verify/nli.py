"""Natural-language inference: does a paragraph entail a sentence? (ADR-0004)

The model reads (premise = cited paragraph, hypothesis = drafted sentence) and gives
probabilities for entailment, neutral and contradiction. It runs locally with ONNX
Runtime (already installed with fastembed), so verification never depends on an API.

Paragraphs longer than the model's window are read in overlapping word windows and the
best entailment score counts: support anywhere in the paragraph is support.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

DEFAULT_MODEL = "Xenova/nli-deberta-v3-xsmall"
WINDOW_WORDS = 300  # premise words per window; with the sentence this fits 512 tokens
WINDOW_OVERLAP = 60


@dataclass(frozen=True, slots=True)
class Entailment:
    entailment: float
    neutral: float
    contradiction: float


class NLIModel(Protocol):
    @property
    def name(self) -> str: ...

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[Entailment]:
        """(premise, hypothesis) pairs -> probabilities, in order."""
        ...


def windows(text: str, size: int = WINDOW_WORDS, overlap: int = WINDOW_OVERLAP) -> list[str]:
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)]
    step = size - overlap
    return [" ".join(words[i : i + size]) for i in range(0, len(words) - overlap, step)]


def best_entailment(model: NLIModel, premise: str, hypothesis: str) -> Entailment:
    """Score the hypothesis against every window of the premise; keep the most entailing."""
    scores = model.score([(window, hypothesis) for window in windows(premise)])
    return max(scores, key=lambda s: s.entailment)


class OnnxNLI:
    """A Hugging Face NLI cross-encoder exported to ONNX, e.g. Xenova/nli-deberta-v3-xsmall."""

    def __init__(self, model: str, cache_dir: Path, max_tokens: int = 512) -> None:
        # Imported here: ONNX Runtime is heavy, and only verification needs it.
        import onnxruntime as ort
        from huggingface_hub import snapshot_download
        from tokenizers import Tokenizer

        self._name = model
        root = Path(
            snapshot_download(
                model,
                cache_dir=str(cache_dir),
                allow_patterns=["config.json", "tokenizer.json", "onnx/model_quantized.onnx"],
            )
        )
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        labels = {int(k): v.lower() for k, v in config["id2label"].items()}
        self._index = {label: i for i, label in labels.items()}
        self._tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=max_tokens)
        self._session = ort.InferenceSession(
            str(root / "onnx" / "model_quantized.onnx"), providers=["CPUExecutionProvider"]
        )
        self._inputs = {i.name for i in self._session.get_inputs()}

    @property
    def name(self) -> str:
        return self._name

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[Entailment]:
        results = []
        for premise, hypothesis in pairs:  # one at a time: no padding, lengths vary a lot
            encoding = self._tokenizer.encode(premise, hypothesis)
            feed = {
                "input_ids": np.array([encoding.ids], dtype=np.int64),
                "attention_mask": np.array([encoding.attention_mask], dtype=np.int64),
                "token_type_ids": np.array([encoding.type_ids], dtype=np.int64),
            }
            (logits,) = self._session.run(
                None, {k: v for k, v in feed.items() if k in self._inputs}
            )
            row = logits[0] - np.max(logits[0])
            probs = np.exp(row) / np.exp(row).sum()
            results.append(
                Entailment(
                    entailment=float(probs[self._index["entailment"]]),
                    neutral=float(probs[self._index["neutral"]]),
                    contradiction=float(probs[self._index["contradiction"]]),
                )
            )
        return results
