"""Natural-language inference: does a paragraph entail a sentence? (ADR-0004)

The model reads (premise = cited paragraph, hypothesis = drafted sentence) and gives
probabilities for entailment, neutral and contradiction. It runs locally with ONNX
Runtime (already installed with fastembed), so verification never depends on an API.

The paragraph is read two sentences at a time, sliding by one, and the best entailment
counts: support anywhere in the paragraph is support. The small model is reliable on a
short premise but misses even verbatim sentences inside a long one (#59), so windows are
sentences, not hundreds of words. A sentence longer than ``MAX_WORDS`` is cut into
overlapping pieces. A very long paragraph is read in at most ``MAX_WINDOWS`` windows,
those sharing the most words with the sentence being checked.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from themis.verify.sentences import split_sentences

DEFAULT_MODEL = "Xenova/nli-deberta-v3-xsmall"
WINDOW_SENTENCES = 2
MAX_WORDS = 120  # per sentence piece, so a window stays well inside 512 tokens
PIECE_OVERLAP = 20
MAX_WINDOWS = 40  # per citation: ~2 s on CPU at worst
# Second reading (#100): one sentence of the window contradicts the claim at least this
# much, and none supports it as much as SUPPORTED_AT.
CONTRADICTS_AT = 0.9
SUPPORTED_AT = 0.5
_NUMBER_ONLY = re.compile(r"\(?\d+[.)]")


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


def units(text: str, max_words: int = MAX_WORDS) -> list[str]:
    """The paragraph's sentences, long ones cut into overlapping pieces."""
    pieces: list[str] = []
    sentences = split_sentences(" ".join(text.split()))
    # A paragraph's own number ("12.") splits off as a "sentence": join it to the next.
    for i in range(len(sentences) - 1, 0, -1):
        if _NUMBER_ONLY.fullmatch(sentences[i - 1]):
            sentences[i - 1 : i + 1] = [f"{sentences[i - 1]} {sentences[i]}"]
    for sentence in sentences:
        words = sentence.split()
        if len(words) <= max_words:
            pieces.append(sentence)
            continue
        step = max_words - PIECE_OVERLAP
        pieces += [
            " ".join(words[i : i + max_words]) for i in range(0, len(words) - PIECE_OVERLAP, step)
        ]
    return pieces


def windows(text: str, size: int = WINDOW_SENTENCES, max_words: int = MAX_WORDS) -> list[str]:
    parts = units(text, max_words)
    if len(parts) <= size:
        return [" ".join(parts)] if parts else [text]
    return [" ".join(parts[i : i + size]) for i in range(len(parts) - size + 1)]


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def closest(candidates: list[str], hypothesis: str, limit: int) -> list[str]:
    """The ``limit`` windows sharing the most words with the hypothesis, in order."""
    if len(candidates) <= limit:
        return candidates
    wanted = _words(hypothesis)
    ranked = sorted(range(len(candidates)), key=lambda i: -len(wanted & _words(candidates[i])))
    return [candidates[i] for i in sorted(ranked[:limit])]


def contradicting_sentence(
    model: NLIModel,
    window: str,
    hypothesis: str,
    at: float = CONTRADICTS_AT,
    supported_at: float = SUPPORTED_AT,
) -> tuple[str, Entailment] | None:
    """A sentence of a multi-sentence window that, read alone, contradicts the hypothesis,
    when no sentence of it, read alone, supports the hypothesis.

    Two long sentences read together can lead the small model to entail the opposite of
    what they hold: "the prosecution must prove the plant is papaver somniferum" scored
    0.96 against a paragraph holding that no such test is needed (#100). Reading every
    window a sentence at a time lost support that spans two sentences, and the small
    model's contradiction scores on single sentences are noise (0.97 against the very
    sentence that states a claim). So a larger model rereads only the window that
    passed, sentence by sentence, and can only take the pass away."""
    parts = units(window)
    if len(parts) < 2:
        return None
    scores = model.score([(part, hypothesis) for part in parts])
    worst = max(range(len(parts)), key=lambda i: scores[i].contradiction)
    if scores[worst].contradiction < at or max(s.entailment for s in scores) >= supported_at:
        return None
    return parts[worst], scores[worst]


def best_entailment(
    model: NLIModel, premise: str, hypothesis: str, max_windows: int = MAX_WINDOWS
) -> Entailment:
    """Score the hypothesis against the premise's windows; keep the most entailing."""
    return best_window(model, premise, hypothesis, max_windows)[0]


def best_window(
    model: NLIModel, premise: str, hypothesis: str, max_windows: int = MAX_WINDOWS
) -> tuple[Entailment, str]:
    """The most entailing window and its score, so later checks can read what it says."""
    chosen = closest(windows(premise), hypothesis, max_windows)
    scores = model.score([(window, hypothesis) for window in chosen])
    best = max(range(len(chosen)), key=lambda i: scores[i].entailment)
    return scores[best], chosen[best]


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
