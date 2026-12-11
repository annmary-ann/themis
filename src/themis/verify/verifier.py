"""The citation verifier (#19, ADR-0004): no unsupported citation reaches the user.

For every sentence of a draft and every source it cites:

1. **Existence.** The cited label must be one of the sources the draft was given.
   Anything else is a fabricated citation and is removed.
2. **Support.** A sentence that repeats whole sentences of the cited paragraph word for
   word is supported (``quote``, #59). Otherwise a local NLI model scores whether the
   cited paragraph entails the
   sentence. At or above ``pass_at`` it is supported; below ``fail_below`` it isn't;
   only the uncertain band in between goes to the LLM judge.
3. **Joint support.** A sentence citing several sources for different parts of it
   ("arrest needs no warrant [S1] but reasons must be recorded [S2]") may be
   entailed by no single source. If none supports it alone, the cited paragraphs are
   checked together, with the same thresholds and judge.
4. **Pruning.** Unsupported citations are removed from their sentence. A sentence left
   with no supporting citation is removed whole, never rewritten, so verification
   can't add unchecked words. So is one whose removed citation was a word of it ("The
   Court in [S1] held ..."), which would otherwise be left with a hole (#97).

A sentence with no citation at all is a claim nobody can check, and is removed too,
unless it only says what the sources don't settle (the draft prompt asks for that).
Every decision is returned as a ``Check`` so evals can measure the verifier itself.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from pydantic import BaseModel, Field

from themis import tracing
from themis.agent.state import Passage
from themis.config import Settings
from themis.llm.base import LLMProvider, Message, structured
from themis.verify.cases import case_problem
from themis.verify.checks import Check
from themis.verify.frames import framed_problem
from themis.verify.nli import NLIModel, best_window, contradicting_sentence
from themis.verify.sentences import normalise, split_sentences

CITE = re.compile(r"\[S(\d+)\]")
# Words of a claim: a bare label ("S1") or markup ("####") is not one (#74).
_WORD = re.compile(r"\b(?!S\d+\b)[^\W\d_][\w'-]*")
MIN_CLAIM_WORDS = 3
_BULLET = re.compile(r"^(\s*(?:[-*•]|\d{1,2}[.)])\s+)")
_LIMITS = re.compile(
    r"\b(sources?|judgments?|paragraphs?)\b.*\b(do not|don't|does not|doesn't|not|no)\b"
    r".*\b(settle|address|answer|say|discuss|cover|decide)",
    re.IGNORECASE,
)
JUDGE_SYSTEM = (
    "Decide whether the paragraphs support the sentence: they state it or clearly imply "
    "it. A sentence that adds facts, conditions or conclusions the paragraphs don't "
    "contain is not supported. Reply in JSON."
)


@dataclass(slots=True)
class Verified:
    text: str  # the pruned answer, citation markers kept for supported sources only
    kept: int  # cited sentences that survived
    removed: list[str] = field(default_factory=list)  # sentences removed whole
    checks: list[Check] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return self.kept == 0

    @property
    def citations_removed(self) -> int:
        return sum(1 for c in self.checks if c.cites and not c.supported)


class Judgement(BaseModel):
    supported: bool = Field(description="The paragraphs state or clearly imply the sentence")
    reason: str = Field(description="One sentence")


def _tidy(text: str) -> str:
    return re.sub(r"\s+([.,;:])", r"\1", re.sub(r"  +", " ", text)).strip()


def _claim(sentence: str) -> str:
    """The sentence as the NLI model and judge read it: without citation markers."""
    return _tidy(CITE.sub("", sentence))


# Citations listed together: "[S1] [S2]", "[S1], [S2] and [S3]", "[S1] or [S2]".
_GROUP = re.compile(r"\[S\d+\](?:(?:\s*,\s*|\s+)(?:(?:and|or|&)\s+)?\[S\d+\])*")
_JOINED_BY = re.compile(r"\s(and|or|&)\s")
# Words that make the citation after them part of the sentence: "the Court in [S1]",
# "such as [S1]", "(see [S1])", "Hanumant and [S2] held".
_GOVERNS = re.compile(
    r"(?i)\b(?:in|of|by|from|see|as|under|per|following|with|to|at|on|cf|and|or|both|"
    r"between)\W*$"
)


def _keep_only(sentence: str, supported: set[str]) -> str | None:
    """The sentence with its unsupported citations removed, or None when one of them was
    a word of the sentence (#97).

    A citation printed after a claim ("... warrant [S1].") can go without a trace. One
    the sentence's grammar needs can't: removing [S1] from "The Court in [S1] and [S2]
    have referred to ..." left "The Court in and [S2] ...". In a list, only the
    connective is rewritten ("in [S2]"); a citation that is the whole object or subject
    ("In [S1], ...", "[S5] reiterates ...") makes the sentence unreadable without it,
    so it is removed whole, as an unsupported sentence is. The claim is never reworded."""
    broken = False

    def group(match: re.Match[str]) -> str:
        nonlocal broken
        listed = match.group(0)
        labels = list(dict.fromkeys(f"S{n}" for n in CITE.findall(listed)))
        kept = [f"[{label}]" for label in labels if label in supported]
        if len(kept) == len(labels):
            return listed
        if kept:
            joined = _JOINED_BY.search(listed)
            if not joined or len(kept) == 1:
                return " ".join(kept) if not joined else kept[0]
            return f"{', '.join(kept[:-1])} {joined.group(1)} {kept[-1]}"
        before, after = sentence[: match.start()], sentence[match.end() :].lstrip()
        # "In [S5] Sathyanath v. Sarojamani, ..." still reads after removal: a name follows
        if (_GOVERNS.search(before) or not before.strip()) and not after[:1].isupper():
            broken = True
        return ""

    shown = _tidy(_GROUP.sub(group, sentence))
    return None if broken else shown


def build_verifier(settings: Settings) -> Verifier:
    """The verifier with the local NLI models (downloaded on first use, ~90 MB and, for
    the second reading, ~235 MB)."""
    from themis.verify.nli import OnnxNLI

    models = settings.data_dir / "models"
    veto = settings.verify_veto_model
    return Verifier(
        OnnxNLI(settings.verify_model, models),
        pass_at=settings.verify_pass_at,
        fail_below=settings.verify_fail_below,
        veto=OnnxNLI(veto, models) if veto else None,
    )


class Verifier:
    def __init__(
        self,
        nli: NLIModel,
        pass_at: float = 0.7,
        fail_below: float = 0.2,
        veto: NLIModel | None = None,
    ) -> None:
        if not 0 <= fail_below <= pass_at <= 1:
            raise ValueError("need 0 <= fail_below <= pass_at <= 1")
        self.nli = nli
        self.pass_at = pass_at
        self.fail_below = fail_below
        self.veto = veto  # rereads passing windows sentence by sentence (#100)

    def verify(self, draft: str, sources: Sequence[Passage], judge: LLMProvider) -> Verified:
        """Check every sentence of ``draft`` against the ``sources`` it was written from.
        ``judge`` decides only the sentences whose NLI score is uncertain."""
        result = Verified(text="", kept=0)
        draft = normalise_citations(draft)
        blocks: list[str] = []
        for block in re.split(r"\n\s*\n", draft.strip()):
            lines: list[str] = []
            for line in block.splitlines():
                bullet = _BULLET.match(line)
                prefix = bullet.group(1) if bullet else ""
                sentences = split_sentences(line[len(prefix) :])
                own = [_labels(s) for s in sentences]
                kept = [
                    checked
                    for i, sentence in enumerate(sentences)
                    if (checked := self._sentence(
                        sentence, sources, judge, result, [] if own[i] else _neighbour(own, i)
                    ))
                ]  # fmt: skip
                if kept:
                    lines.append(prefix + " ".join(kept))
            if lines:
                blocks.append("\n".join(lines))
        result.text = "\n\n".join(blocks)
        return result

    def _sentence(
        self,
        sentence: str,
        sources: Sequence[Passage],
        judge: LLMProvider,
        out: Verified,
        borrowed: Sequence[str] = (),
    ) -> str:
        """The sentence with only its supported citations, or "" if it's removed.

        A sentence without a citation of its own is checked against ``borrowed``: the
        citation of the nearest cited sentence in its line (#65). Small models often
        cite once after several sentences. The check is the same, so a borrowed citation
        can keep a supported sentence but never lets an unsupported one through."""
        claim = _claim(sentence)
        if len(_WORD.findall(claim)) < MIN_CLAIM_WORDS:
            # "#### S1:" or a bare "[S2]": the NLI model scores an empty hypothesis as
            # entailed (0.98 on a real answer), so these were kept as "supported" (#74).
            out.checks.append(Check(claim, None, None, "empty", False, reason="no claim"))
            return ""
        labels = _labels(sentence)
        inherited = False
        if not labels:
            meta = bool(_LIMITS.search(claim))
            # The model's own conclusions ("Therefore, ...") aren't something a source
            # states, so they never borrow a citation (#67).
            if meta or not borrowed or _CONCLUSION.match(claim):
                reason = "says what the sources don't settle" if meta else "no citation"
                out.checks.append(Check(claim, None, None, "uncited", meta, reason=reason))
                if not meta:
                    out.removed.append(claim)
                return claim if meta else ""
            labels, inherited = list(borrowed), True

        given: dict[str, Passage] = {}
        for label in labels:
            number = int(label[1:])
            if 1 <= number <= len(sources):
                given[label] = sources[number - 1]
            elif not inherited:  # a borrowed fabricated label was reported where it was made
                reason = "cites a source the draft wasn't given"
                out.checks.append(Check(claim, label, None, "existence", False, reason=reason))

        decided = [
            self._support(claim, label, [p], judge, strict=inherited) for label, p in given.items()
        ]
        supported = {c.label for c in decided if c.supported and c.label}
        if not supported and len(given) > 1:
            joint = self._support(claim, None, list(given.values()), judge, strict=inherited)
            if joint.supported:
                reason = joint.reason or "supported by its cited sources together"
                decided = [
                    Check(claim, label, p.paragraph_id, "joint", True, joint.entailment, reason)
                    for label, p in given.items()
                ]
                supported = set(given)
        if inherited:
            note = "citation borrowed from a neighbouring sentence"
            decided = [
                replace(c, inherited=True, reason=f"{c.reason}; {note}" if c.reason else note)
                for c in decided
            ]
            # show the reader the citation the sentence was checked against
            shown = _with_citations(claim, [label for label in labels if label in supported])
        elif supported and (kept := _keep_only(sentence, supported)) is not None:
            shown = kept
        else:
            shown = ""
            if supported:  # supported, but unreadable without a removed citation (#97)
                note = "removing an unsupported citation would leave a hole in the sentence"
                decided = [
                    replace(c, method="fragment", supported=False,
                            reason=f"{c.method}: {c.reason}; {note}" if c.reason
                            else f"{c.method}: {note}")
                    if c.supported else c
                    for c in decided
                ]  # fmt: skip
                supported = set()
        out.checks.extend(decided)

        if not supported:
            out.removed.append(claim)
            return ""
        out.kept += 1
        return shown

    def _support(
        self,
        claim: str,
        label: str | None,
        passages: list[Passage],
        judge: LLMProvider,
        strict: bool = False,
    ) -> Check:
        """One citation's decision, in its own span (#26): label, method, entailment."""
        attributes: tracing.Attributes = {"themis.label": label or "joint",
                                          "themis.sources": len(passages)}  # fmt: skip
        with tracing.span("verify.citation", attributes) as span:
            check = self._decide(claim, label, passages, judge, strict)
            tracing.annotate(
                span,
                {"themis.method": check.method, "themis.supported": check.supported,
                 "themis.entailment": check.entailment, "themis.paragraph_id": check.paragraph_id},
            )  # fmt: skip
            return check

    def _decide(
        self,
        claim: str,
        label: str | None,
        passages: list[Passage],
        judge: LLMProvider,
        strict: bool = False,
    ) -> Check:
        """``strict`` is for borrowed citations (#67): the draft never pointed this
        sentence at the paragraph, so it needs a clear pass (STRICT_PASS_AT) and an
        uncertain score fails instead of going to the judge."""
        premise = "\n\n".join(p.text for p in passages)
        paragraph_id = passages[0].paragraph_id if len(passages) == 1 else None
        if problem := case_problem(claim, passages):  # credited to the right case? (#67)
            return Check(claim, label, paragraph_id, "case", False, reason=problem)
        tested = unattributed(claim)  # what the paragraph must support (#65)
        if is_quote(claim, passages) or is_quote(tested, passages):
            reason = "whole sentences of the cited paragraph, word for word"
            return Check(claim, label, paragraph_id, "quote", True, reason=reason)
        entailment, window = best_window(self.nli, premise, tested)
        score = entailment.entailment
        if score >= self.pass_at and (problem := framed_problem(tested, window)):
            return Check(claim, label, paragraph_id, "frame", False, score, problem)  # #68
        if (
            self.veto is not None
            and score >= self.fail_below
            and (found := contradicting_sentence(self.veto, window, tested))
        ):  # #100: the window passed, but one of its sentences, read alone, says the opposite
            sentence, against = found
            reason = (f"read alone, the paragraph's sentence '{sentence[:120]}' contradicts it "
                      f"({against.contradiction:.2f})")  # fmt: skip
            return Check(claim, label, paragraph_id, "contradiction", False, score, reason)
        pass_at = max(self.pass_at, STRICT_PASS_AT) if strict else self.pass_at
        if strict or score >= pass_at or score < self.fail_below:
            return Check(claim, label, paragraph_id, "nli", score >= pass_at, score)
        judgement, _ = structured(
            judge,
            [Message("system", JUDGE_SYSTEM),
             Message("user", f"Paragraphs:\n{premise}\n\nSentence:\n{tested}")],
            Judgement,
        )  # fmt: skip
        return Check(claim, label, paragraph_id, "judge", judgement.supported, score,
                     judgement.reason)  # fmt: skip


QUOTE_MIN_WORDS = 6
# A borrowed citation needs a clear pass, and never goes to the judge (#67).
STRICT_PASS_AT = 0.9
_CONCLUSION = re.compile(
    r"(?i)^(?:therefore|thus|hence|so|accordingly|consequently|in (?:summary|conclusion|short)|"
    r"to (?:sum up|conclude)|overall)\b"
)
_PARAGRAPH_NUMBER = re.compile(r"^\(?\d+[.)]\s+")


def is_quote(claim: str, passages: Sequence[Passage], max_sentences: int = 3) -> bool:
    """Whether the claim is one or more consecutive whole sentences of a paragraph, word
    for word (ignoring case, punctuation and the paragraph's own number).

    Whole sentences only: a run of words inside a sentence can drop what changes its
    meaning ("It cannot be said that *the police may arrest in every case*"), so a
    partial quote still goes to the NLI model."""
    wanted = normalise(claim)
    if len(wanted.split()) < QUOTE_MIN_WORDS:
        return False
    for passage in passages:
        sentences = [
            normalise(_PARAGRAPH_NUMBER.sub("", s))
            for s in split_sentences(" ".join(passage.text.split()))
        ]
        for start in range(len(sentences)):
            run = ""
            for sentence in sentences[start : start + max_sentences]:
                run = f"{run} {sentence}".strip()
                if run == wanted:
                    return True
    return False


def _labels(sentence: str) -> list[str]:
    return list(dict.fromkeys(f"S{n}" for n in CITE.findall(sentence)))


def _neighbour(own: Sequence[list[str]], index: int) -> list[str]:
    """The citation of the next cited sentence in the line, else of the previous one."""
    for labels in own[index + 1 :]:
        if labels:
            return labels
    for labels in reversed(own[:index]):
        if labels:
            return labels
    return []


def _with_citations(claim: str, labels: Sequence[str]) -> str:
    """'It was held.' + [S2] -> 'It was held [S2].'"""
    body = claim.rstrip()
    end = len(body.rstrip(".!?"))
    markers = " ".join(f"[{label}]" for label in labels)
    return f"{body[:end]} {markers}{body[end:]}"


_BRACKET = re.compile(r"\[([^\[\]]*)\]")
_LEADING_LABEL = re.compile(r"\s*S\d+\b")


def normalise_citations(draft: str) -> str:
    """Rewrite the citation forms models actually produce as plain markers (#65):
    "[S1, para 27]" -> "[S1]", "[S1, S3]" -> "[S1] [S3]". Brackets that don't start
    with a source label ("[2022] 3 SCR 101") are left alone."""

    def plain(match: re.Match[str]) -> str:
        inside = match.group(1)
        if not _LEADING_LABEL.match(inside):
            return match.group(0)
        labels = dict.fromkeys(re.findall(r"\bS(\d+)\b", inside))
        return " ".join(f"[S{n}]" for n in labels)

    return _BRACKET.sub(plain, draft)


# Generic attributions only. "In Arnesh Kumar v. State, the court held that ..." keeps
# its case name in the checked text: stripping it would let a claim pinned on the wrong
# case pass whenever the claim itself is in the paragraph (#65).
_ATTRIBUTION = re.compile(
    r"^(?:the\s+|this\s+)?(?:supreme\s+|apex\s+|high\s+)?(?:court|bench|judgment|it)\s+"
    r"(?:(?:also|further|has|had|then|rightly|categorically|specifically)\s+)*"
    r"(?:held|observed|noted|emphasi[sz]ed|clarified|stated|found|ruled|said|explained|"
    r"reiterated|concluded|opined|pointed\s+out|made\s+(?:it\s+)?clear|recognised|"
    r"recognized|declared|laid\s+down)\s+(?:that\s+)?|"
    # "The holding of the judgment is that ..." (#100)
    r"^(?:the\s+)?(?:holding|ratio|finding|conclusion)\s+(?:of|in)\s+(?:the|this)\s+"
    r"(?:judgment|court|case|decision)\s+(?:is|was)\s+that\s+",
    re.IGNORECASE,
)


def unattributed(claim: str) -> str:
    """The claim without "The court held that ...": the paragraph is the court speaking,
    so it states the point itself, and the small NLI model scores the attribution as an
    unsupported addition (0.05 with it, 0.99 without, on a real paragraph; #65). The
    reader still sees the sentence as written."""
    stripped = _ATTRIBUTION.sub("", claim, count=1).strip()
    if stripped == claim.strip() or len(stripped.split()) < 3:
        return claim
    return stripped[0].upper() + stripped[1:]
