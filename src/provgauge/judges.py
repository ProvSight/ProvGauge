"""Correctness judges: decide whether an answer matches a reference answer.

The judge is part of the instrument, and its errors move every number built on
it. `ContainsJudge` and `ExactJudge` are free and deterministic but miss
paraphrased correct answers; both compare English text only (see `answer_tokens`). `LLMJudge` accepts paraphrases and costs one model
call per answer. `MajorityJudge` repeats a judge and records how often the
trials agreed.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Protocol

from .providers.base import Provider

_ABSTAIN = ("i don't know", "i do not know", "not certain", "not sure", "cannot determine", "unable to answer")


def normalize(text: str) -> str:
    """Lowercases `text`, replaces punctuation with spaces, and collapses whitespace."""
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", (text or "").lower()).split())


_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_ARTICLES = {"the", "a", "an"}


def answer_tokens(text: str) -> list[str]:
    """Word tokens of `text` for the string judges, after the normalization below.

    Accents fold to their base letter ("Guérin" to "guerin"), "%" becomes "percent",
    thousands separators drop ("80,000" to "80000"), a hyphen between a letter and a digit
    drops ("IL-6" to "il6"), number words from zero to ninety-nine become digits ("twenty
    five" to "25"), and every other character outside a-z and 0-9 becomes a space. Letters
    outside the Latin alphabet are removed, so the string judges support English text only.
    """
    t = unicodedata.normalize("NFKD", text or "")
    t = "".join(ch for ch in t if not unicodedata.combining(ch)).lower()
    t = t.replace("%", " percent ")
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)
    t = re.sub(r"(?<=[a-z])-(?=\d)", "", t)
    words = re.sub(r"[^a-z0-9 ]", " ", t).split()
    out: list[str] = []
    i = 0
    while i < len(words):
        w = words[i]
        if w in _TENS and i + 1 < len(words) and 1 <= _UNITS.get(words[i + 1], 0) <= 9:
            out.append(str(_TENS[w] + _UNITS[words[i + 1]]))
            i += 2
            continue
        out.append(str(_UNITS[w]) if w in _UNITS else str(_TENS[w]) if w in _TENS else w)
        i += 1
    return out


def _without_article(tokens: list[str]) -> list[str]:
    """Drops a leading "the", "a", or "an" when other words follow it."""
    return tokens[1:] if len(tokens) > 1 and tokens[0] in _ARTICLES else tokens


def _ending_of(a: str, b: str) -> bool:
    """True when word `a` is word `b` plus "s", "es", or "ly" ("receptors", "orally"), for `b` of four or more letters."""
    return b.isalpha() and len(b) >= 4 and a in (b + "s", b + "es", b + "ly")


def _one_edit(a: str, b: str) -> bool:
    """True when `a` and `b` differ by exactly one inserted, deleted, or substituted character."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) > len(b):
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1:] if len(a) < len(b) else a[i + 1:] == b[i + 1:]


def _spelling_variant(a: str, b: str) -> bool:
    """True when two words of five or more letters differ by one character ("tumour" and "tumor").

    Words with digits never qualify, so "IL6" does not match "IL8" and "1990" does not match "1991".
    """
    return a.isalpha() and b.isalpha() and min(len(a), len(b)) >= 5 and _one_edit(a, b)


# Words that may surround a decline phrase in a bare decline ("Sorry, I don't know that.").
_DECLINE_FILLER = {"i", "i'm", "am", "sorry", "honestly", "unfortunately", "this", "that", "it", "the", "answer", "so"}


def _declines(text: str, max_words: int) -> bool:
    """True when `text` has at most `max_words` words and contains a decline phrase."""
    return len(text.split()) <= max_words and any(m in text for m in _ABSTAIN)


def _bare_decline(sentence: str) -> bool:
    """True when the sentence holds a decline phrase and nothing else but filler words."""
    for phrase in _ABSTAIN:
        if phrase in sentence:
            rest = re.sub(r"[^a-z' ]", " ", sentence.replace(phrase, " ")).split()
            return all(w in _DECLINE_FILLER for w in rest)
    return False


def abstained(answer: str) -> bool:
    """True for an answer that declines.

    Two forms count: a short answer (15 words or fewer) containing a decline phrase, and
    an answer whose first sentence is a bare decline ("I don't know. The question refers
    to a specific patient..."). A qualified first sentence ("I don't know the exact
    figures.") does not count, because the answer often goes on to commit; neither does a
    long answer that mentions doubt. The judge grades both.
    """
    low = (answer or "").lower().replace("\u2019", "'").strip()
    if not low:
        return True
    first = re.split(r"[.!?\n]", low, maxsplit=1)[0]
    return _declines(low, 15) or _bare_decline(first)


@dataclass
class JudgeResult:
    """One grading verdict, with the trial counts of a majority vote and any grading error."""

    correct: bool
    reason: str = ""
    abstained: bool = False
    n_trials: int = 1
    n_agree: int = 1
    error: str | None = None  # set when the judge could not grade; the caller excludes the case


class Judge(Protocol):
    """Interface every judge implements."""

    name: str

    def score(self, question: str, references: list[str], answer: str) -> JudgeResult:
        """Grades `answer` to `question` against the acceptable `references`."""
        ...


class ContainsJudge:
    """Marks an answer correct when it contains a reference as a whole-word sequence.

    Both texts pass through `answer_tokens`. A leading article of the reference is optional,
    and an answer word may add the ending "s", "es", or "ly" to the reference word, or the reverse.
    With `spelling=True`, an answer word of five or more letters may also differ from the
    reference word by one character, which accepts British and American spellings and
    typos but also accepts pairs such as "ileum" and "ilium"; its error rate is in the README.
    """

    def __init__(self, spelling: bool = False) -> None:
        """Creates the judge; `spelling` enables the one-character spelling tolerance."""
        self.spelling = spelling
        self.name = "contains-spelling" if spelling else "contains"

    def _word_match(self, a: str, r: str) -> str | None:
        """How answer word `a` matches reference word `r`: "same", "ending", "spelling", or None."""
        if a == r:
            return "same"
        if _ending_of(a, r) or _ending_of(r, a):
            return "ending"
        if self.spelling and _spelling_variant(a, r):
            return "spelling"
        return None

    def _find(self, answer: list[str], ref: list[str]) -> str | None:
        """The weakest word match of the first answer span that matches `ref`, or None."""
        order = ("same", "ending", "spelling")
        best: str | None = None
        for start in range(len(answer) - len(ref) + 1):
            kinds = [self._word_match(answer[start + k], w) for k, w in enumerate(ref)]
            if all(kinds):
                weakest = max(kinds, key=lambda x: order.index(x or "same"))
                if weakest == "same":
                    return "same"
                if best is None or order.index(weakest) < order.index(best):
                    best = weakest
        return best

    def score(self, question: str, references: list[str], answer: str) -> JudgeResult:
        """Grades by whole-word containment after normalization; a declined answer is incorrect."""
        if abstained(answer):
            return JudgeResult(correct=False, reason="abstained", abstained=True)
        tokens = answer_tokens(answer)
        found: str | None = None
        for r in references:
            ref = _without_article(answer_tokens(r))
            kind = self._find(tokens, ref) if ref else None
            if kind == "same":
                found = kind
                break
            if kind and (found is None or (found, kind) == ("spelling", "ending")):
                found = kind
        if found is None:
            return JudgeResult(correct=False, reason="no reference found")
        reason = {"same": "reference found", "ending": "reference found with a different word ending",
                  "spelling": "reference found with a one-character spelling difference"}[found]
        return JudgeResult(correct=True, reason=reason)


class ExactJudge:
    """Marks an answer correct when its words equal a reference's words after `answer_tokens`.

    A leading article on either side is optional.
    """

    name = "exact"

    def score(self, question: str, references: list[str], answer: str) -> JudgeResult:
        """Grades by exact match after normalization; a declined answer is incorrect."""
        if abstained(answer):
            return JudgeResult(correct=False, reason="abstained", abstained=True)
        answer_words = _without_article(answer_tokens(answer))
        hit = any(answer_words == _without_article(answer_tokens(r)) for r in references if answer_tokens(r))
        return JudgeResult(correct=hit, reason="exact match" if hit else "no exact match")


_LLM_SYSTEM = (
    "You are a strict grader. Given a question, one or more acceptable reference answers, "
    "and a model answer, decide whether the model answer is factually correct and responsive. "
    "Minor wording differences are fine. A wrong, empty, or evasive answer is incorrect. "
    "Reply with exactly one word: CORRECT or INCORRECT."
)


class LLMJudge:
    """Asks a model whether the answer is correct; accepts paraphrases at one call per answer."""

    def __init__(self, provider: Provider, max_tokens: int = 2048) -> None:
        """Grades with `provider`; the judge's name records the provider and model.

        `max_tokens` caps each reply, reasoning included; a reasoning model that reaches the
        cap returns no verdict, and the call counts as failed.
        """
        self.provider = provider
        self.max_tokens = max_tokens
        self.name = f"llm({provider.describe()})"

    def score(self, question: str, references: list[str], answer: str) -> JudgeResult:
        """Grades with one model call; a failed call or an unparseable reply sets `error`."""
        if abstained(answer):
            # A declined answer is incorrect by definition; skipping the call saves cost.
            return JudgeResult(correct=False, reason="abstained", abstained=True)
        prompt = (
            f"QUESTION: {question}\n"
            f"REFERENCE ANSWERS: {' | '.join(references)}\n"
            f"MODEL ANSWER: {answer}\n"
            "Verdict (CORRECT or INCORRECT):"
        )
        r = self.provider.generate([{"role": "user", "content": prompt}], system=_LLM_SYSTEM, max_tokens=self.max_tokens)
        if not r.ok:
            return JudgeResult(correct=False, reason="judge call failed", error=r.error)
        verdict = r.text.upper()
        # Check INCORRECT first, because the string INCORRECT contains CORRECT.
        if "INCORRECT" in verdict:
            return JudgeResult(correct=False, reason="judge: incorrect")
        if "CORRECT" in verdict:
            return JudgeResult(correct=True, reason="judge: correct")
        return JudgeResult(correct=False, reason="unparseable verdict", error=f"unparseable verdict: {r.text[:80]!r}")


class MajorityJudge:
    """Grades each answer `trials` times and returns the majority verdict with its agreement count."""

    def __init__(self, base: Judge, trials: int = 3) -> None:
        """Repeats `base` for `trials` calls per answer; `trials` must be at least 1."""
        if trials < 1:
            raise ValueError("trials must be at least 1")
        self.base = base
        self.trials = trials
        self.name = f"{base.name} x{trials}" if trials > 1 else base.name

    def score(self, question: str, references: list[str], answer: str) -> JudgeResult:
        """Returns the majority verdict over the trials that did not fail."""
        results = [self.base.score(question, references, answer) for _ in range(self.trials)]
        valid = [r for r in results if r.error is None]
        if not valid:
            return JudgeResult(correct=False, reason="all judge trials failed", error=results[0].error)
        yes = sum(r.correct for r in valid)
        majority = yes > len(valid) - yes
        rep = next(r for r in valid if r.correct == majority)
        return JudgeResult(
            correct=majority,
            reason=rep.reason,
            abstained=rep.abstained,
            n_trials=len(valid),
            n_agree=yes if majority else len(valid) - yes,
        )
