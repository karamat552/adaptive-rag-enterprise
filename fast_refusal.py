"""The corpus-bounds fast refusal — say "we don't have that period" for free.

LIVE ORIGIN (2026-12-15/16, the baseline battle's measured C-class): the
8 wrong-period/company questions cost ~90K tokens (~30% of the entire
battle bill) — mostly because "What was Apple's revenue in Q4 2024?"
searched hard, sharpened, synthesized, and sat for a FULL AUDIT before
honestly refusing. But that question is PROVABLY unanswerable without
reading anything: the indexed filings were PUBLISHED before Q4 2024
ended, so they cannot contain its results. The absence is deterministic;
checking it costs microseconds.

THE CHECK (pure Python, zero LLM tokens): parse the question's fiscal
period references (Q1-Q4 + year, fiscal year, bare year). If ANY
referenced year is BEYOND the corpus's newest fact-row year, refuse
immediately with a specific, cause-naming message. The corpus-max year
comes from `fact_rows` (the fact store's own coverage), never hardcoded.

FAIL-OPEN EVERYWHERE — this gate must never wrongly refuse an answerable
question (converting answers into refusals is the worst failure class,
ADR-001's blind-spot warning):
  - no parseable period year in the question        -> None (pipeline)
  - every referenced year <= corpus max year        -> None (pipeline;
    past-but-absent periods like Apple Q1-2023 are the harder
    "plausible period" class and stay with the pipeline, which honestly
    refuses them after search -- measured and judge-approved)
  - forward-looking questions (guidance/forecast/expect/will/outlook/
    project/predict/estimate/plan) -> None: filings legitimately contain
    forward-looking statements, so "2024" beside "guidance" is NOT
    provably absent
  - empty/missing fact store (max year unknown)     -> None (pipeline)
  - bare "Q4" with no year (C03)                    -> None (pipeline)

SCOPE HONESTY: this gate is company-independent (a future period is
absent for EVERY covered company) and deliberately does NOT handle the
unknown-company class (Nvidia): capitalized-token company detection
would false-positive on "iPhone revenue" (a fleet-servable question) —
the measured Nvidia refusal (~11K tokens) stays with the pipeline until
a provably-safe detector exists.
"""

from __future__ import annotations

import re
from typing import List, Optional

# A year mentioned as part of a fiscal-period reference (Q1-Q4, FY, year),
# or a bare year. Any of these makes the year a "period the question asks
# about" for the bounds check.
_YEAR_RE = re.compile(r"\b(20\d{2})\b")

# Forward-looking questions: the corpus legitimately contains forward-
# looking statements, so a future year beside these words is NOT provably
# absent from the corpus.
_FORWARD_LOOKING_RE = re.compile(
    r"\b(guidance|forecast|forecasts|foresee|expect|expects|expected|"
    r"anticipat\w*|will|outlook|project|projects|projected|projection\w*|"
    r"predict\w*|estimate\w*|plan|plans|planned|forward[- ]looking)\b",
    re.IGNORECASE)


def parse_period_years(question: str) -> List[int]:
    """Every year the question references as a data period, in first-seen
    order. Deduplicated; bare years included ("in 2025" asks about 2025)."""
    years: List[int] = []
    for m in _YEAR_RE.finditer(question or ""):
        y = int(m.group(1))
        if y not in years:
            years.append(y)
    return years


def corpus_max_year(periods: List[str]) -> Optional[int]:
    """The newest year in the fact store's coverage vocabulary
    (["Q4-2022", "Q4-2023", ...] -> 2023). None when the store is empty
    or unparsable — the caller then fails open to the pipeline."""
    years: List[int] = []
    for p in periods or []:
        m = _YEAR_RE.search(str(p))
        if m:
            y = int(m.group(1))
            if y not in years:
                years.append(y)
    return max(years) if years else None


def _max_period_label(periods: List[str]) -> str:
    """The human-readable newest period string, for the refusal text."""
    best, best_year = None, -1
    for p in periods or []:
        m = _YEAR_RE.search(str(p))
        if m and int(m.group(1)) > best_year:
            best, best_year = str(p), int(m.group(1))
    return best or f"{best_year}"


def fast_refusal_reason(question: str, periods: List[str]) -> Optional[str]:
    """A specific, cause-naming refusal message when the question asks
    about a period BEYOND the corpus's coverage — provably unanswerable.
    None = not provable / not applicable; the caller falls through to the
    normal pipeline (fail-open, never a guess)."""
    max_year = corpus_max_year(periods)
    if max_year is None:
        return None                       # unknown coverage -> fail open
    if _FORWARD_LOOKING_RE.search(question or ""):
        return None                       # forward-looking -> not provable
    years = parse_period_years(question)
    beyond = [y for y in years if y > max_year]
    if not beyond:
        return None                       # within coverage -> pipeline
    asked = ", ".join(str(y) for y in sorted(beyond))
    label = _max_period_label(periods)
    return (
        f"The indexed filings cover results only through {label}. The "
        f"question asks about {asked}, which is beyond this corpus's "
        f"coverage -- those filings were published before that period "
        f"ended, so no figure for it can exist in the indexed documents "
        f"and none can be verified here. Rather than run the full "
        f"pipeline to the same conclusion or risk confirming an "
        f"unverifiable figure, I am declining. Try a question about "
        f"periods up to {label}."
    )
