"""The 6th deterministic gate — draft-internal arithmetic consistency.

LIVE ORIGIN (2026-12-15, the baseline battle's blind judge): a CERTIFIED
brief asserted "Automotive sales of $20,630 million plus automotive
regulatory credits of $433 million comprised the total automotive revenue
of $21,563 million" — the components DO NOT SUM ($500M gap) and every
evidence-facing gate passed, because each figure IS in the evidence; no
gate checked the DRAFT'S OWN SUM. The auditor certified the sentence too.

THE CHECK (pure Python, zero LLM tokens, same fail-closed contract as the
other five gates): for each sentence carrying an explicit part-whole cue
("comprised the total", "comprised of", ...), the money figures BEFORE the
cue are the components and the first money figure AFTER it is the claimed
total. With >=2 components, if sum(components) differs from the claimed
total by more than 0.5% (the house rounding tolerance), the draft is
rejected before a single audit token is spent.

DECLINE-TO-JUDGE everywhere else — never a guess:
  - no part-whole cue in the sentence        -> no check
  - fewer than 2 components before the cue   -> no check
  - no money figure after the cue            -> no check
  - percentages never enter the sum (a "25%" beside $-figures is not an
    operand; the growth gate owns direction claims)

SCOPE HONESTY: this gate judges the draft's INTERNAL arithmetic only. It
does not verify the components against the evidence (the scale + XBRL
gates own that) — it verifies the draft does not contradict ITSELF.

CUE SET (deliberately conservative — declined cues are a documented
limitation, not an oversight): "totaling"/"in total" are EXCLUDED because
their semantics are ambiguous between SUM and RESULT ("costs fell from
$5M to $3M, totaling a $2M saving" is a difference, not a sum — a naive
check would false-positive). The gate grows only with live evidence of
the class, like every lexicon in this repo.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

_MONEY_RE = re.compile(
    r"\$\s?(\d{1,3}(?:,\d{3})*(?:\.\d+)?)\s*"
    r"(billion|million|thousand|b\b|m\b|k\b)?",
    re.IGNORECASE)
_SCALE = {"billion": 1e9, "b": 1e9, "million": 1e6, "m": 1e6,
          "thousand": 1e3, "k": 1e3}

# Part-whole cues only: phrases whose semantics is "these pieces form that
# whole". Each cue's claimed total is the first money figure AFTER it.
_CUE_RE = re.compile(
    r"comprised\s+the\s+total|comprised\s+of|composed\s+of|"
    r"consist(?:s|ed)?\s+of|combined\s+total|"
    r"bringing\s+the\s+total\s+to",
    re.IGNORECASE)

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

_TOLERANCE = 0.005          # the house rounding tolerance (0.5%)


def _figures(text: str) -> List[Dict[str, Any]]:
    """Money figures in reading order: {"text", "value" (scaled float),
    "pos" (char offset)}. Percentages are NOT money and never enter sums."""
    out: List[Dict[str, Any]] = []
    for m in _MONEY_RE.finditer(text or ""):
        raw = float(m.group(1).replace(",", ""))
        out.append({"text": m.group(0).strip(),
                    "value": raw * _SCALE.get((m.group(2) or "").lower(), 1.0),
                    "pos": m.start()})
    return out


def check_breakdown_sums(draft: str) -> List[Dict[str, Any]]:
    """Returns findings for every sentence whose stated breakdown does not
    sum to its stated total (beyond the 0.5% rounding tolerance). Empty
    list = nothing checkable fired or everything sums — both pass."""
    findings: List[Dict[str, Any]] = []
    for sent in _SENT_SPLIT_RE.split(draft or ""):
        figs = _figures(sent)
        cue = _CUE_RE.search(sent)
        if cue is None:
            continue
        before = [f for f in figs if f["pos"] < cue.start()]
        after = [f for f in figs if f["pos"] >= cue.start()]
        if len(before) < 2 or not after:
            continue          # decline-to-judge: not a checkable breakdown
        total = after[0]
        computed = sum(f["value"] for f in before)
        if computed <= 0 or total["value"] <= 0:
            continue
        gap = abs(computed - total["value"]) / total["value"]
        if gap <= _TOLERANCE:
            continue          # rounding, not a lie
        findings.append({
            "sentence": sent.strip()[:300],
            "cue": cue.group(0).lower(),
            "components": [f["text"] for f in before],
            "claimed_total": total["text"],
            "computed_total": round(computed, 2),
            "gap_pct": round(gap * 100, 2),
        })
    return findings
