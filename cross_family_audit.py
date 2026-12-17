"""The sampled cross-family audit — the maker/checker gap, monitored.

LIVE ORIGIN (2026-12-15, the baseline battle): the same-model auditor
(gpt-oss-120b checking gpt-oss-120b's draft) certified two answers a
DIFFERENT model family immediately flagged (B02's non-summing breakdown;
C02's ledger divergence). The audit-model search (2026-12-16/17) then
proved NO free candidate can hold the pinned audit seat (sycophancy,
latency, over-strictness -- 5 candidates, 0 gauntlet passes).

THE ANSWER is not a better auditor on the critical path -- it is a
SAMPLED, OFF-PATH second opinion: every Nth certified answer is re-checked
by a different model family (the battle's judge, Gemini), in a background
task that never blocks serving and never changes a verdict. Disagreements
land in their own table (db.cross_family_audits, migration 010) for the
operator to review -- the same-model auditor stays the certification
authority; this module is a WATCHTOWER, not a gate.

FAIL-OPEN EVERYWHERE: sampling off, judge errors, parse failures, DB
errors -- all recorded or swallowed, never raised into the pipeline.
"""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.request
from typing import Any, Dict, List, Optional

logger = logging.getLogger("CrossFamilyAudit")

DEFAULT_MODEL = "gemini-3.5-flash"

_PROMPT = (
    "You are an independent financial-audit reviewer from a DIFFERENT model "
    "family than the system that wrote this answer. The answer below was "
    "already certified by the producing system's own auditor; your job is "
    "the second opinion: is every figure and factual claim in the answer "
    "actually supported by the provided evidence excerpts? Flag anything "
    "unsupported, self-contradictory, or misattributed. Refusal-style "
    "answers are fine when the evidence genuinely lacks the data.\n\n"
    "## Evidence excerpts\n{evidence}\n\n"
    "## The certified answer to review\n{answer}\n\n"
    "Reply with ONLY a JSON object: "
    '{{"grounded": true|false, "explanation": "<one to three sentences>"}}'
)


def should_sample(run_id: str, every: Optional[int] = None,
                  _hash=None) -> bool:
    """Deterministic sampling: every Nth run_id (by stable hash). N from
    RAG_CROSS_FAMILY_SAMPLE_EVERY (default 5); 0 or unset-to-0 = off.
    Never raises; unknown run_id hashes still sample deterministically."""
    try:
        n = int(os.getenv("RAG_CROSS_FAMILY_SAMPLE_EVERY",
                          str(every if every is not None else 5)))
    except (TypeError, ValueError):
        n = 5
    if n <= 0:
        return False
    hasher = _hash or hash
    try:
        return (hasher(str(run_id)) % n) == 0
    except Exception:
        return False


def _model() -> str:
    return os.getenv("RAG_CROSS_FAMILY_MODEL", DEFAULT_MODEL)


def _key() -> Optional[str]:
    return os.getenv("GEMINI_API_KEY")


def build_prompt(answer: str, evidence: List[Dict[str, Any]]) -> str:
    """The second-opinion prompt: the evidence excerpts (capped) + the
    certified answer. The cap keeps the judge inside one request."""
    chunks = []
    budget = 24000                              # chars, ~6K tokens
    for e in (evidence or []):
        content = (e.get("content") or e.get("text") or "").strip()
        if not content:
            continue
        if budget - len(content) < 0:
            content = content[:max(0, budget)]
        chunks.append(f"- {content}")
        budget -= len(content)
        if budget <= 0:
            break
    return _PROMPT.format(evidence="\n".join(chunks) or "(none)",
                          answer=(answer or "")[:8000])


def ask_judge(prompt: str) -> Optional[Dict[str, Any]]:
    """One Gemini call, the battle-judge contract: JSON-only reply, fence
    stripping, lenient score extraction, None on any failure. Never
    raises."""
    key = _key()
    if not key:
        return None
    payload = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 2000},
    }).encode()
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{_model()}:generateContent?key={key}",
        data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.load(resp)
        cand = (data.get("candidates") or [{}])[0]
        parts = (cand.get("content") or {}).get("parts") or []
        raw = "\n".join(p.get("text", "") for p in parts
                        if p.get("text") and not p.get("thought")).strip()
        raw = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw).strip()
        return json.loads(raw)
    except Exception as exc:
        logger.warning("Cross-family judge call failed (non-fatal): %s", exc)
        return None


def sample_cross_family_audit(run_id: str, question: str, answer: str,
                              evidence: List[Dict[str, Any]],
                              tenant_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """The whole sampled audit, end to end, FAIL-OPEN: judge -> classify ->
    persist. Returns the record (or None). Never raises into the pipeline."""
    try:
        prompt = build_prompt(answer, evidence)
        verdict = ask_judge(prompt) or {}
        if not isinstance(verdict, dict):
            verdict = {}                  # a non-dict verdict is a judge error
        grounded = verdict.get("grounded")
        explanation = str(verdict.get("explanation", ""))[:1000]
        if grounded is None:
            agreement = "judge_error"
        elif grounded is True:
            agreement = "agree"
        else:
            agreement = "disagree"
        record = {"run_id": run_id, "question": (question or "")[:500],
                  "judge_model": _model(), "judge_grounded": grounded,
                  "agreement": agreement, "judge_explanation": explanation,
                  "tenant_id": tenant_id}
        try:
            from db import save_cross_family_audit
            save_cross_family_audit(**record)
        except Exception as exc:
            logger.warning("Cross-audit persistence skipped (non-fatal): %s",
                           exc)
        if agreement == "disagree":
            logger.warning("CROSS-FAMILY DISAGREEMENT [%s]: run=%s -- %s",
                           _model(), run_id, explanation[:200])
        else:
            logger.info("Cross-family audit [%s]: %s (run=%s)",
                        agreement, _model(), run_id)
        return record
    except Exception as exc:
        logger.warning("Cross-family audit skipped (non-fatal): %s", exc)
        return None
