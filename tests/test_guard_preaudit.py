"""
Deterministic Citation Pre-Audit — Unit Tests (offline, zero tokens)
====================================================================
Covers the fact_checker_guard fast path added in v3.3: any [n] footnote
outside the evidence range (1..len(documents)) is fabricated by construction
and must fail-closed WITHOUT invoking the 120B auditor.

Number substantiation is deliberately NOT tested here — derived metrics and
legitimate rounding make naive numeric matching false-positive-prone; that
remains the LLM auditor's job (see adaptive_rag.citation_pre_audit docstring).

Run:  pytest tests/test_guard_preaudit.py -v
"""
import asyncio
import os
from pathlib import Path

# Same dummy-guard pattern as tests/test_db.py for bare CI environments.
if not (os.getenv("DB_DATABASE_URL") or os.getenv("NEON_DATABASE_URL")
        or (Path(".env").exists()
            and ("DB_DATABASE_URL=" in Path(".env").read_text(encoding="utf-8")
                 or "NEON_DATABASE_URL=" in Path(".env").read_text(encoding="utf-8")))):
    os.environ["DB_DATABASE_URL"] = "postgresql://unit:unit@localhost:5432/unit"

import pytest  # noqa: E402
import nodes
import provider
import provider
import nodes
import provider
import nodes
import provider
import nodes
import provider
import nodes


# ============================== pure function ==============================
def test_in_bounds_citations_pass():
    from adaptive_rag import citation_pre_audit
    assert citation_pre_audit("Revenue rose [1]. Margin held at [2] and [3].", 3) is None


def test_out_of_bounds_citation_caught():
    from adaptive_rag import citation_pre_audit
    assert citation_pre_audit("Services margin hit 91.7%, a record [99].", 5) == "[99]"


def test_lower_bound_and_zero_caught():
    from adaptive_rag import citation_pre_audit
    assert citation_pre_audit("see [1] then [0]", 3) == "[0]"
    assert citation_pre_audit("see [2] then [7]", 3) == "[7]"


def test_zero_citations_pass_trivially():
    from adaptive_rag import citation_pre_audit
    assert citation_pre_audit("No footnotes in this draft.", 5) is None


def test_markdown_links_not_confused_with_citations():
    from adaptive_rag import citation_pre_audit
    assert citation_pre_audit("see [report](https://x) and cite [1]", 3) is None


def test_first_offender_reported():
    from adaptive_rag import citation_pre_audit
    assert citation_pre_audit("a [1] b [42] c [43]", 3) == "[42]"


# ============================== guard fast path ============================
def _run(coro):
    return asyncio.run(coro)


def _state(draft: str) -> dict:
    return {"original_question": "What was Apple services revenue?",
            "search_query": "apple services revenue",
            "documents": ["doc one", "doc two"],
            "final_executive_report": draft,
            "degraded_agents": [], "retry_count": 0, "run_id": "t",
            "tenant_id": "default",
            "usage_in": 0, "usage_out": 0, "usage_total": 0, "llm_calls": 0}


@pytest.fixture()
def _spy_auditor(monkeypatch):
    """Replaces the LLM seam; counts auditor invocations, always certifies.
    _get_checker is stubbed too: without a provider key in bare CI, merely
    CONSTRUCTING the engine raises (fail-closed) before _llm_call is entered.
    The receipt-save path is ALSO stubbed: offline tests must never write
    receipts to the production DB (found live when run_id 't' reappeared in
    Neon after a suite run)."""
    import adaptive_rag as ar
    calls = {"n": 0}

    async def _spy(runnable, messages, stage, **kw):
        calls["n"] += 1

        class _Audit:
            grounded = True
            explanation = None
        return _Audit(), provider.UsageCollector()

    monkeypatch.setattr(nodes, "_llm_call", _spy)
    monkeypatch.setattr(provider, "_get_checker", lambda: object())
    monkeypatch.setattr(provider.get_settings(), "disable_cache_writes", True)
    monkeypatch.setattr(nodes, "save_verification_receipt",
                        lambda *a, **k: True)
    return calls


def test_guard_rejects_bad_citation_without_auditor(_spy_auditor):
    import adaptive_rag as ar
    upd = _run(nodes.fact_checker_guard(_state("Services revenue grew [3].")))
    assert upd["grounded"] is False
    assert upd["outcome"] == "unverified_system"
    assert _spy_auditor["n"] == 0, "pre-audit must short-circuit BEFORE the auditor"


def test_guard_still_audits_clean_draft(_spy_auditor):
    import adaptive_rag as ar
    upd = _run(nodes.fact_checker_guard(_state("Services revenue grew per [1] and [2].")))
    assert upd["grounded"] is True
    assert upd["outcome"] == "vectorstore"
    assert _spy_auditor["n"] == 1, "in-range citations must reach the LLM auditor"


# ================ the served answer IS the certified answer =================
def test_certified_answer_carries_the_rebuilt_ledger(_spy_auditor):
    """The 2026-12-15 divergence (run 64b46e85d009, live-caught by the
    baseline battle's blind judge): the ledger rebuild mutated a LOCAL
    `draft` -- the cache and the receipt carried the corrected text while
    state["final_executive_report"] (what arun_query serves at result
    line 3991) kept the PRE-rebuild draft. Measured: receipt 1056 chars
    WITH the deterministic table vs served 975 chars with the model's own
    under-enumerated ledger. Regression: the certification return carries
    the rebuilt draft, so the user reads exactly what the receipt proves."""
    import adaptive_rag as ar
    draft = ("Apple reported net income of $1.0 million [1] and revenue of "
             "$2.0 million [2].\n\n### Verified Sources Ledger\n\n"
             "1. Apple | Apple_Q4_2023.pdf | Page 1 [1].")
    upd = _run(nodes.fact_checker_guard(_state(draft)))
    assert upd["grounded"] is True
    served = upd.get("final_executive_report") or ""
    assert "| Footnote |" in served, (
        "the served answer must carry the DETERMINISTIC ledger table "
        "(pre-fix it kept the model's own under-enumerated ledger)")
    assert "\u30101\u3011" in served and "\u30102\u3011" in served, (
        "the rebuilt ledger enumerates BOTH cited indexes")


# ==================== 6th gate: draft-internal arithmetic ===================
def test_breakdown_arithmetic_rejects_a_non_summing_total(_spy_auditor):
    """The 2026-12-15 live catch (B02, certified): 'sales $20,630M + credits
    $433M comprised the total $21,563M' -- components DO NOT SUM ($500M
    gap) and every evidence-facing gate passed (each figure IS in the
    evidence). The 6th gate rejects the draft BEFORE the auditor."""
    import adaptive_rag as ar
    draft = ("Automotive sales of $20,630 million plus automotive regulatory "
             "credits of $433 million comprised the total automotive revenue "
             "of $21,563 million in Q4 2023 [1].")
    upd = _run(nodes.fact_checker_guard(_state(draft)))
    assert upd["grounded"] is False
    assert upd["outcome"] == "unverified_system"
    assert upd["breakdown_issues"][0]["gap_pct"] > 2.0
    assert _spy_auditor["n"] == 0, (
        "the arithmetic lie must be rejected BEFORE a single audit token")


def test_breakdown_arithmetic_passes_an_honest_sum(_spy_auditor):
    import adaptive_rag as ar
    draft = ("Automotive sales of $21,130 million plus automotive regulatory "
             "credits of $433 million comprised the total automotive revenue "
             "of $21,563 million in Q4 2023 [1].")
    upd = _run(nodes.fact_checker_guard(_state(draft)))
    assert upd["grounded"] is True
    assert upd["outcome"] == "vectorstore"
    assert _spy_auditor["n"] == 1, "an honest breakdown reaches the auditor"





