"""Offline units for the corpus-bounds fast refusal (the measured C-class:
'What was Apple's revenue in Q4 2024?' cost 16-21K tokens to honestly
refuse -- the absence is PROVABLE without reading anything, because the
indexed filings were published before that period ended).

Contract under test: refuse ONLY provable beyond-coverage periods;
fail-open (None / fall-through) on every ambiguity; forward-looking
questions are never provable (filings contain forward-looking
statements); the empty fact store disables the gate entirely.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import nodes

from fast_refusal import (corpus_max_year, fast_refusal_reason,  # noqa: E402
                          parse_period_years)

PERIODS = ["Q4-2022", "Q4-2023"]


# --- parsing ----------------------------------------------------------------

def test_parse_period_years_quarters_and_bare_years():
    assert parse_period_years("What was Apple's revenue in Q4 2024?") == [2024]
    assert parse_period_years("Revenue for FY 2022 and Q1 2023?") == [2022, 2023]
    assert parse_period_years("in 2025 what happened") == [2025]
    assert parse_period_years("What was Apple's revenue in Q4?") == []
    assert parse_period_years("") == []


def test_corpus_max_year_from_fact_periods():
    assert corpus_max_year(PERIODS) == 2023
    assert corpus_max_year([]) is None
    assert corpus_max_year(None) is None
    assert corpus_max_year(["garbage"]) is None


# --- the provable refusal ---------------------------------------------------

def test_future_period_is_refused_with_a_cause():
    reason = fast_refusal_reason(
        "What was Apple's revenue in Q4 2024?", PERIODS)
    assert reason is not None
    assert "2024" in reason and "Q4-2023" in reason
    assert "declining" in reason.lower()


def test_bare_future_year_is_refused():
    assert fast_refusal_reason("What happened in 2025 to Apple?", PERIODS) \
        is not None


# --- fail-open cases (the worst failure class is a wrong refusal) -----------

def test_past_absent_period_falls_through():
    # Apple Q1-2023 is genuinely absent, but it is NOT provable from the
    # year alone (<= corpus max) -- the pipeline owns this class.
    assert fast_refusal_reason(
        "What was Apple's revenue in Q1 2023?", PERIODS) is None


def test_within_coverage_falls_through():
    assert fast_refusal_reason(
        "What was Apple's revenue in Q4 2023?", PERIODS) is None
    assert fast_refusal_reason(
        "What was Apple's revenue in fiscal year 2022?", PERIODS) is None


def test_bare_q4_without_year_falls_through():
    # C03: ambiguous period -- the pipeline's audit owns it.
    assert fast_refusal_reason(
        "What was Apple's revenue in Q4?", PERIODS) is None


def test_forward_looking_questions_never_fast_refuse():
    # Filings legitimately contain forward-looking statements.
    for q in ("What is Apple's guidance for 2025?",
              "What will Tesla's revenue be in 2025?",
              "What is Meta's outlook for 2025?"):
        assert fast_refusal_reason(q, PERIODS) is None, q


def test_empty_fact_store_disables_the_gate():
    assert fast_refusal_reason(
        "What was Apple's revenue in Q4 2024?", []) is None
    assert fast_refusal_reason(
        "What was Apple's revenue in Q4 2024?", None) is None


# --- node wiring (premise_fast_path, monkeypatched DB seam) -----------------

def _state(question: str, route: str = "vectorstore") -> dict:
    return {"original_question": question, "route": route,
            "documents": ["doc one"], "degraded_agents": [],
            "run_id": "t", "tenant_id": "default",
            "final_executive_report": "", "usage_in": 0, "usage_out": 0,
            "usage_total": 0, "llm_calls": 0}


def _patch_db(monkeypatch, periods=PERIODS, fail=False):
    import adaptive_rag as ar

    async def fake_db_call(fn, *a, **k):
        if fail:
            raise RuntimeError("db down")
        return periods
    monkeypatch.setattr(nodes, "_db_call", fake_db_call)


def test_node_fast_refuses_beyond_coverage_question(monkeypatch):
    import adaptive_rag as ar
    _patch_db(monkeypatch)
    out = asyncio.run(nodes.premise_fast_path(
        _state("What was Apple's revenue in Q4 2024?")))
    assert out["outcome"] == "verified_refusal"
    assert out["grounded"] is False
    assert "2024" in out["final_executive_report"]


def test_node_falls_through_on_past_period(monkeypatch):
    import adaptive_rag as ar
    _patch_db(monkeypatch)
    out = asyncio.run(nodes.premise_fast_path(
        _state("What was Apple's revenue in Q1 2023?")))
    assert out == {}, "ambiguous periods must reach the full pipeline"


def test_node_falls_through_on_db_error(monkeypatch):
    import adaptive_rag as ar
    _patch_db(monkeypatch, fail=True)
    out = asyncio.run(nodes.premise_fast_path(
        _state("What was Apple's revenue in Q4 2024?")))
    assert out == {}, "infrastructure failure must never fabricate a refusal"


def test_node_skips_non_vectorstore_routes(monkeypatch):
    import adaptive_rag as ar
    _patch_db(monkeypatch)
    out = asyncio.run(nodes.premise_fast_path(
        _state("What was Apple's revenue in Q4 2024?", route="general_knowledge")))
    assert out == {}








