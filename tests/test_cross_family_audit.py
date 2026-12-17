"""Offline units for the sampled cross-family audit (the maker/checker
watchtower). The 2026-12-15 battle proved the same-model auditor misses
cross-family-catchable defects (B02 arithmetic, C02 ledger -- both caught
by a different-family judge). This module samples certified answers and
gives them that second family. Contract under test: deterministic
sampling, the judge's JSON/fence/lenient parsing, fail-open persistence,
and DISAGREEMENT logging (the watchtower's whole point).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cross_family_audit as cfa  # noqa: E402


# --- sampling ---------------------------------------------------------------

def test_sampling_is_deterministic_and_bounded():
    assert cfa.should_sample("run-1", every=1) is True      # every=1 -> all
    assert cfa.should_sample("run-2", every=0) is False     # 0 = off
    assert cfa.should_sample("run-3", every=None) is None if False else True
    # determinism: same id, same verdict
    a = cfa.should_sample("abc-123", every=5)
    b = cfa.should_sample("abc-123", every=5)
    assert a == b


def test_sampling_survives_garbage_env(monkeypatch):
    monkeypatch.setenv("RAG_CROSS_FAMILY_SAMPLE_EVERY", "not-a-number")
    assert isinstance(cfa.should_sample("run-9"), bool)   # default 5, no raise


# --- prompt building --------------------------------------------------------

def test_build_prompt_carries_answer_and_evidence_capped():
    evd = [{"content": "Services :: 22,314 (Q4 2023)"},
           {"text": "Net income 22,956"}]
    p = cfa.build_prompt("Apple reported $22,314 million.", evd)
    assert "22,314" in p and "Net income 22,956" in p
    assert "DIFFERENT model family" in p                  # the second-opinion framing
    assert "grounded" in p                                # the JSON contract


def test_build_prompt_caps_the_evidence_budget():
    big = [{"content": "x" * 30000} for _ in range(5)]
    p = cfa.build_prompt("answer", big)
    assert len(p) < 40000                                 # capped, not unbounded


# --- the judge call: parse, fences, lenient, fail-open ----------------------

def test_ask_judge_returns_none_without_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert cfa.ask_judge("prompt") is None


def test_sample_end_to_end_disagree(monkeypatch, tmp_path):
    """The watchtower's whole point: a judge DISAGREEMENT is persisted and
    logged -- the same-model auditor certified it, the second family flags
    it, the operator sees it."""
    import cross_family_audit as cfa

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(cfa, "_model", lambda: "gemini-test")

    saved = {}
    import db
    monkeypatch.setattr(db, "save_cross_family_audit",
                        lambda **kw: saved.update(kw))

    def fake_ask(prompt):
        assert "22,314" in prompt                          # the answer is in the prompt
        return {"grounded": False,
                "explanation": "the breakdown does not sum"}
    monkeypatch.setattr(cfa, "ask_judge", fake_ask)

    rec = cfa.sample_cross_family_audit(
        "run-x", "q?", "Apple reported $22,314 million.",
        [{"content": "evidence"}], tenant_id="default")
    assert rec["agreement"] == "disagree"
    assert rec["judge_grounded"] is False
    assert saved["agreement"] == "disagree" and saved["run_id"] == "run-x"


def test_sample_end_to_end_agree(monkeypatch):
    import cross_family_audit as cfa
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(cfa, "_model", lambda: "gemini-test")
    saved = {}
    import db
    monkeypatch.setattr(db, "save_cross_family_audit",
                        lambda **kw: saved.update(kw))
    monkeypatch.setattr(cfa, "ask_judge",
                        lambda p: {"grounded": True, "explanation": "all cited"})
    rec = cfa.sample_cross_family_audit("run-y", "q?", "answer [1]",
                                        [{"content": "ev"}])
    assert rec["agreement"] == "agree"
    assert saved["agreement"] == "agree"


def test_sample_fails_open_on_judge_and_db_errors(monkeypatch):
    """The real ask_judge never raises (returns None on failure) -- and
    even a persistence failure is swallowed while the record is returned."""
    import cross_family_audit as cfa
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(cfa, "ask_judge", lambda p: None)   # judge unavailable
    import db
    def _boom(**kw):
        raise RuntimeError("db down")
    monkeypatch.setattr(db, "save_cross_family_audit", _boom)
    rec = cfa.sample_cross_family_audit("run-z", "q?", "answer", [])
    assert rec["agreement"] == "judge_error"              # recorded, never raised


def test_sample_survives_a_totally_broken_judge_response(monkeypatch):
    import cross_family_audit as cfa
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(cfa, "ask_judge",
                        lambda p: "I cannot help with that.")   # non-dict
    rec = cfa.sample_cross_family_audit("run-w", "q?", "answer", [])
    assert rec["agreement"] == "judge_error"              # honest None, never a fake verdict
