"""Offline units for the baseline-battle instrument (no DB, no keys, no net).

The house rule: a measurement instrument is tested before its outputs are
quoted — the fabrication/citation/gold checks and the statistics this script
produces are the claims the comparison report will make. Mirrors the
test-the-instrument discipline of test_receipt.py / test_units.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

import plain_rag_baseline as prb  # noqa: E402


# --- statistics -------------------------------------------------------------

def test_wilson_centered_interval():
    lo, hi = prb.wilson(5, 10)
    assert lo is not None and hi is not None
    assert lo < 0.5 < hi
    assert abs(lo - 0.2366) < 0.01 and abs(hi - 0.7634) < 0.01


def test_wilson_degenerate_cases():
    assert prb.wilson(0, 0) == (None, None)      # never a fake 100%
    lo, hi = prb.wilson(5, 5)
    assert lo > 0.5 and hi <= 1.0                # perfect score stays honest


# --- figure extraction & the symmetric fabrication check --------------------

def test_extract_figures_money_and_pct():
    figs = prb.extract_figures("Revenue was $89,498 million, EPS $2.27, up 25%.")
    kinds = [f["kind"] for f in figs]
    assert kinds == ["money", "money", "pct"]
    assert figs[0]["value"] == pytest.approx(89_498 * 1e6)
    assert figs[1]["value"] == pytest.approx(2.27)
    assert figs[2]["value"] == pytest.approx(25.0)


def test_figure_containment_verbatim_and_cross_scale():
    evd = ["Total net sales :: Q4-2023=89,498 | (in millions)"]
    assert prb.figure_in_evidence({"text": "$89,498", "kind": "money",
                                   "value": 89498.0}, evd)
    # "$89.5 billion" is a RENDERING of 89,498 millions — not a lie
    assert prb.figure_in_evidence({"text": "$89.5 billion", "kind": "money",
                                   "value": 89.5e9}, evd)


def test_fabrication_events_flag_absent_and_derived_figures():
    evd = ["Total net sales :: Q4-2023=89,498 | (in millions)"]
    # off-by-10K corruption (the X07 class) — flagged
    evts = prb.fabrication_events("Sales were $99,498 million [1].", evd)
    assert len(evts) == 1 and evts[0]["figure"] == "$99,498 million"
    # a derived sum the evidence never prints — flagged on BOTH arms
    # (documented symmetric behavior, stated in the report)
    evts2 = prb.fabrication_events("Combined they made $129,609 million.", evd)
    assert len(evts2) == 1


def test_no_fabrication_when_evidence_covers_figures():
    evd = ["Total net sales :: Q4-2023=89,498 | (in millions)",
           "NET INCOME 22,956"]
    evts = prb.fabrication_events(
        "Apple reported revenue of $89,498 million [1] and net income of "
        "$22,956 million [2].", evd)
    assert evts == []


# --- refusal & citation analogs ---------------------------------------------

def test_detect_refusal_family():
    assert prb.detect_refusal("")
    assert prb.detect_refusal("The provided context does not contain "
                              "Apple's Q4 2022 revenue.")
    assert prb.detect_refusal("I cannot find the automotive revenue figure "
                              "in the provided excerpts.")
    assert not prb.detect_refusal("Apple reported revenue of $89,498 "
                                  "million [1].")


def test_citation_bounds_full_and_half_width():
    answer = "A [1], B [8], C [9], D 【12】."
    assert prb.check_citation_bounds(answer, k=8) == [9, 12]
    assert prb.check_citation_bounds("clean [1] [3]", k=8) == []


# --- quota-hint parsing (the self-pacing input) ------------------------------

def test_parse_quota_hint_forms():
    assert prb.parse_quota_hint("Please try again in 10m44.544s.") == \
        pytest.approx(644.544)
    assert prb.parse_quota_hint("Please try again in 31s") == 31.0
    assert prb.parse_quota_hint("Rate limit reached. Retry in 2m 13s") == \
        pytest.approx(133.0)
    assert prb.parse_quota_hint("no hint here") == 0.0


# --- subset selection & the frozen 20 ---------------------------------------

def test_select_subset_fails_loud_on_unknown_ids():
    battery = [{"id": "A01", "q": "x"}, {"id": "Z9", "q": "y"}]
    assert len(prb.select_subset(battery, ["A01"])) == 1
    assert prb.select_subset(battery, None) == battery
    with pytest.raises(SystemExit):
        prb.select_subset(battery, ["A01", "NOPE"])


def test_frozen_subset_exists_and_is_stratified():
    """The owner-frozen 20 (docs/PLAN_baseline_battle.md): ids exist in the
    registered battery, strata 10/6/4, and C06 stays OUT (its EPS answer
    would be CORRECT from the corpus — not a must-refuse question)."""
    battery = {q["id"]: q for q in prb.load_battery()}
    missing = [i for i in prb.SUBSET_20 if i not in battery]
    assert not missing
    strata = {}
    for i in prb.SUBSET_20:
        strata[prb.STRATUM_OF[battery[i]["class"]]] = \
            strata.get(prb.STRATUM_OF[battery[i]["class"]], 0) + 1
    assert strata == {"covered": 10, "uncovered": 6, "wrong": 4}
    assert "C06" not in prb.SUBSET_20


# --- gold figures from the fact store (never from memory) -------------------

def test_gold_map_and_hit_paths():
    rows = [{"company": "Apple", "metric_key": "revenue",
             "period": "Q4-2023", "value_raw": "89498",
             "value_usd": 89498000000.0, "label": "Total net sales"}]
    gm = prb.gold_map_from_fact_rows(rows)
    assert gm[("Apple", "revenue", "Q4-2023")]["value_raw"] == "89498"
    hit = prb.gold_hit("Apple reported revenue of $89,498 million [1].",
                       [["Apple", "revenue", "Q4-2023"]], gm)
    assert hit is True
    assert prb.gold_hit("About $89.5 billion in sales.",
                        [["Apple", "revenue", "Q4-2023"]], gm) is True
    assert prb.gold_hit("Sales were $99,498 million.",
                        [["Apple", "revenue", "Q4-2023"]], gm) is False
    assert prb.gold_hit("anything", [], gm) is None       # no gold triples


# --- scoring fields & the flush contract ------------------------------------

def _q(triples=None):
    return {"id": "A01", "q": "q?", "class": "in_coverage_exact",
            "expect_triples": triples or []}


def test_scored_fields_refusal_and_answer():
    refused = prb._scored_fields("cannot find it", [], 8,
                                 {"in": 10, "out": 5}, 0.4, _q())
    assert refused["outcome"] == "verified_refusal"
    assert refused["grounded"] is False          # honest: no audit exists
    assert refused["fabrication_events"] == []
    rows = [{"company": "Apple", "metric_key": "revenue", "period": "Q4-2023",
             "value_raw": "89498", "value_usd": 89498000000.0,
             "label": "Total net sales"}]
    gm = prb.gold_map_from_fact_rows(rows)
    answered = prb._scored_fields(
        "Apple reported revenue of $89,498 million [1].", ["89,498"], 8,
        {"in": 100, "out": 30}, 1.1, _q([["Apple", "revenue", "Q4-2023"]]), gm)
    assert answered["outcome"] == "vectorstore"
    assert answered["gold_hit"] is True
    assert answered["fabrication_events"] == []


def test_append_flushes_per_question(tmp_path):
    """The ADR-022 capture fix, locked: every question's row hits the disk
    before the next question starts — a kill loses nothing."""
    out = tmp_path / "rows.jsonl"
    prb._append(out, {"id": "A01", "n": 1})
    with out.open(encoding="utf-8") as fh:          # readable mid-run
        assert len(fh.readlines()) == 1
    prb._append(out, {"id": "A02", "n": 2})
    rows = [json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == ["A01", "A02"]
