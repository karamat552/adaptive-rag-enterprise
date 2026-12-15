"""Offline units for the 6th deterministic gate (draft-internal arithmetic).

The gate was born from a live catch (2026-12-15): a CERTIFIED brief
asserted "sales $20,630M + credits $433M comprised the total $21,563M" --
a $500M self-contradiction that every evidence-facing gate missed, because
each figure IS in the evidence. These tests lock the gate's contract:
conservative cues, decline-to-judge everywhere else, 0.5% tolerance,
percentages never operands.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gates_arithmetic import check_breakdown_sums  # noqa: E402


# --- the live case ----------------------------------------------------------

def test_the_live_b02_contradiction_is_caught():
    draft = ("Tesla's automotive revenue in Q4 2023 was $21,563 million. "
             "Automotive sales of $20,630 million plus automotive regulatory "
             "credits of $433 million comprised the total automotive revenue "
             "of $21,563 million in Q4 2023.")
    finds = check_breakdown_sums(draft)
    assert len(finds) == 1
    f = finds[0]
    assert f["components"] == ["$20,630 million", "$433 million"]
    assert f["claimed_total"] == "$21,563 million"
    assert abs(f["computed_total"] - 21_063_000_000) < 1
    assert f["gap_pct"] > 2.0            # ~2.3%, far beyond rounding


def test_a_breakdown_that_sums_passes():
    draft = ("Automotive sales of $21,130 million plus automotive regulatory "
             "credits of $433 million comprised the total automotive revenue "
             "of $21,563 million in Q4 2023.")
    assert check_breakdown_sums(draft) == []


def test_rounding_within_tolerance_passes():
    # components print-rounded: 89.5 + 22.9 = 112.4 vs total 112.5 -> 0.09%
    draft = ("Product revenue of $89.5 million and services revenue of "
             "$22.9 million comprised the total of $112.5 million.")
    assert check_breakdown_sums(draft) == []


# --- decline-to-judge (never a guess) ---------------------------------------

def test_no_cue_means_no_check():
    draft = ("Apple reported revenue of $89,498 million and net income of "
             "$22,956 million in Q4 2023.")
    assert check_breakdown_sums(draft) == []


def test_one_component_is_not_a_breakdown():
    draft = ("Automotive revenue of $21,563 million comprised the total "
             "revenue of $21,563 million.")
    assert check_breakdown_sums(draft) == []


def test_no_total_after_the_cue_declines():
    draft = ("Costs fell from $5 million to $3 million, a combined total "
             "achievement for the team.")
    assert check_breakdown_sums(draft) == []


def test_percentages_never_enter_the_sum():
    # 2 money components + a percentage AFTER the cue: the % is not money,
    # so there is no total after the cue -> decline-to-judge entirely.
    draft = ("Revenue of $40,111 million and net income of $14,017 million, "
             "an increase of 25%.")
    assert check_breakdown_sums(draft) == []


def test_totaling_is_deliberately_not_a_cue():
    # "totaling" is sum-vs-result ambiguous ("totaling a $2M saving") --
    # a documented declined cue, never a false-positive factory.
    draft = ("Costs fell from $5 million to $3 million, totaling a $2 million "
             "saving for the quarter.")
    assert check_breakdown_sums(draft) == []


# --- robustness -------------------------------------------------------------

def test_only_the_offending_sentence_fires():
    draft = ("Clean sentence one reports $10 million here. "
             "Sales of $1,000 million plus services of $500 million comprised "
             "the total of $2,000 million, which is wrong. "
             "Another clean sentence with $7 million.")
    finds = check_breakdown_sums(draft)
    assert len(finds) == 1
    assert "1,000" in finds[0]["sentence"]


def test_full_width_citations_do_not_break_parsing():
    draft = ("Sales of $20,630 million plus credits of $433 million comprised "
             "the total automotive revenue of $21,563 million\u301014\u3011.")
    assert len(check_breakdown_sums(draft)) == 1


def test_empty_and_none_are_safe():
    assert check_breakdown_sums("") == []
    assert check_breakdown_sums(None) == []


def test_three_components_sum_checked():
    draft = ("Product sales of $100 million, services of $30 million and "
             "other of $5 million comprised the total revenue of $200 million.")
    finds = check_breakdown_sums(draft)
    assert len(finds) == 1
    assert finds[0]["computed_total"] == 135_000_000
