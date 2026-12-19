"""The deterministic gates -- extracted verbatim from adaptive_rag.py
(the module split, GAP_ANALYSIS #9, cluster 1 of 5).

EVERY function here is pure: regex + dicts in, findings out. No LLM, no
DB, no settings, no state -- the gates judge text and evidence only,
which is why they are the safest code to leave the monolith first. The
cluster: the scale engine, the growth-direction gate, the XBRL
crosscheck, the contradiction detector, the claim splitter, the citation
pre-audit and the deterministic sources ledger.

adaptive_rag.py imports every name below (the compatibility facade) --
existing "from adaptive_rag import X" calls keep working unchanged.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("Gates")

# The covered-company vocabulary (shared with detect_company_scope in
# adaptive_rag.py via the facade import -- one source of truth).
KNOWN_COMPANIES = ("tesla", "apple", "meta")



_CITE_RE = re.compile(r"\[(\d{1,3})\]|[\u3010\uff3b](\d{1,3})[\u3011\uff3d]")

# ===========================================================================
# 4c. UNIT & SCALE ASSERTION ENGINE (roadmap #3 — zero LLM tokens)
# ===========================================================================
# The most catastrophic financial hallucination class is not a wrong number
# but a right number at the wrong scale: "$40.111 billion" for a table that
# says "(in millions)" is a 1000× lie that reads fluently. Table chunks
# (Phase B) carry their units declaration verbatim — this engine parses it
# and cross-checks every drafted money figure against the evidence scale.
_UNITS_DECL_RE = re.compile(
    r"\(\s*\$?\s*in\s+(millions?|thousands?|billions?)"
    r"(?:[^)]{0,120}?(per[- ]share|per share)[^)]{0,40})?[)]", re.IGNORECASE)
_DOLLAR_SCALE_RE = re.compile(
    r"\$\s*(\d{1,3}(?:,\d{3})*(?:\.\d+)?)\s*(billion|million|thousand|bn|mm|bn\b|m\b|b\b|k\b)?",
    re.IGNORECASE)
_UNIT_SCALE = {"thousand": 1e3, "millions": 1e6, "million": 1e6, "billion": 1e9,
               "billions": 1e9, "thousands": 1e3, "bn": 1e9, "mm": 1e6,
               "b": 1e9, "m": 1e6, "k": 1e3}


def parse_declared_units(evidence_text: str) -> Dict[str, Any]:
    """Extracts the table's units declaration: {'money_scale': 1e6,
    'per_share_exception': True} from '(in millions, except percentages and
    per share data)'. money_scale=None when no declaration found (prose
    chunks / pre-2.1 evidence) — the engine then declines to judge, which is
    NOT a pass: claims over undeclared-scale evidence are simply not
    scale-assertable and must rely on the audit + hash chain."""
    m = _UNITS_DECL_RE.search(evidence_text)
    if not m:
        return {"money_scale": None, "per_share_exception": False}
    scale_word = (m.group(1) or "").lower()
    return {"money_scale": _UNIT_SCALE.get(scale_word.rstrip("s"), None)
            or _UNIT_SCALE.get(scale_word, None),
            "per_share_exception": bool(m.group(2))}


# Derived-metric contexts: margins, growth rates, ratios, yields — figures
# computed FROM verified operands rather than quotable from any table row.
# The scale/XBRL gates check RECONSTRUCTABILITY against source figures; a
# ratio is by construction absent from every reconstructable set, so judging
# it is a guaranteed false rejection (live: 'Tesla operating margin' refused
# 2026-09-05; both consult models flagged it independently). The LLM audit
# owns the arithmetic; the gates own the operands.
_DERIVED_CONTEXT_RE = re.compile(
    r"\b(margin|margins|ratio|percentage of|as a (?:percent|share) of|"
    r"growth rate|yield|run[- ]rate|per share (?:basis|of)|"
    r"year[- ]over[- ]year (?:change|growth)|up (?:from|by)|down (?:from|by)|"
    r"declined by|grew by|increased by|decreased by)\b", re.IGNORECASE)


def _is_derived_context(sentence: str) -> bool:
    """True when the sentence narrates a computed relation rather than a
    quotable figure. Percentages explicitly belong to derived space when
    a derived-word appears anywhere in the sentence."""
    return bool(_DERIVED_CONTEXT_RE.search(sentence))


def assert_claim_scales(draft: str,
                         evidence: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deterministic scale gate over the drafted answer's money figures.

    For each [n]-cited claim sentence, finds $-figures in the sentence and
    checks them against the units DECLARED by the cited evidence chunk:
      - a '$X billion' draft figure over 'in millions' evidence is asserted
        against the evidence's own $-figures — the claim's magnitude must be
        reconstructable from evidence values (exact, or evidence*1000 family
        when the draft explicitly re-scales, or a tolerance band for derived
        sums/margins of declared figures).
    Off-by-1000-class lies fail with the direction of error recorded.
    Pure function; the guard runs BEFORE the LLM audit (cheap, zero tokens)
    and its findings ride the result + receipt."""
    issues: List[Dict[str, Any]] = []
    # Scale asserted only over evidence with a declared money scale.
    scales = {}
    for i, ev in enumerate(evidence, 1):
        u = parse_declared_units(ev.get("content") or "")
        scales[i] = u["money_scale"]

    sentences = re.split(r"(?<=[.!?])\s+", draft)
    for sent in sentences:
        cited = {int(g) for g in
                 (m.group(1) or m.group(2)
                  for m in _CITE_RE.finditer(sent))
                 if g and str(g).isdigit()}
        cited = {n for n in cited if 1 <= n <= len(evidence)}
        if not cited:
            continue
        declared = [scales.get(n) for n in cited if scales.get(n)]
        if not declared:
            continue          # no scale-declaring evidence cited -> skip
        # Q2 false-positive lesson (2026-09-05, live): a cited sentence can
        # legitimately contain NON-period money figures — buyback
        # authorizations, market caps, guidance, cumulative program totals.
        # Those are not reconstructable from quarterly comparative rows and
        # MUST NOT be judged by the scale gate. Scope judgment to figures in
        # PERIOD-METRIC contexts only: a fiscal-period anchor in the sentence
        # (Q4 2023, fiscal year...) or a comparative/revenue/income metric
        # word. Authorization/market-cap/cumulative language is skipped.
        low = sent.lower()
        if _is_derived_context(sent):
            continue          # margins/ratios/growth — derived from operands,
                              # never reconstructable; the audit owns the math
        if re.search(r"\b(authorization|authorized|buyback|share[- ]repurchase|"
                     r"market cap|guidance|outlook|cumulative|program to date|"
                     r"since 20\d\d)\b", low):
            continue
        has_period_anchor = bool(re.search(
            r"\b(q[1-4]\s*(fiscal\s*)?20\d\d|fiscal (?:year|quarter)|"
            r"(?:three|four) months|year[- ]over[- ]year|20\d\d (?:quarter|fiscal)|"
            r"q4[\s\-]2023)\b", low))
        has_metric_word = bool(_GROWTH_METRIC_RE.search(low))
        if not (has_period_anchor or has_metric_word):
            continue          # free-floating figure, no period/metric context -> judge not
        scale = max(declared)
        for m in _DOLLAR_SCALE_RE.finditer(sent):
            raw = m.group(1)
            suffix = (m.group(2) or "").strip().lower()
            value = float(raw.replace(",", ""))
            claimed = value * _UNIT_SCALE.get(suffix, 1.0)
            # Reconstructability set: every evidence figure in BOTH its raw
            # table-unit form ('21,563' quoted verbatim as $21,563) and its
            # declared-scale form ($21,563 in-millions == $21.6 billion), plus
            # pairwise sums (totals cited via member rows). A claim consistent
            # with ANY passes; anything else is a scale lie. There is
            # deliberately NO freestanding x1000 branch: '$21,563 billion'
            # over an in-millions table is 1000x every reconstructable value
            # — that IS the lie, not a legitimate re-rendering.
            # Live-run hardening (2026-09): the pairwise loop once appended
            # into the SAME list it was iterating -> MemoryError on real
            # 40-figure chunks. Base set frozen + capped + de-duplicated;
            # sums built into a separate list. O(n^2) with n<=40 is trivial.
            raw_vals: List[float] = []
            ev_scaled: List[float] = []
            for n in cited:
                ev_text = evidence[n - 1].get("content") or ""
                for em in _DOLLAR_SCALE_RE.finditer(ev_text):
                    v = float(em.group(1).replace(",", "")) * _UNIT_SCALE.get(
                        (em.group(2) or "").strip().lower(), 1.0)
                    raw_vals.append(v)
                for raw_num in re.findall(
                        r"(?<![\d.,])(\d{1,3}(?:,\d{3})+)(?![\d,])", ev_text):
                    # comma-grouped integers in a declared-scale table are
                    # table-unit figures: '21,563' means $21,563 (raw) or
                    # $21,563 * scale (declared) — BOTH are quotable.
                    r = float(raw_num.replace(",", ""))
                    raw_vals.append(r)
                    ev_scaled.append(r * scale)
            # Cap each FORM separately: raw table-units and declared-scale
            # renderings must both survive (a joint cap on the sorted set
            # would keep only the 40 smallest raw values and drop every
            # scaled form — live-run lesson from the dense-chunk regression).
            raw_u: List[float] = sorted(set(raw_vals))[:40]
            scaled_u: List[float] = sorted(set(ev_scaled))[:40]
            base: List[float] = raw_u + scaled_u
            candidates: List[float] = list(base)
            for i in range(len(base)):
                for j in range(i + 1, len(base)):
                    candidates.append(base[i] + base[j])
            ok = any(
                claimed == ev or
                abs(claimed - ev) / max(abs(ev), 1e-9) <= 0.02
                for ev in candidates)
            if ok:
                continue
            nearest = min(candidates, key=lambda v: abs(v - claimed))
            ratio = (claimed / nearest) if nearest else float("inf")
            issues.append({
                "claim_sentence": sent.strip()[:120],
                "claimed": claimed, "nearest_evidence": nearest,
                "ratio": round(ratio, 2),
                "suspected": ("off-by-1000 (millions vs billions)"
                              if 900 < ratio < 1100 or 0.0009 < ratio < 0.0011
                              else "scale mismatch"),
                "citations": sorted(cited),
            })
    return issues


# ===========================================================================
# 4d. INTRA-FILING GROWTH-CLAIM CONSISTENCY (roadmap #4 — zero LLM tokens)
# ===========================================================================
# Phase B's header-contexted tables put the comparative columns on every row:
# 'Total automotive revenues :: Q4-2022=21,307 | Q4-2023=21,563 | YoY=1%'.
# This engine checks the DRAFT's growth DIRECTION claims against those same
# comparative pairs — 'revenue grew 25%' over evidence showing 21,307 ->
# 21,563 is a lie about the company's own numbers, and no LLM is needed to
# see it. Magnitude checks stay with the LLM audit (legitimate re-basings and
# restatements make naive percent math false-positive-prone — the consult
# models' ASC-250 warning); DIRECTION is the deterministic half.
_GROWTH_CLAIM_RE = re.compile(
    r"(\w[\w\s,&-]{0,40}?)\s+(grew|declined|decreased|increased|fell|rose|"
    r"dropped|shrank|expanded|contracted)\s+(?:by\s+)?(\d{1,3}(?:\.\d+)?)\s*(?:%|percent)",
    re.IGNORECASE)
_GROWTH_METRIC_RE = re.compile(
    r"\b(revenue|revenues|sales|income|earnings|margin|cash flow|net sales|"
    r"profit|headcount|debt)\b", re.IGNORECASE)
_COMPARATIVE_RE = re.compile(
    r"([A-Za-z][\w\s,&()-]{0,60}?)\s*::\s*[^=]*Q4-2022=(\-?\$?[\d,.]+)\s*\|"
    r"[^=]*Q4-2023=(\-?\$?[\d,.]+)", re.IGNORECASE)


def find_comparative_pairs(evidence: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extracts (label, prior, current) comparative pairs from cited
    evidence — the company's own YoY columns. Only Phase-B pair-line rows
    parse; grid-only balance sheets contribute nothing (decline-to-judge)."""
    pairs: List[Dict[str, Any]] = []
    for ev in evidence:
        for m in _COMPARATIVE_RE.finditer(ev.get("content") or ""):
            label = m.group(1).strip().lower()
            try:
                prior = float(m.group(2).replace(",", "").replace("$", ""))
                current = float(m.group(3).replace(",", "").replace("$", ""))
            except ValueError:
                continue
            pairs.append({"label": label, "prior": prior, "current": current,
                          "source": ev.get("source"), "page": ev.get("page")})
    return pairs


def check_growth_claims(draft: str,
                        evidence: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deterministic direction check: every 'X grew/declined N%' claim in the
    draft must agree in DIRECTION with at least one comparative pair for a
    matching metric label in the cited evidence. Claim about a metric with
    NO matching pair = decline-to-judge (no finding). Claim whose matching
    pair moves the OPPOSITE way = hard fail with the pair recorded.
    Zero LLM tokens; runs pre-audit."""
    pairs = find_comparative_pairs(evidence)
    if not pairs:
        return []
    issues: List[Dict[str, Any]] = []
    for m in _GROWTH_CLAIM_RE.finditer(draft):
        subject, verb, pct = m.group(1), m.group(2).lower(), float(m.group(3))
        claimed_up = verb in ("grew", "increased", "rose", "expanded")
        if not _GROWTH_METRIC_RE.search(subject):
            continue
        metric_word = _GROWTH_METRIC_RE.search(subject).group(0).lower()
        matching = [p for p in pairs if metric_word in p["label"]
                    or metric_word.rstrip("s") in p["label"]]
        if not matching:
            continue          # no comparative pair for this metric -> judge not
        # A claim is consistent if ANY matching pair agrees in direction.
        if any((p["current"] > p["prior"]) == claimed_up for p in matching):
            continue
        witness = matching[0]
        issues.append({
            "claim": m.group(0)[:120],
            "claimed_direction": "up" if claimed_up else "down",
            "evidence_direction": "up" if witness["current"] > witness["prior"] else "down",
            "witness_pair": {"label": witness["label"],
                             "prior": witness["prior"],
                             "current": witness["current"]},
            "source": witness["source"], "page": witness["page"],
        })
    return issues


# ===========================================================================
# 4e. XBRL FIGURE CROSSCHECK (roadmap #5 / ADR-011 — zero LLM tokens)
# ===========================================================================
# SEC-published structured facts (synced by scripts/xbrl.py) are the
# strongest ground truth that exists. This gate compares drafted
# CONSOLIDATED figures against them. Curated-concept only: anything we
# cannot name precisely (segment revenue, 'AI investments') is
# decline-to-judge — a misattributed check is worse than none.
_XBRL_METRIC_HINTS = {
    "revenue": ("revenue", "revenues", "net sales", "total sales"),
    "net_income": ("net income", "profit", "earnings"),
    "eps_diluted": ("eps", "earnings per share", "diluted"),
}
# Figure-level OWNERSHIP anchors (live lessons 2026-09-06, Q3+Q8): the gate
# judged every $-figure in a metric-hinted SENTENCE against that one fact —
# 'revenue grew to $40.1B while total assets reached $229.6B' rejected the
# ASSETS figure against the revenue fact (false rejection), and '$2.27
# diluted EPS' was rejected against the ABSOLUTE net-income fact. Ownership
# must follow the FIGURE: nearest anchor term wins (decoys are metrics we
# hold NO facts for — judging them is guaranteed false-rejection territory;
# eps anchors own per-share figures because the facts carry no per-share
# dimension).
_XBRL_ANCHORS: Dict[str, re.Pattern[str]] = {
    "revenue": re.compile(
        r"\b(revenues?|net sales|total sales)\b", re.IGNORECASE),
    "net_income": re.compile(
        r"\b(net income|net earnings|profit|earnings(?!\s+per\s+share))\b",
        re.IGNORECASE),
    "eps_diluted": re.compile(
        r"\b(earnings per share|per share|per diluted share|eps)\b",
        re.IGNORECASE),
    "__decoy__": re.compile(
        r"\b(total assets|assets|cash(?: flow| and cash equivalents)?|"
        r"free cash flow|operating cash flow|debt|borrowings|"
        r"operating income|income from operations|operating expenses|"
        r"research and development|headcount|employees|"
        r"repurchases?|buybacks?|capital expenditures?|capex|"
        r"total liabilities|stockholders. equity|shareholders. equity)\b",
        re.IGNORECASE),
}
# Segment vocabulary (word-boundary regex, not substring: 'ads' as a substring
# would also hit 'downloads'; as a word it is Meta's ad business — the Q3
# iter-2 false reject (2026-09-06) was 'ad revenue' phrasing).
_SEGMENT_RE = re.compile(
    r"\b(products?|services?|advertising|ads?|apps?|labs?|automotive|energy|"
    r"segments?|iphone|family of apps|reality labs|other revenue|"
    r"other revenues)\b", re.IGNORECASE)
# Prior-period comparative clause (live lesson 2026-09-07): a figure that
# FOLLOWS 'up from'/'down from'/'from' is the prior period's value.
_PRIOR_CLAUSE_RE = re.compile(
    r"\b(?:up|down|grew|rose|fell|declined|increased|decreased|totaling)\s+"
    r"from\s+\$?[\d,.]+[^.]*$", re.IGNORECASE)
# Full-year scoping (live lesson 2026-09-07): FY claims vs quarterly facts.
_FULLYEAR_RE = re.compile(
    r"\b(full[- ]year|full year|fiscal year|twelve months|annual)\b",
    re.IGNORECASE)


def _figure_metric_owner(sent: str, pos: int) -> Optional[str]:
    """The metric whose anchor term is NEAREST the figure at `pos`
    ("__decoy__" for metrics the fact set cannot judge). Preceding anchors
    own short; following anchors carry the +15 prose penalty — the proven
    _nearest_family asymmetry."""
    best: Optional[Tuple[int, str]] = None
    for metric, pat in _XBRL_ANCHORS.items():
        for m in pat.finditer(sent):
            d = (pos - m.end()) if m.start() < pos else (m.start() - pos) + 15
            if best is None or d < best[0]:
                best = (d, metric)
    return best[1] if best else None
_XBRL_DOLLAR_RE = re.compile(
    r"\$\s*(\d{1,3}(?:,\d{3})*(?:\.\d+)?)\s*(billion|million|bn|mm|b\b|m\b)?",
    re.IGNORECASE)
# In-sentence year anchors: 'grew from $32.2B (2022) to $40.1B in 2023' —
# each figure binds to the year NEAREST it in the sentence (before it, else
# after it). The XBRL facts we carry are Q4-2023 only, so figures bound to
# any other year are declined (the LLM audit still owns them — the gate
# claims authority only for the period it holds truth for). Found live
# 2026-09-05: YoY comparison sentences legitimately contain BOTH years.
_YEAR_RE = re.compile(r"\b(20\d{2})\b")


_RESPECTIVELY_RE = re.compile(r"\brespectively\b", re.IGNORECASE)
# Clause boundaries: comma+conjunction or a transition phrase — NOT a bare
# comma ('in Q4 2023, up from $X' keeps the figure's year adjacent; a bare
# comma after a year token is punctuation, not attribution change).
_CLAUSE_SPLIT_RE = re.compile(
    r",\s*(?:up|down)\s+from\b|,\s*(?:and|while|whereas|but)\b|"
    r"\b(?:while|whereas|versus|compared (?:to|with))\b|"
    # bare 'and' starting a new clause: 'and rose/fell/grew/declined to'
    r"\band\s+(?:rose|fell|grew|declined|decreased|increased|dropped|"
    r"expanded|contracted)\b", re.IGNORECASE)


def _figure_year(sentence: str, pos: int) -> Optional[str]:
    """Year binding for a figure at char position `pos`. Nearest-token
    binding breaks on real YoY prose (live-found, white-whale 2026-09-05):
    'was $32,165M and $40,111M in Q4 2022 and Q4 2023, respectively' —
    the second figure inherits the FIRST year, and 'was $40,111M in Q4
    2023, up from $32,165M in Q4 2022' binds the current figure to 2022.
    Three ordered rules, all deterministic:
    1. RESPECTIVELY-LISTS: figures and year tokens map POSITIONALLY
       (1st figure->1st year, 2nd->2nd, ...).
    2. NEAREST-YEAR-ON-ITS-CLAUSE: clause boundaries are comma+conjunction
       or transition phrases (', up from', 'while', 'versus') — never a
       bare comma, which is punctuation inside one attribution unit.
    3. Un-anchored otherwise (None): the gate declines rather than guesses.
    """
    year_matches = list(_YEAR_RE.finditer(sentence))
    if not year_matches:
        return None
    # Rule 1: respectively-lists — positional pairing.
    if _RESPECTIVELY_RE.search(sentence):
        fig_positions = [m.start() for m in _XBRL_DOLLAR_RE.finditer(sentence)]
        if pos in fig_positions:
            idx = fig_positions.index(pos)
            if idx < len(year_matches):
                return year_matches[idx].group(1)
            return year_matches[-1].group(1)
    # Rule 2: nearest year within the figure's own clause segment.
    seg_start = 0
    for m in _CLAUSE_SPLIT_RE.finditer(sentence):
        if m.start() < pos:
            seg_start = m.end()
    seg_end = len(sentence)
    for m in _CLAUSE_SPLIT_RE.finditer(sentence):
        if m.start() >= pos:
            seg_end = m.start()
            break
    for m in year_matches:
        if seg_start <= m.start() < seg_end:
            return m.group(1)
    # No year token in this figure's clause: an adjacent clause's year does
    # NOT own it (that was the false-binding bug). Un-anchored.
    return None


def check_xbrl_figures(draft: str, evidence: List[Dict[str, Any]],
                       facts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """For each claim sentence citing evidence whose company+period matches
    an XBRL fact: every metric-hinted $-figure must reconstruct from the
    matching facts (exact, rounding, or re-scaled renderings). Mismatches
    fail with the official value recorded. Consolidated figures only — the
    concept map has no segment dimension, so claims mentioning segment names
    (products, services, apps, labs) are skipped entirely."""
    if not facts:
        return []
    # Index facts by (company, metric).
    # B.1.5 (ADR-017): a fact the three-way PDF reconciliation
    # DISCONFIRMED (confirmed_by_pdf=False — the fact-store sync ran and
    # found no agreeing PDF span) carries no reconciliation authority —
    # Gate 4 declines to judge against it (fail-closed: a possibly-
    # corrupt value must never be the reason a correct draft is
    # rejected). NULL (reconciler not yet run) keeps the legacy
    # behavior. The predicate is the FLAG, not the derivation label —
    # 'FY_minus_9mo' is the derived class in production vocabulary.
    fact_ix: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for f in facts:
        if f.get("confirmed_by_pdf") is False:
            continue
        fact_ix[(f["company"].lower(), f["metric"])] = f
    issues: List[Dict[str, Any]] = []
    sentences = re.split(r"(?<=[.!?])\s+", draft)
    for sent in sentences:
        low = sent.lower()
        if _is_derived_context(sent):
            continue          # ratios/percentages derived from operands —
                              # no XBRL fact can match a computed margin
        if _NON_GAAP_RE.search(sent):
            continue          # non-GAAP basis (live lesson 2026-09-06, NIM
                              # Q8 trace): the fact set is GAAP ground
                              # truth; a \$2.5B non-GAAP net income rejected
                              # against the \$7,928M GAAP gold was a
                              # basis-class false reject. Decline — the
                              # audit owns basis distinctions.
        cited = {int(g) for g in
                 (m.group(1) or m.group(2)
                  for m in _CITE_RE.finditer(sent)) if g and str(g).isdigit()}
        cited = {n for n in cited if 1 <= n <= len(evidence)}
        if not cited:
            continue
        if _SEGMENT_RE.search(sent):
            continue          # segment-level claim — no XBRL ground truth
        # Company attribution: from the SENTENCE'S OWN NAMED COMPANIES first
        # (live lesson 2026-09-07, white-whale trace): citing multi-company
        # evidence (the comparison question cites Apple AND Meta chunks)
        # made the gate judge EVERY company's facts against the sentence —
        # Meta's $40,111M revenue was rejected against APPLE's $22,956M
        # net-income gold (and the reverse). A sentence that names exactly
        # one company owns its figures; sentences naming none or several
        # fall back to the cited-evidence companies (the old behavior —
        # better than declining single-company questions with unnamed
        # subjects).
        named = [c for c, pat in _COMPANY_NAME_RE.items() if pat.search(sent)]
        if len(named) == 1:
            companies = {named[0]}
        else:
            companies = {(evidence[n - 1].get("company") or "").lower()
                         for n in cited}
        for comp in companies:
            for metric, hints in _XBRL_METRIC_HINTS.items():
                if not any(h in low for h in hints):
                    continue
                fact = fact_ix.get((comp, metric))
                if not fact:
                    continue      # company+metric has no fact -> judge not
                official = fact["value"]
                fact_year = (fact.get("period") or "").replace("Q4-", "")
                for m in _XBRL_DOLLAR_RE.finditer(sent):
                    # FIGURE-LEVEL METRIC ANCHORING (live lessons 2026-09-06,
                    # Q3 'Meta total revenue' + Q8 'Tesla diluted EPS'): a
                    # figure is judged ONLY against the metric whose anchor
                    # term is nearest to IT — never the sentence's overall
                    # hint. Fixes: assets figures judged against the revenue
                    # fact (false rejection); per-share EPS judged against
                    # the absolute net-income fact (units-class false
                    # rejection).
                    if _figure_metric_owner(sent, m.start()) != metric:
                        continue   # figure owned by another metric (or decoy)
                    # Year binding (live lesson above): a figure anchored to a
                    # year the facts don't cover is declined, never flagged.
                    fig_year = _figure_year(sent, m.start())
                    if fig_year is not None and fig_year != fact_year:
                        continue
                    # PRIOR-PERIOD COMPARATIVE DECLINE (live lesson
                    # 2026-09-07, NIM Q3 trace): '$40,111 million, up from
                    # $32,165 million' — the from-clause figure is the PRIOR
                    # year's value, not a Q4-2023 claim; rejecting it against
                    # the current-year fact was a false reject. Mirrors the
                    # detector's transition-pair rule.
                    if _PRIOR_CLAUSE_RE.search(sent[:m.start()]):
                        continue
                    # FULL-YEAR DECLINE (live lesson 2026-09-07, NIM Q3
                    # trace): 'full-year revenue reached $134,902' judged
                    # against the Q4-2023 fact was a false reject — the fact
                    # set holds quarterly truth only; FY claims are declined.
                    if _FULLYEAR_RE.search(sent):
                        continue
                    raw = m.group(1)
                    suffix = (m.group(2) or "").strip().lower()
                    claimed = float(raw.replace(",", "")) * \
                        {"billion": 1e9, "million": 1e6, "bn": 1e9,
                         "mm": 1e6, "b": 1e9, "m": 1e6}.get(suffix, 1.0)
                    # Reconstructable renderings of the official fact.
                    ok = (claimed == official
                          or abs(claimed - official) / max(abs(official), 1e-9) <= 0.02
                          or abs(claimed - official / 1e6) / max(official / 1e6, 1e-9) <= 0.02
                          or abs(claimed - official / 1e9) / max(official / 1e9, 1e-9) <= 0.02)
                    if ok:
                        continue
                    issues.append({
                        "claim_sentence": sent.strip()[:120],
                        "metric": metric, "company": comp,
                        "claimed": claimed, "official": official,
                        "official_unit": fact.get("unit"),
                        "derivation": fact.get("derivation"),
                        "citations": sorted(cited),
                    })
                # no 'break' — figure-level ownership (2026-09-06) makes
                # per-metric judgment safe in multi-metric sentences; the
                # sentence-level one-metric limit once forced assets
                # figures into revenue judgments (the Q3 false reject).
    return issues



# ===========================================================================
# 4b. DETERMINISTIC CONTRADICTION DETECTION (Phase C — zero LLM tokens)
# ===========================================================================
# Cross-specialist comparison space. A contradiction is only meaningful when
# BOTH figures are (a) the same metric family, (b) same company, (c) same
# period; anything else is two different facts, not a conflict.
_METRIC_FAMILIES: Dict[str, Tuple[str, ...]] = {
    "revenue": ("revenue", "revenues", "net sales", "sales", "total revenue",
                "total revenues", "top line", "automotive revenues",
                "advertising revenue", "products revenue", "services revenue",
                "segment revenue"),
    "net_income": ("net income", "net profit", "profit", "earnings", "eps",
                   "earnings per share", "diluted eps", "income"),
    "margin": ("margin", "margins", "gross margin", "operating margin",
               "operating income"),
    "growth": ("growth", "grew", "increase", "increased", "declined",
               "decreased", "yoy", "year-over-year", "year over year"),
    "cash": ("cash flow", "free cash flow", "operating cash flow",
             "capex", "capital expenditure"),
    "cash_position": ("cash and cash equivalents", "cash and marketable",
                      "cash position", "cash, cash equivalents",
                      "total cash"),
    "headcount": ("headcount", "employees", "staff"),
    "debt": ("debt", "long-term debt", "borrowings"),
}

_FAMILY_RE = {fam: re.compile(r"\b(" + "|".join(
    re.escape(t) for t in terms) + r")\b", re.IGNORECASE)
    for fam, terms in _METRIC_FAMILIES.items()}

# Value spaces: percentages, money in $X.XXB/M/K shorthand, and large counts.
_PCT_RE = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*(?:%|percent)", re.IGNORECASE)
_MONEY_RE = re.compile(
    r"\$\s*(\d{1,3}(?:,\d{3})*(?:\.\d+)?)\s*(billion|b|million|m|thousand|k)?\b",
    re.IGNORECASE)
_COUNT_RE = re.compile(r"\b(\d{1,3}(?:,\d{3})+|\d{5,})\b")

_PERIODS: Dict[str, re.Pattern[str]] = {
    "Q4-2023": re.compile(r"\bq4[\s\-–—]*(?:fy\s*)?2023|fourth quarter.*2023|"
                          r"2023.*fourth quarter", re.IGNORECASE),
    "Q4-2022": re.compile(r"\bq4[\s\-–—]*(?:fy\s*)?2022|fourth quarter.*2022|"
                          r"2022.*fourth quarter", re.IGNORECASE),
    # FY periods (live lesson 2026-09-06, Q8 NIM trace): '$4.30 FY diluted
    # EPS' grouped with '$2.27 Q4 EPS' as one false conflict — full-year
    # figures are a distinct period family. 'twelve months/full year/
    # fiscal year ended X' binds FY; bare '(in) 2023' does NOT (ambiguous —
    # too broad would swallow quarterly sentences' figures into FY groups).
    "FY-2023": re.compile(r"\b(?:fy|fiscal year|full[- ]year|full year)"
                          r"[\s\-–—]*(?:ended[\s\-–—]*)?2023|"
                          r"twelve months ended.*2023|2023.*twelve months",
                          re.IGNORECASE),
    "FY-2022": re.compile(r"\b(?:fy|fiscal year|full[- ]year|full year)"
                          r"[\s\-–—]*(?:ended[\s\-–—]*)?2022|"
                          r"twelve months ended.*2022|2022.*twelve months",
                          re.IGNORECASE),
}
_PERIOD_RE = re.compile(r"\b(q[1-4])[\s\-–—]*(?:fy\s*)?(\d{4})\b|"
                        r"\b(fourth|first|second|third) quarter (\d{4})\b",
                        re.IGNORECASE)

_SCALE = {"billion": 1e9, "b": 1e9, "million": 1e6, "m": 1e6,
          "thousand": 1e3, "k": 1e3}


def _sig_digits(value: float, text: str) -> int:
    """Precision from the ORIGINAL text: 40.111 has 5, 40.1 has 3, 40111 has 5.
    Comparison happens at the coarser figure's precision — 91.7 vs 91.65 is a
    rounding, not a contradiction."""
    m = re.search(r"\d[\d,]*\.(\d+)", text)
    return len(m.group(1)) if m else 0


_DIRECTION_RE = re.compile(
    r"\b(grew|growth|increase[d]?|rose|up|higher|gained)\b", re.IGNORECASE)
_DECLINE_RE = re.compile(
    r"\b(decline[d]?|decrease[d]?|fell|down|lower|dropped|shrank)\b", re.IGNORECASE)


def _direction_of(sentence: str) -> Optional[int]:
    """+1 grew/rose, -1 declined/fell, None unstated. Direction words in the
    metric's own sentence carry the polarity ('grew 5%' vs 'declined 5%')."""
    if _DIRECTION_RE.search(sentence):
        return 1
    if _DECLINE_RE.search(sentence):
        return -1
    return None


_COMPANY_NAME_RE = {c: re.compile(rf"\b{c}\b", re.IGNORECASE)
                    for c in KNOWN_COMPANIES}
# Comparison-narration markers: a sentence with these and NO company name is
# structurally ambiguous ('revenue grew to $14B versus $40B in the quarter').
_MULTI_COMPANY_CONTEXT_RE = re.compile(
    r"\b(versus|vs\.?|compared to|comparison|respectively)\b", re.IGNORECASE)
# Accounting-basis marker (live lesson 2026-09-06): a non-GAAP figure and its
# GAAP twin are two bases of one metric, never one conflict.
_NON_GAAP_RE = re.compile(
    r"\bnon[- ]gaap\b|(?<!gaap )(?<!gaap)(?<!non[- ])\badjusted\b", re.IGNORECASE)
# Per-share marker (same lesson): EPS-style figures live in their own unit
# space so they can never group with absolute dollar figures.
_PER_SHARE_RE = re.compile(
    r"\b(per share|per diluted share|earnings per share|eps)\b", re.IGNORECASE)
# Non-family financial nouns (live lesson 2026-09-07): figures anchored to
# these belong to metric spaces the detector does not track — they are
# claimed decoys, declined at binding time rather than lent a sibling
# clause's family.
_DECOY_NOUN_RE = re.compile(
    r"\b(total assets|assets|total liabilities|liabilities|"
    r"stockholders.? equity|shareholders.? equity|total debt|"
    r"market capitalization|goodwill|inventory|deferred revenue)\b",
    re.IGNORECASE)


def _nearest_family(sentence: str, pos: int) -> Optional[str]:
    """Nearest-anchor metric binding with SEGMENT OWNERSHIP (live-found
    2026-09-05): multi-metric sentences ('net income grew from $4.652B
    while revenue grew to $40.1B') need each figure bound to its OWN
    metric. Three rules, learned from three failed simpler versions:
    1. SEGMENT OWNERSHIP: figures partition the sentence; a term only
       owns a figure if no OTHER figure lies between them.
    2. FAMILY PRIORITY: metric nouns (revenue/net_income/...) beat the
       growth family — direction verbs live INSIDE metric phrases
       ('net income GREW') and would otherwise steal every figure.
    3. PROSE ASYMMETRY: preceding terms own short ('revenue was $X');
       following terms carry a small penalty.
    """
    figure_spans = [m.span() for m in _MONEY_RE.finditer(sentence)]
    own_idx = next((i for i, (s, e) in enumerate(figure_spans)
                    if s <= pos <= e), None)
    # CLAUSE ownership (final rule, live-found 2026-09-05): conjunctions
    # ('while', 'whereas', 'and', 'but') start a NEW clause whose metric
    # subject owns ITS figures — 'net income grew from $4.652B while
    # revenue grew to $40.111B' must never let 'revenue' reach back across
    # the 'while' boundary. Positional distance alone cannot solve this
    # (three simpler rules failed before this one); the clause IS the
    # semantic segment financial prose uses.
    _CLAUSE_BREAK_RE = re.compile(
        r"\b(while|whereas|where|but|and yet|compared (?:to|with)|"
        r"versus|vs\.?)\b", re.IGNORECASE)
    clause_start = 0
    for m in _CLAUSE_BREAK_RE.finditer(sentence):
        if m.start() < pos:
            clause_start = m.end()
    clause_end = len(sentence)
    for m in _CLAUSE_BREAK_RE.finditer(sentence):
        if m.start() >= pos:
            clause_end = m.start()
            break
    best_noun: Optional[Tuple[int, str]] = None
    best_growth: Optional[int] = None
    for fam, pat in _FAMILY_RE.items():
        for m in pat.finditer(sentence):
            if not (clause_start <= m.start() < clause_end):
                continue          # belongs to a sibling clause — owns its figures
            if m.start() < pos:
                d = pos - m.end()
            else:
                d = (m.start() - pos) + 15
            if fam == "growth":
                if best_growth is None or d < best_growth:
                    best_growth = d
            elif best_noun is None or d < best_noun[0]:
                best_noun = (d, fam)
    if best_noun is not None:
        return best_noun[1]
    # No metric noun in THIS clause: the growth verb ('grew 201%') owns the
    # figure; if not even that, the sibling clauses can still lend theirs.
    if best_growth is not None:
        return "growth"
    # DECOY-NOUN DECLINE (live lesson 2026-09-07, day-3 trace): a clause
    # whose nearest noun is a NON-family financial term ('total assets
    # reached $229.6B' beside a cash_position clause) claims the figure
    # for a metric space we do not track — lending the sibling clause's
    # family manufactured ('cash_position', [76455000000.0, 229623000000.0]).
    # A claimed decoy is a decline, never a loan.
    if _DECOY_NOUN_RE.search(sentence[clause_start:clause_end]):
        return ""
    return None


def extract_metric_mentions(text: str, company: str) -> List[Dict[str, Any]]:
    """Pulls (family, value, unit, precision, period, company, direction)
    tuples from free specialist text. Pure; no LLM. Only figures anchored to
    a metric family term count — stray numbers (chunk indices, page refs)
    don't. COMPANY ATTRIBUTION is per-sentence: a sentence only attributes
    to companies it names; a sentence naming none inherits the caller's
    context company (the question's scope), so Apple's figures can never
    land in Meta's groups. Periods bind to the sentence/clause they appear
    in ('compared to $8B in Q4-2022' binds that figure to Q4-2022)."""
    mentions: List[Dict[str, Any]] = []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    for sent in sentences:
        # Consult-converged declines (3-model review, 2026-09-05), applied to
        # the raw sentence BEFORE extraction — each rule guards a live-caught
        # false-accusation class:
        low = sent.lower()
        # (a) ARITHMETIC TRANSCRIPTS: '(14,017-4,652)/4,652 = 2.012 = 201.2%'
        # is a visible DERIVATION, not three figures — parsing it creates a
        # 3-way conflict out of one correct calculation. Decline the whole
        # sentence (gemini/nemotron/flash-lite all ranked this #1).
        if re.search(r"\d[\d,.]*\s*[-+/]\s*[\d(].*?=", sent):
            continue
        sentence_fam = next((f for f, pat in _FAMILY_RE.items()
                             if pat.search(sent)), None)
        if sentence_fam is None:
            continue
        named = [c for c, pat in _COMPANY_NAME_RE.items() if pat.search(sent)]
        if len(named) > 1:
            # (c) MULTI-NAMED-COMPANY DECLINE (consult rule #3, live-caught:
            # 'Apple revenue reached $22,314M while Meta hit $40,111M' —
            # per-sentence attribution leaked Meta's total into Apple's
            # group). Attribution in shared comparison sentences is
            # unsalvageable; company=None NEVER votes in a conflict group.
            named = []
            companies = [None]
        elif named:
            companies = named
        elif _MULTI_COMPANY_CONTEXT_RE.search(sent):
            # Sentence names NO known company but mentions 'versus'/'compared
            # to' — ambiguous attribution. Such mentions stay citable but are
            # marked company=None: they NEVER vote in a conflict group
            # (guessing 'apple' here put Meta's $40B in Apple's group —
            # the benchmark comparison-question failure, 2026-09-04).
            companies = [None]
        else:
            companies = [company]
        period = next((p for p, pat in _PERIODS.items() if pat.search(sent)), None)
        direction = _direction_of(sent)
        # (b) TRANSITION-PAIR PERIOD BINDING (consult rule #2, live-caught:
        # 'Net income increased from $20,721 to $22,956' — prior/current in
        # one sentence, period=None for both -> self-conflict). A 'from A to
        # B' construction asserts a TEMPORAL VECTOR: bind the figures to
        # distinct relative periods so they can never share a group.
        transition = re.search(
            r"from\s+\$?([\d,]+(?:\.\d+)?)\s*[^,.]{0,30}?\s*to\s+\$?([\d,]+(?:\.\d+)?)",
            sent, re.IGNORECASE)
        transition_prior = transition and float(transition.group(1).replace(",", ""))
        transition_current = transition and float(transition.group(2).replace(",", ""))

        def _bind_period(span_text: str, after_pos: int) -> Optional[str]:
            """A figure's period is the nearest period mention AT or AFTER it
            (comparative clauses: '$10B, compared to $8B in Q4-2022' — the
            $8B belongs to Q4-2022, the $10B to the sentence's own period)."""
            tail = span_text[after_pos:]
            for p, pat in _PERIODS.items():
                if pat.search(tail):
                    return p
            return period

        def _add(value: float, unit: str, precision: int, pos: int) -> None:
            # Nearest-anchor family binding: each figure owns the family term
            # CLOSEST to it, falling back to the sentence's overall family.
            # "" is the DECOY-NOUN DECLINE (2026-09-07): the figure's clause
            # is anchored to a metric space we do not track — it must never
            # be lent a sibling clause's family.
            near = _nearest_family(sent, pos)
            if near == "":
                return
            fig_fam = near or sentence_fam
            # TRANSITION OVERRIDE: in a 'from A to B' sentence, equality with
            # the A endpoint binds RELATIVE_PRIOR, equality with B binds
            # RELATIVE_CURRENT — a prior/current pair must never share a
            # group (its two halves are ONE fact, not a conflict).
            fig_period = _bind_period(sent, pos)
            if transition and fig_period is None:
                if value == transition_prior:
                    fig_period = "RELATIVE_PRIOR"
                elif value == transition_current:
                    fig_period = "RELATIVE_CURRENT"
            for comp in companies:
                mentions.append({"family": fig_fam, "value": value, "unit": unit,
                                 "precision": precision,
                                 "period": fig_period,
                                 "company": comp, "direction": direction,
                                 "context": sent.strip()[:120]})

        for m in _MONEY_RE.finditer(sent):
            raw = m.group(1)
            scale = _SCALE.get((m.group(2) or "").lower(), 1.0)
            value = float(raw.replace(",", "")) * scale
            # PER-SHARE UNIT SPACE (live lesson 2026-09-06, Q8): '$2.27
            # diluted EPS' and '$7.9B net income' share family+period+unit
            # but not SCALE — grouping them manufactured a false conflict.
            # A per-share marker in the sentence puts $-figures in their own
            # unit space, mirroring the scale engine's per_share_exception.
            pshare = "$/share" if _PER_SHARE_RE.search(sent) else "$"
            _add(value, pshare, _sig_digits(value, raw), m.end())
        for m in _PCT_RE.finditer(sent):
            _add(float(m.group(1)), "%", _sig_digits(0, m.group(0)), m.end())
        if not _MONEY_RE.search(sent):
            for m in _COUNT_RE.finditer(sent):
                raw = m.group(1)
                if len(raw.replace(",", "")) >= 5:
                    _add(float(raw.replace(",", "")), "count", 0, m.end())
    return mentions


def detect_contradictions(
    mentions: List[Dict[str, Any]],
    rel_tol: float = 0.02,
    pct_abs_tol: float = 0.5,
) -> List[Dict[str, Any]]:
    """Groups mentions by (family, company, period, unit) and flags groups
    whose values disagree. Tolerance is space-aware (adversarial-review fix):
    - '$' and 'count' spaces: relative >2% AND beyond rounding slack.
    - '%' space: ABSOLUTE gap > pct_abs_tol percentage points (0.5pp = 50bps)
      — relative gaps on small margins (1.0% vs 1.03%) are noise, not conflict.
    Sign/direction conflicts ('grew 25%' vs 'declined 3%') are flagged via the
    polarity field even when magnitudes agree. Deterministic, zero LLM."""
    groups: Dict[Tuple[str, str, Optional[str], str, str], List[Dict[str, Any]]] = {}
    for mn in mentions:
        if mn.get("company") is None:
            continue      # ambiguous attribution never votes in a conflict group
        # GAAP / non-GAAP BASIS SPLIT (live lesson 2026-09-06, Q8 'Tesla
        # diluted EPS'): '$2.27 GAAP EPS' and '$0.71 non-GAAP EPS' are two
        # ACCOUNTING BASES of one metric, not a contradiction — mixing them
        # in one group manufactured the false conflict that refused the run.
        basis = "non_gaap" if _NON_GAAP_RE.search(mn.get("context", "")) else "gaap"
        key = (mn["family"], mn["company"], mn.get("period"), mn["unit"], basis)
        groups.setdefault(key, []).append(mn)

    contradictions: List[Dict[str, Any]] = []
    for (fam, comp, period, unit, basis), members in sorted(groups.items(), key=str):
        if len(members) < 2:
            continue
        values = [m["value"] for m in members]
        lo, hi = min(values), max(values)

        # Direction conflict: explicit opposite polarity on the same metric.
        dirs = {m.get("direction") for m in members if m.get("direction")}
        if len(dirs) == 2:
            contradictions.append({
                "family": fam, "company": comp, "period": period,
                "unit": unit, "values": sorted(values),
                "kind": "direction",
                "rel_gap": round((hi - lo) / max(abs(lo), abs(hi), 1e-9), 4),
                "contexts": [m["context"] for m in members][:4]})
            continue

        if unit == "%":
            if hi - lo > pct_abs_tol:      # absolute pp, not relative
                contradictions.append({
                    "family": fam, "company": comp, "period": period,
                    "unit": unit, "values": sorted(values), "kind": "value",
                    "rel_gap": round(hi - lo, 4),
                    "contexts": [m["context"] for m in members][:4]})
            continue

        if lo == 0:
            continue
        coarser = min(m["precision"] for m in members)
        slack = 0.5 * (10 ** -coarser) if coarser else 0.0
        rel_gap = (hi - lo) / max(abs(lo), abs(hi), 1e-9)
        if rel_gap > rel_tol and (hi - lo) > slack:
            contradictions.append({
                "family": fam, "company": comp, "period": period,
                "unit": unit, "values": sorted(values), "kind": "value",
                "rel_gap": round(rel_gap, 4),
                "contexts": [m["context"] for m in members][:4]})
    return contradictions


def extract_claims(draft: str, doc_count: int) -> List[Dict[str, Any]]:
    """Splits the audited draft into claim sentences with their inline citation
    indices (1-based, matching the Evidence [X] numbering). Claims with zero
    citations are recorded too — the receipt shows them as uncited, so a
    reviewer can see exactly which sentences rest on no evidence. Pure and
    deterministic; the pre-audit has already rejected out-of-range citations
    before this runs.

    ULTIMATE-SWEEP fix (2026-09-10): Markdown bullets are SEPARATE claims —
    '- Revenue grew 25% [2]\\n- EPS rose [3]' is two assertions, but the
    sentence splitter (terminal punctuation required) merged them into ONE
    claim citing [2,3]. Certified answers use bullets daily (synthesis
    mandates Markdown structure); the receipt must attribute citations
    per ASSERTION, not per paragraph. Bullets are now extracted as atomic
    units DIRECTLY (line-level split first, sentence-split only for
    non-bullet prose) — no sentinel punctuation, no fragment leakage."""
    _BULLET_RE = re.compile(r"^[-*•]\s+|\d+[.)]\s+")
    claims: List[Dict[str, Any]] = []
    # Markdown headers are structural, not claims; strip before splitting.
    body = "\n".join(ln for ln in draft.splitlines()
                    if not ln.lstrip().startswith("#"))
    for block in body.split("\n"):
        if _BULLET_RE.search(block.lstrip()) or not block.strip():
            # Bullet lines and blank separators are standalone units.
            units = [block]
        else:
            # Prose: sentence-split WITHIN the line (multi-sentence lines
            # stay separate claims, exactly the pre-fix behavior).
            units = re.split(r"(?<=[.!?])\s+", block)
        for u in units:
            text = u.strip()
            if not text:
                continue
            cited = sorted({_cite_index(m) for m in _CITE_RE.finditer(text)
                            if 1 <= _cite_index(m) <= doc_count})
            claims.append({"claim": text, "citations": cited})
    return claims


def _receipt_model_id(state: Dict[str, Any]) -> Optional[str]:
    """The model family that produced this answer (synthesis lane; the
    audit lane is recorded per-claim via B.1.4's verifier field)."""
    try:
        # LAZY import: provider imports gates (KNOWN_COMPANIES) -- a
        # module-level import here would be circular; at call time
        # provider is fully loaded, so the deferred import is safe.
        from provider import get_stage_model
        return get_stage_model("executive")
    except Exception:
        return None


def _receipt_prompt_sha() -> Optional[str]:
    """Stable digest of the pipeline's prompt version: the module's own
    source (prompts are code constants here) hashed at import-cheap
    cost. Changes to any prompt constant change the digest — the
    attribution V3_ROADMAP §3 requires."""
    try:
        import hashlib
        import inspect
        src = inspect.getsource(
            __import__("sys").modules[__name__]).encode("utf-8")
        return hashlib.sha256(src).hexdigest()[:64]
    except Exception:
        return None


def build_receipt_evidence(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Projects retrieved records into the receipt's evidence chain: only the
    lineage fields /verify needs — span, hash, source, page, company — plus
    the exact chunk content and the table-integrity flags (Receipt Explorer
    badges: arithmetic_ok True/False/None = verified/flagged/not-a-table).
    Records without spans (pre-2.1 corpora) still carry chunk_hash, so
    citation tracing degrades gracefully to chunk level."""
    out: List[Dict[str, Any]] = []
    for r in records:
        out.append({
            "chunk_hash": r.get("chunk_hash"),
            "company": r.get("company"),
            "source": r.get("source"),
            "page": r.get("page"),
            "content": r.get("content"),
            "char_start": r.get("char_start"),
            "char_end": r.get("char_end"),
            "transcript_version": r.get("transcript_version"),
            "contains_table": r.get("contains_table"),
            "arithmetic_ok": r.get("arithmetic_ok"),
        })
    return out


def _cite_index(m: "re.Match[str]") -> int:
    """ASCII [n] captures in group 1, full-width 【n】 in group 2 (model drift
    on some fleet models) — normalize both to an int."""
    return int(m.group(1) or m.group(2))


def citation_pre_audit(draft: str, doc_count: int) -> Optional[str]:
    """Deterministic zero-token pre-audit: evidence is numbered 1..doc_count,
    so any [n] outside that range is fabricated by construction. Returns the
    offending citation token, or None when the draft is bounds-clean.
    (Number substantiation is deliberately NOT checked here — derived metrics
    and legitimate rounding make naive numeric matching false-positive-prone;
    that remains the LLM auditor's job.)"""
    for match in _CITE_RE.finditer(draft):
        n = _cite_index(match)
        if n < 1 or n > doc_count:
            return match.group(0)
    return None


# ---------------------------------------------------------------------------
# 4b-bis. DETERMINISTIC SOURCES LEDGER (citation-ledger fidelity fix)
# ---------------------------------------------------------------------------
# The observation (live, 2026-10-03): a certified brief cited 【13】/【14】 in
# its prose while its own 'Verified Sources Ledger' enumerated only 10 rows.
# Diagnosis: the citations were IN RANGE — the bounds gate above was correct
# and nothing was fabricated. The defect was one of provenance, not truth:
# rule 2 of the synthesis prompt asked the MODEL to enumerate its own
# sources, so the ledger was the single part of a certified answer that was
# neither derived from nor verified against the evidence list. A model can
# cite correctly and still miscount its own bibliography.
#
# Fix: stop asking the model to enumerate. Rebuild the ledger from the same
# `evidence_records` the receipt carries, driven by the citation indices the
# brief actually uses. Ledger and citations then cannot disagree BY
# CONSTRUCTION — there is no second author to drift.
#
# Slot alignment is guaranteed upstream: fleet inference stores
# `evidence_records` in the SAME canonical ordering as `documents`
# (adaptive_rag.py, "SAME canonical ordering"), and synthesis preserves a
# slot for every chunk even when it collapses the text to a quoted stub
# ("Slots are PRESERVED"). So `[n]` ↔ `records[n-1]` ↔ `Evidence [n]`.
_LEDGER_HEADER_RE = re.compile(
    r"^#{1,6}[ \t]*Verified[ \t]+Sources[ \t]+Ledger[ \t]*$",
    re.IGNORECASE | re.MULTILINE)
_LEDGER_TITLE = "Verified Sources Ledger"
_LEDGER_BULLET_RE = re.compile(r"^[-*\u2022]\s+|\d+[.)]\s+")
_LEDGER_NOTE = ("*Derived deterministically from the numbered evidence this "
                "brief cites — not model-authored.*")


def split_ledger(draft: str) -> Tuple[str, Optional[str]]:
    """Splits a brief into (body, ledger_section). The ledger is the tail of
    the document (synthesis rule 2 puts it last), so everything from its
    header onward is the ledger. Returns (draft, None) when there is none."""
    m = _LEDGER_HEADER_RE.search(draft or "")
    if not m:
        return draft or "", None
    return draft[:m.start()], draft[m.start():]


def cited_indices(text: str) -> List[int]:
    """Distinct in-document-order citation indices used by `text`."""
    out: List[int] = []
    for m in _CITE_RE.finditer(text or ""):
        n = _cite_index(m)
        if n not in out:
            out.append(n)
    return out


def ledger_row_indices(ledger: Optional[str]) -> List[int]:
    """Citation indices enumerated as ledger rows.

    Only table ROWS / list ITEMS count — the table's own header cell
    ('| Footnote | Company | Document & Page |') and any prose above it are
    not entries. This is the number the fidelity check compares."""
    if not ledger:
        return []
    out: List[int] = []
    for line in ledger.splitlines()[1:]:
        stripped = line.strip()
        if not stripped or set(stripped) <= set("|-: "):
            continue                      # separator row
        if not (stripped.startswith("|") or _LEDGER_BULLET_RE.match(stripped)):
            continue                      # title, prose note, blank
        for m in _CITE_RE.finditer(stripped):
            n = _cite_index(m)
            if n not in out:
                out.append(n)
    return out


def ledger_fidelity_gap(draft: str) -> Optional[str]:
    """The invariant, as a check: the ledger must enumerate exactly the
    evidence the brief cites. Returns a human-readable gap description, or
    None when the two agree."""
    body, ledger = split_ledger(draft)
    cited = cited_indices(body)
    listed = ledger_row_indices(ledger)
    if ledger is None:
        return (f"no '{_LEDGER_TITLE}' section present, but the brief cites "
                f"{len(cited)} index(es) {cited}")
    if cited == listed:
        return None
    return (f"ledger lists {len(listed)} entr(ies) {listed} but the brief "
            f"cites {len(cited)} index(es) {cited}")


def _ledger_row(n: int, record: Dict[str, Any]) -> str:
    company = (record or {}).get("company") or "unknown"
    source = (record or {}).get("source") or "unknown source"
    page = (record or {}).get("page")
    where = f"{source}, Page {page}" if page is not None else str(source)
    return f"| 【{n}】 | {company} | {where} |"


def rebuild_verified_ledger(draft: str,
                            records: Optional[List[Dict[str, Any]]] = None
                            ) -> str:
    """Replaces whatever ledger the model wrote with one derived from the
    evidence the brief actually cites. Idempotent: running it twice yields
    the same text.

    Never fabricates a source: an index with no corresponding record is
    rendered as an explicit unknown rather than a plausible-looking row, and
    a brief that cites nothing gets a ledger that says so."""
    body, _ = split_ledger(draft)
    rows = records or []
    cited = cited_indices(body)
    lines = [f"### {_LEDGER_TITLE}", "", _LEDGER_NOTE, ""]
    if not cited:
        lines.append("*No indexed evidence was cited by this brief.*")
    else:
        lines += ["| Footnote | Company | Document & Page |",
                  "|---|---|---|"]
        for n in cited:
            rec = rows[n - 1] if 1 <= n <= len(rows) else None
            lines.append(_ledger_row(n, rec))
    rebuilt = body.rstrip() + "\n\n" + "\n".join(lines) + "\n"
    logger.info("[ledger] rebuilt deterministically: %d cited index(es) %s "
                "→ %d row(s).", len(cited), cited, len(cited))
    return rebuilt


