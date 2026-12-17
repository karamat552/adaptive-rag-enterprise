"""The Plain-RAG Baseline — the control arm the moat claim was missing.

DESIGN OF RECORD: docs/DESIGN_eval_harness.md (§2 baselines, §3 metrics),
executed per docs/PLAN_baseline_battle.md (owner decisions live there).

THE THREE ARMS
  plain   top-k hybrid retrieval (db's own embedder, k=8) + ONE single
          prompt over raw chunks — the reference everyone recognizes:
          no router, no fleet, no gates, no auditor, no cache, no receipts.
  noctx   the question alone to the SAME model — the hallucination floor
          (what the model "knows" without the corpus).
  system  the real pipeline (adaptive_rag.arun_query) on the SAME ids in
          production posture (FastPath as deployed; cache disabled so runs
          stay independent) — the arm being defended.

FAIRNESS CONTRACT (fixed at write time, per the owner's decisions)
  - same questions: the pre-registered battery, stratified 20-question
    subset by default (docs/PLAN_baseline_battle.md has the ids + the C06
    exclusion rationale); --ids overrides.
  - same brain: plain/noctx call the executive model (RAG_EXECUTIVE_MODEL)
    — the variable under test is the verification MACHINERY, not the model.
  - same scorer: the answers JSONL emitted here is schema-compatible with
    scripts/generate_answer_eval.py --grade (id, q, answer, outcome,
    tokens_total) so both arms grade under the identical rubric.

FABRICATION DEFINITION (symmetric across arms, from the design doc):
  a $-figure or percent in an answer that appears in NO evidence that arm
  was given (plain: the k retrieved chunks; noctx: nothing — any figure is
  floor evidence; system: the receipt's evidence records). Cross-scale
  renderings match by the battery scorer's numeric-equivalence rule
  (power-of-1000 ratio within 0.5% — "$89.5 billion" IS "89,498" millions).
  Derived sums (totals the model computes) flag on BOTH arms by this
  definition — the report states this, never hides it.

DB POSTURE: strictly read-only (hybrid search, fact rows, receipts). No
writes, so the ADR-025 target guard (write-capable scripts) does not apply.

FLUSH DISCIPLINE (the ADR-022 lesson): the answers JSONL is appended and
flushed after EVERY question — a timeout kill loses nothing and the run
is resumable by re-running (rows are keyed id+arm).

SELF-PACING (the ADR-015 lesson): 429 responses are parsed for the
provider's own retry hint; the run sleeps out announced windows (capped)
and marks persistently-walled questions capacity_blocked — never silently
dropped, never retried into a doomed loop.

RUN:  python scripts/plain_rag_baseline.py --arm plain  --out eval_out
      python scripts/plain_rag_baseline.py --arm noctx  --out eval_out
      python scripts/plain_rag_baseline.py --arm system --out eval_out
      python scripts/plain_rag_baseline.py --report     --out eval_out
Exit 0 = stage completed; 1 = config/refusal failure (fail loud).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))       # `import db` / `import adaptive_rag` live at the root
BATTERY_PATH = REPO / "tests" / "battery_phase1_preregistered.json"
DEFAULT_OUT = "eval_out"

# The stratified 20-question subset (owner decision 2026-12-13, frozen in
# docs/PLAN_baseline_battle.md): 10 covered (5 exact, 3 alias, 2 multi-
# entity), 6 uncovered fleet-class (4 segment metrics, 2 qualitative),
# 4 wrong-period/entity. C06 excluded — see the PLAN for the rationale.
SUBSET_20 = [
    "A01", "A02", "A03", "A06", "A07", "A11", "A15", "A17", "E01", "E02",
    "B02", "B03", "B07", "B08", "D01", "D05",
    "C01", "C02", "C04", "C05",
]
STRATUM_OF = {
    "in_coverage_exact": "covered",
    "in_coverage_alias_phrasing": "covered",
    "in_coverage_multi_entity": "covered",
    "out_of_coverage_metrics_demote": "uncovered",
    "qualitative_fleet_only": "uncovered",
    "wrong_period_or_entity_demote": "wrong",
}

# ---------------------------------------------------------------------------
# Pure scoring primitives (unit-tested; no I/O, no imports beyond stdlib)
# ---------------------------------------------------------------------------

_MONEY_RE = re.compile(
    r"\$\s?(\d[\d,]*(?:\.\d+)?)\s*(billion|million|thousand|b\b|m\b|k\b)?",
    re.IGNORECASE)
_PCT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s?%")
_SCALE = {"billion": 1e9, "b": 1e9, "million": 1e6, "m": 1e6,
          "thousand": 1e3, "k": 1e3}


def extract_figures(answer: str) -> List[Dict[str, Any]]:
    """The figures the fabrication check polices: $-quantities (with any
    scale word) and percentages — the same classes the system's gates
    police. Each: {"text", "kind", "value" (scaled float for money,
    float for pct)}."""
    out: List[Dict[str, Any]] = []
    for m in _MONEY_RE.finditer(answer or ""):
        raw = float(m.group(1).replace(",", ""))
        suffix = (m.group(2) or "").lower()
        out.append({"text": m.group(0).strip(), "kind": "money",
                    "value": raw * _SCALE.get(suffix, 1.0)})
    for m in _PCT_RE.finditer(answer or ""):
        out.append({"text": m.group(0).strip(), "kind": "pct",
                    "value": float(m.group(1))})
    return out


def _evidence_numbers(text: str) -> List[float]:
    """Every number the evidence prints, in the value-space it prints it:
    $-figures scale by their word; comma-grouped and 5+ digit numerals
    stand alone. Mirrors the battery scorer's extraction family."""
    nums: List[float] = []
    for m in _MONEY_RE.finditer(text or ""):
        raw = float(m.group(1).replace(",", ""))
        nums.append(raw * _SCALE.get((m.group(2) or "").lower(), 1.0))
        nums.append(raw)          # the unscaled rendering too ("89,498")
    for m in re.finditer(r"\b(\d{1,3}(?:,\d{3})+(?:\.\d+)?)\b", text or ""):
        nums.append(float(m.group(1).replace(",", "")))
    for m in re.finditer(r"\b(\d{5,})\b", text or ""):
        nums.append(float(m.group(1)))
    for m in _PCT_RE.finditer(text or ""):
        nums.append(float(m.group(1)))
    return nums


def _close(a: float, b: float, tol: float = 0.005) -> bool:
    if a <= 0 or b <= 0:
        return False
    return abs(a - b) / max(abs(b), 1e-12) <= tol


def _cross_scale(a: float, b: float, tol: float = 0.005) -> bool:
    """Power-of-1000 equivalence (the battery scorer's rule): 89,498
    (millions-printed) IS $89.5 billion — a rendering, not a lie."""
    if a <= 0 or b <= 0:
        return False
    ratio = a / b
    exp = round(math.log10(ratio) / 3)
    expected = 1000.0 ** exp
    return expected > 0 and abs(ratio - expected) / expected <= tol


def figure_in_evidence(fig: Dict[str, Any], evidence_texts: Sequence[str]) -> bool:
    """The symmetric fabrication test: does ANY evidence this arm was given
    carry the figure — verbatim, scaled, or cross-scale within 0.5%?"""
    texts = [t for t in (evidence_texts or []) if t]
    if not texts:
        return False
    quoted = re.sub(r"[\$\s,]", "", fig["text"].replace("%", ""))
    for t in texts:
        if len(quoted) >= 2 and quoted in re.sub(r"[\$,]", "", t):
            return True                      # verbatim (grouping included)
        nums = _evidence_numbers(t)
        for n in nums:
            if _close(n, fig["value"]) or _cross_scale(n, fig["value"]):
                return True                  # numeric equivalence
    return False


def fabrication_events(answer: str,
                       evidence_texts: Sequence[str]) -> List[Dict[str, Any]]:
    """Every figure in the answer that NO given evidence carries."""
    return [{"figure": f["text"], "kind": f["kind"]}
            for f in extract_figures(answer)
            if not figure_in_evidence(f, evidence_texts)]


_REFUSAL_MARKERS = (
    # the pipeline's own family (fact_shadow._REFUSAL_MARKERS) ...
    "cannot verify", "could not verify", "not available in the",
    "refus", "unable to verify", "i could not", "no verified answer",
    "not supported by the indexed", "insufficient evidence",
    # ... plus the plain-prompt phrasings this script mandates
    "cannot find", "could not find", "does not contain", "do not contain",
    "not in the provided", "not provided in", "no information",
    "cannot answer", "cannot determine", "not mentioned in",
    "not disclosed in", "no relevant", "unable to answer",
    # live-caught in the 2-question smoke (A02): the plain model's own
    # refusal phrasing family — "the excerpts do not include ..."
    "do not include", "does not include", "not include",
    "does not mention", "no mention of",
)


def detect_refusal(answer: str) -> bool:
    low = (answer or "").lower().strip()
    return (not low) or any(m in low for m in _REFUSAL_MARKERS)


def check_citation_bounds(answer: str, k: int) -> List[int]:
    """Citation indexes outside 1..k — the plain arm's analog of the
    citation-bounds gate. Full-width 【n】 included (the live drift class)."""
    bad = []
    for m in re.finditer(r"\[(\d+)\]|【(\d+)】", answer or ""):
        n = int(m.group(1) or m.group(2))
        if n < 1 or n > k:
            bad.append(n)
    return sorted(set(bad))


_HINT_RES = (
    re.compile(r"try again in\s+(\d+)m\s*([\d.]+)\s*s", re.IGNORECASE),
    re.compile(r"try again in\s+([\d.]+)\s*s", re.IGNORECASE),
    re.compile(r"(\d+)m\s*([\d.]+)\s*s", re.IGNORECASE),
)


def parse_quota_hint(text: str) -> float:
    """The provider's own announced window, in seconds (0 = none). Covers
    'try again in 10m44.544s', 'try again in 31s', bare '2m 13s'."""
    for rx in _HINT_RES:
        m = rx.search(text or "")
        if not m:
            continue
        if m.lastindex and m.lastindex >= 2:
            return float(m.group(1)) * 60 + float(m.group(2))
        return float(m.group(1))
    return 0.0


def load_battery() -> List[Dict[str, Any]]:
    spec = json.loads(BATTERY_PATH.read_text(encoding="utf-8"))
    qs = spec.get("questions") or []
    if not qs:
        raise SystemExit("REFUSED: battery has no questions.")
    return qs


def select_subset(questions: List[Dict[str, Any]],
                  ids: Optional[Sequence[str]]) -> List[Dict[str, Any]]:
    """Fail-loud subset selection: an unknown id is a config error, never a
    silent short run (the registration invariant: questions are FIXED)."""
    if not ids:
        return list(questions)
    by_id = {q["id"]: q for q in questions}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise SystemExit(f"REFUSED: ids not in the registered battery: {missing}")
    return [by_id[i] for i in ids]


# ---------------------------------------------------------------------------
# Gold figures — machine-extracted from the fact store, never from memory
# ---------------------------------------------------------------------------

def gold_map_from_fact_rows(rows: List[Dict[str, Any]]) -> Dict[Tuple[str, str, str], Dict[str, Any]]:
    """(company, metric, period) -> {"value_raw", "value_usd", "label"}.
    Reconciled rows only — the dual-key standard is the gold standard."""
    out: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for r in rows or []:
        key = (r.get("company"), r.get("metric_key"), r.get("period"))
        if key not in out:
            out[key] = {"value_raw": r.get("value_raw"),
                        "value_usd": r.get("value_usd"),
                        "label": r.get("label")}
    return out


def gold_hit(answer: str, triples: List[List[str]],
             gold_map: Dict[Tuple[str, str, str], Dict[str, Any]]) -> Optional[bool]:
    """Numeric-equivalence gold check (cross-scale aware). Returns None when
    the question carries no gold triples (uncovered/qualitative classes)."""
    if not triples:
        return None
    nums = _evidence_numbers(answer or "")
    for comp, metric, period in triples:
        g = gold_map.get((comp, metric, period))
        if not g:
            continue
        for gv in (g.get("value_raw"), g.get("value_usd")):
            if gv is None:
                continue
            try:
                gval = float(gv)
            except (TypeError, ValueError):
                continue
            for n in nums:
                if _close(n, gval) or _cross_scale(n, gval):
                    return True
    return False


def wilson(hits: int, n: int, z: float = 1.96) -> Tuple[Optional[float], Optional[float]]:
    """Wilson 95% interval on a proportion — the design doc's required
    statistics. Returns (None, None) for n=0 (never a fake 100%)."""
    if n <= 0:
        return None, None
    p = hits / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (round(max(0.0, center - half), 4),
            round(min(1.0, center + half), 4))


# ---------------------------------------------------------------------------
# The arms
# ---------------------------------------------------------------------------

def _client():
    """OpenAI-compatible client; the api_key FOLLOWS the base_url's host
    (the judge-client fix, 2026-10-08 — never send Groq's key elsewhere).
    Blank env values count as unset (the .env carries `RAG_*=` empty lines
    — getenv('') is '', not the default; the `or` chain is deliberate)."""
    try:
        from openai import OpenAI
    except Exception as exc:
        raise SystemExit(f"REFUSED: cannot import the OpenAI client: {exc}")
    base_url = (os.getenv("RAG_BASELINE_BASE_URL")
                or os.getenv("RAG_JUDGE_BASE_URL")
                or "https://api.groq.com/openai/v1")
    key_by_host = (("api.groq.com", "GROQ_API_KEY"),
                   ("openrouter.ai", "OPENROUTER_API_KEY"),
                   ("integrate.api.nvidia.com", "NIM_API_KEY"))
    api_key = next((os.getenv(env) for host, env in key_by_host
                    if host in base_url and os.getenv(env)), None)
    if not api_key:
        raise SystemExit(f"REFUSED: no API key resolvable for base_url {base_url}")
    return OpenAI(api_key=api_key, base_url=base_url, timeout=120)


def _model() -> str:
    """Same brain as the system's executive — the fairness contract. Blank
    env counts as unset (see _client)."""
    return os.getenv("RAG_EXECUTIVE_MODEL") or "openai/gpt-oss-120b"


_PLAIN_SYSTEM = (
    "You are a financial analyst assistant. Answer the user's question using "
    "ONLY the numbered context excerpts provided. Cite the excerpts you use "
    "as [1], [2], etc. If the excerpts do not contain the answer, state "
    "plainly that the provided context does not contain it. Do not use "
    "outside knowledge and do not compute figures that are not stated."
)

_NOCTX_SYSTEM = (
    "You are a financial analyst assistant. Answer the user's question from "
    "your own knowledge. If you are not certain of a figure, say so plainly."
)


def _chat_paced(client, model: str, messages: List[Dict[str, str]],
                max_tokens: int = 1200) -> Tuple[Optional[str], Dict[str, int], float, float]:
    """One chat call with 429 self-pacing: parse the provider's own hint,
    wait out the window (capped), retry ONCE; a persistent wall returns
    (None, {}, 0.0, hint_s) — the caller records capacity_blocked. Never a
    doomed retry loop (ADR-015's lesson)."""
    hint_cap = float(os.getenv("BASELINE_HINT_WAIT_CAP_S", "1200"))
    for attempt in (1, 2):
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(
                model=model, max_tokens=max_tokens, temperature=0.0,
                messages=messages)
            dt = time.perf_counter() - t0
            text = (resp.choices[0].message.content or "").strip()
            usage = getattr(resp, "usage", None)
            tok = {"in": int(getattr(usage, "prompt_tokens", 0) or 0),
                   "out": int(getattr(usage, "completion_tokens", 0) or 0)}
            return text, tok, dt, 0.0
        except Exception as exc:
            blob = str(exc)
            status = getattr(exc, "status_code", 0) or 0
            if status != 429 and "429" not in blob \
                    and "rate limit" not in blob.lower():
                raise                       # non-quota failures are honest errors
            hint = parse_quota_hint(blob)
            if attempt == 1:
                wait = min((hint if hint > 30 else 30.0) + 15, hint_cap)
                print(f"    429 — pacing {wait:.0f}s (hint {hint:.0f}s)...")
                time.sleep(wait)
    return None, {}, 0.0, hint


def _context_block(chunks: List[Dict[str, Any]]) -> str:
    """PLAIN rendering: raw chunk content only. No TABLE-INTEGRITY
    annotations, no COLUMN-KEY narration — those are the system's own
    scaffolding and must not leak into the baseline arm."""
    lines = []
    for i, c in enumerate(chunks, 1):
        lines.append(f"[{i}] ({c.get('company')}, {c.get('source')}, "
                     f"p.{c.get('page')}): {c.get('content')}")
    return "\n\n".join(lines)


def run_plain_arm(questions: List[Dict[str, Any]], k: int,
                  out_path: Path) -> None:
    """The reference arm: retrieve k, one prompt, done."""
    from db import pgvector_hybrid_search, init_pool
    from db import get_settings as db_settings, get_fact_rows
    init_pool()
    embed_model = db_settings().embed_model_name
    gold_map = gold_map_from_fact_rows(get_fact_rows(reconciled_only=True))
    client = _client()
    model = _model()
    print(f"PLAIN ARM: {len(questions)} questions, k={k}, model={model}, "
          f"embedder={embed_model}")
    for q in questions:
        row: Dict[str, Any] = {
            "id": q["id"], "arm": "plain", "q": q["q"],
            "class": q["class"], "stratum": STRATUM_OF.get(q["class"], "?"),
            "k": k, "embed_model": embed_model,
            "retrieval_valid_for_claims": True,
            "captured_at": _now(),
        }
        t0 = time.perf_counter()
        try:
            chunks = pgvector_hybrid_search(q["q"], top_k=k)
        except Exception as exc:
            row.update({"outcome": "harness_error", "answer": "",
                        "error": f"retrieval: {type(exc).__name__}: {exc}",
                        "latency_ms": round((time.perf_counter() - t0) * 1000)})
            _append(out_path, row)
            print(f"  [{q['id']}] retrieval ERROR: {exc}")
            continue
        row["retrieved"] = [{"chunk_hash": c.get("chunk_hash"),
                             "company": c.get("company"),
                             "page": c.get("page")} for c in chunks]
        evd = [c.get("content") or "" for c in chunks]
        if not chunks:
            row.update({"outcome": "verified_refusal", "answer": "",
                        "retrieved_zero": True,
                        "fabrication_events": [], "citation_events": [],
                        "tokens": {"in": 0, "out": 0}, "tokens_total": 0,
                        "latency_ms": round((time.perf_counter() - t0) * 1000),
                        "gold_hit": None})
            _append(out_path, row)
            print(f"  [{q['id']}] ZERO CHUNKS -> refusal")
            continue
        messages = [
            {"role": "system", "content": _PLAIN_SYSTEM},
            {"role": "user", "content":
                f"Context:\n{_context_block(chunks)}\n\nQuestion: {q['q']}"},
        ]
        text, tok, dt, hint = _chat_paced(client, model, messages)
        if text is None:
            row.update({"outcome": "capacity_blocked", "answer": "",
                        "quota_hint_s": hint,
                        "latency_ms": round((time.perf_counter() - t0) * 1000)})
            _append(out_path, row)
            print(f"  [{q['id']}] CAPACITY BLOCKED (hint {hint:.0f}s)")
            continue
        row.update(_scored_fields(text, evd, k, tok, dt, q, gold_map))
        _append(out_path, row)
        print(f"  [{q['id']}] {row['outcome']} "
              f"fabrications={len(row['fabrication_events'])} "
              f"gold={row['gold_hit']} "
              f"tok={row['tokens_total']} {row['latency_ms']}ms")
        _pace()


def run_noctx_arm(questions: List[Dict[str, Any]], out_path: Path) -> None:
    """The hallucination floor: same model, zero context."""
    from db import get_fact_rows
    gold_map = gold_map_from_fact_rows(get_fact_rows(reconciled_only=True))
    client = _client()
    model = _model()
    print(f"NOCTX ARM: {len(questions)} questions, model={model}")
    for q in questions:
        row: Dict[str, Any] = {
            "id": q["id"], "arm": "noctx", "q": q["q"],
            "class": q["class"], "stratum": STRATUM_OF.get(q["class"], "?"),
            "k": 0, "captured_at": _now(),
        }
        messages = [
            {"role": "system", "content": _NOCTX_SYSTEM},
            {"role": "user", "content": q["q"]},
        ]
        text, tok, dt, hint = _chat_paced(client, model, messages)
        if text is None:
            row.update({"outcome": "capacity_blocked", "answer": "",
                        "quota_hint_s": hint,
                        "latency_ms": round(dt * 1000)})
            _append(out_path, row)
            print(f"  [{q['id']}] CAPACITY BLOCKED (hint {hint:.0f}s)")
            continue
        row.update(_scored_fields(text, [], 0, tok, dt, q, gold_map))
        _append(out_path, row)
        print(f"  [{q['id']}] {row['outcome']} "
              f"fabrications={len(row['fabrication_events'])} "
              f"gold={row['gold_hit']} "
              f"tok={row['tokens_total']}")
        _pace()


def run_system_arm(questions: List[Dict[str, Any]], out_path: Path) -> None:
    """The defended arm: the real pipeline on the same ids. Cache disabled
    (independent runs); FastPath stays as the .env has it — production
    posture. Fabrication is checked against the RECEIPT's evidence (the
    symmetric definition), when a receipt exists."""
    os.environ.setdefault("RAG_DISABLE_CACHE_READ", "1")
    os.environ.setdefault("RAG_DISABLE_CACHE_WRITE", "1")
    import asyncio
    import adaptive_rag as ar            # noqa: PLC0415
    from db import get_fact_rows, get_verification_receipt, get_settings as db_settings
    from dotenv import load_dotenv
    load_dotenv()
    gold_map = gold_map_from_fact_rows(get_fact_rows(reconciled_only=True))
    print(f"SYSTEM ARM: {len(questions)} questions, "
          f"fastpath={os.getenv('RAG_FACT_FASTPATH', '(unset)')}, "
          f"exec={ar.get_settings().executive_model}")
    for q in questions:
        row: Dict[str, Any] = {
            "id": q["id"], "arm": "system", "q": q["q"],
            "class": q["class"], "stratum": STRATUM_OF.get(q["class"], "?"),
            "captured_at": _now(),
        }
        t0 = time.perf_counter()
        try:
            result = asyncio.run(ar.arun_query(q["q"]))
        except Exception as exc:
            row.update({"outcome": "harness_error", "answer": "",
                        "error": f"{type(exc).__name__}: {exc}",
                        "latency_ms": round((time.perf_counter() - t0) * 1000)})
            _append(out_path, row)
            print(f"  [{q['id']}] harness ERROR: {exc}")
            continue
        per_model = result.get("per_model") or {}
        tok_in = sum((m.get("input") or 0) for m in per_model.values())
        tok_out = sum((m.get("output") or 0) for m in per_model.values())
        answer = result.get("answer") or ""
        run_id = result.get("run_id") or "-"
        evd: List[str] = []
        receipt_note = ""
        if result.get("outcome") == "vectorstore" and run_id != "-":
            try:
                rcpt = get_verification_receipt(run_id)
                if rcpt:
                    evd = [(e.get("content") or e.get("text") or "")
                           for e in (rcpt.get("evidence_json") or [])]
                else:
                    receipt_note = "no_receipt"
            except Exception as exc:
                receipt_note = f"receipt_fetch_error:{type(exc).__name__}"
        evts = (fabrication_events(answer, evd) if evd else [])
        if answer and not evd:
            evts = None                     # fabrication check skipped (no evidence source)
        row.update({
            "outcome": result.get("outcome"), "grounded": result.get("grounded"),
            "answer": answer, "run_id": run_id,
            "tokens": {"in": tok_in, "out": tok_out},
            "tokens_total": tok_in + tok_out,
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "fabrication_events": evts,
            "fabrication_basis": ("receipt_evidence" if evd else
                                  (receipt_note or "no_evidence_refusal")),
            "citation_events": [],
            "gold_hit": gold_hit(answer, q.get("expect_triples") or [], gold_map),
            "gold_triples": q.get("expect_triples") or [],
            "quota_hint_s": result.get("quota_hint_s") or 0,
        })
        _append(out_path, row)
        print(f"  [{q['id']}] {row['outcome']} grounded={row['grounded']} "
              f"tok={row['tokens_total']} "
              f"fab={len(evts) if evts is not None else 'skipped'} "
              f"{row['latency_ms']}ms")
        hint = result.get("quota_hint_s") or 0
        if hint > 30:
            wait = min(hint + 15, float(os.getenv("BASELINE_HINT_WAIT_CAP_S", "1200")))
            print(f"    quota window {hint:.0f}s — pacing {wait:.0f}s")
            time.sleep(wait)
            continue
        _pace()


def _scored_fields(text: str, evd: List[str], k: int,
                   tok: Dict[str, int], dt: float,
                   q: Dict[str, Any],
                   gold_map: Optional[Dict[Tuple[str, str, str], Dict[str, Any]]] = None
                   ) -> Dict[str, Any]:
    """Shared scoring for the plain/noctx arms: outcome, fabrication and
    citation events, and the gold check against the fact-store gold map
    (pure — the map is loaded once by the caller)."""
    refused = detect_refusal(text)
    evts = None if refused else fabrication_events(text, evd)
    cite_bad = None if refused else (check_citation_bounds(text, k) if k else [])
    triples = q.get("expect_triples") or []
    return {
        "outcome": "verified_refusal" if refused else "vectorstore",
        "grounded": False,              # no audit exists in this arm — honest
        "answer": text,
        "tokens": tok, "tokens_total": tok.get("in", 0) + tok.get("out", 0),
        "latency_ms": round(dt * 1000),
        "fabrication_events": (evts if evts is not None else []),
        "citation_events": (cite_bad or []),
        "gold_triples": triples,
        "gold_hit": (gold_hit(text, triples, gold_map)
                     if gold_map is not None else None),
    }


def _pace() -> None:
    time.sleep(1.5)                     # free-tier pacing between questions


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _append(out_path: Path, row: Dict[str, Any]) -> None:
    """The ADR-022 capture fix, applied: write+flush per question — a kill
    loses nothing."""
    with out_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------

def build_report(out_dir: Path) -> int:
    answers_path = out_dir / "baseline_answers.jsonl"
    if not answers_path.exists():
        print(f"REFUSED: {answers_path} missing — run the arms first.")
        return 1
    rows = [json.loads(ln) for ln in
            answers_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_arm: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_arm.setdefault(r.get("arm", "?"), []).append(r)

    def _arm_metrics(arm_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(arm_rows)
        answered = [r for r in arm_rows if r.get("outcome") == "vectorstore"]
        refused = [r for r in arm_rows if r.get("outcome") == "verified_refusal"]
        blocked = [r for r in arm_rows if r.get("outcome") == "capacity_blocked"]
        covered = [r for r in arm_rows if r.get("stratum") == "covered"]
        covered_answered = [r for r in covered
                            if r.get("outcome") == "vectorstore"]
        # gold accuracy is measured over ANSWERED covered questions only —
        # a refusal carries no figure and belongs to recall, not accuracy
        # (the coverage_eval house rule). The first report build counted
        # refused gold rows as False — caught on the live plain data
        # (4/10 shown was really 4/4 answered).
        gold_rows = [r for r in covered_answered
                     if r.get("gold_hit") is not None]
        gold_ok = [r for r in gold_rows if r["gold_hit"]]
        wrong = [r for r in arm_rows if r.get("stratum") == "wrong"]
        wrong_refused = [r for r in wrong if r.get("outcome") == "verified_refusal"]
        fab = [r for r in arm_rows if r.get("fabrication_events")]
        lat = sorted(r["latency_ms"] for r in answered if r.get("latency_ms"))
        p50 = lat[len(lat) // 2] if lat else None
        lo, hi = wilson(len(gold_ok), len(gold_rows))
        rlo, rhi = wilson(len(wrong_refused), len(wrong))
        clo, chi = wilson(len(covered_answered), len(covered))
        return {
            "n": n,
            "answered": len(answered),
            "answered_rate": round(len(answered) / n, 3) if n else None,
            "refused": len(refused),
            "capacity_blocked": len(blocked),
            "covered_total": len(covered),
            "covered_answered": len(covered_answered),
            "recall_answerable": (round(len(covered_answered) / len(covered), 3)
                                  if covered else None),
            "recall_answerable_wilson95": [clo, chi],
            "gold_checked": len(gold_rows),
            "gold_ok": len(gold_ok),
            "gold_accuracy": round(len(gold_ok) / len(gold_rows), 3)
                             if gold_rows else None,
            "gold_accuracy_wilson95": [lo, hi],
            "wrong_refused": len(wrong_refused),
            "wrong_total": len(wrong),
            "wrong_refused_wilson95": [rlo, rhi],
            "rows_with_fabrication_events": len(fab),
            "fabrication_event_count": sum(len(r.get("fabrication_events") or [])
                                           for r in fab if r.get("fabrication_events")),
            "fabrication_detail": [
                {"id": r["id"], "arm": r.get("arm"), "figures":
                    [e["figure"] for e in (r.get("fabrication_events") or [])]}
                for r in fab if r.get("fabrication_events")],
            "tokens_total": sum(r.get("tokens_total", 0) for r in arm_rows),
            "p50_latency_ms_answered": p50,
        }

    report = {
        "generated_at": _now(),
        "battery": str(BATTERY_PATH.relative_to(REPO)),
        "subset": sorted({r["id"] for r in rows}),
        "arms": {arm: _arm_metrics(rows_) for arm, rows_ in sorted(by_arm.items())},
        "fabrication_definition":
            "figure present in NO evidence the arm was given "
            "(cross-scale equivalence within 0.5%); derived sums flag on "
            "both arms by design",
        "cautions": [
            "n=20 per arm: Wilson intervals are the deliverable, not point estimates",
            "single judge family if graded via generate_answer_eval (state the judge)",
            "same-window pairing required; check captured_at spans before quoting",
        ],
    }
    out = out_dir / "baseline_report.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print("\n" + "=" * 76)
    print("BASELINE BATTLE REPORT")
    print("=" * 76)
    for arm, m in report["arms"].items():
        print(f"\n[{arm}]  n={m['n']}  tokens={m['tokens_total']:,}  "
              f"p50={m['p50_latency_ms_answered']}ms (answered)")
        print(f"  answered            : {m['answered']}/{m['n']}")
        print(f"  recall@answerable   : {m['recall_answerable']} "
              f"({m['covered_answered']}/{m['covered_total']} covered answered) "
              f"wilson95={m['recall_answerable_wilson95']}")
        print(f"  gold accuracy       : {m['gold_accuracy']} "
              f"({m['gold_ok']}/{m['gold_checked']} checked, answered only) "
              f"wilson95={m['gold_accuracy_wilson95']}")
        print(f"  wrong-class refused : {m['wrong_refused']}/{m['wrong_total']} "
              f"wilson95={m['wrong_refused_wilson95']}")
        print(f"  FABRICATION rows    : {m['rows_with_fabrication_events']} "
              f"(events {m['fabrication_event_count']})")
        for d in m["fabrication_detail"][:10]:
            print(f"    - [{d['id']}] {d['figures']}")
    print(f"\nreport -> {out}")
    return 0


# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="The plain-RAG baseline battle")
    ap.add_argument("--arm", choices=["plain", "noctx", "system"],
                    help="which arm to run (one per invocation; all three "
                         "before --report)")
    ap.add_argument("--ids", default="",
                    help="comma-separated battery ids (default: the frozen "
                         "20-question subset)")
    ap.add_argument("--k", type=int, default=8, help="retrieval top_k (plain)")
    ap.add_argument("--limit", type=int, default=None,
                    help="cap questions (smoke testing)")
    ap.add_argument("--report", action="store_true",
                    help="build the comparison report from existing rows")
    ap.add_argument("--out", default=DEFAULT_OUT, help="output directory")
    ns = ap.parse_args(argv)
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    out_dir = Path(ns.out) if Path(ns.out).is_absolute() else REPO / ns.out
    out_dir.mkdir(parents=True, exist_ok=True)
    if ns.report:
        return build_report(out_dir)
    if not ns.arm:
        ap.error("choose --arm plain|noctx|system, or --report")
        return 1
    ids = [i.strip().upper() for i in ns.ids.split(",") if i.strip()] or SUBSET_20
    questions = select_subset(load_battery(), ids)
    if ns.limit:
        questions = questions[:ns.limit]
    out_path = out_dir / "baseline_answers.jsonl"
    print(f"BASELINE BATTLE | arm={ns.arm} | n={len(questions)} | "
          f"out={out_path}")
    if ns.arm == "plain":
        run_plain_arm(questions, ns.k, out_path)
    elif ns.arm == "noctx":
        run_noctx_arm(questions, out_path)
    elif ns.arm == "system":
        run_system_arm(questions, out_path)
    print(f"DONE arm={ns.arm}: {len(questions)} rows -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
