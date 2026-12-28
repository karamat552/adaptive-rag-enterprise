"""The graph state schema -- extracted verbatim from adaptive_rag.py
(the module split, GAP_ANALYSIS #9, cluster 3 of 5).

MultiAgentState is the LangGraph channel contract: every node reads and
writes these keys, and the graph merge depends on the declared fields.
_with_usage is the per-node usage-accumulation helper (sequential
supersteps make read-modify-write safe). Pure typing + state machinery:
no I/O, no models, no side effects.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Callable, Dict, List, Tuple, TypedDict

logger = logging.getLogger("State")



# ===========================================================================
# 4. STRICT SCHEMAS
# ===========================================================================
class MultiAgentState(TypedDict, total=False):
    original_question: str
    search_query: str
    documents: List[str]
    evidence_records: List[Dict[str, Any]]   # structured lineage: hash+span per doc
    financial_report: str
    risk_report: str
    product_report: str
    final_executive_report: str
    retry_count: int
    route: str
    grounded: bool
    outcome: str
    cached_hit: bool
    degraded_agents: List[str]
    # audit_objection — WHY the guard fail-closed, carried to the refusal text.
    # fact_checker_guard already computes the precise reason ('specialists
    # quarantined: [...]', 'synthesis quarantined', ...) but only LOGGED it,
    # so a user whose run died to a quarantined specialist was told the
    # generic 'draft failed the grounding audit' — the exact silent-[] problem
    # the 2026-09-06 lesson called out. Declared here because LangGraph drops
    # undeclared keys at node-merge.
    audit_objection: str
    run_id: str
    tenant_id: str
    # STATE-CHANNEL COMPLETENESS (deploy-verification finding #4, 2026-09-10):
    # LangGraph DROPS undeclared TypedDict keys at node-merge — five keys the
    # nodes returned were silently discarded, each killing a feature in the
    # GRAPH path while node-level tests (which bypass the graph) stayed
    # green. Live-proven casualties before this fix:
    #   provenance_run_id — cache replays self-pointed; /verify 404'd
    #     (live-caught on the Render deploy verification)
    #   quota_hint_s — abort-on-hint NEVER fired; battery self-pacing blind
    #   echo_reject / xbrl_issues — finding records dropped from state
    #   quota_aborted — route_after_rewrite never saw the abort flag
    #   _premise_fast_path — 142s full-pipeline refusals instead of <1s
    # The graph-channel introspection test (test_graph_channels_complete)
    # now guards the full set.
    provenance_run_id: str
    quota_hint_s: float
    echo_reject: bool
    xbrl_issues: List[Dict[str, Any]]
    quota_aborted: bool
    _premise_fast_path: bool
    contradictions: List[Dict[str, Any]]
    contradiction_retry: int
    usage_in: int
    usage_out: int
    usage_total: int
    llm_calls: int
    active_specialists: List[str]
    # Live-caught 2026-09-16 (shadow smoke): an audit-stage LLM timeout/
    # error was recorded as "draft failed the grounding audit" — a draft
    # the auditor never JUDGED is a technical refusal, not a logic one.
    # The A.2 battery counts audit_unavailable refusals as capacity-class
    # (INCOMPLETE), never as V1-vs-V2 disagreements.
    audit_unavailable: bool
    # fact_shadow's coverage-miss note (informational; undeclared keys are
    # dropped at merge — the fc77992 class).
    shadow_coverage_miss: str
    # ADR-017 Phase 2 fast path (fact_fastpath node): served flag, the
    # observable serving tier, and the demotion reason on V1 fallback.
    fastpath_served: bool
    served_path: str
    fastpath_reason: str
    # Live-caught 2026-10-03: a router outage (missing key, 429 storm,
    # dead model catalog) fail-closed to route='out_of_domain', so the
    # caller was told a perfectly good in-domain question was "outside
    # the scope of the database" — a capacity/config problem wearing a
    # logic problem's name. Same class as audit_unavailable: keep the
    # fail-closed routing, NAME the true cause in the refusal text.
    router_unavailable: bool
    # Per-stage wall-clock latency (Tier-1 instrumentation, 2026-12-25):
    # {node_name: milliseconds} for every graph node — full paths AND
    # short-circuits (cache hit, FastPath serve, premise refusal, circuit
    # open). Declared here because LangGraph DROPS undeclared keys at
    # node-merge (the fc77992 class); accumulated read-modify-write per
    # sequential superstep (the _with_usage assumption — the only
    # parallelism, the specialist fleet, aggregates inside one node).
    _stage_ms: Dict[str, float]


def _with_usage(state: MultiAgentState, totals: Tuple[int, int, int, int],
                base: Dict[str, Any]) -> Dict[str, Any]:
    """Sequential supersteps make read-modify-write accumulation safe; the only
    parallelism (specialists) aggregates INSIDE one node before this is called."""
    i, o, t, c = totals
    base["usage_in"] = state.get("usage_in", 0) + i
    base["usage_out"] = state.get("usage_out", 0) + o
    base["usage_total"] = state.get("usage_total", 0) + t
    base["llm_calls"] = state.get("llm_calls", 0) + c
    return base


def timed_node(name: str, fn: Callable) -> Callable:
    """Wrap a graph node so its wall-clock duration lands in the state's
    ``_stage_ms`` channel (Tier-1 latency instrumentation, 2026-12-25).

    The WHOLE node is timed, so short-circuit paths (cache hit, FastPath
    serve, premise refusal, circuit-open fail-close) are measured exactly
    like full executions — no per-return-point edits inside the nodes.
    Contract-preserving by construction: the wrapped node is invoked
    unchanged, the timing is merged as read-modify-write over the
    sequential supersteps (the _with_usage assumption), and a failing node
    re-raises untouched (quarantine logic stays inside the nodes).
    """
    if not asyncio.iscoroutinefunction(fn):
        raise TypeError(f"timed_node({name!r}): graph nodes are async; "
                        f"{fn!r} is not a coroutine function")

    async def _timed(state: MultiAgentState, *args: Any,
                     **kwargs: Any) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            out = await fn(state, *args, **kwargs)
        except Exception:
            logger.debug("[stage-timing] %s failed after %.1f ms",
                         name, (time.perf_counter() - t0) * 1000)
            raise
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        merged = {**(state.get("_stage_ms") or {}), name: ms}
        if out is None:
            return {"_stage_ms": merged}
        return {**out, "_stage_ms": merged}

    _timed.__stage_name__ = name          # wiring-coverage introspection
    _timed.__wrapped_node__ = fn
    return _timed


# ===========================================================================
# 6. RESILIENT LLM CALL (circuit + timeout + per-call telemetry + failover)
# ===========================================================================
# Per-model token accumulator (token-efficiency telemetry, 2026-09-10).
# Populated by _llm_call on every successful invocation; reset per
# arun_query; read by arun_query's result shape. Not thread-safe for
# concurrent runs — single-worker by design.
