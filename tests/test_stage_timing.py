"""Tier-1 per-stage latency instrumentation — the contract pins.

What is pinned here:
  1. timed_node merges wall-clock ms into state['_stage_ms'] (read-modify-
     write over sequential supersteps — the _with_usage assumption).
  2. Short-circuit returns (None updates) still record timing.
  3. A failing node re-raises untouched (quarantine logic stays inside).
  4. THE LANGGRAPH MERGE GUARD: a declared _stage_ms channel actually
     survives node-merge in a real StateGraph — the fc77992 class (undeclared
     keys silently dropped) would kill the whole feature while node-level
     tests stayed green. This test makes that failure mode impossible.
  5. WIRING COVERAGE: every wf.add_node in adaptive_rag.build_graph routes
     through timed_node with matching names (source-contract test — the
     house style, cf. test_graph_channels_complete).

Import discipline (Windows App Control, 2026-12-25): this module imports
ONLY state + langgraph.graph — both proven loadable under the local policy.
adaptive_rag (→ db → psycopg2) is imported lazily inside the one test that
needs it, skipped with a reason where the local policy blocks _psycopg; the
CI unit job (ubuntu) runs it for real.
"""
import asyncio
import re
from pathlib import Path

import pytest

from state import MultiAgentState, timed_node

# NOTE: import ONLY the submodule (the adaptive_rag.py import path). The
# top-level `import langgraph` eagerly pulls xxhash, whose DLL the local
# App Control policy blocks; langgraph.graph itself now also transitively
# reaches langsmith->xxhash (policy widened 2026-12-25), so the import is
# lazy inside the merge test with an honest skip reason. CI runs it for real.
try:
    from langgraph.graph import END, StateGraph
    _LANGGRAPH_OK = True
except ImportError:                     # DLL load failed = local policy block
    _LANGGRAPH_OK = False

_langgraph_placeholder = None  # noqa: E305


def _import_adaptive_rag():
    """Lazy import with an honest skip on the locally policy-blocked chain."""
    try:
        import adaptive_rag as ar
        return ar
    except ImportError as exc:          # DLL load failed = local policy block
        if "_psycopg" in str(exc) or "DLL load failed" in str(exc):
            pytest.skip(f"local App Control policy blocks the db import "
                        f"chain ({exc}); runs in the CI unit job")
        raise


# ============================== 1. wrapper semantics ========================
def test_timed_node_merges_wall_clock_into_state():
    async def node(st):
        return {"grounded": True}

    wrapped = timed_node("validate", node)
    out = asyncio.run(wrapped({"run_id": "t1"}))
    assert out["grounded"] is True
    assert "validate" in out["_stage_ms"]
    assert out["_stage_ms"]["validate"] >= 0.0


def test_timed_node_accumulates_across_supersteps():
    """Sequential supersteps: stage 2's update must carry stage 1's timing
    (read-modify-write from the CURRENT state, never a fresh dict)."""
    async def first(st):
        return {"route": "vectorstore"}

    async def second(st):
        return {"grounded": True}

    st = {"run_id": "t2"}
    st = asyncio.run(timed_node("gateway", first)(st))
    st.update(asyncio.run(timed_node("validate", second)(st)))
    assert set(st["_stage_ms"]) == {"gateway", "validate"}, (
        f"stage timings lost across supersteps: {st['_stage_ms']}")


def test_timed_node_none_return_still_records():
    """Short-circuit nodes that return no updates (None) still time."""

    async def node(st):
        return None

    out = asyncio.run(timed_node("cache_check", node)({"run_id": "t3"}))
    assert out == {"_stage_ms": {"cache_check": out["_stage_ms"]["cache_check"]}}


def test_timed_node_failure_reraises_untouched():
    class _Boom(RuntimeError):
        pass

    async def node(st):
        raise _Boom("quarantine inside the node")

    wrapped = timed_node("exec_db", node)
    with pytest.raises(_Boom):
        asyncio.run(wrapped({"run_id": "t4"}))


def test_timed_node_rejects_sync_functions():
    def sync_node(st):  # graph nodes are async by contract
        return {}

    with pytest.raises(TypeError):
        timed_node("bad", sync_node)


# ============================== 2. the LangGraph merge guard ================
def test_stage_ms_channel_survives_real_graph_merge():
    """THE regression that would silently kill the feature: LangGraph drops
    undeclared TypedDict keys at node-merge (fc77992). _stage_ms must be a
    DECLARED channel and must arrive in the final state with BOTH stages."""
    if not _LANGGRAPH_OK:
        pytest.skip("langgraph import blocked by local App Control policy "
                    "(xxhash DLL); runs in the CI unit job")

    async def node_a(st):
        return {"route": "vectorstore"}

    async def node_b(st):
        return {"outcome": "answered"}

    wf = StateGraph(MultiAgentState)
    wf.add_node("a", timed_node("a", node_a))
    wf.add_node("b", timed_node("b", node_b))
    wf.set_entry_point("a")
    wf.add_edge("a", "b")
    wf.add_edge("b", END)
    graph = wf.compile()

    final = asyncio.run(graph.ainvoke(
        {"original_question": "q", "retry_count": 0, "run_id": "t5"},
        config={"recursion_limit": 10}))
    assert set(final.get("_stage_ms") or {}) == {"a", "b"}, (
        f"_stage_ms dropped or partial at graph merge: {final.get('_stage_ms')}")


# ============================== 3. wiring coverage ==========================
def test_build_graph_wraps_every_node():
    """Source contract: every wf.add_node in adaptive_rag.py routes the node
    through timed_node, and the wrapper's name matches the graph node name."""
    src = Path(__file__).resolve().parents[1].joinpath("adaptive_rag.py")
    text = src.read_text(encoding="utf-8")
    pairs = re.findall(
        r'wf\.add_node\("([a-z_]+)",\s*timed_node\("([a-z_]+)",',
        text)
    assert pairs, "no timed_node wiring found — build_graph moved?"
    mismatched = [(g, t) for g, t in pairs if g != t]
    assert not mismatched, f"timed_node names disagree with graph names: {mismatched}"
    total_adds = len(re.findall(r"wf\.add_node\(", text))
    assert len(pairs) == total_adds, (
        f"{total_adds - len(pairs)} of {total_adds} nodes wired WITHOUT "
        f"timed_node (stage timing silently missing)")


def test_build_graph_compiles_and_reports_health():
    """The instrumented graph still compiles (the wiring must never break
    the production graph build)."""
    ar = _import_adaptive_rag()
    graph = ar.build_graph()
    assert graph is not None
