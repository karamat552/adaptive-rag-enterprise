"""Tier-1: the disconnect guards, driven directly (offline, CI-safe).

Covers:
  1. POST /query's `_run_guarded`: a client that disconnects mid-run gets
     the task cancelled, `client_disconnects_total` incremented, and the
     499 HTTPException — the ghost-request token-stop contract.
  2. GET /query/stream's `_event_stream`: a disconnect between SSE events
     cancels the upstream stream, the finally-block accounts the
     disconnect, and the generator exits cleanly (no dangling task).

Both import `main` lazily: the local Windows App Control policy blocks the
db import chain (2026-12-25); CI (ubuntu) runs these for real.
"""
import asyncio
import contextlib
import json

import pytest


class _FakeRequest:
    """Duck-typed Request: is_disconnected() flips True after `after` polls."""

    def __init__(self, after=1):
        self._polls = 0
        self._after = after

    async def is_disconnected(self):
        self._polls += 1
        return self._polls > self._after


def _import_main():
    try:
        import main
        return main
    except ImportError as exc:      # DLL load failed = local policy block
        if "_psycopg" in str(exc) or "DLL load failed" in str(exc):
            pytest.skip(f"local App Control policy blocks the db import "
                        f"chain ({exc}); runs in the CI unit job")
        raise


def _disconnect_count(main):
    return main.METRICS._counters.get("client_disconnects_total", 0)


# ============================== 1. POST /query guard ========================
def test_run_guarded_cancels_and_counts_on_disconnect():
    main = _import_main()

    started = asyncio.Event()

    async def fake_execute(question, tenant_id, run_id):
        started.set()
        await asyncio.sleep(60)          # the run the client abandons

    class _FakeGraph:
        pass

    import main as m
    orig_exec, orig_graph = m._execute_run, m.get_graph
    m._execute_run = fake_execute
    m.get_graph = lambda: _FakeGraph()
    try:
        before = _disconnect_count(main)
        with pytest.raises(Exception) as excinfo:
            asyncio.run(main._run_guarded(
                _FakeRequest(after=1), "What was Tesla automotive revenue?",
                "default", "run-disc-1"))
        after = _disconnect_count(main)
    finally:
        m._execute_run, m.get_graph = orig_exec, orig_graph

    assert after == before + 1, "client_disconnects_total must increment"
    # 499 is not a stock HTTPException code — the handler raises with it.
    assert getattr(excinfo.value, "status_code", None) == 499, (
        f"expected the 499 disconnect status, got {excinfo.value!r}")


def test_run_guarded_returns_result_when_client_stays():
    main = _import_main()

    async def fake_execute(question, tenant_id, run_id):
        return {"answer": "ok", "outcome": "answered"}

    import main as m
    orig_exec, orig_graph = m._execute_run, m.get_graph
    m._execute_run = fake_execute
    m.get_graph = lambda: object()
    try:
        out = asyncio.run(main._run_guarded(
            _FakeRequest(after=10**6), "q", "default", "run-happy"))
    finally:
        m._execute_run, m.get_graph = orig_exec, orig_graph
    assert out == {"answer": "ok", "outcome": "answered"}


# ============================== 2. SSE stream guard =========================
def test_event_stream_disconnect_cancels_stream_and_accounts():
    main = _import_main()

    aclosed = {"n": 0}

    class _FakeStream:
        async def __aiter__(self):
            yield ("updates", {"cache_check": {}})
            await asyncio.sleep(60)      # the silent node the client leaves

        async def aclose(self):
            aclosed["n"] += 1

    class _FakeGraph:
        def astream(self, *a, **k):
            return _FakeStream()

    import main as m

    @contextlib.asynccontextmanager
    async def _no_sem():
        yield

    orig_graph, orig_sem = m.get_graph, m._get_semaphore
    m.get_graph = lambda: _FakeGraph()
    m._get_semaphore = _no_sem
    try:
        before = _disconnect_count(main)
        gen = main._event_stream(_FakeRequest(after=1), "q", "default",
                                 "run-sse-1")

        async def _consume():
            got = []
            async for event in gen:
                got.append(event)
            return got

        got = asyncio.run(_consume())
        after = _disconnect_count(main)
    finally:
        m.get_graph, m._get_semaphore = orig_graph, orig_sem

    assert after == before + 1, "SSE disconnect must be accounted"
    assert any(ev.startswith("event: start") for ev in got), (
        f"the start event should have been delivered: {got[:2]}")
    assert aclosed["n"] == 1, "the upstream stream must be aclose()d exactly once"


# ============ Tier-1: stage_ms survives the canonical result shape ==========
# Both serving endpoints (POST /query via _execute_run and the SSE `result`
# event) shape their responses through _shape_result - if the stage timings
# died there, the whole instrumentation would be invisible to every client.
# These pins are pure-function tests on the shaper plus one end-to-end SSE
# terminal-event drive - all offline.

_FINAL = {"outcome": "answered", "grounded": True,
          "final_executive_report": "ans [1].",
          "_stage_ms": {"gateway": 12.3, "validate": 4.0}}


def test_shape_result_carries_stage_ms():
    """POST path: the shaped result carries the per-stage dict, as a COPY
    (mutating the response must not alias the graph state)."""
    main = _import_main()
    out = main._shape_result(dict(_FINAL), "run-shape-1", 1.5)
    assert out["stage_ms"] == {"gateway": 12.3, "validate": 4.0}
    out["stage_ms"]["gateway"] = 999.0
    assert _FINAL["_stage_ms"]["gateway"] == 12.3, \
        "stage_ms must be a defensive copy, not an alias of state"


def test_shape_result_absent_and_empty_stage_ms_clean():
    """Error/short-circuit paths: no _stage_ms key or an empty one must
    yield an empty dict - never a KeyError, never None."""
    main = _import_main()
    out = main._shape_result({"outcome": "verified_refusal"}, "r2", 0.4)
    assert out["stage_ms"] == {}
    out2 = main._shape_result({"_stage_ms": {}}, "r3", 0.4)
    assert out2["stage_ms"] == {}


def test_sse_result_event_carries_stage_ms():
    """SSE terminal: drive _event_stream to a NORMAL completion and parse
    the `result` event - the same stage_ms must ride the terminal event
    the console renders."""
    main = _import_main()

    class _DoneStream:
        async def __aiter__(self):
            yield ("updates", {"cache_check": {}})
            yield ("values", dict(_FINAL))
            return  # StopAsyncIteration - normal exhaustion

        async def aclose(self):
            pass

    class _FakeGraph:
        def astream(self, *a, **k):
            return _DoneStream()

    @contextlib.asynccontextmanager
    async def _no_sem():
        yield

    orig_graph, orig_sem = main.get_graph, main._get_semaphore
    main.get_graph = lambda: _FakeGraph()
    main._get_semaphore = _no_sem
    before = _disconnect_count(main)
    try:
        gen = main._event_stream(_FakeRequest(after=10**9), "q", "default",
                                 "run-shape-sse")

        async def _consume():
            return [ev async for ev in gen]

        got = asyncio.run(_consume())
    finally:
        main.get_graph, main._get_semaphore = orig_graph, orig_sem
    after = _disconnect_count(main)

    result_events = [ev for ev in got if ev.startswith("event: result")]
    assert len(result_events) == 1, f"expected one terminal result: {got[-2:]}"
    payload = json.loads(result_events[0].split("data:", 1)[1].strip())
    assert payload["stage_ms"] == {"gateway": 12.3, "validate": 4.0}, (
        f"stage_ms lost on the SSE terminal event: {payload.get('stage_ms')}")
    assert payload["outcome"] == "answered"
    assert after == before, (
        "a NORMAL SSE completion must NOT count as a client disconnect "
        f"(counter moved {before} -> {after})")
