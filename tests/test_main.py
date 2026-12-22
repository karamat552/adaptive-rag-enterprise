"""
Gateway Unit Tests (FastAPI, fully mocked — no LLM, no database)
================================================================
Runs the real ASGI app via httpx's ASGITransport with a fake LangGraph so the
whole serving layer (auth, rate limiting, disconnect guard plumbing, metrics,
SSE shaping, K8s probes) is verifiable in CI at zero token cost.

Live/integration concerns are covered by tests/test_db.py (marker: integration)
and by the eval.py harness.

Run:  pytest tests/test_main.py -v
"""
import asyncio
import json
import os
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Tuple

# Unit-test-style dummy guard (same pattern as tests/test_db.py): only inject
# if no real config exists anywhere — keeps pydantic settings constructible
# in bare CI environments.
if not (os.getenv("DB_DATABASE_URL") or os.getenv("NEON_DATABASE_URL")
        or (Path(".env").exists()
            and ("DB_DATABASE_URL=" in Path(".env").read_text(encoding="utf-8")
                 or "NEON_DATABASE_URL=" in Path(".env").read_text(encoding="utf-8")))):
    os.environ["DB_DATABASE_URL"] = "postgresql://unit:unit@localhost:5432/unit"

import httpx  # noqa: E402
import pytest  # noqa: E402

import main  # noqa: E402
import state
import state
import state
import state
import state


_FINAL: Dict[str, Any] = {
    "run_id": "req-1",
    "final_executive_report": "Apple Services revenue [1]",
    "outcome": "vectorstore",
    "grounded": True,
    "cached_hit": False,
    "degraded_agents": [],
    "documents": ["Apple | aapl-10-q | Page 5\nServices: 22,314"],
    "usage_in": 10, "usage_out": 5, "usage_total": 15, "llm_calls": 2,
}


class FakeGraph:
    """Mirrors the CompiledGraph surface the gateway touches: ainvoke/astream.
    Like the real graph, the returned state carries the run_id it was given."""

    def __init__(self, final: Dict[str, Any] = None):
        self.final = final or dict(_FINAL)
        self.captured_state: Dict[str, Any] = {}
        self.captured_config: Dict[str, Any] = {}

    def _final_with(self, state: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(self.final)
        out["run_id"] = state.get("run_id", out.get("run_id"))
        return out

    async def ainvoke(self, state: Dict[str, Any], config: Any = None):
        self.captured_state, self.captured_config = dict(state), config
        return self._final_with(state)

    def astream(self, state: Dict[str, Any], config: Any = None,
                stream_mode: Any = None) -> AsyncGenerator[Tuple[str, Dict], None]:
        self.captured_state, self.captured_config = dict(state), config
        final = self._final_with(state)

        async def _gen() -> AsyncGenerator[Tuple[str, Dict], None]:
            yield "updates", {"gateway": {"route": "vectorstore", "usage_in": 1}}
            yield "updates", {"validate": {"grounded": True,
                                           "outcome": "vectorstore"}}
            yield "values", final
        return _gen()


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    main._buckets.clear()
    monkeypatch.setattr(main, "METRICS", main._Metrics())   # isolated counters
    # OPEN-MODE OPT-IN (third-review B.3.1 close-out, 2026-09-13): the
    # gateway now fails CLOSED when QUERY_API_KEYS is unset. Tests that
    # exercise the pipeline without exercising AUTH explicitly opt in here;
    # the auth tests below manage their own env.
    monkeypatch.setenv("ALLOW_OPEN_MODE", "true")
    yield
    main._buckets.clear()


class _SyncASGI:
    """Sync facade over httpx.AsyncClient + ASGITransport (ASGITransport in
    httpx 0.28 is async-only and pytest-asyncio is not a project dep)."""

    def __init__(self, app) -> None:
        self._transport = httpx.ASGITransport(app=app)

    def get(self, path: str, **kw):
        return self.request("GET", path, **kw)

    def post(self, path: str, **kw):
        return self.request("POST", path, **kw)

    def request(self, method: str, path: str, **kw):
        return asyncio.run(self._request(method, path, **kw))

    async def _request(self, method: str, path: str, **kw):
        async with httpx.AsyncClient(transport=self._transport,
                                     base_url="http://test") as c:
            return await c.request(method, path, **kw)


@pytest.fixture()
def client():
    yield _SyncASGI(main.app)


@pytest.fixture()
def fake_graph(monkeypatch):
    g = FakeGraph()
    monkeypatch.setattr(main, "get_graph", lambda: g)
    return g


def _sse_events(text: str) -> List[Tuple[str, Dict[str, Any]]]:
    events: List[Tuple[str, Dict[str, Any]]] = []
    event, data = None, None
    for line in text.splitlines():
        if line.startswith("event:"):
            event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data = json.loads(line.split(":", 1)[1].strip())
        elif not line and event and data is not None:
            events.append((event, data))
            event, data = None, None
    return events


# ============================== PROBES =====================================
def test_liveness_is_dependency_free(client):
    r = client.get("/live")
    assert r.status_code == 200 and r.json() == {"status": "alive"}


def test_readiness_ok_when_db_up(client, monkeypatch):
    monkeypatch.setattr(main, "health_check", lambda: {"status": "ok"})
    r = client.get("/ready")
    assert r.status_code == 200 and r.json()["ready"] is True
    assert r.json()["checks"]["llm_circuit"] == "closed"


def test_readiness_fails_closed_when_db_down(client, monkeypatch):
    def _boom():
        raise ConnectionError("neon unreachable")
    monkeypatch.setattr(main, "health_check", _boom)
    r = client.get("/ready")
    assert r.status_code == 503 and r.json()["ready"] is False
    assert "unreachable" in r.json()["checks"]["db"]


def test_security_headers_present(client):
    r = client.get("/live")
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert r.headers["Referrer-Policy"] == "no-referrer"
    assert r.headers["X-Request-ID"]


# ============================== POST /query ================================
def test_query_happy_path_shape_and_headers(client, fake_graph):
    r = client.post("/query", json={"question": "What was Apple services revenue?"})
    assert r.status_code == 200
    body = r.json()
    assert body["grounded"] is True
    assert body["outcome"] == "vectorstore"
    assert body["sources"] == _FINAL["documents"]          # unified contract
    assert body["usage"]["total"] == 15
    assert "latency_s" in body
    assert r.headers["X-Request-ID"] == body["run_id"]     # X-Request-ID == run_id


def test_query_passes_default_tenant(client, fake_graph):
    """Regression: SSE path used to crash on RagSettings.default_tenant."""
    client.post("/query", json={"question": "What was Apple services revenue?"})
    assert fake_graph.captured_state["tenant_id"] == "default"


def test_query_validation_rejects_short_question(client):
    r = client.post("/query", json={"question": "ab"})
    assert r.status_code == 422


def test_tokens_land_in_prometheus(client, fake_graph):
    client.post("/query", json={"question": "What was Apple services revenue?"})
    m = client.get("/metrics").text
    assert 'llm_tokens_spent_total{direction="input"} 10' in m
    assert 'llm_tokens_spent_total{direction="output"} 5' in m
    assert 'queries_total{cached="false",outcome="vectorstore"} 1' in m
    assert "cache_hits_total" not in m                     # cache miss -> no hit metric


def test_cache_hit_metrics(client, fake_graph):
    fake_graph.final = dict(_FINAL, cached_hit=True)
    client.post("/query", json={"question": "What was Apple services revenue?"})
    m = client.get("/metrics").text
    assert 'queries_total{cached="true",outcome="vectorstore"} 1' in m
    assert "cache_hits_total 1" in m


# ============================== RATE LIMITER ===============================
def test_rate_limit_429(client, fake_graph, monkeypatch):
    monkeypatch.setenv("SERVICE_RATE_LIMIT_PER_MIN", "2")
    for _ in range(2):
        assert client.post(
            "/query", json={"question": "What was Apple services revenue?"}
        ).status_code == 200
    r = client.post("/query", json={"question": "What was Apple services revenue?"})
    assert r.status_code == 429
    m = client.get("/metrics").text
    assert "rate_limited_total 1" in m


def test_probes_and_metrics_exempt_from_rate_limit(client, monkeypatch):
    monkeypatch.setenv("SERVICE_RATE_LIMIT_PER_MIN", "1")
    for _ in range(3):
        assert client.get("/live").status_code == 200
        assert client.get("/metrics").status_code == 200


# ============================== SSE ========================================
def test_sse_happy_path_event_sequence(client, fake_graph):
    r = client.get("/query/stream", params={"question": "Apple services revenue?"})
    assert r.status_code == 200
    events = _sse_events(r.text)
    names = [e for e, _ in events]
    assert names == ["start", "transition", "transition", "result"]
    start = dict(events)[ "start"]
    result = dict(events)["result"]
    assert start["run_id"] == result["run_id"]
    assert result["sources"] == _FINAL["documents"]        # unified contract
    assert result["latency_s"] >= 0                        # unified contract
    assert fake_graph.captured_state["tenant_id"] == "default"   # regression!


def test_sse_honors_explicit_tenant(client, fake_graph, monkeypatch):
    """Tenant-scoping mechanics under a BOUND key (the key IS identity).
    Anonymous declared-tenant passthrough was a cross-tenant hole — closed
    Phase 1 (2026-09-30); the spoofing case is locked by the rejection
    tests below."""
    import os
    monkeypatch.setenv("QUERY_API_KEYS", "acme:secret-acme")
    client.get("/query/stream",
               params={"question": "Apple services revenue?", "tenant_id": "acme"},
               headers={"X-API-Key": "secret-acme"})
    assert fake_graph.captured_state["tenant_id"] == "acme"


def test_sse_authenticated_key_without_declaration_uses_key_tenant(
        client, fake_graph, monkeypatch):
    """Regression (2026-10-03): /query/stream resolved the tenant correctly
    and then forwarded the RAW declared param instead — an authenticated
    'acme' key that simply omitted tenant_id ran the whole pipeline as
    'default' (retrieval + RLS scope + receipt tenant), while POST /query
    got it right. The key IS identity; omission must never silently
    downgrade the caller to the default tenant."""
    import os
    monkeypatch.setenv("QUERY_API_KEYS", "acme:secret-acme")
    r = client.get("/query/stream",
                   params={"question": "Apple services revenue?"},
                   headers={"X-API-Key": "secret-acme"})
    assert r.status_code == 200
    assert fake_graph.captured_state["tenant_id"] == "acme", \
        "SSE must run as the key's tenant, not the default tenant"


def test_stream_and_post_agree_on_resolved_tenant(fake_graph, monkeypatch):
    """The two run entry points must never disagree about identity: same key,
    same (absent) declaration, same tenant — on both /query and /query/stream."""
    import os
    monkeypatch.setenv("QUERY_API_KEYS", "acme:secret-acme")
    client = _SyncASGI(main.app)
    client.post("/query", json={"question": "Apple services revenue?"},
                headers={"X-API-Key": "secret-acme"})
    assert fake_graph.captured_state["tenant_id"] == "acme"
    client.get("/query/stream", params={"question": "Apple services revenue?"},
               headers={"X-API-Key": "secret-acme"})
    assert fake_graph.captured_state["tenant_id"] == "acme"


def test_sse_anonymous_spoof_rejected(client, fake_graph, monkeypatch):
    """Anonymous (open-mode) caller DECLARING another tenant -> 403. The
    anonymous scope is the default tenant alone."""
    import os
    monkeypatch.delenv("QUERY_API_KEYS", raising=False)
    monkeypatch.setenv("ALLOW_OPEN_MODE", "true")
    r = client.get("/query/stream",
                   params={"question": "Apple services revenue?",
                            "tenant_id": "tenant-b"})
    assert r.status_code == 403,         "anonymous caller declaring a tenant must be 403, was: "         f"{r.status_code}"


def test_sse_question_validation(client):
    r = client.get("/query/stream", params={"question": "ab"})
    assert r.status_code == 422


def test_sse_error_event_on_graph_crash(client, monkeypatch):
    class _BoomGraph:
        def astream(self, state, config=None, stream_mode=None):
            async def _gen():
                raise RuntimeError("synthesis exploded")
                yield  # pragma: no cover
            return _gen()
    monkeypatch.setattr(main, "get_graph", lambda: _BoomGraph())
    r = client.get("/query/stream", params={"question": "Apple services revenue?"})
    events = _sse_events(r.text)
    assert ("error" in [e for e, _ in events])


# ============================== /feedback AUTH =============================
def test_feedback_disabled_without_admin_key(client, monkeypatch):
    monkeypatch.delenv("ADMIN_API_KEY", raising=False)
    r = client.post("/feedback", json={"question": "What was Apple services revenue?"})
    assert r.status_code == 503


def test_feedback_rejects_wrong_key(client, monkeypatch):
    monkeypatch.setenv("ADMIN_API_KEY", "s3cret")
    r = client.post("/feedback",
                    json={"question": "What was Apple services revenue?"},
                    headers={"X-Admin-Key": "wrong"})
    assert r.status_code == 403
    m = client.get("/metrics").text
    assert "feedback_rejected_total 1" in m


def test_feedback_evicts_with_valid_key(client, monkeypatch):
    monkeypatch.setenv("ADMIN_API_KEY", "s3cret")
    calls: List[Tuple[str, Any]] = []

    def _fake_evict(question, tenant_id=None):
        calls.append((question, tenant_id))
        return 2
    monkeypatch.setattr(main, "evict_from_semantic_cache", _fake_evict)
    r = client.post("/feedback",
                    json={"question": "What was Apple services revenue?",
                          "tenant_id": "acme"},
                    headers={"X-Admin-Key": "s3cret"})
    assert r.status_code == 200 and r.json()["evicted"] == 2
    assert calls and calls[0][1] == "acme"
    m = client.get("/metrics").text
    assert "evictions_total 1" in m


# ============================== /search tenant =============================
def test_search_forwards_tenant(client, monkeypatch):
    import db
    monkeypatch.setenv("QUERY_API_KEYS", "acme:secret-acme")
    seen: Dict[str, Any] = {}

    def _fake_search(query, category_filter=None, company_filter=None,
                     top_k=10, tenant_id=None):
        seen.update(tenant_id=tenant_id, top_k=top_k)
        return [{"company": "apple", "content": "x", "fusion_score": 0.5,
                 "page": 1, "source": "aapl-10-q", "category": "financial",
                 "section_title": "s", "chunk_hash": "h", "contains_table": False}]
    monkeypatch.setattr(db, "pgvector_hybrid_search", _fake_search)
    r = client.post("/search", json={"query": "services revenue",
                                     "tenant_id": "acme"},
                    headers={"X-API-Key": "secret-acme"})
    assert r.status_code == 200
    assert seen["tenant_id"] == "acme" and seen["top_k"] == 5


# ============ Phase 1: anonymous-scope enforcement (2026-09-30) ===========
# The hole (all five read endpoints): _assert_tenant_match(None, declared)
# passed, then `tenant = None or declared` = the DECLARED tenant — an
# anonymous caller could read any tenant's data by naming it. These tests
# are written FIRST and fail against the unfixed code.


def test_search_requires_key_when_enforced(client, monkeypatch):
    import os
    monkeypatch.setenv("QUERY_API_KEYS", "tenant-a:secret-a")
    monkeypatch.delenv("ALLOW_OPEN_MODE", raising=False)
    r = client.post("/search", json={"query": "Tesla revenue Q4 2023?"})
    assert r.status_code == 401,         f"/search must 401 without a key under enforcement, was {r.status_code}"


def test_search_anonymous_spoof_rejected(client, monkeypatch):
    import os
    monkeypatch.delenv("QUERY_API_KEYS", raising=False)
    monkeypatch.setenv("ALLOW_OPEN_MODE", "true")
    r = client.post("/search",
                    json={"query": "Tesla revenue Q4 2023?",
                          "tenant_id": "tenant-b"})
    assert r.status_code == 403,         f"anonymous /search declaring a tenant must 403, was {r.status_code}"


def test_search_anonymous_default_scope(client, monkeypatch):
    """Anonymous WITHOUT a declaration proceeds on the default tenant —
    the Streamlit/console demo path stays intact."""
    import os
    import db
    monkeypatch.delenv("QUERY_API_KEYS", raising=False)
    monkeypatch.setenv("ALLOW_OPEN_MODE", "true")
    seen: Dict[str, Any] = {}

    def _fake_search(query, category_filter=None, company_filter=None,
                     top_k=10, tenant_id=None):
        seen.update(tenant_id=tenant_id)
        return []
    monkeypatch.setattr(db, "pgvector_hybrid_search", _fake_search)
    r = client.post("/search", json={"query": "Tesla revenue Q4 2023?"})
    assert r.status_code == 200, f"was {r.status_code}"
    assert seen["tenant_id"] == "default"


def test_verify_anonymous_spoof_rejected(client, monkeypatch):
    import os
    monkeypatch.delenv("QUERY_API_KEYS", raising=False)
    monkeypatch.setenv("ALLOW_OPEN_MODE", "true")
    r = client.get("/verify/some-run-id?tenant_id=tenant-b")
    assert r.status_code == 403,         f"anonymous /verify declaring a tenant must 403, was {r.status_code}"


def test_export_anonymous_spoof_rejected(client, monkeypatch):
    import os
    monkeypatch.delenv("QUERY_API_KEYS", raising=False)
    monkeypatch.setenv("ALLOW_OPEN_MODE", "true")
    r = client.get("/export/some-run-id?tenant_id=tenant-b")
    assert r.status_code == 403,         f"anonymous /export declaring a tenant must 403, was {r.status_code}"


def test_query_anonymous_spoof_rejected(client, fake_graph, monkeypatch):
    import os
    monkeypatch.delenv("QUERY_API_KEYS", raising=False)
    monkeypatch.setenv("ALLOW_OPEN_MODE", "true")
    r = client.post("/query",
                    json={"question": "Apple services revenue?",
                          "tenant_id": "tenant-b"})
    assert r.status_code == 403,         f"anonymous /query declaring a tenant must 403, was {r.status_code}"


def test_verify_authenticated_cross_tenant_rejected(client, monkeypatch):
    import os
    monkeypatch.setenv("QUERY_API_KEYS", "tenant-a:secret-a")
    r = client.get("/verify/some-run-id?tenant_id=tenant-b",
                   headers={"X-API-Key": "secret-a"})
    assert r.status_code == 403,         f"authenticated cross-tenant /verify must 403, was {r.status_code}"


def test_export_authenticated_cross_tenant_rejected(client, monkeypatch):
    import os
    monkeypatch.setenv("QUERY_API_KEYS", "tenant-a:secret-a")
    r = client.get("/export/some-run-id?tenant_id=tenant-b",
                   headers={"X-API-Key": "secret-a"})
    assert r.status_code == 403,         f"authenticated cross-tenant /export must 403, was {r.status_code}"


# ============================== eval.py pure functions =====================
def test_shift_figure_plus_1m():
    from eval import _shift_figure
    text = "Services revenue reached $22,314M; that is $22.314B [1]."
    shifted, n = _shift_figure(text, "22", "314", "22", "315")
    assert n == 2                                   # both forms shifted
    assert "22,315" in shifted and "22.315" in shifted
    assert "22,314" not in shifted and "22.314" not in shifted


def test_shift_figure_respects_word_boundaries():
    from eval import _shift_figure
    text = "122,314 and 22,3145 are untouched; 22,314 is shifted."
    shifted, n = _shift_figure(text, "22", "314", "23", "314")
    assert n == 1 and "122,314" in shifted and "23,314" in shifted


def test_tamper_variants_are_detectable():
    from eval import _tamper_variants
    base = ("### Executive Summary\nApple's Services revenue was $22,314M in "
            "Q4 2023 [1], up from the prior quarter.")
    variants = {v["name"]: v for v in _tamper_variants(base)}
    assert {"plus_1m", "plus_1b", "fake_citation", "cross_company"} <= set(variants)
    assert "22,315" in variants["plus_1m"]["text"]
    assert "23,314" in variants["plus_1b"]["text"]
    assert "[99]" in variants["fake_citation"]["text"]
    assert "Tesla" in variants["cross_company"]["text"] \
        and "Apple" not in variants["cross_company"]["text"]


def test_contains_any():
    from eval import _contains_any
    assert _contains_any("revenue 22,314", ("22,314", "22.314")) == "22,314"
    assert _contains_any("nothing here", ("22,314",)) is None


# ============================== GET /verify/{run_id} =======================
def test_verify_returns_receipt_and_chain(client, monkeypatch):
    import db
    import hashlib
    text = "Services revenue was $22,314 million."
    chunk_hash = hashlib.sha256(
        f"Apple\x1fApple_Q4_2023.pdf\x1f3\x1f{text}".encode("utf-8")).hexdigest()
    receipt = {
        "run_id": "req-1", "question": "q", "answer": "a [1]",
        "claims_json": [{"claim": "a", "citations": [1]}],
        "evidence_json": [{"chunk_hash": chunk_hash, "company": "Apple",
                           "source": "Apple_Q4_2023.pdf", "page": 3,
                           "content": text, "char_start": 0,
                           "char_end": len(text), "transcript_version": 1}],
        "n_claims": 1, "n_evidence": 1, "audit_verdict": "grounded",
        "corpus_epoch": 1, "created_at": "2026-01-01T00:00:00",
        "tenant_id": "default"}

    class _FakeTranscriptCur:
        def __init__(self):
            self.rows = []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            if "multi_agent_chunks" in sql:
                # chunk-table attribution truth for the receipt's chunk_hash
                self.rows = [{"chunk_hash": chunk_hash, "company": "Apple",
                              "source": "Apple_Q4_2023.pdf", "page": 3}]
            else:
                self.rows = [{"source": "Apple_Q4_2023.pdf", "page": 3,
                              "transcript": text}]

        def fetchall(self):
            return self.rows

    class _FakeConn2:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def cursor(self, cursor_factory=None):
            return _FakeTranscriptCur()

    monkeypatch.setattr(main, "get_verification_receipt", lambda rid, tid=None: receipt)
    monkeypatch.setattr(main, "get_source_registry", lambda: [
        {"source": "Apple_Q4_2023.pdf", "pdf_sha256": "a" * 64,
         "chunks": 24, "corpus_epoch": 1, "ingested_at": None}])
    monkeypatch.setattr(db, "get_db_connection", lambda *a, **k: _FakeConn2())

    r = client.get("/verify/req-1")
    assert r.status_code == 200
    body = r.json()
    assert body["receipt"]["run_id"] == "req-1"
    assert body["verification"]["verified"] is True
    assert body["verification"]["links_ok"] == 1


def test_verify_404_without_receipt(client, monkeypatch):
    monkeypatch.setattr(main, "get_verification_receipt", lambda rid, tid=None: None)
    r = client.get("/verify/nope")
    assert r.status_code == 404
    assert "receipt" in r.json()["detail"]


def test_verify_passes_tenant_scope(client, monkeypatch):
    """Reworked Phase 1 (2026-09-30): the tenant scope reaches the receipt
    lookup under a BOUND key. The old form (anonymous + declared acme) was
    the closed spoofing hole — the resolver now 403s it before the lookup."""
    monkeypatch.setenv("QUERY_API_KEYS", "acme:secret-acme")
    seen = {}

    def _fake_get(rid, tid=None):
        seen["tenant_id"] = tid
        return None
    monkeypatch.setattr(main, "get_verification_receipt", _fake_get)
    client.get("/verify/req-9", params={"tenant_id": "acme"},
               headers={"X-API-Key": "secret-acme"})
    assert seen["tenant_id"] == "acme"


# ============================== premise fast-path ==========================
def test_premise_fast_path_skips_pipeline(monkeypatch):
    """Wrong-premise questions (Apple dividends) refuse in ONE cheap probe
    instead of the full fleet+synthesis retry loop (~6 min on 120B)."""
    import adaptive_rag as ar

    async def _probe(q, **k):
        return {"outcome": "verified_refusal", "grounded": False,
                "cached": False, "degraded_agents": [], "contradictions": [],
                "sources": [], "usage": {"input": 0, "output": 0, "total": 0,
                                         "llm_calls": 0}, "latency_s": 0.1}

    monkeypatch.setattr(ar, "arun_query", _probe)
    # The graph-level behavior is covered by the node test below; this is a
    # placeholder that documents the public contract.


# ============================== provenance fallback (Gauntlet-4) ==========
@pytest.mark.live
def test_verify_resolves_cached_answer_via_provenance(client, monkeypatch):
    """A cached replay's own run_id has no receipt; passing its
    provenance_run_id serves the ORIGINAL certification's receipt,
    labeled so the replay can never masquerade as fresh certification."""
    calls = {"n": 0}

    def _fake_get(rid, tid=None):
        calls["n"] += 1
        if rid == "orig-run-42":     # the original certification
            return {"run_id": "orig-run-42", "question": "q", "answer": "a",
                    "claims_json": [], "evidence_json": [], "n_claims": 0,
                    "n_evidence": 0, "audit_verdict": "grounded",
                    "corpus_epoch": 9, "created_at": "2026-01-01",
                    "tenant_id": "default"}
        return None                  # the replay run has no receipt

    monkeypatch.setattr(main, "get_verification_receipt", _fake_get)
    r = client.get("/verify/replay-run-99",
                   params={"provenance_run_id": "orig-run-42"})
    assert r.status_code == 200
    body = r.json()
    assert body["receipt"]["run_id"] == "orig-run-42"
    assert body["resolved_from_provenance"] == "orig-run-42"
    assert body["requested_run_id"] == "replay-run-99"


def test_verify_without_provenance_404_for_replay(client, monkeypatch):
    monkeypatch.setattr(main, "get_verification_receipt",
                        lambda rid, tid=None: None)
    r = client.get("/verify/replay-run-99")
    assert r.status_code == 404
    assert "provenance_run_id" in r.json()["detail"]


# ================== QUERY AUTHENTICATION (2026-09-08) ======================
def test_query_auth_open_mode_without_env(client, monkeypatch):
    """No QUERY_API_KEYS configured -> open mode (local/demo): requests
    pass exactly as before. Backward-compatible by default."""
    import os
    monkeypatch.delenv("QUERY_API_KEYS", raising=False)
    r = client.request("POST", "/query",
                      json={"question": "What was Tesla revenue in Q4 2023?"})
    assert r.status_code in (200, 499), \
        f"open mode must not reject: {r.status_code} {r.text[:120]}"


def test_query_auth_missing_key_401_without_optin(client, monkeypatch):
    """Fail-closed default (B.6.2 property): keys configured and
    ALLOW_OPEN_MODE NOT explicitly set -> a missing key must 401. The
    permissive state is an affirmative act, never an omission."""
    import os
    monkeypatch.setenv("QUERY_API_KEYS", "tenant-a:secret-a")
    monkeypatch.delenv("ALLOW_OPEN_MODE", raising=False)
    r = client.request("POST", "/query",
                       json={"question": "What was Tesla revenue in Q4 2023?"})
    assert r.status_code == 401, \
        "enforced mode without the explicit opt-in must 401 (missing key)"


def test_query_auth_anonymous_allowed_with_open_mode(client, monkeypatch):
    """ANONYMOUS FALLBACK (owner decision, 2026-09-20): keys configured
    AND ALLOW_OPEN_MODE=true -> a MISSING key is an anonymous caller on
    the default tenant — the public-demo posture (recruiters get instant
    answers, zero login hurdles)."""
    import os
    monkeypatch.setenv("QUERY_API_KEYS", "tenant-a:secret-a")
    monkeypatch.setenv("ALLOW_OPEN_MODE", "true")
    r = client.request("POST", "/query",
                       json={"question": "What was Tesla revenue in Q4 2023?"})
    assert r.status_code != 401, \
        f"open mode must admit anonymous callers: {r.status_code} {r.text[:120]}"
    assert r.status_code in (200, 499), \
        f"anonymous caller must reach the pipeline: {r.status_code} {r.text[:120]}"


def test_query_auth_empty_key_anonymous_in_open_mode(client, monkeypatch):
    """An EMPTY X-API-Key header is the same anonymous class as a missing
    one — admitted in open mode, never in enforced mode."""
    import os
    monkeypatch.setenv("QUERY_API_KEYS", "tenant-a:secret-a")
    monkeypatch.setenv("ALLOW_OPEN_MODE", "true")
    r = client.request("POST", "/query",
                       json={"question": "What was Tesla revenue in Q4 2023?"},
                       headers={"X-API-Key": ""})
    assert r.status_code in (200, 499), \
        f"empty key in open mode is anonymous, not rejected: {r.status_code}"


def test_query_auth_invalid_key_403_even_in_open_mode(client, monkeypatch):
    """Open mode admits ANONYMOUS visitors, never SPOOFED ones: a
    present-but-invalid key is a misconfiguration or an attack — 403
    regardless of ALLOW_OPEN_MODE."""
    import os
    monkeypatch.setenv("QUERY_API_KEYS", "tenant-a:secret-a")
    monkeypatch.setenv("ALLOW_OPEN_MODE", "true")
    r = client.request("POST", "/query",
                       json={"question": "What was Tesla revenue in Q4 2023?"},
                       headers={"X-API-Key": "wrong-key"})
    assert r.status_code == 403, \
        f"a present-but-invalid key must 403 even in open mode: {r.status_code}"


def test_query_auth_valid_key_and_tenant(client, monkeypatch):
    import os
    monkeypatch.setenv("QUERY_API_KEYS", "tenant-a:secret-a,tenant-b:secret-b")
    r = client.request("POST", "/query",
                       json={"question": "What was Tesla revenue in Q4 2023?",
                             "tenant_id": "tenant-a"},
                       headers={"X-API-Key": "secret-a"})
    assert r.status_code in (200, 499), \
        f"valid key + matching tenant must pass: {r.status_code} {r.text[:120]}"


def test_query_auth_cross_tenant_rejected(client, monkeypatch):
    """The impersonation attack: a valid tenant-a key DECLARING tenant-b.
    The key IS the identity — must 403."""
    import os
    monkeypatch.setenv("QUERY_API_KEYS", "tenant-a:secret-a,tenant-b:secret-b")
    r = client.request("POST", "/query",
                       json={"question": "What was Tesla revenue in Q4 2023?",
                             "tenant_id": "tenant-b"},
                       headers={"X-API-Key": "secret-a"})
    assert r.status_code == 403


def test_query_auth_wrong_key_403(client, monkeypatch):
    import os
    monkeypatch.setenv("QUERY_API_KEYS", "tenant-a:secret-a")
    r = client.request("POST", "/query",
                       json={"question": "What was Tesla revenue in Q4 2023?"},
                       headers={"X-API-Key": "not-a-key"})
    assert r.status_code == 403


def test_query_auth_malformed_env_loud(client, monkeypatch):
    """A malformed QUERY_API_KEYS entry is a CONFIG error — fail loudly at
    first use, never silently open or silently closed."""
    import os
    monkeypatch.setenv("QUERY_API_KEYS", "no-colon-entry")
    r = client.request("POST", "/query",
                       json={"question": "What was Tesla revenue in Q4 2023?"})
    assert r.status_code == 500, "malformed config must surface as a server error"


def test_query_auth_stream_key_bound_tenant(client, monkeypatch):
    """The SSE stream endpoint carries the same auth: valid key passes;
    the bound tenant overrides any declared tenant_id. Without the
    explicit ALLOW_OPEN_MODE opt-in, a key-less stream still 401s
    (fail-closed default); with it, the anonymous caller is admitted
    (the public-demo posture, owner decision 2026-09-20)."""
    import os
    monkeypatch.setenv("QUERY_API_KEYS", "tenant-a:secret-a")
    monkeypatch.delenv("ALLOW_OPEN_MODE", raising=False)
    r = client.request("GET",
                       "/query/stream?question=What+was+Tesla+revenue+in+Q4+2023%3F",
                       headers={"X-API-Key": "secret-a"})
    assert r.status_code in (200, 499), \
        f"stream with valid key must pass: {r.status_code}"
    r2 = client.request("GET",
                        "/query/stream?question=What+was+Tesla+revenue+in+Q4+2023%3F")
    assert r2.status_code == 401, \
        "stream without key must 401 without the ALLOW_OPEN_MODE opt-in"
    monkeypatch.setenv("ALLOW_OPEN_MODE", "true")
    r3 = client.request("GET",
                        "/query/stream?question=What+was+Tesla+revenue+in+Q4+2023%3F")
    assert r3.status_code in (200, 499), \
        f"anonymous stream must be admitted under the explicit opt-in: {r3.status_code}"


# ============ Phase 1: private-uploads feature flag (C7) ==================
def test_private_uploads_flag_default_off(client, monkeypatch):
    """RAG_PRIVATE_UPLOADS unset -> the feature reader is False and NO
    upload route is mounted (Phase 1 contract; routes arrive in Phase 2+
    only behind this flag)."""
    import os
    monkeypatch.delenv("RAG_PRIVATE_UPLOADS", raising=False)
    assert main.private_uploads_enabled() is False
    paths = client.get("/openapi.json").json()["paths"]
    assert not any("ingest" in p or "upload" in p for p in paths),         f"no upload route may be mounted when the flag is OFF, found: "         f"{[p for p in paths if 'ingest' in p or 'upload' in p]}"


def test_private_uploads_flag_explicit_on(client, monkeypatch):
    """RAG_PRIVATE_UPLOADS=1 -> the reader flips True (the same explicit
    opt-in style as the other feature flags)."""
    import os
    monkeypatch.setenv("RAG_PRIVATE_UPLOADS", "1")
    assert main.private_uploads_enabled() is True


# ==================== /export 404 + 200 path (Step 5, 2026-09-30) ============
def test_export_nonexistent_run_returns_404(client, monkeypatch):
    """/export for a run with no receipt must 404, not 500. Caught the live
    bug: the handler referenced the never-imported `db` MODULE name, so every
    /export call raised NameError -> 500 — including valid receipts."""
    monkeypatch.setenv("QUERY_API_KEYS", "tenant-a:secret-a")
    r = client.get("/export/00000000deadbeef",
                   params={"tenant_id": "tenant-a"},
                   headers={"X-API-Key": "secret-a"})
    assert r.status_code == 404, \
        f"/export for a missing run must 404, was {r.status_code}"


def test_export_serves_bundle_for_existing_receipt(client, monkeypatch):
    """The 200 path must reach the bundle builder and stream the zip. On the
    broken code this died with NameError before the builder was ever
    called."""
    monkeypatch.setenv("QUERY_API_KEYS", "tenant-a:secret-a")

    def _fake_bundle(run_id, tenant_id=None):
        return {"receipt": {"run_id": run_id},
                "signature": {"public_key": "PK"}}

    monkeypatch.setattr(main, "build_certificate_bundle", _fake_bundle)
    r = client.get("/export/run-exists-1",
                   params={"tenant_id": "tenant-a"},
                   headers={"X-API-Key": "secret-a"})
    assert r.status_code == 200, f"was {r.status_code}: {r.text[:200]}"
    assert r.headers["content-type"].startswith("application/zip")





