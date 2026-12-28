"""
DB test suite.
- UNIT tests: pure logic, no DB. Run everywhere.
- INTEGRATION tests: marked 'integration', auto-skip unless BOTH the admin and
  runtime database paths are REACHABLE. Namespaced under test_* tenants, self-cleaning.
"""
import os
import uuid
from pathlib import Path


def _ensure_db_url_for_unit_tests() -> None:


    """Unit tests construct Settings, which requires a database_url to exist.

    PRECEDENCE GOTCHA (the bug this replaces): an environment variable BEATS the
    .env file in pydantic-settings. Blindly os.environ.setdefault()-ing a dummy
    shadows the real URL that lives only in .env — the normal local setup — and
    silently points the runtime pool at localhost. So: inject the dummy ONLY when
    neither the process env NOR the .env file provides a URL."""
    for name in ("DB_DATABASE_URL", "NEON_DATABASE_URL"):
        if os.getenv(name):
            return
    env_file = Path(".env")
    if env_file.exists():
        text = env_file.read_text(encoding="utf-8")
        if "DB_DATABASE_URL=" in text or "NEON_DATABASE_URL=" in text:
            return
    os.environ["DB_DATABASE_URL"] = "postgresql://unit:unit@localhost:5432/unit"


_ensure_db_url_for_unit_tests()
import db  # noqa: E402

import pytest  # noqa: E402
import provider
integration = pytest.mark.integration


# ===========================================================================
# UNIT TESTS (no DB)
# ===========================================================================
def test_cache_key_scope_separation():
    """Different filters / tenants / years must never share cache entries."""
    from db import build_cache_key
    base = build_cache_key("what was revenue", None, "default")
    assert base != build_cache_key("what was revenue", {"companies": "tesla"}, "default")
    assert base != build_cache_key("what was revenue", None, "acme")
    assert base != build_cache_key("what was revenue in 2024", None, "default")


def test_cache_key_query_normalization():
    from db import build_cache_key
    assert (build_cache_key("  What   WAS Revenue ", None, "t")
            == build_cache_key("what was revenue", None, "t"))


def test_eviction_radius_equals_hit_radius():
    """THE v1 bug: hits served at sim>=0.85 but eviction deleted at sim>=0.93 —
    poison survived its own purge. One shared constant must drive both —
    the lookup radius and the save path's NOT EXISTS dedup radius both
    derive from cfg.cache_similarity (now near-exact 0.985 per the
    2026-09-13 threshold-inversion fix)."""
    import inspect
    from db import get_settings
    cfg = get_settings()
    assert round(1.0 - cfg.cache_similarity, 4) == 0.015
    import db as db_mod
    assert "cfg.cache_similarity" in inspect.getsource(
        db_mod.save_to_semantic_cache), \
        "save-side dedup must derive its radius from cfg.cache_similarity"


def test_normalize_filters_drops_empty_values():
    from db import _normalize_filters
    assert _normalize_filters({"company": " Tesla ", "year": "", "q": None}) \
        == {"company": "Tesla"}


# ===========================================================================
# INTEGRATION TESTS
# ===========================================================================
TENANT_A = "test_acme"
TENANT_B = "test_globex"


@pytest.fixture(scope="session")
def db_env():
    """Integration gate: BOTH identity paths must be reachable, else skip.
    Probing only admin would let a poisoned runtime URL produce five messy
    failures instead of one clean skip — the exact bug this fixture replaces."""
    from db import admin_connection, get_db_connection
    try:
        with admin_connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT 1;")
        with get_db_connection(tenant_id="__probe__") as conn, conn.cursor() as cur:
            cur.execute("SELECT 1;")
    except Exception:
        pytest.skip("Database not reachable on both identity paths — skipping integration tests")


@pytest.fixture()
def clean_test_tenants(db_env):
    from db import admin_connection

    def _purge():
        with admin_connection() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM semantic_cache WHERE tenant_id IN (%s, %s);",
                        (TENANT_A, TENANT_B))

    _purge()
    yield
    _purge()


@integration
def test_rls_fail_closed_unscoped_query(clean_test_tenants):
    """THE security guarantee: a future dev's unscoped query sees NOTHING of
    other tenants. This exact scenario was a live leak before the role split."""
    from db import save_to_semantic_cache, get_db_connection
    marker = uuid.uuid4().hex[:8]
    assert save_to_semantic_cache(
        f"acme secret query {marker}", {"answer": "acme-only"}, tenant_id=TENANT_A)

    with get_db_connection(tenant_id=TENANT_B) as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM semantic_cache;")   # unscoped ON PURPOSE
        assert cur.fetchone()[0] == 0


@integration
def test_rls_admin_path_still_operates(clean_test_tenants):
    from db import save_to_semantic_cache, admin_connection
    marker = uuid.uuid4().hex[:8]
    assert save_to_semantic_cache(
        f"acme secret query {marker}", {"answer": "x"}, tenant_id=TENANT_A)
    with admin_connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM semantic_cache WHERE tenant_id = %s;",
                    (TENANT_A,))
        assert cur.fetchone()[0] >= 1


@integration
def test_cache_roundtrip_and_scope_separation(clean_test_tenants):
    from db import check_semantic_cache, save_to_semantic_cache
    q = f"apple total net sales q4 {uuid.uuid4().hex[:8]}"
    apple = {"companies": "apple"}
    tesla = {"companies": "tesla"}
    # Tenant-scoped on purpose: clean_test_tenants purges before/after, keeping
    # the miss assertion hermetic. (In the default tenant this exact template is
    # NOT hermetic — bge embeddings of a uuid-swapped template stay > 0.92
    # similar, so rows left by earlier runs fuzzy-hit the "miss" check.)
    assert check_semantic_cache(q, filters=apple, tenant_id=TENANT_A) is None
    assert save_to_semantic_cache(q, {"answer": "89.5B"}, filters=apple,
                                  tenant_id=TENANT_A)
    assert check_semantic_cache(q, filters=apple, tenant_id=TENANT_A) is not None
    assert check_semantic_cache(q, filters=tesla, tenant_id=TENANT_A) is None


@integration
def test_migration_is_incremental(db_env):
    """First call syncs (no-op on an already-synced DB); second call MUST also
    be a no-op. Requires corpus_chunks.jsonl + manifest in the working dir."""
    from db import migrate_from_manifest
    r1 = migrate_from_manifest()
    assert not r1.failed
    r2 = migrate_from_manifest()
    assert not r2.reindexed and not r2.deleted_orphaned and not r2.failed


@integration
def test_search_returns_citation_fields(db_env):
    from db import pgvector_hybrid_search
    rows = pgvector_hybrid_search("Tesla vehicle delivery numbers", top_k=3)
    if not rows:
        pytest.skip("corpus empty — run migrate_from_manifest first")
    assert "chunk_hash" in rows[0] and "id" in rows[0]


@integration
def test_runtime_identity_guard_passes(db_env):
    """On correct infra (app_rag) this is a no-op; on a superuser/BYPASSRLS
    runtime URL it raises — the exact regression it exists to catch."""
    from db import verify_rls_runtime_identity
    verify_rls_runtime_identity()

def test_reingest_flow_calls_transcript_sync():
    """Deep-dive finding (2026-09-10): sync_page_transcripts was defined
    but NEVER CALLED — a re-ingest would DELETE+reinsert chunks and bump
    the epoch while page_transcripts silently held the OLD corpus text.
    The db.py main entry must sync transcripts after migrate_from_manifest
    WHEN (and only when) the corpus changed. Source-level contract test:
    the __main__ block references sync after migrate."""
    import re
    src = open(Path(__file__).parent.parent / "db.py", encoding="utf-8").read()
    main_block = src[src.index('if __name__ == "__main__":'):]
    m_migrate = main_block.index("migrate_from_manifest()")
    m_sync = main_block.index("sync_page_transcripts()")
    m_bump_in_migrate = src.index("bump_corpus_epoch()")  # inside migrate
    assert m_migrate < m_sync, \
        "transcript sync must run AFTER migrate (it reads the new epoch)"
    # migrate itself bumps BEFORE returning; sync reads corpus_state fresh.
    assert "if report.reindexed or report.deleted_orphaned:" in main_block, \
        "sync must be conditional on the corpus actually changing"


def test_verify_named_statuses_on_epoch_collision():
    """The three named failure statuses a cross-epoch verify can produce —
    regression-locked so a re-ingest can never make an old receipt
    silently pass: unknown_chunk (hash deleted by re-ingest),
    transcript_missing (page row gone), span/hash mismatch."""
    # Pure contract check: the statuses exist in the verify chain and the
    # verified computation requires ALL links ok.
    src = open(Path(__file__).parent.parent / "db.py", encoding="utf-8").read()
    for status in ("unknown_chunk", "transcript_missing",
                   "span_out_of_bounds", "attribution_mismatch"):
        assert f'"{status}"' in src, f"{status} must remain a named status"
    assert "links_ok == links_checked" in src, \
        "verified requires every single link to pass — no averaging"


def test_pool_bounded_wait_absorbs_burst(monkeypatch):
    """Concurrency-audit finding (2026-09-10): psycopg2's ThreadedConnection
    pool RAISES PoolError instantly on exhaustion (never blocks — verified
    3 parallel specialist searches = 24 concurrent _db_calls against
    pool_max=15: without a wait, ~9 calls fail loudly mid-run. The checkout
    now waits up to DB_POOL_WAIT_S (poll 0.2s) before raising — the burst
    drains through the pool as connections are released (~ms per checkout),
    and only a genuinely saturated pool still fails, loudly."""
    import time as _time
    from psycopg2 import pool as _pgpool

    state = {"free": 0, "checked_out": 0}   # exhausted at entry — the burst state

    class _FakeConn:
        autocommit = False

        def cursor(self):
            class _Cur:
                def __enter__(self):
                    return self
                def __exit__(self, *a):
                    return False
                def execute(self, *a):
                    return None
            return _Cur()

    class _FakePool:
        def getconn(self):
            if state["free"] > 0:
                state["free"] -= 1
                return _FakeConn()
            raise _pgpool.PoolError("connection pool exhausted")

        def putconn(self, conn, close=False):
            state["free"] += 1

    monkeypatch.setattr(db, "_db_pool", _FakePool())
    monkeypatch.setattr(db, "init_pool", lambda: None)
    monkeypatch.setattr(db, "_configure_session", lambda conn: None)

    class _WaitSettings:
        pool_wait_s = 0.6
    monkeypatch.setattr(db, "get_settings", lambda: _WaitSettings())

    # Exhausted at t=0; a connection frees at ~0.3s -> checkout must WAIT
    # and succeed, not raise.
    import threading as _th

    def _free_soon():
        _time.sleep(0.3)
        state["free"] += 1

    _th.Thread(target=_free_soon, daemon=True).start()
    t0 = _time.perf_counter()
    conn = db._checkout_healthy_connection()
    waited = _time.perf_counter() - t0
    assert conn is not None
    assert waited >= 0.25, f"checkout must wait for the freed slot, waited {waited:.2f}s"

    # A pool that never frees: still fails loudly after the bounded wait.
    state["free"] = 0

    class _ShortWaitSettings:
        pool_wait_s = 0.4
    monkeypatch.setattr(db, "get_settings", lambda: _ShortWaitSettings())
    t0 = _time.perf_counter()
    try:
        db._checkout_healthy_connection()
        raised = False
    except _pgpool.PoolError:
        raised = True
    waited = _time.perf_counter() - t0
    assert raised, "a genuinely saturated pool must still fail loudly"
    assert 0.3 <= waited < 2.0, "fail after the bounded window, not instantly, not forever"


# ==================== semantic-cache replay threshold (2026-09-13) ==========
def test_cache_similarity_is_near_exact_only():
    """CACHE THRESHOLD INVERSION (live-caught 2026-09-13, measured on
    bge-small-en-v1.5 question embeddings):
      - 'What was Apple Services revenue in Q4 2023?' vs 'What were Apple's
        Products revenue VERSUS Services revenue in Q4 2023?' → sim 0.952
        — DIFFERENT intent, yet ABOVE the old 0.92 threshold: a
        Services-only brief would replay for a comparison ask.
      - True paraphrases ('total automotive revenues' vs 'automotive
        segment revenues ... fiscal quarter') → sim 0.856-0.875 — BELOW
        0.92: legit replays never fired.
    The embedder clusters by TOPIC, not intent — no threshold separates
    them. Replay is therefore NEAR-EXACT ONLY (0.985): identical re-asks
    embed at dist ~0 and hit; everything else pays full price and is
    never wrong. This also dissolves the self-heal deadlock: the legacy
    near-entry (0.952) no longer satisfies the save path's NOT EXISTS
    dedup, so fresh certifications write through."""
    import adaptive_rag as ar
    import db as db_mod

    assert db_mod.get_settings().cache_similarity == 0.985
    assert provider.get_settings().cache_similarity == 0.985, \
        "the two Settings objects must agree — check_cache_node passes " \
        "the adaptive_rag value into db.check_semantic_cache"


# ==================== embedding-geometry pin (2026-09-13) ===================
# The threshold-inversion class made UNREPEATABLE: assert the MEASURED
# geometry that justified cache_similarity=0.985, using the local ONNX
# embedder (zero API, zero DB). If the embedder model, its query prefix,
# or the threshold ever drifts, this test pins which side of the line the
# real pairs sit on — before any live query can replay a wrong answer.
def test_embedding_geometry_supports_near_exact_replay():
    """MEASURED CLAIM (bge-small-en-v1.5, 'Represent this sentence...'
    prefix): question embeddings cluster by TOPIC, not intent —
      identical questions        -> cosine dist ~0.00x (must HIT)
      same-topic DIFFERENT ask   -> dist ~0.03-0.16 (must MISS)
      true paraphrases           -> dist ~0.12-0.15 (must MISS: the
                                    correct price of never-wrong replay)
    If any assertion flips after a model/prefix/threshold change, the
    replay contract has silently broken: fix the threshold BEFORE a live
    query replays a Services-only brief for a Products-vs-Services ask."""
    import numpy as np
    from db import embed_query
    from provider import get_settings

    cfg = get_settings()
    threshold = cfg.cache_similarity          # 0.985
    radius = 1.0 - threshold                   # 0.015

    def dist(a, b):
        va, vb = np.asarray(embed_query(a)), np.asarray(embed_query(b))
        return float(1 - np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb)))

    # 1. IDENTICAL re-asks must hit (dist ~0 — the cache replay contract)
    assert dist("What was Apple's total net sales in Q4 2023?",
                "What was Apple's total net sales in Q4 2023?") <= radius

    # 2. Near-identical (typo) re-asks must still hit — that is the point
    assert dist("What was Apple's total net sales in Q4 2023?",
                "What was Apple's total net sales in Q4 2023") <= radius

    # 3. The LIVE cross-intent pair (threshold-inversion live case): a
    #    Services-only cached answer must NEVER replay for the comparison
    assert dist("What was Apple Services revenue in Q4 2023?",
                "What were Apple's Products revenue versus Services "
                "revenue in Q4 2023?") > radius

    # 4. Different metric, same company/topic — must miss
    assert dist("What was Apple's total net sales in Q4 2023?",
                "What was Apple Services revenue in Q4 2023?") > radius

    # 5. Paraphrase of a DIFFERENT question: same intent, different words
    #    (Tesla automotive paraphrase from the 2026-09-13 measurement) —
    #    must ALSO miss at 0.985: correctness (never-wrong replay) costs
    #    full price on paraphrases. If a future embedder/prefix clusters
    #    paraphrases inside ~0.015, reconsider — with MEASUREMENTS.
    assert dist("What was Tesla's total automotive revenues in Q4 2023?",
                "What did Tesla book in automotive segment revenues for "
                "the fiscal quarter ended December 31, 2023?") > radius




# ---------------------------------------------------------------------------
# health_check identity honesty (live finding 2026-12-14): /health must not
# report healthy via the ADMIN identity alone while the RUNTIME identity --
# the one every query uses -- is broken. Offline: both identities monkey-
# patched, no database touched.
# ---------------------------------------------------------------------------

def _mk_cursor():
    """psycopg2-shaped fake: fetchone lives ON the cursor (health_check's
    `cur.execute(...); cur.fetchone()` pattern)."""

    class _C:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, *a, **k):
            return None

        def fetchone(self):
            return (0,)

    return _C()


def _mk_conn():
    """A context-manager connection whose .cursor() is also a context
    manager (health_check uses `with conn, conn.cursor()`)."""
    class _Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def cursor(self, *a, **k):
            return _mk_cursor()

    return _Conn()


def test_health_check_degraded_when_runtime_identity_breaks(monkeypatch):
    """Admin view fine + runtime probe failing => status 'degraded' with the
    runtime error surfaced -- never a green light over a broken serving path."""

    monkeypatch.setattr(db, "admin_connection", lambda *a, **k: _mk_conn())

    def _boom(tenant_id=None):
        raise RuntimeError("password authentication failed for user 'app_rag'")

    monkeypatch.setattr(db, "get_db_connection", _boom)
    out = db.health_check()
    assert out["status"] == "degraded"
    assert out["runtime_identity"] == "unhealthy"
    assert "app_rag" in out["runtime_error"]


def test_health_check_unhealthy_when_admin_view_fails(monkeypatch):
    """Even the corpus view failing => 'unhealthy', and the function NEVER
    raises (a health endpoint that 500s is worse than a frown)."""

    def _boom(*a, **k):
        raise RuntimeError("connect timeout")

    monkeypatch.setattr(db, "admin_connection", _boom)
    out = db.health_check()
    assert out["status"] == "unhealthy"
    assert out["chunks"] is None
    assert "admin view failed" in out["error"]


def test_health_check_healthy_requires_both_identities(monkeypatch):
    """Both probes ok => healthy, with the runtime stamp present."""

    monkeypatch.setattr(db, "admin_connection", lambda *a, **k: _mk_conn())
    monkeypatch.setattr(db, "get_db_connection",
                        lambda tenant_id=None: _mk_conn())
    out = db.health_check()
    assert out["status"] == "healthy"
    assert out["runtime_identity"] == "ok"










# ============ Tier-1 RLS fail-closed unit tests (2026-12-25) ================
# verify_rls_runtime_identity() is covered live by the @integration test
# above; these pin its FAIL-CLOSED branches offline (mocked connection): a
# superuser or BYPASSRLS runtime role must raise -- RLS cannot enforce
# isolation behind such a role -- and a clean app_rag role must pass.

def _mk_rls_conn(user, bypasses):
    class _Cur:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, *a, **k):
            return None

        def fetchone(self):
            return (user, bypasses)

    class _Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def cursor(self, *a, **k):
            return _Cur()

    return _Conn()


def test_rls_guard_raises_on_superuser_runtime_role(monkeypatch):
    monkeypatch.setattr(db, "get_db_connection",
                        lambda tenant_id=None: _mk_rls_conn("postgres", True))
    with pytest.raises(RuntimeError, match="superuser or carries BYPASSRLS"):
        db.verify_rls_runtime_identity()


def test_rls_guard_raises_on_bypassrls_runtime_role(monkeypatch):
    monkeypatch.setattr(db, "get_db_connection",
                        lambda tenant_id=None: _mk_rls_conn("app_admin", True))
    with pytest.raises(RuntimeError, match="app_admin"):
        db.verify_rls_runtime_identity()


def test_rls_guard_passes_clean_runtime_role(monkeypatch):
    monkeypatch.setattr(db, "get_db_connection",
                        lambda tenant_id=None: _mk_rls_conn("app_rag", False))
    db.verify_rls_runtime_identity()      # must not raise
