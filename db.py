"""
Enterprise Vector Store, Hybrid Search & Semantic Cache — v2.4 (Migrations + CI)
===================================================================================
1. VERSIONED MIGRATIONS : Schema changes are append-only Migration entries applied
   atomically and recorded in schema_migrations. Re-running applies only new
   versions. Reviewable, repeatable, recorded (migration-runner pattern).
2. MANIFEST-DRIVEN SYNC : Ingestion's SHA256 manifest drives incremental
   re-indexing; changed sources get DELETE+reinsert; changes bump the corpus epoch.
3. CACHE CORRECTNESS    : Composite scope (query similarity + exact filters +
   embedding model + corpus epoch + tenant_id). Eviction radius == hit radius.
4. DEFENSE IN DEPTH     : App-level scoping OVER Postgres RLS. Two-tier identities:
   runtime = non-BYPASSRLS role (RLS enforces); admin = owner with explicit logged
   bypass. verify_rls_runtime_identity() rejects superuser/BYPASSRLS runtime roles.
5. FUZZY COMPANY MATCH  : pg_trgm, tuned threshold 0.15 ('Telsa' resolves).
6. POOL RESILIENCE      : Bounded-retry checkout, zero leak paths, keepalives,
   connect/statement timeouts.
7. EMBEDDING DISCIPLINE : Locked singleton; bge query prefix on QUERIES ONLY;
   raw ndarrays to pgvector's adapter; model stamped per row.
8. HONEST METRICS       : Inserted counts from RETURNING, counted only after COMMIT.

Interface (unchanged from v2.3):
  - pgvector_hybrid_search(..., tenant_id=None)      -> rows include id + chunk_hash
  - check_semantic_cache(query, filters=None, tenant_id=None)
  - save_to_semantic_cache(query, payload, filters=None, tenant_id=None)
  - evict_from_semantic_cache(query, tenant_id=None) # None = purge ALL tenants
"""

from __future__ import annotations

import atexit
import base64
import hashlib
import json
import logging
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Sequence, Set, Tuple

import psycopg2
from psycopg2 import extras, pool
from pgvector.psycopg2 import register_vector
from pydantic import AliasChoices, Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict
from tenacity import (
    Retrying,
    before_sleep_log,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from fastembed import TextEmbedding

from ingest import DocumentChunk

logger = logging.getLogger("PgVectorEngine")

TRANSIENT_DB_ERRORS = (psycopg2.OperationalError, psycopg2.InterfaceError)


# ===========================================================================
# 0. CONFIGURATION
# ===========================================================================
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DB_", env_file=".env", extra="ignore")

    # RUNTIME identity — MUST be a non-BYPASSRLS, non-superuser role (app_rag).
    database_url: str = Field(
        validation_alias=AliasChoices("DB_DATABASE_URL", "NEON_DATABASE_URL")
    )
    # OWNER identity — migrations, purges, stats. Falls back to runtime URL.
    admin_database_url: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("DB_ADMIN_DATABASE_URL", "NEON_ADMIN_DATABASE_URL"),
    )
    embed_model_name: str = "BAAI/bge-small-en-v1.5"
    embed_dim: int = 384
    query_prefix: str = "Represent this sentence for searching relevant passages: "

    pool_min: int = 2
    pool_max: int = 15
    # Concurrency-audit fix (2026-09-10): bounded wait for a busy pool
    # instead of psycopg2's instant PoolError on exhaustion.
    pool_wait_s: float = 5.0
    connect_timeout_s: int = 10
    statement_timeout_ms: int = 20_000
    hnsw_ef_search: int = 100

    # SEMANTIC-CACHE THRESHOLD (2026-09-13, measured on bge-small-en-v1.5):
    # question embeddings cluster by TOPIC, not intent — 'Services revenue'
    # vs 'Products revenue VERSUS Services revenue' scored sim 0.952 (false
    # match at 0.92: a Services-only brief replayed for a comparison ask)
    # while true paraphrases scored 0.856-0.875 (false misses). NO threshold
    # separates intent with this embedder, so the cache replays NEAR-EXACT
    # questions only: identical re-asks embed at dist ~0 and hit; anything
    # else pays full price and is never wrong. Correctness over hit-rate.
    cache_similarity: float = 0.985
    cache_ttl_days: int = 7
    migrate_batch_size: int = 64

    candidate_pool: int = 40
    rrf_k: int = 60

    # 0.3 default misses real typos; 0.25 missed 'telsa'->'tesla' (~0.20 sim).
    trgm_similarity_threshold: float = 0.15

    default_tenant: str = "default"

    jsonl_path: Path = Path("corpus_chunks.jsonl")
    manifest_path: Path = Path("corpus_chunks.manifest.json")


_settings: Optional[Settings] = None
_settings_lock = threading.Lock()


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        with _settings_lock:
            if _settings is None:
                try:
                    _settings = Settings()
                except Exception as exc:
                    raise RuntimeError(
                        "database_url missing: set DB_DATABASE_URL (runtime role) "
                        "and DB_ADMIN_DATABASE_URL (owner role) in .env"
                    ) from exc
    return _settings


# ===========================================================================
# 1. EMBEDDING (race-free singleton, explicit query/passage modes)
# ===========================================================================
_embedder: Optional[TextEmbedding] = None
_embedder_lock = threading.Lock()


def get_embedder() -> TextEmbedding:
    global _embedder
    if _embedder is None:
        with _embedder_lock:
            if _embedder is None:
                cfg = get_settings()
                logger.info("Loading FastEmbed ONNX model: %s ...", cfg.embed_model_name)
                _embedder = TextEmbedding(model_name=cfg.embed_model_name)
    return _embedder


def embed_query(text: str) -> Any:
    """Raw float32 ndarray — pgvector's registered adapter converts it natively.
    (Python-list conversion yields numpy.float32 scalars psycopg2 cannot adapt.)"""
    return list(get_embedder().embed([get_settings().query_prefix + text]))[0]


def embed_passages(texts: Sequence[str]) -> List[Any]:
    """Raw ndarrays, same adapter convention as queries."""
    return list(get_embedder().embed(list(texts)))


# ===========================================================================
# 2. CONNECTION POOL + TENANT BINDING (RLS enforcement point)
# ===========================================================================
_db_pool: Optional[pool.ThreadedConnectionPool] = None
_pool_lock = threading.Lock()


def init_pool() -> None:
    global _db_pool
    if _db_pool is None:
        with _pool_lock:
            if _db_pool is None:
                cfg = get_settings()
                logger.info("Initializing connection pool (min=%d max=%d)...",
                            cfg.pool_min, cfg.pool_max)
                _db_pool = pool.ThreadedConnectionPool(
                    minconn=cfg.pool_min,
                    maxconn=cfg.pool_max,
                    dsn=cfg.database_url,
                    connect_timeout=cfg.connect_timeout_s,
                    keepalives=1, keepalives_idle=30,
                    keepalives_interval=10, keepalives_count=3,
                    application_name="adaptive-rag-engine",
                )


def _configure_session(conn) -> None:
    """Session knobs — ONCE per physical connection, not per checkout.

    Live load-test finding (2026-09-05, Elite-4): every pooled checkout
    re-ran 4-5 sequential WAN round trips (statement_timeout,
    register_vector, trgm, hnsw) — 4.8s of pure setup per checkout, which
    collapsed 50-way /verify to ~1 rps. set_config(..., is_local=false)
    persists on the session, so a connection's first configure outlives
    its returns to the pool. A lightweight liveness probe stays on every
    checkout; full configuration runs only when the connection has never
    been configured (or was recycled)."""
    if getattr(conn, "_rag_session_configured", False):
        with conn.cursor() as cur:
            cur.execute("SELECT 1;")          # liveness probe only
        return
    with conn.cursor() as cur:
        cur.execute("SELECT set_config('statement_timeout', %s, false);",
                    (str(get_settings().statement_timeout_ms),))
        register_vector(conn)
        cur.execute("SELECT set_config('pg_trgm.similarity_threshold', %s, false);",
                    (str(get_settings().trgm_similarity_threshold),))
        cur.execute("SELECT set_config('hnsw.ef_search', %s, false);",
                    (str(get_settings().hnsw_ef_search),))
    try:
        conn._rag_session_configured = True
    except (AttributeError, TypeError):
        # psycopg2 connections accept attribute assignment; if an exotic
        # adapter refused it, re-configuring on checkout is only a
        # performance cost, never a correctness one.
        pass


def _checkout_healthy_connection() -> psycopg2.extensions.connection:
    """Bounded-retry checkout with a SHORT WAIT for a busy pool.

    Concurrency-audit finding (2026-09-10): ThreadedConnectionPool's
    getconn on an exhausted pool RAISES PoolError IMMEDIATELY (verified
    from psycopg2's source: 'connection pool exhausted') — it never
    blocks. At the worst moment (max_concurrent_runs=8 admitted runs,
    each fanning 3 parallel specialist searches) up to 24 concurrent
    _db_calls contend for pool_max=15 slots: without a wait, ~9 calls
    fail loudly mid-run and degrade answers under load — availability
    failure by self-inflicted PoolError.

    The wait is BOUNDED (DB_POOL_WAIT_S, default 5s — sub-second vs the
    ~30s LLM stages around it, and far under db_timeout_s) and every
    connection is still handed over or closed. Stale-connection
    recycling (the live-saver from Elite-4) is unchanged.
    """
    init_pool()
    last_exc: Optional[Exception] = None
    wait_s = float(get_settings().pool_wait_s)
    deadline = time.monotonic() + wait_s
    attempt = 0
    while True:
        try:
            conn = _db_pool.getconn()
        except pool.PoolError as exc:
            last_exc = exc
            if time.monotonic() >= deadline:
                raise
            time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))
            continue
        attempt += 1
        try:
            conn.autocommit = True
            _configure_session(conn)
            return conn
        except TRANSIENT_DB_ERRORS as exc:
            last_exc = exc
            _db_pool.putconn(conn, close=True)
            logger.warning("Stale connection recycled (attempt %d/3).", attempt)
            if attempt >= 3:
                break
    raise last_exc  # type: ignore[misc]


def _bind_tenant(conn, tenant_id: str) -> None:
    """RLS identity binding + read-back verification (fail loud, never leak)."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT set_config('app.rls_bypass', 'off', false), "
            "       set_config('app.tenant_id', %s, false);",
            (tenant_id,),
        )
        cur.execute("SELECT current_setting('app.rls_bypass', true), "
                    "current_setting('app.tenant_id', true);")
        bypass, bound = cur.fetchone()
        if bypass != "off" or bound != tenant_id:
            raise RuntimeError(
                f"Tenant binding failed (bypass={bypass!r}, tenant={bound!r}). "
                "Session GUCs require the DIRECT database hostname, not -pooler."
            )


def _unbind_tenant(conn) -> None:
    """Never return a tenant-bound connection to the pool."""
    try:
        with conn.cursor() as cur:
            cur.execute("RESET app.tenant_id; "
                        "SELECT set_config('app.rls_bypass', 'off', false);")
    except Exception:
        logger.warning("Unbind failed on released connection — closing socket.",
                       exc_info=True)
        try:
            conn.close()
        except Exception:
            pass


@contextmanager
def get_db_connection(autocommit: bool = True, *, tenant_id: Optional[str] = None):
    """Tenant-scoped connection. RLS turns a forgotten WHERE clause into an
    empty set — a developer mistake becomes visible, not a breach."""
    conn = _checkout_healthy_connection()
    conn.autocommit = autocommit
    _bind_tenant(conn, tenant_id or get_settings().default_tenant)
    try:
        yield conn
    finally:
        _unbind_tenant(conn)
        _db_pool.putconn(conn, close=bool(conn.closed))


def _connect_admin() -> psycopg2.extensions.connection:
    """Direct, UNPOOLED connection as the OWNER role (DDL/maintenance).

    Two non-negotiables, both learned the hard way:
    1. autocommit=True BEFORE any statement — psycopg2 opens an implicit txn on
       first execute(); flipping autocommit afterwards raises
       'set_session cannot be used inside a transaction'.
    2. app.rls_bypass='on' — FORCE ROW LEVEL SECURITY subjects the OWNER to the
       policies too. Without this GUC: admin INSERTs violate WITH CHECK and
       admin DELETEs/counts see ZERO rows."""
    cfg = get_settings()
    if not cfg.admin_database_url:
        logger.warning("DB_ADMIN_DATABASE_URL not set — admin ops fall back to the "
                       "runtime identity (DDL will fail under least privilege).")
    conn = psycopg2.connect(
        cfg.admin_database_url or cfg.database_url,
        connect_timeout=cfg.connect_timeout_s,
        keepalives=1, keepalives_idle=30,
        keepalives_interval=10, keepalives_count=3,
        application_name="adaptive-rag-admin",
    )
    conn.autocommit = True  # MUST precede any execute()

    with conn.cursor() as cur:
        cur.execute(
            "SELECT set_config('statement_timeout', %s, false), "
            "       set_config('app.rls_bypass', 'on', false);",
            (str(cfg.statement_timeout_ms),),
        )
        try:
            register_vector(conn)
        except psycopg2.ProgrammingError:
            # pgvector re-raises "vector type not found in the database" as a
            # bare ProgrammingError when the extension is absent — a virgin
            # database, where migration 001 (CREATE EXTENSION vector) has not
            # run yet and needs THIS connection to do so. DDL paths don't need
            # the type registered; every subsequent admin connection
            # re-registers once the extension exists. (Worked implicitly on
            # Neon, where the extension long predates this code — CI caught it.)
            logger.warning("vector type absent — deferring register_vector "
                           "(fresh database: extension arrives with migration 001).")
        cur.execute("SELECT current_user;")
        logger.info("Admin identity: %s (RLS bypass engaged)", cur.fetchone()[0])
        cur.execute("SELECT set_config('pg_trgm.similarity_threshold', %s, false);",
                    (str(cfg.trgm_similarity_threshold),))
    return conn


@contextmanager
def admin_connection(autocommit: bool = True):
    """Owner-identity maintenance connection (unpooled)."""
    conn = _connect_admin()
    conn.autocommit = autocommit
    try:
        yield conn
    finally:
        try:
            conn.close()
        except Exception:
            pass


def verify_rls_runtime_identity() -> None:
    """Startup guard: the RUNTIME role must be subject to RLS. Superusers bypass
    RLS implicitly, so rolsuper OR rolbypassrls both disqualify."""
    with get_db_connection(tenant_id="__probe__") as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT current_user, (SELECT rolsuper OR rolbypassrls FROM pg_roles "
            "WHERE rolname = current_user);")
        user, bypasses = cur.fetchone()
    if bypasses:
        raise RuntimeError(
            f"Runtime role '{user}' is superuser or carries BYPASSRLS — RLS cannot "
            "enforce isolation. Point DB_DATABASE_URL at the app_rag role.")
    logger.info("Runtime identity '%s' is RLS-subject ✅", user)


def close_pool(*, quiet: bool = False) -> None:
    """Idempotent close. The atexit path passes quiet=True: at interpreter
    shutdown the logging handlers' streams may already be closed (pytest
    capture teardown), so the goodbye log either prints a confusing
    "--- Logging error ---" report or — in a race — flips the exit code of
    a fully-green suite (observed live: 474 passed, exit flapped 0/1 with
    the call stack landing exactly on this log line). Runtime shutdown
    (main.py lifespan) keeps the log: its streams are alive."""
    global _db_pool
    if _db_pool is not None:
        _db_pool.closeall()
        _db_pool = None
        if not quiet:
            logger.info("Connection pool closed.")


atexit.register(lambda: close_pool(quiet=True))


def _db_retry() -> Retrying:
    return Retrying(
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=1, max=8),
        retry=retry_if_exception_type(TRANSIENT_DB_ERRORS),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )


# ===========================================================================
# 3. VERSIONED MIGRATIONS (append-only; one atomic transaction per version)
# ===========================================================================
@dataclass(frozen=True)
class Migration:
    version: str
    description: str
    statements: Tuple[str, ...]


MIGRATIONS: Tuple[Migration, ...] = (
    Migration("001", "initial schema: tables, indices, RLS policies", (
        "CREATE EXTENSION IF NOT EXISTS vector;",
        "CREATE EXTENSION IF NOT EXISTS pg_trgm;",

        """CREATE TABLE IF NOT EXISTS multi_agent_chunks (
            id SERIAL PRIMARY KEY,
            chunk_hash VARCHAR(64) UNIQUE NOT NULL,
            content TEXT NOT NULL,
            company VARCHAR(100),
            source VARCHAR(255),
            page INT,
            year INT,
            quarter VARCHAR(8),
            category VARCHAR(50),
            section_title VARCHAR(255),
            contains_table BOOLEAN DEFAULT FALSE,
            embedding_model TEXT,
            tenant_id VARCHAR(50) NOT NULL DEFAULT 'default',
            content_tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
            embedding VECTOR(384),
            created_at TIMESTAMPTZ DEFAULT now()
        );""",
        "ALTER TABLE multi_agent_chunks ADD COLUMN IF NOT EXISTS quarter VARCHAR(8);",
        "ALTER TABLE multi_agent_chunks ADD COLUMN IF NOT EXISTS contains_table BOOLEAN DEFAULT FALSE;",
        "ALTER TABLE multi_agent_chunks ADD COLUMN IF NOT EXISTS embedding_model TEXT;",
        "ALTER TABLE multi_agent_chunks ADD COLUMN IF NOT EXISTS tenant_id VARCHAR(50) NOT NULL DEFAULT 'default';",
        "ALTER TABLE multi_agent_chunks ALTER COLUMN year DROP DEFAULT;",

        """CREATE TABLE IF NOT EXISTS semantic_cache (
            id SERIAL PRIMARY KEY,
            query_text TEXT NOT NULL,
            cache_key_hash VARCHAR(64),
            filters_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            embed_model TEXT NOT NULL,
            corpus_epoch BIGINT NOT NULL,
            tenant_id VARCHAR(50) NOT NULL DEFAULT 'default',
            embedding VECTOR(384) NOT NULL,
            cached_response JSONB NOT NULL,
            hit_count INT DEFAULT 0,
            created_at TIMESTAMPTZ DEFAULT now(),
            last_accessed TIMESTAMPTZ DEFAULT now()
        );""",
        "ALTER TABLE semantic_cache ADD COLUMN IF NOT EXISTS cache_key_hash VARCHAR(64);",
        "ALTER TABLE semantic_cache ADD COLUMN IF NOT EXISTS filters_json JSONB NOT NULL DEFAULT '{}'::jsonb;",
        "ALTER TABLE semantic_cache ADD COLUMN IF NOT EXISTS embed_model TEXT NOT NULL DEFAULT 'BAAI/bge-small-en-v1.5';",
        "ALTER TABLE semantic_cache ADD COLUMN IF NOT EXISTS corpus_epoch BIGINT NOT NULL DEFAULT 0;",
        "ALTER TABLE semantic_cache ADD COLUMN IF NOT EXISTS tenant_id VARCHAR(50) NOT NULL DEFAULT 'default';",

        """CREATE TABLE IF NOT EXISTS corpus_state (
            id INT PRIMARY KEY DEFAULT 1 CHECK (id = 1),
            epoch BIGINT NOT NULL DEFAULT 1,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );""",
        "INSERT INTO corpus_state (id) VALUES (1) ON CONFLICT (id) DO NOTHING;",

        """CREATE TABLE IF NOT EXISTS source_registry (
            source TEXT PRIMARY KEY,
            pdf_sha256 TEXT NOT NULL,
            chunks INT NOT NULL,
            corpus_epoch BIGINT NOT NULL,
            ingested_at TIMESTAMPTZ DEFAULT now()
        );""",

        "CREATE INDEX IF NOT EXISTS idx_chunks_hnsw ON multi_agent_chunks USING hnsw (embedding vector_cosine_ops);",
        "CREATE INDEX IF NOT EXISTS idx_cache_hnsw ON semantic_cache USING hnsw (embedding vector_cosine_ops);",
        "CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON multi_agent_chunks USING gin (content_tsv);",
        "CREATE INDEX IF NOT EXISTS idx_chunks_company ON multi_agent_chunks (company);",
        "CREATE INDEX IF NOT EXISTS idx_chunks_category ON multi_agent_chunks (category);",
        "CREATE INDEX IF NOT EXISTS idx_chunks_company_trgm ON multi_agent_chunks USING gin ((LOWER(company)) gin_trgm_ops);",
        "CREATE INDEX IF NOT EXISTS idx_chunks_tenant ON multi_agent_chunks (tenant_id);",
        "CREATE INDEX IF NOT EXISTS idx_cache_tenant_epoch ON semantic_cache (tenant_id, corpus_epoch);",
        "CREATE INDEX IF NOT EXISTS idx_cache_last_accessed ON semantic_cache (last_accessed);",

        "ALTER TABLE multi_agent_chunks ENABLE ROW LEVEL SECURITY;",
        "ALTER TABLE multi_agent_chunks FORCE ROW LEVEL SECURITY;",
        "DROP POLICY IF EXISTS tenant_isolation ON multi_agent_chunks;",
        """CREATE POLICY tenant_isolation ON multi_agent_chunks
               USING      (current_setting('app.rls_bypass', true) = 'on'
                           OR tenant_id = COALESCE(current_setting('app.tenant_id', true), '__unbound__'))
               WITH CHECK (current_setting('app.rls_bypass', true) = 'on'
                           OR tenant_id = current_setting('app.tenant_id', true));""",

        "ALTER TABLE semantic_cache ENABLE ROW LEVEL SECURITY;",
        "ALTER TABLE semantic_cache FORCE ROW LEVEL SECURITY;",
        "DROP POLICY IF EXISTS tenant_isolation ON semantic_cache;",
        """CREATE POLICY tenant_isolation ON semantic_cache
               USING      (current_setting('app.rls_bypass', true) = 'on'
                           OR tenant_id = COALESCE(current_setting('app.tenant_id', true), '__unbound__'))
               WITH CHECK (current_setting('app.rls_bypass', true) = 'on'
                           OR tenant_id = current_setting('app.tenant_id', true));""",
    )),
    # 002+ go here. Example:
    # Migration("002", "per-tenant chunk uniqueness", (
    #     "ALTER TABLE multi_agent_chunks DROP CONSTRAINT multi_agent_chunks_chunk_hash_key;",
    #     "ALTER TABLE multi_agent_chunks ADD CONSTRAINT uq_tenant_chunk UNIQUE (tenant_id, chunk_hash);",
    # )),
    Migration("002", "receipt layer: chunk spans + page transcripts + run receipts", (
        # Chunk-span lineage: nullable — pre-2.1 rows and honest "not locatable"
        # chunks are NULL, never fabricated offsets.
        "ALTER TABLE multi_agent_chunks ADD COLUMN IF NOT EXISTS char_start INT;",
        "ALTER TABLE multi_agent_chunks ADD COLUMN IF NOT EXISTS char_end INT;",
        "ALTER TABLE multi_agent_chunks ADD COLUMN IF NOT EXISTS transcript_version INT;",
        "CREATE INDEX IF NOT EXISTS idx_chunks_span ON multi_agent_chunks (source, page);",

        # Page transcripts — the verification spine. (source, page) is unique
        # per corpus epoch: re-ingesting a source replaces its pages wholesale.
        """CREATE TABLE IF NOT EXISTS page_transcripts (
            id SERIAL PRIMARY KEY,
            source VARCHAR(255) NOT NULL,
            company VARCHAR(100),
            page INT NOT NULL CHECK (page >= 1),
            transcript_version INT NOT NULL,
            transcript TEXT NOT NULL,
            transcript_sha256 VARCHAR(64) NOT NULL,
            corpus_epoch BIGINT NOT NULL,
            tenant_id VARCHAR(50) NOT NULL DEFAULT 'default',
            created_at TIMESTAMPTZ DEFAULT now()
        );""",
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_transcript_page "
        "ON page_transcripts (tenant_id, source, page, corpus_epoch);",

        # Verification receipts — one per grounded run. claims_json holds
        # claim -> citation index -> evidence chain; verifiable flag = the
        # deterministic chain (span slice -> hash) re-verified on demand.
        """CREATE TABLE IF NOT EXISTS verification_receipts (
            id SERIAL PRIMARY KEY,
            run_id VARCHAR(64) UNIQUE NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            claims_json JSONB NOT NULL,
            evidence_json JSONB NOT NULL,
            n_claims INT NOT NULL,
            n_evidence INT NOT NULL,
            audit_verdict VARCHAR(32) NOT NULL,
            corpus_epoch BIGINT NOT NULL,
            tenant_id VARCHAR(50) NOT NULL DEFAULT 'default',
            created_at TIMESTAMPTZ DEFAULT now()
        );""",
        "CREATE INDEX IF NOT EXISTS idx_receipts_created ON verification_receipts (created_at DESC);",

        # RLS for both new tables (mirrors the multi_agent_chunks policy).
        "ALTER TABLE page_transcripts ENABLE ROW LEVEL SECURITY;",
        "ALTER TABLE page_transcripts FORCE ROW LEVEL SECURITY;",
        "DROP POLICY IF EXISTS tenant_isolation ON page_transcripts;",
        """CREATE POLICY tenant_isolation ON page_transcripts
               USING      (current_setting('app.rls_bypass', true) = 'on'
                           OR tenant_id = COALESCE(current_setting('app.tenant_id', true), '__unbound__'))
               WITH CHECK (current_setting('app.rls_bypass', true) = 'on'
                           OR tenant_id = current_setting('app.tenant_id', true));""",
        "ALTER TABLE verification_receipts ENABLE ROW LEVEL SECURITY;",
        "ALTER TABLE verification_receipts FORCE ROW LEVEL SECURITY;",
        "DROP POLICY IF EXISTS tenant_isolation ON verification_receipts;",
        """CREATE POLICY tenant_isolation ON verification_receipts
               USING      (current_setting('app.rls_bypass', true) = 'on'
                           OR tenant_id = COALESCE(current_setting('app.tenant_id', true), '__unbound__'))
               WITH CHECK (current_setting('app.rls_bypass', true) = 'on'
                           OR tenant_id = current_setting('app.tenant_id', true));""",
    )),
    Migration("003", "table-integrity flag: arithmetic_ok on chunks", (
        "ALTER TABLE multi_agent_chunks ADD COLUMN IF NOT EXISTS arithmetic_ok BOOLEAN;",
        "CREATE INDEX IF NOT EXISTS idx_chunks_arithmetic ON multi_agent_chunks (contains_table, arithmetic_ok);",
    )),
    Migration("004", "receipt layer: contradictions_json on receipts", (
        "ALTER TABLE verification_receipts ADD COLUMN IF NOT EXISTS contradictions_json JSONB NOT NULL DEFAULT '[]'::jsonb;",
    )),
    Migration("005", "XBRL ground truth: xbrl_facts (ADR-011)", (
        """CREATE TABLE IF NOT EXISTS xbrl_facts (
            id SERIAL PRIMARY KEY,
            company VARCHAR(100) NOT NULL,
            metric VARCHAR(64) NOT NULL,
            period VARCHAR(16) NOT NULL,
            value NUMERIC(20, 4) NOT NULL,
            unit VARCHAR(32) NOT NULL DEFAULT 'USD',
            derivation VARCHAR(32) NOT NULL,
            derived_from VARCHAR(64),
            payload_sha256 VARCHAR(64) NOT NULL,
            source_form VARCHAR(64),
            corpus_epoch BIGINT NOT NULL,
            tenant_id VARCHAR(50) NOT NULL DEFAULT 'default',
            created_at TIMESTAMPTZ DEFAULT now()
        );""",
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_xbrl_fact "
        "ON xbrl_facts (tenant_id, company, metric, period, corpus_epoch);",
        "ALTER TABLE xbrl_facts ENABLE ROW LEVEL SECURITY;",
        "ALTER TABLE xbrl_facts FORCE ROW LEVEL SECURITY;",
        "DROP POLICY IF EXISTS tenant_isolation ON xbrl_facts;",
        """CREATE POLICY tenant_isolation ON xbrl_facts
               USING      (current_setting('app.rls_bypass', true) = 'on'
                           OR tenant_id = COALESCE(current_setting('app.tenant_id', true), '__unbound__'))
               WITH CHECK (current_setting('app.rls_bypass', true) = 'on'
                           OR tenant_id = current_setting('app.tenant_id', true));""",
    )),
    Migration("006", "ADR-017 fact store: fact_rows (span-anchored, dual-key reconciled) + xbrl confirmation flag", (
        """CREATE TABLE IF NOT EXISTS fact_rows (
            id BIGSERIAL PRIMARY KEY,
            company VARCHAR(100) NOT NULL,
            metric_key VARCHAR(64) NOT NULL,
            label VARCHAR(200) NOT NULL,
            period VARCHAR(16) NOT NULL,
            value_raw NUMERIC(20, 4) NOT NULL,
            scale VARCHAR(16) NOT NULL,
            value_usd NUMERIC(24, 4) NOT NULL,
            basis VARCHAR(32) NOT NULL DEFAULT 'GAAP',
            chunk_hash VARCHAR(64) NOT NULL,
            char_start INT NOT NULL,
            char_end INT NOT NULL,
            filing_date DATE,
            ingested_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            reconciled BOOLEAN NOT NULL DEFAULT FALSE,
            verifier_class VARCHAR(64) NOT NULL,
            corpus_epoch BIGINT NOT NULL,
            tenant_id VARCHAR(50) NOT NULL DEFAULT 'default',
            created_at TIMESTAMPTZ DEFAULT now()
        );""",
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_fact_row "
        "ON fact_rows (tenant_id, company, metric_key, period, corpus_epoch, chunk_hash);",
        "CREATE INDEX IF NOT EXISTS idx_fact_rows_lookup "
        "ON fact_rows (tenant_id, corpus_epoch, company, metric_key, period) "
        "WHERE reconciled = TRUE;",
        "ALTER TABLE fact_rows ENABLE ROW LEVEL SECURITY;",
        "ALTER TABLE fact_rows FORCE ROW LEVEL SECURITY;",
        "DROP POLICY IF EXISTS tenant_isolation ON fact_rows;",
        """CREATE POLICY tenant_isolation ON fact_rows
               USING      (current_setting('app.rls_bypass', true) = 'on'
                           OR tenant_id = COALESCE(current_setting('app.tenant_id', true), '__unbound__'))
               WITH CHECK (current_setting('app.rls_bypass', true) = 'on'
                           OR tenant_id = current_setting('app.tenant_id', true));""",
        # B.1.5: derived facts (Q4 = FY - 9mo) carry PDF confirmation — Gate 4
        # declines authority for derived facts the three-way check disconfirmed.
        "ALTER TABLE xbrl_facts ADD COLUMN IF NOT EXISTS confirmed_by_pdf BOOLEAN;",
    )),
    Migration("007", "ADR-017 Phase 1: shadow disagreement ledger + receipt lineage (model id, prompt hash)", (
        """CREATE TABLE IF NOT EXISTS shadow_disagreements (
            id BIGSERIAL PRIMARY KEY,
            question TEXT NOT NULL,
            route_reason VARCHAR(64),
            v1_answer TEXT,
            v2_answer TEXT,
            agreement_class VARCHAR(32) NOT NULL,
            agreement_detail TEXT,
            resolved_triples JSONB,
            corpus_epoch BIGINT NOT NULL,
            tenant_id VARCHAR(50) NOT NULL DEFAULT 'default',
            run_id VARCHAR(64) NOT NULL DEFAULT '-',
            created_at TIMESTAMPTZ DEFAULT now()
        );""",
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_shadow_disagreement "
        "ON shadow_disagreements (tenant_id, question, corpus_epoch, run_id);",
        "CREATE INDEX IF NOT EXISTS idx_shadow_epoch "
        "ON shadow_disagreements (tenant_id, corpus_epoch, agreement_class);",
        "ALTER TABLE shadow_disagreements ENABLE ROW LEVEL SECURITY;",
        "ALTER TABLE shadow_disagreements FORCE ROW LEVEL SECURITY;",
        "DROP POLICY IF EXISTS tenant_isolation ON shadow_disagreements;",
        """CREATE POLICY tenant_isolation ON shadow_disagreements
               USING      (current_setting('app.rls_bypass', true) = 'on'
                           OR tenant_id = COALESCE(current_setting('app.tenant_id', true), '__unbound__'))
               WITH CHECK (current_setting('app.rls_bypass', true) = 'on'
                           OR tenant_id = current_setting('app.tenant_id', true));""",
        # V3-roadmap item 0, pulled into Phase 1 (B.7): receipt lineage.
        # The shadow study needs to name WHICH model disagreed; every
        # receipt gains the lineage triple (model id, prompt hash,
        # corpus epoch) — attribution, NOT weight-freezing (V3_ROADMAP §3).
        "ALTER TABLE verification_receipts "
        "ADD COLUMN IF NOT EXISTS model_id VARCHAR(64);",
        "ALTER TABLE verification_receipts "
        "ADD COLUMN IF NOT EXISTS prompt_sha256 VARCHAR(64);",
    )),
    Migration("010", "sampled cross-family audit ledger (the maker/checker watchtower)", (
        """CREATE TABLE IF NOT EXISTS cross_family_audits (
            id BIGSERIAL PRIMARY KEY,
            run_id VARCHAR(64) NOT NULL,
            question TEXT,
            judge_model VARCHAR(80) NOT NULL,
            judge_grounded BOOLEAN,
            agreement VARCHAR(24) NOT NULL,
            judge_explanation TEXT,
            tenant_id VARCHAR(50) NOT NULL DEFAULT 'default',
            created_at TIMESTAMPTZ DEFAULT now()
        );""",
        "CREATE INDEX IF NOT EXISTS idx_cfa_agreement "
        "ON cross_family_audits (tenant_id, agreement, created_at);",
        "ALTER TABLE cross_family_audits ENABLE ROW LEVEL SECURITY;",
        "ALTER TABLE cross_family_audits FORCE ROW LEVEL SECURITY;",
        "DROP POLICY IF EXISTS tenant_isolation ON cross_family_audits;",
        """CREATE POLICY tenant_isolation ON cross_family_audits
               USING      (current_setting('app.rls_bypass', true) = 'on'
                           OR tenant_id = COALESCE(current_setting('app.tenant_id', true), '__unbound__'))
               WITH CHECK (current_setting('app.rls_bypass', true) = 'on'
                           OR tenant_id = current_setting('app.tenant_id', true));""",
    )),
)


def setup_database() -> None:
    """Applies pending migrations in order, one atomic transaction each, recorded
    in schema_migrations. Re-running applies only new versions. Fully idempotent
    on databases created by older versions of this module (IF NOT EXISTS everywhere)."""
    logger.info("Running schema migrations...")
    with admin_connection() as conn, conn.cursor() as cur:
        cur.execute("""CREATE TABLE IF NOT EXISTS schema_migrations (
            version VARCHAR(8) PRIMARY KEY,
            description TEXT NOT NULL,
            applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );""")

    with admin_connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT version FROM schema_migrations;")
        applied = {row[0] for row in cur.fetchall()}

    pending = [m for m in MIGRATIONS if m.version not in applied]
    if not pending:
        logger.info("Schema up to date (%d migrations applied).", len(applied))
        return

    with admin_connection(autocommit=False) as conn, conn.cursor() as cur:
        for migration in pending:
            logger.info("Applying %s: %s ...", migration.version, migration.description)
            try:
                for stmt in migration.statements:
                    cur.execute(stmt)
                cur.execute(
                    "INSERT INTO schema_migrations (version, description) VALUES (%s, %s);",
                    (migration.version, migration.description))
                conn.commit()
                logger.info("✅ %s applied", migration.version)
            except Exception as exc:
                conn.rollback()
                logger.error("Migration %s FAILED — rolled back: %s",
                             migration.version, exc)
                raise
    logger.info("Schema up to date: %d applied this run, %d total.",
                len(pending), len(MIGRATIONS))


def get_corpus_epoch(conn) -> int:
    with conn.cursor() as cur:
        cur.execute("SELECT epoch FROM corpus_state WHERE id = 1;")
        return cur.fetchone()[0]


def bump_corpus_epoch() -> int:
    """Any corpus change bumps the epoch -> cached answers derived from older
    data are instantly unreachable."""
    with admin_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "UPDATE corpus_state SET epoch = epoch + 1, updated_at = now() "
            "WHERE id = 1 RETURNING epoch;")
        new_epoch = cur.fetchone()[0]
    logger.warning("Corpus epoch bumped to %d — semantic cache invalidated.", new_epoch)
    return new_epoch


# ===========================================================================
# 4. SEMANTIC CACHE (scoped composite lookup; eviction == hit radius; tenant-aware)
# ===========================================================================
def build_cache_key(query_text: str, filters: Optional[Dict[str, str]],
                    tenant_id: str = "default") -> str:
    """Deterministic scope fingerprint (pure function — unit-tested)."""
    payload = {
        "q": " ".join(query_text.lower().split()),
        "filters": filters or {},
        "model": get_settings().embed_model_name,
        "tenant": tenant_id,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _normalize_filters(filters: Optional[Dict[str, str]]) -> Dict[str, str]:
    return {k: str(v).strip() for k, v in (filters or {}).items() if v}


def check_semantic_cache(
    query_text: str,
    filters: Optional[Dict[str, str]] = None,
    tenant_id: Optional[str] = None,
    similarity_threshold: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Fuzzy on query text, EXACT on scope: tenant (explicit WHERE + RLS beneath),
    filters, embedding model, and corpus epoch must all match."""
    cfg = get_settings()
    tid = tenant_id or cfg.default_tenant
    threshold = similarity_threshold if similarity_threshold is not None else cfg.cache_similarity
    max_dist = round(1.0 - threshold, 4)
    scope = _normalize_filters(filters)
    qvec = embed_query(query_text)

    sql = """
        SELECT id, query_text, cached_response,
               (embedding <=> %(qvec)s::vector) AS distance
        FROM semantic_cache
        WHERE tenant_id     = %(tenant)s
          AND corpus_epoch  = (SELECT epoch FROM corpus_state WHERE id = 1)
          AND embed_model   = %(model)s
          AND filters_json  = %(scope)s::jsonb
          AND last_accessed > now() - (%(ttl)s * INTERVAL '1 day')
          AND (embedding   <=> %(qvec)s::vector) <= %(max_dist)s
        ORDER BY distance
        LIMIT 1;
    """
    params = {
        "qvec": qvec, "tenant": tid, "model": cfg.embed_model_name,
        "scope": json.dumps(scope), "max_dist": max_dist,
        "ttl": cfg.cache_ttl_days,
    }

    def _run():
        with get_db_connection(tenant_id=tid) as conn, \
                conn.cursor(cursor_factory=extras.DictCursor) as cur:
            cur.execute(sql, params)
            return cur.fetchone()

    row = _db_retry()(_run)
    if not row:
        return None

    with get_db_connection(tenant_id=tid) as conn, conn.cursor() as cur:
        cur.execute(
            "UPDATE semantic_cache SET hit_count = hit_count + 1, last_accessed = now() "
            "WHERE id = %s;",
            (row["id"],),
        )
    logger.info("⚡ [CACHE HIT] tenant=%s sim=%.3f | scope=%s | orig: '%s'",
                tid, 1.0 - row["distance"], scope, row["query_text"][:60])
    out = dict(row["cached_response"])
    # Row identity for the caller's self-heal: a hit whose payload carries no
    # provenance is deleted upstream (unverifiable legacy entry) — it cannot
    # be overwritten through the save path's dedup clause (self-heal deadlock,
    # live-caught 2026-09-13).
    out["_cache_entry_id"] = row["id"]
    return out


def delete_semantic_cache_entry(entry_id: int,
                                tenant_id: Optional[str] = None) -> bool:
    """Removes one cache row (tenant-scoped, RLS beneath). Used by the
    graph's legacy-provenance self-heal: an unverifiable entry must be
    replaced, not merely dodged — the save path's NOT EXISTS dedup would
    otherwise block the fresh write forever."""
    cfg = get_settings()
    tid = tenant_id or cfg.default_tenant
    try:
        with get_db_connection(tenant_id=tid) as conn, conn.cursor() as cur:
            cur.execute(
                "DELETE FROM semantic_cache WHERE id = %s AND tenant_id = %s;",
                (entry_id, tid))
            deleted = cur.rowcount
        if deleted:
            logger.info("Cache entry %s evicted (legacy self-heal).", entry_id)
        return bool(deleted)
    except Exception as exc:
        logger.warning("Cache entry delete failed (non-fatal): %s", exc)
        return False


def save_to_semantic_cache(
    query_text: str,
    response_payload: Dict[str, Any],
    filters: Optional[Dict[str, str]] = None,
    tenant_id: Optional[str] = None,
) -> bool:
    """Conditional insert: skips if an equivalent answer exists in this scope."""
    cfg = get_settings()
    tid = tenant_id or cfg.default_tenant
    scope = _normalize_filters(filters)
    qvec = embed_query(query_text)
    max_dist = round(1.0 - cfg.cache_similarity, 4)

    sql = """
        INSERT INTO semantic_cache
            (query_text, cache_key_hash, filters_json, embed_model, corpus_epoch,
             tenant_id, embedding, cached_response)
        SELECT %(query_text)s, %(key_hash)s, %(scope)s::jsonb, %(model)s,
               (SELECT epoch FROM corpus_state WHERE id = 1),
               %(tenant)s, %(qvec)s::vector, %(payload)s::jsonb
        WHERE NOT EXISTS (
            SELECT 1 FROM semantic_cache
            WHERE tenant_id    = %(tenant)s
              AND corpus_epoch = (SELECT epoch FROM corpus_state WHERE id = 1)
              AND embed_model  = %(model)s
              AND filters_json = %(scope)s::jsonb
              AND last_accessed > now() - (%(ttl)s * INTERVAL '1 day')
              AND (embedding <=> %(qvec)s::vector) <= %(max_dist)s
        );
    """
    params = {
        "query_text": query_text,
        "key_hash": build_cache_key(query_text, scope, tid),
        "scope": json.dumps(scope),
        "model": cfg.embed_model_name,
        "tenant": tid,
        "qvec": qvec,
        "payload": json.dumps(response_payload),
        "max_dist": max_dist,
        "ttl": cfg.cache_ttl_days,
    }
    try:
        with get_db_connection(tenant_id=tid) as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            written = cur.rowcount
        if written:
            logger.info("💾 Cached answer (tenant=%s scope=%s): '%s...'",
                        tid, scope, query_text[:50])
        return bool(written)
    except Exception as exc:
        logger.warning("Cache write skipped (non-fatal): %s", exc)
        return False


def evict_from_semantic_cache(query_text: str, tenant_id: Optional[str] = None) -> int:
    """Poison-pill purge; radius EQUALS the hit radius. tenant_id=None purges
    across ALL tenants via admin connection (a wrong answer is wrong for everyone)."""
    cfg = get_settings()
    max_dist = round(1.0 - cfg.cache_similarity, 4)
    qvec = embed_query(query_text)

    sql = "DELETE FROM semantic_cache WHERE (embedding <=> %s::vector) <= %s"
    params: Tuple[Any, ...] = (qvec, max_dist)
    if tenant_id:
        sql += " AND tenant_id = %s"
        params += (tenant_id,)
    sql += ";"

    try:
        with admin_connection() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            purged = cur.rowcount
        logger.info("🗑️ [CACHE PURGED] %d entr%s matched '%s'",
                    purged, "y" if purged == 1 else "ies", query_text[:60])
        return purged
    except Exception as exc:
        logger.error("Cache eviction failed: %s", exc)
        return 0


def purge_expired_cache() -> int:
    """TTL hygiene — call opportunistically (after each migration)."""
    cfg = get_settings()
    with admin_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "DELETE FROM semantic_cache WHERE last_accessed < now() - (%s * INTERVAL '1 day');",
            (cfg.cache_ttl_days,),
        )
        purged = cur.rowcount
    if purged:
        logger.info("TTL purge: removed %d stale cache entries.", purged)
    return purged


# ===========================================================================
# 5. MANIFEST-DRIVEN MIGRATION (incremental, transactional, honest counts)
# ===========================================================================
INSERT_CHUNKS_SQL = """
    INSERT INTO multi_agent_chunks (
        chunk_hash, content, company, source, page, year, quarter,
        category, section_title, contains_table, embedding_model, tenant_id,
        char_start, char_end, transcript_version, arithmetic_ok, embedding
    ) VALUES %s
    ON CONFLICT (chunk_hash) DO NOTHING
    RETURNING id;
"""

UPSERT_REGISTRY_SQL = """
    INSERT INTO source_registry (source, pdf_sha256, chunks, corpus_epoch)
    VALUES (%s, %s, %s, (SELECT epoch FROM corpus_state WHERE id = 1))
    ON CONFLICT (source) DO UPDATE SET
        pdf_sha256 = EXCLUDED.pdf_sha256,
        chunks = EXCLUDED.chunks,
        corpus_epoch = EXCLUDED.corpus_epoch,
        ingested_at = now();
"""


@dataclass
class MigrationReport:
    reindexed: List[str] = field(default_factory=list)
    skipped_unchanged: List[str] = field(default_factory=list)
    deleted_orphaned: List[str] = field(default_factory=list)
    failed: Dict[str, str] = field(default_factory=dict)
    rows_inserted: int = 0     # COMMITTED rows only
    rows_invalid: int = 0


def _iter_source_batches(
    path: Path, wanted: Set[str], batch_size: int
) -> Generator[Tuple[Optional[str], List[dict]], None, None]:
    """Streams JSONL grouped into per-source batches (memory-constant)."""
    buffer: List[dict] = []
    current: Optional[str] = None
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("Skipping malformed JSONL line.")
                continue
            src = (row.get("metadata") or {}).get("source")
            if src not in wanted:
                continue
            if src != current and buffer:
                yield current, buffer
                buffer = []
            current = src
            buffer.append(row)
            if len(buffer) >= batch_size:
                yield src, buffer
                buffer = []
    if buffer:
        yield current, buffer


def migrate_from_manifest(
    jsonl_path: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
) -> MigrationReport:
    """Syncs DB state to the ingestion manifest (admin identity):
      - unchanged SHA256 -> skipped; changed -> DELETE+reinsert per source;
        orphaned registry entries -> deleted; any change -> epoch bump.
      - rows_inserted counts COMMITTED rows only."""
    cfg = get_settings()
    jsonl_path = jsonl_path or cfg.jsonl_path
    manifest_path = manifest_path or cfg.manifest_path
    report = MigrationReport()

    if not jsonl_path.exists():
        raise FileNotFoundError(f"{jsonl_path} not found — run ingest.py first.")

    manifest_shas: Dict[str, str] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_shas = {
            s["filename"]: s.get("pdf_sha256") or ""
            for s in manifest.get("sources", [])
            if s.get("status") != "failed"
        }
    else:
        logger.warning("No manifest found — treating all sources as changed.")

    with admin_connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT source, pdf_sha256 FROM source_registry;")
        registry = dict(cur.fetchall())

    changed = {n for n, sha in manifest_shas.items() if registry.get(n) != sha}
    report.skipped_unchanged = sorted(set(manifest_shas) - changed)
    report.deleted_orphaned = sorted(set(registry) - set(manifest_shas))

    if not changed and not report.deleted_orphaned:
        logger.info("DB already in sync with manifest — nothing to do.")
        purge_expired_cache()
        return report

    with admin_connection(autocommit=False) as conn, conn.cursor() as cur:
        for orphan in report.deleted_orphaned:
            logger.warning("Source removed upstream — deleting rows for %s", orphan)
            cur.execute("DELETE FROM multi_agent_chunks WHERE source = %s;", (orphan,))
            cur.execute("DELETE FROM source_registry WHERE source = %s;", (orphan,))
        conn.commit()

        tx_source: Optional[str] = None
        tx_count = 0
        try:
            for src, rows in _iter_source_batches(jsonl_path, changed, cfg.migrate_batch_size):
                if src != tx_source:
                    if tx_source is not None:
                        cur.execute(UPSERT_REGISTRY_SQL,
                                    (tx_source, manifest_shas[tx_source], tx_count))
                        conn.commit()
                        report.rows_inserted += tx_count
                        report.reindexed.append(tx_source)
                        logger.info("✅ %s re-indexed (%d chunks)", tx_source, tx_count)
                    tx_source, tx_count = src, 0
                    cur.execute("DELETE FROM multi_agent_chunks WHERE source = %s;", (src,))

                valid: List[DocumentChunk] = []
                for row in rows:
                    try:
                        valid.append(DocumentChunk(**row))
                    except ValidationError as exc:
                        report.rows_invalid += 1
                        logger.warning("Invalid chunk rejected: %s", exc.errors()[:1])

                if valid:
                    embeddings = embed_passages([c.text for c in valid])
                    payload = [
                        (
                            c.chunk_hash, c.text, c.metadata.company, c.metadata.source,
                            c.metadata.page, c.metadata.year, c.metadata.quarter,
                            c.metadata.category, c.metadata.section_title,
                            c.metadata.contains_table, cfg.embed_model_name,
                            cfg.default_tenant,
                            c.metadata.char_start, c.metadata.char_end,
                            c.metadata.transcript_version,
                            c.metadata.arithmetic_ok, emb,
                        )
                        for c, emb in zip(valid, embeddings)
                    ]
                    inserted_rows = extras.execute_values(
                        cur, INSERT_CHUNKS_SQL, payload, fetch=True)
                    tx_count += len(inserted_rows or [])

            if tx_source is not None:
                cur.execute(UPSERT_REGISTRY_SQL,
                            (tx_source, manifest_shas[tx_source], tx_count))
                conn.commit()
                report.rows_inserted += tx_count
                report.reindexed.append(tx_source)
                logger.info("✅ %s re-indexed (%d chunks)", tx_source, tx_count)
        except Exception as exc:
            conn.rollback()
            logger.error("Migration failed at %s — rolled back cleanly: %s",
                         tx_source, exc)
            report.failed[tx_source or "<unknown>"] = str(exc)

    if report.reindexed or report.deleted_orphaned:
        bump_corpus_epoch()
        # REGISTRY EPOCH ALIGNMENT (live-caught 2026-09-18, fresh-Neon
        # reprovision): UPSERT_REGISTRY_SQL stamps the PRE-bump epoch
        # (it reads corpus_state at write time), so after the bump every
        # current-epoch join — sync_fact_rows' chunk sweep, chunk
        # records, search scoping — saw ZERO chunks (registry at 1,
        # state at 2, fact sync wrote 0 rows). All SURVIVING sources'
        # chunks are current AT the new epoch; the registry must say so.
        with admin_connection() as conn, conn.cursor() as cur:
            cur.execute(
                "UPDATE source_registry SET corpus_epoch = "
                "(SELECT epoch FROM corpus_state WHERE id = 1);")
            cur.execute("SELECT source, corpus_epoch FROM source_registry;")
            logger.info("Registry aligned to corpus epoch: %s",
                        cur.fetchall())
    purge_expired_cache()

    logger.info("Migration done: reindexed=%s skipped=%s orphans=%s inserted=%d invalid=%d failed=%s",
                report.reindexed, report.skipped_unchanged, report.deleted_orphaned,
                report.rows_inserted, report.rows_invalid, list(report.failed))
    return report


# ===========================================================================
# 6. HYBRID RRF SEARCH (named params, tenant-scoped, fuzzy company, citation fields)
# ===========================================================================
def pgvector_hybrid_search(
    query_text: str,
    category_filter: Optional[str] = None,
    company_filter: Optional[str] = None,
    top_k: int = 10,
    tenant_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    cfg = get_settings()
    tid = tenant_id or cfg.default_tenant
    qvec = embed_query(query_text)

    params: Dict[str, Any] = {
        "qvec": qvec, "query": query_text, "model": cfg.embed_model_name,
        "pool": cfg.candidate_pool, "rrf_k": cfg.rrf_k, "top_k": top_k,
        "tenant": tid,
    }
    sem_filters = " AND tenant_id = %(tenant)s"
    kw_filters = " AND tenant_id = %(tenant)s"
    if category_filter:
        params["category"] = category_filter
        sem_filters += " AND category = %(category)s"
        kw_filters += " AND category = %(category)s"
    if company_filter:
        params["company"] = company_filter
        fuzzy = "(LOWER(company) = LOWER(%(company)s) OR LOWER(company) %% LOWER(%(company)s))"
        sem_filters += f" AND {fuzzy}"
        kw_filters += f" AND {fuzzy}"

    sql = f"""
    WITH semantic_matches AS (
        SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> %(qvec)s::vector) AS vec_rank
        FROM multi_agent_chunks
        WHERE embedding_model = %(model)s{sem_filters}
        ORDER BY embedding <=> %(qvec)s::vector
        LIMIT %(pool)s
    ),
    keyword_matches AS (
        SELECT id, ROW_NUMBER() OVER (
                   ORDER BY ts_rank(content_tsv, plainto_tsquery('english', %(query)s)) DESC
               ) AS kw_rank
        FROM multi_agent_chunks
        WHERE content_tsv @@ plainto_tsquery('english', %(query)s){kw_filters}
        LIMIT %(pool)s
    )
    SELECT c.id, c.chunk_hash, c.content, c.company, c.source, c.page,
           c.category, c.section_title, c.contains_table, c.arithmetic_ok,
           c.char_start, c.char_end, c.transcript_version,
           COALESCE(1.0 / (%(rrf_k)s + s.vec_rank), 0.0)
         + COALESCE(1.0 / (%(rrf_k)s + k.kw_rank), 0.0) AS fusion_score,
           COALESCE(1.0 - (c.embedding <=> %(qvec)s::vector), 0.0)
               AS vec_similarity
    FROM multi_agent_chunks c
    LEFT JOIN semantic_matches s ON c.id = s.id
    LEFT JOIN keyword_matches  k ON c.id = k.id
    WHERE s.id IS NOT NULL OR k.id IS NOT NULL
    ORDER BY fusion_score DESC
    LIMIT %(top_k)s;
    """

    def _run():
        with get_db_connection(tenant_id=tid) as conn, \
                conn.cursor(cursor_factory=extras.DictCursor) as cur:
            cur.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]

    return _db_retry()(_run)


# ===========================================================================
# 6a-bis. ADR-017 FACT STORE (span-anchored, dual-key reconciled)
# ===========================================================================
def sync_fact_rows(tenant_id: Optional[str] = None) -> Dict[str, Any]:
    """ADR-017 Phase 0: sweep the current epoch's ops-statement chunks,
    extract span-anchored fact rows, re-verify every span against the
    STORED page transcript (the Phase-0 exit gate), reconcile dual-key
    against xbrl_facts (exact or <=0.5% cross-scale), DELETE+INSERT per
    (tenant, epoch) — mirroring migrate semantics. Admin identity: this
    is an ingest-time job, not a runtime query. The extraction core is
    pure (fact_extract.py) — this wrapper owns I/O only."""
    from fact_extract import (extract_facts_from_page,  # pure functions
                              reconcile_rows)
    cfg = get_settings()
    tid = tenant_id or cfg.default_tenant

    # 1. current-epoch chunks (epoch scope lives on source_registry —
    #    multi_agent_chunks has no epoch column), grouped by page.
    #    Each (source, page) is one extraction unit: a table split
    #    across chunks is ONE logical table.
    with admin_connection() as conn, \
            conn.cursor(cursor_factory=extras.DictCursor) as cur:
        cur.execute("""
            SELECT c.chunk_hash, c.content, c.company, c.source, c.page,
                   c.char_start, c.char_end, c.contains_table, c.arithmetic_ok
            FROM multi_agent_chunks c
            JOIN source_registry r ON r.source = c.source
            WHERE r.corpus_epoch =
                  (SELECT epoch FROM corpus_state WHERE id = 1)
              AND c.tenant_id = %s
            ORDER BY c.source, c.page, c.char_start;
        """, (tid,))
        chunks = [dict(r) for r in cur.fetchall()]
        cur.execute("SELECT epoch FROM corpus_state WHERE id=1")
        epoch = cur.fetchone()[0]
        # stored transcripts — the span re-verification truth source
        cur.execute(
            "SELECT source, page, transcript FROM page_transcripts "
            "WHERE corpus_epoch = %s AND tenant_id = %s;", (epoch, tid))
        transcripts = {(r["source"], r["page"]): r["transcript"]
                       for r in cur.fetchall()}

    # 2. extract candidates per statement page (pure functions)
    pages: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for ch in chunks:
        pages.setdefault((ch["source"], ch["page"]), []).append(ch)
    candidates: List[Dict[str, Any]] = []
    excluded = 0
    for (source, page), page_chunks in pages.items():
        company = page_chunks[0]["company"] or source
        cands, n_exc = extract_facts_from_page(
            company, page, page_chunks)
        candidates.extend(cands)
        excluded += n_exc

    # 3. THE EXIT GATE: every candidate must slice its OWN stored
    #    transcript byte-exactly before it may be written. A row whose
    #    span disagrees with page_transcripts is dropped (span_mismatch),
    #    never stored — the receipt chain must never inherit a bad span.
    verified: List[Dict[str, Any]] = []
    span_mismatches = 0
    for c in candidates:
        tr = transcripts.get((c["source"], c["page"]))
        if not tr or tr[c["char_start"]:c["char_end"]] != (c["row_text"]
                                                           or ""):
            span_mismatches += 1
            continue
        verified.append(c)

    # 4. reconcile dual-key against CURRENT-epoch XBRL facts (pure fn)
    facts = [f for f in get_xbrl_facts(tenant_id=tid)
             if f.get("corpus_epoch") == epoch]
    for c in verified:
        c["reconciled"], c["verifier_class"] = reconcile_rows(c, facts)
    reconciled = sum(1 for c in verified if c["reconciled"])

    # 5. write: DELETE+INSERT (admin identity), epoch-scoped
    with admin_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "DELETE FROM fact_rows WHERE tenant_id=%s AND corpus_epoch=%s",
            (tid, epoch))
        for c in verified:
            cur.execute("""
                INSERT INTO fact_rows
                  (company, metric_key, label, period, value_raw, scale,
                   value_usd, basis, chunk_hash, char_start, char_end,
                   filing_date, reconciled, verifier_class,
                   corpus_epoch, tenant_id)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (tenant_id, company, metric_key, period,
                             corpus_epoch, chunk_hash) DO UPDATE SET
                  label=EXCLUDED.label, value_raw=EXCLUDED.value_raw,
                  scale=EXCLUDED.scale, value_usd=EXCLUDED.value_usd,
                  reconciled=EXCLUDED.reconciled,
                  verifier_class=EXCLUDED.verifier_class,
                  filing_date=EXCLUDED.filing_date
            """, (c["company"], c["metric_key"], c["label"], c["period"],
                  c["value_raw"], c["scale"], c["value_usd"],
                  c.get("basis", "GAAP"), c["chunk_hash"], c["char_start"],
                  c["char_end"], c.get("filing_date"), c["reconciled"],
                  c["verifier_class"], epoch, tid))
        # B.1.5: stamp the three-way confirmation BOTH ways — a fact
        # with no agreeing PDF row is explicitly FALSE (disconfirmed:
        # Gate 4 declines its authority), never left NULL-ambiguous.
        # Unreconciled_fact rows (tracked segments etc.) never speak.
        cur.execute("""
            UPDATE xbrl_facts f SET confirmed_by_pdf = TRUE
            WHERE f.tenant_id=%s AND f.corpus_epoch=%s
              AND EXISTS (SELECT 1 FROM fact_rows r
                          WHERE r.tenant_id=f.tenant_id
                            AND r.corpus_epoch=f.corpus_epoch
                            AND lower(r.company)=lower(f.company)
                            AND r.metric_key=f.metric
                            AND r.period=f.period
                            AND r.verifier_class='span_xbrl_reconciled')
        """, (tid, epoch))
        cur.execute("""
            UPDATE xbrl_facts f SET confirmed_by_pdf = FALSE
            WHERE f.tenant_id=%s AND f.corpus_epoch=%s
              AND f.confirmed_by_pdf IS NULL
              AND NOT EXISTS (SELECT 1 FROM fact_rows r
                          WHERE r.tenant_id=f.tenant_id
                            AND r.corpus_epoch=f.corpus_epoch
                            AND lower(r.company)=lower(f.company)
                            AND r.metric_key=f.metric
                            AND r.period=f.period
                            AND r.verifier_class='span_xbrl_reconciled')
        """, (tid, epoch))
    logger.info("Fact store synced: %d rows written, %d reconciled, "
                "%d span-mismatched (dropped), %d excluded by "
                "context/integrity rules, epoch %d.",
                len(verified), reconciled, span_mismatches, excluded,
                epoch)
    return {"rows": len(verified), "reconciled": reconciled,
            "span_mismatches": span_mismatches, "excluded": excluded,
            "epoch": epoch}


def verify_fact_rows(tenant_id: Optional[str] = None) -> Dict[str, Any]:
    """ADR-017 Phase-0 exit gate (re-verification pass): every stored
    fact row must (a) slice its owning chunk's content byte-exactly in
    chunk-relative coordinates AND (b) slice the page transcript
    byte-exactly in absolute coordinates, with both slices EQUAL —
    custody to source bytes proven twice, exactly as receipts will.
    A row failing either indicates corpus/ledger drift — reported,
    never silently served."""
    cfg = get_settings()
    tid = tenant_id or cfg.default_tenant
    with admin_connection() as conn, \
            conn.cursor(cursor_factory=extras.DictCursor) as cur:
        cur.execute("SELECT epoch FROM corpus_state WHERE id=1")
        epoch = cur.fetchone()[0]
        cur.execute("""
            SELECT f.company, f.metric_key, f.period, f.value_usd,
                   f.chunk_hash, f.char_start, f.char_end, f.reconciled,
                   f.verifier_class, c.content AS chunk_content,
                   c.char_start AS chunk_start, c.char_end AS chunk_end,
                   t.transcript
            FROM fact_rows f
            JOIN multi_agent_chunks c ON c.chunk_hash = f.chunk_hash
            LEFT JOIN page_transcripts t
              ON t.source = c.source AND t.page = c.page
             AND t.corpus_epoch = f.corpus_epoch
             AND t.tenant_id = f.tenant_id
            WHERE f.tenant_id=%s AND f.corpus_epoch=%s
            ORDER BY f.company, f.metric_key, f.period;
        """, (tid, epoch))
        rows = [dict(r) for r in cur.fetchall()]
    ok = 0
    bad_spans: List[Dict[str, Any]] = []
    for r in rows:
        rel_s = r["char_start"] - r["chunk_start"]
        rel_e = r["char_end"] - r["chunk_start"]
        chunk_slice = (r.get("chunk_content") or "")[rel_s:rel_e]
        tr = r.get("transcript")
        transcript_slice = (tr or "")[r["char_start"]:r["char_end"]] \
            if tr else None
        if (chunk_slice and chunk_slice == transcript_slice):
            ok += 1
        else:
            bad_spans.append({k: r[k] for k in
                              ("company", "metric_key", "period",
                               "char_start", "char_end", "chunk_hash")})
    report = {"rows": len(rows), "span_verified": ok,
              "span_failures": len(bad_spans),
              "failures": bad_spans[:20], "epoch": epoch}
    if bad_spans:
        logger.error("fact_rows verification FAILED: %d/%d rows have "
                     "non-slicing spans.", len(bad_spans), len(rows))
    else:
        logger.info("fact_rows verification: all %d rows slice their "
                     "chunks AND transcripts byte-exactly.", len(rows))
    return report


def get_fact_row_periods(tenant_id: Optional[str] = None) -> List[str]:
    """Distinct fact-row periods (e.g. ["Q4-2022", "Q4-2023"]) — the fact
    store's data-coverage vocabulary, used by the corpus-bounds fast
    refusal (fast_refusal.py) to prove a question's period is beyond the
    corpus. Read-only, tenant-scoped, tiny (DISTINCT on a small table)."""
    cfg = get_settings()
    tid = tenant_id or cfg.default_tenant
    sql = ("SELECT DISTINCT period FROM fact_rows "
           "WHERE tenant_id=%s AND period IS NOT NULL "
           "AND corpus_epoch=(SELECT epoch FROM corpus_state WHERE id=1) "
           "ORDER BY 1;")

    def _run():
        with get_db_connection(tenant_id=tid) as conn, \
                conn.cursor() as cur:
            cur.execute(sql, (tid,))
            return [r[0] for r in cur.fetchall()]

    return _db_retry()(_run)


def get_fact_rows(company: Optional[str] = None,
                  metric_key: Optional[str] = None,
                  period: Optional[str] = None,
                  reconciled_only: bool = True,
                  tenant_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Exact-match Path-A lookup (Amendment 2): canonical keys only — the
    caller passes canonical metric/period values resolved from a
    dictionary; there is NO fuzzy matching here by design. Reconciled-only
    by default: unreconciled rows are never Path-A eligible (B.1.1)."""
    cfg = get_settings()
    tid = tenant_id or cfg.default_tenant
    sql = ("SELECT company, metric_key, label, period, value_raw, scale, "
           "value_usd, basis, chunk_hash, char_start, char_end, "
           "verifier_class, reconciled, corpus_epoch, "
           "(SELECT c.source FROM multi_agent_chunks c "
           " WHERE c.chunk_hash = fact_rows.chunk_hash LIMIT 1) AS source, "
           "(SELECT c.page FROM multi_agent_chunks c "
           " WHERE c.chunk_hash = fact_rows.chunk_hash LIMIT 1) AS page, "
           "(SELECT substring(c.content from "
           "        fact_rows.char_start - c.char_start + 1 "
           "        for fact_rows.char_end - fact_rows.char_start) "
           "  FROM multi_agent_chunks c "
           " WHERE c.chunk_hash = fact_rows.chunk_hash LIMIT 1) AS row_text "
           "FROM fact_rows "
           "WHERE tenant_id=%s AND corpus_epoch="
           "(SELECT epoch FROM corpus_state WHERE id=1) AND reconciled=%s")
    params: List[Any] = [tid, reconciled_only]
    if company:
        sql += " AND company=%s"; params.append(company)
    if metric_key:
        sql += " AND metric_key=%s"; params.append(metric_key)
    if period:
        sql += " AND period=%s"; params.append(period)
    sql += " ORDER BY company, metric_key, period;"
    with get_db_connection(tenant_id=tid) as conn,             conn.cursor(cursor_factory=extras.DictCursor) as cur:
        cur.execute(sql, params)
        return [dict(r) for r in cur.fetchall()]


def get_chunk_records(chunk_hashes: List[str],
                      tenant_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """ADR-017 Phase 2 — receipt-ready FULL-CHUNK records for Path-A
    evidence, keyed by hash, current epoch only (source_registry join —
    a stale-epoch hash is a miss, never served). The /verify chain hashes
    the WHOLE chunk (sha256(company<source<page<transcript slice) ==
    chunk_hash), so evidence must be the chunk that CONTAINS the fact
    row — a row-level span would break the chain by construction. The
    claim's span-verbatim figure is provably inside the chunk."""
    if not chunk_hashes:
        return []
    cfg = get_settings()
    tid = tenant_id or cfg.default_tenant
    sql = ("SELECT c.chunk_hash, c.company, c.source, c.page, c.content, "
           "c.char_start, c.char_end, c.transcript_version, "
           "c.contains_table, c.arithmetic_ok "
           "FROM multi_agent_chunks c "
           "JOIN source_registry r ON r.source = c.source "
           "WHERE r.corpus_epoch = (SELECT epoch FROM corpus_state WHERE id=1) "
           "AND c.tenant_id = %s AND c.chunk_hash = ANY(%s)")
    with get_db_connection(tenant_id=tid) as conn,             conn.cursor(cursor_factory=extras.DictCursor) as cur:
        cur.execute(sql, (tid, list(set(chunk_hashes))))
        return [dict(r) for r in cur.fetchall()]


# ===========================================================================
# 6b. VERIFICATION RECEIPTS (claim -> chunk -> transcript -> hash chain)
# ===========================================================================
def sync_page_transcripts(
    jsonl_path: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
) -> int:
    """Loads the page-transcript ledger (admin identity) into page_transcripts,
    keyed per corpus epoch. Re-ingesting a source replaces its pages for the
    current epoch: DELETE+INSERT, mirroring migrate_from_manifest semantics.
    Returns the number of page rows synced."""
    cfg = get_settings()
    jsonl_path = jsonl_path or cfg.jsonl_path
    tr_path = jsonl_path.with_suffix(".transcripts.jsonl")
    if not tr_path.exists():
        logger.warning("No page-transcript ledger found (%s) — sync skipped.", tr_path)
        return 0

    with admin_connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT epoch FROM corpus_state WHERE id = 1;")
        epoch = cur.fetchone()[0]
        # Page transcripts are corpus-global (tenant 'default' row per epoch);
        # RLS-bound runtime reads them through the app-level scope, same as chunks.
        cur.execute("DELETE FROM page_transcripts WHERE corpus_epoch = %s;", (epoch,))
        n = 0
        with tr_path.open("r", encoding="utf-8") as fh:
            rows = []
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                rows.append((r["source"], r.get("company"), int(r["page"]),
                             int(r["transcript_version"]), r["transcript"],
                             r["transcript_sha256"], epoch, cfg.default_tenant))
            extras.execute_values(
                cur,
                """INSERT INTO page_transcripts
                       (source, company, page, transcript_version, transcript,
                        transcript_sha256, corpus_epoch, tenant_id)
                   VALUES %s;""",
                rows)
            n = len(rows)
    logger.info("Page-transcript sync: %d pages at corpus epoch %d.", n, epoch)
    return n


def save_verification_receipt(
    run_id: str,
    question: str,
    answer: str,
    claims: List[Dict[str, Any]],
    evidence: List[Dict[str, Any]],
    audit_verdict: str,
    contradictions: Optional[List[Dict[str, Any]]] = None,
    tenant_id: Optional[str] = None,
    model_id: Optional[str] = None,
    prompt_sha256: Optional[str] = None,
) -> bool:
    """Persists the receipt for one run (runtime identity, tenant-scoped).
    Idempotent on run_id — a re-run (retry loop) overwrites in place.
    Receipt lineage (Phase 1 / V3-roadmap item 0): model_id + prompt_
    sha256 record WHICH model family and WHICH prompt version produced
    the answer — attribution, never weight-freezing (V3_ROADMAP §3);
    a shadow-study disagreement must name its models."""
    cfg = get_settings()
    tid = tenant_id or cfg.default_tenant
    sql = """
        INSERT INTO verification_receipts (
            run_id, question, answer, claims_json, evidence_json,
            n_claims, n_evidence, audit_verdict, contradictions_json,
            corpus_epoch, tenant_id, model_id, prompt_sha256)
        VALUES (%(run_id)s, %(question)s, %(answer)s, %(claims)s::jsonb,
                %(evidence)s::jsonb, %(n_claims)s, %(n_evidence)s,
                %(verdict)s, %(contradictions)s::jsonb,
                (SELECT epoch FROM corpus_state WHERE id = 1), %(tenant)s,
                %(model_id)s, %(prompt_sha256)s)
        ON CONFLICT (run_id) DO UPDATE SET
            question = EXCLUDED.question,
            answer = EXCLUDED.answer,
            claims_json = EXCLUDED.claims_json,
            evidence_json = EXCLUDED.evidence_json,
            n_claims = EXCLUDED.n_claims,
            n_evidence = EXCLUDED.n_evidence,
            audit_verdict = EXCLUDED.audit_verdict,
            contradictions_json = EXCLUDED.contradictions_json,
            corpus_epoch = EXCLUDED.corpus_epoch,
            model_id = EXCLUDED.model_id,
            prompt_sha256 = EXCLUDED.prompt_sha256,
            created_at = now();
    """
    params = {
        "run_id": run_id, "question": question, "answer": answer,
        "claims": json.dumps(claims), "evidence": json.dumps(evidence),
        "n_claims": len(claims), "n_evidence": len(evidence),
        "verdict": audit_verdict,
        "contradictions": json.dumps(contradictions or []),
        "tenant": tid,
        "model_id": model_id,
        "prompt_sha256": prompt_sha256,
    }
    try:
        with get_db_connection(tenant_id=tid) as conn, conn.cursor() as cur:
            cur.execute(sql, params)
        logger.info("🧾 Receipt saved for run %s (%d claims, %d evidence).",
                    run_id, len(claims), len(evidence))
        return True
    except Exception as exc:
        logger.warning("Receipt save failed (non-fatal): %s", exc)
        return False


def get_verification_receipt(run_id: str,
                             tenant_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Fetches a stored receipt (runtime identity, tenant-scoped)."""
    cfg = get_settings()
    tid = tenant_id or cfg.default_tenant
    sql = """
        SELECT run_id, question, answer, claims_json, evidence_json,
               n_claims, n_evidence, audit_verdict, contradictions_json,
               corpus_epoch, created_at, tenant_id
        FROM verification_receipts
        WHERE run_id = %s AND tenant_id = %s;
    """
    try:
        with get_db_connection(tenant_id=tid) as conn, \
                conn.cursor(cursor_factory=extras.DictCursor) as cur:
            cur.execute(sql, (run_id, tid))
            row = cur.fetchone()
    except Exception as exc:
        logger.warning("Receipt fetch failed: %s", exc)
        return None
    if not row:
        return None
    out = dict(row)
    out["created_at"] = out["created_at"].isoformat() if out.get("created_at") else None
    return out


def save_cross_family_audit(run_id: str, question: str, judge_model: str,
                            judge_grounded: Optional[bool],
                            agreement: str, judge_explanation: str,
                            tenant_id: Optional[str] = None) -> None:
    """Persists one sampled cross-family audit record (the watchtower's
    log). Admin identity: the sampled auditor is an OPERATOR instrument,
    not a serving path; fail-open by contract (the caller never lets this
    break serving)."""
    with admin_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO cross_family_audits (run_id, question, judge_model, "
            "judge_grounded, agreement, judge_explanation, tenant_id) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s);",
            (run_id, question, judge_model, judge_grounded, agreement,
             judge_explanation, tenant_id or get_settings().default_tenant))


def get_cross_family_disagreements(tenant_id: Optional[str] = None,
                                   limit: int = 50) -> List[Dict[str, Any]]:
    """The operator's view: recent cross-family DISAGREEMENTS (the whole
    point of the watchtower -- the cases where the second family flags
    what the same-model auditor certified)."""
    cfg = get_settings()
    tid = tenant_id or cfg.default_tenant
    with admin_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT run_id, question, judge_model, judge_grounded, "
            "judge_explanation, created_at FROM cross_family_audits "
            "WHERE tenant_id=%s AND agreement='disagree' "
            "ORDER BY created_at DESC LIMIT %s;", (tid, limit))
        return [dict(r) for r in cur.fetchall()]


def verify_bundle_core(receipt: Dict[str, Any], claims: List[Dict[str, Any]],
                       evidence: List[Dict[str, Any]],
                       transcripts: Dict[Tuple[str, int], str],
                       chunk_truth: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """The PURE verification core — zero I/O, zero dependencies beyond the
    stdlib. Consumes pre-fetched data: receipt (with claims_json/evidence_
    json inside), claims, evidence, per-(source, page) transcripts, and the
    chunk-truth table. Returns the standard verification result dict.

    Refactor (P2.1, 2026-09-10): extracted from verify_receipt_chain so the
    OFFLINE certificate verifier (verify_certificate.py) and the server run
    the same algorithm through two entry points. verify_certificate.py is a
    DELIBERATELY INDEPENDENT stdlib reimplementation (auditor-grade: the
    verifier shares no code with the producer) — tests/test_offline_bundle.py
    proves equivalence by driving the same tamper vectors through both."""
    links_checked = links_ok = 0
    link_results: List[Dict[str, Any]] = []
    for e in evidence:
        cs, ce = e.get("char_start"), e.get("char_end")
        if cs is None or ce is None:
            link_results.append({"chunk_hash": e.get("chunk_hash"),
                                 "status": "no_span"})
            continue
        links_checked += 1
        t = transcripts.get((e.get("source"), e.get("page")))
        if t is None:
            link_results.append({"chunk_hash": e.get("chunk_hash"),
                                 "status": "transcript_missing"})
            continue
        # Tamper-suite fix 1: bounds. Python slicing truncates silently
        # (t[0:600] returns what exists) — a span claiming bytes past the
        # transcript end must FAIL, never truncate into accidental agreement.
        if not (isinstance(cs, int) and isinstance(ce, int)
                and 0 <= cs < ce <= len(t)):
            link_results.append({"chunk_hash": e.get("chunk_hash"),
                                 "status": "span_out_of_bounds"})
            continue
        # Tamper-suite fix 2: cross-attribution. The receipt's company/page
        # must match the chunk table's record for this chunk_hash — the DB
        # is the authority, the receipt is the claim. Without this, a
        # relabeled company (hash recomputed over the lie) certified.
        truth = chunk_truth.get(e.get("chunk_hash"))
        if truth is None:
            link_results.append({"chunk_hash": e.get("chunk_hash"),
                                 "status": "unknown_chunk"})
            continue
        if (truth["company"] != (e.get("company") or "")
                or truth["page"] != e.get("page")
                or truth["source"] != (e.get("source") or "")):
            link_results.append({"chunk_hash": e.get("chunk_hash"),
                                 "status": "attribution_mismatch"})
            continue
        slice_text = t[cs:ce]
        expected = e.get("content") or ""
        key = f'{e.get("company") or ""}{e.get("source") or ""}{e.get("page") or 0}{slice_text}'
        hash_ok = (hashlib.sha256(key.encode("utf-8")).hexdigest()
                   == e.get("chunk_hash"))
        verbatim_ok = slice_text == expected
        ok = hash_ok and verbatim_ok
        links_ok += int(ok)
        link_results.append({"chunk_hash": e.get("chunk_hash"),
                             "status": "ok" if ok else
                                       ("hash_mismatch" if not hash_ok
                                        else "text_mismatch"),
                             "verbatim": verbatim_ok, "hash_ok": hash_ok})

    claims_ok = True
    claim_issues: List[Dict[str, Any]] = []
    for c in claims:
        for idx in (c.get("citations") or []):
            if not (isinstance(idx, int) and 1 <= idx <= len(evidence)):
                claims_ok = False
                claim_issues.append({"claim": str(c.get("claim", ""))[:80],
                                     "bad_citation": idx})
    verified = (links_checked > 0 and links_ok == links_checked
                and claims_ok)
    reason = ("all links verified" if verified else
              ("no locatable evidence spans" if links_checked == 0
               else f"{links_checked - links_ok} broken link(s)")
              if claims_ok else f"{len(claim_issues)} bad citation(s)")
    # Receipt-Explorer support (read-only, same query results): the page
    # transcripts and per-link slices let a UI highlight the exact evidence
    # span; chunk_truth gives the authoritative attribution per chunk.
    transcripts_out: Dict[str, Dict[str, Any]] = {}
    for (src, pg), txt in transcripts.items():
        transcripts_out[f"{src}{pg}"] = {
            "source": src, "page": pg,
            "transcript": txt,
            "sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
        }
    return {
        "verified": verified,
        "links_checked": links_checked,
        "links_ok": links_ok,
        "evidence_total": len(evidence),
        "claims_total": len(claims),
        "links": link_results,
        "claim_issues": claim_issues,
        "transcripts": transcripts_out,
        "attribution": {h: t for h, t in chunk_truth.items()},
        "reason": reason,
    }


def verify_receipt_chain(receipt: Dict[str, Any]) -> Dict[str, Any]:
    """DETERMINISTIC re-verification, zero LLM tokens: for each evidence item
    carrying (source, page, char_start, char_end, chunk_hash, content), slice
    the stored page transcript and require
        sha256(company ⊣ source ⊣ page ⊣ slice) == chunk_hash
    AND slice == content verbatim. A receipt is 'verified' only when every
    chain link holds AND every claim's citations index into evidence. The
    transcript itself is pinned to the source PDF by the ingestion manifest
    (pdf_sha256) and to the corpus by the epoch recorded on the receipt."""
    evidence = receipt.get("evidence_json") or []
    claims = receipt.get("claims_json") or []
    tid = receipt.get("tenant_id") or "default"

    needed = {(e.get("source"), e.get("page")) for e in evidence
              if e.get("char_start") is not None and e.get("char_end") is not None}
    transcripts: Dict[Tuple[str, int], str] = {}
    # Company/page truth from the CHUNK TABLE — the receipt claims, the DB
    # knows. Tamper-suite finding: a relabeled company ('Meta') on Apple's
    # evidence self-consistently re-hashed otherwise passed, because company
    # never met an authority. chunk_hash is UNIQUE on multi_agent_chunks,
    # so hash -> (company, source, page) is a trusted join.
    chunk_truth: Dict[str, Dict[str, Any]] = {}
    hashes_needed = {e.get("chunk_hash") for e in evidence if e.get("chunk_hash")}
    if needed and hashes_needed:
        sql_t = ("SELECT chunk_hash, company, source, page FROM "
                 "multi_agent_chunks WHERE chunk_hash = ANY(%s);")
        try:
            with get_db_connection(tenant_id=tid) as conn, \
                    conn.cursor(cursor_factory=extras.DictCursor) as cur:
                cur.execute(sql_t, (list(hashes_needed),))
                for r in cur.fetchall():
                    chunk_truth[r["chunk_hash"]] = {
                        "company": r["company"], "source": r["source"],
                        "page": r["page"]}
        except Exception as exc:
            logger.warning("Chunk-truth fetch failed during verify: %s", exc)
            return {"verified": False,
                    "reason": f"chunk-truth-fetch-failed: {exc}",
                    "links_checked": 0, "links_ok": 0}
    if needed:
        sql = ("SELECT source, page, transcript FROM page_transcripts "
               "WHERE corpus_epoch = %s AND tenant_id = %s;")
        try:
            with get_db_connection(tenant_id=tid) as conn, \
                    conn.cursor(cursor_factory=extras.DictCursor) as cur:
                cur.execute(sql, (receipt.get("corpus_epoch"), tid))
                for r in cur.fetchall():
                    transcripts[(r["source"], r["page"])] = r["transcript"]
        except Exception as exc:
            logger.warning("Transcript fetch failed during verify: %s", exc)
            return {"verified": False, "reason": f"transcript-fetch-failed: {exc}",
                    "links_checked": 0, "links_ok": 0}

    return verify_bundle_core(receipt, claims, evidence, transcripts,
                              chunk_truth)


def build_certificate_bundle(run_id: str, tenant_id: Optional[str] = None) -> Dict[str, Any]:
    """Assembles the OFFLINE-VERIFIABLE Compliance Audit Bundle for one
    grounded run (P2.1, 2026-09-10): everything an external auditor needs
    to re-verify the certification on an air-gapped machine, with zero
    access to our API or database.

    Contents:
      receipt      — the certified answer, claims, evidence (spans+hashes)
      transcripts  — the cited pages' texts (span-slice targets)
      chunk_truth  — the authoritative (company, source, page) per hash
      sources      — per-source pdf_sha256 anchors (auditor re-hashes the
                     EDGAR-hosted filings independently)
      signature    — Ed25519 attestation over the canonical payload
                     (ATTESTATION_PRIVATE_KEY; absent if key not configured)

    The offline verifier (verify_certificate.py, shipped WITH the bundle)
    re-derives the full chain offline. We deliberately do NOT point it at
    this codebase — the verifier shares no code with the producer."""
    tid = tenant_id or get_settings().default_tenant
    receipt = get_verification_receipt(run_id, tenant_id=tenant_id)
    if not receipt:
        raise ValueError(f"no receipt for run {run_id!r}")

    evidence = receipt.get("evidence_json") or []
    claims = receipt.get("claims_json") or []
    hashes_needed = sorted({e.get("chunk_hash") for e in evidence
                            if e.get("chunk_hash")})

    transcripts, chunk_truth, sources = [], [], []
    if hashes_needed:
        with get_db_connection(tenant_id=tid) as conn,                 conn.cursor(cursor_factory=extras.DictCursor) as cur:
            marks = ",".join(["%s"] * len(hashes_needed))
            cur.execute(f"""SELECT chunk_hash, company, source, page
                             FROM multi_agent_chunks
                             WHERE chunk_hash IN ({marks})""", hashes_needed)
            for r in cur.fetchall():
                chunk_truth.append({"chunk_hash": r["chunk_hash"],
                                    "company": r["company"],
                                    "source": r["source"],
                                    "page": r["page"]})
            src_names = sorted({t["source"] for t in chunk_truth})
            if src_names:
                marks2 = ",".join(["%s"] * len(src_names))
                cur.execute(f"""SELECT source, pdf_sha256 FROM source_registry
                                 WHERE source IN ({marks2})""", src_names)
                for r in cur.fetchall():
                    sources.append({"source": r["source"],
                                    "pdf_sha256": r["pdf_sha256"]})
        marks3 = ",".join(["%s"] * len({(t["source"]) for t in chunk_truth}))
        cur_sources = sorted({t["source"] for t in chunk_truth})
        with get_db_connection(tenant_id=tid) as conn,                 conn.cursor(cursor_factory=extras.DictCursor) as cur:
            cur.execute(f"""SELECT source, page, transcript FROM page_transcripts
                             WHERE tenant_id = %s AND corpus_epoch = %s
                               AND source IN ({marks3})""",
                        [tid, receipt.get("corpus_epoch")] + cur_sources)
            for r in cur.fetchall():
                transcripts.append({"source": r["source"], "page": r["page"],
                                    "transcript": r["transcript"]})

    cert = {
        "bundle_type": "adaptive_rag_compliance_certificate",
        "schema_version": 1,
        "created_at": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).isoformat(),
        "run_id": run_id,
        "receipt": receipt,
        "claims": claims,
        "evidence": evidence,
        "chunk_truth": chunk_truth,
        "transcripts": transcripts,
        "sources": sources,
        "corpus_epoch": receipt.get("corpus_epoch"),
    }
    cert["signature"] = sign_certificate_payload(cert)
    return cert


def sign_certificate_payload(cert: Dict[str, Any]) -> Dict[str, Any]:
    """Ed25519 attestation over the canonical payload (everything except
    the signature block). Private key from ATTESTATION_PRIVATE_KEY
    (base64, 32 raw bytes — generate with scripts/generate_attestation_key.py).
    Absent key -> {'status': 'unsigned'} — the hash chain inside the bundle
    remains fully verifiable offline; the attestation is an additional
    anti-forgery layer, not the integrity mechanism."""
    priv_b64 = os.getenv("ATTESTATION_PRIVATE_KEY", "").strip()
    if not priv_b64:
        return {"status": "unsigned"}
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey)
        from cryptography.hazmat.primitives import serialization
        raw = base64.b64decode(priv_b64)
        key = Ed25519PrivateKey.from_private_bytes(raw)
        payload = {k: v for k, v in cert.items() if k != "signature"}
        canonical = json.dumps(payload, sort_keys=True,
                               separators=(",", ":"), ensure_ascii=False)
        sig = key.sign(canonical.encode("utf-8"))
        pub = key.public_key().public_bytes(
            serialization.Encoding.Raw,
            serialization.PublicFormat.Raw)
        return {"algorithm": "Ed25519", "key_id": "adaptive-rag-attest-1",
                "public_key": base64.b64encode(pub).decode("ascii"),
                "signature": base64.b64encode(sig).decode("ascii")}
    except Exception as exc:
        return {"status": "error", "error": str(exc)[:200]}


def get_source_registry() -> List[Dict[str, Any]]:
    """Source PDF SHA-256 registry (admin identity) — pins every transcript
    to its exact source document. Powers /verify's provenance display."""
    with admin_connection() as conn, \
            conn.cursor(cursor_factory=extras.DictCursor) as cur:
        cur.execute("SELECT source, pdf_sha256, chunks, corpus_epoch, "
                    "ingested_at FROM source_registry ORDER BY source;")
        rows = [dict(r) for r in cur.fetchall()]
    for r in rows:
        if r.get("ingested_at"):
            r["ingested_at"] = r["ingested_at"].isoformat()
    return rows


def get_xbrl_facts(company: Optional[str] = None,
                   metric: Optional[str] = None,
                   tenant_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """SEC-published structured facts (runtime identity, tenant-scoped) —
    the deterministic ground truth behind ADR-011's figure crosscheck."""
    cfg = get_settings()
    tid = tenant_id or cfg.default_tenant
    sql = ("SELECT company, metric, period, value, unit, derivation, "
           "derived_from, payload_sha256, source_form, corpus_epoch, "
           "confirmed_by_pdf "
           "FROM xbrl_facts WHERE tenant_id = %s")
    params: List[Any] = [tid]
    if company:
        sql += " AND company = %s"
        params.append(company)
    if metric:
        sql += " AND metric = %s"
        params.append(metric)
    sql += " ORDER BY company, metric;"
    with get_db_connection(tenant_id=tid) as conn, \
            conn.cursor(cursor_factory=extras.DictCursor) as cur:
        cur.execute(sql, params)
        rows = [dict(r) for r in cur.fetchall()]
    for r in rows:
        if r.get("value") is not None:
            r["value"] = float(r["value"])
    return rows


# ===========================================================================
# 7. OPS HELPERS
# ===========================================================================
def health_check(tenant_id: Optional[str] = None) -> Dict[str, Any]:
    """Ops health — TWO identities probed, because they fail differently
    (live finding 2026-12-14): the ADMIN identity answers the corpus-shape
    questions (epoch, chunks) and can be fully healthy while the RUNTIME
    identity — the one every query actually uses — is broken (a stale
    password/endpoint made /search 500 for every caller while /health
    stayed green). Honest statuses:
      healthy   = admin view AND runtime probe both ok
      degraded  = corpus view ok but the serving path is BROKEN
      unhealthy = even the admin/corpus view failed
    Additive fields (runtime_identity, runtime_error) — existing parsers
    of status/epoch/chunks keep working; the status semantics just got
    honest."""
    cfg = get_settings()
    tid = tenant_id or cfg.default_tenant
    try:
        with admin_connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT epoch FROM corpus_state WHERE id = 1;")
            epoch = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM multi_agent_chunks;")
            chunks = cur.fetchone()[0]
            cur.execute(
                "SELECT COUNT(*) FROM semantic_cache WHERE tenant_id = %s "
                "AND corpus_epoch = (SELECT epoch FROM corpus_state WHERE id = 1);",
                (tid,),
            )
            live_cache = cur.fetchone()[0]
    except Exception as exc:
        return {"status": "unhealthy", "epoch": None, "chunks": None,
                "live_cache_entries": None, "model": cfg.embed_model_name,
                "tenant": tid, "runtime_identity": "unknown",
                "error": f"admin view failed: {type(exc).__name__}: {exc}"[:200]}
    runtime, runtime_error = "ok", None
    try:
        with get_db_connection(tenant_id=tid) as conn, conn.cursor() as cur:
            cur.execute("SELECT 1;")
            cur.fetchone()
    except Exception as exc:
        runtime = "unhealthy"
        runtime_error = f"{type(exc).__name__}: {exc}"[:200]
    out = {"status": "healthy" if runtime == "ok" else "degraded",
           "epoch": epoch, "chunks": chunks,
           "live_cache_entries": live_cache, "model": cfg.embed_model_name,
           "tenant": tid, "runtime_identity": runtime}
    if runtime_error:
        out["runtime_error"] = runtime_error
    return out


def corpus_stats() -> Dict[str, Any]:
    with admin_connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT company, COUNT(*) FROM multi_agent_chunks GROUP BY company ORDER BY 2 DESC;")
        by_company = dict(cur.fetchall())
        cur.execute("SELECT category, COUNT(*) FROM multi_agent_chunks GROUP BY category ORDER BY 2 DESC;")
        by_category = dict(cur.fetchall())
    return {"by_company": by_company, "by_category": by_category}


# ===========================================================================
# 8. ENTRY POINT
# ===========================================================================
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    setup_database()
    verify_rls_runtime_identity()
    report = migrate_from_manifest()
    # TRANSCRIPT SYNC (deep-dive fix 2026-09-10): sync_page_transcripts was
    # defined but NEVER CALLED — a re-ingest would DELETE+reinsert chunks and
    # bump the epoch while page_transcripts silently held the OLD corpus's
    # text. New-epoch receipts would then verify against stale pages (or
    # fail transcript fetches). Order matters: AFTER migrate (reads the NEW
    # epoch), and only when the corpus actually changed.
    if report.reindexed or report.deleted_orphaned:
        n_pages = sync_page_transcripts()
        logger.info("Transcript ledger synced: %d pages for the new epoch.",
                     n_pages)
    # ADR-017 Phase 0: fact store sync — extract span-anchored rows from
    # the current epoch and reconcile them dual-key against xbrl_facts
    # (idempotent DELETE+INSERT; sets xbrl confirmed_by_pdf per B.1.5).
    try:
        stats = sync_fact_rows()
        logger.info("Fact store synced: %s", stats)
        vstats = verify_fact_rows()
        logger.info("Fact store verified: %s", vstats)
    except Exception as exc:
        logger.warning("Fact store sync failed (non-fatal): %s", exc)
    logger.info("Health: %s", health_check())

    logger.info("Sanity search: 'Tesla vehicle delivery numbers'...")
    for i, res in enumerate(pgvector_hybrid_search("Tesla vehicle delivery numbers", top_k=2), 1):
        logger.info("  Hit #%d [%s | p%s] %.4f | %s...",
                    i, res["company"], res["page"], res["fusion_score"], res["content"][:60])

    logger.info("Fuzzy company demo: company_filter='Telsa'...")
    fuzzy_hits = pgvector_hybrid_search("vehicle delivery numbers", company_filter="Telsa", top_k=3)
    logger.info("  'Telsa' resolved to: %s (%d hits)",
                {h["company"] for h in fuzzy_hits} or "NOTHING", len(fuzzy_hits))

    test_q = "What is Apple's total net sales in Q4 2023?"
    logger.info("Cache miss expected: %s", check_semantic_cache(test_q) is None)
    save_to_semantic_cache(test_q, {"answer": "$89.5 billion total net sales.", "grounded": True})
    hit = check_semantic_cache("What was Apple's total net sales for Q4 2023?")
    logger.info("Cache hit on similar phrasing: %s", bool(hit))
    logger.info("Eviction purges %d entries.", evict_from_semantic_cache(test_q))

    logger.info("RLS drill: saving entry as tenant 'acme'...")
    save_to_semantic_cache("acme confidential benchmark", {"answer": "acme-only"}, tenant_id="acme")
    with get_db_connection(tenant_id="globex") as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM semantic_cache;")
        seen = cur.fetchone()[0]
    logger.info("  Unscoped SELECT as 'globex' sees %d rows (must be 0)", seen)
    with admin_connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM semantic_cache;")
        logger.info("  Admin path sees %d rows (maintenance still works)", cur.fetchone()[0])
    evict_from_semantic_cache("acme confidential benchmark")
    logger.info("RLS drill complete.")