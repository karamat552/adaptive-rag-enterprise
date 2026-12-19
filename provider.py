"""The provider/LLM seam -- extracted verbatim from adaptive_rag.py
(the module split, GAP_ANALYSIS #9, cluster 2 of 5).

Everything about TALKING TO MODELS lives here: the settings (RagSettings,
RAG_ prefix), per-stage model resolution, the engine builders (Groq /
Google / OpenRouter / the generic OpenAI-compatible seam), the circuit
breaker, the token-telemetry collector, the stage-aware failover
registry (cooldowns, retry-hint parsing, quota classification), the
per-run call budget, the engine response schemas, and the structured-
output repair helpers.

adaptive_rag.py imports every name below (the compatibility facade) --
existing "from adaptive_rag import X" calls keep working unchanged.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
import time
from functools import lru_cache
from typing import Any, Dict, List, Literal, Optional, Tuple, TypedDict

from dotenv import load_dotenv
from flashrank import Ranker, RerankRequest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

import gates                              # KNOWN_COMPANIES lives there now

load_dotenv()

logger = logging.getLogger("Provider")

class RagSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    provider: Literal["google", "groq", "openrouter", "openai_compatible"] = "groq"

    # Per-stage overrides. None -> provider-aware defaults (see below).
    router_model: Optional[str] = None      # router + query rewriter
    fleet_model: Optional[str] = None       # 3x specialist extraction + general knowledge
    executive_model: Optional[str] = None   # synthesis + grounding audit
    audit_model: Optional[str] = None       # THE SPLIT (ADR-026): the auditor's
                                            # own model; unset -> executive_model
                                            # (the pre-split same-model default)

    # Generic OpenAI-compatible seam (RAG_PROVIDER=openai_compatible):
    # any Cerebras / SambaNova / NVIDIA NIM / vLLM endpoint, zero glue code.
    base_url: Optional[str] = None
    api_key: Optional[str] = None

    # Stage-aware failover (router+fleet only; executive stays pinned).
    # JSON list of {"base_url": ..., "api_key_env": ..., "model": ...}
    failover_endpoints: Optional[str] = None

    # THE LATENCY KNOB (the experiment harness, 2026-10-25): the synthesis
    # prompt's evidence is capped to the TOP-N chunks (the rerank order —
    # a PREFIX slice, so citation positions [1..N] stay identical to the
    # full list and the receipt chain is untouched). 0 = unlimited (the
    # default behavior, byte-identical). The latency-vs-quality Pareto
    # experiment varies this per run; the judge scores the answers.
    synth_evidence_max_chunks: int = 0

    # v3.3 output discipline (the 413 fix): extraction is compression, not essays
    fleet_max_tokens: int = 800
    synth_max_tokens: int = 1800

    # Multi-query expansion (ADR-014): paraphrase the search key into
    # N filing-terminology variants, RRF-fuse the result sets. 0/1 = off/on.
    multi_query: int = 1
    multi_query_count: int = 3          # paraphrases per search (incl. original)

    # The contradiction-sharpen retry (ADR-007's ONE bounded re-retrieval).
    # Default OFF (measured 2026-12-16, ADR-007 amendment): across every
    # logged instance the sharpen re-detected IDENTICAL contradictions
    # (the sharpened query returned the same chunks) and NEVER converted
    # -- it cost one full extraction pass (~4.5K tokens, 30-60s) per
    # contradicted question. RAG_CONTRADICTION_SHARPEN=1 restores it.
    # The surface-don't-average contract (surfaced to synthesis, never
    # averaged, gates still verify) is untouched either way.
    contradiction_sharpen: bool = False

    llm_timeout_s: float = 45.0
    db_timeout_s: float = 20.0
    max_retries: int = 2
    # PER-RUN LLM-CALL BUDGET (2026-10-06, the 49.7-calls finding): the
    # healthy pipeline is ~10-13 LLM calls per question (measured per-node:
    # gateway 1 + fleet 3 + synthesis 1-5 + audit 1); the pathological tail
    # (retry loop x3 pipeline passes + in-client retries + peer rescues
    # under quota weather) measured 49.7 calls / ~178K tokens per question.
    # Beyond this cap the run fails closed to the existing refusal paths.
    max_llm_calls_per_run: int = 24
    max_concurrent_runs: int = 8
    # Near-exact replay only — see db.Settings.cache_similarity for the
    # 2026-09-13 measurement that killed the 0.92 default (bge-small
    # question embeddings cluster by topic, not intent).
    cache_similarity: float = 0.985
    cb_failure_threshold: int = 5
    cb_cooldown_s: float = 60.0
    rerank_model: Optional[str] = None      # None = flashrank default (logged)
    disable_cache_writes: bool = False


# Provider-aware defaults. Groq assignments follow the tiering principle:
# cheap models ONLY where failures are backstopped (audit catches extraction);
# the strongest model guards the audit — the one stage with no safety net.
_PROVIDER_MODEL_DEFAULTS: Dict[str, Dict[str, str]] = {
    "groq": {
        # 2026-09 catalog rotation: llama-3.1-8b-instant and llama-4-scout
        # were retired. gpt-oss-20b is the cheap tier; qwen3.8-27b the mid
        # tier; gpt-oss-120b (unchanged) still guards the executive audit.
        # Every reassignment passed the 16-point benchmark before adoption.
        "router": "openai/gpt-oss-20b",
        "fleet": "qwen/qwen3.8-27b",
        "executive": "openai/gpt-oss-120b",
    },
    "google": {
        # gemini-3.5-flash, NOT 3.6-flash: Google's free tier budgets are
        # PER-MODEL and the 3.6 generation is capped at ~20 requests/day —
        # a full pipeline run burns it before the first fleet fan-out
        # (live-verified 2026-09: 'quotaValue: 20' for 3.6-flash while
        # 3.5-flash kept serving). 3.5-flash sits on the 1,500-RPD tier.
        "router": "gemini-3.5-flash",
        "fleet": "gemini-3.5-flash",
        "executive": "gemini-3.5-flash",
    },
    "openrouter": {
        "router": "qwen/qwen3-30b-a3b:free",
        "fleet": "qwen/qwen3-30b-a3b:free",
        "executive": "qwen/qwen3-30b-a3b:free",
    },
    # Generic seam: the model name is mandatory config — there is no sensible
    # default across arbitrary endpoints. Fail loudly if unset.
    "openai_compatible": {
        "router": "", "fleet": "", "executive": "",
    },
}

_S: Optional[RagSettings] = None
_S_LOCK = threading.Lock()


def get_settings() -> RagSettings:
    global _S
    if _S is None:
        with _S_LOCK:
            if _S is None:
                _S = RagSettings()
    return _S


def get_stage_model(stage: Literal["router", "fleet", "executive",
                                   "audit"]) -> str:
    """Explicit env override wins; otherwise provider-aware default.
    The audit stage falls back to the executive model when RAG_AUDIT_MODEL
    is unset — deployments that never set it keep the exact pre-split
    behavior (one model for synthesis and audit); the split engages only
    when the audit model is explicit."""
    s = get_settings()
    explicit = {"router": s.router_model, "fleet": s.fleet_model,
                "executive": s.executive_model,
                "audit": s.audit_model or s.executive_model}[stage]
    provider_defaults = _PROVIDER_MODEL_DEFAULTS[s.provider]
    model = explicit or provider_defaults.get(stage) \
        or provider_defaults.get("executive")
    if not model and s.provider == "openai_compatible":
        raise ValueError(
            f"RAG_PROVIDER=openai_compatible needs a model for stage '{stage}': "
            f"set RAG_{stage.upper()}_MODEL (and RAG_BASE_URL/RAG_API_KEY).")
    return model


# ===========================================================================
# 1. TELEMETRY & RESILIENCE PRIMITIVES
# ===========================================================================
class UsageCollector(BaseCallbackHandler):
    """Accumulates token usage from on_llm_end. Never raises. An EMPTY
    collector's totals() == (0, 0, 0, 0) — the universal safe stand-in on
    failure paths (works for Google AND OpenAI-compatible providers)."""

    def __init__(self, model_name: str = "") -> None:
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0
        self.calls = 0
        self.model_name = model_name

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        try:
            for gen_list in (getattr(response, "generations", None) or []):
                for gen in (gen_list or []):
                    um = getattr(getattr(gen, "message", None), "usage_metadata", None)
                    if um:
                        self.input_tokens += int(um.get("input_tokens") or 0)
                        self.output_tokens += int(um.get("output_tokens") or 0)
                        self.total_tokens += int(um.get("total_tokens") or 0)
                        self.calls += 1
                        return
            tu = (getattr(response, "llm_output", None) or {}).get("token_usage") or {}
            if tu:
                self.input_tokens += int(tu.get("prompt_tokens") or 0)
                self.output_tokens += int(tu.get("completion_tokens") or 0)
                self.total_tokens += int(tu.get("total_tokens") or 0)
                self.calls += 1
        except Exception:
            pass  # telemetry must never break a request

    def totals(self) -> Tuple[int, int, int, int]:
        return (self.input_tokens, self.output_tokens, self.total_tokens, self.calls)


class CircuitOpenError(RuntimeError):
    pass


class CircuitBreaker:
    """Tiny, correct, thread-safe. Open circuit -> fail fast until cooldown."""

    def __init__(self, failure_threshold: int, cooldown_s: float) -> None:
        self._threshold = failure_threshold
        self._cooldown = cooldown_s
        self._lock = threading.Lock()
        self._failures = 0
        self._opened_at: Optional[float] = None

    def check(self) -> None:
        with self._lock:
            if self._opened_at is None:
                return
            if time.monotonic() - self._opened_at >= self._cooldown:
                self._opened_at = None       # half-open: one probe allowed
                self._failures = 0
                logger.warning("Circuit HALF-OPEN — probing LLM dependency.")
                return
            raise CircuitOpenError(
                f"LLM circuit open for another {self._cooldown - (time.monotonic() - self._opened_at):.0f}s")

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self._threshold:
                self._opened_at = time.monotonic()
                logger.error("Circuit OPENED after %d failures — cooldown %.0fs.",
                             self._failures, self._cooldown)

    @property
    def failures(self) -> int:
        with self._lock:
            return self._failures

    @property
    def state(self) -> str:
        with self._lock:
            return "open" if self._opened_at is not None else "closed"


_circuit = CircuitBreaker(get_settings().cb_failure_threshold, get_settings().cb_cooldown_s)


# ===========================================================================
# 2. PROVIDER SEAM & LAZY ENGINE FACTORY (zero import-time side effects)
# ===========================================================================
_engines: Dict[str, Any] = {}
_reranker: Optional[Ranker] = None
_engines_lock = threading.Lock()


def _bind_output_cap(engine: Any, max_tokens: int) -> Any:
    """Provider-aware output cap binding. langchain-google-genai 4.x moved
    to the native SDK config schema: 'max_tokens' raises
    GenerateContentConfig extra_forbidden at INVOKE time (found live
    2026-09: every google-provider specialist quarantined with 'Zero
    documents' downstream); the accepted field is maxOutputTokens.

    REASONING-HEADROOM FLOOR (live lesson 2026-09-09, Token Router lane):
    reasoning models burn reasoning_content BEFORE content — a 1800-token
    synthesis cap returned out=1800 with an EMPTY draft (all reasoning, no
    deliverable). A lane/provider that declared headroom (engine-level
    max_tokens, or RAG_REASONING_HEADROOM for the primary) must never be
    capped BELOW it — the stage cap becomes a floor, not a ceiling, on
    headroom-declaring engines. Engines without headroom keep the exact
    stage cap as before."""
    # Engine-level headroom: lanes built with max_tokens (failover entries)
    declared = getattr(engine, "max_tokens", None)
    # Primary-provider headroom: env knob for reasoning-model primaries.
    primary_headroom = int(os.getenv("RAG_REASONING_HEADROOM", "0") or 0)
    effective = max_tokens
    if isinstance(declared, int) and declared > 0:
        effective = max(effective, declared)
    if primary_headroom > 0:
        effective = max(effective, primary_headroom)
    if get_settings().provider == "google":
        return engine.bind(maxOutputTokens=effective)
    return engine.bind(max_tokens=effective)


def _provider_key() -> str:
    """Resolve the API key for the active provider, with actionable errors."""
    s = get_settings()
    if s.provider == "groq":
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise ValueError("GROQ_API_KEY missing (RAG_PROVIDER=groq). Add it to "
                             ".env, or set RAG_PROVIDER=google to use Gemini.")
        return key
    if s.provider == "openrouter":
        key = os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise ValueError("OPENROUTER_API_KEY missing (RAG_PROVIDER=openrouter).")
        return key
    if s.provider == "openai_compatible":
        if s.api_key:
            return s.api_key
        raise ValueError("RAG_API_KEY missing (RAG_PROVIDER=openai_compatible).")
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("GEMINI_API_KEY missing (RAG_PROVIDER=google).")
    return key


# Per-model endpoint routes (the maker/checker split, ADR-026): a VETTED
# executive-class model whose home provider differs from the global
# RAG_PROVIDER carries its own (base_url, api_key_env) route — the same
# shape as the vetted peer pool and the fleet registry. Only models that
# passed the 16-point benchmark belong here; a route never applies to
# router/fleet models (community lanes stay fleet-only per ADR-008).
_MODEL_ENDPOINT_ROUTES: Dict[str, Tuple[str, str]] = {
    # LIVE-REPLACED 2026-11-12: the old slug (nemotron-3-super-120b-a12b)
    # began 404ing at chat time — "Function 'ac74…': Not found for account"
    # (the catalog still lists it; the account's function binding is gone).
    # Caught live during the fleet-latency profile; the replacement is the
    # newer 120B-class generation, probed 200 with a real completion.
    "nvidia/nemotron-3.5-super-vl-120b-a12b":
        ("https://integrate.api.nvidia.com/v1", "NIM_API_KEY"),
    # AUDIT-CANDIDATE ROUTES (2026-12-16, the maker/checker-split search):
    # probed live (deployable + strict-JSON + no-training NIM hosting);
    # pending the ADR-012 vetting gauntlet before ANY stage assignment.
    "moonshotai/kimi-k3.1-pro":
        ("https://integrate.api.nvidia.com/v1", "NIM_API_KEY"),
    "minimaxai/minimax-m3.1-flash":
        ("https://integrate.api.nvidia.com/v1", "NIM_API_KEY"),
}


def _build_engine(model_name: str):
    """Build a LangChain chat model for the active provider. Groq, OpenRouter
    and the generic openai_compatible seam all speak the OpenAI protocol ->
    ChatOpenAI with a custom base_url. Google keeps its native SDK (better
    usage_metadata fidelity for token telemetry).
    A model with a vetted endpoint route (_MODEL_ENDPOINT_ROUTES) is built
    against ITS home endpoint instead — fail-closed when the route's key
    env var is unset (a NIM model name sent to the global provider would
    400 model-not-found)."""
    s = get_settings()
    route = _MODEL_ENDPOINT_ROUTES.get(model_name)
    if route:
        from langchain_openai import ChatOpenAI  # lazy: only needed for these providers
        base_url, api_key_env = route
        key = os.getenv(api_key_env)
        if not key:
            raise ValueError(
                f"model '{model_name}' routes to {base_url} but {api_key_env} "
                "is not set — set the env var or remove the route (fail-closed).")
        return ChatOpenAI(model=model_name, temperature=0.0,
                          timeout=s.llm_timeout_s, max_retries=3,
                          base_url=base_url, api_key=key)
    if s.provider in ("groq", "openrouter", "openai_compatible"):
        from langchain_openai import ChatOpenAI  # lazy: only needed for these providers
        if s.provider == "groq":
            base_url = "https://api.groq.com/openai/v1"
        elif s.provider == "openrouter":
            base_url = "https://openrouter.ai/api/v1"
        else:
            base_url = s.base_url
            if not base_url:
                raise ValueError("RAG_BASE_URL missing (RAG_PROVIDER=openai_compatible).")
        kwargs: Dict[str, Any] = dict(
            model=model_name, temperature=0.0, timeout=s.llm_timeout_s,
            max_retries=3, base_url=base_url, api_key=_provider_key())
        if s.provider == "openrouter":
            kwargs["default_headers"] = {"X-Title": "Adaptive-RAG-Enterprise"}
        return ChatOpenAI(**kwargs)
    return ChatGoogleGenerativeAI(
        model=model_name, google_api_key=_provider_key(),
        temperature=0.0, max_retries=3, timeout=s.llm_timeout_s)


# ===========================================================================
# 2b. STAGE-AWARE FAILOVER (router+fleet only; executive PINNED by design)
# ===========================================================================
class FailoverEndpoint(TypedDict):
    base_url: str
    api_key_env: str
    model: str
    timeout_s: float  # advisory; 0 -> global llm_timeout_s
    # optional per-endpoint output cap (reasoning-model headroom):
    # GLM-5.3-free/nemotron burn reasoning tokens BEFORE content; a small
    # cap returns content=None. 0/absent -> the stage's caps apply.
    max_tokens: int

class EndpointCooldown:
    """Per-endpoint unavailability window. Groq-style day-capped providers say
    exactly when quota returns ('Please try again in 10m44.544s'); honoring
    that beats a blind fixed cooldown. Without a parseable hint: a fixed
    window (Cerebras RPM-style resets are minute-scale)."""

    def __init__(self, default_s: float) -> None:
        self._default_s = default_s
        self._until: Dict[str, float] = {}
        self._lock = threading.Lock()

    def mark(self, endpoint_id: str, hint_s: Optional[float] = None) -> None:
        with self._lock:
            wait = hint_s if hint_s and hint_s > 0 else self._default_s
            self._until[endpoint_id] = time.monotonic() + wait
            logger.warning("Endpoint %s cooling down %.0fs (quota).",
                           endpoint_id, wait)

    def blocked(self, endpoint_id: str) -> bool:
        with self._lock:
            until = self._until.get(endpoint_id)
            return until is not None and time.monotonic() < until

    def clear(self, endpoint_id: str) -> None:
        with self._lock:
            self._until.pop(endpoint_id, None)

    def snapshot(self) -> Dict[str, float]:
        """Seconds-remaining per cooling endpoint (health reporting)."""
        with self._lock:
            now = time.monotonic()
            return {k: round(v - now, 1) for k, v in self._until.items() if v > now}


_RETRY_HINT_RE = re.compile(
    r"try again in (?:(\d+)h)?\s*(?:(\d+)m)?\s*(?:(\d+(?:\.\d+)?)s)?", re.IGNORECASE)


def parse_retry_hint(exc: Exception) -> Optional[float]:
    """Extracts a wait-seconds hint from a 429/limit error message (Groq:
    'Please try again in 10m44.544s'; also honors Retry-After style '120s')."""
    text = str(exc)
    m = _RETRY_HINT_RE.search(text)
    if not m:
        return None
    h, mnt, sec = m.groups()
    total = (int(h or 0) * 3600 + int(mnt or 0) * 60 + float(sec or 0))
    return total or None


def _is_quota_error(exc: Exception) -> bool:
    """429 / rate-limit / token-budget exhaustion class. Timeout and 5xx are
    NOT quota errors — they do not trigger endpoint switch (the global
    circuit breaker owns those)."""
    if isinstance(exc, LLMBudgetExceeded):
        return False   # a budget trip is OUR cap, not a provider rate limit
    text = str(exc).lower()
    return ("429" in text or "rate limit" in text or "rate_limit" in text
            or "quota" in text or "tokens per day" in text
            or "tpd" in text or "too many requests" in text)


class LLMBudgetExceeded(RuntimeError):
    """Per-run call budget exhausted (the 49.7-calls finding, 2026-10-06).
    Its OWN class, named truthfully: a budget trip is not a provider rate
    limit and must never be logged as one (the project's name-the-true-cause
    rule). The except-paths below pass it through untouched: no circuit
    failure, no endpoint cooldown, no peer fallback — a budget trip is not
    an endpoint problem (every endpoint shares the run's budget)."""


def _run_llm_calls() -> int:
    """Total LLM calls made this question (per-question telemetry)."""
    return sum(int(e.get("calls", 0)) for e in _MODEL_USAGE.values())


def _is_timeout_error(exc: Exception) -> bool:
    """Timeout-class failure WITHOUT importing openai's exception tree:
    asyncio.TimeoutError/TimeoutError instances, or any exception whose
    class name says timeout (openai.APITimeoutError). Live lesson
    2026-09-06: during a 429-storm the openai client honors server
    Retry-After headers (8s+15s+32s+34s...) INSIDE max_retries=3, so the
    quota wall never surfaces as a 429 — it surfaces as a bare timeout
    with an EMPTY str() — and the failover layer never sees it."""
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return True
    return "timeout" in type(exc).__name__.lower()


_failover_endpoints: Optional[List[FailoverEndpoint]] = None
_failover_lock = threading.Lock()


def get_failover_endpoints() -> List[FailoverEndpoint]:
    """Parses RAG_FAILOVER_ENDPOINTS once. Validated loudly: a malformed
    entry must fail at first use, not mid-request."""
    global _failover_endpoints
    if _failover_endpoints is None:
        with _failover_lock:
            if _failover_endpoints is None:
                raw = get_settings().failover_endpoints
                eps: List[FailoverEndpoint] = []
                if raw:
                    try:
                        entries = json.loads(raw)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"RAG_FAILOVER_ENDPOINTS is not valid JSON: {exc}") from exc
                    for i, e in enumerate(entries):
                        if not (isinstance(e, dict) and e.get("base_url")
                                and e.get("api_key_env") and e.get("model")):
                            raise ValueError(
                                f"RAG_FAILOVER_ENDPOINTS[{i}] needs base_url, "
                                f"api_key_env and model — got: {e!r}")
                        eps.append(FailoverEndpoint(
                            base_url=e["base_url"], api_key_env=e["api_key_env"],
                            model=e["model"],
                            timeout_s=float(e.get("timeout_s", 0) or 0)))
                _failover_endpoints = eps
    return _failover_endpoints


_endpoint_cooldown = EndpointCooldown(get_settings().cb_cooldown_s)


def _build_backup_engine(ep: FailoverEndpoint):
    """ChatOpenAI bound to one failover endpoint. The env var named by
    api_key_env must exist — fail loudly (config error, not runtime).
    Per-endpoint timeout_s (advisory, adversarial-review fix): an ultra-fast
    Cerebras hang must not eat the global 45s before failover proceeds.
    Per-endpoint max_tokens (live lesson 2026-09-09, Token Router lane):
    reasoning models (GLM-5.3-free, nemotron) burn reasoning tokens BEFORE
    content — a 800-token cap returns content=None (finish=length) and the
    call looks like a failure. The lane declares its own headroom; the
    ADR-008 war-story-4 lesson (consult.py's 6000 for nemotron) finally
    lives in the engine path. 0/unset -> stage caps apply as before."""
    key = os.getenv(ep["api_key_env"])
    if not key:
        raise ValueError(f"Failover endpoint {ep['base_url']}: env var "
                         f"{ep['api_key_env']} is not set.")
    from langchain_openai import ChatOpenAI
    timeout = ep.get("timeout_s") or get_settings().llm_timeout_s
    mt = int(ep.get("max_tokens") or 0)
    if mt > 0:
        return ChatOpenAI(model=ep["model"], temperature=0.0,
                          timeout=timeout, max_retries=1,
                          max_tokens=mt,
                          base_url=ep["base_url"], api_key=key)
    return ChatOpenAI(model=ep["model"], temperature=0.0,
                      timeout=timeout, max_retries=1,
                      base_url=ep["base_url"], api_key=key)


_backup_engines: Dict[str, Any] = {}
_structured_backup_cache: Dict[str, Any] = {}
_backup_engines_lock = threading.Lock()


def _get_backup_engine(ep: FailoverEndpoint):
    ep_id = f"{ep['base_url']}::{ep['model']}"
    if ep_id not in _backup_engines:
        with _backup_engines_lock:
            if ep_id not in _backup_engines:
                _backup_engines[ep_id] = _build_backup_engine(ep)
    return _backup_engines[ep_id]


def _runnable_model_id(runnable: Any) -> str:
    """Best-effort model identity from a (possibly .bind()-wrapped) engine.
    Cooldown keys are PER-MODEL: today's live lesson is that Groq's TPD
    budgets are per-model — a walled gpt-oss-20b router must never block a
    fleet call on qwen3.8-27b (separate budget, still open)."""
    for obj in (runnable, getattr(runnable, "bound", None)):
        if obj is None:
            continue
        for attr in ("model_name", "model", "deployment_name"):
            v = getattr(obj, attr, None)
            if isinstance(v, str) and v:
                return v
    return "unknown"


def _failover_stage_call(runnable: Any, messages: list, stage: str):
    """Router/fleet-stage call with endpoint failover: primary -> each cooled-
    down-free backup -> raise (upstream fail-closed paths own the terminal
    behavior). Synchronous-async pairs live at the call sites. NEVER used for
    the executive stage: synthesis+audit stays pinned to the primary model —
    a quota wall there must end in verified refusal, never a weaker model
    certifying a financial answer.

    Consult-fix 1 (primary cooldown): a quota-walled primary is marked cooling
    for its OWN retry-hint window, so the 3-specialist fan-out stops burning
    a doomed primary attempt per pass.
    Consult-fix 2 (per-endpoint timeout): backups may set timeout_s — an
    ultra-fast Cerebras hang must not eat the global 45s before failover."""
    async def _call(engine: Any, timeout_s: Optional[float] = None) -> Tuple[Any, UsageCollector]:
        collector = UsageCollector()
        result = await asyncio.wait_for(
            engine.ainvoke(messages, config={"callbacks": [collector]}),
            timeout=timeout_s or get_settings().llm_timeout_s)
        return result, collector

    async def _runner() -> Tuple[Any, UsageCollector]:
        primary_id = (f"primary::{get_settings().provider}::"
                      f"{_runnable_model_id(runnable)}")
        if _endpoint_cooldown.blocked(primary_id):
            logger.info("[%s] primary cooling down — straight to backups.", stage)
        else:
            try:
                return await _call(runnable)
            except Exception as exc:
                if _is_quota_error(exc):
                    hint = parse_retry_hint(exc)
                    _endpoint_cooldown.mark(primary_id, hint)
                    logger.warning("[%s] primary quota-blocked (%s hint) — failing over.",
                                   stage, f"{hint:.0f}s" if hint else "no")
                elif _is_timeout_error(exc):
                    # TIMEOUT COOLDOWN (live lesson 2026-09-06, white-whale
                    # Q4): a stalled primary (429-storm backoff burning the
                    # whole timeout budget) must not also starve every
                    # SIBLING specialist that retries it. A short fixed
                    # window — timeouts are transient congestion, not a
                    # day-capped quota; the circuit breaker's default is
                    # the right scale. Ownership stays quota-vs-circuit as
                    # ADR-008 drew it; this only stops the bleed.
                    _endpoint_cooldown.mark(primary_id, _endpoint_cooldown._default_s)
                    logger.warning("[%s] primary timed out — brief cooldown, "
                                   "failing over.", stage)
                else:
                    raise
        for ep in get_failover_endpoints():
            ep_id = f"{ep['base_url']}::{ep['model']}"
            if _endpoint_cooldown.blocked(ep_id):
                continue
            try:
                backup = _get_backup_engine(ep)
                # STRUCTURED-FAILOVER PARITY (live-caught 2026-09-13): the
                # primary runnable may be a schema-bound wrapper (router /
                # rewriter). A raw backup engine answers with a bare
                # AIMessage that the caller cannot parse — the query 500s.
                # Re-bind the backup to the SAME schema with the SAME
                # deterministic repair, cached per endpoint+schema.
                _schema = getattr(runnable, "_rag_schema", None)
                if _schema is not None:
                    _ck = f"{ep_id}::{getattr(_schema, '__name__', 'schema')}"
                    _bound = _structured_backup_cache.get(_ck)
                    if _bound is None:
                        _bound = _repairing_structured(backup, _schema)
                        _structured_backup_cache[_ck] = _bound
                    backup = _bound
                result, collector = await _call(
                    backup, ep.get("timeout_s") or None)
                _endpoint_cooldown.clear(ep_id)
                logger.info("[%s] failover SUCCEEDED via %s", stage, ep["base_url"])
                return result, collector
            except Exception as exc:
                if _is_quota_error(exc):
                    _endpoint_cooldown.mark(ep_id, parse_retry_hint(exc))
                    continue
                # %r, not %s (2026-09-07): NIM 503s and timeout wrappers can
                # carry empty str() — the day-3 trace showed three
                # '(non-quota): ' lines with nothing after the colon.
                logger.warning("[%s] backup %s failed (non-quota): %r",
                                stage, ep["base_url"], exc)
                continue
        raise RuntimeError(f"[{stage}] all endpoints exhausted — fail-closed "
                           f"upstream (quarantine/refusal).")

    return _runner()


def boot_smoke_test() -> Dict[str, str]:
    """Startup probe: one 1-token completion per DISTINCT configured stage
    model (router/fleet/executive often share a provider). A rotated-out or
    mistyped model name fails LOUDLY here instead of as silent quarantine
    cascades on every query (live lesson: Groq retired two models
    mid-project — every specialist 404'd for a whole test session).

    Sync (called via to_thread from the FastAPI lifespan) and CHEAP:
    probe prompts are 1 token out, well under any free-tier budget. A
    model that answers at boot is a model that can serve the first
    query; a model that 404s at boot is a config error, not a runtime
    surprise. Returns {model: 'ok'}; raises RuntimeError naming the
    failed model(s) — the caller logs it as a boot warning."""
    results: Dict[str, str] = {}
    failures: List[str] = []
    for stage in ("router", "fleet", "executive"):
        model = get_stage_model(stage)
        if model in results:
            continue          # same model, one probe
        try:
            eng = _get_engine(model)
            eng.invoke([("human", "Say OK")])
            results[model] = "ok"
        except Exception as e:
            results[model] = f"FAIL: {str(e)[:120]}"
            failures.append(f"{stage}={model}: {str(e)[:120]}")
    if failures:
        raise RuntimeError("boot smoke failed — " + "; ".join(failures))
    return results


def _get_engine(model_name: str):
    """Per-model lazy singleton. Thread-safe; one engine per distinct model."""
    if model_name not in _engines:
        with _engines_lock:
            if model_name not in _engines:
                logger.info("Initializing engine [%s] model=%s",
                            get_settings().provider, model_name)
                _engines[model_name] = _build_engine(model_name)
    return _engines[model_name]


def _get_reranker() -> Ranker:
    global _reranker
    if _reranker is None:
        with _engines_lock:
            if _reranker is None:
                s = get_settings()
                logger.info("Initializing FlashRank (model=%s)...",
                            s.rerank_model or "default")
                _reranker = (Ranker(model_name=s.rerank_model)
                             if s.rerank_model else Ranker())
    return _reranker


_structured: Dict[str, Any] = {}


def _get_router():
    if "router" not in _structured:
        _structured["router"] = _repairing_structured(
            _get_engine(get_stage_model("router")), RouteDecision)
    return _structured["router"]


def _get_rewriter():
    if "rewriter" not in _structured:
        _structured["rewriter"] = _repairing_structured(
            _get_engine(get_stage_model("router")), QueryOptimizer)
    return _structured["rewriter"]


def _get_checker():
    if "checker" not in _structured:
        # THE SPLIT (ADR-026): the auditor resolves its OWN model (falls
        # back to the executive model when RAG_AUDIT_MODEL is unset) —
        # maker (synthesis) and checker need not share blind spots
        # (KNOWN_ISSUES #11's circularity, narrowed: uncorrelated errors).
        _structured["checker"] = _repairing_structured(
            _get_engine(get_stage_model("audit")), GroundingCheck)
    return _structured["checker"]


def _repairing_structured(engine: Any, schema: Any) -> Any:
    """Structured output with a deterministic JSON-REPAIR backstop.

    Live lessons 2026-09-09 (Token Router GLM-5.3-free, two iterations):
    (1) reasoning models through non-native schema channels emit markdown-
    decorated output ('**vectorstore**\\n\\nThis question is about...') —
    Pydantic rejects it before our code runs; (2) langchain's
    include_raw=True RAISES on parse failure rather than returning the
    dict on some paths — so the repair must live in an except path, and
    when the raw text is unavailable there, we fall back to a PLAIN
    (unstructured) call whose text is repaired deterministically.

    Zero cost on healthy lanes: native parse returns untouched. Repair
    failure re-raises — every fail-closed semantic stays intact."""
    bound = engine.with_structured_output(schema, include_raw=True)

    def _extract_text(raw: Any) -> Optional[str]:
        text = getattr(raw, "content", None)
        if isinstance(text, list):
            text = "".join(b.get("text", "") for b in text
                           if isinstance(b, dict))
        if not text and isinstance(raw, dict):
            for v in raw.values():
                if isinstance(v, str) and v.strip():
                    text = v
                    break
        return text if isinstance(text, str) and text.strip() else None

    def _try_repair(raw: Any, exc: Exception):
        text = _extract_text(raw)
        if text:
            repaired = _repair_json_like(text)
            if repaired is not None:
                return schema.model_validate(repaired)
        raise exc

    def _from_result(result: Any):
        if isinstance(result, dict):
            if result.get("parsing_error") is None:
                return result["parsed"]
            raw, err = result.get("raw"), result.get("parsing_error")
            text = _extract_text(raw)
            if text:
                repaired = _repair_json_like(text)
                if repaired is not None:
                    return schema.model_validate(repaired)
            raise err or ValueError("structured-output repair failed")
        # Some langchain paths return the parsed object directly.
        return result

    class _Runnable:
        async def ainvoke(self, messages, config=None, **kw):
            try:
                return _from_result(await bound.ainvoke(messages, config=config, **kw))
            except Exception as first_err:
                # langchain 1.6 raises through include_raw=True on parse
                # failure — the raw text is NOT reliably in the exception.
                # One plain (unstructured) call supplies it deterministically;
                # its text is then repaired. The only added cost is on the
                # failure path.
                plain = await engine.ainvoke(messages, config=config, **kw)
                text = _extract_text(plain)
                if text:
                    repaired = _repair_json_like(text)
                    if repaired is not None:
                        return schema.model_validate(repaired)
                raise first_err

        def invoke(self, messages, config=None, **kw):
            try:
                return _from_result(bound.invoke(messages, config=config, **kw))
            except Exception as first_err:
                plain = engine.invoke(messages, config=config, **kw)
                text = _extract_text(plain)
                if text:
                    repaired = _repair_json_like(text)
                    if repaired is not None:
                        return schema.model_validate(repaired)
                raise first_err

    runnable = _Runnable()
    # FAILOVER STRUCTURE TAG (2026-09-13, live-caught): the failover
    # runner must re-bind backup engines to the SAME schema — a raw
    # ChatOpenAI backup returns an AIMessage, and the caller's
    # `decision.destination` crashed the whole query (AttributeError) on
    # the first router quota-failover of the service's life.
    runnable._rag_schema = schema
    return runnable


def _schema_fields_match(candidate: Dict[str, Any], schema: Any) -> bool:
    """Guard for the exception-embedded-JSON path: the candidate must
    carry at least one field the schema actually declares — exception
    strings contain JSON-looking fragments that are NOT answers."""
    try:
        fields = set(schema.model_fields.keys())
    except AttributeError:
        return False
    return bool(fields & set(candidate.keys()))


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
_ENUM_VALUES = ("vectorstore", "general_knowledge", "out_of_domain",
                "search", "rewrite", "refuse", "sharpen")


def _repair_json_like(text: str) -> Optional[Dict[str, Any]]:
    """Extract parseable JSON from model text, tolerating the observed
    failure shapes: fenced blocks, surrounding prose ('**vectorstore**\\n\\n
    This question is about...'), and bare enum words. Deterministic, zero
    LLM. None when nothing parseable is found."""
    candidates: List[str] = []
    m = _JSON_FENCE_RE.search(text)
    if m:
        candidates.append(m.group(1))
    start = text.find("{")
    if start >= 0:
        depth, end = 0, -1
        for i, ch in enumerate(text[start:], start):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end > start:
            candidates.append(text[start:end + 1])
    for cand in candidates:
        try:
            return json.loads(cand.strip())
        except Exception:
            continue
    # Enum ANYWHERE in markdown-decorated text (live shape 2026-09-09:
    # '**vectorstore**\n\nThis question is about Tesla...'). The enum word
    # IS the classification; the trailing prose is decoration.
    for known in _ENUM_VALUES:
        if re.search(rf"\b{re.escape(known)}\b", text, re.IGNORECASE):
            return {"destination": known}
    return None


# ===========================================================================
# 3. DETERMINISM & SCOPE PRIMITIVES (pure functions)
# ===========================================================================
KNOWN_COMPANIES = gates.KNOWN_COMPANIES  # owned by gates.py (the gate vocabulary)
_QUARANTINE = "[EXTRACTION_UNAVAILABLE]"   # sentinel flag — NEVER prompt prose




class RouteDecision(BaseModel):
    destination: Literal["vectorstore", "general_knowledge", "out_of_domain"] = Field(
        description="Select 'vectorstore' for SEC filings (Apple, Meta, Tesla). Select 'general_knowledge' for general finance concepts (stocks vs bonds, EBITDA). Select 'out_of_domain' for off-topic/jailbreaks.")
    active_specialists: Optional[List[str]] = Field(
        default=None,
        description="For vectorstore questions: which specialists to activate. Return ['financial'] for single-metric factual queries (revenue, EPS, margins, cash). Return ['financial','risk','product'] for comparative, multi-domain, or qualitative questions. Omit for non-vectorstore routes.")


class GroundingCheck(BaseModel):
    grounded: bool = Field(
        description="True if every numerical metric and factual claim in the report is strictly supported by the source filings. False if ungrounded.")
    explanation: Optional[str] = Field(
        default=None,
        description="Concise audit reasoning if the draft report fails verification.")


class QueryOptimizer(BaseModel):
    new_query: str = Field(
        description="Optimized search query engineered to improve semantic and keyword retrieval recall.")


# ===========================================================================
# 5. SHARED STATE
# ===========================================================================

_MODEL_USAGE: Dict[str, Dict[str, int]] = {}


def _track_model_usage(model_name: str, collector: Any) -> None:
    with _engines_lock:
        entry = _MODEL_USAGE.setdefault(
            model_name, {"input": 0, "output": 0, "calls": 0})
        entry["input"] += collector.input_tokens
        entry["output"] += collector.output_tokens
        entry["calls"] += collector.calls


