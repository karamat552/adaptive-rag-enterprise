# Load & Latency Harness (Tier-1, 2026-12-25)

Two instruments, two honest scopes. **Neither runs in CI** — these are
manual/local runtime benchmarks by design (ground rule #2).

## 1. `k6_smoke.js` — 0-token paths under load (local only)

Scope: `/live`, FastPath-served `/query` (0 LLM tokens), `/search` (DB-only).
The full agentic path is deliberately EXCLUDED (quota-infeasible: ~15K
tokens/run vs the 8K TPM exec cap).

Status: **written, not executed** — k6 is not installed on this machine
(checked 2026-12-25). Install: `choco install k6` (or winget).
`k6_smoke.js` syntax is **unvalidated locally** (no k6 binary to parse it) - the first `k6 run` doubles as the syntax check.

### Pass A — rate-limit fairness (default SERVICE_RATE_LIMIT_PER_MIN=10)

    # terminal 1: the service at production defaults
    uvicorn main:app --port 8000
    # terminal 2:
    k6 run -e TARGET=http://localhost:8000 -e API_KEY=<key> -e PROFILE=passA load/k6_smoke.js

Expected: 429s appear once the per-IP token bucket drains and
`rate_limited_total` climbs on `/metrics` — the bucket clips, the system
stays healthy. Failure mode this catches: 429s leaking as 500s, or the
bucket never refilling.

### Pass B — true latency (limit raised at LAUNCH TIME only, never committed)

    SERVICE_RATE_LIMIT_PER_MIN=1000 uvicorn main:app --port 8000
    k6 run -e TARGET=http://localhost:8000 -e API_KEY=<key> -e PROFILE=passB load/k6_smoke.js

Expected: P50/P95/P99 of the 0-token paths + admission-semaphore queueing
behavior without bucket clipping.

**Never aim at Render** — a free-instance run measures Render, not the
pipeline.

## 2. `fullpath_latency.py` — sequential full-path latency (spends quota)

The full path (fleet ×3 → cross-check → synthesis → audit) is measured
SEQUENTIALLY with pacing, because concurrent full-path load on the free
tier measures quota exhaustion, not the system. Create-only in the Tier-1
run — it is NOT executed automatically.
**Unexecuted** as of 2026-12-27: running it spends real LLM quota (k6_smoke.js, by contrast, targets the 0-token paths and is unexecuted only because k6 is not installed).

    venv\Scripts\python.exe load\fullpath_latency.py --n 10 --sleep 60     # smoke
    venv\Scripts\python.exe load\fullpath_latency.py --n 30 --sleep 60     # percentile claim

Outputs: end-to-end P50/P95/mean/max, per-stage P50/P95 from the run's
`stage_ms` field, and the outcome distribution (answered / refusal /
quarantined). Run at a calm quota window; the probe self-reports 429
outcomes instead of dying on them.

## What these two instruments prove together

| Claim | Instrument |
|---|---|
| 0-token paths hold P95 < ~1.5s under concurrency | k6 Pass B |
| Rate limiting is fair and fail-closed (429, never 500) | k6 Pass A |
| Single-stream full-path latency per stage (the real number for the "<1s vs 45+s" class of claims) | fullpath_latency.py |
| Stage-level breakdown (where the time actually goes) | both (`stage_ms` / histogram) |
