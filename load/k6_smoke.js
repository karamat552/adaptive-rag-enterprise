// Tier-1 local load harness — 0-token paths ONLY, LOCAL uvicorn ONLY.
//
// SCOPE (honest by design):
//   * FastPath-served covered questions, cache replays, /health, /search —
//     zero LLM tokens; the full agentic path is NOT load-testable on the
//     free tier (~15K tokens/run vs the 8K TPM exec cap) and is measured
//     sequentially by load/fullpath_latency.py instead.
//   * Never aim this at Render — a free-instance run measures Render, not
//     the pipeline. Target a local `uvicorn main:app --port 8000`.
//
// TWO PASSES (the designed protocol):
//   Pass A — rate-limit fairness (default SERVICE_RATE_LIMIT_PER_MIN=10):
//       k6 run -e TARGET=http://localhost:8000 -e API_KEY=... -e PROFILE=passA load/k6_smoke.js
//     Expect: 429s appear once the per-IP bucket drains and are counted by
//     the service (rate_limited_total) — the bucket clips, not the system.
//   Pass B — true latency (limit raised at LAUNCH TIME only, never committed):
//       SERVICE_RATE_LIMIT_PER_MIN=1000 uvicorn main:app --port 8000
//       k6 run -e TARGET=http://localhost:8000 -e API_KEY=... -e PROFILE=passB load/k6_smoke.js
//     Expect: P50/P95/P99 of the 0-token paths + admission-semaphore
//     behavior without bucket clipping.
//
// k6 is NOT installed on this dev machine (checked 2026-12-25) — these runs
// are delivered as commands, execution pending an install (choco install k6).

import http from 'k6/http';
import { check, sleep } from 'k6';

const TARGET = __ENV.TARGET || 'http://localhost:8000';
const API_KEY = __ENV.API_KEY || '';
const PROFILE = __ENV.PROFILE || 'passB';

const COVERED_Q = 'What was Tesla total automotive revenue in Q4 2023?';

const params = {
  headers: {
    'Content-Type': 'application/json',
    ...(API_KEY ? { 'X-API-Key': API_KEY } : {}),
  },
};

export const options = PROFILE === 'passA'
  ? { // Pass A: burst past the default bucket; 429s are the EXPECTED result.
      scenarios: {
        bucket_burst: {
          executor: 'constant-arrival-rate', rate: 30, timeUnit: '1s',
          duration: '60s', preAllocatedVUs: 20, maxVUs: 40,
        },
      },
      thresholds: {
        // 429s are signal here, not failure — only transport errors fail.
        http_req_failed: ['rate<0.05'],
      },
    }
  : { // Pass B: sustained 0-token traffic, no bucket clipping.
      scenarios: {
        steady: {
          executor: 'ramping-arrival-rate',
          startRate: 2, timeUnit: '1s',
          stages: [
            { target: 10, duration: '30s' },
            { target: 10, duration: '60s' },
            { target: 25, duration: '30s' },
          ],
          preAllocatedVUs: 30, maxVUs: 80,
        },
      },
      thresholds: {
        http_req_failed: ['rate<0.01'],
        http_req_duration: ['p(50)<300', 'p(95)<1500', 'p(99)<3000'],
      },
    };

export default function () {
  // 1. liveness (no auth, no DB) — the floor of the serving stack.
  const health = http.get(`${TARGET}/live`);
  check(health, { 'live 200': (r) => r.status === 200 });

  // 2. FastPath-served covered question (0 LLM tokens; cache may replay).
  const q = http.post(`${TARGET}/query`,
      JSON.stringify({ question: COVERED_Q }), params);
  check(q, {
    'query 200 or 429': (r) => r.status === 200 || r.status === 429,
    'fastpath or cached or 429': (r) => r.status === 429 ||
        (r.status === 200 && ['fastpath', 'cache'].includes(
            String(r.json('served_path') || r.json('outcome') || ''))),
  });

  // 3. raw hybrid-search debugger (DB-only, 0 tokens).
  const s = http.post(`${TARGET}/search`,
      JSON.stringify({ question: COVERED_Q, top_k: 5 }), params);
  check(s, { 'search 200/422/429': (r) => [200, 422, 429].includes(r.status) });

  sleep(PROFILE === 'passA' ? 0 : 0.2);
}
