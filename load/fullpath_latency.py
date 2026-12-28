"""Tier-1: sequential FULL-PATH latency probe — the quota-honest design.

WHY SEQUENTIAL: the full agentic path (fleet 3x + synthesis + audit) burns
~15K tokens/run; the exec-tier free cap is 8K TPM. Any concurrent load of
the full path measures quota exhaustion, not the system. This probe runs
N sequential single-stream requests with a pacing sleep, producing the
defensible single-stream P50/P95 per stage (the stage_ms field) and
end-to-end. CONCURRENCY on the full path is documented as unmeasurable on
the free tier.

CREATE-ONLY by the Tier-1 audit (2026-12-25): NOT executed live — it spends
real quota. Run manually, deliberately, at a calm window:

    venv\\Scripts\\python.exe load\\fullpath_latency.py --n 10 --sleep 60

--n 30-50 for the published percentile claim (patient: ~30-50 min with the
default 60s pacing, which self-paces under a 429 quota_hint too).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import urllib.error
import urllib.request

# FULL-PATH probes: multi-company comparisons route past the FastPath's
# single-fact lookups into the fleet -> cross-check -> synthesis -> audit.
FULL_PATH_QUESTIONS = [
    "Compare Apple and Meta total revenue growth in Q4 2023.",
    "Compare Tesla and Meta operating margins in Q4 2023.",
    "Compare Apple services and products revenue in Q4 2023.",
]


def _post_query(question: str, base: str, api_key: str) -> dict:
    body = json.dumps({"question": question}).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/query", data=body, method="POST",
        headers={"Content-Type": "application/json",
                 **({"X-API-Key": api_key} if api_key else {})})
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return {"outcome": f"http_{exc.code}", "detail": exc.read()[:200]}


def _pct(values, p):
    if not values:
        return float("nan")
    vs = sorted(values)
    k = max(0, min(len(vs) - 1, round(p / 100 * (len(vs) - 1))))
    return vs[k]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=10,
                    help="number of sequential full-path runs (30-50 for the "
                         "published percentile claim)")
    ap.add_argument("--sleep", type=float, default=60.0,
                    help="pacing seconds between runs (quota honesty)")
    ap.add_argument("--base", default=os.getenv("TARGET",
                                                "http://localhost:8000"))
    ap.add_argument("--api-key", default=os.getenv("API_KEY", ""))
    args = ap.parse_args()

    e2e: list = []
    per_stage: dict = {}
    outcomes: dict = {}
    for i in range(args.n):
        q = FULL_PATH_QUESTIONS[i % len(FULL_PATH_QUESTIONS)]
        r = _post_query(q, args.base, args.api_key)
        outcome = str(r.get("outcome"))
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
        if r.get("latency_s") is not None:
            e2e.append(float(r["latency_s"]))
        for stage, ms in (r.get("stage_ms") or {}).items():
            per_stage.setdefault(stage, []).append(ms / 1000.0)
        print(f"[{i + 1}/{args.n}] {outcome} "
              f"e2e={r.get('latency_s')}s "
              f"grounded={r.get('grounded')} "
              f"cached={r.get('cached')}")
        if i + 1 < args.n:
            time.sleep(args.sleep)

    print("\n===== SEQUENTIAL FULL-PATH LATENCY (single stream) =====")
    if e2e:
        print(f"n={len(e2e)}  P50={_pct(e2e, 50):.2f}s  "
              f"P95={_pct(e2e, 95):.2f}s  "
              f"mean={statistics.fmean(e2e):.2f}s  max={max(e2e):.2f}s")
    print("--- per stage (seconds, from stage_ms) ---")
    for stage in sorted(per_stage):
        vs = per_stage[stage]
        print(f"{stage:16s} n={len(vs):3d}  P50={_pct(vs, 50):.2f}  "
              f"P95={_pct(vs, 95):.2f}  mean={statistics.fmean(vs):.2f}")
    print(f"--- outcomes: {outcomes}")
    print("NOTE: concurrency on this path is unmeasurable on the free tier; "
          "the k6 harness covers the 0-token paths under load.")


if __name__ == "__main__":
    main()
