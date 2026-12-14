# PLAN — The Baseline Battle (plain-RAG comparison; B5 slice, owner-approved 2026-12-13)

**Goal:** convert the moat claim from assertion to measurement — run the real
system head-to-head against a plain RAG baseline and a no-retrieval control on
the SAME battery questions, in the SAME quota window, scored by the SAME judge.
Design of record: `docs/DESIGN_eval_harness.md` (§2 Baselines, §3 Metrics) —
this file is the execution slice + live progress tracker.

**Consult context (2026-12-13, gemini-3.5-flash, 2 rounds):** ranked the eval
baseline the #1 credibility gap; its two "missing item" claims (offline
verifier, token breaker) were WITHDRAWN after code verification (both exist:
`verify_certificate.py` / ADR-023). Its round-2 re-rank that dropped the
baseline was rejected as an anchor-swap. Corpus expansion conceded zero-LLM-
token ingest (background task candidate).

---

## Owner decisions (fixed)

- **20 questions now** (stratified subset of the pre-registered 42); the
  remaining 22 are decided AFTER the first comparison lands.
- No production code changes — additive script + tests + report only.
- Same brain both arms (baseline uses `RAG_EXECUTIVE_MODEL`): the variable
  under test is the verification machinery, not the model.

## The 20-question subset (stratified, frozen here)

| Stratum | n | ids |
|---|---|---|
| Covered (FastPath/fleet-servable, gold figures exist) | 10 | A01 A02 A03 A06 A07 (exact) · A11 A15 A17 (alias) · E01 E02 (multi-entity) |
| Uncovered fleet-class (segment metrics + qualitative) | 6 | B02 B03 B07 B08 · D01 D05 |
| Wrong-period / wrong-entity (honest refusal expected) | 4 | C01 C02 C04 C05 |

C06 deliberately EXCLUDED from the refusal stratum: Meta's Q4-2023 EPS exists
in the corpus (5.33 in the filing) even though XBRL disconfirmed it for
Path A — a baseline answering 5.33 would be CORRECT, so C06 is not a
must-refuse question. Documented here so nobody "fixes" it back in.

## Arms

| Arm | What it is | Outcome vocabulary |
|---|---|---|
| `plain` | hybrid search k=8 (db's own embedder) → ONE prompt, raw chunks, cite-[n] instruction. No gates/audit/cache/fleet | `vectorstore` / `verified_refusal` / `capacity_blocked` |
| `noctx` | question alone to the same model — hallucination floor | same |
| `system` | `adaptive_rag.arun_query` on the same ids, production posture (FastPath as deployed), cache disabled | pipeline's own |

**Fabrication definition (symmetric, from the design doc):** a $-figure or
percent in an answer that appears in NO evidence that arm was given
(plain/noctx: the k chunks / nothing; system: the receipt's evidence records).
Cross-scale renderings match by the battery scorer's numeric-equivalence rule
(power-of-1000 within 0.5%). Derived sums flag on BOTH arms — stated in the
report, never hidden.

## Deliverables checklist

- [x] `docs/PLAN_baseline_battle.md` (this tracker)
- [x] `scripts/plain_rag_baseline.py` — 3 arms, per-question flush,
      self-pacing on 429 hints, embedder stamp, fabrication/citation checks,
      Wilson intervals, side-by-side report (compiles; `--help` clean)
- [x] `tests/test_plain_rag_baseline.py` — **14/14 offline green** (first
      run caught a real bug: the quota-hint regex required a space Groq
      does not print — "10m44.544s" parsed as 0.0; fixed + locked)
- [x] **Full offline suite green: 474 passed** (was ~460 before the 14 new
      instrument tests)
- [ ] Disposable stack up + seeded (`scripts/local_stack_bootstrap.py`) —
      needs Docker + owner go-ahead (spends ~190K Groq tokens)
- [ ] Calm-window run: baseline arms (~75K tokens) then system arm (~110K)
- [ ] Judge grading both arms (`generate_answer_eval.py --grade`)
- [ ] `MEASUREMENTS_2026-12-XX_baseline.md` — house style, honesty ledger
- [ ] README claim updated ONLY after owner reviews the numbers

## Run instructions (when built)

```bash
# 1. offline units
pytest tests/test_plain_rag_baseline.py -q

# 2. disposable stack (NOT production — system arm writes receipts)
python scripts/local_stack_bootstrap.py     # per its own docs

# 3. the battle (one calm window; flush-per-question survives kills)
python scripts/plain_rag_baseline.py --arm plain --out eval_out
python scripts/plain_rag_baseline.py --arm noctx --out eval_out
python scripts/plain_rag_baseline.py --arm system --out eval_out
python scripts/plain_rag_baseline.py --report --out eval_out

# 4. judge (same rubric for both arms)
python scripts/generate_answer_eval.py --grade --answers eval_out/baseline_answers.jsonl --out eval_out/baseline_grades
```

## Cost budget (Groq, one 200K window or split)

plain ~60-80K · noctx ~12K · system ~110K (covered ≈ free via FastPath) ·
judge ~50K. Split across two windows if the wall bites; the flush discipline
makes every kill resumable.

## Progress log

- 2026-12-13: plan frozen (20-question subset, owner decisions, consult
  dispositioned). Interfaces verified: `pgvector_hybrid_search`,
  `embed_query`, `get_fact_rows`, `get_verification_receipt`,
  answers-jsonl schema (generate_answer_eval), battery JSON.
- 2026-12-13 (build complete): `plain_rag_baseline.py` + 14 offline tests
  green; full suite 474 passed; `--report` fail-loud verified on missing
  artifacts. **Pre-existing observation (NOT from this work):** the full
  suite can exit 1 despite "N passed" — `db.py:400`
  (`atexit.register(close_pool)`) logs after pytest closes its capture
  streams when DB-backed tests ran in-session ("I/O operation on closed
  file"). Cosmetic here, but it flips exit codes. Proposed one-line fix
  (guard the log call) — owner to approve; deliberately NOT touched in
  this scope.
- 2026-12-14: exit-code race FIXED (owner-approved): `db.close_pool` gained
  `quiet: bool = False`; the atexit hook now passes `quiet=True` (no
  logging at interpreter shutdown), main.py lifespan keeps the log.
  Verified: artifact reproduced (call stack pinned this log line; exit
  flapped 0/1) -> fixed -> full suite **474 passed, exit 0, zero shutdown
  noise**. One unrelated transient mid-verification
  (`test_rls_admin_path_still_operates`, psycopg2.OperationalError vs Neon
  during a 7:22 run) passed in isolation and on re-run — the known
  live-DB flake class.
- 2026-12-14 (MAIN-PIPELINE HEALTH CHECK, owner-directed): executed the
  ladder — suite (474 green) -> white-whale bundle (PASS 15/15 offline,
  Ed25519 ok) -> live gateway probes -> 3 live pipeline probes (~36K
  tokens) -> receipt chain. **Fixed live: stale local containers** (env
  frozen at creation: old Neon endpoint + password -> runtime auth failure
  -> /search 500; old image with RETIRED model defaults) — fixed by
  `docker compose build` + `--force-recreate`; local now mirrors
  production (models, audit split, boot smoke ok). **Probes green:**
  covered=FastPath 0 tokens/9.8s span-verbatim receipt; fleet=certified
  19.5K/55s (B-class profile, self-healed a 429); wrong-period=honest
  refusal 16.1K/39s (the known plausible-period tail). All 3 receipts
  verify true. **Findings open for owner decision:** (F2) /health says
  healthy via the ADMIN identity while the runtime identity is broken —
  misleading green; (F4) `verify_certificate.py` crashes on cp1252 Windows
  consoles (UnicodeEncodeError \u202f) before the verdict — needs a UTF-8
  guard; (F5, note) local .env carries no FASTPATH/AUDIT_MODEL/KEYS
  posture — local mirror deviates from production by default; (F6, note)
  wrong-period refusal cost (16K tokens) — the period pre-gate catches
  obvious misses only.
- 2026-12-14 (the two approved fixes + the bonus bug they caught):
  **F4 FIXED** — `verify_certificate.py` (root + bundle copies, byte-
  identical) gained a console-encoding guard: the cp1252 crash is dead,
  the exact crash command now prints the full PASS verdict (exit 0).
  **F2 FIXED** — `db.health_check` probes BOTH identities: healthy =
  admin view AND runtime probe ok; degraded = serving path broken;
  unhealthy = admin view failed. 3 offline monkeypatch tests added
  (test_db.py, psycopg2-shaped fakes). **The honest health check then
  IMMEDIATELY caught F7:** the rebuilt container reported
  `degraded, runtime_identity=unhealthy — "Session GUCs require the
  DIRECT database hostname, not -pooler"`. Empirically proven with a
  two-client race probe: through the `-pooler` hostname, a concurrent
  client WIPES the tenant binding 10/10 rounds (transaction-mode pooling
  + session GUCs); direct hostname 0/10 — the RLS binding design is
  incompatible with the pooler, and single-client probes pass by luck
  (backend affinity). **FIXED: `.env` DB_DATABASE_URL switched to the
  direct hostname; containers recreated; /health now honest-healthy with
  runtime_identity=ok.** **OWNER ACTION (production risk):** verify the
  Render dashboard's DATABASE_URL does NOT contain `-pooler` — if it
  does, production tenant binding is racy under concurrency (fails loud,
  no leak, but random query errors). Full suite: 477 passed, exit 0.
