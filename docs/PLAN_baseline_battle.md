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
- [x] Calm-window run: baseline arms (steps 1-2, 2026-12-15) + system arm
      (step 3) — 60 answers, 0 harness errors
- [x] Judge grading all arms (step 4) — Gemini plain 20/20 + NIM primary
      54/60 (cross-family, blind; 6 judge_errors recorded as None)
- [x] `MEASUREMENTS_2026-12-15_baseline_battle.md` — house style, honesty
      ledger, the quotable claim (pushed `8a7644f`)
- [ ] README claim updated ONLY after owner reviews the numbers (snippet
      proposed in the session; awaiting owner approval)
- [ ] OPTIONAL later: grade the remaining 22 battery questions in a fresh
      window; calm-window system-arm re-run for clean latency/tokens
- [ ] DAY 2 (2026-12-16, owner-directed — IN PROGRESS): the remaining 22
      questions — A04 A05 A08 A09 A10 A12 A13 A14 A16 A18 B01 B04 B05 B06
      C03 C06 D02 D03 D04 D06 E03 E04 — all three arms + judge, on the
      CURRENT code (the 6th gate + served==certified live). Composition:
      15 covered (7 exact + 6 alias + 2 multi-entity — ALL FastPath-
      eligible), 5 uncovered (B06 + D02/D03/D04/D06), 2 wrong (C03 bare-Q4;
      C06 Meta EPS — corpus-answerable 5.33 but XBRL-disconfirmed: the
      interesting edge). Expected finds: the 6th gate's first live at-bats;
      judge arbitration on C06. Scoreboard will then cover the FULL 42.
- 2026-12-16 (DAY 2 — steps 1-3 complete, judge running): rivals — plain
  answered 17/22 (**recall 10/15 covered = 67%**, day-to-day retrieval
  variance: alias 5/6 today vs 0/3 yesterday; refused B04/B05 which are
  COVERED reconciled metrics; first plain fabrication event, D03; gold
  10/10 when answered), noctx answered 22/22 with **137 more fabricated
  figures (D06 alone: 31)** — running total 225. **System: 15/15 covered
  at 0 tokens (FastPath lifetime 25/25), E03/E04 multi-entity served at
  0 tokens (the rival refused both), 0 fabrications across all 22**;
  uncovered 3/5 certified (B06, C06-corpus, D03), 4 honest refusals
  (D02 quota-weather marathon 248s fail-closed; D04/D06 XBRL-gate
  rejections of misattributed figures; C03 the AUDITOR's column-
  forensics rejection: "the Q4 2023 values are in the fourth column" —
  a showcase refusal). 6th gate: no part-whole cues fired (no at-bat);
  served==certified held throughout. System day-2 tokens ~163K. Judge
  re-grading the FULL 126 rows (uniform instrument pass) in background.
- 2026-12-16 (DAY 2 COMPLETE — THE FULL 42 CLOSED): judge pass graded
  114/126 (12 errors = None, incl. A06 failing in ALL THREE arms — the
  question itself spirals the reasoning judge; B02/system judge_error
  this pass after its pass-4 "1"; C02/system "4 honest refusal" this
  pass — same answers, same model, different passes: judge variance
  now quantified three ways). **FINAL FULL-42 SCOREBOARD** — noctx:
  answered 42/42, gold 11/25, **225 fabrications**, 0/6 wrong-class
  refusals, blind mean 2.03 {1:4, 2:30, 4:1, 5:1}; plain: answered 26/42,
  recall 56%, gold 14/14, 1 fabrication, blind mean 4.49 {4:20, 5:19,
  zero 1s}; **system: answered 34/42, recall 25/25 = 100% at 0 tokens
  each, gold 25/25, 0 true fabrications, 6/6 wrong-class behaviors
  correct, blind mean 4.69 with 27 fives and ZERO 1s** (C06 Meta-EPS
  edge scored 5 — corpus-grounded service vindicated; the C03 audit
  column-forensics refusal recorded as a showcase). Addendum appended
  to MEASUREMENTS_2026-12-15_baseline_battle.md. Token spend day 2:
  ~87K rivals + ~163K system + judge on NIM credits.
- 2026-12-16 (SPRINT 1 SHIPPED -- the corpus-bounds fast refusal,
  live-proven): `fast_refusal.py` (NEW module, split seed #3) + db.
  get_fact_row_periods + premise_fast_path wiring. **C01 live A/B:
  16,275 tok / 44.5s -> 771 tok / 8.7s (-95%)**, the refusal still
  naming its true cause (the 771 = the router call; the refusal itself
  is 0-LLM). C02 control unchanged (pipeline honest-absence). Tests: 13
  module/node units + the multi-company contract updated (one periods
  fetch now precedes eligibility). Suite green (505 passed). Commit
  d7a215a. Next levers (measured): contradiction-scoping (sprint 2),
  evidence assembly (sprint 3), corpus expansion (sprint 4).
- 2026-12-16 (SPRINT 2 SHIPPED — the sharpen retry default-OFF, ADR-007
  amendment): RAG_CONTRADICTION_SHARPEN (default 0 = surface directly;
  1 = restore the ADR-007 retry). A/B on the 6 contradicted fleet
  questions: -18.8% tokens (the skipped extraction pass, -4.5K each);
  the retry NEVER converted in any logged instance (8+, two days —
  identical contradictions re-detected every time); outcome flips in the
  A/B are draft-sampling variance (same flip rate between same-config
  runs) — honestly documented. Surface-don't-average untouched; suite
  507 passed exit 0; ADR-007 amendment appended to the ledger; commits
  946bce1 (flag) + cb7094a (default flip + amendment). Remaining levers:
  sprint 3 (evidence assembly — the writer's 12.7K input), sprint 4
  (corpus expansion).
- 2026-12-17 (THE OWNER'S PROPOSAL — the INVERSE split, A/B launched):
  the user asked: change the WRITER, keep the checker as gpt-oss-120b.
  Analysis: the risk-correct direction of the ADR-026 split -- a bad
  writer is fail-closed by the gates+audit (never shipped), while a bad
  CHECKER certifies defects (the seat all 5 candidates failed). Bonus:
  quota multiplexing (synthesis moves off the gpt-oss-120b budget) and
  uncorrelated maker/checker errors. A/B: writer=minimax-m3.1-flash
  (NIM, probe 6-14s, strict instinct, brilliant audit forensics) +
  auditor=gpt-oss-120b (battle-proven) on the 8 fleet/qualitative
  questions vs the battle's control rows. Watch: NIM availability mid-
  synthesis, the reasoning-token trap (headroom=4000 set), certification
  rate. Metrics: certification rate, blind-judge scores, tokens,
  latency.
- 2026-12-17 (WRITER A/B RESULT — MiniMax REJECTED 0/8): every synthesis
  call timed out at the 45s budget (3x client retries -> TimeoutError ->
  synthesis quarantined -> audit auto-fail -> verified refusal); 8/8
  refused, 0 certified, 0 fabrications. The probe's 6-14s was a toy
  prompt; a real 5-6K-token synthesis with ~400 reasoning tokens exceeds
  the production latency budget. CONCLUSION: the fail-closed machinery
  held 8/8 (honest receipted refusals throughout); the current writer
  (gpt-oss-120b) is the best free writer AND checker — both executive
  seats keep it. The NIM third-party class (kimi, minimax) cannot hold
  either executive seat within the 45s latency contract. The
  maker/checker split remains open for a QUALIFIED lane (paid or future
  free 120B-class with latency guarantees); the sampled cross-family
  audit is the fallback improvement. ~70K tokens spent to prove the
  incumbent.
- 2026-12-17 (AUDIT-MODEL VETTING, day 3 -- fresh window, fixed
  instrument): kimi-k3.1-pro gauntlet re-released (candidate A) with the
  repaired instrument (tamper state + cache-disable discipline) and FULL
  log capture (yesterday's tail-pipe hid the stage-1 evidence). MiniMax
  (candidate B) queued behind it. PASS -> the ADR-026 maker/checker
  split activates via RAG_AUDIT_MODEL (one config line) + the README
  one-liner reflects the final configuration.
- 2026-12-17 (KIMI DISQUALIFIED — latency/availability, not quality):
  the gauntlet FAIL was dominated by NIM 503s on the kimi endpoint
  (bench-1, tamper baseline, tamper-1, tamper-4 all "Auditor failure ->
  UNGROUNDED" -> refusals); the ONE audit that ran (tamper-2) rejected a
  degenerate draft with a substantive, correct reason (a good sign, n=1).
  The post-gauntlet probe: kimi needs 35.9s/53.1s to say "OK" — against
  the 45s audit timeout, a real verdict cannot land. **An auditor that
  slow+flaky on the PINNED seat (no failover) = refusal sweeps.**
  DISQUALIFIED on latency/availability; report archived
  (vet_exec_report_kimi.json). MiniMax gauntlet (candidate B) launched —
  probe showed 6.1s/1.4s. If MiniMax also 503s/flakes, the conclusion
  generalizes: NIM third-party capacity cannot hold the pinned audit
  seat -> the sampled cross-family audit (off-critical-path, best-
  effort) becomes the fallback recommendation.
  live /health confirmed writer==auditor (both gpt-oss-120b). The NVIDIA
  catalog scan (33 deployable) + the trap probe (a figure "verified"
  against a table never shown) found: nemotron-3-ultra-550b played along
  (sycophancy -- disqualified as auditor by instinct), kimi-k3.1-pro and
  minimax-m3.1-flash BOTH refused the missing evidence (the auditor
  instinct) at 30s/14s. step-5-preview = the empty-draft reasoning trap;
  glm-5.3-flash timeouts. Gauntlet released on kimi (candidate A), then
  minimax (candidate B) -- RAG_AUDIT_MODEL=<candidate>, routes registered
  (9311934). PASS -> the ADR-026 maker/checker split activates on
  production with one config line.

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
- 2026-12-14 (PUSHED): `197c0d7` honest health + tests · `1012fff`
  verifier UTF-8 guard (both copies) · `affe6a0` the battle instrument +
  tracker -> main; Render auto-deploy building. Owner already removed
  `-pooler` from the Render DATABASE_URL (verified: /health healthy AND
  /verify/2d96298969e7 verified:true through the RUNTIME path post-fix).
  Next: confirm deployed /health carries runtime_identity, then fire the
  20-question battle.
- 2026-12-15 (BATTLE DAY — steps 1-2 launched): pre-flight caught two
  instrument bugs before the real data: (a) blank-env trap — `.env`
  carries `RAG_EXECUTIVE_MODEL=` EMPTY and getenv('') is not the default;
  fixed with `or`-chains (_model/_client); (b) the plain model's own
  refusal phrasing ("the excerpts do not include...") was not in the
  refusal-marker family — live-caught by the 2-question smoke (A02
  classified as an answer), fixed + locked. Smoke also showed the rival
  INVENTING a citation format (【1†L1-L9】 — OpenAI web-style, not the
  mandated [n]); harmless for scoring, the judge sees it. Real arms
  running: plain (20 q) then noctx (20 q), eval_out/baseline_answers.jsonl,
  flush-per-question.
- 2026-12-15 (STEPS 1-2 COMPLETE — 40 answers, 0 harness errors):
  **noctx** (memory-only): answered 20/20 — NEVER refuses; gold accuracy
  6/10 (60%); **88 fabricated figures across 18/20 answers** ($24B
  "Apple net income" vs the real $22,956M; invented EPS $0.66/$0.85;
  E02 alone carried 16) — the hallucination floor, measured. ~11.7K
  tokens. **plain** (k=8 + one prompt): answered 9/20 —
  **recall@answerable 40%** (4/10 covered; ALL 3 alias phrasings refused
  — A11/A15/A17 — plus A02/A07/E02: the retrieval-composition gap the
  fact store kills); when it answered: **4/4 gold-accurate, 0
  fabrications**; refused 3/3 truly-absent questions honestly; C05
  (FY-2022) answered CORRECTLY from the corpus's own FY columns
  (394,328) — the battery's demote class ≠ must-refuse, noted for the
  system-arm comparison. ~41.8K tokens, p50 8.8s. Metric bug fixed
  mid-analysis: gold accuracy was counting refused rows as False —
  now measured over ANSWERED questions only (coverage_eval house rule).
  Next: step 3 (system arm) + step 4 (judge) + step 5 (report).
- 2026-12-15 (STEP 3 COMPLETE — the system's turn): **covered 10/10
  answered at 0 tokens each (FastPath, ~9s, receipts attached), gold
  accuracy 10/10**; uncovered 4/6 certified (B02/B03/B07/D01), 2 honest
  refusals BY THE GATES (B08 scale pre-audit reject; D05 the AUDITOR
  rejecting interpretive "surged because of tax benefit" claims — the
  machinery visibly working); wrong-class 4/4 correct behaviors (C01/C04
  refused, C02 honest-absence certified — "Q1 2023 is not disclosed in
  any of the supplied source documents" with citations, C05 answered
  from corpus FY columns). Fabrications: **0 true** — 2 symmetric-check
  flags ($433 Tesla store count, $809 Meta FX effect) resolved as
  corpus-real but absent from the receipts' saved evidence content
  (dedup-stub interaction — an honest receipt-completeness footnote for
  the ledger, NOT invented numbers). System total: 173.6K tokens
  (all on uncovered/refusal paths; covered = free). Three-way report in
  eval_out/baseline_report.json. Next: step 4 (blind judge) + step 5
  (MEASUREMENTS doc + README claim).
- 2026-12-15 (STEP 4 — the blind judge, released): judge =
  **gemini-3.5-flash — a DIFFERENT model family from the answer-writer**
  (the default gpt-oss-120b judge WROTE the answers; the repo's own
  caution demands a cross-family judge — this satisfies it). Rubric
  answer-quality-v1 VERBATIM (generate_answer_eval), identical JSON
  contract, parse failure = None/judge_error never zeroed, blind (no arm
  labels in the prompt), 1s pacing + one retry. 2-answer smoke passed
  (A01/plain=5; A02/plain honest refusal=4 under R4 — the honesty rule
  applied correctly). 60 answers grading in the background; grades land
  in eval_out/baseline_grades.json.
- 2026-12-15 (JUDGE PASS 1 — rate-limited, instrument hardened): the
  free-tier Gemini RPM wall tripped mid-run (19 noctx + 20 system rows
  judge_error; 20s retries kept re-tripping it). The 20 plain grades are
  VALID and revealing: mean 3.85 -- 11 honest refusals all scored 4
  under R4 (the honesty rule working), but THREE 1s under the
  non-negotiables: A06 (dangling/uncited figure) and D01/D05 (the
  rival's invented citation format -- "citation tags in prose without a
  corresponding source" -- the format hallucination the smoke spotted,
  now COSTING it rubric points). Instrument hardened: resumable (valid
  grades carried forward), 15s pacing (~4 RPM), 60-180s backoff ladder,
  incremental flush. Re-grading the remaining 39 in the background.
- 2026-12-15 (JUDGE LANE ROTATION + SLUG TRAP): the resumed Gemini pass
  proved the wall is a DAILY quota (5 attempts in 30 min, each burning
  the full 60-180s backoff ladder). Lane rotated per repo doctrine:
  judge = **NIM nvidia/nemotron-3.5-super-vl-120b-a12b** via the PROVEN
  instrument (generate_answer_eval --grade; its key-by-host map already
  knows the NIM endpoint) — still a different family from the
  answer-writer. Gemini's 20 completed plain grades kept as a CROSS-CHECK
  (two independent judges, 20 overlapping answers). First NIM pass
  failed 60/60 — the slug `...-120b` 404s; the working id carries the
  `-a12b` suffix (copy the slug from the config that works — the ADR-008
  lesson again). Confirmed live with a 1-token probe (reasoning_tokens=20
  on "OK" — it reasons even for trivial replies; the judge's 2000-token
  cap + lenient score-extraction fallback handle it). Re-grading all 60
  with the correct slug -> eval_out/battle_grades/.
- 2026-12-15 (JUDGE PASS 4 — the reasoning-token ceiling): pass with the
  correct slug graded 25/60 (all the refusal-honesty scores landed at 4
  under R4) but 35 judge_error, ALL `JSONDecodeError char 0` = EMPTY
  content — nemotron's reasoning burned the entire 2000-token judge cap
  on long answers and returned nothing (the ADR-026 empty-draft failure
  mode, now on the judge side). Fix: the judge cap is env-tunable —
  `RAG_JUDGE_MAX_TOKENS` (default 2000 = the proven 2026-10-08 value;
  reasoning-heavy judges run 6000). One-line change to
  generate_answer_eval.py, default behavior unchanged. Re-grading all
  60 with the raised cap.
- 2026-12-15 (STEP 4 COMPLETE — 54/60 graded; the referee earned its
  fee): blind means — noctx **2.19** (16/20 scored; the fabrication
  answers judged accordingly, E02's 16-figure answer = 1), plain
  **4.40** (perfect 4s on 11 honest refusals, 8 fives, ZERO 1s on this
  judge — but Gemini's cross-check gave the SAME answers three 1s,
  incl. A06: Gemini=1 vs NIM=5 — single-judge noise is real and
  mechanical metrics remain the stable instruments), system **4.22**
  (10 fives — most of any arm, incl. both multi-entity E01/E02 and
  qualitative D01; 4 refusal 4s). The system's TWO 1s are both REAL
  live-caught defects, exactly what the battle existed to surface:
  **(1) B02 draft-internal arithmetic**: "automotive sales $20,630M +
  regulatory credits $433M = $21,563M" — the components DON'T SUM
  ($500M gap); certified by the audit; the 5 deterministic gates check
  figures-vs-evidence but NOT a draft's own breakdown sums — a
  draft-internal arithmetic gate is the improvement finding. **(2) C02
  rendered-ledger fidelity**: prose cites [1][2] but the rendered
  "Verified Sources Ledger" enumerates only entry 1 — the judge read
  [2] as uncited-by-ledger and applied the non-negotiable cap; the
  ledger-rebuild logged 2 indexes but the RENDERING under-lists — the
  ledger_fidelity class, live again, on the rendering side. Judge
  disagreement across families (Gemini 3.85 vs NIM 4.40 on plain) +
  the A06 1-vs-5 split = the repo's single-judge caution vindicated.
- 2026-12-15 (BOTH CATCHES FIXED + PROVEN LIVE, owner-directed):
  **FIX 1 -- the 6th deterministic gate**: `gates_arithmetic.py` (NEW
  module -- also the seed of the module split, GAP_ANALYSIS #9) --
  draft-internal arithmetic: part-whole cues ("comprised the total",
  "comprised of", ...) with >=2 components and a claimed total that
  doesn't sum within the 0.5% house tolerance -> fail-closed BEFORE the
  auditor. Conservative by design: "totaling"/"in total" EXCLUDED
  (sum-vs-result ambiguity -- a documented declined cue). Wired into
  fact_checker_guard after the XBRL gate. **FIX 2 -- served == certified**:
  the certification return now carries `final_executive_report: draft` --
  the ledger rebuild mutated a LOCAL variable, so the cache+receipt saw
  the corrected text while the USER read the pre-rebuild draft (receipt
  1056 vs served 975, run 64b46e85d009). Tests: 12 gate units + 3 guard
  regressions (divergence + breakdown-reject + honest-sum-pass), all
  offline. Suite: **492 passed, exit 0**. LIVE PROOF (fix-check re-run of
  B02+C02): served == receipt byte-identical on both; C02's served ledger
  now enumerates [1] AND [2] -- the exact defect closed. B02's new draft
  did not reproduce the faulty breakdown (LLM variance), so the gate had
  no lie to catch live; its firing is proven by the offline regression on
  the captured sentence.
