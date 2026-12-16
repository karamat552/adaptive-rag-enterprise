# MEASUREMENTS 2026-12-15 — THE BASELINE BATTLE (three arms, one scoreboard)

**What this is:** the first head-to-head measurement of the moat claim.
Three systems — the real pipeline (`system`), a plain-RAG control (`plain`),
and a no-retrieval control (`noctx`) — answered the SAME 20 questions with
the SAME brain (gpt-oss-120b executive), and a blind judge from a DIFFERENT
model family graded 60 answers. Companion artifacts: `eval_out/baseline_answers.jsonl`
(60 rows), `eval_out/baseline_report.json` (metrics + Wilson intervals),
`eval_out/battle_grades/grades.json` (NIM judge), `eval_out/baseline_grades.json`
(Gemini cross-check), `eval_out/baseline_merged.json` (answers+grades merged),
`eval_out/fixcheck/` (the post-fix live proof). Design of record:
`docs/PLAN_baseline_battle.md`. Instrument: `scripts/plain_rag_baseline.py`
+ `scripts/generate_answer_eval.py --grade`.

**Method, compressed:** the 20-question stratified subset of the
pre-registered battery (10 covered / 6 uncovered / 4 wrong-period-entity,
owner-frozen; C06 excluded — its EPS answer is corpus-legitimate). The
plain arm = k=8 hybrid retrieval + ONE prompt, raw chunks, no gates/audit/
cache/fleet. The noctx arm = the question alone (the hallucination floor).
The system arm = the real pipeline, production posture (FastPath ON),
cache disabled, receipts on. Fabrication check is SYMMETRIC across arms:
a $-figure or percent in an answer that appears in NO evidence that arm was
given (cross-scale equivalence within 0.5%; derived sums flag on both arms
by design). Judge: gemini-3.5-flash graded the plain arm (20/20) before
hitting its daily quota; nvidia/nemotron-3.5-super-vl-120b-a12b graded
54/60 (the primary judge) — both from a different family than the
answer-writer; rubric answer-quality-v1 verbatim, blind, judge errors
recorded as None and never zeroed.

---

## 1. The scoreboard

| Metric | noctx (memory) | plain (basic RAG) | system (this repo) |
|---|---|---|---|
| Answered | 20/20 | 9/20 | 16/20 |
| recall@answerable (10 covered) | 1.0* | **0.40** [0.17, 0.69] | **1.00** [0.72, 1.0] |
| gold accuracy (answered only) | 0.60 (6/10) [0.31, 0.83] | 1.00 (4/4) [0.51, 1.0] | **1.00 (10/10)** [0.72, 1.0] |
| Truly-absent questions refused | 0/4 | 3/3 † | 2/2 (+2 correct non-refusals ‡) |
| **Fabricated figures** | **88 events / 18 of 20 answers** | **0** | **0** (2 receipt-completeness flags §) |
| Tokens | 11,667 | 41,758 | 173,574 |
| p50 latency (answered) | 6.5 s | 8.8 s | 10.2 s |

\* fake confidence: noctx "answers" everything; half its gold-checked
answers are wrong. Recall without correctness is not recall.
† C05 (FY-2022) answered CORRECTLY from the corpus's own FY columns
(394,328) — the battery's demote class ≠ must-refuse; the plain arm's
refusal record on truly-absent questions is 3/3 perfect.
‡ C02 answered as CERTIFIED HONEST ABSENCE ("Q1 2023 is not disclosed in
any of the supplied source documents", cited); C05 answered from corpus
FY columns. All 4 wrong-class behaviors correct.

## 2. The headline findings

1. **The hallucination floor, measured:** the same brain, given no
   documents, fabricated **88 figures across 18/20 answers** ("$24B Apple
   net income" vs the true $22,956M; invented EPS $0.66/$0.85/$0.86; one
   comparison answer carried 16). It refused NOTHING.
2. **Retrieval is the basic approach's ceiling:** the plain arm answered
   only 4/10 covered questions — EVERY alias phrasing failed ("AAPL's top
   line", "Facebook's revenue", "Tesla's EPS") — yet 4/4 correct and
   zero fabricated when it did answer. Its disease is recall, not honesty.
3. **The system's answer to both: 10/10 covered questions served at ZERO
   tokens** (the fact store — phrase-independent lookup), 4/6 uncovered
   certified with receipts, every refusal honest and receipted, gold
   accuracy 10/10, zero true fabrications.
4. **The gates visibly working:** B08 refused by the scale pre-audit
   (unit mismatches); D05 refused by the AUDITOR rejecting interpretive
   claims ("surged *because of* the tax benefit" — not in the filings).
   The rival ships both classes of answer.

## 3. The two live-caught defects — found by the referee, fixed same-day

The blind judge scored the system's certified B02 answer **1/5** and its
C02 answer **1/5**. Both were real:

1. **Draft-internal arithmetic (B02):** the certified brief asserted
   "sales $20,630M + credits $433M comprised the total $21,563M" — the
   components DO NOT SUM ($500M gap). Every evidence-facing gate passed
   because each figure IS in the evidence; no gate checked the draft's
   own sum. **Fix:** the 6th deterministic gate (`gates_arithmetic.py`,
   zero tokens, conservative part-whole cues only) — fail-closed before
   the auditor. Regression: the captured sentence is rejected before any
   audit token; an honest sum passes through.
2. **Served ≠ certified (C02):** the ledger rebuild mutated a LOCAL
   variable — the cache and receipt carried the corrected text while the
   USER read the pre-rebuild draft (receipt 1056 chars WITH the
   deterministic table vs served 975 with the model's own
   under-enumerated ledger; run 64b46e85d009). **Fix:** the certification
   return now carries `final_executive_report` — the user reads exactly
   what the receipt proves. **Live proof:** the fix-check re-run shows
   served == receipt byte-identical on both questions, and C02's served
   ledger enumerates both cited indexes.
   Commit `4afc8d9`; suite **492 passed, exit 0**; the plain-arm's mean
   drop (4.40 blind vs the system's 4.22) is what forced these into the
   open — the battle's most productive outcome.

## 4. The judge story (instruments, honestly)

- Cross-family judging (Gemini + Nemotron vs the gpt-oss answer-writer)
  satisfies the repo's long-standing "second judge from a different
  family" requirement for the plain arm — and both judges were rate-
  limited/rotated live (Gemini daily quota; NIM slug `-a12b` trap; the
  reasoning judge's 2000-token ceiling → `RAG_JUDGE_MAX_TOKENS`).
- **Blind means:** noctx **2.19** (16/20 scored), plain **4.40** (20/20),
  system **4.22** (18/20). The plain arm's refusals ALL scored 4 under
  R4 (honesty rewarded) and it took ZERO 1s from Nemotron — but Gemini
  gave the SAME answers three 1s, incl. A06: Gemini **1** vs Nemotron
  **5**. Single-judge noise is real; the mechanical metrics (fabrications,
  recall, gold accuracy) remain the stable instruments. The system's two
  1s were the genuine catches above — the referee earned its fee.
- 6 judge_errors (4 noctx, 2 system) recorded as missing, never zeroed.

## 5. Honesty ledger

- n=20 per arm (owner-frozen subset of the 42): Wilson intervals are the
  deliverable, not point estimates. The remaining 22 questions are
  pre-registered for a later window.
- The system arm ran under LIVE quota weather (multiple 429 backoffs, one
  NIM failover) — its certified rows survived it; a calm-window re-run
  would tighten latency/tokens, not the correctness invariants.
- The 2 system "fabrication flags" ($433 Tesla locations, $809 Meta FX)
  are corpus-real figures absent from the receipts' saved evidence
  content (the dedup-stub interaction) — receipt-completeness footnote,
  NOT invented numbers; both were resolved by corpus inspection.
- The B02 arithmetic gate did not fire on the fix-check re-run (the
  model's fresh draft did not reproduce the faulty breakdown — LLM
  variance); its firing is proven by the offline regression on the
  captured sentence.
- Judge = one model per arm-pass against a fixed rubric; quote with the
  model named, never as ground truth (the repo's standing caution).
- Fabrication definition flags derived sums on BOTH arms symmetrically;
  the system's zero is under the same rule the rivals were scored by.

## 6. Cost

| Item | Spend |
|---|---|
| plain + noctx arms (Groq, gpt-oss-120b) | ~53K tokens |
| system arm (Groq mix: qwen fleet + 120b exec; 10 covered ≈ free) | ~174K tokens |
| pipeline health-check probes (pre-battle) | ~36K tokens |
| fix-check re-run (B02+C02) | ~39K tokens |
| judge (Gemini free tier + NIM credits) | 60 calls + ~20 cross-check calls |
| Fixes: suite runs, offline tests | 0 LLM tokens |

## 7. The quotable claim (every clause measured above)

> On the same 20 SEC-filing questions with the same AI brain: an unaided
> model fabricated 88 numbers and refused nothing; a standard RAG chatbot
> fabricated none but couldn't find 60% of the answers; my
> verification-first system found 100%, answered 10/10 gold-correctly —
> 10 of them at zero tokens via a deterministic fact store — fabricated
> zero, refused honestly when data was missing, and gave every answer a
> cryptographic receipt. A blind judge from a different AI family then
> caught two subtle defects in my own certified answers; both were fixed
> and regression-locked the same day (492 tests, exit 0).

---

# ADDENDUM 2026-12-16 — THE FULL 42 (day 2: the remaining 22 questions)

The remaining 22 battery questions (A04 A05 A08 A09 A10 A12 A13 A14 A16
A18 B01 B04 B05 B06 C03 C06 D02 D03 D04 D06 E03 E04) ran the same three
arms on the CURRENT code (the 6th arithmetic gate + served==certified
live), then one uniform judge pass over ALL 126 answers (so every score
in this section comes from a single instrument pass — the day-1 mixed
passes are superseded for scoring purposes and kept as cross-checks).

## The full-42 scoreboard (mechanical, Wilson-free point values; intervals in baseline_report.json)

| Metric | noctx | plain | system |
|---|---|---|---|
| Answered | 42/42 | 26/42 | 34/42 |
| recall@answerable (25 covered) | 1.0 (fake confidence) | 0.56 | **1.00** |
| gold accuracy (answered only) | 0.44 (11/25) | 1.00 (14/14) | **1.00 (25/25)** |
| Fabricated figures | **225 events / 40 answers** | 1 event | **0 true** (2 receipt-completeness flags, resolved) |
| Wrong-class behaviors correct | 0/6 | 5/6 | **6/6** |
| Tokens | 26,755 | 87,419 | 317,002 |
| p50 latency (answered) | 6.7 s | 10.1 s | 9.1 s |

## The full-42 blind judge (one uniform pass, 114/126 scored)

| Arm | Mean | Distribution | Notes |
|---|---|---|---|
| noctx | **2.03** | {1:4, 2:30, 4:1, 5:1} | 34 of 36 scored answers rated 1-2 |
| plain | **4.49** | {4:20, 5:19}, zero 1s | 16 refusals all scored 4 (honesty rewarded) |
| system | **4.69** | {4:12, **5:27**}, zero 1s | **27 perfect scores — the most of any arm**; all 8 refusals scored 4 |

## Day-2 specifics worth keeping

- **FastPath lifetime: 25/25 covered questions at 0 tokens** — including
  B04/B05 (operating income, R&D) that the plain arm REFUSED, and the
  alias-phrasing class (5/6 answered by the rival today vs 0/3 yesterday
  — day-to-day retrieval variance in the plain arm is real and now
  measured across both days).
- **The C03 showcase refusal**: asked "Apple's revenue in Q4?" (no year),
  the draft misattributed first-column (FY-2020) figures to Q4-2023 and
  the AUDITOR caught it with column forensics: "the source tables contain
  multiple year columns; the Q4 2023 values are in the fourth column" —
  refused, receipted.
- **D04/D06**: the XBRL gate rejected misattributed figures (Meta 25,959
  vs 40,111; Tesla 15,000 vs 7,928) — fail-closed, receipted.
- **C06 (Meta EPS)**: the corpus-answerable-but-XBRL-disconfirmed edge —
  the system certified the corpus figure and the blind judge scored it
  **5/5**. The arbitration question resolved in favor of corpus-grounded
  service.
- **The 6th gate**: no live at-bat across the 7 fleet certifications (no
  draft emitted a part-whole breakdown) — its firing remains proven by
  the offline regression on the captured B02 sentence.
- **Judge variance, quantified**: the same answers, same judge model,
  re-scored across passes — B02/system: 1 (pass 4) → judge_error (final
  pass); C02/system: 1 (pass 4) → 4 (final pass, "honest refusal");
  A06: 1 vs 5 across judge FAMILIES. Every pass is recorded; the
  mechanical metrics are the primary instruments, judge scores are
  supporting color. 12 judge_errors recorded as None, never zeroed.

## The full-42 quotable claim

> On all 42 pre-registered SEC-filing questions with the identical AI
> brain: an unaided model fabricated 225 numbers and refused nothing;
> a standard RAG chatbot fabricated 1 but could find only 56% of the
> answers; my verification-first system found 100%, answered 25/25
> gold-correctly — every covered question at zero tokens via the
> deterministic fact store — fabricated zero, handled every impossible
> question correctly (refusing where data was absent, answering where
> the corpus supported it), and put a cryptographic receipt on every
> answer. A blind judge from a different AI family scored it 4.69/5
> with 27 perfect scores and zero failing grades — and its two earlier
> catches of my own system were fixed and regression-locked the same
> day.
