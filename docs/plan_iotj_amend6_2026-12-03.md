# Plan amendment 6 (3 Dec 2026, 17:15): decision on B.3, and addition item 6 (how many setup clips a user needs)

Written AFTER the B.3 results (logs/iotj_ltt.log, 3 Dec 17:00) and BEFORE any item-6 code or result.

## 1. Decision on B.3 (no post hoc variant)

B.3 is reported exactly as planned in amendment 5. L1, L4 and L5 failed and are reported as failed; L2 and L3 held.
L4 failed because REV3's abstain score (revision 1) ranks lie clips, many of which the use / drop step already answers
correctly, while Learn-then-Test controls wrong answers. A revision-2 abstain score ("is the final answer wrong?")
targets that, but it would be chosen after seeing L4 fail, so it is NOT run (decision in chat, 3 Dec: safest option).
The B.3 claim in the paper: with the user's own setup clips, Learn-then-Test gives every system a per-user certified
error bound (L3); it is a wrapper that works with any score; REV3 does not answer more clips than TMC at the same
bound (L4 failed). With about 55 test clips per UTD-MHAD person, "share of draws with test risk <= eps" is a
pessimistic measure (3 wrong of 58 already exceeds 5%), so the paper reports each unit's mean realised risk next to it
(worst unit at eps = 0.05: 2.2%).

## 2. Addition item 6: setup size

Question: how many guided setup clips does a new user need before each guarantee works and is useful?

**Facts computed before any data was touched** (they are also code checks; exact, not predictions):
| Rule | can act at all only with at least |
|---|---|
| B.1 alarm, B.2 unadjusted pair test | 19 (alpha 0.05), 9 (0.10), 4 (0.20) setup clips: smallest p-value is 1/(n+1) |
| B.2 Holm (planned rule) | 59 (0.05), 29 (0.10), 14 (0.20): Holm's first step needs p <= alpha/3 |
| B.3 LTT, delta 0.10 | 45 (eps 0.05), 22 (eps 0.10), 15 (eps 0.15): zero errors must pass |
| B.3 largest accepted error count | n = 30: -/0/0; 50: 0/1/2; 100: 1/4/8; 200: 4/12/20 (eps 0.05/0.10/0.15) |

**Setup sizes** n_E in {10, 20, 30, 40, 50, 75, 100, 150, 200}. A size is used for a person only when n_E <= half of
that person's clips (the rest is the test part). A size is reported for a dataset only when at least 80% of its
people qualify (expected: UTD-MHAD up to 50, MMAct up to 200, WearGait-PD up to about 75; the script prints the
counts). Predictions are graded only on reported sizes.

**Draws.** R = 100 per person. One shuffle of the person's clips per (person, draw), keyed on (800, dataset, person,
draw); the setup set is its first n_E clips, so the sets are nested across sizes, and the same clips are used for
every seed (a user records the setup once; seeds are model retrainings). B.3 versions are drawn per (person, seed,
draw), keyed on (801, dataset, person, seed, draw), by amendment 5's mix.

**What is computed at each size** (everything else exactly as in the stored analysis):
- B.1 alarm (iotj_conformal, calibration "enroll"): systems REV3, confidence, TMC, ECML, frozen as in B.1.
  Calibration = the setup clips' clean scores, same seed. Test = the person's lie-bench rows of non-setup clips.
  Measures: clean false-alarm rate, s_swap detection rate, at alpha in {0.05, 0.10, 0.20}.
- B.2 naming (iotj_naming, pair scores frozen as in B.2): Holm (planned rule) and unadjusted (amendment 4, post hoc,
  labelled). Measures on non-setup clips: s_swap named right / wrong (honest sensor blamed) / none; clean any named.
- B.3 LTT (iotj_ltt, revision 1): REV3, confidence, TMC, ECML. Calibration = setup clips with one version each;
  test = non-setup clips with one version each. Measures at eps in {0.05, 0.10, 0.15}: realised risk, share answered,
  share of draws within eps, mean realised risk per unit.

## 3. Predictions (written before any item-6 code or result)
- S1. B.1 validity at every size: REV3 mean clean false-alarm rate (over units and draws) <= alpha + 0.01 at
  alpha in {0.05, 0.10, 0.20}, at every reported size, on every dataset.
- S2. B.1 setup need: REV3 s_swap detection at alpha = 0.10 with n_E = 30 is within 0.05 of its value at n_E = 50,
  on every dataset.
- S3. B.2 validity at every size: unadjusted rule, honest-sensor blame on s_swap clips <= alpha + 0.01 at
  alpha in {0.05, 0.10, 0.20}, at every reported size, on every dataset (Holm reported beside it).
- S4. B.3 validity at every size: REV3 at eps = 0.10, every unit's mean realised risk <= eps at every reported size,
  on every dataset.
A prediction that fails is reported as failed.

## 4. Checks (stop on failure)
1. Reproduction: run with the stored analyses' own setup draws, the item-6 code gives exactly the stored numbers:
   B.1 enroll rows of iotj_conformal_rates.csv (lie bench: clean and s_swap), B.2 enroll rows of
   iotj_naming_rates.csv and iotj_naming_rates_unadj.csv (lie bench), B.3 enroll rows of iotj_ltt_per_unit.csv.
2. The floors of section 2: below each floor nothing alarms, nothing is named, and LTT abstains on everything.
3. Every draw: setup and test clips disjoint, setup sets nested across sizes, each clip once per B.3 stream.
4. Smoke run (fold 0, R = 5), timed, before the full run.

## 5. Outputs and commands
- results/certificate/iotj_setup_summary.csv (per dataset, unit, part B.1 / B.2 / B.3, system or rule, n_E,
  alpha or eps: means over draws and the worst person), committed
- results/certificate/iotj_setup_draws.parquet (one row per draw; git-ignored, rebuilt exactly by the script)
- python scripts/iotj_setup_size.py --folds 0 --draws 5 --tag f0     smoke run
- python scripts/iotj_setup_size.py                                  full run (CPU, minutes expected)
- Paper: one Python-made figure, guarantee and usefulness against setup size (three panels: alarm, naming, LTT; one
  line per dataset), made by the table script after the full run.

Existing scripts are imported, never edited; stored files stay byte-identical. Item 7 (continuous monitoring over
consecutive clips) is planned after item 6.
