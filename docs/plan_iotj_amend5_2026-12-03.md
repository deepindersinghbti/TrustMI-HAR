# Plan amendment 5 (3 Dec 2026, 17:00): Part B.3, certified use / drop / abstain, fixed before any code

Written BEFORE scripts/iotj_ltt.py exists and before any B.3 number. Replaces the B.3 paragraph of
docs/plan_iotj_2026-12-03.md where the two differ; everything else in the plan is unchanged.
Approved in chat on 3 Dec: the per-clip mix, the two calibrations, both setup sizes.

## Why the original B.3 is changed

1. **One row per clip.** The original B.3 used "the same mix of conditions as the stored lie bench". The stored bench
   holds every clip in several versions (clean, each sensor swapped, harmless change). Those rows are not independent,
   and Learn-then-Test (LTT) assumes independent, exchangeable calibration and test points. So each clip enters a
   stream exactly once, in one version.
2. **Enrollment calibration added.** B.1 showed that calibrating on another person ("val") breaks the guarantee and
   calibrating on the user's own clips ("enroll") keeps it. B.3 reports both.
3. **Setup size.** Feasibility check before any code (Hoeffding-Bentkus p-value of LTT, delta = 0.10): with n = 50
   calibration clips a threshold can pass only if at most 0 (eps = 0.05), 1 (eps = 0.10) or 2 (eps = 0.15) answered
   clips are wrong; with n = 200: 4 / 12 / 20; n = 422: 12 / 30 / 49. With 50 clips the system must abstain on most
   clips. Decision (chat, 3 Dec): run BOTH n_E = min(50, half of the person's clips), as in B.1 and B.2, and
   n_E = half of the person's clips. On UTD-MHAD (about 108 clips per person) the two are almost the same; on MMAct
   and WearGait-PD the second is much larger.
4. **Random draws.** One enrollment draw per person gives one noisy test risk. Each person gets R = 100 random draws
   (enrollment set and versions), so validity is measured as a share of draws, as in the LTT paper's experiments.

## Known limitation, stated in the paper

"val" calibration uses the validation person's clips, which are the same clips the certificate (score weights,
naming rule, use / drop threshold) was fitted on. So "val" is not a clean LTT guarantee even within one person; it is
reported as the plan's rule. "enroll" uses only the test person's clips, which no fitting step has seen.

## Design

**Systems** (each frozen exactly as in B.1: `cert_fault_score.Frozen`, revision 1, fitted on the fold's validation
lie bench, then applied unchanged):
- REV3 (main): its score, naming rule and revision-1 use / drop to the backups.
- TMC alone: its own score, naming rule and drop (its fusion without the named sensor). Prediction L4 is about TMC.
- Also reported, not graded: confidence alone (use / abstain only) and ECML alone, so B.3 lists the same systems as B.1.

**Stream of one person** (per seed; draws keyed on (700, dataset, person, seed, draw)):
- Each of the person's clips gets one version: clean 50%, lie (`s_swap:<sensor>`) 30%, same-activity swap
  (`c_swap_same:<sensor>`) 10%, harmless change (`h_all:*`) 10%. Within a category, the sensor or variant is drawn
  uniformly among the clip's available versions. If the drawn category has no available version for the clip, the
  category is drawn again among the remaining ones (renormalised). The realised mix is reported.
- enroll: n_E clips drawn without replacement from the person's clips = calibration; the rest = test.
- val: calibration = the fold's validation person's clips, one version each by the same mix (drawn per draw); test =
  all of the test person's clips.

**Policy.** The frozen system gives each clip a final answer (use or drop) and its abstain score A (revision 1:
A = the lie score). The system answers when A < lambda and abstains otherwise.
- Loss of a clip = 1 if it is answered and the final answer is wrong, else 0. Risk = mean loss over all clips.
- Grid: lambda_0 = -inf (abstain on everything), then the 0.5%, 1.0%, ..., 100% quantiles of A on the fold's
  validation rows (all rows, no labels used), then +inf (answer everything). 202 values, strict to loose.
- p-value per lambda: Hoeffding-Bentkus (Angelopoulos et al., "Learn then Test"):
  p = min( exp(-n h(min(R_hat, eps), eps)), e P(Binomial(n, eps) <= ceil(n R_hat)) ),
  h(a, b) = a log(a / b) + (1 - a) log((1 - a) / (1 - b)).
- Fixed-sequence testing from strict to loose: walk along the grid while p <= delta; the chosen lambda is the last
  one that passed. If lambda_0 fails, the system abstains on everything.
- eps in {0.05, 0.10, 0.15}, delta = 0.10. The guarantee is stated for this mix of versions only.

**Measures** per (dataset, unit, person, seed, system, calib, n_E, eps, draw): chosen lambda, realised test risk,
share answered, accuracy among answered, abstained on everything (yes / no). Summaries per unit (people as in the
paper: UTD-MHAD 8, MMAct 20, WearGait-PD 10 folds, the fold's people pooled): share of draws with realised test risk
<= eps, mean share answered.

## Predictions (written before any code or result)
- L1 (plan, restated for draws). eps = 0.10, val: the share of draws with realised risk <= eps is >= 0.80 on every
  dataset (each unit weighted equally).
- L2 (plan). eps = 0.10, val: WearGait-PD answers at least 50% of clips (mean over units and draws).
- L3. eps = 0.10, enroll: the share of draws with realised risk <= eps is >= 0.90 on every dataset, for each n_E.
- L4. eps = 0.10, enroll: REV3 answers more clips than TMC (mean over units and draws) on at least 2 of 3 datasets.
  Graded separately for each n_E.
- L5 (from the feasibility check). eps = 0.10, enroll, n_E = min(50, half): REV3 answers fewer than 50% of clips on
  every dataset.
A prediction that fails is reported as failed.

## Checks (stop on failure)
1. Each frozen system applied to the lie bench's test rows reproduces its stored per-unit lie AUROC (1e-9), as B.1.
2. In every draw: each clip appears once; enrollment and test clips do not overlap; only available versions are used;
   the realised mix pooled per dataset is within 3 points of 50 / 30 / 10 / 10.
3. The p-value function gives the feasibility table above (largest passing error count for n = 50, 108, 200, 422,
   1000 at each eps).
4. Synthetic test: losses drawn with a known risk curve; over 1,000 calibration draws, the true risk at the chosen
   lambda is <= eps in at least 1 - delta of draws; and a planted bug (testing loose to strict) is caught.
5. Smoke run on fold 0 with R = 5 (code check, never the paper's numbers), timed, before the full run.

## Outputs and commands
- results/certificate/iotj_ltt_draws.csv (one row per draw), results/certificate/iotj_ltt_per_unit.csv (summaries)
- python scripts/iotj_ltt.py --folds 0 --draws 5 --tag f0     smoke run
- python scripts/iotj_ltt.py                                  full run (CPU, minutes expected)

## After B.3 (approved order, plans written separately before code)
Additions item 6 (how many setup clips a new user needs: sweep n_E for the B.1 alarm, the B.2 naming and B.3),
then item 7 (continuous monitoring over consecutive clips).
