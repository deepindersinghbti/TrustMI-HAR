# Plan amendment 1 (3 Dec 2026, afternoon): Part B.1 additions

Amends docs/plan_iotj_2026-12-03.md, Part B.1. Written after the A.4 results and BEFORE any Part B result.
Everything in the original B.1 stays as written; this note adds two analyses and fixes implementation details.

## Why
The A.4 scorer used the B.1 alarm (alpha = 0.05, calibrated on the fold's validation person's clean clips, per
seed). REV3's measured false-alarm rate on the test people's clean clips was 10.5% (UTD-MHAD) and 11.2% (MMAct),
5.5% on WearGait-PD (about 18 calibration people per fold); TMC and ECML stayed at 4.5-5.9%. Two consequences:
(1) calibrating on ONE other person may not carry REV3's guarantee to a new person; (2) comparisons of "harmful
caught" and "attack success" between systems were made at different real alarm rates.

## Analysis E (replaces the idea of calibrating on more people)
Calibrating on other people is not possible with stored outputs: in a UTD-MHAD / MMAct fold, the only people the
models never trained on are the validation person and the test person (training people's clips are in-sample and
were never scored). Instead: **per-user enrollment calibration**, the IoT setup phase in which a new user's first
clips are assumed untampered.
- For each test person: an enrollment set of n_E = min(50, half of that person's clean clips) clean clips, drawn
  uniformly without replacement, keyed on (300, person id), the same clips for every seed.
- p-value of a clip = (1 + number of the SAME person's enrollment clips, same seed, with score >= the clip's score)
  / (n_E + 1); alarm when p <= alpha.
- Evaluated only on that person's clips that are NOT in the enrollment set (clean clips and every bench's altered
  versions of them; clips of other parts, e.g. MMAct no-watch, WearGait-PD real dropouts, are never enrolled).
- All three datasets (WearGait-PD: per person inside each fold). With n_E = 50 the smallest p-value is 1/51, so
  alpha = 0.01 can never alarm under enrollment; reported as such.
- Limitation, stated in the paper: enrollment clips are drawn at random, not the first clips in time.

## Analysis M (matched false alarms; a labelled comparison, not a deployable rule)
Per unit, seed and system: the threshold is the 95th percentile of THAT system's scores on the test people's
clean clips (so every system has a 5% measured false-alarm rate). Detection of every bench and the adaptive
attacker's success are compared at this common rate. Uses the test clean clips to set the threshold, so it is an
analysis of the scores, not a guarantee.

## Implementation details fixed now (all of B.1)
- Systems: REV3 (main), confidence alone (1 - msp), TMC, ECML; each fitted frozen exactly as in the paper
  (cert_fault_score.Frozen, revision-1 weights; the score does not depend on the revision).
- Calibration "val" = the original B.1 rule (validation person's / people's clean clips, per seed).
- Benches: lie bench (s_swap, c_swap_same, h_all), xswap, adapt (random = c0; adaptive = each system's own pick, as
  scripts/iotj_adapt_score.py), faults, faults2, and the real missing-sensor benches (MMAct nowatch / nowatch2;
  WearGait-PD realdrop, imuoff, imuoff2). Rows of the validation part are never scored.
- alpha in {0.01, 0.02, 0.05, 0.10, 0.20}. Reported per unit and, for false alarms, per person.

## Predictions (before any result)
- C1 and C2: as in the plan, graded on REV3 with "val" calibration.
- E1. Enrollment: REV3's mean measured false-alarm rate is within 0.02 of alpha at alpha in {0.05, 0.10, 0.20} on
  every dataset.
- E2. Enrollment: at alpha = 0.05 no person's REV3 false-alarm rate exceeds 0.15, on every dataset.
- M1. At matched 5% false alarms, REV3 detects the stored lie (s_swap) more often than TMC and ECML on every dataset.
- M2. At matched 5% false alarms, the adaptive attacker's success against REV3 is lower than against TMC and ECML on
  at least 2 of 3 datasets.
