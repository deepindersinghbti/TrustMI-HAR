# Plan amendment 2 (3 Dec 2026, afternoon): REV3 judging TMC's answers against the adaptive attacker

Amends docs/plan_iotj_2026-12-03.md (Part A.4). Written after the B.1 results and BEFORE any result of this analysis.

## Why
B.1 (prediction M2 failed): at matched 5% false alarms the adaptive attacker succeeded more often against REV3
(40.4% UTD-MHAD, 36.1% MMAct) than against TMC alone (21.3%, 29.1%), although REV3 raised more alarms on the
attacker's picks. REV3's own fused model is easier to push to a wrong answer than TMC's fusion. The paper already
reports the certificate on top of TMC (witnesses judge TMC's answers; drop = TMC without the named sensor;
mi_<ds>_on_<tmc>_per_subject.csv). This analysis tests that combination against the adaptive attacker.

## What
- Main model TMC per dataset: tmc (UTD-MHAD), tmc_s3 (MMAct), tmc_w (WearGait-PD); ECML is not run.
- cert_experts.py --main <tmc> --conditions adapt, on the stored adaptive candidates (no new inputs). The only code
  change: 'adapt' leaves the list of condition sets that refuse --main (it was added there on 3 Dec only by copying
  the list; the adapt path is the lie-bench path). MI and evidential outputs of the adapt bench are reused.
- "REV3 on TMC": REV3's four signals with TMC as the judged model, fitted frozen on the validation lie bench of
  the on-TMC run (exactly the stored on-TMC numbers; checked to 1e-9), naming as REV3, drop = TMC without the named
  sensor (ev_drop).
- Its own white-box adaptive attacker: per clip and sensor, the candidate with the lowest REV3-on-TMC score among
  those that change TMC's answer (else the lowest score), as scripts/iotj_adapt_score.py.
- Alarm: the three calibrations of B.1 (val, enroll, matched), alpha grid as B.1. Also accuracy on the attacker's
  picks: TMC alone vs after REV3-on-TMC's use / drop (revision 1).

## Predictions (before any result)
- N1. At matched 5% false alarms, adaptive success against REV3-on-TMC is lower than against TMC alone on every
  dataset.
- N2. Under enrollment at alpha = 0.05, REV3-on-TMC catches more same-person lies (s_swap) than TMC alone on every
  dataset.
- N3. At matched 5% false alarms, adaptive success against REV3-on-TMC is lower than against REV3 (on its own fused
  model) on at least 2 of 3 datasets.
