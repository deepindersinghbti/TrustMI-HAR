# Plan amendment 10 (4 Dec 2026, 09:45): the certificate on top of QMF and PDF ("REV3 on QMF / PDF")

Written after amendment 9's results and BEFORE any code or result of this analysis.

## Why
Amendment 9 showed a division of labour: QMF and PDF alone keep the right answer on tampered clips far more often than
B4 alone (QMF 74.0 / 75.8 / 90.0% vs B4 60.8 / 54.2 / 65.9% on UTD-MHAD / MMAct / WearGait-PD), while REV3 detects
and names the tampering much better. The paper already reports the certificate on top of TMC (witnesses judge TMC's
answers, drop = TMC without the named sensor; journal on-TMC files and amendment 2). This amendment tests the same
combination with the two newest dynamic-fusion models, to see whether it keeps QMF's robustness AND REV3's detection.
The choice to run it was made after seeing amendment 9 (stated as such in the paper); the analysis itself, its
measures and its predictions are fixed here before any of its results.

## What (exactly as for TMC; no new inputs, no training)
- Judged models: qmf / qmf_s3 / qmf_w (primary) and pdf / pdf_s3 / pdf_w (secondary, same measures, no predictions),
  the stored amendment-9 runs (our protocol; the version choice of amendment 9).
- Witness outputs against their answers: cert_experts.py with --main <qmf>, on the lie bench (val + test) and the
  adaptive bench (test), through a new wrapper (scripts/cert_experts_dyn.py) that only teaches cert_experts.py to
  load a QMF / PDF checkpoint (cert_dynfusion.load_dyn); cert_experts.py itself is not edited. The cross-person
  bench is not run, as for TMC (cert_experts.py refuses --main with xswap).
- MI signals (s4) do not depend on the judged model and are reused from the stored files, as for TMC.
- "REV3 on QMF": REV3's four signals with QMF as the judged model; fitted on each fold's validation person (lie bench),
  applied to its test person; naming as REV3 (odd one out or lowest MI share, chosen on validation); drop = QMF's own
  fusion without the named sensor (drop_pred columns of the amendment-9 dynfusion files); use / drop / abstain
  revisions 1 and 2 (cert_evidential_score.per_subject, as every journal number).
- Adaptive attacker against "REV3 on QMF" itself (white box), as amendment 2: per clip and sensor, the candidate with
  the lowest REV3-on-QMF score among those that change QMF's answer, else the lowest score.
- Alarm: the three calibrations of B.1 (val, enroll, matched), alpha 0.05.
- Compared with (stored, not recomputed): QMF / PDF alone (iotj_dynfusion_*), REV3 on B4 and TMC alone
  (mi_<ds>_per_subject.csv, iotj_conformal_rates.csv), REV3 on TMC (mi_<ds>_on_<tmc>_per_subject.csv,
  iotj_on_tmc_rates.csv).
- Cost per clip (one thread), from stored timings only: QMF (iotj_cost_dynfusion.csv) + the certificate's additions
  (iotj_cost.csv, "TOTAL certificate additions").

## Checks (stop on failure)
1. The scorer's functions reproduce the stored REV3-on-TMC numbers (lie AUROC, naming, lie-clip accuracy, revision 1)
   to 1e-9, run through the same code path as REV3 on QMF.
2. The experts files' main answers equal the dynfusion files' QMF / PDF answers on >= 99.9% of rows (lie and adaptive
   benches), as cert_mi_score.py requires for TMC; every clean run reproduces its stored predictions.
3. The adaptive bench's clean rows equal the lie bench's clean test rows; every candidate-0 row equals the stored
   s_swap row of the same clip and sensor.

## Predictions (QMF; verdict on the mean over units; before any result)
- O1. Lie AUROC: REV3 on QMF > QMF alone, every dataset.
- O2. Naming: REV3 on QMF names the tampered sensor more often than QMF alone, every dataset.
- O3. Lie-clip accuracy after use / drop (revision 1): REV3 on QMF > QMF alone, every dataset.
- O4. Clean-clip accuracy after use / drop (revision 1): REV3 on QMF > REV3 on B4, every dataset.
- O5. At matched 5% false alarms, adaptive success against REV3 on QMF < against REV3 on B4 on at least 2 of 3
  datasets (amendment 2's N3, which held for TMC).
- O6. At matched 5% false alarms, adaptive success against REV3 on QMF < against QMF alone, every dataset
  (amendment 2's N1, which failed for TMC; kept for comparability).
A prediction that fails is reported as failed.
Clarification (written with the code, before any result): "QMF alone" in O1-O3 is the amendment-9 row, i.e.
QMF with its own score, naming and drop (revision 1); QMF's plain answers on lie clips (no drop) are printed too.
Adaptive success for QMF alone is its own attacker's success against its own score (amendment 9).

## Code and runs
- scripts/cert_experts_dyn.py (wrapper), scripts/iotj_on_dynfusion_score.py (scorer), scripts/run_iotj_queue_f.sh.
- Runs: 3 datasets x 2 models x 2 benches of cert_experts (about 20-30 min GPU in total), then the scorer.
- Freeze after this amendment is scored.
