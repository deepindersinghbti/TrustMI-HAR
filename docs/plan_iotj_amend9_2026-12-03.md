# Plan amendment 9 (3 Dec 2026, 22:15): two more literature baselines, QMF and PDF (additions item 9)

Approved 3 Dec, 22:00 (defaults in section 2 accepted). Written before any result for these two methods. No stored result changes; every existing
model, bench and score stays as it is. QMF and PDF are added beside TMC and ECML and face exactly the same clips.

## 0. Why
- The IoTJ related-work table (plan, Schedule day 4) already names QMF and PDF. Naming them without numbers invites
  "why did you not compare with X?". Both are recent (ICML 2023, ICML 2024) and are the closest family to our problem:
  they down-weight a low-quality modality clip by clip ("dynamic fusion"), which is what a tampered sensor is.
- What it can and cannot do for the paper: it strengthens the comparison against reason 2 of the rejection (novelty)
  only if REV3 shows something they do not (an alarm with a false-alarm bound, naming the sensor). It does not answer
  reason 1. A result where they beat us is reported as it is (same rule as TMC on lie-clip accuracy).

## 1. The two methods (from the papers and the official code, read 3 Dec)
- **QMF**: Zhang et al., "Provable Dynamic Fusion for Low-Quality Multimodal Data", ICML 2023 (PMLR 202:41753-41769).
  Code github.com/QingyangZhang/QMF, commit fe6c4c6, MIT licence. Reference = the RGB-D scene-recognition variant
  (models/QMF.py, train_QMF_nyud2.py): two images trained from scratch, closest to our sensors.
  - Per sensor m: logits f_m; confidence c_m = logsumexp(f_m) / 10 (= -0.1 x energy).
  - Fused logits = sum_m c_m * f_m (c_m not detached, as in that variant).
  - Loss = sum_m CE(f_m) + CE(fused) + lambda * sum_m rank_loss(c_m), lambda = 0.1. rank_loss: margin ranking between
    each clip and the next clip in the batch, target and margin from each training clip's cumulative per-sensor loss
    (History), normalised to 0..1; History updated after the rank loss (that variant's order).
- **PDF**: Cao et al., "Predictive Dynamic Fusion", ICML 2024 (PMLR 235:5608-5628). Code github.com/Yinan-Xia/PDF,
  commit 8648674, Apache-2.0 licence.
  - Per sensor m: a confidence predictor (three linear layers + sigmoid, as in the code) on the sensor network's
    pooled feature (detached) predicts p_m = probability of the true class (Mono-Confidence).
  - Holo-Confidence (paper Eq. 5, any number of sensors): H_m = sum_{j != m} log p_j / sum_i log p_i.
  - Co-Belief CB_m = p_m + H_m. Training: weights softmax_m(CB_m), detached. Test: relative calibration first,
    k_m = min(1, DU_m (M-1) / sum_{i != m} DU_i) (paper Appendix A.5, Eqs. 26-27; DU = mean |softmax - 1/C|),
    weights softmax_m(CB_m * k_m).
  - Loss = sum_m CE(f_m) + CE(fused) + sum_m L1(p_hat_m, p_m). The paper text says MSE; the official code uses L1.
    We follow the code (as for TMC / ECML).
- **Three sensors.** Both official codes handle two modalities only; our three datasets each have three sensors. We use
  the papers' general formulas above. QMF's fusion and rank loss are per sensor and extend directly.
- **Sensor networks.** As for TMC / ECML: each sensor gets the same single-sensor network as our witnesses
  (FusionTransformer with one modality, d 128, 2 layers). PDF's feature = the input of that network's last layer
  (read with a forward hook; fusion.py is not edited).

## 2. Deviations, fixed now
- D1. QMF's History normalisation divides by (max - min), which is 0 before any loss is stored (the very first batch)
  and gives NaN. We set the normalised value to 0 in that case. The equivalence check confirms that the official loss
  there is NaN with a zero gradient and ours is 0 with the same zero gradient: only the logged loss differs.
  Equal to the official code whenever max > min.
- D2. bfloat16 autocast in training as for every other model; History, ranks, PDF's confidence predictor and weights
  computed in float32. PDF's log is taken of max(p, 1e-12) so that p = 0 cannot give NaN (equal for p >= 1e-12).
- PDF chooses the epoch with the uncalibrated weights and stores calibrated test-time answers, as the official
  train_pdf.py / test_pdf.py do (train.py switches model.calibrate off during training, on before storing).
- D3. Our training protocol (AdamW, lr 3e-4, wd 0.05, cosine, 60 epochs, patience 15, validation macro-F1).
  Fairness check exactly as done for TMC / ECML (run_evidential_paper_d1.sh): the papers' learning rate and weight
  decay, our epoch budget and early stopping, on UTD-MHAD, 8 folds x 3 seeds:
  qmf_p: lr 1e-4, wd 1e-5 (QMF RGB-D code); pdf_p: lr 1e-4, wd 0.01 (PDF paper, scene recognition). Optimiser
  stays AdamW, as in the TMC / ECML check.
  Choice rule (same as Phase E, fixed now): per method, the setting whose combined score separates lies from benign
  clips better on the validation people (mean validation AUROC) is the main one. If a paper setting wins on UTD-MHAD,
  it is also run on MMAct and WearGait-PD before scoring (one more night), and the other setting is kept in the CSV.

## 3. Code (new files; train.py gets new model names only)
- `src/trustmi/models/dynfusion.py`: DynamicLateFusion(mods, method in {qmf, pdf}). forward() returns log-softmax of
  the fused logits, so train.py's metrics and stored predictions work unchanged; loss(batch, y, epoch).
- `scripts/train.py`: model names qmf, pdf (UTD-MHAD), qmf_s3, pdf_s3 (MMAct), qmf_w, pdf_w (WearGait-PD), qmf_p,
  pdf_p. For QMF the training clips carry their index (needed by History). Every existing model's code path is
  unchanged (checked, section 5).
- `scripts/check_dynfusion_equivalence.py`: with ~/ext/QMF and ~/ext/PDF on the commits above, on random tensors:
  QMF fusion, energy confidence, History and rank loss equal the official functions (two sensors, batches after the
  first); PDF train and test weights and fused logits equal the official forward (two sensors); with three sensors,
  Holo-Confidence and k_m equal a hand computation of Eqs. 5, 26, 27. Tolerance 1e-6.
- `scripts/check_unchanged_amend9.sh`: check 3 (section 5).
- `scripts/run_iotj_queue_d.sh`: training queue (section 4). Same style as the other queues: refuses to start with
  uncommitted changes, skips finished runs, logs to logs/iotj_queue_d.log, failures to runs/failures.txt.
- Tomorrow, after training: `scripts/cert_dynfusion.py` (like cert_evidential.py: same folds, parts, seeds and
  conditions, imports the same bench builders) and `scripts/iotj_dynfusion_score.py` (section 6).

## 4. Runs
| Queue D part | Models | Dataset | Runs | Expected GPU time (from TMC / ECML) |
|---|---|---|---|---|
| D1 | qmf, pdf, qmf_p, pdf_p | UTD-MHAD (d1v2), 8 folds x 3 seeds | 96 | about 0.5 h |
| D2 | qmf_s3, pdf_s3 | MMAct (d2v), 20 folds x 3 seeds | 120 | about 4 h |
| D3 | qmf_w, pdf_w | WearGait-PD (d3), 10 folds x 3 seeds | 60 | about 5 h |
Total about 9-10 h: one night. Order D1, D3, D2. A smoke run first (fold 0, seed 0, all six models, timed).

## 5. Checks (stop on failure)
1. Equivalence script passes (section 3).
2. `train.py --smoke` (overfit 8 clips, 300 steps) for qmf, pdf, qmf_s3, pdf_s3, qmf_w, pdf_w: loss falls and the fused
   answer is right on at least 7 of 8 clips.
3. Existing models untouched (scripts/check_unchanged_amend9.sh): b4 and tmc on UTD-MHAD fold 0 seed 0 trained in two
   temporary clones, one at the commit before this code and one at the commit with it; val and test predictions
   (answers, confidences, logits) bit-identical.
4. Every run's config.json has git_dirty = false.
5. Clean accuracy sanity: QMF and PDF test accuracy on fold 0 is not below the worst single-sensor witness of that
   fold (otherwise something is wrong with the fusion, not a result).

## 6. Scoring (tomorrow; stored outputs only, no retraining)
Same rules as TMC / ECML (cert_evidential_score.py), so the four baselines sit in one table:
- Per-clip signals, all label-free: fused answer and msp; fusion weight per sensor (QMF: c_m / sum c; PDF: final
  softmax weight); each sensor's own answer, confidence and support for the fused answer; conflict = mean pairwise
  0.5 x L1 distance between the sensors' softmax outputs; drop answer per sensor = their own fusion without it
  (QMF: sum over the other sensors; PDF: Holo, k and softmax recomputed over the other sensors).
- Combined lie score fitted on validation, as for TMC: features 1 - msp, conflict, weight spread (max - min weight).
- Naming: best of three rules chosen on validation (lowest weight / lowest own confidence / least support), as TMC.
- Benches: clean; journal lie bench (s_swap = same-person replay, different activity; c_swap_same = same activity);
  cross-person (xswap); adaptive attacker against their own score (adapt); everyday faults (faults, faults2).
- Reported next to REV3, TMC, ECML: clean accuracy; lie AUROC; catch rate at matched 5% false alarms (B.1-M1 style);
  naming accuracy; lie-clip accuracy after use / drop; adaptive-attacker AUROC and answer-change rate; cost per clip
  (parameters, one-thread ms; iotj_cost.py imported).

## 7. Predictions (written before any result)
- Q1. Clean test accuracy of QMF and PDF is within 3 points of B4 on every dataset.
- Q2. REV3's lie AUROC (s_swap) is higher than both QMF's and PDF's combined score on every dataset; same on xswap.
- Q3. At matched 5% false alarms REV3 catches more s_swap lies than QMF and PDF on every dataset.
- Q4. REV3 names the tampered sensor more often than QMF and PDF on every dataset.
- Q5. On lie clips, QMF and PDF keep the correct answer more often than B4 alone on every dataset (they down-weight
  the odd sensor). No prediction about REV3's use / drop against them.
- No direction is predicted for the adaptive attacker (B.1-M2 failed for TMC); the result is reported either way.
A prediction that fails is reported as failed.

## 8. Freeze
The freeze (manifest, tag iotj-results-frozen, reproducibility re-run) waits until this amendment is scored.
