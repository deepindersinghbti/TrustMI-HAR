# Methodology notes for the journal paper (running log)

Written as we go, in a form that can be moved into the paper's methodology section. Every parameter here is the
one in the code; the file that defines it is named in brackets. Results are NOT recorded here (see the dated
progress notes); only what was done and how.

---

## A. Real sensor faults (frozen transfer test) — 11 Nov 2026
Plan: `docs/plan_faults_2026-11-11.md` (approved before any result). Code: `src/trustmi/faults.py`,
`scripts/extract_video_faults.py`, `scripts/cert_fault_score.py`.

- **Purpose.** Test whether a certificate fitted only on cross-sensor lies transfers, unchanged, to ordinary
  sensor faults it never saw.
- **Faults, three strengths each.**
  - *Drift:* an offset growing linearly from zero at the first valid sample to its maximum at the last, in a
    random 3-D direction, added to one sensor: accelerometer 0.05 / 0.2 / 0.5 g, gyroscope 1 / 5 / 20 deg/s,
    pitch and roll 2 / 10 / 30 deg; physical channels clipped to the training range of the channel.
  - *Gap:* one stretch covering 10 / 25 / 50% of the clip's valid samples, at a random position, in which the
    sensor holds the value just before the stretch (just after it, if the stretch starts the clip); for video,
    3 / 8 / 16 of the 32 decoded frames are frozen before feature extraction.
  - *Timing error:* one sensor shifted by 0.2 / 0.5 / 1.0 s, randomly earlier or later, the uncovered edge
    holding the first or last value (MMAct only); for video, the same shift in frames.
  - Video faults are applied to the decoded frames and passed through the same frozen video network
    (R(2+1)D-18) as the clean videos; one random draw per clip, shared by all camera views.
  - All draws are deterministic, keyed on (seed, fault, strength, clip).
- **Frozen protocol.** Every threshold, naming rule and decision rule is fitted on the validation person with
  the lie bench only and applied unchanged to the fault clips of the test person. One extra system, labelled
  "known faults", is fitted with fault clips among the positives, to show the cost of never seeing faults.
- **Measures.** Harm (accuracy drop, answers changed), detection AUROC (all fault clips; harmful fault clips),
  naming accuracy, and accuracy after the use / drop decision (revision 1; revision 2 as post hoc, labelled).
- **Checks.** Clean rows identical between lie and fault benches; frozen fits reproduce the stored lie results
  exactly; recomputed clean video features match the stored ones (largest difference 0.05 of a feature's spread).

## B. Real missing sensor: MMAct clips without a watch — 11 Nov 2026
Plan: `docs/plan_nowatch_2026-11-11.md` (revised once after review, before any code; implementation notes
added before any result). Code: `MMActNoWatch` in `src/trustmi/data/mmact.py`, `scripts/cert_nowatch_score.py`.

- 247 MMAct clips from whole sessions in which the watch was never recorded (6 people); excluded from all
  training since September and used only here, as an extra test set for the fold of their test person.
- **Conditions.** Known missing (the phone + video backup answers); silent (the watch input set to its
  training mean, i.e. the `r_fill` rule, and the frozen certificate decides); flagged absent (the watch masked
  inside the fused model).
- **Reference clips.** The same person's normal clips of the same scene and actions; one person with no
  same-scene normal clip uses other scenes and is reported separately.
- **Main result named in advance:** accuracy of the main certificate's use / drop decision on the silent clips,
  revision 1, against doing nothing and against the known-missing backup.
- **Reporting.** Per person, pooled over clips, and the plain mean over the four people with at least 28 clips;
  AUROC never pooled across people (different fits); people with fewer than 28 clips as counts.

## C. Third dataset: WearGait-PD — from 11 Nov 2026
Audit: `docs/data_audit_weargait.md` (`scripts/audit_weargait.py`). Plan: `docs/plan_weargait_2026-11-11.md`
(approved before any model was trained on it).

### C.1 Data
- 185 people (100 with Parkinson's disease, 85 controls), 8 laboratory tasks each, 1,473 recordings at 100 Hz
  with 13 synchronised body-worn IMUs.
- Labels: the per-sample `GeneralEvent` annotation of the dataset.

### C.2 Clips (`scripts/build_weargait.py`)
- **Classes (6):** Walk, Standing, TandemWalk, Turn, Sitting, TurnToSit. The six balance stances (eyes
  open / closed, feet together / apart / one foot in front) are merged into Standing, as they differ in protocol,
  not in activity. SitToStand (too few segments of at least 2 s) and unlabeled samples are dropped.
- **Sensors:** the 13 IMUs are grouped into three sensors: arms (left and right wrist, 12 channels), trunk
  (forehead, chest at the xiphoid, lower back, 18 channels), legs (left and right thigh, shank, ankle and foot,
  48 channels). Channels: accelerometer and gyroscope (3 axes each) of every IMU; magnetometer and derived
  channels are not used.
- **Resampling:** a 31-tap Hamming-windowed sinc low-pass filter (cut-off 20 Hz, zero phase), then every second
  sample, giving 50 Hz. Missing samples are bridged by linear interpolation for the filter only and are set back
  to missing afterwards.
- **Clips:** 2 s (100 samples at 50 Hz), step 1 s, lying entirely within one labelled segment; at most 8 clips
  per segment, taken from the segment start, so that long balance and tandem-walking segments do not dominate.
- **Clean vs real-dropout clips:** a clip is clean if no sample of any channel is missing within the clip
  widened by the filter's reach (15 samples at 100 Hz on each side); otherwise it is a real-dropout clip, and the
  sensors with missing samples are recorded. An IMU absent from a whole recording counts as missing.

### C.3 Folds (`scripts/make_splits_weargait.py`, `splits/weargait_v1.json`)
- 10 person-wise folds fixed once with seed 0: the Parkinson's and control people are shuffled separately and
  split into 10 groups each, so every fold holds 10 Parkinson's people and 8 or 9 controls.
- Fold k: test = fold k, validation = fold k+1 (cyclic), training = the remaining 8 folds. Every person is
  tested exactly once. Seeds 0, 1, 2.
- Only clean clips are used for training, validation and testing. Real-dropout clips never enter training or any
  fitting; they form an extra test set for the test people of each fold.

- Built: 36,318 clips (32,735 clean, 3,583 real-dropout). Clean class shares: Standing 38.8%, Walk 37.9%,
  TandemWalk 7.8%, Turn 7.6%, Sitting 5.9%, TurnToSit 2.2%. Four people (2 with Parkinson's disease, 2
  controls) have no clean clip and appear only in the real-dropout test set.

### C.4 Loader (`src/trustmi/data/weargait.py`)
- Per-channel normalisation with mean and standard deviation from the training people's clean clips only.
- In real-dropout clips, missing samples are set to the training mean (zero after normalisation): the same
  `r_fill` rule as for the simulated removals and the MMAct no-watch clips.

### C.5 Verification so far
- Build script: 5 tests on synthetic recordings with known answers (clip boundaries, cap, label merging, filter
  pass-band and stop-band, missing-sample propagation, absent IMUs, determinism); three deliberately planted
  bugs were each caught.
- Folds and loader: tests on the built data (person-wise folds, balance, no clip lost or duplicated, train-only
  statistics, finite inputs, missing samples equal to the training mean).

### C.6 Models (`scripts/train.py`, `scripts/train_mi.py`, `src/trustmi/models/fusion.py`)
- Every model of the other datasets is trained with the same architecture and settings (AdamW, learning rate
  3e-4, weight decay 0.05, cosine schedule, batch 32, at most 60 epochs, early stopping on validation macro-F1
  with patience 15, bf16, gradient clipping at 1.0); only the input sizes differ. Each sensor group uses the
  same convolutional IMU encoder as the MMAct devices (stride 4: 100 samples -> 25 tokens).
- Models: three single-sensor witnesses; the fused model over the three groups (main); three backups (fused
  without one group); TMC and ECML over the three groups; the fused model trained with 50% sensor dropout; a
  shuffled-label control of the fused model (seed 0). Three seeds per fold.
- MI matchers as for MMAct (InfoNCE over every sensor pair, 16 wrong partners from the same person,
  1,000 anchors per epoch). Wrong partners and swap donors never come from the same labelled segment as the
  anchor, since clips of one segment overlap in time.
- Backups for the drop action chosen by the existing rule (validation accuracy, 1-point margin in favour of the
  single-sensor model).
- Determinism: training is deterministic (fixed seeds, deterministic GPU algorithms). Verified on 16 runs that
  were retrained from the committed code: weights, training curves, predictions and scores were byte-for-byte
  identical to the first training (`scripts/compare_reruns.py`).

### C.7 Test benches (`scripts/run_journal_queue_i.sh`)
- **Unit of analysis:** the fold (about 18 test people). The certificate is fitted on the fold's validation
  people and applied to its test people; results are averaged over the 10 folds, with 95% intervals over folds.
- **Lies** as for the other datasets: each sensor group replaced by the same person's recording of a different
  activity (lie) or of the same activity (control), and a harmless level-2 change. Donor clips never come from
  the same labelled segment as the target clip (clips of one segment overlap in time).
- **Harmless changes on a group:** every IMU gets its own random mounting rotation (the IMUs are mounted
  separately); gain and jitter per channel; the physical range of each channel is that of the training people.
- **Faults:** drift, gap and timing error, three strengths each, as for MMAct, applied to all IMUs of one group;
  under drift every IMU of the group drifts in its own random direction.
- **Real dropouts:** clips in which one or more groups really lost samples (missing samples set to the training
  mean), scored frozen against the fold's clean clips; the main result is the use / drop accuracy of the main
  certificate on clips with exactly one group missing, against doing nothing and against the backup for that
  group. Clips with two or three groups missing are reported separately.

### C.8 Scoring (`scripts/cert_mi_score.py`, `cert_fault_score.py`, `cert_realdrop_score.py`, `cert_dropout_score.py`)
- Same scorers as for the other datasets, with the fold as unit (C.7). Each scorer first checks that the clean
  rows are identical across benches and that the frozen fits reproduce the stored lie results exactly; all
  checks passed (largest difference 0 or 1.1e-16).
- Real-dropout scorer: the main result is pooled over clips and seeds and also given per fold; fold-level paired
  differences use the folds as the unit. The AUROC for telling dropout clips from clean ones is averaged over
  the folds with at least 20 single-group dropout clips (9 of 10; fold 7 has 12).
- A display error in the real-dropout scorer (attribute access `.clip` on a data frame returned pandas' `clip`
  method instead of the column) was fixed to `['clip']` after the first run; it affected only clip counts in the
  printout, and no scored number.

### C.9 Post hoc description of the real dropouts (after the main result; descriptive only)
- For each single-group real-dropout clip, the number of IMUs of the missing group that are absent from the
  recording or have any missing sample in it (from `data/processed/weargait_files.parquet`, per-recording,
  per-IMU missing fraction), and the share of the clip's samples in which any IMU of the group is missing
  (`miss_<group>` in the clip table). Accuracy of doing nothing and of REV3's use / drop decision is reported by
  this count. No threshold, rule or model was fitted or changed; this is reported as post hoc.

## D. Planned test: IMUs switched off one by one (WearGait-PD) — 12 Nov 2026
Plan: `docs/plan_followup_2026-11-12.md`, Part A (committed with five written predictions before any code or
result). Code: `build_imuoff_conditions` in `scripts/cert_conditions.py` (`--conditions imuoff`),
`scripts/run_journal_queue_j.sh`, `scripts/cert_imuoff_score.py`; tests `tests/test_imuoff.py`.

- **Purpose.** Test, on every test person, the post hoc observation (C.9) that the use / drop decision helps when
  most of a group is missing and costs a little when only a small part is.
- **Bench.** The clean test clips of every fold. For group g with n IMUs (arms 2, trunk 3, legs 8) and k = 1..n,
  all 6 channels of k IMUs are set to the training mean (0 after normalisation) for the whole clip. The IMUs go off
  in a random order per clip and group (NumPy generator keyed on (0, group index, clip id); the same for every seed
  and model), and condition k switches off the first k, so the conditions are nested. k = n is identical to the
  whole-group removal `r_fill` (verified on the stored outputs: largest difference 0).
- **Models and systems.** As for the real dropouts (C.7): witnesses, main model, backups, own MI matcher, TMC,
  ECML, 50% dropout model, and the main model with the group flagged absent. All certificates frozen: fitted on the
  validation people's lie bench only, applied unchanged.
- **Main result (named in advance).** Legs: accuracy of REV3's use / drop decision (revision 1) minus doing
  nothing, per fold (clips and seeds pooled), at each k; mean over 10 folds with a 95% t-interval.
- **Predictions (fixed in advance).** P1: k = 1 and 2 in [-2, 0] points. P2: k = 7 above 0 with the interval
  above 0. P3: least-squares slope over k = 1..8 positive in >= 9 of 10 folds and its interval above 0. P4: the
  crossover (smallest k with the mean difference >= 0 there and at every larger k) between 3 and 6. P5: arms and
  trunk within +/- 1.5 points at every k.
- **Checks.** Clean rows identical to the lie bench; frozen fits reproduce the stored lie numbers; k = n equals
  `r_fill` on all model outputs; the bench's unit tests (exactly k IMUs off, rest byte-identical, nested,
  deterministic, uniform) with four planted bugs caught; existing benches re-run for fold 0 seed 0 and identical.

## E. Post hoc rules (labelled extra rows) — 12 Nov 2026
Plan: `docs/plan_followup_2026-11-12.md`, Part B. Code: `scripts/cert_posthoc_score.py`. Designed after seeing
results; reported next to REV3 revision 1, never instead of it.

- **Rule (a), confidence as a second alarm.** Alarm = max(P(D), P(1 - msp)), where P is the mid-rank percentile
  (ties count half) among the fold's validation clean clips and D is REV3's score. Used for detection and for
  "answer the safest 80%"; the use / drop decision is revision 1's.
- **Rule (b), drop only when sure which sensor.** Naming margin: for "odd one out", the largest witness divergence
  minus the second largest; for "lowest MI share", the second lowest share minus the lowest. Drop when D >= t and
  margin >= tau, else keep the main model's answer; t is revision 1's threshold. tau is chosen on the validation
  lie bench from {0} and the 5%, 10%, ..., 95% quantiles of the margin among validation clips with D >= t, for the
  highest validation accuracy; ties go to the smallest tau.
- **Applied to** REV3 on the main model; benches: lies and faults (all three datasets), MMAct no-watch clips,
  WearGait-PD real dropouts and IMU-off. Variants: REV3, + (a), + (b), + (a) + (b); confidence alone as reference.
- **Check.** The REV3 variant reproduces each bench's stored revision-1 numbers exactly (largest difference
  1.1e-16 over 9 benches).


## F. Frozen results, tables by script, reproducibility check — 13-14 Nov 2026
Plan: `docs/plan_followup_2026-11-12.md`, Part C.
- **Fingerprint** (`scripts/freeze_manifest.py`): SHA-256 of every file matching `results/raw/*.parquet`,
  `results/certificate/*.parquet|*.csv|*.txt`, `logs/*.log`, `configs/*.json`, `splits/*.json`, written to
  `results/FROZEN_MANIFEST.sha256`. Check mode reports changed, missing and new files. A later freeze may add files
  but never change or remove an existing checksum (checked by counting removed lines in the manifest's git diff).
- **Tags:** `journal-results-frozen` (13 Nov), `-v2` (13 Nov, adds the v1 signs on WearGait-PD), `-v3` (14 Nov, adds
  the three additions of section G). Earlier tags are never moved.
- **Tables and figures** (`scripts/make_journal_tables.py`): built only from stored result files. Every printed
  number that also appears in a scorer log is compared with it (tolerance = the log's rounding); model accuracies
  are compared with the training logs. Macro-F1 averages over the classes present in the true labels
  (`np.unique(y)`), as in the training code. Disagreements are listed in `paper/journal/checks.txt`.
- **Reproducibility check** (`scripts/check_reproducible.sh`): fresh `git clone` into a throwaway folder; stops if
  any file other than docs, paper and the freeze tools differs from the tag; links the environment, `runs/`,
  `results/raw/` and the untracked files of `data/` one by one (not `data/norm_stats`, which the loaders rewrite);
  copies the stored model outputs and checks them against the fingerprint; deletes every scorer output; re-runs every
  scorer in dependency order and the table script; compares each re-made table with the frozen one
  (`scripts/compare_outputs.py`: byte-identical, or same shape and text with every number within 1e-12). Scorer logs
  are compared line by line and differences reported as notes only.

## G. Three additions — 14 Nov 2026
Plan: `docs/plan_additions_2026-11-14.md` (decisions D1, D2 and the stuck-onset wording correction recorded there).
Frozen systems throughout (fitted on validation lies only); revision 1 main, revision 2 labelled post hoc. Each is a
separate bench with its own files; the existing benches are untouched (`scripts/check_unchanged_additions.sh`).

### G.1 Raw-zero dead watch, MMAct (`--conditions nowatch2`; `scripts/cert_nowatch_score.py --bench nowatch2`)
- `nw_zero:watch`: the 247 real no-watch clips (6 people, the six folds that have them, 3 seeds) with raw value 0 on
  every watch channel, then the fold's training normalisation. `r_zero:watch`: the same reference clips as the
  no-watch bench with the recorded watch replaced the same way. `clean`, `nw_fill:watch`, `r_fill:watch` re-run and
  required to equal the stored no-watch bench exactly.
- Systems as in section B; known-missing reference = backup `b4s_nowatch`. Reporting: pooled, per person, mean of
  the four people with 28 or more clips; no interval across people.

### G.2 Partial IMU-off, WearGait-PD (`--conditions imuoff2`; `scripts/cert_imuoff2_score.py`)
- `io_part:<group>:k<k>:p<p>`: the first k IMUs of the clip's IMU order (the order of section D) set to the training
  mean for one contiguous stretch covering p = 25, 50 or 75% of the clip's valid samples. One start per
  (group, clip, p), drawn inside the clip from a generator keyed on (seed constant, group, p, clip), so the stretch is
  the same for every k, seed and model. k: arms 1-2, trunk 1-3, legs 1-8 (39 conditions + clean). p = 100% is the
  stored section-D bench.
- Unit = fold (10 folds); main result: legs, REV3 use / drop minus doing nothing, per k and p.

### G.3 Stuck sensor and saturation, all datasets (`--conditions faults2`; `src/trustmi/faults2.py`;
`scripts/cert_fault_score.py --bench faults2`)
- Same rules as section A: only valid samples change, padding stays 0, valid length unchanged.
- `f_stuck`, levels 1-3: the last 25 / 50 / 100% of the valid samples repeat the value at the onset (onset at
  75 / 50 / 0%; deterministic). Skeleton: tracking freeze. Video: the frame at the onset repeated to the end.
- `f_sat`, levels 1-3: per axis, in physical units, accelerometer clipped at +/-8 / 4 / 2 g and gyroscope at
  +/-1000 / 500 / 250 deg/s. Not applied to orientation angles or the skeleton. Video: pixel values x1.5 / 2 / 3,
  clipped to the valid range, before feature extraction (`scripts/extract_video_faults2.py`).
- The new faults form their own pooled group ("new faults"); the existing "all faults" group is unchanged.
  Measures as in section A.
- Share of readings actually clipped, per dataset, sensor, level and fold (test part):
  `scripts/faults2_clip_share.py` -> `results/certificate/faults2_clip_share.csv`.

---

## H. Dynamic-fusion baselines QMF and PDF (IoTJ amendment 9) — 3-4 Dec 2026
Plan: `docs/plan_iotj_amend9_2026-12-03.md` (written and committed before any code or result). Code:
`src/trustmi/models/dynfusion.py`, `scripts/train.py` (model names only), `scripts/cert_dynfusion.py`,
`scripts/iotj_dynfusion_score.py`, `scripts/iotj_cost_dynfusion.py`; queues `scripts/run_iotj_queue_d.sh`
(training) and `scripts/run_iotj_queue_e.sh` (scoring).

### H.1 Methods re-implemented
- **QMF** (Zhang et al., ICML 2023; official code github.com/QingyangZhang/QMF at commit fe6c4c6, MIT licence;
  reference = its RGB-D scene-recognition variant). Per sensor m, confidence c_m = 0.1 x logsumexp of its logits
  (minus 0.1 x energy); fused logits = sum_m c_m f_m (c_m not detached). Loss = sum_m CE(f_m) + CE(fused)
  + 0.1 x sum_m rank loss; the rank loss is a margin ranking between each clip and the next clip in the batch, with
  target and margin from each training clip's cumulative per-sensor loss normalised to 0..1, updated after the rank
  loss.
- **PDF** (Cao et al., ICML 2024; official code github.com/Yinan-Xia/PDF at commit 8648674, Apache-2.0 licence). Per
  sensor, a confidence predictor (three linear layers and a sigmoid, on the sensor network's pooled feature,
  detached in training) predicts the probability of the true class p_m (Mono-Confidence). Holo-Confidence
  H_m = sum_{j != m} log p_j / sum_i log p_i (paper Eq. 5); Co-Belief = p_m + H_m. Training: fusion weights
  softmax(Co-Belief), detached, no calibration. Test: Co-Belief x k_m with
  k_m = min(1, DU_m (M-1) / sum_{i != m} DU_i), DU = mean |softmax - 1/C| (paper Appendix A.5, Eqs. 26-27).
  Loss = sum_m CE(f_m) + CE(fused) + sum_m L1(predicted p_m, actual p_m) (the official code's L1; the paper's text
  says squared error). The epoch is chosen with the uncalibrated weights and the stored answers use the calibrated
  test-time weights, as in the official train_pdf.py / test_pdf.py.
- **Three sensors.** Both official codes handle two modalities; the papers' general formulas are used for three.
- **Sensor networks.** As for TMC / ECML: each sensor gets the same single-sensor network as the witnesses
  (FusionTransformer with one modality, d 128, 2 layers). PDF's feature = the input of that network's last layer.
- **Deviations.** D1: QMF's 0..1 normalisation divides by zero on the first batch (official code: NaN loss with a
  zero gradient); here the normalised value is 0 there (same gradient, finite logged loss). D2: training in bf16
  autocast like every model; History, ranks, PDF's confidence predictor and weights in float32; PDF's log of
  max(p, 1e-12).
- **Equivalence with the official code** (`scripts/check_dynfusion_equivalence.py`): the official functions and
  classes are taken from their source files and run unchanged on random inputs; QMF fusion, confidences, rank loss,
  gradient and History, and PDF train / test fusion and weights equal ours to 1e-15; with three sensors, Holo-
  Confidence and k_m equal a direct evaluation of the paper's equations.

### H.2 Training (`scripts/run_iotj_queue_d.sh`)
- Our protocol for every model (AdamW, lr 3e-4, weight decay 0.05, cosine schedule, 60 epochs, patience 15, epoch
  chosen on validation macro-F1); same person-wise folds and seeds 0-2 as every other model: UTD-MHAD 8 folds,
  MMAct 20, WearGait-PD 10 (276 runs).
- Fairness check, as for TMC / ECML: the papers' learning rate and weight decay (QMF lr 1e-4, wd 1e-5; PDF lr 1e-4,
  wd 0.01), our epoch budget and early stopping, on UTD-MHAD (8 folds x 3 seeds). Choice rule fixed in advance: per
  method, the setting whose combined lie score separates lies from benign clips better on the validation people.
- Checks: the existing models are unchanged by the new code (B4 and TMC retrained with the code before and after the
  change: bit-identical predictions; `scripts/check_unchanged_amend9.sh`); every new model overfits 8 clips; every
  fused model beats the weakest single-sensor witness on fold 0.

### H.3 Scoring (`scripts/cert_dynfusion.py`, `scripts/iotj_dynfusion_score.py`)
- Same clips, conditions, folds, parts and seeds as TMC / ECML (benches built by `cert_conditions.conditions_for`):
  lie bench, cross-person swaps, adaptive attacker's candidates, faults, faults2. Clean outputs reproduce each run's
  stored predictions before use.
- Per-clip signals, all label-free: fused answer and confidence; each sensor's fusion weight (QMF c_m / sum c; PDF
  the final softmax weight), own answer, confidence and probability for the fused answer; conflict = mean pairwise
  0.5 x L1 distance between the sensors' softmax outputs; weight spread = largest minus smallest weight; the answer
  of the method's own fusion with each sensor left out.
- Rules exactly as TMC / ECML (`cert_evidential_score.per_subject`): combined lie score (logistic on 1 - confidence,
  conflict, weight spread) fitted on each fold's validation person and applied to its test person; naming = best of
  lowest weight / lowest own confidence / least support, chosen on validation; use / drop / abstain revisions 1 and
  2 with drop = the method's own fusion without the named sensor. Benches: frozen revision-1 score; cross-person
  AUROC paired with the same clips' clean versions; adaptive attacker against each method's own score; conformal
  alarm calibrated on the validation person (alpha 0.05) and at matched 5% false alarms.
- REV3, TMC and ECML numbers are read from the stored scorer outputs, never recomputed; the pipeline is checked by
  recomputing TMC with the same functions (equal to the stored numbers).

### H.4 Deployment cost (`scripts/iotj_cost_dynfusion.py`)
- As Part C (`scripts/iotj_cost.py`, amendment 8): fold-0 seed-0 checkpoints, CPU, float32, batch 1, one thread and
  all threads, 50 warm-up + 1,000 timed calls in a fresh process per model, peak-memory growth. TMC re-timed in the
  same run as an anchor against the stored Part C timing.

### H.5 The certificate on top of QMF and PDF (amendment 10; `scripts/cert_experts_dyn.py`, `scripts/iotj_on_dynfusion_score.py`)
- Plan: `docs/plan_iotj_amend10_2026-12-04.md` (committed before any code or result).
- The witnesses judge QMF's / PDF's answers: `cert_experts.py --main` run through a wrapper that only lets it load a
  QMF / PDF checkpoint; lie bench (validation and test parts) and adaptive bench; clean outputs reproduce the stored runs.
- MI signals do not depend on the judged model and are reused. REV3's four signals, fitted on each fold's validation
  person and applied to its test person; naming as REV3; drop = the judged model's own fusion without the named
  sensor; use / drop / abstain revisions 1 and 2 (`cert_evidential_score.per_subject`).
- Adaptive attacker against REV3 on QMF itself (white box, as amendment 2); alarm calibrations val, enroll, matched 5%.
- Comparisons read from stored files only; the code path is checked by reproducing the stored REV3-on-TMC numbers.
- Cost per clip: judged model + the certificate's additions, from stored one-thread timings.

### H.6 Monitoring with spaced-apart clips (amendment 11, post hoc; `scripts/iotj_monitor_spacing.py`)
- Plan: `docs/plan_iotj_amend11_2026-12-04.md` (committed before any code or result; chosen after item 7's M4).
- WearGait-PD only (real recording order). Item 7's monitor imported unchanged: frozen scores, the item-6 setup
  shuffles (n_E = 50, R = 100), online smoothed conformal p-values, composite jumper martingale (J = 0.01), per-clip
  baseline, alpha 0.05 and 0.10.
- Stream: non-setup clips in recording order (file, start, clip), thinned so that within each recording file kept
  clips start at least g s apart (g x 50 samples at 50 Hz; g = 1, 2, 4, 8); the first clip of each file is kept.
  Control: the item-7 shuffled stream truncated to the same length. Scenarios clean and lie (s_swap, persistent from
  tau ~ U{10..T-20}); streams under 30 clips left out (counted).
- Streams of different lengths are padded to a common length and every alarm at or after a stream's own end is
  discarded; exact, because p-values and capital at time t use only earlier clips.
- Decision rule fixed in advance: the smallest g in {2, 4, 8} s with REV3's recording-order clean false alarms at
  most alpha + 1 point (6%) is the deployment guideline.

## I. IoTJ freeze and theory — 4 Dec 2026

### I.1 Freeze (`docs/plan_iotj_freeze_2026-12-04.md`; outcome in `docs/progress_2026-12-04_freeze.md`)
- Journal-v3 files checked unchanged (F1), every IoTJ table and figure built by `scripts/make_iotj_tables.py` (F2),
  manifest `results/FROZEN_MANIFEST_IOTJ.sha256` of 3,040 files (F3), tag `iotj-results-frozen` (F4), all IoTJ
  outputs re-made byte-identical from a fresh clone (F5).

### I.2 Propositions (plan part B.4; LaTeX in `paper/iotj_draft/propositions.tex`)
- Assumptions: (A1) at most one sensor substituted; (A2) same-person donors are independent recordings of that
  person; (A3) a person's enrolment clips and later clean clips are exchangeable; (A4) which clip and which sensor are
  attacked does not depend on the untouched sensors' data.
- P1: with two sensors, the cases "A substituted by an a-donor while the truth is b" and "B substituted by a b-donor
  while the truth is a" give the same input distribution, so P(name A | case 1) + P(name B | case 2) <= 1.
  Evidence: two-sensor MMAct naming 55.3% [54.5, 56.1] (results/certificate/v2_naming_per_subject.csv, rule chosen on
  validation, 20 persons; six rules 47.9 to 55.5%) against 86.0% with video as a third sensor. The MMAct donor is
  resampled to the recipient clip's length, a small departure from (A2).
- P2: a substitution with the clean distribution is detected exactly at the false-alarm rate (AUROC 1/2) by any
  content-only check, and if it is consistent with the true activity it leaves every classifier's error rate
  unchanged. Evidence: same-activity replay (T01).
- Lemma (resolution): a conformal p-value with n calibration clips is at least 1/(n+1), so Holm's first step on three
  pairs needs n >= 3/alpha - 1 (59 at 0.05, 29 at 0.10). Explains Holm naming nothing at alpha 0.05 with enrolment
  (n_E <= 50), nothing at 0.10 with n_E 10 or 20, and the alarm never firing at alpha 0.01.
- P3: P(an honest sensor is named) <= alpha for both pair rules (proof needs only the honest pair containing it).
- CORRECTION (found while writing the proof): amendment 4 and an earlier chat explanation said that on a clean clip
  the unadjusted rule names a sensor with probability at most alpha. That is true for Holm (family-wise error
  control) but not in general for the unadjusted rule: naming needs two rejected pairs, which gives the bound 3/2
  alpha (Markov on the number of rejections), and 3/2 alpha can be reached by dependent p-values. The paper states
  3/2 alpha. No result changes: prediction U1 was graded on measured rates (all at or below alpha + 0.01) and held;
  measured clean-clip rates were 2.5, 2.9 and 3.2% at alpha 0.05.
- If the attacker picks which sensor to substitute after seeing all streams, (A4) fails; the union bound then gives
  P(an honest sensor is named) <= 3 alpha. Stated in the paper as a limit.
