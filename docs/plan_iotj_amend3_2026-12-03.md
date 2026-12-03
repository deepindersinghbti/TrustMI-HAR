# Plan amendment 3 (3 Dec 2026, afternoon): Part B.2 implementation details

Amends docs/plan_iotj_2026-12-03.md, Part B.2. Written BEFORE any B.2 code was run.

## Fixed details
- Sensors and pairs: every journal dataset has three sensors, so three pairs (UTD-MHAD imu / skel / video; MMAct
  watch / phone / video; WearGait-PD arms / trunk / legs).
- Pair features (only the two sensors' own outputs, so a substitution of the third sensor cannot change them):
    -pmi_ij                       the pair's pointwise MI (own matcher), sign flipped so larger = more suspicious
    dis_ij                        the two witnesses give different answers (0 / 1)
    cdis_ij                       dis_ij times the smaller of the two witnesses' confidences
  The plan's "disagreement of witnesses i and j" meant their JS distance; the stored files keep each witness's answer
  and confidence, not its probability vector, so dis_ij and cdis_ij are used instead (no model is re-run).
- Pair score: logistic regression on the standardised features, fitted per fold and pair on the validation lie bench
  with clean rows as 0 and s_swap rows whose swapped sensor is i or j as 1; then frozen.
- p-value per pair, two calibrations: "val" (the plan: validation clean clips, per seed) and "enroll" (amendment 1:
  the same person's 50 enrollment clean clips, per seed; evaluated outside the enrollment set).
- Holm's procedure over the three pairs at level alpha; alpha in {0.05, 0.10, 0.20}.
- Naming rule: name sensor m when both pairs containing m are rejected and the third pair is not; otherwise name
  nobody ("not identified", which includes all three pairs rejected). Blaming an honest m needs its pair with the
  other honest sensor rejected, so P(blame an honest sensor) <= alpha when at most one sensor is substituted.
- Benches with a single substituted or faulty sensor: lie bench (s_swap; also c_swap_same, h_all, clean), xswap
  (x_swap, x_swap_same), faults, faults2. Real missing-sensor benches are left out (several groups can be missing).
- Measures per unit: on substituted clips named right / named wrong (= blamed an honest sensor) / not named; on
  clean clips the share where any sensor is named; compared with REV3's forced naming (stored, revision 1).

## Built-in check (stops the script if it fails)
On every s_swap row, the features of the pair NOT containing the swapped sensor equal those of the same clip's
clean row exactly (same fold, seed, clip). This is the honest-pair assumption of Proposition 3, verified on data.

## Predictions
- H1 and H2: as in the plan (H1 graded with "val").
- H3. With "enroll", at alpha in {0.05, 0.10, 0.20} the honest-sensor blame rate on s_swap clips and the any-named
  rate on clean clips are both <= alpha + 0.01 (mean over units) on every dataset.
- H4. With "enroll" at alpha = 0.10, the right sensor is named on at least 50% of s_swap clips on at least 2 of 3
  datasets.
