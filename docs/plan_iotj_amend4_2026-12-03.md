# Plan amendment 4 (3 Dec 2026, 16:35): POST HOC naming rule without Holm

Written AFTER the B.2 results (logs/iotj_naming.log, 3 Dec 16:28) and BEFORE this variant was coded or run.
Everything here is post hoc and is labelled so in the paper; the Holm rule of amendment 3 stays the planned,
primary B.2 result.

## Why
With enrollment calibration (n_E = 50) the smallest p-value is 1/51 = 0.0196, while Holm's first step needs
p <= alpha / 3 (0.0167 at alpha = 0.05). So the Holm rule can never name a sensor at alpha = 0.05 under enrollment
(observed: 0% named on every dataset), and it is coarse at alpha = 0.10. Proposition 3 does not need Holm: blaming
an honest sensor m requires rejecting the pair of m with the other honest sensor, a pair untouched by the
substitution (check 1 of B.2, exact on every lie clip), so testing each pair on its own at level alpha already
gives P(blame an honest sensor) <= alpha; on a clean clip naming any sensor needs two rejected pairs, so
P(any named) <= alpha. Holm controls the stronger "no honest pair rejected", which the naming claim does not need.

## What
scripts/iotj_naming.py --rule unadjusted: reject pair (i, j) when its p-value <= alpha. Pair scores, calibrations
(val, enroll), naming rule, benches, measures and checks are those of amendment 3, unchanged. Default --rule holm
reproduces the stored B.2 results.

## Predictions (post hoc, before this variant was run)
- U1. With "enroll", at alpha in {0.05, 0.10, 0.20}: honest-sensor blame on s_swap clips and any-named on clean clips
  are both <= alpha + 0.01 (mean over units) on every dataset.
- U2. With "enroll", at alpha in {0.05, 0.10, 0.20}: named right on s_swap clips is at least the Holm rule's value at
  the same alpha, on every dataset.
