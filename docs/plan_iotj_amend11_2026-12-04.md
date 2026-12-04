# Plan amendment 11 (4 Dec 2026, 10:30): spacing the monitored clips apart (POST HOC diagnosis of item 7's limit M4)

Written after item 7's results (logs/iotj_monitor.log) and BEFORE any code or result of this analysis. Labelled post
hoc in the paper: it was chosen because prediction M4 showed the limit. Stored scores only; no model is run; existing
scripts are imported, never edited.

## 1. Why
Item 7's monitor (conformal test martingale) keeps its guarantee on shuffled streams (any false alarm in 0.7-0.9% of
clean sessions at alpha 0.05), but on WearGait-PD in real recording order 29.8% of clean sessions raised an alarm
(M4). Two causes are possible: (a) OVERLAP: each clip is 2 s long and starts 1 s after the previous one, so
neighbouring clips share half their samples; (b) TASK BLOCKS: up to 8 clips per activity segment and one task per
recording, so a stretch unlike the setup clips lasts many clips. This analysis separates the two and asks whether
a simple deployment rule (feed the monitor clips spaced apart) restores the guarantee.

## 2. Method (everything else exactly as item 7)
- Dataset: WearGait-PD (the only one with real recording order). Systems REV3 (main), confidence, TMC, ECML; scores
  frozen as in item 7; setup = the same item-6 shuffles (key 800, R = 100 draws, n_E = 50); online smoothed conformal
  p-values and the same composite jumper martingale (J = 0.01); alpha 0.05 and 0.10; per-clip baseline as item 7.
- Recording-order stream as item 7 (non-setup clips sorted by recording file, start time, clip id), then THINNED
  with spacing g seconds: within each recording file, walk the clips in order and keep a clip only if it starts at
  least g s (g x 50 samples at 50 Hz) after the last kept clip of the same file; the first clip of each file is kept.
  g in {1, 2, 4, 8} s. g = 1 keeps every clip (= item 7's recording order); g = 2: consecutive clips share no
  samples; g = 4 and 8: further apart (a segment holds at most 8 clips, 9 s).
- Control for stream length: random order (the same shuffle as item 7) truncated to the length of the thinned
  stream of the same person, draw and g. The guarantee does not depend on length, so this separates "fewer clips"
  from "less dependent clips".
- Scenarios: clean, and lie (s_swap, persistent from tau ~ U{10..T-20}, one sensor; keyed as item 7, with g added to
  the key for g > 1). Streams shorter than 30 clips are left out (as item 7; the count is reported).
- Measures: share of clean streams with any false alarm; lie streams: detected within 10 clips, median delay in
  clips (each clip at least g s after the previous one), early false alarms; mean stream length.

## 3. Checks (stop on failure)
1. g = 1 reproduces item 7's stored recording-order results (iotj_monitor_summary.csv: clean false alarm; lie
   detected, within 10, early) for every unit, system, method and alpha, to 1e-12.
2. Spacing: in every kept stream, consecutive clips of the same recording file start at least g s apart (asserted).
3. Recording order: every clip found with the same person in weargait_v1_clips.parquet (item 7's check 4).

## 4. Expectations and the decision rule (written before any result)
- S1. REV3, alpha 0.05: the recording-order false-alarm share at g = 2 is lower than at g = 1 (29.8%).
- S2. REV3, alpha 0.05: the random-order, length-matched controls stay at or below 6% (alpha + 1 point) for every g.
- DECISION RULE for the paper: the deployment guideline is the smallest g in {2, 4, 8} s at which REV3's
  recording-order false-alarm share at alpha 0.05 (mean over folds) is at most 6%. If no g reaches it, the limit
  stays as stated, and the paper reports how much of it spacing removes (overlap) and how much remains (task blocks).
- Reported without expectation: detection within 10 clips and median delay at each g; the other systems; alpha 0.10.

## 5. Code and outputs
- scripts/iotj_monitor_spacing.py (imports iotj_monitor.py's functions unchanged).
- results/certificate/iotj_monitor_spacing_summary.csv; logs/iotj_monitor_spacing.log.
- python scripts/iotj_monitor_spacing.py --folds 0 --draws 5 --tag f0    code check
- python scripts/iotj_monitor_spacing.py                                 full run (CPU, about 5-10 minutes)
