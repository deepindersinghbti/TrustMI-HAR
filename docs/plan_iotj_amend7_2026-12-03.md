# Plan amendment 7 (3 Dec 2026, 17:50): addition item 7, continuous monitoring over consecutive clips

Written AFTER the item-6 results (logs/iotj_setup.log, 3 Dec 17:35; S1-S4 held) and BEFORE any item-7 code or
result. Uses stored scores only; no model is retrained; existing scripts are imported, never edited.

## 1. Why

A deployed system sees a stream of clips from one user, and a substitution or a sensor fault usually persists. The
per-clip alarm of B.1 controls false alarms per clip: on a clean stream of T clips it raises about alpha x T false
alarms (at alpha = 0.05 and T = 300, about 15). Item 7 adds a monitor whose guarantee covers the WHOLE stream: the
probability of even one false alarm on a clean stream of any length is at most alpha.

## 2. Method (fixed here)

**Score.** Each system's lie score D, frozen exactly as in B.1 (REV3, confidence, TMC, ECML; `Frozen`, revision 1,
fitted on the fold's validation lie bench). Higher = more suspicious.

**Setup and stream.** The item-6 shuffles (key (800, dataset, person, draw), R = 100 draws): setup = the first
n_E = 50 clips (clean versions), stream = the person's other clips. People with fewer than 100 clips are left out
(as at n_E = 50 in item 6; WearGait-PD keeps about 96% of its people). Stream order:
- random order (all datasets): the rest of the same shuffle;
- recording order (WearGait-PD only): the non-setup clips sorted by (recording, start time) from
  data/processed/weargait_v1_clips.parquet. Neighbouring clips overlap by 1 s and tasks come in blocks, so this order
  is NOT exchangeable; it tests how the guarantee behaves on real time order. The setup is the same random set (a
  guided setup with prompted activities), so only the order of the stream changes.

**Online conformal p-values** (smoothed, Vovk et al.): for stream clip t with score s_t, against the bag of the setup
scores and all earlier stream scores:
p_t = (#{bag: s > s_t} + theta_t x (#{bag: s = s_t} + 1)) / (|bag| + 1), theta_t ~ U(0, 1) keyed on
(901, dataset, person, seed, draw, t). If setup and clean stream are exchangeable (random order), the p_t are
independent and uniform on (0, 1).

**Test martingale** (composite jumper over power bets): betting functions f_k(p) = k p^(k - 1) for
k in {0.05, 0.1, 0.2, 0.5, 1} (k = 1 = no bet), capital split equally at the start, jumping rate J = 0.01:
each step, C_k := (1 - J) C_k + J C / 5, then C_k := C_k f_k(p_t), C := sum of C_k; C starts at 1.
Every f_k averages 1 under a uniform p, so C is a nonnegative martingale on a clean exchangeable stream, and by
Ville's inequality P(C ever reaches 1 / alpha) <= alpha. **Alarm** at the first t with C_t >= 1 / alpha.
alpha in {0.05, 0.10}.

**Design check on synthetic data (before any real data was scored, 3 Dec).** Normal scores, setup 50, stream 130,
attack = a persistent shift from a random onset, alpha = 0.05, 600 streams per setting:
- clean streams: any false alarm 0.3-1.7% for every setting tried (the bound holds, conservatively);
- jumping rate J in {0.001, 0.003, 0.01, 0.05, 0.1, 0.2, 0.3} and bets k in {0.05..1} or {0.01..1}: J = 0.01 with
  k in {0.05, 0.1, 0.2, 0.5, 1} detected fastest, so the method above is kept unchanged;
- detection speed against how often one attacked clip crosses the per-clip alpha = 0.10 threshold: ~67% -> 37%
  within 10 clips (median delay 12); ~82% -> 80% (8); ~96% -> 98% (6). Item 6 (n_E = 50, alpha = 0.10) gives REV3
  per-clip lie detection of 67% (UTD-MHAD), 79% (MMAct), 97% (WearGait-PD), which sets prediction M3.
- The bag also takes in the attacked clips, and a p-value cannot go below 1 / (bag size + 1), so the monitor needs a
  few clips by design (about 5 at best).

**Baseline.** The B.1 per-clip alarm (fixed setup bag, p <= alpha) on the same streams.

**Scenarios** (an attack starts at stream position tau, uniform in {10, ..., T - 20}, and persists to the end; one
sensor per stream, uniform among the sensors that have the scenario; keyed on (900, dataset, person, seed, draw,
scenario)): clean (no attack); lie (`s_swap:<sensor>`); cross-person (`x_swap:<sensor>`, xswap bench);
faults: each of drift, gap, shift, stuck, saturation at each level L1, L2, L3 (faults and faults2 benches).
If a post-onset clip has no stored version for the scenario, it stays clean (the share is reported).

**Measures** per (dataset, unit, system, method, order, scenario, alpha):
- clean: false-alarm probability (share of streams with any alarm), mean stream length;
- attacks: early false alarm (an alarm before tau), detected (first alarm at or after tau), delay (first alarm minus
  tau, in clips; 1 = the first attacked clip), detected within 5 and within 10 clips.

## 3. Predictions (written before any item-7 code or result)
- M1 (the guarantee). Random order, REV3: stream false-alarm probability <= alpha + 0.01 at alpha in {0.05, 0.10},
  on every dataset (mean over units).
- M2 (why per-clip alarms are not enough). Random order, REV3, the per-clip baseline at alpha = 0.05: stream
  false-alarm probability >= 0.80 on every dataset.
- M3 (usefulness). Random order, REV3, alpha = 0.05, lie streams (early false alarms count as not detected):
  median detection delay <= 15 clips on every dataset, and at least 90% detected within 10 clips on WearGait-PD.
- M4 (limit, recording order). WearGait-PD, recording order, REV3, alpha = 0.05: stream false-alarm probability
  above 0.06, i.e. the guarantee does not carry over to overlapping windows in task blocks.
Reported with no prediction: REV3 against TMC, ECML and confidence (delays, detection), every fault type and level,
cross-person streams, alpha = 0.10.
A prediction that fails is reported as failed.

## 4. Checks (stop on failure)
1. Synthetic: 2,000 clean streams of i.i.d. scores (n_E = 50, T = 300): stream false-alarm <= alpha + 0.01;
   smoothed p-values uniform (Kolmogorov-Smirnov p > 0.01); planted bug (betting functions scaled by 1.2, so they
   average above 1) must break the bound; a persistent shift is detected.
2. Same setup as item 6: the per-clip baseline's clean false-alarm rate per clip, pooled per unit and draw, equals
   iotj_setup_summary.csv at n_E = 50 for every system (1e-12).
3. Every bench's clean rows equal the lie bench's clean rows (cert_fault_score.check_clean), as B.1.
4. Recording order: every WearGait-PD clip of the bench is found in weargait_v1_clips.parquet with the same person.
5. Smoke run (fold 0, R = 5), timed, before the full run.

## 5. Outputs and commands
- results/certificate/iotj_monitor_summary.csv (commit); iotj_monitor_streams.parquet (git-ignored, rebuilt)
- python scripts/iotj_monitor.py --folds 0 --draws 5 --tag f0     smoke run
- python scripts/iotj_monitor.py                                  full run (CPU; minutes expected, timed on the smoke run)
- Paper: one Python-made figure (capital over time on an example lie stream and an example clean stream; delay
  distributions), made by the table script.
- Citations (each verified on the publisher's site before it enters the paper): Vovk, Gammerman and Shafer,
  Algorithmic Learning in a Random World; Vovk et al., conformal test martingales for change-point detection;
  Ville's inequality.

## 6. Not done
CUSUM / Shiryaev-Roberts variants, an attacker who adapts over time, retraining or updating the setup during the
stream, streams across days.
