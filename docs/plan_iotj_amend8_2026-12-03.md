# Plan amendment 8 (3 Dec 2026, 18:30): Part C, deployment cost

Fixes Part C of docs/plan_iotj_2026-12-03.md ("Deployment cost") before any code or measurement. No model is
retrained and no stored result changes. Script: scripts/iotj_cost.py (new; existing scripts imported, never edited).

## 1. What runs on one clip (from the code, checked 3 Dec)
Checkpoints of fold 0, seed 0 (every fold and seed has the same architecture, so cost does not depend on them):
- **Video network** (UTD-MHAD, MMAct only): frozen torchvision R(2+1)D-18, Kinetics-400 weights
  (scripts/extract_video_features_v2.py): 32 frames at height 112, aspect kept (UTD-MHAD 112 x 149, MMAct 112 x 199),
  giving 4 time tokens + 1 pooled vector of 512. Decoding and resizing the video file are NOT timed (they depend on the
  codec and the camera); this is stated.
- **Main fused model**: b4 (UTD-MHAD), b4s3 (MMAct), b4w (WearGait-PD) (src/trustmi/models/fusion.py).
- **Three witnesses**: b1_<sensor> for each sensor.
- **MI matcher** (MI_<ds>_own, src/trustmi/mi.py) with its fixed bank of 64 reference clips (scripts/cert_mi.py):
  per clip, embed the clip's sensors and score each pair against the bank. On MMAct the bank is re-embedded at each
  new clip length and cached, so two cases are timed: cache hit and cache miss (a length not seen before).
- **Certificate arithmetic** (numpy): REV3's four signals, its logistic score, the conformal p-value against 50
  setup scores, one martingale step, and the three pair scores with their p-values for naming.
- **Backups** (only when a sensor is dropped): each model of configs/backups.json for the dataset.
- **Baselines**: TMC alone and ECML alone (tmc / tmc_s3 / tmc_w, ecml / ecml_s3 / ecml_w).

## 2. Measures
For each component and dataset:
- parameters and weight size (MB, float32);
- GFLOPs per clip (torch.utils.flop_counter.FlopCounterMode, one clip);
- CPU time per clip: batch 1, float32, no gradients, median and 90th percentile, with 1 thread and with all
  threads (torch default). 50 warm-up calls, then 1,000 timed calls cycling through the fold-0 test clips. The
  video network gets 5 warm-up and 100 timed calls (one call takes seconds on one thread);
- peak memory growth: each component is loaded and run in its own fresh Python process, and the growth of the
  process's peak resident memory over a process that only imported torch is reported (resource.getrusage, Linux).
Derived per-clip totals: (a) main model alone; (b) REV3 certificate = main + witnesses + MI + arithmetic, plus one
backup when dropping; (c) TMC alone; on UTD-MHAD and MMAct the video network is added to each total.

Hardware: the Ubuntu desktop (Intel i9-14900KS), recorded with library versions in iotj_cost_env.json. It is not an
IoT device: parameters and GFLOPs do not depend on the hardware, and the one-thread time is only a rough stand-in for
one gateway core. The paper makes no claim about a specific IoT device. Nothing else may run during the measurement.

## 3. Predictions (written before any measurement)
- K1. On UTD-MHAD and MMAct the video network takes more than 80% of the REV3 certificate pipeline's one-thread
  CPU time per clip (MMAct with the MI cache hit).
- K2. The certificate's additions (three witnesses, MI matcher, arithmetic) take at most 3x the main fused model's
  one-thread CPU time per clip on every dataset (MMAct with the MI cache hit; the cache miss is reported beside it).
- K3. On WearGait-PD the whole pipeline (main + witnesses + MI + arithmetic + one backup) takes under 50 ms per clip
  on one thread, well under the 1 s between consecutive clips.
A prediction that fails is reported as failed.

## 4. Checks (stop on failure)
1. Real models: every rebuilt model loads its checkpoint with strict=True, and its float32 CPU answers on the fold-0
   test clips agree with the stored preds_test.parquet of that run on at least 99% of clips (the stored answers were
   made on the GPU with bfloat16). The MI matcher's pointwise MI on the fold-0, seed-0 clean test clips has a rank
   correlation of at least 0.99 with the stored mi_<ds>_own file.
2. FLOP counter: R(2+1)D-18 at torchvision's reference input (16 frames, 112 x 112) is within 5% of the GFLOPs that
   torchvision lists for these weights (weights.meta["_ops"]).
3. Smoke run with --quick (20 timed calls, 2 for the video network) before the full run.

## 5. Outputs and commands
- results/certificate/iotj_cost.csv (dataset, component, threads, params, weight_mb, gflops, median_ms, p90_ms,
  peak_mb) and results/certificate/iotj_cost_env.json; both committed.
- TRUSTMI_DEVICE=cpu python scripts/iotj_cost.py --quick      smoke run
- TRUSTMI_DEVICE=cpu python scripts/iotj_cost.py              full run (expected 30-40 min, mostly the one-thread
  video network)
- Paper: a deployment-cost table and the system figure (device -> gateway -> cloud, where each threat enters and where
  each component can run). "Drop" is described as graceful degradation: the system keeps answering with the
  remaining sensors.

## 6. Correction found in the code before any measurement (3 Dec, 18:40)
- MMAct films each clip from up to 4 cameras, and the clip's video feature is the MEAN over its available views
  (scripts/extract_video_features_v2.py, run_mmact; the per-clip view count is stored as n_views in
  data/features/mmact_video_r2plus1d18_v2.npz). So on MMAct the video network runs once per view: its per-clip cost
  is the one-view time x the mean number of views (read from that file). UTD-MHAD has one view per clip.
- FLOP convention: torch.utils.flop_counter counts 2 FLOPs per multiply-add, while torchvision's listed "_ops" for
  these weights is a multiply-add count. Check 2 therefore compares GFLOPs / 2 with "_ops"; both GFLOPs and GMACs are
  written to iotj_cost.csv.
- Timing runs in float32 with TRUSTMI_AUTOCAST=0 (the scoring scripts' default on the CPU is bfloat16 autocast);
  check 1's 99% agreement rule covers the difference.
