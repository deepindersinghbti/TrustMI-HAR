# Freeze plan for the IoTJ results (4 Dec 2026, 10:50)

The IoTJ plan (docs/plan_iotj_2026-12-03.md) and amendments 1-11 are run and scored. This file fixes, before any freeze
script runs, what is frozen and how it is checked. Same procedure as the journal freezes of 13-14 Nov (tags
journal-results-frozen, -v2, -v3), with one rule kept: a frozen file never changes; new work adds new files only.

## F1. Nothing frozen has changed (journal version 3)
- `python scripts/freeze_iotj.py check-v3` against results/FROZEN_MANIFEST.sha256 (2,612 files, tag
  journal-results-frozen-v3). Every frozen file must be byte-identical.
- One known exception, checked rather than assumed: scripts/on_boot.sh (cron @reboot) restarts the finished journal
  queues A, B and D at every boot, and they append "skip" lines to logs/journal_queue_{a,b,d}.log (modified 3 Dec).
  A changed LOG passes only if its first N bytes (N = its frozen size) have exactly the frozen checksum, i.e. lines
  were only added at the end; such logs are listed by name. Any other difference stops the freeze.
- The cause is removed: the @reboot line for on_boot.sh is taken out of the crontab (every journal and IoTJ queue has
  finished; nothing needs restarting).

## F2. Every IoTJ table and figure by one script
`scripts/make_iotj_tables.py` reads only stored result files (results/certificate/iotj_*.csv / .parquet and the journal
per-subject files it compares with) and writes paper/iotj/tables/T*.csv and .tex, paper/iotj/figures/*.pdf and .png,
paper/iotj/NUMBERS.md and paper/iotj/checks.txt. Means over units (test person; WearGait-PD: fold), as every scorer.
- T1 same-person replay (A.2)             T9  setup size (item 6)
- T2 cross-person substitution (A.3)       T10 continuous monitoring (item 7)
- T3 adaptive attacker (A.4)               T11 spaced-apart monitoring (amendment 11, post hoc)
- T4 conformal alarm validity (B.1)        T12 deployment cost (Part C, amendment 9)
- T5 detection at alpha 0.05 / matched     T13 QMF and PDF as baselines (amendment 9)
- T6 REV3 on TMC vs the adaptive attacker  T14 the certificate on QMF and PDF (amendment 10)
- T7 naming the tampered sensor (B.2)      T15 every graded prediction, with its verdict and log
- T8 certified use / drop / abstain (B.3)
- Figures: B.1 validity (false alarms vs alpha, per unit, val and enroll calibration); setup size (item 6:
  false alarms and detection vs number of setup clips); monitoring delays (item 7); spacing (amendment 11).
- Checks written to checks.txt: (a) every number printed in a table is searched for, at its printed precision, in the
  log of the scorer that produced it; misses are listed for review (a number the scorer never printed, or a
  mismatch); (b) T15 is parsed from the scorer logs' prediction lines, and its count must equal the number of graded
  predictions in the plan and amendments; (c) every input file read by the script is in the manifest of F3.

## F3. Fingerprint (add-only)
- New `scripts/freeze_iotj.py` (imports freeze_manifest.py's functions; freeze_manifest.py is not edited):
  `check-v3` does F1; `write` writes results/FROZEN_MANIFEST_IOTJ.sha256: every file of the journal patterns plus
  results/certificate/*.json. Every v3 entry must be present with its frozen checksum, except the logs of F1 that
  only grew (listed in the header). The v3 manifest stays as it is. Later checks:
  `python scripts/freeze_manifest.py check --manifest results/FROZEN_MANIFEST_IOTJ.sha256`.

## F4. Commit and tag
Commit tables, figures, manifest and freeze scripts; tag `iotj-results-frozen`.

## F5. Reproducibility from a fresh clone
`scripts/check_reproducible_iotj.sh`, as the journal's check_reproducible.sh:
1. Clone the committed repository; the scorer code, src, configs and splits must equal the tag (only freeze tools,
   docs and paper may be newer).
2. Link data, runs, results/raw and the environment; copy in the stored model outputs (experts, mi, evidential,
   dynfusion, signals, dropout parquet files), check them against the F3 manifest; delete every file the IoTJ scorers
   write, so each must be re-made.
3. Re-run, in dependency order: iotj_replay_score, iotj_replay_posthoc, iotj_xswap_score, iotj_adapt_score,
   iotj_conformal, iotj_adapt_on_tmc, iotj_naming (Holm, then unadjusted), iotj_ltt, iotj_setup_size, iotj_monitor,
   iotj_dynfusion_score, iotj_on_dynfusion_score, iotj_monitor_spacing, then make_iotj_tables.
4. Compare every re-made file and table with the frozen one (scripts/compare_outputs.py: byte-identical or within
   1e-12); log differences are notes only.
- Not re-run: the deployment-cost timings (iotj_cost.py, iotj_cost_dynfusion.py). They measure the machine, so a
  re-run gives different milliseconds by nature; their stability is shown by the TMC anchor (one thread 0.99-1.01 x).
  Their stored files are inputs to T12 and are fingerprinted.

## Outcome
A short progress note: what passed, what was found and fixed, and the tag. Then the writing starts.
