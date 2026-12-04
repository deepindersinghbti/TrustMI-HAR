# Progress note, 4 Dec 2026: the IoTJ results are frozen and reproduced

Plan: docs/plan_iotj_freeze_2026-12-04.md (written and committed before any freeze script ran). Same procedure as the
journal freezes of 13-14 Nov. Tag: `iotj-results-frozen` (commit d5ae396).

## What was done, in order

**F1. Nothing frozen has changed.** `scripts/freeze_iotj.py check-v3` compared all 2,612 files of the journal freeze
(tag journal-results-frozen-v3) with their stored checksums.
- Result: 2,609 byte-identical, 0 different, 0 missing. Three logs (journal_queue_a, b and d) had grown: lines were
  added at the end, and their frozen first part still has exactly the frozen checksum.
- Cause: a restart job that ran at every boot (scripts/on_boot.sh) restarted the finished journal queues, which
  only printed "skip" lines into those logs. The job is no longer needed (every queue has finished), so it was
  removed from the crontab. Only the 15-minute sync job remains.

**F2. Every IoTJ table and figure by one script.** `scripts/make_iotj_tables.py` reads only the stored result files and
writes paper/iotj/: 21 tables (T01-T15, CSV and LaTeX), 4 figures (PDF and 600-dpi PNG), NUMBERS.md and checks.txt.
No number is typed by hand. Three checks:
- (a) Every number printed in a table (2,749) is looked for in the log of the scorer that printed it: all found.
  This checks that the number appears in that dataset's part of the log, not its exact position. A single wrong last
  digit would be caught about 6 times in 10; a wrong column or filter, which changes many numbers, almost surely.
- (b) Table T15 lists every graded prediction, read from the scorers' logs: 52 graded lines (50 predictions; L3 and
  L4 are graded at two enrolment sizes), as expected. 38 held, 14 failed; failed predictions stay in as failed.
- (c) All 43 input files have exactly the checksums recorded in the F3 manifest.
- Problem found and fixed while testing the script: check (a) flagged one number (5.8 in the table, 5.9 in the
  log). The cause was pandas' default way of reading CSV files, which can be off in the very last digit of a stored
  value; that value sat exactly on a rounding boundary. The script now reads CSV files exactly as they were
  written, and every number agrees.
- Figures: alarm validity (false alarms against the nominal level), setup size, monitoring delays, and the
  spaced-apart monitoring (post hoc, labelled). Checked for overlapping or cut-off text and for text below 7 pt at
  the final printed width: none.

**F3. Fingerprint.** `python scripts/freeze_iotj.py write` wrote results/FROZEN_MANIFEST_IOTJ.sha256: 3,040 files,
17.00 GB (the 2,612 journal files with unchanged checksums plus 428 new IoTJ files: stored model outputs, result
tables, logs). The journal manifest itself is unchanged. Later check: `python scripts/freeze_manifest.py check
--manifest results/FROZEN_MANIFEST_IOTJ.sha256`.

**F4. Commit and tag.** Tables, figures, manifest and freeze scripts committed; tag `iotj-results-frozen`.

**F5. Re-made from a fresh copy.** `scripts/check_reproducible_iotj.sh` cloned the tagged repository, checked the code
against the tag, copied the 251 stored parquet files (model outputs plus three IoTJ result files; all matched the manifest), deleted
every IoTJ output, and
re-ran the 14 IoTJ scoring steps and the table script (11:16-11:38, 22 minutes).
- Result: REPRODUCED. All 27 re-made result files and all 21 tables are byte-identical to the frozen ones.
- Logs (14): 9 identical. 4 differ only in timing lines ("done (80 s)" against "(81 s)"). One, iotj_naming.log,
  also differs in wording: the frozen log says "Holm + naming" and "naming with Holm over sensor pairs", the re-run
  says "holm rejections + naming" and "naming, holm pair tests". The frozen log was printed before amendment 4 added
  the unadjusted rule and made the rule's name part of the printout. Only the words changed: every number in that
  log, and the naming results file, are identical.
- Not re-run, as planned: the deployment-cost timings (they measure the machine, so a re-run gives other
  milliseconds by nature). Their stored files are inputs to table T12 and are in the fingerprint.

## What this means

Every IoTJ number that goes into the paper now comes, by script, from fingerprinted files, and the whole chain from
the stored model outputs to the tables has been re-run from a clean copy with identical results. From here on these
results do not change; any new analysis adds new files only.

## Next

The writing phase (propositions and paper text), working only from paper/iotj/NUMBERS.md and the tables.
