# IoTJ numbers (built by scripts/make_iotj_tables.py from the stored results; do not edit by hand)

Mean over test units (UTD-MHAD and MMAct: test person; WearGait-PD: fold). 95% interval over units in brackets. k/n = units where the paired difference is above 0. Percentages unless the column says AUROC. Revision 1 unless labelled. Post hoc results are labelled.

## T01_replay: Same-person replay: a sensor's own earlier clip replayed (plan A.2)

AUROC against clean clips. Main model wrong on clean clips: UTD-MHAD 5.3%, MMAct 10.9%, WearGait-PD 3.4%.

| Dataset     | Replayed clip                   | REV3 AUROC           | Confidence AUROC     | Answer changed %  | Answer wrong %    |
|-------------|---------------------------------|----------------------|----------------------|-------------------|-------------------|
| UTD-MHAD    | Other activity (the stored lie) | 0.901 [0.857, 0.946] | 0.726 [0.705, 0.748] | 37.1 [34.4, 39.8] | 39.2 [35.7, 42.7] |
| UTD-MHAD    | Same activity                   | 0.501 [0.499, 0.504] | 0.499 [0.498, 0.501] | 2.3 [1.5, 3.1]    | 5.1 [2.5, 7.6]    |
| MMAct       | Other activity (the stored lie) | 0.934 [0.916, 0.952] | 0.676 [0.663, 0.688] | 42.2 [41.5, 42.9] | 45.8 [44.4, 47.2] |
| MMAct       | Same activity                   | 0.518 [0.515, 0.522] | 0.501 [0.500, 0.502] | 5.8 [4.9, 6.7]    | 10.9 [8.8, 13.1]  |
| WearGait-PD | Other activity (the stored lie) | 0.991 [0.989, 0.993] | 0.620 [0.606, 0.634] | 32.2 [31.7, 32.7] | 34.1 [32.9, 35.2] |
| WearGait-PD | Same activity                   | 0.744 [0.726, 0.762] | 0.502 [0.501, 0.504] | 2.1 [1.4, 2.7]    | 3.1 [1.7, 4.6]    |

## T02_cross_person: Cross-person substitution: another person's clip of the same sensor (plan A.3)

AUROC against clean clips; TMC and ECML are each dataset's journal versions (MMAct: _S3, WearGait-PD: _W). Available = share of clips for which a donor clip existed.

| Dataset     | Substituted clip             | REV3 AUROC           | Confidence | TMC   | ECML  | Answer changed % | Available % |
|-------------|------------------------------|----------------------|------------|-------|-------|------------------|-------------|
| UTD-MHAD    | Cross-person, other activity | 0.907 [0.866, 0.948] | 0.731      | 0.826 | 0.835 | 38.0             | 100.0       |
| UTD-MHAD    | Same person, other activity  | 0.901 [0.857, 0.946] | 0.726      | 0.826 | 0.827 | 37.1             | 100.0       |
| UTD-MHAD    | Cross-person, same activity  | 0.501 [0.466, 0.536] | 0.499      | 0.505 | 0.503 | 5.5              | 100.0       |
| UTD-MHAD    | Same person, same activity   | 0.501 [0.499, 0.504] | 0.499      | 0.500 | 0.500 | 2.3              | 100.0       |
| MMAct       | Cross-person, other activity | 0.943 [0.932, 0.954] | 0.679      | 0.759 | 0.738 | 42.1             | 98.5        |
| MMAct       | Same person, other activity  | 0.934 [0.916, 0.952] | 0.676      | 0.757 | 0.738 | 42.2             | 100.0       |
| MMAct       | Cross-person, same activity  | 0.547 [0.525, 0.568] | 0.502      | 0.510 | 0.506 | 8.5              | 98.1        |
| MMAct       | Same person, same activity   | 0.518 [0.515, 0.522] | 0.501      | 0.504 | 0.503 | 5.8              | 100.0       |
| WearGait-PD | Cross-person, other activity | 0.991 [0.989, 0.994] | 0.621      | 0.947 | 0.930 | 32.1             | 100.0       |
| WearGait-PD | Same person, other activity  | 0.991 [0.989, 0.993] | 0.620      | 0.949 | 0.932 | 32.2             | 100.0       |
| WearGait-PD | Cross-person, same activity  | 0.782 [0.769, 0.795] | 0.501      | 0.513 | 0.518 | 2.9              | 100.0       |
| WearGait-PD | Same person, same activity   | 0.744 [0.727, 0.762] | 0.502      | 0.507 | 0.510 | 2.1              | 99.7        |

## T02b_cross_person_extra: Cross-person minus same-person AUROC, naming and use / drop on cross-person lies

| Dataset     | REV3 cross - same, other activity | REV3 cross - same, same activity | Names the swapped sensor % | Accuracy: main model % | Accuracy: after REV3 use / drop % |
|-------------|-----------------------------------|----------------------------------|----------------------------|------------------------|-----------------------------------|
| UTD-MHAD    | +0.005 [-0.003, +0.014] 4/8       | -0.000 [-0.035, +0.034] 4/8      | 81.7 [76.4, 87.1]          | 60.7                   | 75.4                              |
| MMAct       | +0.009 [-0.005, +0.022] 12/20     | +0.028 [+0.007, +0.050] 15/20    | 86.7 [84.7, 88.7]          | 54.8                   | 76.2                              |
| WearGait-PD | +0.000 [-0.000, +0.001] 7/10      | +0.038 [+0.028, +0.047] 10/10    | 97.9 [97.5, 98.3]          | 66.2                   | 93.5                              |

## T03_adaptive: Adaptive attacker: picks, among 10 candidate clips, the one its target system scores lowest (plan A.4)

Each system is attacked against its own score; alarm at alpha = 0.05 (validation-calibrated). Success = the answer changed and no alarm. Harmful caught = share of answer-changing clips that raised the alarm.

| Dataset     | System | AUROC random | AUROC adaptive       | Changed random % | Changed adaptive % | Success random % | Success adaptive % | Harmful caught random % | Harmful caught adaptive % | Clean false alarms % |
|-------------|--------|--------------|----------------------|------------------|--------------------|------------------|--------------------|-------------------------|---------------------------|----------------------|
| UTD-MHAD    | REV3   | 0.901        | 0.800 [0.738, 0.863] | 37.1             | 65.3               | 10.1             | 37.2               | 72.6                    | 43.1                      | 10.5                 |
| UTD-MHAD    | TMC    | 0.826        | 0.704 [0.667, 0.741] | 23.3             | 41.1               | 13.5             | 24.2               | 43.0                    | 41.7                      | 4.5                  |
| UTD-MHAD    | ECML   | 0.827        | 0.700 [0.662, 0.739] | 30.5             | 39.5               | 16.4             | 25.2               | 45.8                    | 36.2                      | 5.0                  |
| MMAct       | REV3   | 0.934        | 0.849 [0.822, 0.877] | 42.2             | 71.4               | 8.8              | 32.8               | 78.8                    | 53.9                      | 11.2                 |
| MMAct       | TMC    | 0.757        | 0.662 [0.649, 0.676] | 31.4             | 57.6               | 19.4             | 29.4               | 38.3                    | 49.1                      | 5.9                  |
| MMAct       | ECML   | 0.738        | 0.594 [0.580, 0.608] | 32.5             | 47.7               | 22.0             | 29.8               | 32.5                    | 37.6                      | 5.4                  |
| WearGait-PD | REV3   | 0.991        | 0.959 [0.951, 0.967] | 32.2             | 42.1               | 0.6              | 3.5                | 98.1                    | 91.7                      | 5.5                  |
| WearGait-PD | TMC    | 0.949        | 0.809 [0.792, 0.827] | 15.2             | 21.6               | 3.8              | 5.3                | 75.1                    | 75.4                      | 5.3                  |
| WearGait-PD | ECML   | 0.932        | 0.796 [0.778, 0.814] | 25.7             | 40.2               | 5.6              | 7.7                | 78.2                    | 80.9                      | 5.7                  |

## T03b_adaptive_extra: REV3: adaptive minus random candidate, and use / drop accuracy on attacked clips

| Dataset     | AUROC change                 | Success change (points)    | Random: main model % | Random: after use / drop % | Adaptive: main model % | Adaptive: after use / drop % |
|-------------|------------------------------|----------------------------|----------------------|----------------------------|------------------------|------------------------------|
| UTD-MHAD    | -0.101 [-0.124, -0.078] 0/8  | +27.1 [+19.5, +34.8] 8/8   | 60.8                 | 75.7                       | 35.1                   | 63.9                         |
| MMAct       | -0.085 [-0.097, -0.073] 0/20 | +24.0 [+19.2, +28.8] 20/20 | 54.2                 | 75.5                       | 29.7                   | 63.9                         |
| WearGait-PD | -0.032 [-0.038, -0.026] 0/10 | +2.9 [+1.9, +3.9] 10/10    | 65.9                 | 93.5                       | 57.4                   | 89.0                         |

## T04_alarm_validity: Conformal alarm: false-alarm rate on clean clips against the nominal level (plan B.1)

Mean over units; worst single person in brackets. Enrolment: calibrated on the same person's own clean clips (n_E = min(50, half of that person's clean clips)), evaluated on that person's other clips.

| Dataset     | System     | Calibration                | alpha 0.01 | alpha 0.02 | alpha 0.05  | alpha 0.10  | alpha 0.20  |
|-------------|------------|----------------------------|------------|------------|-------------|-------------|-------------|
| UTD-MHAD    | REV3       | validation                 | 4.9 (10.5) | 7.1 (13.7) | 10.5 (25.6) | 17.0 (34.0) | 26.2 (47.5) |
| UTD-MHAD    | REV3       | enrolment (up to 50 clips) | 0.0 (0.0)  | 2.4 (5.7)  | 4.1 (8.6)   | 9.0 (14.6)  | 17.9 (27.0) |
| UTD-MHAD    | confidence | validation                 | 1.7 (4.9)  | 2.4 (4.9)  | 5.9 (11.8)  | 9.6 (15.6)  | 19.7 (33.0) |
| UTD-MHAD    | confidence | enrolment (up to 50 clips) | 0.0 (0.0)  | 2.7 (8.6)  | 4.5 (11.5)  | 9.6 (15.5)  | 18.5 (24.7) |
| UTD-MHAD    | TMC        | validation                 | 1.3 (5.2)  | 2.1 (6.8)  | 4.5 (9.6)   | 9.7 (14.8)  | 21.4 (29.0) |
| UTD-MHAD    | TMC        | enrolment (up to 50 clips) | 0.0 (0.0)  | 2.3 (5.2)  | 3.8 (10.3)  | 9.5 (17.8)  | 20.6 (27.6) |
| UTD-MHAD    | ECML       | validation                 | 1.2 (3.4)  | 2.1 (4.6)  | 5.0 (10.2)  | 10.0 (15.7) | 19.7 (29.3) |
| UTD-MHAD    | ECML       | enrolment (up to 50 clips) | 0.0 (0.0)  | 1.7 (4.0)  | 3.2 (8.6)   | 7.5 (14.4)  | 19.0 (24.1) |
| MMAct       | REV3       | validation                 | 4.4 (29.9) | 7.0 (38.2) | 11.2 (46.7) | 16.8 (56.9) | 25.9 (68.2) |
| MMAct       | REV3       | enrolment (up to 50 clips) | 0.0 (0.0)  | 2.1 (4.6)  | 4.4 (8.5)   | 10.3 (17.9) | 20.1 (30.7) |
| MMAct       | confidence | validation                 | 1.2 (3.5)  | 2.4 (5.7)  | 5.8 (14.3)  | 11.4 (23.3) | 21.8 (41.2) |
| MMAct       | confidence | enrolment (up to 50 clips) | 0.0 (0.0)  | 2.2 (5.4)  | 3.6 (7.5)   | 8.8 (14.2)  | 18.2 (28.7) |
| MMAct       | TMC        | validation                 | 1.2 (3.8)  | 2.4 (6.0)  | 5.9 (16.8)  | 11.2 (28.5) | 21.0 (39.3) |
| MMAct       | TMC        | enrolment (up to 50 clips) | 0.0 (0.0)  | 2.0 (5.1)  | 4.3 (8.4)   | 9.8 (15.3)  | 19.8 (28.2) |
| MMAct       | ECML       | validation                 | 1.3 (5.4)  | 2.3 (6.7)  | 5.4 (12.3)  | 11.6 (23.4) | 21.5 (38.0) |
| MMAct       | ECML       | enrolment (up to 50 clips) | 0.0 (0.0)  | 2.0 (5.8)  | 4.3 (9.9)   | 10.6 (17.2) | 20.0 (29.5) |
| WearGait-PD | REV3       | validation                 | 1.3 (42.0) | 2.4 (52.1) | 5.5 (61.5)  | 11.2 (71.0) | 22.2 (95.7) |
| WearGait-PD | REV3       | enrolment (up to 50 clips) | 0.0 (0.0)  | 2.1 (10.0) | 4.5 (13.2)  | 10.3 (21.6) | 19.9 (34.5) |
| WearGait-PD | confidence | validation                 | 1.1 (10.5) | 2.4 (21.6) | 5.6 (40.6)  | 10.7 (51.5) | 20.3 (65.4) |
| WearGait-PD | confidence | enrolment (up to 50 clips) | 0.0 (0.0)  | 2.0 (11.9) | 4.2 (16.7)  | 10.1 (24.0) | 19.6 (36.2) |
| WearGait-PD | TMC        | validation                 | 1.2 (15.4) | 2.2 (19.9) | 5.3 (29.9)  | 10.5 (51.5) | 20.3 (60.4) |
| WearGait-PD | TMC        | enrolment (up to 50 clips) | 0.0 (0.0)  | 2.0 (7.1)  | 4.2 (10.9)  | 10.1 (23.2) | 19.6 (35.4) |
| WearGait-PD | ECML       | validation                 | 1.2 (12.4) | 2.4 (29.7) | 5.7 (44.0)  | 10.5 (49.9) | 20.6 (59.7) |
| WearGait-PD | ECML       | enrolment (up to 50 clips) | 0.0 (0.0)  | 1.9 (8.2)  | 4.1 (13.6)  | 9.9 (21.7)  | 19.9 (33.9) |

## T05_detection: Share of clips that raise the alarm at alpha = 0.05: validation / enrolment / matched 5% false alarms

Cells: validation-calibrated / enrolment-calibrated / threshold set so that every system has 5% false alarms on clean clips (matched; a like-for-like comparison, not deployable). Rows whose name is a code (io_*, nw_*, r_*, rd_*) are the journal's missing-sensor benches, kept under the scorer's names.

| Dataset     | Clips                              | REV3         | confidence   | TMC          | ECML         |
|-------------|------------------------------------|--------------|--------------|--------------|--------------|
| UTD-MHAD    | Lie: same person, other activity   | 63 / 50 / 59 | 25 / 21 / 28 | 35 / 32 / 41 | 34 / 30 / 41 |
| UTD-MHAD    | Replay: same person, same activity | 11 / 4 / 6   | 5 / 4 / 5    | 5 / 4 / 6    | 5 / 3 / 6    |
| UTD-MHAD    | Harmless change (should not alarm) | 11 / 4 / 6   | 6 / 4 / 6    | 4 / 4 / 5    | 5 / 3 / 6    |
| UTD-MHAD    | Cross-person, other activity       | 63 / 51 / 59 | 25 / 22 / 28 | 33 / 31 / 40 | 35 / 33 / 43 |
| UTD-MHAD    | Cross-person, same activity        | 10 / 6 / 8   | 5 / 5 / 6    | 5 / 4 / 6    | 6 / 5 / 7    |
| UTD-MHAD    | Adaptive bench: random candidate   | 63 / 50 / 59 | 25 / 21 / 28 | 35 / 32 / 41 | 34 / 30 / 41 |
| UTD-MHAD    | Adaptive bench: attacker's best    | 33 / 23 / 28 | 10 / 9 / 12  | 20 / 19 / 26 | 17 / 15 / 21 |
| UTD-MHAD    | Fault: drift                       | 11 / 4 / 6   | 6 / 5 / 6    | 5 / 4 / 6    | 5 / 4 / 6    |
| UTD-MHAD    | Fault: gap                         | 17 / 10 / 13 | 10 / 8 / 11  | 8 / 7 / 10   | 9 / 7 / 11   |
| UTD-MHAD    | Fault: saturation                  | 21 / 12 / 16 | 7 / 5 / 7    | 8 / 7 / 10   | 8 / 7 / 10   |
| UTD-MHAD    | Fault: stuck                       | 29 / 19 / 23 | 15 / 12 / 16 | 14 / 13 / 18 | 14 / 12 / 17 |
| MMAct       | Lie: same person, other activity   | 74 / 66 / 72 | 17 / 12 / 16 | 28 / 24 / 29 | 26 / 21 / 26 |
| MMAct       | Replay: same person, same activity | 13 / 6 / 7   | 6 / 4 / 5    | 6 / 4 / 5    | 5 / 4 / 5    |
| MMAct       | Harmless change (should not alarm) | 12 / 5 / 5   | 6 / 3 / 5    | 6 / 4 / 5    | 5 / 4 / 5    |
| MMAct       | Cross-person, other activity       | 74 / 66 / 72 | 17 / 12 / 17 | 28 / 24 / 29 | 25 / 21 / 26 |
| MMAct       | Cross-person, same activity        | 12 / 8 / 10  | 6 / 4 / 5    | 6 / 5 / 6    | 6 / 5 / 6    |
| MMAct       | Adaptive bench: random candidate   | 74 / 66 / 72 | 17 / 12 / 16 | 28 / 24 / 29 | 26 / 21 / 26 |
| MMAct       | Adaptive bench: attacker's best    | 46 / 37 / 42 | 6 / 4 / 6    | 29 / 25 / 29 | 19 / 16 / 19 |
| MMAct       | Fault: drift                       | 13 / 6 / 7   | 6 / 4 / 5    | 6 / 5 / 5    | 6 / 5 / 5    |
| MMAct       | Fault: gap                         | 16 / 9 / 11  | 8 / 5 / 7    | 7 / 6 / 7    | 7 / 6 / 7    |
| MMAct       | Fault: saturation                  | 17 / 10 / 12 | 12 / 9 / 12  | 10 / 8 / 9   | 10 / 9 / 10  |
| MMAct       | Fault: time shift                  | 12 / 5 / 6   | 6 / 4 / 5    | 6 / 5 / 5    | 6 / 5 / 5    |
| MMAct       | Fault: stuck                       | 31 / 23 / 26 | 11 / 8 / 11  | 11 / 9 / 10  | 10 / 8 / 10  |
| MMAct       | nw_fill                            | 73 / 59 / 73 | 33 / 23 / 34 | 26 / 15 / 26 | 16 / 11 / 14 |
| MMAct       | nw_zero                            | 72 / 52 / 69 | 25 / 21 / 25 | 5 / 2 / 5    | 9 / 7 / 9    |
| MMAct       | r_fill                             | 74 / 59 / 71 | 33 / 25 / 33 | 28 / 15 / 27 | 16 / 11 / 16 |
| MMAct       | r_zero                             | 74 / 57 / 71 | 24 / 18 / 24 | 6 / 3 / 5    | 6 / 4 / 6    |
| WearGait-PD | Lie: same person, other activity   | 96 / 94 / 96 | 17 / 15 / 16 | 80 / 74 / 80 | 78 / 70 / 76 |
| WearGait-PD | Replay: same person, same activity | 12 / 14 / 12 | 6 / 4 / 5    | 6 / 5 / 6    | 7 / 5 / 6    |
| WearGait-PD | Harmless change (should not alarm) | 6 / 5 / 5    | 6 / 4 / 5    | 5 / 4 / 5    | 6 / 4 / 5    |
| WearGait-PD | Cross-person, other activity       | 96 / 95 / 96 | 17 / 16 / 16 | 80 / 75 / 80 | 78 / 70 / 76 |
| WearGait-PD | Cross-person, same activity        | 15 / 19 / 15 | 5 / 5 / 5    | 7 / 6 / 7    | 7 / 6 / 7    |
| WearGait-PD | Adaptive bench: random candidate   | 96 / 94 / 96 | 17 / 15 / 16 | 80 / 74 / 80 | 78 / 70 / 76 |
| WearGait-PD | Adaptive bench: attacker's best    | 80 / 77 / 80 | 8 / 7 / 7    | 43 / 39 / 43 | 52 / 46 / 50 |
| WearGait-PD | Fault: drift                       | 9 / 8 / 8    | 6 / 5 / 6    | 7 / 6 / 6    | 7 / 6 / 6    |
| WearGait-PD | Fault: gap                         | 8 / 8 / 8    | 6 / 5 / 6    | 6 / 5 / 6    | 7 / 5 / 6    |
| WearGait-PD | Fault: saturation                  | 5 / 4 / 5    | 6 / 4 / 5    | 5 / 4 / 5    | 6 / 4 / 5    |
| WearGait-PD | Fault: time shift                  | 8 / 8 / 8    | 6 / 5 / 6    | 6 / 5 / 6    | 7 / 5 / 6    |
| WearGait-PD | Fault: stuck                       | 23 / 23 / 23 | 9 / 7 / 8    | 14 / 12 / 14 | 15 / 13 / 14 |
| WearGait-PD | io_fill                            | 35 / 35 / 34 | 13 / 11 / 13 | 26 / 24 / 26 | 27 / 24 / 26 |
| WearGait-PD | io_part                            | 11 / 12 / 11 | 8 / 6 / 7    | 8 / 7 / 8    | 9 / 8 / 8    |
| WearGait-PD | r_fill                             | 65 / 66 / 65 | 13 / 12 / 13 | 57 / 53 / 57 | 56 / 50 / 54 |
| WearGait-PD | rd_fill                            | 11 / 12 / 10 | 8 / 7 / 8    | 11 / 12 / 10 | 10 / 9 / 10  |

## T05b_attack_success: Attack success at matched 5% false alarms (answer changed and no alarm)

| Dataset     | Adaptive bench   | REV3 | confidence | TMC  | ECML |
|-------------|------------------|------|------------|------|------|
| UTD-MHAD    | random candidate | 12.5 | 20.7       | 11.7 | 14.0 |
| UTD-MHAD    | attacker's best  | 40.4 | 53.8       | 21.3 | 22.4 |
| MMAct       | random candidate | 9.7  | 31.0       | 19.2 | 21.8 |
| MMAct       | attacker's best  | 36.1 | 65.4       | 29.1 | 29.6 |
| WearGait-PD | random candidate | 0.6  | 24.5       | 3.7  | 6.3  |
| WearGait-PD | attacker's best  | 3.6  | 35.1       | 5.3  | 8.9  |

## T06_rev3_on_tmc: REV3 fitted on TMC's answers, against REV3 on B4 and TMC alone (amendment 2)

Alarm at alpha = 0.05. Matched = 5% false alarms on clean clips (comparison only, not deployable). The attacker picks against the system shown. Last four columns: accuracy on attacked clips, TMC alone and after REV3 use / drop.

| Dataset     | System      | Clean false alarms (enrol) % | Lies caught (enrol) % | Lies caught (matched) % | Alarms on attacker's picks % | Attack success % | Attack success (enrol) % | Random pick: TMC % | Random pick: after use / drop % | Best pick: TMC % | Best pick: after use / drop % |
|-------------|-------------|------------------------------|-----------------------|-------------------------|------------------------------|------------------|--------------------------|--------------------|---------------------------------|------------------|-------------------------------|
| UTD-MHAD    | REV3 on TMC | 3.9                          | 46.5                  | 57.0                    | 18.6                         | 29.9             | 32.2                     | 74.8               | 76.8                            | 59.0             | 64.4                          |
| UTD-MHAD    | REV3        | 4.1                          | 49.5                  | 58.6                    | 28.1                         | 40.4             | 45.2                     | --                 | --                              | --               | --                            |
| UTD-MHAD    | TMC alone   | 3.8                          | 32.3                  | 41.2                    | 25.7                         | 21.3             | 24.8                     | --                 | --                              | --               | --                            |
| MMAct       | REV3 on TMC | 4.4                          | 65.7                  | 72.1                    | 39.7                         | 27.8             | 31.3                     | 64.0               | 74.9                            | 42.1             | 63.1                          |
| MMAct       | REV3        | 4.4                          | 66.2                  | 71.7                    | 41.9                         | 36.1             | 40.3                     | --                 | --                              | --               | --                            |
| MMAct       | TMC alone   | 4.3                          | 24.4                  | 28.8                    | 29.1                         | 29.1             | 32.6                     | --                 | --                              | --               | --                            |
| WearGait-PD | REV3 on TMC | 4.3                          | 94.3                  | 95.9                    | 79.0                         | 2.3              | 3.5                      | 83.2               | 93.9                            | 77.9             | 90.0                          |
| WearGait-PD | REV3        | 4.5                          | 94.5                  | 95.9                    | 79.9                         | 3.6              | 5.3                      | --                 | --                              | --               | --                            |
| WearGait-PD | TMC alone   | 4.2                          | 74.3                  | 80.3                    | 42.7                         | 5.3              | 7.7                      | --                 | --                              | --               | --                            |

## T07_naming: Naming the tampered sensor with a guarantee: pair tests on the sensors (plan B.2)

Holm over the sensor pairs is the planned rule; the unadjusted rule is post hoc (amendment 4). REV3's forced naming (always names one sensor), for comparison: UTD-MHAD 82.2%, MMAct 86.0%, WearGait-PD 97.7%.

| Dataset     | Pair-test rule        | Calibration | alpha | Clean: any sensor named % | Lies: right % | Lies: wrong (honest sensor blamed) % | Lies: none named % | Cross-person: right % | Cross-person: wrong % |
|-------------|-----------------------|-------------|-------|---------------------------|---------------|--------------------------------------|--------------------|-----------------------|-----------------------|
| UTD-MHAD    | Holm                  | validation  | 0.05  | 2.7                       | 32.2          | 1.9                                  | 65.8               | 33.0                  | 1.9                   |
| UTD-MHAD    | Holm                  | validation  | 0.10  | 5.0                       | 42.4          | 2.5                                  | 55.1               | 43.7                  | 2.3                   |
| UTD-MHAD    | Holm                  | validation  | 0.20  | 9.1                       | 47.8          | 2.6                                  | 49.5               | 49.6                  | 2.5                   |
| UTD-MHAD    | Holm                  | enrolment   | 0.05  | 0.0                       | 0.0           | 0.0                                  | 100.0              | 0.0                   | 0.0                   |
| UTD-MHAD    | Holm                  | enrolment   | 0.10  | 1.5                       | 34.9          | 1.5                                  | 63.6               | 37.4                  | 1.2                   |
| UTD-MHAD    | Holm                  | enrolment   | 0.20  | 4.4                       | 44.6          | 2.2                                  | 53.2               | 47.2                  | 1.3                   |
| MMAct       | Holm                  | validation  | 0.05  | 4.6                       | 46.8          | 1.3                                  | 51.9               | 46.8                  | 1.0                   |
| MMAct       | Holm                  | validation  | 0.10  | 7.0                       | 53.6          | 1.6                                  | 44.8               | 53.5                  | 1.2                   |
| MMAct       | Holm                  | validation  | 0.20  | 9.9                       | 55.9          | 1.5                                  | 42.6               | 56.1                  | 1.3                   |
| MMAct       | Holm                  | enrolment   | 0.05  | 0.0                       | 0.0           | 0.0                                  | 100.0              | 0.0                   | 0.0                   |
| MMAct       | Holm                  | enrolment   | 0.10  | 2.3                       | 47.2          | 0.8                                  | 52.0               | 47.6                  | 0.8                   |
| MMAct       | Holm                  | enrolment   | 0.20  | 6.2                       | 55.6          | 1.5                                  | 42.9               | 56.2                  | 1.3                   |
| WearGait-PD | Holm                  | validation  | 0.05  | 2.0                       | 88.1          | 0.4                                  | 11.5               | 88.4                  | 0.3                   |
| WearGait-PD | Holm                  | validation  | 0.10  | 4.2                       | 85.8          | 0.5                                  | 13.7               | 86.0                  | 0.4                   |
| WearGait-PD | Holm                  | validation  | 0.20  | 8.3                       | 77.6          | 0.5                                  | 21.9               | 77.7                  | 0.4                   |
| WearGait-PD | Holm                  | enrolment   | 0.05  | 0.0                       | 0.0           | 0.0                                  | 100.0              | 0.0                   | 0.0                   |
| WearGait-PD | Holm                  | enrolment   | 0.10  | 2.3                       | 84.4          | 0.3                                  | 15.3               | 84.8                  | 0.3                   |
| WearGait-PD | Holm                  | enrolment   | 0.20  | 6.5                       | 77.4          | 0.5                                  | 22.1               | 77.8                  | 0.4                   |
| UTD-MHAD    | unadjusted (post hoc) | validation  | 0.05  | 5.9                       | 45.7          | 3.8                                  | 50.4               | 47.1                  | 3.8                   |
| UTD-MHAD    | unadjusted (post hoc) | validation  | 0.10  | 11.4                      | 54.9          | 4.7                                  | 40.3               | 56.4                  | 4.5                   |
| UTD-MHAD    | unadjusted (post hoc) | validation  | 0.20  | 21.2                      | 59.4          | 5.1                                  | 35.5               | 60.3                  | 5.2                   |
| UTD-MHAD    | unadjusted (post hoc) | enrolment   | 0.05  | 2.5                       | 37.3          | 2.1                                  | 60.6               | 39.8                  | 1.9                   |
| UTD-MHAD    | unadjusted (post hoc) | enrolment   | 0.10  | 5.9                       | 49.7          | 3.8                                  | 46.5               | 53.3                  | 3.4                   |
| UTD-MHAD    | unadjusted (post hoc) | enrolment   | 0.20  | 14.4                      | 59.1          | 5.2                                  | 35.7               | 61.6                  | 3.6                   |
| MMAct       | unadjusted (post hoc) | validation  | 0.05  | 8.0                       | 57.4          | 2.5                                  | 40.1               | 57.3                  | 2.0                   |
| MMAct       | unadjusted (post hoc) | validation  | 0.10  | 12.8                      | 63.3          | 2.9                                  | 33.8               | 63.2                  | 2.5                   |
| MMAct       | unadjusted (post hoc) | validation  | 0.20  | 19.8                      | 63.9          | 3.2                                  | 32.9               | 64.4                  | 3.1                   |
| MMAct       | unadjusted (post hoc) | enrolment   | 0.05  | 2.9                       | 51.4          | 1.6                                  | 47.0               | 51.7                  | 1.5                   |
| MMAct       | unadjusted (post hoc) | enrolment   | 0.10  | 7.8                       | 62.2          | 2.7                                  | 35.0               | 62.8                  | 2.4                   |
| MMAct       | unadjusted (post hoc) | enrolment   | 0.20  | 16.9                      | 65.5          | 3.9                                  | 30.6               | 66.3                  | 3.4                   |
| WearGait-PD | unadjusted (post hoc) | validation  | 0.05  | 4.9                       | 90.9          | 0.7                                  | 8.4                | 91.1                  | 0.7                   |
| WearGait-PD | unadjusted (post hoc) | validation  | 0.10  | 11.1                      | 87.3          | 0.9                                  | 11.7               | 87.4                  | 0.8                   |
| WearGait-PD | unadjusted (post hoc) | validation  | 0.20  | 19.7                      | 78.3          | 0.7                                  | 21.0               | 78.3                  | 0.6                   |
| WearGait-PD | unadjusted (post hoc) | enrolment   | 0.05  | 3.2                       | 89.9          | 0.5                                  | 9.6                | 90.4                  | 0.5                   |
| WearGait-PD | unadjusted (post hoc) | enrolment   | 0.10  | 8.8                       | 86.7          | 0.8                                  | 12.5               | 87.2                  | 0.7                   |
| WearGait-PD | unadjusted (post hoc) | enrolment   | 0.20  | 16.8                      | 78.5          | 0.9                                  | 20.6               | 78.8                  | 0.8                   |

## T08_certified_abstain: Learn-then-Test: use / drop / abstain with a certified error rate (plan B.3)

Valid = share of random calibration / test draws whose test error among answered clips is at most eps. Risk = mean test error among answered clips (REV3).

| Dataset     | eps  | Calibration         | REV3 valid % | REV3 answered % | REV3 risk % | Confidence valid % | Confidence answered % | TMC valid % | TMC answered % | ECML valid % | ECML answered % |
|-------------|------|---------------------|--------------|-----------------|-------------|--------------------|-----------------------|-------------|----------------|--------------|-----------------|
| UTD-MHAD    | 0.05 | validation          | 79.2         | 56.5            | 3.2         | 93.1               | 54.7                  | 80.2        | 64.7           | 80.8         | 61.2            |
| UTD-MHAD    | 0.05 | enrolment, 50 clips | 85.3         | 52.2            | 1.9         | 85.8               | 50.1                  | 86.3        | 58.7           | 85.5         | 54.4            |
| UTD-MHAD    | 0.05 | enrolment, half     | 87.9         | 51.4            | 1.8         | 88.8               | 48.6                  | 88.8        | 57.9           | 88.1         | 53.6            |
| UTD-MHAD    | 0.10 | validation          | 67.1         | 77.9            | 7.8         | 86.1               | 78.2                  | 73.6        | 83.2           | 75.6         | 78.1            |
| UTD-MHAD    | 0.10 | enrolment, 50 clips | 92.3         | 63.1            | 3.8         | 92.2               | 68.1                  | 92.6        | 71.3           | 92.2         | 65.9            |
| UTD-MHAD    | 0.10 | enrolment, half     | 94.6         | 62.0            | 3.6         | 94.4               | 66.6                  | 94.7        | 70.4           | 94.4         | 65.0            |
| UTD-MHAD    | 0.15 | validation          | 75.1         | 94.4            | 11.9        | 83.8               | 90.1                  | 88.9        | 95.0           | 82.2         | 91.0            |
| UTD-MHAD    | 0.15 | enrolment, 50 clips | 96.5         | 70.7            | 5.5         | 96.1               | 77.8                  | 96.9        | 79.2           | 96.0         | 73.5            |
| UTD-MHAD    | 0.15 | enrolment, half     | 95.0         | 75.7            | 6.8         | 95.1               | 82.5                  | 96.3        | 83.8           | 95.8         | 78.2            |
| MMAct       | 0.05 | validation          | 63.8         | 51.7            | 4.4         | 84.6               | 54.2                  | 71.8        | 61.2           | 69.8         | 57.8            |
| MMAct       | 0.05 | enrolment, 50 clips | 91.3         | 34.0            | 2.0         | 91.9               | 35.6                  | 92.2        | 48.1           | 91.8         | 42.7            |
| MMAct       | 0.05 | enrolment, half     | 93.8         | 40.1            | 2.4         | 93.9               | 45.7                  | 93.9        | 54.7           | 94.2         | 50.6            |
| MMAct       | 0.10 | validation          | 52.5         | 77.9            | 10.4        | 73.9               | 74.9                  | 63.3        | 76.0           | 64.0         | 73.0            |
| MMAct       | 0.10 | enrolment, 50 clips | 96.7         | 47.7            | 3.9         | 96.1               | 52.9                  | 96.3        | 60.0           | 96.5         | 56.0            |
| MMAct       | 0.10 | enrolment, half     | 92.5         | 62.0            | 6.4         | 92.4               | 68.3                  | 92.8        | 70.5           | 92.3         | 67.1            |
| MMAct       | 0.15 | validation          | 60.9         | 92.7            | 14.4        | 67.3               | 86.9                  | 61.8        | 87.7           | 63.4         | 85.2            |
| MMAct       | 0.15 | enrolment, 50 clips | 98.9         | 58.0            | 5.8         | 98.2               | 63.6                  | 98.6        | 67.6           | 98.3         | 64.1            |
| MMAct       | 0.15 | enrolment, half     | 94.3         | 78.8            | 10.1        | 92.4               | 80.4                  | 93.5        | 81.3           | 92.7         | 78.3            |
| WearGait-PD | 0.05 | validation          | 81.8         | 94.9            | 3.5         | 65.2               | 67.9                  | 75.1        | 86.8           | 76.7         | 86.2            |
| WearGait-PD | 0.05 | enrolment, 50 clips | 97.1         | 70.4            | 1.3         | 90.7               | 31.2                  | 95.0        | 67.1           | 95.1         | 64.3            |
| WearGait-PD | 0.05 | enrolment, half     | 97.8         | 67.5            | 1.1         | 95.1               | 26.1                  | 96.8        | 64.0           | 96.8         | 60.6            |
| WearGait-PD | 0.10 | validation          | 92.9         | 100.0           | 3.8         | 70.0               | 93.6                  | 90.9        | 98.8           | 89.9         | 98.5            |
| WearGait-PD | 0.10 | enrolment, 50 clips | 99.5         | 86.9            | 2.1         | 95.4               | 54.6                  | 99.1        | 82.9           | 99.2         | 81.4            |
| WearGait-PD | 0.10 | enrolment, half     | 99.1         | 91.4            | 2.4         | 94.5               | 62.8                  | 98.5        | 87.6           | 98.6         | 86.6            |
| WearGait-PD | 0.15 | validation          | 96.5         | 100.0           | 3.8         | 87.5               | 99.7                  | 96.1        | 100.0          | 95.7         | 100.0           |
| WearGait-PD | 0.15 | enrolment, 50 clips | 99.9         | 92.8            | 2.5         | 98.8               | 70.9                  | 99.9        | 90.1           | 99.8         | 89.2            |
| WearGait-PD | 0.15 | enrolment, half     | 99.6         | 96.9            | 3.0         | 96.2               | 86.2                  | 99.5        | 95.9           | 99.4         | 95.4            |

## T09_setup_size: The three guarantees against the number of clean setup clips per person, n_E (amendment 6)

REV3; alpha = eps = 0.10. Only sizes at which enough people have that many clips are reported (as graded).

| Dataset     | n_E | B.1 false alarms % | B.1 lies detected % | B.2 unadjusted: right % | B.2 unadjusted: wrong % | B.2 Holm: right % | B.2 Holm: wrong % | B.3 within eps % | B.3 answered % | B.3 risk % |
|-------------|-----|--------------------|---------------------|-------------------------|-------------------------|-------------------|-------------------|------------------|----------------|------------|
| UTD-MHAD    | 10  | 8.9                | 60.6                | 44.0                    | 3.4                     | 0.0               | 0.0               | 100.0            | 0.0            | 0.0        |
| UTD-MHAD    | 20  | 9.6                | 64.8                | 48.6                    | 3.7                     | 0.0               | 0.0               | 100.0            | 0.0            | 0.0        |
| UTD-MHAD    | 30  | 9.6                | 66.1                | 50.2                    | 3.8                     | 31.5              | 1.0               | 95.0             | 57.9           | 3.0        |
| UTD-MHAD    | 40  | 9.7                | 66.6                | 51.0                    | 3.9                     | 37.2              | 1.5               | 97.6             | 54.0           | 2.3        |
| UTD-MHAD    | 50  | 9.9                | 67.2                | 51.5                    | 3.9                     | 34.7              | 1.2               | 93.2             | 63.0           | 3.8        |
| MMAct       | 10  | 8.9                | 72.3                | 54.7                    | 2.7                     | 0.0               | 0.0               | 100.0            | 0.0            | 0.0        |
| MMAct       | 20  | 9.2                | 76.3                | 59.7                    | 2.8                     | 0.0               | 0.0               | 100.0            | 0.0            | 0.0        |
| MMAct       | 30  | 9.4                | 77.9                | 61.6                    | 2.8                     | 41.6              | 0.7               | 95.8             | 41.6           | 3.2        |
| MMAct       | 40  | 9.5                | 78.6                | 62.4                    | 2.8                     | 49.0              | 1.0               | 98.6             | 36.8           | 2.4        |
| MMAct       | 50  | 9.6                | 79.1                | 62.9                    | 2.8                     | 46.2              | 0.8               | 96.6             | 47.5           | 3.9        |
| MMAct       | 75  | 9.2                | 78.8                | 62.9                    | 2.7                     | 49.3              | 0.9               | 97.9             | 48.5           | 3.9        |
| MMAct       | 100 | 9.8                | 80.0                | 63.8                    | 2.8                     | 52.8              | 1.1               | 96.8             | 54.3           | 4.9        |
| MMAct       | 150 | 9.9                | 80.0                | 64.0                    | 2.8                     | 52.7              | 1.0               | 94.8             | 59.1           | 5.9        |
| MMAct       | 200 | 9.9                | 79.4                | 63.3                    | 2.9                     | 52.5              | 1.1               | 92.7             | 62.8           | 6.4        |
| WearGait-PD | 10  | 9.0                | 95.3                | 86.0                    | 0.7                     | 0.0               | 0.0               | 100.0            | 0.0            | 0.0        |
| WearGait-PD | 20  | 9.4                | 96.2                | 86.7                    | 0.8                     | 0.0               | 0.0               | 100.0            | 0.0            | 0.0        |
| WearGait-PD | 30  | 9.7                | 96.5                | 86.8                    | 0.8                     | 83.1              | 0.2               | 99.6             | 79.8           | 1.7        |
| WearGait-PD | 40  | 9.7                | 96.6                | 86.9                    | 0.8                     | 84.8              | 0.4               | 99.8             | 75.9           | 1.5        |
| WearGait-PD | 50  | 9.8                | 96.6                | 86.9                    | 0.8                     | 84.2              | 0.3               | 99.5             | 86.8           | 2.1        |

## T10_monitoring: Continuous monitoring with a conformal test martingale, alpha = 0.05 (amendment 7)

Streams of a person's clips in random order unless stated; the attack starts at a random point. Per-clip alarm = the B.1 alarm at alpha 0.05 applied to every clip of the stream. Median delay counts undetected streams as never detected ('never' when half or more are not detected).

| Dataset     | System     | Clean: any false alarm % | Per-clip alarm: any false alarm % | Clean, recording order: any false alarm % | Lie: detected within 10 clips % | Lie: median delay (clips) | Cross-person: within 10 % | Cross-person: median delay | Stuck sensor (level 3): within 10 % | Stuck: median delay |
|-------------|------------|--------------------------|-----------------------------------|-------------------------------------------|---------------------------------|---------------------------|---------------------------|----------------------------|-------------------------------------|---------------------|
| UTD-MHAD    | REV3       | 0.7                      | 80.9                              | --                                        | 51.7                            | 10                        | 51.2                      | 10                         | 45.5                                | 11                  |
| UTD-MHAD    | confidence | 0.8                      | 77.7                              | --                                        | 8.0                             | never                     | 9.8                       | never                      | 15.8                                | 32                  |
| UTD-MHAD    | TMC        | 0.7                      | 78.8                              | --                                        | 25.9                            | 17                        | 24.9                      | 17                         | 20.3                                | 21                  |
| UTD-MHAD    | ECML       | 0.8                      | 78.8                              | --                                        | 25.5                            | 17                        | 29.4                      | 17                         | 25.7                                | 22                  |
| MMAct       | REV3       | 0.9                      | 98.7                              | --                                        | 77.1                            | 7                         | 79.1                      | 7                          | 53.1                                | 10                  |
| MMAct       | confidence | 1.0                      | 98.5                              | --                                        | 0.7                             | never                     | 0.8                       | 142                        | 2.2                                 | never               |
| MMAct       | TMC        | 1.0                      | 98.5                              | --                                        | 5.9                             | 30                        | 5.7                       | 31                         | 3.7                                 | never               |
| MMAct       | ECML       | 1.0                      | 99.0                              | --                                        | 4.3                             | 36                        | 4.4                       | 37                         | 4.0                                 | never               |
| WearGait-PD | REV3       | 0.9                      | 91.7                              | 29.8                                      | 98.1                            | 5                         | 98.6                      | 5                          | 52.0                                | 10                  |
| WearGait-PD | confidence | 0.9                      | 91.6                              | 17.5                                      | 3.1                             | never                     | 3.9                       | never                      | 2.0                                 | never               |
| WearGait-PD | TMC        | 1.0                      | 91.8                              | 37.3                                      | 84.8                            | 7                         | 86.2                      | 7                          | 8.0                                 | 29                  |
| WearGait-PD | ECML       | 0.9                      | 91.6                              | 34.5                                      | 80.3                            | 7                         | 80.5                      | 7                          | 8.6                                 | 29                  |

## T11_spacing: WearGait-PD monitoring with clips spaced g seconds apart (amendment 11, post hoc)

Post hoc: chosen after the recording-order result of T10. Random order, same length = the same streams shuffled, as a control. Streams shorter than 30 clips are left out. Clean streams = number of streams summed over folds (stored, not printed by the scorer). Guideline from the pre-set decision rule: space monitored clips at least 4 s apart.

| System     | Spacing g | Stream                    | Clean streams | False alarms alpha 0.05 % | False alarms alpha 0.10 % | Lie detected within 10 clips % | Early false alarm on lie streams % |
|------------|-----------|---------------------------|---------------|---------------------------|---------------------------|--------------------------------|------------------------------------|
| REV3       | 1 s       | recording order           | 104400        | 29.8                      | 35.8                      | 91.1                           | 8.1                                |
| REV3       | 2 s       | recording order           | 104400        | 7.3                       | 10.9                      | 96.2                           | 2.8                                |
| REV3       | 2 s       | random order, same length | 104400        | 0.9                       | 1.8                       | 97.9                           | 0.8                                |
| REV3       | 4 s       | recording order           | 103098        | 1.4                       | 2.7                       | 97.7                           | 1.1                                |
| REV3       | 4 s       | random order, same length | 103098        | 0.9                       | 1.7                       | 97.7                           | 0.7                                |
| REV3       | 8 s       | recording order           | 62910         | 1.5                       | 2.7                       | 97.4                           | 1.4                                |
| REV3       | 8 s       | random order, same length | 62910         | 0.9                       | 1.7                       | 98.0                           | 0.6                                |
| confidence | 1 s       | recording order           | 104400        | 17.5                      | 22.3                      | 7.6                            | 6.7                                |
| confidence | 2 s       | recording order           | 104400        | 4.6                       | 7.6                       | 6.4                            | 2.8                                |
| confidence | 2 s       | random order, same length | 104400        | 0.9                       | 1.8                       | 3.2                            | 0.8                                |
| confidence | 4 s       | recording order           | 103098        | 2.3                       | 4.3                       | 6.8                            | 2.1                                |
| confidence | 4 s       | random order, same length | 103098        | 0.8                       | 1.7                       | 4.1                            | 0.7                                |
| confidence | 8 s       | recording order           | 62910         | 4.6                       | 7.6                       | 7.8                            | 4.5                                |
| confidence | 8 s       | random order, same length | 62910         | 0.8                       | 1.7                       | 5.0                            | 0.6                                |
| TMC        | 1 s       | recording order           | 104400        | 37.3                      | 43.7                      | 82.0                           | 5.8                                |
| TMC        | 2 s       | recording order           | 104400        | 10.3                      | 14.5                      | 83.0                           | 2.2                                |
| TMC        | 2 s       | random order, same length | 104400        | 0.9                       | 1.8                       | 83.8                           | 0.8                                |
| TMC        | 4 s       | recording order           | 103098        | 1.6                       | 3.2                       | 81.6                           | 1.1                                |
| TMC        | 4 s       | random order, same length | 103098        | 0.9                       | 1.7                       | 82.9                           | 0.7                                |
| TMC        | 8 s       | recording order           | 62910         | 1.5                       | 2.9                       | 82.5                           | 1.4                                |
| TMC        | 8 s       | random order, same length | 62910         | 0.8                       | 1.6                       | 83.5                           | 0.6                                |
| ECML       | 1 s       | recording order           | 104400        | 34.5                      | 40.3                      | 79.8                           | 3.6                                |
| ECML       | 2 s       | recording order           | 104400        | 8.4                       | 12.0                      | 78.7                           | 1.2                                |
| ECML       | 2 s       | random order, same length | 104400        | 0.9                       | 1.9                       | 79.1                           | 0.8                                |
| ECML       | 4 s       | recording order           | 103098        | 1.2                       | 2.2                       | 76.6                           | 0.6                                |
| ECML       | 4 s       | random order, same length | 103098        | 0.9                       | 1.8                       | 78.2                           | 0.7                                |
| ECML       | 8 s       | recording order           | 62910         | 1.6                       | 2.8                       | 79.1                           | 1.5                                |
| ECML       | 8 s       | random order, same length | 62910         | 0.8                       | 1.7                       | 79.9                           | 0.6                                |

## T12_cost: Cost per clip on the CPU, one thread (Part C; QMF and PDF from amendment 9)

Median of 1000 timed calls, one CPU thread (all-thread timings were not stable and are not reported). Video network: R(2+1)D-18 features, one view per clip on UTD-MHAD, 3.92 views per clip on MMAct (time per clip; parameters and GMACs per view). WearGait-PD has no video. Parameters and GMACs are stored by the cost scripts but not printed in their logs; the additions' sizes are the sums of their parts, made here.

| Dataset     | Component                                         | Median ms per clip | Parameters (millions) | GMACs per clip |
|-------------|---------------------------------------------------|--------------------|-----------------------|----------------|
| UTD-MHAD    | Main fused model (B4)                             | 0.96               | 0.68                  | 0.0078         |
| UTD-MHAD    | Certificate additions (witnesses, MI, arithmetic) | 3.02               | 3.04                  | 0.0157         |
| UTD-MHAD    | REV3 certificate (main model + additions)         | 3.98               | --                    | --             |
| UTD-MHAD    | REV3 certificate + backup models                  | 4.85               | --                    | --             |
| UTD-MHAD    | TMC alone                                         | 1.39               | 1.49                  | 0.0078         |
| UTD-MHAD    | QMF alone                                         | 1.36               | 1.49                  | 0.0078         |
| UTD-MHAD    | PDF alone                                         | 1.47               | 1.68                  | 0.0080         |
| UTD-MHAD    | Video network, per clip                           | 2027.34            | 31.51                 | 109.5182       |
| UTD-MHAD    | REV3 certificate + video network                  | 2031.32            | --                    | --             |
| MMAct       | Main fused model (B4)                             | 8.81               | 0.87                  | 0.0988         |
| MMAct       | Certificate additions (witnesses, MI, arithmetic) | 13.16              | 3.41                  | 0.1977         |
| MMAct       | Certificate additions, MI cache miss              | 412.23             | --                    | --             |
| MMAct       | REV3 certificate (main model + additions)         | 21.97              | --                    | --             |
| MMAct       | REV3 certificate + backup models                  | 30.64              | --                    | --             |
| MMAct       | TMC alone                                         | 6.33               | 1.67                  | 0.0988         |
| MMAct       | QMF alone                                         | 6.36               | 1.67                  | 0.0988         |
| MMAct       | PDF alone                                         | 6.49               | 1.87                  | 0.0990         |
| MMAct       | Video network, per clip                           | 10719.59           | 31.51                 | 145.0687       |
| MMAct       | REV3 certificate + video network                  | 10741.56           | --                    | --             |
| WearGait-PD | Main fused model (B4)                             | 1.64               | 0.95                  | 0.0234         |
| WearGait-PD | Certificate additions (witnesses, MI, arithmetic) | 4.41               | 3.57                  | 0.0469         |
| WearGait-PD | REV3 certificate (main model + additions)         | 6.04               | --                    | --             |
| WearGait-PD | REV3 certificate + backup models                  | 7.11               | --                    | --             |
| WearGait-PD | TMC alone                                         | 2.03               | 1.75                  | 0.0234         |
| WearGait-PD | QMF alone                                         | 2.05               | 1.75                  | 0.0234         |
| WearGait-PD | PDF alone                                         | 2.14               | 1.95                  | 0.0236         |

## T13_qmf_pdf: QMF and PDF (dynamic late fusion, re-implemented) as baselines (amendment 9)

REV3 row: the certificate on B4, so its 'alone' columns are B4's. Use / drop: each system's own naming rule and drop (QMF, PDF: drop the sensor that least supports the answer). Adaptive: each system attacked against its own score, alarm at alpha 0.05 (validation-calibrated).

| Dataset     | System | Clean accuracy % | Lie AUROC | Cross-person AUROC | Names the tampered sensor % | Lie clips: system alone % | Lie clips: after use / drop % | Clean clips: after use / drop % | Lies caught at matched 5% false alarms % | Adaptive AUROC | Adaptive success % |
|-------------|--------|------------------|-----------|--------------------|-----------------------------|---------------------------|-------------------------------|---------------------------------|------------------------------------------|----------------|--------------------|
| UTD-MHAD    | REV3   | 94.7             | 0.901     | 0.907              | 82.2                        | 60.8                      | 75.7                          | 91.0                            | 58.6                                     | 0.800          | 37.2               |
| UTD-MHAD    | TMC    | 94.6             | 0.827     | 0.826              | 73.6                        | 74.8                      | 74.8                          | 94.6                            | 41.2                                     | 0.704          | 24.2               |
| UTD-MHAD    | ECML   | 92.5             | 0.827     | 0.835              | 69.4                        | 65.3                      | 70.3                          | 92.3                            | 40.6                                     | 0.700          | 25.2               |
| UTD-MHAD    | QMF    | 93.8             | 0.809     | 0.810              | 75.2                        | 74.0                      | 74.2                          | 93.7                            | 32.0                                     | 0.711          | 32.7               |
| UTD-MHAD    | PDF    | 93.5             | 0.818     | 0.822              | 70.9                        | 69.9                      | 70.0                          | 93.4                            | 32.0                                     | 0.719          | 35.8               |
| MMAct       | REV3   | 89.1             | 0.930     | 0.943              | 86.0                        | 54.2                      | 75.5                          | 87.2                            | 71.7                                     | 0.849          | 32.8               |
| MMAct       | TMC    | 88.9             | 0.756     | 0.759              | 61.9                        | 64.0                      | 64.0                          | 88.9                            | 28.8                                     | 0.662          | 29.4               |
| MMAct       | ECML   | 88.2             | 0.736     | 0.738              | 60.9                        | 61.8                      | 61.9                          | 88.2                            | 25.9                                     | 0.594          | 29.8               |
| MMAct       | QMF    | 91.4             | 0.826     | 0.835              | 78.8                        | 75.8                      | 75.9                          | 91.4                            | 27.7                                     | 0.732          | 31.1               |
| MMAct       | PDF    | 91.3             | 0.832     | 0.840              | 73.0                        | 71.1                      | 71.0                          | 91.3                            | 29.6                                     | 0.743          | 32.4               |
| WearGait-PD | REV3   | 96.6             | 0.980     | 0.991              | 97.7                        | 65.9                      | 93.5                          | 96.4                            | 95.9                                     | 0.959          | 3.5                |
| WearGait-PD | TMC    | 96.6             | 0.947     | 0.947              | 89.4                        | 83.2                      | 88.6                          | 96.3                            | 80.3                                     | 0.809          | 5.3                |
| WearGait-PD | ECML   | 96.4             | 0.930     | 0.930              | 87.9                        | 72.5                      | 88.5                          | 96.2                            | 76.4                                     | 0.796          | 7.7                |
| WearGait-PD | QMF    | 96.8             | 0.951     | 0.950              | 91.5                        | 90.0                      | 90.1                          | 96.8                            | 77.1                                     | 0.843          | 10.3               |
| WearGait-PD | PDF    | 96.9             | 0.948     | 0.948              | 84.7                        | 84.0                      | 84.3                          | 96.9                            | 67.2                                     | 0.887          | 5.2                |

## T13b_qmf_pdf_differences: REV3 minus QMF and PDF, paired over units

| Dataset     | Comparison     | Lie AUROC                     | Naming (points)            | Lie clips after use / drop (points) | Clean clips after use / drop (points) | Accuracy at 80% coverage (points) |
|-------------|----------------|-------------------------------|----------------------------|-------------------------------------|---------------------------------------|-----------------------------------|
| UTD-MHAD    | REV3 minus QMF | +0.091 [+0.058, +0.125] 8/8   | +7.1 [+4.1, +10.0] 7/8     | +1.5 [-1.2, +4.2] 5/8               | -2.7 [-5.0, -0.4] 1/8                 | -4.3 [-6.0, -2.5] 0/8             |
| UTD-MHAD    | REV3 minus PDF | +0.082 [+0.057, +0.108] 8/8   | +11.4 [+7.8, +14.9] 8/8    | +5.7 [+2.3, +9.0] 8/8               | -2.4 [-5.8, +1.0] 2/8                 | -2.1 [-4.8, +0.6] 1/8             |
| MMAct       | REV3 minus QMF | +0.103 [+0.093, +0.114] 20/20 | +7.2 [+6.1, +8.3] 20/20    | -0.3 [-2.1, +1.4] 10/20             | -4.2 [-5.4, -2.9] 0/20                | -5.9 [-6.9, -4.9] 0/20            |
| MMAct       | REV3 minus PDF | +0.097 [+0.088, +0.107] 20/20 | +13.0 [+11.7, +14.3] 20/20 | +4.5 [+2.5, +6.5] 17/20             | -4.1 [-5.8, -2.4] 0/20                | -5.9 [-7.0, -4.8] 0/20            |
| WearGait-PD | REV3 minus QMF | +0.029 [+0.019, +0.038] 10/10 | +6.2 [+4.8, +7.5] 10/10    | +3.4 [+2.5, +4.3] 10/10             | -0.4 [-0.7, -0.1] 2/10                | -0.1 [-0.6, +0.4] 6/10            |
| WearGait-PD | REV3 minus PDF | +0.031 [+0.022, +0.041] 10/10 | +12.9 [+11.4, +14.4] 10/10 | +9.3 [+8.2, +10.4] 10/10            | -0.5 [-0.8, -0.2] 2/10                | -1.8 [-2.4, -1.2] 0/10            |

## T14_rev3_on_qmf_pdf: The certificate fitted on QMF's and PDF's answers (amendment 10): lie bench

'REV3 on X' = the REV3 certificate fitted on model X's answers; its 'alone' column is X's accuracy.

| Dataset     | System      | Clean accuracy % | Lie AUROC | Names the tampered sensor % | Lie clips: judged model alone % | Lie clips: after use / drop % | Clean clips: after use / drop % | Accuracy at 80% coverage % |
|-------------|-------------|------------------|-----------|-----------------------------|---------------------------------|-------------------------------|---------------------------------|----------------------------|
| UTD-MHAD    | REV3 on B4  | 94.7             | 0.901     | 82.2                        | 60.8                            | 75.7                          | 91.0                            | 88.5                       |
| UTD-MHAD    | REV3 on TMC | 94.6             | 0.901     | 82.2                        | 74.8                            | 76.8                          | 94.0                            | 90.5                       |
| UTD-MHAD    | QMF alone   | 93.8             | 0.809     | 75.2                        | 74.0                            | 74.2                          | 93.7                            | 92.8                       |
| UTD-MHAD    | REV3 on QMF | 93.8             | 0.900     | 82.2                        | 74.0                            | 76.4                          | 93.0                            | 90.3                       |
| UTD-MHAD    | PDF alone   | 93.5             | 0.818     | 70.9                        | 69.9                            | 70.0                          | 93.4                            | 90.6                       |
| UTD-MHAD    | REV3 on PDF | 93.5             | 0.899     | 82.2                        | 69.9                            | 73.5                          | 92.2                            | 88.8                       |
| MMAct       | REV3 on B4  | 89.1             | 0.930     | 86.0                        | 54.2                            | 75.5                          | 87.2                            | 85.5                       |
| MMAct       | REV3 on TMC | 88.9             | 0.929     | 86.0                        | 64.0                            | 74.9                          | 87.7                            | 85.9                       |
| MMAct       | QMF alone   | 91.4             | 0.826     | 78.8                        | 75.8                            | 75.9                          | 91.4                            | 91.4                       |
| MMAct       | REV3 on QMF | 91.4             | 0.930     | 86.0                        | 75.8                            | 78.9                          | 90.9                            | 89.3                       |
| MMAct       | PDF alone   | 91.3             | 0.832     | 73.0                        | 71.1                            | 71.0                          | 91.3                            | 91.3                       |
| MMAct       | REV3 on PDF | 91.3             | 0.931     | 86.0                        | 71.1                            | 77.2                          | 90.5                            | 88.9                       |
| WearGait-PD | REV3 on B4  | 96.6             | 0.980     | 97.7                        | 65.9                            | 93.5                          | 96.4                            | 95.8                       |
| WearGait-PD | REV3 on TMC | 96.6             | 0.980     | 97.7                        | 83.2                            | 93.9                          | 96.6                            | 96.2                       |
| WearGait-PD | QMF alone   | 96.8             | 0.951     | 91.5                        | 90.0                            | 90.1                          | 96.8                            | 95.9                       |
| WearGait-PD | REV3 on QMF | 96.8             | 0.980     | 97.7                        | 90.0                            | 94.0                          | 96.8                            | 96.3                       |
| WearGait-PD | PDF alone   | 96.9             | 0.948     | 84.7                        | 84.0                            | 84.3                          | 96.9                            | 97.6                       |
| WearGait-PD | REV3 on PDF | 96.9             | 0.981     | 97.7                        | 84.0                            | 93.9                          | 96.8                            | 96.4                       |

## T14b_rev3_on_qmf_pdf_differences: REV3 on QMF and on PDF, paired differences over units

| Dataset     | Comparison                   | Lie AUROC                     | Naming (points)            | Lie clips after use / drop (points) | Clean clips after use / drop (points) | Accuracy at 80% coverage (points) |
|-------------|------------------------------|-------------------------------|----------------------------|-------------------------------------|---------------------------------------|-----------------------------------|
| UTD-MHAD    | REV3 on QMF minus QMF alone  | +0.091 [+0.057, +0.124] 8/8   | +7.1 [+4.1, +10.0] 7/8     | +2.2 [+0.7, +3.7] 8/8               | -0.8 [-1.9, +0.4] 1/8                 | -2.4 [-3.6, -1.2] 0/8             |
| UTD-MHAD    | REV3 on QMF minus REV3 on B4 | -0.001 [-0.004, +0.002] 4/8   | +0.0 [+0.0, +0.0] 0/8      | +0.8 [-0.8, +2.3] 5/8               | +1.9 [-0.6, +4.5] 6/8                 | +1.8 [+0.1, +3.6] 7/8             |
| UTD-MHAD    | REV3 on PDF minus PDF alone  | +0.081 [+0.054, +0.108] 8/8   | +11.4 [+7.8, +14.9] 8/8    | +3.5 [+0.9, +6.0] 6/8               | -1.2 [-2.8, +0.3] 1/8                 | -1.8 [-2.9, -0.7] 0/8             |
| UTD-MHAD    | REV3 on PDF minus REV3 on B4 | -0.002 [-0.005, +0.001] 3/8   | +0.0 [+0.0, +0.0] 0/8      | -2.2 [-4.8, +0.5] 1/8               | +1.1 [-2.4, +4.7] 4/8                 | +0.3 [-2.6, +3.2] 2/8             |
| MMAct       | REV3 on QMF minus QMF alone  | +0.104 [+0.093, +0.115] 20/20 | +7.2 [+6.1, +8.3] 20/20    | +3.0 [+2.2, +3.8] 18/20             | -0.5 [-1.1, +0.1] 7/20                | -2.1 [-2.4, -1.7] 0/20            |
| MMAct       | REV3 on QMF minus REV3 on B4 | +0.001 [-0.000, +0.001] 13/20 | +0.0 [+0.0, +0.0] 0/20     | +3.3 [+2.0, +4.6] 19/20             | +3.7 [+2.7, +4.7] 20/20               | +3.8 [+2.9, +4.8] 20/20           |
| MMAct       | REV3 on PDF minus PDF alone  | +0.099 [+0.090, +0.108] 20/20 | +13.0 [+11.7, +14.3] 20/20 | +6.2 [+4.8, +7.7] 19/20             | -0.8 [-1.7, +0.2] 2/20                | -2.4 [-2.9, -2.0] 0/20            |
| MMAct       | REV3 on PDF minus REV3 on B4 | +0.002 [+0.001, +0.003] 17/20 | +0.0 [+0.0, +0.0] 0/20     | +1.7 [+0.7, +2.7] 17/20             | +3.3 [+2.2, +4.4] 20/20               | +3.5 [+2.6, +4.3] 20/20           |
| WearGait-PD | REV3 on QMF minus QMF alone  | +0.029 [+0.019, +0.038] 10/10 | +6.2 [+4.8, +7.5] 10/10    | +3.9 [+3.1, +4.7] 10/10             | -0.0 [-0.0, +0.0] 6/10                | +0.4 [+0.1, +0.7] 8/10            |
| WearGait-PD | REV3 on QMF minus REV3 on B4 | -0.000 [-0.000, -0.000] 2/10  | +0.0 [+0.0, +0.0] 0/10     | +0.5 [+0.0, +0.9] 9/10              | +0.4 [+0.1, +0.7] 8/10                | +0.5 [+0.2, +0.8] 8/10            |
| WearGait-PD | REV3 on PDF minus PDF alone  | +0.032 [+0.023, +0.042] 10/10 | +12.9 [+11.4, +14.4] 10/10 | +9.7 [+8.5, +10.9] 10/10            | -0.1 [-0.1, -0.0] 1/10                | -1.2 [-1.6, -0.8] 0/10            |
| WearGait-PD | REV3 on PDF minus REV3 on B4 | +0.001 [+0.001, +0.001] 10/10 | +0.0 [+0.0, +0.0] 0/10     | +0.4 [+0.1, +0.8] 7/10              | +0.4 [+0.1, +0.7] 8/10                | +0.6 [+0.4, +0.9] 10/10           |

## T14c_rev3_on_qmf_pdf_alarm: The certificate on QMF and PDF: conformal alarm and the adaptive attacker

Alarm at alpha = 0.05; matched = 5% false alarms on clean clips (comparison only, not deployable); the attacker picks against the system shown. Last four columns: accuracy on attacked clips, judged model alone and after REV3 use / drop.

| Dataset     | System      | Clean false alarms (enrol) % | Lies caught (enrol) % | Lies caught (matched) % | Alarms on attacker's picks % | Attack success % | Attack success (enrol) % | Random pick: alone % | Random pick: after use / drop % | Best pick: alone % | Best pick: after use / drop % |
|-------------|-------------|------------------------------|-----------------------|-------------------------|------------------------------|------------------|--------------------------|----------------------|---------------------------------|--------------------|-------------------------------|
| UTD-MHAD    | REV3 on QMF | 4.2                          | 48.2                  | 55.9                    | 18.9                         | 32.9             | 35.5                     | 74.0                 | 76.4                            | 54.8               | 62.1                          |
| UTD-MHAD    | QMF alone   | 2.3                          | 21.7                  | 32.0                    | 14.9                         | 32.9             | 37.1                     | --                   | --                              | --                 | --                            |
| UTD-MHAD    | REV3 on PDF | 4.1                          | 48.3                  | 56.3                    | 20.8                         | 36.8             | 40.0                     | 69.9                 | 73.5                            | 47.8               | 58.5                          |
| UTD-MHAD    | PDF alone   | 2.5                          | 19.2                  | 32.0                    | 15.9                         | 37.2             | 43.7                     | --                   | --                              | --                 | --                            |
| UTD-MHAD    | REV3 on B4  | 4.1                          | 49.5                  | 58.6                    | 28.1                         | 40.4             | 45.2                     | --                   | --                              | --                 | --                            |
| UTD-MHAD    | REV3 on TMC | 3.9                          | 46.5                  | 57.0                    | 18.6                         | 29.9             | 32.2                     | 74.8                 | 76.8                            | 59.0               | 64.4                          |
| UTD-MHAD    | TMC alone   | 3.8                          | 32.3                  | 41.2                    | 25.7                         | 21.3             | 24.8                     | --                   | --                              | --                 | --                            |
| MMAct       | REV3 on QMF | 4.3                          | 66.1                  | 72.4                    | 33.5                         | 24.1             | 26.8                     | 75.8                 | 78.9                            | 56.2               | 64.4                          |
| MMAct       | QMF alone   | 3.5                          | 20.7                  | 27.7                    | 14.3                         | 32.3             | 35.3                     | --                   | --                              | --                 | --                            |
| MMAct       | REV3 on PDF | 4.5                          | 66.8                  | 72.4                    | 36.4                         | 24.5             | 27.3                     | 71.1                 | 77.2                            | 50.8               | 63.5                          |
| MMAct       | PDF alone   | 3.3                          | 20.6                  | 29.6                    | 16.8                         | 34.0             | 38.9                     | --                   | --                              | --                 | --                            |
| MMAct       | REV3 on B4  | 4.4                          | 66.2                  | 71.7                    | 41.9                         | 36.1             | 40.3                     | --                   | --                              | --                 | --                            |
| MMAct       | REV3 on TMC | 4.4                          | 65.7                  | 72.1                    | 39.7                         | 27.8             | 31.3                     | 64.0                 | 74.9                            | 42.1               | 63.1                          |
| MMAct       | TMC alone   | 4.3                          | 24.4                  | 28.8                    | 29.1                         | 29.1             | 32.6                     | --                   | --                              | --                 | --                            |
| WearGait-PD | REV3 on QMF | 4.5                          | 94.5                  | 95.8                    | 77.8                         | 2.7              | 3.9                      | 90.0                 | 94.0                            | 82.6               | 89.7                          |
| WearGait-PD | QMF alone   | 4.2                          | 70.1                  | 77.1                    | 33.9                         | 10.3             | 11.1                     | --                   | --                              | --                 | --                            |
| WearGait-PD | REV3 on PDF | 4.5                          | 94.3                  | 95.8                    | 79.9                         | 2.3              | 3.5                      | 84.0                 | 93.9                            | 69.4               | 89.9                          |
| WearGait-PD | PDF alone   | 4.3                          | 65.4                  | 67.2                    | 42.0                         | 5.5              | 9.1                      | --                   | --                              | --                 | --                            |
| WearGait-PD | REV3 on B4  | 4.5                          | 94.5                  | 95.9                    | 79.9                         | 3.6              | 5.3                      | --                   | --                              | --                 | --                            |
| WearGait-PD | REV3 on TMC | 4.3                          | 94.3                  | 95.9                    | 79.0                         | 2.3              | 3.5                      | 83.2                 | 93.9                            | 77.9               | 90.0                          |
| WearGait-PD | TMC alone   | 4.2                          | 74.3                  | 80.3                    | 42.7                         | 5.3              | 7.7                      | --                   | --                              | --                 | --                            |

## T15_predictions: Every graded prediction, with its verdict, parsed from the scorers' logs

52 graded lines: 38 held, 14 failed. Failed predictions stay in the paper as failed.

| ID | Source                                  | Post hoc | Prediction and result                                                                                                                                                                                                                                                                                                                                                                                      | Verdict | Log                         |
|----|-----------------------------------------|----------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------|-----------------------------|
| R1 | plan A.6                                | no       | same-activity replay AUROC < 0.65 on every dataset: UTD-MHAD 0.501, MMAct 0.518, WearGait-PD 0.744                                                                                                                                                                                                                                                                                                         | FAILED  | iotj_replay_score.log       |
| R2 | plan A.6                                | no       | answer changed < 10% on every dataset: UTD-MHAD 2.3%, MMAct 5.8%, WearGait-PD 2.1%                                                                                                                                                                                                                                                                                                                         | HELD    | iotj_replay_score.log       |
| X1 | plan A.6                                | no       | cross >= same person, different activity, every dataset: UTD-MHAD 0.907 vs 0.901, MMAct 0.943 vs 0.934, WearGait-PD 0.991 vs 0.991                                                                                                                                                                                                                                                                         | HELD    | iotj_xswap_score.log        |
| X2 | plan A.6                                | no       | cross - same person, same activity >= 0.05 on >= 2 datasets: UTD-MHAD -0.000, MMAct +0.028, WearGait-PD +0.038                                                                                                                                                                                                                                                                                             | FAILED  | iotj_xswap_score.log        |
| A1 | plan A.6, REV3, mean over units         | no       | adaptive AUROC <= random - 0.10 on every dataset: UTD-MHAD 0.901 -> 0.800, MMAct 0.934 -> 0.849, WearGait-PD 0.991 -> 0.959                                                                                                                                                                                                                                                                                | FAILED  | iotj_adapt_score.log        |
| A2 | plan A.6, REV3, mean over units         | no       | adaptive success > random on every dataset: UTD-MHAD 10.1% -> 37.2%, MMAct 8.8% -> 32.8%, WearGait-PD 0.6% -> 3.5%                                                                                                                                                                                                                                                                                         | HELD    | iotj_adapt_score.log        |
| C1 | plan                                    | no       | val, |mean FA - alpha| <= 0.03 at every alpha, every dataset: UTD-MHAD 4.9 7.1 10.5 17.0 26.2; MMAct 4.4 7.0 11.2 16.8 25.9; WearGait-PD 1.3 2.4 5.5 11.2 22.2                                                                                                                                                                                                                                             | FAILED  | iotj_conformal.log          |
| C2 | plan                                    | no       | val, alpha 0.05, some person > 10% on UTD-MHAD and MMAct: UTD-MHAD worst 25.6%, MMAct worst 46.7%, WearGait-PD worst 61.5%                                                                                                                                                                                                                                                                                 | HELD    | iotj_conformal.log          |
| E1 | amendment 1                             | no       | enroll, |mean FA - alpha| <= 0.02 at 0.05/0.10/0.20: UTD-MHAD 4.1 9.0 17.9; MMAct 4.4 10.3 20.1; WearGait-PD 4.5 10.3 19.9                                                                                                                                                                                                                                                                                 | FAILED  | iotj_conformal.log          |
| E2 | amendment 1                             | no       | enroll, alpha 0.05, no person > 15%: UTD-MHAD worst 8.6%, MMAct worst 8.5%, WearGait-PD worst 13.2%                                                                                                                                                                                                                                                                                                        | HELD    | iotj_conformal.log          |
| M1 | amendment 1                             | no       | matched, REV3 catches more lies than TMC / ECML on every dataset: UTD-MHAD ECML 40.6 REV3 58.6 TMC 41.2 confidence 27.5; MMAct ECML_S3 25.9 REV3 71.7 TMC_S3 28.8 confidence 16.3; WearGait-PD ECML_W 76.4 REV3 95.9 TMC_W 80.3 confidence 16.2                                                                                                                                                            | HELD    | iotj_conformal.log          |
| M2 | amendment 1                             | no       | matched, adaptive success lower against REV3 than TMC / ECML on >= 2 datasets: UTD-MHAD ECML 22.4 REV3 40.4 TMC 21.3 confidence 53.8; MMAct ECML_S3 29.6 REV3 36.1 TMC_S3 29.1 confidence 65.4; WearGait-PD ECML_W 8.9 REV3 3.6 TMC_W 5.3 confidence 35.1                                                                                                                                                  | FAILED  | iotj_conformal.log          |
| N1 | amendment 2                             | no       | success vs REV3-on-TMC < vs TMC alone, every dataset: UTD-MHAD 29.9 vs 21.3; MMAct 27.8 vs 29.1; WearGait-PD 2.3 vs 5.3                                                                                                                                                                                                                                                                                    | FAILED  | iotj_adapt_on_tmc.log       |
| N2 | amendment 2                             | no       | lies caught (enroll) REV3-on-TMC > TMC alone, every dataset: UTD-MHAD 46.5 vs 32.3; MMAct 65.7 vs 24.4; WearGait-PD 94.3 vs 74.3                                                                                                                                                                                                                                                                           | HELD    | iotj_adapt_on_tmc.log       |
| N3 | amendment 2                             | no       | success vs REV3-on-TMC < vs REV3, >= 2 datasets: UTD-MHAD 29.9 vs 40.4; MMAct 27.8 vs 36.1; WearGait-PD 2.3 vs 3.6                                                                                                                                                                                                                                                                                         | HELD    | iotj_adapt_on_tmc.log       |
| H1 | plan                                    | no       | val, a=0.05, honest blame <= 7%: UTD-MHAD 1.9%, MMAct 1.3%, WearGait-PD 0.4%                                                                                                                                                                                                                                                                                                                               | HELD    | iotj_naming.log             |
| H2 | plan                                    | no       | named-and-right < REV3 forced naming: UTD-MHAD 32.2 vs 82.2, MMAct 46.8 vs 86.0, WearGait-PD 88.1 vs 97.7                                                                                                                                                                                                                                                                                                  | HELD    | iotj_naming.log             |
| H3 | amendment 3                             | no       | enroll, blame and clean naming <= alpha + 1 point: UTD-MHAD a=0.05: blame 0.0 clean 0.0; UTD-MHAD a=0.10: blame 1.5 clean 1.5; UTD-MHAD a=0.20: blame 2.2 clean 4.4; MMAct a=0.05: blame 0.0 clean 0.0; MMAct a=0.10: blame 0.8 clean 2.3; MMAct a=0.20: blame 1.5 clean 6.2; WearGait-PD a=0.05: blame 0.0 clean 0.0; WearGait-PD a=0.10: blame 0.3 clean 2.3; WearGait-PD a=0.20: blame 0.5 clean 6.5    | HELD    | iotj_naming.log             |
| H4 | amendment 3                             | no       | enroll a=0.10, right >= 50% on >= 2 datasets: UTD-MHAD 34.9%, MMAct 47.2%, WearGait-PD 84.4%                                                                                                                                                                                                                                                                                                               | FAILED  | iotj_naming.log             |
| U1 | amendment 4, POST HOC                   | yes      | enroll, blame and clean naming <= alpha + 1 point: UTD-MHAD a=0.05: blame 2.1 clean 2.5; UTD-MHAD a=0.10: blame 3.8 clean 5.9; UTD-MHAD a=0.20: blame 5.2 clean 14.4; MMAct a=0.05: blame 1.6 clean 2.9; MMAct a=0.10: blame 2.7 clean 7.8; MMAct a=0.20: blame 3.9 clean 16.9; WearGait-PD a=0.05: blame 0.5 clean 3.2; WearGait-PD a=0.10: blame 0.8 clean 8.8; WearGait-PD a=0.20: blame 0.9 clean 16.8 | HELD    | iotj_naming_unadj.log       |
| U2 | amendment 4, POST HOC                   | yes      | enroll, named right >= Holm: UTD-MHAD a=0.05: 37.3 vs Holm 0.0; UTD-MHAD a=0.10: 49.7 vs Holm 34.9; UTD-MHAD a=0.20: 59.1 vs Holm 44.6; MMAct a=0.05: 51.4 vs Holm 0.0; MMAct a=0.10: 62.2 vs Holm 47.2; MMAct a=0.20: 65.5 vs Holm 55.6; WearGait-PD a=0.05: 89.9 vs Holm 0.0; WearGait-PD a=0.10: 86.7 vs Holm 84.4; WearGait-PD a=0.20: 78.5 vs Holm 77.4                                               | HELD    | iotj_naming_unadj.log       |
| L1 | plan                                    | no       | val, eps 0.10, REV3 valid share >= 0.80 on every dataset: UTD-MHAD 67.1%, MMAct 52.5%, WearGait-PD 92.9%                                                                                                                                                                                                                                                                                                   | FAILED  | iotj_ltt.log                |
| L2 | plan                                    | no       | val, eps 0.10, WearGait-PD REV3 answers >= 50%: 100.0%                                                                                                                                                                                                                                                                                                                                                     | HELD    | iotj_ltt.log                |
| L3 | amendment 5                             | no       | enroll_n50, eps 0.10, REV3 valid share >= 0.90 on every dataset: UTD-MHAD 92.3%, MMAct 96.7%, WearGait-PD 99.5%                                                                                                                                                                                                                                                                                            | HELD    | iotj_ltt.log                |
| L3 | amendment 5                             | no       | enroll_half, eps 0.10, REV3 valid share >= 0.90 on every dataset: UTD-MHAD 94.6%, MMAct 92.5%, WearGait-PD 99.1%                                                                                                                                                                                                                                                                                           | HELD    | iotj_ltt.log                |
| L4 | amendment 5                             | no       | enroll_n50, eps 0.10, REV3 answers more than TMC on >= 2 datasets: UTD-MHAD REV3 63.1 vs TMC 71.3; MMAct REV3 47.7 vs TMC_S3 60.0; WearGait-PD REV3 86.9 vs TMC_W 82.9                                                                                                                                                                                                                                     | FAILED  | iotj_ltt.log                |
| L4 | amendment 5                             | no       | enroll_half, eps 0.10, REV3 answers more than TMC on >= 2 datasets: UTD-MHAD REV3 62.0 vs TMC 70.4; MMAct REV3 62.0 vs TMC_S3 70.5; WearGait-PD REV3 91.4 vs TMC_W 87.6                                                                                                                                                                                                                                    | FAILED  | iotj_ltt.log                |
| L5 | amendment 5                             | no       | enroll_n50, eps 0.10, REV3 answers < 50% on every dataset: UTD-MHAD 63.1%, MMAct 47.7%, WearGait-PD 86.9%                                                                                                                                                                                                                                                                                                  | FAILED  | iotj_ltt.log                |
| S1 | amendment 6                             | no       | B.1 REV3 mean clean false alarm <= alpha + 1 point at every reported size: all cells within                                                                                                                                                                                                                                                                                                                | HELD    | iotj_setup.log              |
| S2 | amendment 6                             | no       | B.1 REV3 lie detection at alpha 0.10, n_E 30 within 5 points of n_E 50: UTD-MHAD 66.1 vs 67.2; MMAct 77.9 vs 79.1; WearGait-PD 96.5 vs 96.6                                                                                                                                                                                                                                                                | HELD    | iotj_setup.log              |
| S3 | amendment 6                             | no       | B.2 unadjusted honest-sensor blame <= alpha + 1 point at every reported size: all cells within                                                                                                                                                                                                                                                                                                             | HELD    | iotj_setup.log              |
| S4 | amendment 6                             | no       | B.3 REV3 eps 0.10, every unit's mean realised risk <= eps at every reported size: worst 6.8%                                                                                                                                                                                                                                                                                                               | HELD    | iotj_setup.log              |
| M1 | amendment 7                             | no       | random order, REV3 martingale, any false alarm <= alpha + 1 point: UTD-MHAD a=0.05: 0.7%; UTD-MHAD a=0.10: 2.0%; MMAct a=0.05: 0.9%; MMAct a=0.10: 1.7%; WearGait-PD a=0.05: 0.9%; WearGait-PD a=0.10: 1.9%                                                                                                                                                                                                | HELD    | iotj_monitor.log            |
| M2 | amendment 7                             | no       | per-clip baseline at alpha 0.05, any false alarm >= 80%: UTD-MHAD 80.9%, MMAct 98.7%, WearGait-PD 91.7%                                                                                                                                                                                                                                                                                                    | HELD    | iotj_monitor.log            |
| M3 | amendment 7                             | no       | lie streams, REV3 martingale at alpha 0.05: median delay <= 15 everywhere, WearGait-PD >= 90% within 10: UTD-MHAD median 10, MMAct median 7, WearGait-PD median 5; WearGait-PD within 10 clips 98.1%                                                                                                                                                                                                       | HELD    | iotj_monitor.log            |
| M4 | amendment 7                             | no       | WearGait-PD recording order, REV3 martingale at alpha 0.05, any false alarm > 6%: 29.8%                                                                                                                                                                                                                                                                                                                    | HELD    | iotj_monitor.log            |
| K1 | amendment 8                             | no       | video network > 80% of the REV3 pipeline: UTD-MHAD 99.8%, MMAct 99.8%                                                                                                                                                                                                                                                                                                                                      | HELD    | iotj_cost.log               |
| K2 | amendment 8                             | no       | certificate additions <= 3x the main model: UTD-MHAD 3.14x, MMAct 1.49x, WearGait-PD 2.69x                                                                                                                                                                                                                                                                                                                 | FAILED  | iotj_cost.log               |
| K3 | amendment 8                             | no       | WearGait-PD whole pipeline < 50 ms per clip: 7.1 ms                                                                                                                                                                                                                                                                                                                                                        | HELD    | iotj_cost.log               |
| Q1 | plan amendment 9, section 7             | no       | clean accuracy of QMF and PDF within 3 points of B4 (difference, points): UTD-MHAD QMF -0.8; UTD-MHAD PDF -1.2; MMAct QMF +2.3; MMAct PDF +2.3; WearGait-PD QMF +0.2; WearGait-PD PDF +0.3                                                                                                                                                                                                                 | HELD    | iotj_dynfusion_score.log    |
| Q2 | plan amendment 9, section 7             | no       | REV3 lie AUROC above QMF and PDF, lie bench and cross-person: UTD-MHAD QMF lie 0.901 vs 0.809, cross 0.907 vs 0.810; UTD-MHAD PDF lie 0.901 vs 0.818, cross 0.907 vs 0.822; MMAct QMF lie 0.930 vs 0.826, cross 0.943 vs 0.835; MMAct PDF lie 0.930 vs 0.832, cross 0.943 vs 0.840; WearGait-PD QMF lie 0.980 vs 0.951, cross 0.991 vs 0.950; WearGait-PD PDF lie 0.980 vs 0.948, cross 0.991 vs 0.948     | HELD    | iotj_dynfusion_score.log    |
| Q3 | plan amendment 9, section 7             | no       | matched 5% false alarms, REV3 catches more s_swap lies (REV3 vs method, %): UTD-MHAD QMF 58.6 vs 32.0; UTD-MHAD PDF 58.6 vs 32.0; MMAct QMF 71.7 vs 27.7; MMAct PDF 71.7 vs 29.6; WearGait-PD QMF 95.9 vs 77.1; WearGait-PD PDF 95.9 vs 67.2                                                                                                                                                               | HELD    | iotj_dynfusion_score.log    |
| Q4 | plan amendment 9, section 7             | no       | REV3 names the tampered sensor more often (REV3 vs method, %): UTD-MHAD QMF 82.2 vs 75.2; UTD-MHAD PDF 82.2 vs 70.9; MMAct QMF 86.0 vs 78.8; MMAct PDF 86.0 vs 73.0; WearGait-PD QMF 97.7 vs 91.5; WearGait-PD PDF 97.7 vs 84.7                                                                                                                                                                            | HELD    | iotj_dynfusion_score.log    |
| Q5 | plan amendment 9, section 7             | no       | QMF and PDF keep the right answer on lie clips more often than B4 (%): UTD-MHAD QMF 74.0 vs B4 60.8; UTD-MHAD PDF 69.9 vs B4 60.8; MMAct QMF 75.8 vs B4 54.2; MMAct PDF 71.1 vs B4 54.2; WearGait-PD QMF 90.0 vs B4 65.9; WearGait-PD PDF 84.0 vs B4 65.9                                                                                                                                                  | HELD    | iotj_dynfusion_score.log    |
| O1 | amendment 10                            | no       | lie AUROC, REV3 on QMF > QMF alone, every dataset: UTD-MHAD 0.900 vs 0.809; MMAct 0.930 vs 0.826; WearGait-PD 0.980 vs 0.951                                                                                                                                                                                                                                                                               | HELD    | iotj_on_dynfusion_score.log |
| O2 | amendment 10                            | no       | naming %, REV3 on QMF > QMF alone, every dataset: UTD-MHAD 82.2 vs 75.2; MMAct 86.0 vs 78.8; WearGait-PD 97.7 vs 91.5                                                                                                                                                                                                                                                                                      | HELD    | iotj_on_dynfusion_score.log |
| O3 | amendment 10                            | no       | lie-clip accuracy after use / drop %, REV3 on QMF > QMF alone, every dataset: UTD-MHAD 76.4 vs 74.2; MMAct 78.9 vs 75.9; WearGait-PD 94.0 vs 90.1                                                                                                                                                                                                                                                          | HELD    | iotj_on_dynfusion_score.log |
| O4 | amendment 10                            | no       | clean-clip accuracy after use / drop %, REV3 on QMF > REV3 on B4, every dataset: UTD-MHAD 93.0 vs 91.0; MMAct 90.9 vs 87.2; WearGait-PD 96.8 vs 96.4                                                                                                                                                                                                                                                       | HELD    | iotj_on_dynfusion_score.log |
| O5 | amendment 10                            | no       | adaptive success (matched) %, REV3 on QMF < REV3 on B4, >= 2 datasets: UTD-MHAD 32.9 vs 40.4; MMAct 24.1 vs 36.1; WearGait-PD 2.7 vs 3.6                                                                                                                                                                                                                                                                   | HELD    | iotj_on_dynfusion_score.log |
| O6 | amendment 10                            | no       | adaptive success (matched) %, REV3 on QMF < QMF alone, every dataset: UTD-MHAD 32.9 vs 32.9; MMAct 24.1 vs 32.3; WearGait-PD 2.7 vs 10.3                                                                                                                                                                                                                                                                   | FAILED  | iotj_on_dynfusion_score.log |
| S1 | amendment 11, written before any result | yes      | REV3 recording order, false alarms lower at g = 2 than at g = 1: 7.3% vs 29.8%                                                                                                                                                                                                                                                                                                                             | HELD    | iotj_monitor_spacing.log    |
| S2 | amendment 11, written before any result | yes      | REV3 random order, length-matched, false alarms <= 6% at every g: g=2: 0.9%, g=4: 0.9%, g=8: 0.9%                                                                                                                                                                                                                                                                                                          | HELD    | iotj_monitor_spacing.log    |

## Figures (figures/*.pdf for LaTeX, *.png at 600 dpi)

- F1_alarm_validity (full page width): REV3's clean false-alarm rate against the nominal level alpha, validation- and enrolment-calibrated; small open markers = one unit, lines = mean over units (T4).
- F2_setup_size (full page width): REV3 lie detection and clean false alarms at alpha = 0.10 against the number of clean setup clips per person (T9).
- F3_monitoring_delay (full page width): share of lie streams detected within k clips of the attack's start; martingale, random order, alpha = 0.05; value at 10 clips = T10's 'within 10 clips'.
- F4_spacing (one column, post hoc): WearGait-PD clean streams with a false alarm against the spacing g between monitored clips; recording order, and REV3 on the same streams shuffled (T11).

## Checks

(a) 2749 printed numbers looked for in the scorers' logs: 0 not found. 62 numbers are not printed by any scorer.
(b) 52 graded prediction lines (expected 52): OK.
(c) 43 input files; 0 differ from the manifest.

