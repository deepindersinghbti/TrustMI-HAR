# IoTJ manuscript: writing plan (4 Dec 2026, after the freeze)

Source manuscript: Overleaf "TrustMI_HAR_IEEE_Internet_of_Things_journal" (bare_jrnl_new_sample4.tex), a copy of
the IEEE Sensors Journal version in the IoTJ template (11 pages with the biography placeholder, about 8,800 words).
Results: journal tag journal-results-frozen-v3 (paper/journal/NUMBERS.md) and IoTJ tag iotj-results-frozen
(paper/iotj/NUMBERS.md). Theory: paper/iotj_draft/propositions.tex.

## Decision: edit this version, do not start from an empty template

Keep: the template and preamble, the author block and footnotes, the reference list, the dataset, model and
certificate-construction text (Sections IV and V of the current file describe exactly what was frozen), the
planted-substitution table and figures, the fault and missing-sensor results (condensed).
Rewrite: title, abstract, introduction and contributions, the problem section (becomes a threat model), results
order, discussion, conclusion.
Add: the guarantee layer (conformal alarm, pairwise naming, certified use / drop / abstain, monitoring), the three
propositions, realistic substitutions (replay, cross-person, adaptive), deployment (setup size, monitoring, CPU
cost), QMF and PDF baselines and the certificate on top of them, the conference paper and what is new beyond it.
Reason: about half of the text still describes the frozen method correctly; a new file would only re-type it and
risk drift from what was run.

## How the two rejection reasons are answered

1. "The swap scenario is artificially induced." The paper becomes about integrity of one sensor stream in an IoT
   HAR system, with a threat model (Section III) whose threats are realistic: a replay of the wearer's own earlier
   recording, a stream from another person (device handed over or data injected), an adaptive attacker who picks
   the recording the certificate finds least suspicious, plus everyday faults and real missing sensors. The planted
   different-activity substitution stays as the controlled bench, labelled as such.
2. "Limited algorithmic novelty." New inference: (a) a per-person conformal alarm with a false-alarm guarantee after
   a short setup; (b) naming by pairwise tests with a proved bound on blaming an honest sensor (Proposition 3);
   (c) certified use / drop / abstain by Learn-then-Test; (d) streaming detection with a test martingale;
   (e) impossibility results that hold for every content-only method (Propositions 1 and 2). TMC, ECML, QMF and
   PDF give uncertainty but none of these guarantees.

## Section plan (target to be decided: see the open question on length)

| Section | Content | Source |
|---|---|---|
| Abstract, I Introduction | IoT framing, threat, what fails today (fusion accuracy and MSP), what is new, contributions as guarantees, what is new beyond the conference paper | journal T2; IoTJ T01-T14 |
| II Related work | keep A-C; add sensor-stream integrity and spoofing in IoT, conformal prediction and risk control, dynamic late fusion (QMF, PDF) | verified citations only |
| III Threat model and assumptions | threats table; assumptions A1-A4; out of scope (all-sensor replay, identity of the wearer) | plan A.1; propositions |
| IV Method | A certificate (condensed current IV); B conformal alarm; C pairwise naming; D certified use / drop / abstain; E monitoring; F theory (Propositions 1-3, Lemmas 1-2) | current IV; propositions.tex |
| V Setup | datasets and models (condensed current V); baselines incl. QMF, PDF; protocol; predictions written before results; freeze and reproducibility | journal T1; IoTJ T13 |
| VI-A Planted substitution | journal lies table with QMF and PDF rows | journal T2; IoTJ T13 |
| VI-B Realistic substitutions | replay, cross-person, adaptive | IoTJ T01-T03, T05b |
| VI-C Guarantees in practice | alarm validity, naming, certified abstention | IoTJ T04, T07, T08, F1 |
| VI-D Deployment | setup size, monitoring, spacing (post hoc), CPU cost | IoTJ T09-T12, F2-F4 |
| VI-E Other fusion models | certificate on TMC, QMF, PDF | IoTJ T06, T14 |
| VI-F Faults and missing sensors | condensed from the current paper | journal T5, T6, T8, F2 |
| VII Discussion and limitations | failed predictions (14 of 52 graded lines), consistent replay, exchangeability in recording order, validation calibration, adaptive success on UTD-MHAD | IoTJ T15 |
| VIII Conclusion | | |
| Supplement | full prediction register (T15), full tables | IoTJ T01-T15 |

## Rules (as for the journal draft)

- Every number from the two frozen ledgers or from a file in the IoTJ manifest; a script checks every number in the
  .tex against them before each hand-over.
- No unnecessary em or en dashes, no \texttt, no italics in running text; figures only from scripts.
- Citations only after checking that the work exists on a reliable source.
- Post hoc results are labelled; failed predictions are reported as failed.
- Order of writing: III and IV first, then V and VI, then I, abstract and title last; compile and check the page
  count after each section.

## Open questions for the supervisor and the authors

1. Length: IoTJ includes 8 pages; every extra page costs US$175. The content above needs about 13 to 14 pages in the
   main text, or about 10 with the guarantees' details and the full tables moved to a supplement.
2. Title (the supervisor agreed it may change).
3. The accepted conference paper: exact title, author list and conference name, to cite it and state what is new.
