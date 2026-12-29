# Six-case exploratory evaluation (2026-12-28)

> **Exploratory testing, not independent validation.** Decathlon and the model's BraTS 2018
> training data share patients (see [LIMITATIONS.md](LIMITATIONS.md)). Any of these cases may have
> been used in training, so scores may be inflated. Six cases also cannot estimate accuracy.

## Method
- Five cases were chosen from the 484 expert labels by a fixed rule, before any prediction was made.
  The rule and volumes are in `data/case_selection.json`. BRATS_457 is kept from the first test.
- The cases were picked for variety, so the averages do not represent the whole dataset.
- Model, preprocessing and 0.5 threshold were unchanged. Rerunning BRATS_457 gave byte-identical output.
- Run on the MPS GPU, each case in its own process: one warm-up, then the median of three runs.
  CPU was not run for the five new cases.
- Failure, defined before scoring: region Dice below 0.70, or enhancing tumor predicted where the
  label has none. Dice is 0 when the label is empty but something was predicted.

## Results

| Case | Why chosen | TC | WT | ET | Time | Peak memory |
|---|---|---|---|---|---|---|
| BRATS_457 | Original case | 0.833 | 0.897 | 0.832 | 1.83 s | 6.17 GB |
| BRATS_047 | Large non-enhancing region | 0.713 | 0.896 | **0.648** | 1.85 s | 6.12 GB |
| BRATS_023 | No enhancing tumor in label | **0.560** | 0.898 | **0.000** | 1.84 s | 6.14 GB |
| BRATS_427 | Large enhancing tumor | 0.865 | 0.923 | 0.727 | 1.86 s | 6.16 GB |
| BRATS_024 | Small tumor (also no enhancing label) | 0.870 | 0.853 | **0.000** | 1.85 s | 6.10 GB |
| BRATS_273 | Typical volumes | 0.871 | 0.863 | 0.899 | 1.83 s | 6.12 GB |
| **Mean ± SD** | n = 6 | 0.785 ± 0.126 | 0.888 ± 0.026 | 0.518 ± 0.410 | 1.84 ± 0.01 s | 6.14 ± 0.02 GB |
| **Mean ± SD** | n = 4, enhancing label present | | | 0.776 ± 0.111 | | |

Bold case scores are failures. TC = tumor core, WT = whole tumor, ET = enhancing tumor. SD is the
sample SD. Memory is GiB. The two ET averages answer different questions, so report both.

## Failures
Overlays are in `outputs/overlays/`. Intensities below are z-scores (0 = brain average).

**BRATS_047, ET 0.648 (TC 0.713 is borderline).** The model found 95% of the enhancing tumor but
predicted nearly twice the labelled volume (70,816 vs 36,385 voxels). It called 38% of non-enhancing
tumor and 21% of edema "enhancing". Those wrong voxels are moderately bright after contrast (1.3 to
1.6, against 3.0 for correctly found enhancing tumor), so the model seems to draw the line lower
than the label does. It also placed 52% of the edema inside the tumor core.

**BRATS_023, TC 0.560 and ET 0.000.** The model found 97% of the core but predicted 2.5 times its
volume, mostly by calling edema "core". This tumor has no strong contrast edge to mark the core. The
626 false enhancing voxels partly follow a thin bright line on the contrast scan, which could be a
vessel or real enhancement; we cannot tell.

**BRATS_024, ET 0.000.** The model called 71% of the non-enhancing label "enhancing" (3,418 voxels).
The area is visibly bright on the contrast scan and brighter than before contrast (z 1.03 vs 0.37).
This may be a labelling difference rather than a model error; only an expert reader could decide.
The core outline itself was good (0.870).

## Where the model struggles
1. **Subdividing the tumor, not finding it.** WT was at least 0.85 in every case; TC and ET varied widely.
2. **Non-enhancing tumor.** Its voxels were assigned correctly in only 0% to 93% of each case, and
   were confused with both edema and enhancing tumor. The 0% is BRATS_457, which has just 47 such voxels.
3. **Tumors without enhancement.** Both such cases got false enhancing regions.
4. **Faint enhancement.** In BRATS_427 the model missed 38% of enhancing voxels; the missed ones were
   much dimmer (0.92 vs 2.76).
5. **Whole-tumor size.** Predictions were 9% to 28% too large in five cases and 21% too small in
   BRATS_273, where it missed faint and scattered edema.
6. **Confidence is not a warning sign.** The peak ET probability was above 0.99 in both cases with no
   enhancing label.

These are patterns in six chosen cases. The explanations are hypotheses, not tested causes.

## Implications for the app
Show the exploratory warning, display all three regions separately, never present probability as
reliability, and flag that a predicted enhancing region may be false.
