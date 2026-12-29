# MRI Segmentation Explorer

A 3D brain tumor segmentation pipeline and interactive viewer. It runs a pretrained MONAI model on
real MRI scans on an Apple Silicon Mac, compares each prediction with an expert annotation, and
documents where the model fails.

> **Exploratory research demonstration.** Not a medical device and not for diagnosis. The test cases
> may overlap the model's training data, so scores may be inflated and are not independent validation.

![Viewer tab: expert annotation beside model prediction for case BRATS_024](docs/screenshots/viewer.jpg)

*BRATS_024 on the contrast scan. The model marks enhancing tumor (green) where the expert label has none.*

## Motivation

Outlining a brain tumor on MRI by hand is slow, and experts do not always agree. Pretrained models can
draw an outline in seconds, but a single accuracy number hides how they fail. This independent
biomedical engineering project asks three practical questions:

1. Can a published 3D model be run correctly and repeatably on a laptop?
2. Which tumor regions does it get wrong, and how?
3. How can its output be shown without suggesting more certainty than the evidence supports?

The model was **not** trained or fine-tuned here. The work is in the data handling, verification,
Mac performance, evaluation, failure analysis and viewer.

## Features

- **Interactive viewer:** six cases, four MRI sequences, every axial slice, adjustable overlays.
- **Side-by-side comparison** of expert annotation and prediction, with Dice scores, tumor volumes and
  area per slice.
- **Evaluation page:** results for each case, mean ± SD, and written failure analysis.
- **Checked preprocessing:** channel order, label conversion, geometry and normalization are tested.
- **CPU and Apple GPU inference** with runtime and memory measurements. A slab-based convolution cut CPU
  memory from 21.8 to 9.4 GB with identical output.
- **Reproducible:** pinned and hashed packages, pinned model revision, checksummed weights and scans.

| Evaluation | Documentation |
|---|---|
| ![Evaluation tab with mean scores and Dice by case](docs/screenshots/evaluation.jpg) | ![Documentation tab with model limits](docs/screenshots/documentation.jpg) |

## Results

Dice measures overlap with the expert label, where 1 is a perfect match.

| Region | Mean ± SD | Range | Cases |
|---|---|---|---|
| Whole tumor | 0.888 ± 0.026 | 0.853 to 0.923 | 6 |
| Tumor core | 0.785 ± 0.126 | 0.560 to 0.871 | 6 |
| Enhancing tumor | 0.518 ± 0.410 | 0.000 to 0.899 | 6 |
| Enhancing tumor, where the label has any | 0.776 ± 0.111 | 0.648 to 0.899 | 4 |

The model located every tumor but was unreliable at dividing it into parts. In both cases with no labelled
enhancing tumor, it predicted some anyway. Six cases chosen for variety cannot estimate general accuracy.

On an Apple M5 with 16 GB of memory, one scan took 1.8 s and 6.1 GB on the GPU. For the one case run on
both devices, the CPU took 15.4 s and no voxel changed class.

Details: [evaluation and failure analysis](docs/EVALUATION.md) · [technical validation](docs/VALIDATION.md)
· [limitations](docs/LIMITATIONS.md)

## Model architecture

MONAI's [`brats_mri_segmentation`](https://huggingface.co/MONAI/brats_mri_segmentation) bundle: a
**SegResNet**, which is a 3D residual encoder-decoder (Myronenko 2018), with 4.7 million parameters.

| Part | Details |
|---|---|
| Input | Four aligned scans: T1 with contrast (T1gd), T1, T2, FLAIR |
| Encoder | Residual blocks 1, 2, 2, 4; channels 16, 32, 64, 128; strided convolutions halve the size |
| Decoder | One residual block per level; upsampled features are added to the matching encoder level |
| Output | Three overlapping masks (sigmoid, threshold 0.5) |

The masks are nested: the **whole tumor** contains the **tumor core**, which contains the **enhancing tumor**.

```text
NIfTI scan → check geometry → reorder channels → z-score brain voxels → SegResNet → 3 masks → Dice and viewer
```

## Dataset

[Medical Segmentation Decathlon](https://registry.opendata.aws/msd/), Task01 Brain Tumour: 484 labelled
glioma cases, each with four aligned, skull-stripped 1 mm scans. This project uses six. Five were picked by
a fixed rule based only on the expert labels, before any prediction was made
([rule and picks](data/case_selection.json)).

The scans are not in this repository. The scripts download only the needed files (about 60 MB) from
the 7.6 GB archive and verify their checksums.

## Technologies

Python 3.12 · PyTorch (CPU and Metal/MPS) · MONAI · NumPy · NiBabel · Streamlit · Altair · pandas ·
Pillow · Matplotlib · pytest · uv

## Installation

**Requirements:** an Apple Silicon Mac, about 16 GB of memory, 4 GB of free disk space and an internet
connection. Python does not need to be installed. Tested only on an Apple M5 with macOS 26.5; the setup
script and memory measurement are specific to macOS.

```bash
git clone https://github.com/ishaanM76/mri-segmentation-explorer.git
cd mri-segmentation-explorer
./scripts/setup.sh        # Python 3.12.16 and locked packages, all inside this folder
./scripts/reproduce.sh    # weights, six cases, predictions, scores and tests
```

The app needs the scans and predictions that `reproduce.sh` creates. Results for the original run are
already in `outputs/`; the script replaces them with yours, so timing and memory will differ.

## Usage

Open the viewer, then visit http://localhost:8501:

```bash
.venv/bin/python -m streamlit run app.py
```

It is reachable only from your own computer. It shows saved predictions and does not run the model.

Run one case, or the tests:

```bash
.venv/bin/python scripts/run_inference.py --device mps --case BRATS_023   # or --device cpu
.venv/bin/python -m pytest
```

<details>
<summary>Reproduce the other checks</summary>

Run inference commands one at a time; together they distort timing and memory.

```bash
.venv/bin/python scripts/select_cases.py          # repeat the case selection (15 MB download)
.venv/bin/python scripts/plot_case.py             # channel and label figure
.venv/bin/python scripts/run_inference.py --device cpu
.venv/bin/python scripts/compare_devices.py       # CPU vs GPU; needs both predictions for BRATS_457
.venv/bin/python scripts/check_sensitivity.py     # all channel orders and flips
.venv/bin/python scripts/check_enhancement.py     # brightness of wrongly predicted voxels
.venv/bin/python scripts/run_inference.py --device cpu --standard-conv   # needs about 22 GB; slow
```

</details>

## Project structure

```text
app.py                     Streamlit page layout
src/mri_seg/
  paths.py                 File locations and the list of evaluated cases
  preprocessing.py         Load, check geometry, reorder channels, normalize
  labels.py                Convert dataset labels to tumor regions; Dice
  model.py                 Load weights, run inference, low-memory CPU convolution
  viewer.py                Load saved results and draw slices for the app
scripts/                   Setup, downloads, inference, evaluation and checks
tests/                     Automated tests
docs/                      Evaluation, validation, limitations, screenshots
data/                      Case selection and checksums (scans are downloaded to data/raw/)
models/                    Model configuration and license (weights are downloaded)
outputs/                   Result files, figures and overlays (large predictions are not committed)
requirements.txt           Direct dependencies, pinned
requirements.lock          Every package, pinned with hashes; used by setup.sh
```

The app reads its text from `docs/`, so renaming headings there also changes what it can find.

## Licenses and attribution

| Item | License |
|---|---|
| This project's own code and documentation | [MIT](LICENSE) |
| Pretrained model and configuration, MONAI Consortium | Apache-2.0 |
| MRI scans and labels, Medical Segmentation Decathlon | CC-BY-SA 4.0 |
| Screenshots, figures and overlays made from those scans | CC-BY-SA 4.0 |

The model was trained on BraTS 2018, whose terms require citation. Full credits, citations and the
changes made are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The MIT license does not
cover the third-party items above.
