# Validation record (2026-12-28)

Apple M5, 16 GB, macOS 26.5.1, Python 3.12.16, PyTorch 2.15.0, MONAI 1.6.2.
Case: BRATS_457, the first training case listed in `dataset.json`, chosen before seeing results.

## Preprocessing expected by the model
Source: the bundle's `inference.json`, `train.json` and `metadata.json` (revision a2fa4829).

| Property | Requirement | This case |
|---|---|---|
| Channels | T1c, T1, T2, FLAIR | Reordered from FLAIR, T1, T1c, T2 with `[2, 1, 3, 0]` |
| Normalization | Z-score per channel over non-zero voxels; background stays 0 | Matches an independent NumPy version |
| Spacing | 1 mm isotropic; the bundle does not resample | 1 mm |
| Orientation | The bundle does not reorient; trained with random flips on all axes | Header RAS; axes look right in figure 1 |
| Size | 240x240x160 window; sides must be multiples of 8 | 240x240x155, zero-padded to 160, then cropped |
| Output | Sigmoid, threshold 0.5; TC, WT, ET | Same |

Differences from the bundle: float32 instead of mixed precision, and slab convolutions on CPU.
The header alone cannot prove which side is anatomical left.

## Channel order and labels
- `dataset.json` and the model metadata give the order used here.
- By eye: vessels are bright in T1gd but not T1w; fluid is bright in T2w and dark in FLAIR.
- Of all 24 channel orders, the documented one had the best mean Dice. Swapping T2w and FLAIR was
  close behind, so that pair rests on the metadata and images more than on this score.
- Without reordering, Dice fell to TC 0.088, WT 0.864, ET 0.049.
- Labels: TC = 2 or 3, WT = 1, 2 or 3, ET = 3. MONAI's BraTS converter is wrong for these labels.

## Runtime and memory (one warm-up, then three runs)

| Device | Warm-up | Median | Peak memory footprint |
|---|---|---|---|
| CPU, standard convolution | 59.2 s | 55.7 s | 21.8 GB (exceeds RAM, so it swapped) |
| CPU, slab convolution | 15.3 s | 15.4 s | 9.4 GB |
| MPS GPU | 3.6 s | 1.8 s | 6.2 GB |

Memory is the macOS lifetime peak footprint of the process, in GiB. Other apps were open.

## CPU vs MPS
Tolerances were set before the comparison.

| Check | Tolerance | Result |
|---|---|---|
| Largest probability difference | 0.01 | 0.00013 |
| Mean probability difference | 0.0001 | 0.00000004 |
| Dice between device masks | at least 0.999 | 1.0 in every region |
| Voxels that changed class | reported only | 0 |

Slab and standard CPU convolution gave identical output. Repeat runs were identical on each device.

## Agreement with the label (one case, NOT an estimate of accuracy)
Dice: TC 0.833, WT 0.897, ET 0.832. Across all axis flips: TC 0.828-0.837, WT 0.893-0.911,
ET 0.818-0.832.
