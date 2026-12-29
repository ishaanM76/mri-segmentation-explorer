# Limitations

## What this project shows
The pretrained model runs correctly and repeatably on this Mac for six cases (see EVALUATION.md). It does not show how
accurate the model is on new patients, or that it is safe or useful in care.

## Do BraTS 2018 and Decathlon Task01 share patients?
**Yes at the dataset level, on published evidence. Unknown for any individual case.**

1. The Decathlon paper says its brain data "contains the same cases as the 2016 and 2017" BraTS
   challenges, and that files were renamed to stop case mapping.
   (Antonelli et al. 2022, https://doi.org/10.1038/s41467-022-30695-9)
2. Isensee et al. report that the BraTS 2017 and 2018 training data are identical, and that
   Decathlon-to-BraTS 2018 case matches are unknown. (https://arxiv.org/abs/1809.10483)
3. The model was developed on the 285 BraTS 2018 training cases (200 train, 42 validation, 43 test).

We have not matched images directly, which would need registered access to BraTS 2018. We do not
know whether BRATS_457 was used to train the model. Treat every Decathlon score as possibly
inflated, and never report one as independent test performance.

## Model
- MONAI describes it as an example, "not to be used for diagnostic purposes".
- MONAI's validation Dice (TC 0.856, WT 0.903, ET 0.791) comes from its own split of BraTS 2018,
  which was also used to select the checkpoint.
- Trained on pre-operative gliomas. Other tumors, post-surgery scans, children and healthy brains
  are outside what it was trained for; it may still output a tumor.
- Needs all four scans, aligned, skull-stripped and at 1 mm. Raw hospital scans need work first.
- Sigmoid outputs are not calibrated probabilities.

## Dataset
- Research data that was already cleaned and aligned, so it is easier than routine clinical data.
- Expert outlines vary, and Dice is unstable for small regions. BRATS_457 has only 47
  non-enhancing voxels, so it barely tests that class; the five later cases add more.

## What clinical validation would need
Independent patients from several sites, a protocol fixed in advance, expert reference outlines,
analysis by subgroup and failure type, reader studies, and regulatory and ethics review.

## Sources and licenses
| Item | Source | License |
|---|---|---|
| Model | https://huggingface.co/MONAI/brats_mri_segmentation, revision a2fa4829 | Apache-2.0 (LICENSE file) |
| Architecture | Myronenko 2018, https://arxiv.org/abs/1810.11654 | |
| Training data | BraTS 2018; citations required, see `models/brats_mri_segmentation/data_license.txt` | BraTS terms |
| Test case | Decathlon Task01, https://registry.opendata.aws/msd/ | CC-BY-SA 4.0 |
