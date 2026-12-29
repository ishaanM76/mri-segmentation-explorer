# Third-party notices

This project builds on the work below. None of these authors endorse it.

## Pretrained model
- **Name:** `brats_mri_segmentation`, version 0.5.5, by the MONAI team. Copyright (c) MONAI Consortium.
- **Source:** https://huggingface.co/MONAI/brats_mri_segmentation, revision
  `a2fa482971ad70df6077ce5ee4f9ed5ca2ee3dc4`
- **License:** Apache-2.0, included at [models/brats_mri_segmentation/LICENSE](models/brats_mri_segmentation/LICENSE)
- **In this repository:** unmodified configuration and license files. The weights are downloaded from
  the source and are not modified.
- **Stated use:** "This is an example, not to be used for diagnostic purposes".
- **Architecture:** Myronenko A. *3D MRI brain tumor segmentation using autoencoder regularization.*
  2018. https://arxiv.org/abs/1810.11654

## MRI scans and expert labels
- **Name:** Medical Segmentation Decathlon, Task01 Brain Tumour, release 2.0
- **Source:** https://registry.opendata.aws/msd/
- **License:** CC-BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/
- **Citation:** Antonelli M, et al. *The Medical Segmentation Decathlon.* Nature Communications 13, 4128
  (2022). https://doi.org/10.1038/s41467-022-30695-9
- **Cases used:** BRATS_457, BRATS_047, BRATS_023, BRATS_427, BRATS_024 and BRATS_273. The scans are
  downloaded from the source and are not in this repository.
- **Images made from this data:** `docs/screenshots/`, `outputs/overlays/` and `outputs/*.png`. Changes
  made: single slices were extracted, rotated, cropped or scaled, adjusted for contrast, and overlaid with
  expert and model outlines. These images are shared under CC-BY-SA 4.0. Credit the dataset if you reuse them.

## Model training data
The model was trained by MONAI on the BraTS 2018 dataset, which is not used directly or included here. Its
terms ask users to cite the works below; the full text is in
[models/brats_mri_segmentation/data_license.txt](models/brats_mri_segmentation/data_license.txt).

1. Menze BH, et al. *The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS).* IEEE Transactions
   on Medical Imaging 34(10), 1993-2024 (2015). https://doi.org/10.1109/TMI.2014.2377694
2. Bakas S, et al. *Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation
   labels and radiomic features.* Scientific Data 4, 170117 (2017). https://doi.org/10.1038/sdata.2017.117
3. Bakas S, et al. *Segmentation Labels and Radiomic Features for the Pre-operative Scans of the TCGA-GBM
   collection.* The Cancer Imaging Archive (2017). https://doi.org/10.7937/K9/TCIA.2017.KLXWJJ1Q
4. Bakas S, et al. *Segmentation Labels and Radiomic Features for the Pre-operative Scans of the TCGA-LGG
   collection.* The Cancer Imaging Archive (2017). https://doi.org/10.7937/K9/TCIA.2017.GJQ7R0EF

## Software
Installed from PyPI by `scripts/setup.sh` and not included here. Main packages: PyTorch (mainly BSD-3-Clause),
MONAI and Streamlit (Apache-2.0), NumPy, Altair and pandas (BSD-3-Clause), NiBabel and pytest (MIT),
Pillow (MIT-CMU), Matplotlib (Matplotlib license).
