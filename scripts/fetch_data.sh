#!/bin/bash
# Download the pinned model weights and ONE Decathlon case (about 29 MB, not the 7.6 GB archive).
# The byte ranges point at single files inside the uncompressed .tar on AWS.
set -euo pipefail
cd "$(dirname "$0")/.."
REV=a2fa482971ad70df6077ce5ee4f9ed5ca2ee3dc4
HF=https://huggingface.co/MONAI/brats_mri_segmentation/resolve/$REV
TAR=https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar
M=models/brats_mri_segmentation; C=data/raw/BRATS_457
mkdir -p $M $C
for f in models/model.pt configs/metadata.json configs/inference.json configs/train.json LICENSE docs/data_license.txt; do
  curl -sSfL "$HF/$f" -o "$M/$(basename $f)"
done
curl -sSf -r 1536-47766 $TAR -o data/raw/dataset.json
curl -sSf -r 50176-9943543 $TAR -o $C/image.nii.gz
curl -sSf -r 7593678336-7593700674 $TAR -o $C/label.nii.gz
shasum -a 256 -c <<SUMS
860ccb3f1c21c99d0410ad8a1ac4ef6b8fab60cec0a503b0ba42675741a750ae  $M/model.pt
9860667a745293f449e0885e95fc5627f4f65efd52597ff7d1c41801c9bc34fc  $C/image.nii.gz
ab30e8774ef7a679531eb95dec3adb8aa9aef0e109c0207eb4d435da184c4249  $C/label.nii.gz
SUMS
