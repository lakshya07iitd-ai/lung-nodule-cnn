# Can a 3D CNN judge lung nodules better than their size can?

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-3D_CNN-EE4C2C?logo=pytorch&logoColor=white)
[![Data](https://img.shields.io/badge/data-LIDC--IDRI-2b7bb9)](#papers-and-data)
[![Data](https://img.shields.io/badge/data-NoduleMNIST3D-2b7bb9)](https://github.com/MedMNIST/MedMNIST)
![CV AUC](https://img.shields.io/badge/LIDC_5--fold_AUC-0.956-success)

3D CNNs trained to call lung nodules on CT benign or malignant, in three steps: a small CNN and a larger SE-ResNet on a small ready-cropped benchmark (NoduleMNIST3D), then the SE-ResNet on nodules cut from the full LIDC-IDRI scans with patient-level 5-fold cross-validation.

The main finding: on LIDC-IDRI the CNN reaches a mean test AUC of 0.956, but a one-line model that only looks at nodule diameter gets 0.959. Overall the CNN does not beat size. Inside the 10–20 mm band, where size alone separates the classes poorly, it does: AUC 0.851 against 0.747.

![Sample nodules](assets/sample_nodules.png)

## Papers and data

Four papers shaped the design. I did not reproduce their results; I took ideas from them.

| Paper | What I took from it |
|---|---|
| A. Priya, P. Shyamala Bharathi, *SE-ResNeXt-50-CNN: A deep learning model for lung cancer classification*, Applied Soft Computing 171, 112696 (2025) | Squeeze-and-excitation blocks, used in the 3D SE-ResNet here |
| W. Alakwaa, M. Nassef, A. Badr, *Lung Cancer Detection and Classification with 3D Convolutional Neural Network (3D-CNN)*, IJACSA 8(8) (2017) | Classifying 3D volumes around nodules instead of single 2D slices |
| M. Hammad et al., *Explainable AI for lung cancer detection via a custom CNN on CT images*, Scientific Reports (2025) | A small custom CNN as the first baseline; Grad-CAM is planned, not done yet |
| H. F. Al-Yasriy et al., *Diagnosis of Lung Cancer Based on CT Scans Using CNN*, IOP Conf. Ser.: Mater. Sci. Eng. 928, 022035 (2020) | A plain CNN pipeline on CT; its IQ-OTH/NCCD dataset is not used yet |

Data:

- **NoduleMNIST3D**, from J. Yang et al., *MedMNIST v2: a large-scale lightweight benchmark for 2D and 3D biomedical image classification*, Scientific Data 10, 41 (2023), [arXiv 2110.14795](https://arxiv.org/abs/2110.14795). Parts 1 and 2.
- **LIDC-IDRI**, from S. G. Armato III et al., *The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): a completed reference database of lung nodules on CT scans*, Medical Physics 38(2), 915–931 (2011), downloaded from The Cancer Imaging Archive. Part 3. The annotations were read with [pylidc](https://github.com/notmatthancock/pylidc).

## Part 1 and 2: NoduleMNIST3D

28 × 28 × 28 crops at 1 mm, official split: 1,158 train, 165 validation, 310 test nodules (64 malignant in test). The epoch and decision threshold were picked on validation and the test split was scored once.

| Model | Seeds | Test AUC | Test AUPRC |
|---|---|---|---|
| Small 3D CNN | 1 | 0.907 | 0.750 |
| 3D SE-ResNet | 3 | 0.914 ± 0.009 | 0.746 ± 0.019 |
| 3D SE-ResNet, average of 3 seeds | – | 0.917 [0.881, 0.949] | 0.749 [0.652, 0.845] |

± is the standard deviation over seeds and brackets are bootstrap 95% intervals. With 64 malignant test nodules the AUC interval is about ±0.035 wide, so the 0.01 gap between the two models means very little.

At the validation threshold (0.33) the seed-averaged model catches 56 of 64 malignant nodules and clears 195 of 246 benign ones: sensitivity 0.875, specificity 0.793, precision 0.523, accuracy 0.810.

![Test AUC](assets/test_auc.png)

![ROC and precision-recall](assets/roc_pr.png)

<p float="left">
  <img src="assets/confusion.png" width="45%" />
  <img src="assets/calibration.png" width="45%" />
</p>

> [!NOTE]
> The probabilities run too high (ECE 0.156). The class-weighted loss pushes them up; temperature scaling on validation would fix most of it without changing AUC.

![Training curves](assets/training_curves.png)

Validation AUC flattens around 0.88 by epoch 25 while training loss keeps falling, and averaging three seeds adds 0.003. That pointed at the data as the limit, which is why part 3 moves to the full scans.

## Part 3: full LIDC-IDRI

**Labels.** pylidc groups the four radiologists' marks into nodules. I kept nodules marked by at least three readers and took the median of their 1–5 malignancy ratings: 1–2 benign, 4–5 malignant, 2.5 to 3.5 left out. That gives 616 nodules (315 benign, 301 malignant) from 422 patients, out of 1,392 nodules marked by three or more readers.

**Crops.** A 64 mm cube around each nodule, resampled to 1 mm voxels with trilinear interpolation, in Hounsfield units (`src/crops.py`). The model sees the central 48 mm, clipped to −1000 to 400 HU. As a check that the crops sit on their nodules, the mean density of the central 3 mm was higher than at points 15 mm away in 93.8% of the 1,392 crops, and it rose with nodule size (median −326 HU for 3–6 mm nodules, +30 HU above 20 mm).

**Training.** The same SE-ResNet at width 16 (0.52M parameters) with the same augmentation and schedule, 60 epochs. Five folds split by patient, so no patient is in two folds. For each test fold the next fold is validation and the other three train. About 20 minutes per fold on a laptop CPU.

**The baseline to beat** is a logistic regression on log nodule diameter, fitted on the same training folds.

| Model (611 nodules) | Test AUC, mean ± SD over 5 folds |
|---|---|
| 3D SE-ResNet | 0.956 ± 0.031 |
| Diameter only | 0.959 ± 0.018 |
| CNN + diameter | 0.966 ± 0.026 |

![LIDC results](assets/lidc_results.png)

What the comparison says, with 95% intervals from 2,000 bootstrap resamples of patients:

- **CNN against diameter:** −0.003 [−0.019, +0.011]. No difference.
- **CNN + diameter against diameter:** +0.007 [−0.001, +0.016]. A small gain, just short of excluding zero.
- **Inside 10–20 mm** (134 malignant, 49 benign): CNN 0.851, diameter 0.747, difference +0.10 [+0.03, +0.18]. Here the CNN picks up something other than size.
- **Inside 6–10 mm** (19 malignant, 207 benign): diameter 0.847, CNN 0.786, difference −0.06 [−0.15, +0.01]. Too few malignant nodules to say much.
- The 3–6 mm and 20+ mm bands hold almost only one class (1 malignant and 2 benign nodules), so they say nothing.

Size is this strong because the labels are radiologists' ratings, which follow size closely, and because the strict rule drops the medium cases where size is least decisive.

## Pipeline

```mermaid
flowchart LR
    A[LIDC-IDRI scans] --> B[pylidc: nodules marked by 3+ readers, median rating]
    B --> C[64 mm crop at 1 mm voxels]
    C --> D[3D SE-ResNet, 5 folds by patient]
    D --> E[compare with a diameter-only model]
    E --> F[overall, per size band, combined]
```

## Reproduce the results

From the repository root, with Python 3.10. On Linux or macOS replace `py` with `python`.

NoduleMNIST3D (downloads about 30 MB):

```
py -m pip install -r requirements.txt
py src/baseline.py
py src/train.py
py src/plot_logs.py
py src/make_figures.py --run runs/nodule3d_s28_w32
```

LIDC-IDRI (about 124 GB of DICOM from TCIA, plus `pip install pylidc` and a `pylidc.conf` that points at the download):

```
py src/labels.py
py src/crops.py
py src/train_lidc.py
py src/analyze_lidc.py --run runs/lidc_strict_c48_w16
```

`labels.py` takes a few minutes, `crops.py` about an hour and `train_lidc.py` about two hours on a laptop CPU. A stopped `train_lidc.py` picks up from the last finished fold.

The saved outputs of my runs are in `results/`: training logs, per-seed and per-fold metrics, and every test prediction. The trained weights are not in the repo.

## Follow the code

- `baseline.py`: the small CNN on NoduleMNIST3D.
- `train.py`: augmentation, the SE-ResNet, the moving average of the weights, flip averaging at test time and the metrics. `train_lidc.py` reuses it.
- `labels.py`: nodule labels from the LIDC-IDRI annotations; reads no images.
- `crops.py`: the 64 mm cubes, plus a picture of 16 crops to check centring.
- `train_lidc.py`: patient-grouped folds, training per fold and the diameter baseline.
- `analyze_lidc.py`: CNN against diameter per fold, per size band and combined, with patient-level bootstrap intervals.
- `plot_logs.py`, `make_figures.py`: the NoduleMNIST3D figures.

## Limitations

- The labels are radiologists' suspicion ratings, not biopsy or follow-up results. The model predicts what radiologists thought; it is not tested on confirmed cancer.
- The model classifies nodules that radiologists had already found. It does not find nodules in a scan.
- Some patients have two scans, and in the saved run five labelled nodules shared an ID with a nodule from the other scan, so their crop may be the wrong one. The numbers in part 3's comparison leave those five out (611 nodules); the training summary used all 616. `labels.py` now includes the scan in the ID.
- One seed per fold, and the size-band results pool five separately trained models.
- NoduleMNIST3D has no patient IDs, so parts 1 and 2 cannot rule out one patient's nodules landing in two splits.
