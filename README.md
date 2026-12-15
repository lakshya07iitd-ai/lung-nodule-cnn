# Classifying Lung Nodules on CT with 3D Convolutional Neural Networks

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-3D_CNN-EE4C2C?logo=pytorch&logoColor=white)
[![LIDC-IDRI](https://img.shields.io/badge/data-LIDC--IDRI-2b7bb9)](https://doi.org/10.1118/1.3528204)
[![NoduleMNIST3D](https://img.shields.io/badge/data-NoduleMNIST3D-2b7bb9)](https://arxiv.org/abs/2110.14795)
![CV AUC](https://img.shields.io/badge/LIDC_5--fold_AUC-0.956-success)

## Motivation

Lung cancer causes more cancer deaths than any other cancer, and it is far more treatable when it is found early. Early signs often appear on a **CT (computed tomography) scan** as small round spots in the lung called **nodules**. Most nodules are harmless (benign), but some are early cancers (malignant). Radiologists judge each nodule by looking at its size, shape, edges and density, and this takes time and experience.

This project asks a simple question: **can a computer learn to tell malignant nodules from benign ones by looking at the CT image of the nodule?** And, just as important: **does it learn anything beyond the nodule's size**, which radiologists already use as a main clue?

### What a CT scan looks like to a computer

A CT scan is a stack of 2D images (slices) of the chest. Put together, they form a 3D block of small cubes called **voxels**. Each voxel holds one number, the density of the tissue at that point, measured in **Hounsfield units (HU)**: air is about −1000 HU, lung tissue about −850 HU, soft tissue (such as a nodule) about 0 HU, and bone several hundred HU or more. To a computer, a nodule is therefore a small 3D block of numbers.

### What a convolutional neural network (CNN) is

A **neural network** is a program that learns from examples instead of following hand-written rules. It is shown many nodules together with the correct answer (benign or malignant) and slowly adjusts millions of internal numbers (its **weights**) until its answers match.

A **convolutional neural network (CNN)** is a neural network designed for images. Its main building blocks are:

- **Convolution:** a small filter (here 3 × 3 × 3 voxels) slides over the image and responds to a local pattern, such as an edge, a bright blob or a texture. A layer has many filters, each learning a different pattern. Stacking layers lets later filters respond to larger and more complex shapes, built from the simple patterns found earlier.
- **Activation (ReLU):** sets negative values to zero, which lets the network learn non-linear patterns.
- **Batch normalisation:** keeps the numbers inside the network in a stable range, which makes training steadier.
- **Pooling / downsampling:** shrinks the image (for example by half in each direction), keeping the strongest responses, so that later layers see a wider area.
- **Global average pooling and a final layer:** each learned pattern is averaged over the whole volume into one number, and a final layer combines these numbers into a single score. A **sigmoid** function turns the score into a probability of malignancy between 0 and 1.

Because CT is 3D, this project uses **3D CNNs**, whose filters look across neighbouring slices as well as within a slice. A nodule's shape and edges extend across slices, so 3D filters can see the whole nodule at once.

## What this project found

1. **A larger network did not help on small crops.** On the NoduleMNIST3D benchmark (28 mm crops), a 2-million-parameter 3D SE-ResNet scored a test AUC of 0.914 ± 0.009 against 0.907 for a small 3D CNN. The difference is smaller than the uncertainty of the test set, so the limit was the data, not the model.
2. **On the full LIDC-IDRI scans, the CNN matched nodule size but did not beat it overall.** With 5-fold cross-validation split by patient, the CNN reached a mean test AUC of 0.956, while a simple model using only the nodule's diameter reached 0.959. The difference, −0.003 (95% CI −0.019 to +0.011), is zero within error.
3. **Where size is a weak clue, the CNN does better than size.** For nodules between 10 and 20 mm, the CNN reached an AUC of 0.851 against 0.747 for diameter alone, a difference of +0.10 (95% CI +0.03 to +0.18). In this range the network uses information other than size, such as shape or density.
4. **A complete, checked pipeline from raw CT to results:** reading radiologist annotations, cutting 3D crops at a fixed physical size, a centring check on every crop, patient-level cross-validation, and a size-only baseline for comparison.

## Papers used

| Paper | Idea used in this project |
|---|---|
| A. Priya, P. Shyamala Bharathi, [*SE-ResNeXt-50-CNN: A deep learning model for lung cancer classification*](https://doi.org/10.1016/j.asoc.2025.112696), Applied Soft Computing 171, 112696 (2025) | **Squeeze-and-excitation (SE) blocks inside residual blocks**, and **data augmentation** during training. Both are used in the 3D SE-ResNet of Stages 2 and 3. |
| W. Alakwaa, M. Nassef, A. Badr, [*Lung Cancer Detection and Classification with 3D Convolutional Neural Network (3D-CNN)*](https://doi.org/10.14569/IJACSA.2017.080853), IJACSA 8(8) (2017) | **A three-step pipeline: prepare the CT scan, locate the nodule, then classify a 3D region around the nodule with a 3D CNN** instead of single 2D slices. All three stages classify 3D regions centred on nodules. |
| M. Hammad et al., [*Explainable AI for lung cancer detection via a custom CNN on CT images*](https://doi.org/10.1038/s41598-025-97645-5), Scientific Reports (2025) | **A small custom CNN designed from scratch** for CT, evaluated with **precision and recall**. This is the Stage 1 model. |
| H. F. Al-Yasriy et al., [*Diagnosis of Lung Cancer Based on CT Scans Using CNN*](https://doi.org/10.1088/1757-899X/928/2/022035), IOP Conf. Ser.: Mater. Sci. Eng. 928, 022035 (2020) | **Benign versus malignant classification of CT with a CNN**, evaluated by **accuracy, sensitivity and specificity**. These measures are reported here alongside AUC. |

**Datasets**

| Dataset | Used in |
|---|---|
| **NoduleMNIST3D**, from J. Yang et al., [*MedMNIST v2: a large-scale lightweight benchmark for 2D and 3D biomedical image classification*](https://arxiv.org/abs/2110.14795), Scientific Data 10, 41 (2023) | Stages 1 and 2 |
| **LIDC-IDRI**, from S. G. Armato III et al., [*The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): a completed reference database of lung nodules on CT scans*](https://doi.org/10.1118/1.3528204), Medical Physics 38(2), 915–931 (2011). Annotations read with [pylidc](https://github.com/notmatthancock/pylidc). | Stage 3 |

![Sample nodules](assets/sample_nodules.png)

*Benign (top) and malignant (bottom) nodules from NoduleMNIST3D, each shown as three central slices.*

## Overview of the three stages

```mermaid
flowchart LR
    S1["Stage 1<br/>Small 3D CNN<br/>NoduleMNIST3D<br/>28 mm crops"] --> S2["Stage 2<br/>3D SE-ResNet<br/>NoduleMNIST3D<br/>same crops"]
    S2 --> S3["Stage 3<br/>3D SE-ResNet<br/>full LIDC-IDRI scans<br/>48 mm crops, 5-fold CV"]
```

| | Stage 1 | Stage 2 | Stage 3 |
|---|---|---|---|
| Data | NoduleMNIST3D | NoduleMNIST3D | LIDC-IDRI (1,010 patients, 124 GB) |
| Nodules | 1,633 | 1,633 | 616 |
| Input crop | 28 × 28 × 28 mm | 28 × 28 × 28 mm | 48 × 48 × 48 mm |
| Model | Small 3D CNN (0.07M weights) | 3D SE-ResNet (2.07M weights) | 3D SE-ResNet (0.52M weights) |
| Evaluation | fixed train / validation / test split | same, 3 random seeds | 5-fold cross-validation by patient |
| Training time (laptop CPU) | a few minutes | about 3 hours per seed | about 20 minutes per fold |

## Pipelines

### Stages 1 and 2: NoduleMNIST3D

```mermaid
flowchart LR
    A["NoduleMNIST3D<br/>1,633 nodules<br/>28 mm crops"] --> B["Official split<br/>1,158 train<br/>165 validation<br/>310 test"]
    B --> C["Train the network<br/>on the train set"]
    C --> D["Choose the best epoch<br/>and the decision threshold<br/>on the validation set"]
    D --> E["Score the test set once"]
```

### Stage 3: full LIDC-IDRI

```mermaid
flowchart TB
    A["LIDC-IDRI CT scans<br/>1,010 patients"] --> B["Read annotations with pylidc<br/>group the 4 radiologists' marks<br/>into nodules"]
    B --> C["Keep nodules marked by at least 3 readers<br/>median rating 1-2 = benign, 4-5 = malignant<br/>616 nodules, 422 patients"]
    C --> D["Cut a 64 mm cube around each nodule<br/>resampled to 1 mm voxels"]
    D --> E["Check that every crop is centred<br/>on its nodule"]
    E --> F["Split patients into 5 folds"]
    F --> G["For each fold: train on 3 folds,<br/>choose the epoch on 1, test on 1"]
    G --> H["Compare with a model that<br/>uses only nodule diameter"]
```

## Network architectures

### Stage 1: small 3D CNN

```mermaid
flowchart TB
    I["Input CT crop<br/>1 × 28 × 28 × 28"] --> C1["Conv 3×3×3, 16 filters → BatchNorm → ReLU → MaxPool<br/>16 × 14 × 14 × 14"]
    C1 --> C2["Conv 3×3×3, 32 filters → BatchNorm → ReLU → MaxPool<br/>32 × 7 × 7 × 7"]
    C2 --> C3["Conv 3×3×3, 64 filters → BatchNorm → ReLU → MaxPool<br/>64 × 3 × 3 × 3"]
    C3 --> G["Global average pooling<br/>64 numbers"]
    G --> D["Dropout 0.3 → Linear layer → Sigmoid"]
    D --> O["Probability of malignancy"]
```

### Stages 2 and 3: 3D SE-ResNet

```mermaid
flowchart TB
    I["Input CT crop<br/>Stage 2: 1 × 28³, Stage 3: 1 × 48³"] --> S["Stem: Conv 3×3×3 → BatchNorm → ReLU<br/>(Stage 3 halves the size here)"]
    S --> R1["2 residual SE blocks<br/>width w"]
    R1 --> R2["2 residual SE blocks<br/>width 2w, size halved"]
    R2 --> R3["2 residual SE blocks<br/>width 4w, size halved"]
    R3 --> G["Global average pooling"]
    G --> D["Dropout 0.3 → Linear layer → Sigmoid"]
    D --> O["Probability of malignancy"]
```

Width w is 32 in Stage 2 (2.07M weights) and 16 in Stage 3 (0.52M weights).

### Inside one residual SE block

```mermaid
flowchart LR
    X["Input"] --> A["Conv 3×3×3<br/>BatchNorm<br/>ReLU"]
    A --> B["Conv 3×3×3<br/>BatchNorm"]
    B --> SE["Squeeze-and-excitation:<br/>average each channel → small 2-layer network<br/>→ one weight (0 to 1) per channel<br/>→ multiply each channel by its weight"]
    SE --> P(("+"))
    X -- "skip connection" --> P
    P --> Y["ReLU → Output"]
```

- The **skip connection** adds the block's input to its output, so each block only has to learn a correction. This makes deeper networks easier to train.
- The **squeeze-and-excitation** step lets the network turn up the feature channels that matter for the current nodule and turn down the rest.

### Training settings (Stages 2 and 3)

- **Data augmentation:** random flips along all three axes, 90° rotations, small shifts, small changes in brightness and contrast, and added noise. The network never sees exactly the same crop twice, which reduces memorising.
- **Loss:** binary cross-entropy, with malignant cases weighted more when they are the minority, and light label smoothing (0.05).
- **Optimiser:** AdamW, with a short warm-up followed by a cosine-shaped decrease of the learning rate, and gradient clipping.
- **Weight averaging:** a running average of the weights is kept during training and used for evaluation, which gives steadier results.
- **Test-time averaging:** each test nodule is scored in 8 flipped versions and the scores are averaged.
- **Early stopping:** training stops when the validation AUC has not improved for a set number of epochs.

## How the results are measured

- **AUC (area under the ROC curve):** the probability that a randomly chosen malignant nodule receives a higher score than a randomly chosen benign one. 0.5 means guessing, 1.0 means perfect ranking.
- **AUPRC (area under the precision-recall curve):** focuses on how well malignant nodules are found among all nodules flagged. A random model scores the share of malignant nodules.
- **Sensitivity (recall):** the share of malignant nodules that the model flags.
- **Specificity:** the share of benign nodules that the model correctly clears.
- **Precision:** of the nodules flagged as malignant, the share that truly are.
- **95% confidence interval (CI):** the range in which the true value is likely to lie, estimated by resampling the test data many times.
- **Cross-validation by patient:** the patients are divided into 5 groups; each group is used once for testing while the others are used for training. All nodules of one patient stay in the same group, so the model is never tested on a patient it has seen.

## Results

### Stage 1 and Stage 2: NoduleMNIST3D

| Model | Seeds | Test AUC | Test AUPRC |
|---|---|---|---|
| Stage 1: small 3D CNN | 1 | 0.907 | 0.750 |
| Stage 2: 3D SE-ResNet | 3 | 0.914 ± 0.009 | 0.746 ± 0.019 |
| Stage 2: average of the 3 seeds | – | 0.917 (95% CI 0.881–0.949) | 0.749 (95% CI 0.652–0.845) |

At the threshold chosen on the validation set (0.33), the Stage 2 model catches 56 of the 64 malignant test nodules and clears 195 of the 246 benign ones: **sensitivity 0.875, specificity 0.793, precision 0.523, accuracy 0.810**. Precision is lower because only one test nodule in five is malignant, so false alarms make up a large part of the flagged nodules.

![Test AUC](assets/test_auc.png)

![ROC and precision-recall](assets/roc_pr.png)

<p float="left">
  <img src="assets/confusion.png" width="45%" />
  <img src="assets/calibration.png" width="45%" />
</p>

![Training curves](assets/training_curves.png)

The validation AUC levels off at about 0.88 after roughly 25 epochs while the training loss keeps falling, and averaging three seeds adds only 0.003. Together these indicate that the 28 mm crops limit what any model can learn, which motivated Stage 3.

### Stage 3: full LIDC-IDRI

**Nodule labels.** Each LIDC-IDRI scan was read by up to four radiologists, who rated each nodule's likelihood of malignancy from 1 to 5. Nodules marked by at least three radiologists were kept, and the median rating was used: 1–2 as benign, 4–5 as malignant. Nodules with a median of 2.5 to 3.5 were left out as uncertain. This gives 616 nodules (315 benign, 301 malignant) from 422 patients.

**Crops.** A 64 mm cube was cut around each nodule and resampled to 1 mm voxels, so that every crop has the same physical size whatever the scanner. The network sees the central 48 mm, with densities limited to −1000 to 400 HU. To check that the crops are centred, the density at the centre of each crop was compared with points 15 mm away: the centre was denser in 93.8% of the crops, and the centre's density rose with nodule size (median −326 HU for 3–6 mm nodules, +30 HU above 20 mm), as expected for correctly centred nodules.

**Baseline.** To test whether the CNN learns more than size, it is compared with a logistic regression that uses only the nodule's diameter, trained on the same folds.

| Model | Test AUC, mean ± SD over 5 folds |
|---|---|
| 3D SE-ResNet (CNN) | 0.956 ± 0.031 |
| Nodule diameter only | 0.959 ± 0.018 |
| CNN and diameter combined | 0.966 ± 0.026 |

![LIDC results](assets/lidc_results.png)

*Left: test AUC of each model in each of the 5 folds. Right: AUC of the CNN minus AUC of diameter alone, within each nodule-size range, with 95% confidence intervals. Open grey points have fewer than 20 nodules of one class.*

Comparisons, with 95% confidence intervals from 2,000 resamples of patients:

| Comparison | Difference in AUC |
|---|---|
| CNN vs diameter, all nodules | −0.003 (−0.019 to +0.011) |
| CNN and diameter combined vs diameter, all nodules | +0.007 (−0.001 to +0.016) |
| CNN vs diameter, nodules 10–20 mm (134 malignant, 49 benign) | **+0.10 (+0.03 to +0.18)** |
| CNN vs diameter, nodules 6–10 mm (19 malignant, 207 benign) | −0.06 (−0.15 to +0.01) |

Nodules under 6 mm are almost all benign (1 malignant of 57) and nodules over 20 mm almost all malignant (2 benign of 145), so these ranges cannot compare the models.

**Interpretation.** Across all nodules, size alone separates benign from malignant very well (AUC 0.959), because the radiologists' ratings closely follow size and the uncertain middle cases are left out. The CNN reaches the same level. In the 10–20 mm range, where size is a weak clue, the CNN clearly outperforms size, which shows that it uses other features of the nodule's appearance.

## Reproducing the results

From the repository root, with Python 3.10 (on Linux or macOS use `python` instead of `py`).

Stages 1 and 2 (the dataset, about 30 MB, downloads automatically):

```
py -m pip install -r requirements.txt
py src/baseline.py
py src/train.py
py src/plot_logs.py
py src/make_figures.py --run runs/nodule3d_s28_w32
```

Stage 3 (requires the LIDC-IDRI download from The Cancer Imaging Archive, about 124 GB, plus `pip install pylidc` and a `pylidc.conf` file that points to the download):

```
py src/labels.py
py src/crops.py
py src/train_lidc.py
py src/analyze_lidc.py --run runs/lidc_strict_c48_w16
```

On a laptop CPU, `labels.py` takes a few minutes, `crops.py` about an hour and `train_lidc.py` about two hours. A stopped `train_lidc.py` continues from the last completed fold.

The outputs of these runs are in `results/`: training logs, metrics for every seed and fold, and every test prediction.

## Code

| File | Purpose |
|---|---|
| `src/baseline.py` | Stage 1: small 3D CNN on NoduleMNIST3D |
| `src/train.py` | Stage 2: 3D SE-ResNet, augmentation, weight averaging, test-time averaging and metrics |
| `src/labels.py` | Stage 3: nodule labels from the LIDC-IDRI radiologist annotations |
| `src/crops.py` | Stage 3: 64 mm crops at 1 mm voxels, with a picture to check centring |
| `src/train_lidc.py` | Stage 3: patient-grouped 5-fold training and the diameter-only baseline |
| `src/analyze_lidc.py` | Stage 3: CNN versus diameter overall, per size range and combined |
| `src/plot_logs.py`, `src/make_figures.py` | Figures for Stages 1 and 2 |

## Limitations

- The labels are radiologists' ratings of how likely a nodule is to be malignant, not confirmed diagnoses from biopsy or follow-up. The model therefore learns to predict the radiologists' judgement.
- The model classifies nodules that radiologists had already located; it does not search a scan for nodules.
- In Stage 3, five nodules from patients with two scans shared an identifier with a nodule from the other scan, so their crop may show the wrong nodule. These five are excluded from the Stage 3 comparisons (611 nodules), and `labels.py` now includes the scan in the identifier.
- Stage 3 uses one training run per fold, and the size-range results pool the five fold models.
- NoduleMNIST3D does not include patient identifiers, so Stages 1 and 2 cannot guarantee that one patient's nodules never appear in both the training and test sets.
