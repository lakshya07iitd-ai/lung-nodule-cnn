# Does a bigger 3D CNN classify lung nodules better?

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-3D_CNN-EE4C2C?logo=pytorch&logoColor=white)
[![Data](https://img.shields.io/badge/data-NoduleMNIST3D-2b7bb9)](https://github.com/MedMNIST/MedMNIST)
[![Paper](https://img.shields.io/badge/arXiv-2110.14795-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2110.14795)
![Test AUC](https://img.shields.io/badge/test_AUC-0.914-success)

A small 3D CNN and a 2M-parameter 3D SE-ResNet, trained to call lung nodules benign or malignant from CT crops. On the same 310 test nodules the larger model scores a test AUC of 0.914 ± 0.009 over three seeds, against 0.907 for the small one. The gap is well inside the uncertainty, so the short answer on this data is: not by much.

![Sample nodules](assets/sample_nodules.png)

## Data

NoduleMNIST3D from MedMNIST v2 ([Yang et al., 2023](https://arxiv.org/abs/2110.14795)). Each sample is a 28 × 28 × 28 CT crop at 1 mm spacing, centred on a nodule, with a benign or malignant label. I used the official split:

| Split | Nodules | Malignant |
|---|---|---|
| train | 1,158 | 295 (25.5%) |
| validation | 165 | 42 (25.5%) |
| test | 310 | 64 (20.6%) |

The `.npz` file is about 30 MB and downloads on the first run.

## Results

Everything below is on the test split. The epoch and the decision threshold were picked on validation, and the test split was scored once at the end.

| Model | Seeds | Test AUC | Test AUPRC |
|---|---|---|---|
| Small 3D CNN | 1 | 0.907 | 0.750 |
| 3D SE-ResNet | 3 | 0.914 ± 0.009 | 0.746 ± 0.019 |
| 3D SE-ResNet, average of 3 seeds | – | 0.917 [0.881, 0.949] | 0.749 [0.652, 0.845] |

± is the standard deviation over seeds and brackets are bootstrap 95% intervals (1,000 resamples). With only 64 malignant test nodules the interval on AUC is about ±0.035 wide, so a difference of 0.01 between models means very little.

At the threshold chosen on validation (0.33), the seed-averaged model catches 56 of the 64 malignant nodules and clears 195 of the 246 benign ones:

| | |
|---|---|
| Sensitivity (recall) | 0.875 |
| Specificity | 0.793 |
| Precision | 0.523 |
| Accuracy | 0.810 |
| Sensitivity at 90% specificity | 0.766 |

Precision is low because only one test nodule in five is malignant: the 56 correct malignant calls come with 51 false alarms.

![Test AUC](assets/test_auc.png)

![ROC and precision-recall](assets/roc_pr.png)

<p float="left">
  <img src="assets/confusion.png" width="45%" />
  <img src="assets/calibration.png" width="45%" />
</p>

> [!NOTE]
> The probabilities run too high (ECE 0.156). The class-weighted loss pushes them up; temperature scaling on validation would fix most of it without changing AUC.

![Training curves](assets/training_curves.png)

Validation AUC flattens around 0.88 by epoch 25 for all three seeds while the training loss keeps falling, and averaging three seeds gains only 0.003. Both point at the data, not the model, as the limit: the crops are 28 mm across, the labels are radiologist ratings rather than biopsy results, and there are about 1,200 training nodules.

## Pipeline

```mermaid
flowchart LR
    A[28³ CT crop] --> B[augment: flips, 90° turns, shifts, intensity, noise]
    B --> C[3D SE-ResNet]
    C --> D[probability of malignancy]
    D --> E[best epoch on validation AUC]
    E --> F[test: average of 8 flipped views]
    F --> G[3 seeds, then their average]
```

**Small CNN** (`src/baseline.py`). Three blocks of Conv3d, BatchNorm, ReLU and max-pool (16, 32, 64 channels), global average pooling, dropout 0.3 and one linear layer. AdamW at 1e-3 for 30 epochs, BCE loss weighted about 2.9× toward malignant cases. Takes a few minutes on a laptop CPU.

**3D SE-ResNet** (`src/train.py`). A stem convolution, then three stages of two residual blocks each (32, 64 and 128 channels; stages 2 and 3 halve the size with a stride-2 convolution). Each block has a squeeze-and-excitation module that reweights its channels. 2.07M parameters in total. Training uses:

- random flips on all three axes, 90° axial rotations, shifts of up to 2 voxels, brightness and contrast changes and Gaussian noise
- AdamW (lr 2e-3, weight decay 0.05), 3 warm-up epochs then cosine decay, gradient clipping at 2
- class-weighted BCE with label smoothing 0.05
- an exponential moving average of the weights (decay 0.995), which is the copy that gets evaluated
- early stopping after 20 epochs without a gain in validation AUC

Each seed took about 3 hours on a laptop CPU.

## Reproduce the results

From the repository root, with Python 3.10:

```
py -m pip install -r requirements.txt
py src/baseline.py
py src/train.py
py src/plot_logs.py
py src/make_figures.py --run runs/nodule3d_s28_w32
```

`train.py` runs three seeds and writes to `runs/nodule3d_s28_w32/`. Use `--seeds 0 --epochs 5` for a quick check. On Linux or macOS replace `py` with `python`.

The saved outputs of my run are in `results/`: both training logs, `summary.json` with every metric for every seed, and the test predictions. The trained weights are not in the repo; `train.py` saves them to `runs/` as `best.pt`. `py src/make_figures.py` with no arguments redraws the figures from them.

## Follow the code

- `baseline.py` loads the three splits, trains the small CNN and prints test AUC and AUPRC for the best validation epoch.
- `train.py` holds the augmentation, the SE-ResNet, the moving average of the weights, the flip averaging at test time and the metrics (AUC, AUPRC, sensitivity at 90% specificity, ECE, Brier score, bootstrap intervals).
- `plot_logs.py` reads the training logs and draws the curves and the AUC comparison.
- `make_figures.py` reads the saved predictions and draws the ROC and precision-recall curves, the confusion matrix, the calibration plot and the sample nodules.

## Limitations

The benchmark has no patient IDs, so I can't check that two nodules from one patient never land in different splits. The test set is small. The labels come from radiologists' malignancy ratings, not pathology. These are results on a curated benchmark, not a clinical evaluation.

## Credits

Data: J. Yang, R. Shi, D. Wei et al., *MedMNIST v2: a large-scale lightweight benchmark for 2D and 3D biomedical image classification*, Scientific Data 10, 41 (2023). NoduleMNIST3D is derived from the LIDC-IDRI collection. See the [MedMNIST repository](https://github.com/MedMNIST/MedMNIST) for the data licence.
