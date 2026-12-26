# Detecting Chagas disease from ECGs

Practice project on the data of the [George B. Moody PhysioNet Challenge 2025](https://physionetchallenges.org/2025/): predict from a 12-lead ECG if a patient has Chagas disease. It goes from raw signals to a 1D CNN in PyTorch, one notebook at a time.

## Main result: the 0.997 score was not real

| Model | Data | Test AUROC |
|---|---|---|
| 1D CNN, Lead II | SaMi-Trop + PTB-XL | 0.997 |
| **1D CNN, Lead II** | **CODE-15%** | **0.82** |
| 1D CNN, 12 leads | CODE-15% | 0.80 |

The first score looks almost perfect. But all the patients with Chagas come from one dataset (SaMi-Trop), and all the patients without it come from another (PTB-XL). The model mostly learned which hospital recorded the ECG, not the disease.

How I tested this:

- **Six features that are not about the heart** (power-line hum, noise, repeated samples) separate the two datasets with AUROC 1.000.
- **A CNN that sees only the 45 to 150 Hz noise band** also gets AUROC 1.000.
- **With the heartbeats (QRS complexes) hidden,** the best CNN still gets 0.68.

In CODE-15%, positives and negatives come from the same source, so this shortcut is not there. That is why about 0.80 is the honest result. A smaller recording effect is still possible: in CODE-15%, features that are not about the heart reach AUROC 0.72.

![Frequency spectrum of the two sources](week7/3_spectrum_by_source.png)

Full results, with the method and the limits: [`week7/README.md`](week7/README.md).

## The steps

| Step | Notebook | What it does |
|---|---|---|
| 1 | [`week2_ecg_loading.ipynb`](week2_ecg_loading.ipynb) | Load ECG records and their metadata |
| 2 | [`week3_ecg_filtering.ipynb`](week3_ecg_filtering.ipynb) | Filter the signals |
| 3 | [`week4_feature_extraction.ipynb`](week4_feature_extraction.ipynb) | Extract features: heart rate, heart rate variability, QRS duration |
| 4 | [`week5_ml_baselines.ipynb`](week5_ml_baselines.ipynb), [`week5_xgboost&lightgbm_experiment.ipynb`](week5_xgboost%26lightgbm_experiment.ipynb) | First models, then XGBoost and LightGBM |
| 5 | [`week6_cv_xgboost.ipynb`](week6_cv_xgboost.ipynb) | Cross-validation: logistic regression 0.69, random forest 0.79, XGBoost 0.76 AUROC |
| 6 | [`week7/`](week7/) | 1D CNNs, the shortcut tests, and the honest test on CODE-15% |
| 7 | [`week8/week8_resnet.ipynb`](week8/week8_resnet.ipynb) | A 1D ResNet, then soft labels for the self-reported CODE-15% labels: about 0.80 AUROC, no clear gain over the CNN |

The models in steps 4 and 5 and the first CNNs use SaMi-Trop + PTB-XL, so the same warning applies to their scores.

## Tools

Python, PyTorch, scikit-learn, XGBoost, LightGBM, NeuroKit2, WFDB, SciPy, NumPy, pandas, Google Colab.

## Run it

1. Open a notebook in Google Colab or Jupyter.
2. Download the data. The ECG recordings are not in this repository: [CODE-15%](https://zenodo.org/records/4916206), [SaMi-Trop](https://zenodo.org/records/4905618), [PTB-XL](https://physionet.org/content/ptb-xl/).
3. Change the data paths. The notebooks for weeks 2 to 6 read local folders (`samitrop_wfdb/`, `ptbxl_wfdb/`). The week 7 and week 8 notebooks read my own Google Drive folders.

[`PHYSIONET_README.md`](PHYSIONET_README.md) explains how to convert the datasets.

## Credit

The scripts in the main folder (`team_code.py`, `helper_code.py`, `train_model.py`, `run_model.py`, `evaluate_model.py`, `prepare_*.py`) are the official [PhysioNet Challenge 2025 example](https://github.com/physionetchallenges/python-example-2025), under its BSD 2-Clause license ([`LICENSE`](LICENSE)). My work is in the `week*` notebooks and the `week7/` and `week8/` folders.

This is a study project, not a medical tool.
