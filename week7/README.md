# Week 7: 1D CNN on raw ECG (Chagas)

Omar Aboukersh. Due Monday 21 December 2026.

**Task:** train a 1D CNN on Lead II in PyTorch (Colab), and compare it with the Week 5 and 6 models.

**Data:** SaMi-Trop (Chagas positive) and PTB-XL (negative). Signals are resampled to 400 Hz and band-pass filtered from 0.5 to 40 Hz. Each record gives one 5 s window, with no zero padding. The split is 60/20/20 at the patient level. The threshold is chosen on validation. All results are on the test set.

The data and the cached signals are not in this repo, because they are too large. The notebooks read them from Google Drive in Colab.

## Part 1: Main work (what was asked)

| File | What it is |
|---|---|
| [`week7_lead2_cnn.ipynb`](week7_lead2_cnn.ipynb) | The full pipeline: data load, filtering, patient split, CNN training and test metrics. Test AUROC 0.975 (sensitivity 0.91, specificity 0.92). |
| [`week7_model_comparison.csv`](week7_model_comparison.csv) | Week 6 models next to 4 CNNs. |
| [`week7_12lead_comparison.ipynb`](week7_12lead_comparison.ipynb) | Optional extra. It trains 4 CNNs: Lead II or 12 leads, each with and without batch norm and dropout. It writes the comparison table. |

### Comparison table (test set)

| Model | Input | AUROC | Sensitivity | Specificity | F1 |
|---|---|---|---|---|---|
| Logistic Regression (Week 6, CV) | features | 0.69 | 0.65 | | |
| Random Forest (Week 6, CV) | features | 0.79 | 0.87 | | |
| XGBoost (Week 6, CV) | features | 0.76 | 0.86 | | |
| XGBoost tuned (Week 6) | features | 0.81 | | | |
| 1D CNN A: Lead II, minimal | raw ECG, 5 s | 0.983 | 0.89 | 0.96 | 0.92 |
| **1D CNN B: Lead II, BN + dropout** | raw ECG, 5 s | **0.997** | 0.98 | 0.97 | 0.97 |
| 1D CNN C: 12 leads, minimal | raw ECG, 5 s | 0.977 | 0.92 | 0.93 | 0.92 |
| 1D CNN D: 12 leads, BN + dropout | raw ECG, 5 s | 0.994 | 0.97 | 0.94 | 0.95 |

Notes:
- The Week 6 numbers are cross-validation on a different split, so they are not a direct comparison.
- 12 leads did not beat Lead II (0.994 vs 0.997).
- The Challenge score is capped at about 0.11 on this data, because about 45% of the records are positive. So it cannot rank the models here.

## Part 2: Extra work ([`extra_work/`](extra_work/))

This part is not part of the task. I did it because the 0.997 score looked too high.

### Domain-shift tests

Files: [`domain_shift_tests.ipynb`](extra_work/domain_shift_tests.ipynb), [`domain_shift_summary.csv`](extra_work/domain_shift_summary.csv), [`spectrum_by_source.png`](extra_work/spectrum_by_source.png), [`saliency_examples.png`](extra_work/saliency_examples.png).

- Six non-heart features (power-line hum, noise, sample repetition) separate SaMi-Trop from PTB-XL with AUROC 1.000.
- A CNN that sees only the 45 to 150 Hz noise band also gets AUROC 1.000.
- When the QRS complexes are hidden, the best CNN drops from 0.997 to 0.68.
- Conclusion: the high score is mostly a hospital/device fingerprint, not Chagas.

### CODE-15% CNN

Files: [`code15_cnn.ipynb`](extra_work/code15_cnn.ipynb), [`code15_cnn_results.csv`](extra_work/code15_cnn_results.csv).

- In CODE-15%, both classes come from one source. So the strong between-hospital fingerprint from Part 1 cannot be there.
- A smaller fingerprint is still possible inside CODE-15%. Non-heart features still predict the label with AUROC 0.72 there. So a part of the CNN score can still come from recording differences, not only from Chagas.
- 26,129 ECGs from 23,274 patients.
- Lead II: test AUROC 0.82 (AUPRC 0.64, Challenge score at 2% prevalence 0.38).
- 12 leads: test AUROC 0.80.
- This is the more realistic number.

### Combined training (CODE-15% + SaMi-Trop + PTB-XL), like the 2025 Challenge

Files: [`combined_3source.ipynb`](extra_work/combined_3source.ipynb), [`combined_3source_results.csv`](extra_work/combined_3source_results.csv).

- On the CODE-15% test set, adding SaMi-Trop and PTB-XL did not help (AUROC 0.796 vs 0.803 for CODE-15% only).
- The CODE-15%-only model never saw SaMi-Trop or PTB-XL. It still separated them with AUROC 0.87. So it learned Chagas signs that transfer to another hospital.

Note: I know you said not to download CODE-15% yet. I used a subset (all positives plus 3 negatives per positive) only as extra practice. The main work in Part 1 does not use it.

### Running the extra notebooks

`code15_cnn.ipynb` and `combined_3source.ipynb` import [`ecg_utils.py`](extra_work/ecg_utils.py) (filters, CNN, training loop and metrics). In Colab, put `ecg_utils.py` in the Drive folder that the notebook sets as `PRIVATE`.

## Reading

Ribeiro et al. 2020 (Nature Communications), automatic ECG diagnosis with a deep neural network. Read; nothing to submit.
