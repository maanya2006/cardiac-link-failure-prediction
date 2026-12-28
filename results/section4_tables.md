# Section 4 tables (generated)

## Model comparison: all test examples

| Cutoff | Model | Share bad | PR-AUC [95% CI] | ROC-AUC [95% CI] | Precision | Recall | F1 | False alarm rate | Brier |
|---|---|---|---|---|---|---|---|---|---|
| 2% | Threshold rule | 0.403 | 0.92 [0.89, 0.95] | 0.94 [0.92, 0.96] | 0.86 | 0.81 | 0.83 | 0.09 |  |
| 2% | Logistic regression | 0.403 | 0.94 [0.91, 0.96] | 0.95 [0.93, 0.96] | 0.88 | 0.81 | 0.84 | 0.07 | 0.093 |
| 2% | Random forest | 0.403 | 0.94 [0.92, 0.96] | 0.95 [0.93, 0.96] | 0.93 | 0.80 | 0.86 | 0.04 | 0.076 |
| 2% | Oracle (knows true signal) | 0.403 | 0.95 [0.92, 0.96] | 0.95 [0.93, 0.97] |  |  |  |  | 0.072 |
| 5% | Threshold rule | 0.366 | 0.91 [0.87, 0.94] | 0.94 [0.92, 0.96] | 0.85 | 0.79 | 0.82 | 0.08 |  |
| 5% | Logistic regression | 0.366 | 0.93 [0.89, 0.96] | 0.94 [0.92, 0.96] | 0.91 | 0.79 | 0.84 | 0.04 | 0.089 |
| 5% | Random forest | 0.366 | 0.94 [0.90, 0.96] | 0.95 [0.93, 0.96] | 0.96 | 0.78 | 0.86 | 0.02 | 0.071 |
| 5% | Oracle (knows true signal) | 0.366 | 0.94 [0.90, 0.96] | 0.95 [0.93, 0.97] |  |  |  |  | 0.067 |
| 10% | Threshold rule | 0.340 | 0.91 [0.87, 0.94] | 0.94 [0.92, 0.96] | 0.87 | 0.77 | 0.82 | 0.06 |  |
| 10% | Logistic regression | 0.340 | 0.92 [0.89, 0.95] | 0.95 [0.92, 0.96] | 0.90 | 0.77 | 0.83 | 0.04 | 0.085 |
| 10% | Random forest | 0.340 | 0.93 [0.89, 0.96] | 0.95 [0.93, 0.97] | 0.96 | 0.77 | 0.86 | 0.02 | 0.070 |
| 10% | Oracle (knows true signal) | 0.340 | 0.93 [0.90, 0.96] | 0.95 [0.93, 0.97] |  |  |  |  | 0.066 |

## Model comparison: current batch good

| Cutoff | Model | Share bad | PR-AUC [95% CI] | ROC-AUC [95% CI] | Precision | Recall | F1 | False alarm rate | Brier |
|---|---|---|---|---|---|---|---|---|---|
| 2% | Threshold rule | 0.120 | 0.30 [0.26, 0.35] | 0.81 [0.77, 0.85] | 0.36 | 0.27 | 0.31 | 0.07 |  |
| 2% | Logistic regression | 0.120 | 0.34 [0.29, 0.40] | 0.82 [0.78, 0.85] | 0.40 | 0.21 | 0.27 | 0.04 | 0.105 |
| 2% | Random forest | 0.120 | 0.36 [0.31, 0.42] | 0.82 [0.78, 0.86] | 0.56 | 0.14 | 0.23 | 0.02 | 0.089 |
| 2% | Oracle (knows true signal) | 0.120 | 0.39 [0.32, 0.45] | 0.83 [0.79, 0.87] |  |  |  |  | 0.086 |
| 5% | Threshold rule | 0.107 | 0.25 [0.22, 0.29] | 0.80 [0.76, 0.84] | 0.28 | 0.21 | 0.24 | 0.06 |  |
| 5% | Logistic regression | 0.107 | 0.27 [0.23, 0.32] | 0.80 [0.76, 0.84] | 0.35 | 0.12 | 0.17 | 0.03 | 0.099 |
| 5% | Random forest | 0.107 | 0.30 [0.25, 0.35] | 0.81 [0.77, 0.84] | 0.57 | 0.04 | 0.08 | 0.00 | 0.083 |
| 5% | Oracle (knows true signal) | 0.107 | 0.31 [0.25, 0.36] | 0.81 [0.77, 0.85] |  |  |  |  | 0.081 |
| 10% | Threshold rule | 0.100 | 0.26 [0.22, 0.32] | 0.82 [0.78, 0.85] | 0.31 | 0.18 | 0.23 | 0.05 |  |
| 10% | Logistic regression | 0.100 | 0.29 [0.23, 0.35] | 0.82 [0.78, 0.85] | 0.40 | 0.12 | 0.19 | 0.02 | 0.088 |
| 10% | Random forest | 0.100 | 0.32 [0.26, 0.38] | 0.82 [0.78, 0.86] | 0.72 | 0.05 | 0.10 | 0.00 | 0.077 |
| 10% | Oracle (knows true signal) | 0.100 | 0.33 [0.26, 0.39] | 0.83 [0.79, 0.86] |  |  |  |  | 0.075 |

## Difference from the threshold rule (PR-AUC)

| Cutoff | Group | Model | Difference [95% CI] | Better than rule |
|---|---|---|---|---|
| 2% | All test examples | Logistic regression | 0.014 [0.009, 0.021] | yes |
| 2% | All test examples | Random forest | 0.021 [0.013, 0.031] | yes |
| 2% | Current batch good | Logistic regression | 0.035 [0.022, 0.046] | yes |
| 2% | Current batch good | Random forest | 0.059 [0.037, 0.079] | yes |
| 5% | All test examples | Logistic regression | 0.016 [0.010, 0.023] | yes |
| 5% | All test examples | Random forest | 0.022 [0.014, 0.034] | yes |
| 5% | Current batch good | Logistic regression | 0.023 [0.012, 0.035] | yes |
| 5% | Current batch good | Random forest | 0.048 [0.025, 0.071] | yes |
| 10% | All test examples | Logistic regression | 0.014 [0.009, 0.021] | yes |
| 10% | All test examples | Random forest | 0.021 [0.014, 0.033] | yes |
| 10% | Current batch good | Logistic regression | 0.028 [0.014, 0.041] | yes |
| 10% | Current batch good | Random forest | 0.059 [0.034, 0.078] | yes |
