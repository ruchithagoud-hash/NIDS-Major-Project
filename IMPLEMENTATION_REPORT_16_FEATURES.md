# 16-feature experiment: implementation report

## Summary
Five NSL-KDD content features (`hot`, `num_failed_logins`, `root_shell`, `num_compromised`, `num_file_creations`) were added to the
11 existing features to make a separate 16-feature model pair (Logistic Regression, Random Forest). Both feature sets are available in
the dashboard. `last_flag` and all attack-derived columns are not used (`nids_common.assert_no_leakage` is applied to the 16-feature list).

**Result (measured on the untouched Test.txt, 22,544 rows): the 16-feature models did NOT improve overall performance.**
Macro-F1 fell for both algorithms, R2L got worse for both algorithms, and U2R improved only for Logistic Regression.
The 11-feature models remain the better overall choice, so the dashboard defaults to the 11-feature set.

## Overall (Test.txt)
| Model | Features | Accuracy | Macro precision | Macro recall | Macro-F1 |
|---|---|---|---|---|---|
| Logistic Regression | 11 | 0.7124 | 0.5453 | 0.5942 | 0.5183 |
| Logistic Regression | 16 | 0.7119 | 0.5900 | 0.6248 | 0.4972 |
| Random Forest | 11 | 0.6985 | 0.6006 | 0.4686 | 0.4669 |
| Random Forest | 16 | 0.7102 | 0.6005 | 0.4617 | 0.4556 |

## Per-class precision / recall / F1 (11 -> 16 features)
| Model | Class | Precision | Recall | F1 |
|---|---|---|---|---|
| LR | Normal | 0.710 -> 0.697 | 0.870 -> 0.894 | 0.782 -> 0.783 |
| LR | DOS | 0.892 -> 0.881 | 0.694 -> 0.693 | 0.781 -> 0.776 |
| LR | PROBE | 0.606 -> 0.584 | 0.779 -> 0.822 | 0.682 -> 0.683 |
| LR | **R2L** | 0.471 -> 0.712 | **0.181 -> 0.059 (worse)** | 0.261 -> 0.109 (worse) |
| LR | **U2R** | 0.048 -> 0.075 | **0.448 -> 0.657 (better)** | 0.086 -> 0.135 |
| RF | Normal | 0.622 -> 0.630 | 0.919 -> 0.928 | 0.742 -> 0.750 |
| RF | DOS | 0.884 -> 0.896 | 0.708 -> 0.745 | 0.786 -> 0.814 |
| RF | PROBE | 0.718 -> 0.724 | 0.584 -> 0.584 | 0.644 -> 0.646 |
| RF | **R2L** | 0.704 -> 0.680 | **0.043 -> 0.006 (worse)** | 0.081 -> 0.012 (worse) |
| RF | **U2R** | 0.074 -> 0.073 | **0.090 -> 0.045 (worse)** | 0.081 -> 0.056 (worse) |

## R2L and U2R, stated plainly
* **R2L (2,885 test rows):** worse with 16 features for both algorithms. LR now finds 171 of 2,885 (before 521); RF finds 17 (before 124).
  Most R2L rows are still predicted Normal (LR 1,855; RF 2,556). Precision rose for LR because it predicts R2L far less often.
* **U2R (only 67 test rows, so every figure is noisy; one record = 1.5 points of recall):** LR finds 44 of 67 (before 30), but
  precision stays under 8% (158 Normal rows are labelled U2R). RF finds 3 of 67 (before 6).
* **Random Forest** still predicts Normal for almost all R2L and U2R records with either feature set.
* A single sample record that is classified correctly (for example the U2R sample with LR/16 features) is not evidence of
  improvement; use the Test.txt figures above.
* Likely reasons (not tested further): R2L and U2R training counts are tiny (995 and 52), many R2L attacks (e.g. guess-password
  style connections) look like normal logins, and Test.txt contains attack types missing from Train.txt.

Confusion matrices: `results/comparison_11_vs_16/confusion_matrix_{logistic,random}_{11,16}.csv`.

## Verification (test_feature_sets.py: 50/50 checks pass, plus a real-browser run)
* 16-feature list = the 11 features followed by the 5 new ones; no `last_flag`; all four models carry the expected feature order.
* For 800 random Test.txt rows the app's validation/encoding produces exactly the training-side feature matrix, and app predictions
  equal `model.predict` for LR and RF on both feature sets.
* All routes (/, /dashboard, /prediction, /history, /predict, /results), the five sample buttons, input validation for the new
  fields, both algorithms on both feature sets, history, counters and 404 handling.
* Real-browser run: the five extra fields appear only for the 16-feature set, samples fill them, prediction and History work, and
  there is no horizontal overflow at phone width.

## Files
New: `nids_common_16.py`, `train_compare_16.py`, `compare_11_vs_16.py`, `test_feature_sets.py`, `models/features_16/` (model_lr_16.pkl,
model_rf_16.pkl, model_metadata_16.json), `results/features_16/`, `results/comparison_11_vs_16/`, this report.
Modified: `app.py` (feature-set registry, `features` form/JSON field, 5 extra validated fields, feature set stored in history),
`templates/prediction.html` (feature-set selector, section 5, R2L/U2R samples taken from real Test.txt rows, feature set in the result),
`templates/dashboard.html` (model availability for both feature sets), `templates/history.html` (Features column).
Not modified: `nids_common.py`, `train_compare.py`, `models/*.pkl`, `model.pkl`, all existing `results/` files (checksums in
`backups/pre_16_feature/CHECKSUMS.txt`).
Retrain: `python train_compare_16.py` then `python compare_11_vs_16.py`. Same settings as the 11-feature models.
Limits: the app still does manual feature entry only; results are offline NSL-KDD evaluations, not live-network performance.
