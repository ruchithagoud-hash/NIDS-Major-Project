# 19-feature Random Forest (same 19 features as the 19-feature LR)

## Method (Train.txt only; Test.txt used once, afterwards)
- Grid of 12 settings (class_weight None/balanced/balanced_subsample x min_samples_leaf 1/3/5/10, 200 trees), scored by attack-type-grouped 5-fold CV macro-F1: `results/features_19/cv_rf_settings_19.csv`.
- Selected: class_weight=balanced, min_samples_leaf=10 (CV macro-F1 0.2987; differences between the top settings were small).
- R2L multiplier: rule fixed beforehand = adopt >1 only if grouped-CV macro-F1 gains >= 0.01 over x1. CV best x3 (+0.0406) -> adopted x3 (`cv_multiplier_selection_rf_19.csv`).
- Grouped CV macro-F1 is low (~0.3) because whole attack types are held out of training in each fold; it is for selection, not an accuracy estimate.

## Test.txt results (22,544 rows)
| Model / rule | Accuracy | Macro-F1 | R2L precision | R2L recall | R2L F1 | R2L FP rate | U2R precision | U2R recall | U2R F1 |
|---|---|---|---|---|---|---|---|---|---|
| 19 LR x1 | 0.7113 | 0.4945 | 0.6593 | 0.0516 | 0.0958 | 0.0039 | 0.0741 | 0.6716 | 0.1335 |
| **19 LR x8 (selected)** | 0.7454 | **0.6340** | 0.6874 | **0.3795** | **0.4891** | 0.0253 | 0.3271 | **0.5224** | **0.4023** |
| 19 RF x1 | 0.7548 | 0.5389 | 0.9181 | 0.0544 | 0.1027 | 0.0007 | 0.2308 | 0.2687 | 0.2483 |
| **19 RF x3 (selected)** | **0.7609** | 0.5560 | 0.7958 | 0.1189 | 0.2069 | 0.0045 | 0.2708 | 0.1940 | 0.2261 |

RF x3 per-class (P/R/F1): Normal 0.681/0.968/0.799, DOS 0.947/0.783/0.857, PROBE 0.747/0.643/0.691, R2L 0.796/0.119/0.207, U2R 0.271/0.194/0.226. Confusion matrices and per-class files: `results/features_19/*_rf_19_*.csv`, `comparison_19_lr_rf.csv`.

## Honest conclusion
- RF is NOT better overall. It has the higher accuracy (0.761 vs 0.745) and fewer R2L false positives, with better DOS/PROBE precision, but LR x8 is clearly better on macro-F1 (0.634 vs 0.556), R2L recall (38% vs 12%) and U2R recall (52% vs 19%).
- RF still misses 2,323 of 2,702 R2L records (labelled Normal). The R2L probabilities it gives are low, so the multiplier helps little.
- Genuine predictions on the real dataset samples (no forcing):
  | Sample | LR | RF |
  |---|---|---|
  | R2L (Test row 7) | Normal 99.14% (R2L 0.55%) | Normal 78.40% (R2L 14.98%) |
  | U2R (Test row 37) | U2R 93.58% | Normal 61.53% (U2R 26.80%) |
  Both models miss the R2L sample; only LR detects the U2R sample. Single samples are not evidence of overall quality.

## Files
New: `train_compare_19_rf.py`, `compare_19_lr_rf.py`, `models/features_19/model_rf_19.pkl`, `model_metadata_rf_19.json`, `results/features_19/*rf*`, `comparison_19_lr_rf.csv`, this report, `backups/pre_19_rf/`.
Modified: `app.py` (19 RF loaded/allowed, per-model multiplier from metadata), `templates/prediction.html` (RF no longer disabled for 19; note wording), `nids_common_19.py` (two filename constants), `test_feature_sets.py` (81 checks). Originals are in `backups/pre_19_rf/`.
All 11/16 models/results and the 19 LR model/results are byte-identical (checksums in `backups/pre_19_rf/CHECKSUMS_models_results.txt` verified).

## Run
`pip install -r requirements.txt` -> `python app.py` -> /prediction -> choose 19 features, then LR or RF. Tests: `python test_feature_sets.py`. Retrain: `python train_compare_19_rf.py`.
