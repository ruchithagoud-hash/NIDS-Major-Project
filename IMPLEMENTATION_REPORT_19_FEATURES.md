# Option B: experimental 19-feature Logistic Regression (NSL-KDD)

19 features = the 16 features + `duration`, `src_bytes`, `dst_bytes`. `last_flag` and all label/annotation columns are never used.
Logistic Regression only. A 19-feature Random Forest was NOT trained or validated; the app rejects it.

## Method
- R2L probability multiplier chosen on Train.txt only: attack-type-grouped 5-fold CV, grid [1,2,3,5,8,12,20,30,50,80], criterion macro-F1 -> x8
  (`results/features_19/cv_multiplier_selection.csv`). Final model fitted on all of Train.txt, then evaluated once on the untouched Test.txt. Nothing was tuned on Test.txt.
- Multiplier is a decision rule (P(R2L) x 8 before argmax); the model itself is unchanged. It is stored in `models/features_19/model_metadata_19.json` and read by the app.

## Results on Test.txt (22,544 rows)
| Model | Accuracy | Macro-F1 | R2L precision | R2L recall | R2L F1 | R2L false-positive rate | U2R recall |
|---|---|---|---|---|---|---|---|
| 11 LR (x1, as shipped) | 0.7124 | 0.5183 | 0.4706 | 0.1806 | 0.2610 | 0.0298 | 0.4478 |
| 11 RF | 0.6985 | 0.4669 | 0.7045 | 0.0430 | 0.0810 | 0.0026 | 0.0896 |
| 16 LR (x1) | 0.7119 | 0.4972 | 0.7125 | 0.0593 | 0.1094 | 0.0035 | 0.6567 |
| 16 RF | 0.7102 | 0.4556 | 0.6800 | 0.0059 | 0.0117 | 0.0004 | 0.0448 |
| 19 LR, no multiplier (x1) | 0.7113 | 0.4945 | 0.6593 | 0.0516 | 0.0958 | 0.0039 | 0.6716 |
| **19 LR, x8 (experimental)** | **0.7454** | **0.6340** | 0.6874 | **0.3795** | 0.4891 | 0.0253 | 0.5224 |
| reference: 16 LR with CV-chosen x5 | 0.7333 | 0.5802 | 0.6723 | 0.2617 | 0.3767 | 0.0187 | 0.5224 |

Per-class precision/recall/F1 and confusion matrices: `results/features_19/`.

## Honest reading
- The 38% R2L recall reproduces (37.95%) and was verified, not assumed.
- The gain has two sources: the x8 multiplier (16 LR with x5 already reaches R2L recall 26.2%) and the three extra features (19 LR x8 is higher still). Both are on one train/test split.
- Costs: R2L false-positive rate rises from 0.4% to 2.5%; U2R recall falls from 67% to 52%; Normal precision stays ~0.72.
- Test.txt contains attack types absent from Train.txt, so results do not transfer to other data automatically.
- Confidence is the model's probability of the chosen class, not a guarantee. E.g. the dashboard's R2L sample button (Test row 7) is still predicted Normal (99.14%) by the 19-feature model; the multiplier only helps in aggregate.
- Single samples are not evidence of improvement.

## Files
Created: `nids_common_19.py`, `r2l_tuning.py`, `train_compare_19.py`, `compare_11_16_19.py`, `models/features_19/*`, `results/features_19/*`, this report, `backups/pre_19_feature/`.
Modified: `app.py`, `templates/prediction.html`, `test_feature_sets.py` (originals saved in `backups/pre_19_feature/`).
11/16-feature models, results and templates other than prediction.html are byte-identical (checksums verified).

## Run
```
pip install -r requirements.txt     # scikit-learn 1.9.1 as used for training
python app.py                       # open http://127.0.0.1:5000/prediction, choose the 19-feature set
python test_feature_sets.py         # 67 checks
python train_compare_19.py          # optional: retrain 19-feature model
```
