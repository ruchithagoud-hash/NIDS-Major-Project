"""19-feature Random Forest (same 19 features as the 19-feature LR), selected by CV on Train.txt ONLY.

Run:  python train_compare_19_rf.py
1. Grid over class_weight x min_samples_leaf, scored by attack-type-grouped 5-fold CV (macro-F1 at the default rule).
2. R2L multiplier chosen by grouped CV on the chosen settings. It is adopted (>1) only if it improves CV macro-F1 by at least
   MIN_GAIN over x1; otherwise x1. (Threshold fixed before looking at results.)
3. Final fit on all of Train.txt; Test.txt is used once, afterwards, for evaluation only.
Writes only NEW files: models/features_19/model_rf_19.pkl, model_metadata_rf_19.json, results/features_19/*_rf_19*.csv.
"""
import itertools, json, warnings
from datetime import datetime, timezone
import joblib, numpy as np, pandas as pd, sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict

import nids_common as nc, nids_common_19 as nc19, r2l_tuning as rt

warnings.filterwarnings("ignore")
MIN_GAIN = 0.01
F = nc19.FEATURES_19
train_raw = nc.load_raw("Train"); test_raw = nc.load_raw("Test")
train = nc.add_derived_features(train_raw.copy()); train["y"] = nc.map_labels(train)
test = nc.add_derived_features(test_raw.copy());   test["y"] = nc.map_labels(test)
X, y = train[F], train.y.values
make = lambda cw, leaf: RandomForestClassifier(n_estimators=200, class_weight=cw, min_samples_leaf=leaf, random_state=42, n_jobs=-1)
folds = rt.grouped_folds(train_raw, y)

rows, oofs = [], {}
for cw, leaf in itertools.product([None, "balanced", "balanced_subsample"], [1, 3, 5, 10]):
    P = cross_val_predict(make(cw, leaf), X, y, cv=folds, method="predict_proba"); oofs[(cw, leaf)] = P
    m = rt.metrics(y, P.argmax(1))
    rows.append(dict(class_weight=str(cw), min_samples_leaf=leaf, cv_macro_f1=m["macro_f1"], cv_accuracy=m["accuracy"],
                     cv_r2l_recall=m["recall"][3], cv_r2l_precision=m["precision"][3], cv_u2r_recall=m["recall"][4], cv_r2l_fpr=m["fpr"][3]))
    print(rows[-1], flush=True)
grid = pd.DataFrame(rows)
nc19.RESULTS_19_DIR.mkdir(parents=True, exist_ok=True)
grid.round(4).to_csv(nc19.RESULTS_19_DIR / "cv_rf_settings_19.csv", index=False)
b = grid.loc[grid.cv_macro_f1.idxmax()]; cw = None if b.class_weight == "None" else b.class_weight; leaf = int(b.min_samples_leaf)
print("\nSelected RF settings (grouped CV, Train only):", cw, leaf)

P = oofs[(cw, leaf)]; mrows = []
for w in rt.GRID:
    m = rt.metrics(y, (P * rt.weights(w)).argmax(1))
    mrows.append(dict(r2l_multiplier=w, cv_grouped_macro_f1=m["macro_f1"], cv_grouped_r2l_recall=m["recall"][3], cv_grouped_r2l_precision=m["precision"][3], cv_grouped_r2l_fpr=m["fpr"][3]))
mt = pd.DataFrame(mrows); mt.round(4).to_csv(nc19.RESULTS_19_DIR / "cv_multiplier_selection_rf_19.csv", index=False); print(mt.round(4).to_string(index=False))
base = float(mt.loc[mt.r2l_multiplier == 1, "cv_grouped_macro_f1"].iloc[0]); top = mt.loc[mt.cv_grouped_macro_f1.idxmax()]
mult = int(top.r2l_multiplier) if top.cv_grouped_macro_f1 - base >= MIN_GAIN else 1
print(f"CV best multiplier x{int(top.r2l_multiplier)} (gain {top.cv_grouped_macro_f1 - base:+.4f} vs x1) -> adopted: x{mult}")

model = make(cw, leaf).fit(X, y); assert list(model.feature_names_in_) == F
joblib.dump(model, nc19.MODELS_19_DIR / "model_rf_19.pkl", compress=3)
(nc19.MODELS_19_DIR / "model_metadata_rf_19.json").write_text(json.dumps({
    "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "sklearn": sklearn.__version__, "algorithm": "Random Forest",
    "features": F, "n_estimators": 200, "class_weight": cw, "min_samples_leaf": leaf, "r2l_multiplier": mult,
    "settings_selected_by": "grouped-by-attack-type 5-fold CV macro-F1 on Train.txt only", "multiplier_rule": f"adopt >1 only if CV macro-F1 gain >= {MIN_GAIN}",
    "class_names": nc.CLASS_NAMES, "note": "Same 19 features as the 19-feature LR. last_flag excluded."}, indent=2))

PT = model.predict_proba(test[F])
for tag, w in (("default_x1", 1), (f"r2l_x{mult}", mult)):
    if tag == "r2l_x1": continue
    m = rt.metrics(test.y.values, (PT * rt.weights(w)).argmax(1))
    pd.DataFrame(m["cm"], index=[f"actual_{c}" for c in nc.CLASS_LABELS], columns=[f"pred_{c}" for c in nc.CLASS_LABELS]).to_csv(nc19.RESULTS_19_DIR / f"confusion_matrix_rf_19_{tag}.csv")
    pd.DataFrame({"class": nc.CLASS_LABELS, "precision": m["precision"], "recall": m["recall"], "f1": m["f1"], "false_positive_rate": m["fpr"]}).round(4).to_csv(nc19.RESULTS_19_DIR / f"per_class_rf_19_{tag}.csv", index=False)
    print(f"\nTest.txt, RF 19 features, {tag}: accuracy {m['accuracy']:.4f} macro-F1 {m['macro_f1']:.4f} R2L recall {m['recall'][3]:.4f} precision {m['precision'][3]:.4f} F1 {m['f1'][3]:.4f} FPR {m['fpr'][3]:.4f} U2R recall {m['recall'][4]:.4f}")
