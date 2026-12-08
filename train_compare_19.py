"""Train Logistic Regression and Random Forest (THREE classes: Normal, DOS, PROBE) on the 19-feature set
(16 features + duration, src_bytes, dst_bytes).

Run:  python train_compare_19.py
Same Train.txt / Test.txt, label mapping (R2L and U2R excluded) and model settings as train_compare.py
(imported, not copied). Test.txt is used once for the final evaluation; nothing is tuned on it.
Writes to models/features_19/ and results/features_19/.
"""
import json
import warnings
from datetime import datetime, timezone

import joblib
import sklearn

import nids_common as nc
import nids_common_19 as nc19
from train_compare import LR_PARAMS, RF_PARAMS, build_primary_models, run_experiment

warnings.filterwarnings("ignore")
FEATURES = nc19.FEATURES_19
train, test = nc.load_three_class("Train"), nc.load_three_class("Test")
res, fitted = run_experiment("features_19", "19 features, KDDTest+ (three classes)", build_primary_models(FEATURES),
                             train[FEATURES], test[FEATURES], train["y"], test["y"], nc19.RESULTS_19_DIR, FEATURES, run_cv=False)
nc19.MODELS_19_DIR.mkdir(parents=True, exist_ok=True)
for key, model in fitted.items():
    assert list(model.feature_names_in_) == FEATURES and [int(c) for c in model.classes_] == nc.CLASS_IDS
    joblib.dump(model, nc19.MODELS_19_DIR / nc19.MODEL_FILES_19[key], compress=3)
(nc19.MODELS_19_DIR / "model_metadata_19.json").write_text(json.dumps({
    "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "sklearn": sklearn.__version__,
    "features": FEATURES, "classes_note": "Three classes: Normal, DOS, PROBE (R2L/U2R excluded).",
    "note": "16 features + duration, src_bytes, dst_bytes. last_flag excluded. No class-probability multiplier is used (no R2L class).",
    "lr_params": LR_PARAMS, "rf_params": RF_PARAMS, "train_rows": len(train), "test_rows": len(test),
    "class_names": nc.CLASS_NAMES, "risk_levels": nc.RISK_LEVELS}, indent=2))
for k in res:
    print(k, {m: round(res[k][m], 4) for m in ("accuracy", "macro_f1")})
