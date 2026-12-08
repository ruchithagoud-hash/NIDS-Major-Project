"""Train Logistic Regression and Random Forest (THREE classes: Normal, DOS, PROBE) on the 16-feature set
(11 features + hot, num_failed_logins, root_shell, num_compromised, num_file_creations).

Run:  python train_compare_16.py
Same Train.txt / Test.txt, label mapping (R2L and U2R excluded) and model settings as train_compare.py
(imported, not copied). Test.txt is used once for the final evaluation; nothing is tuned on it.
Writes to models/features_16/ and results/features_16/.
"""
import json
import warnings
from datetime import datetime, timezone

import joblib
import sklearn

import nids_common as nc
import nids_common_16 as nc16
from train_compare import LR_PARAMS, RF_PARAMS, build_primary_models, run_experiment

warnings.filterwarnings("ignore")
FEATURES = nc16.FEATURES_16
train, test = nc.load_three_class("Train"), nc.load_three_class("Test")
res, fitted = run_experiment("features_16", "16 features, KDDTest+ (three classes)", build_primary_models(FEATURES),
                             train[FEATURES], test[FEATURES], train["y"], test["y"], nc16.RESULTS_16_DIR, FEATURES, run_cv=False)
nc16.MODELS_16_DIR.mkdir(parents=True, exist_ok=True)
for key, model in fitted.items():
    assert list(model.feature_names_in_) == FEATURES and [int(c) for c in model.classes_] == nc.CLASS_IDS
    joblib.dump(model, nc16.MODELS_16_DIR / nc16.MODEL_FILES_16[key], compress=3)
(nc16.MODELS_16_DIR / "model_metadata_16.json").write_text(json.dumps({
    "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "sklearn": sklearn.__version__,
    "features": FEATURES, "classes_note": "Three classes: Normal, DOS, PROBE (R2L/U2R excluded).",
    "note": "11 original features + hot, num_failed_logins, root_shell, num_compromised, num_file_creations. last_flag excluded.",
    "lr_params": LR_PARAMS, "rf_params": RF_PARAMS, "train_rows": len(train), "test_rows": len(test),
    "class_names": nc.CLASS_NAMES, "risk_levels": nc.RISK_LEVELS}, indent=2))
for k in res:
    print(k, {m: round(res[k][m], 4) for m in ("accuracy", "macro_f1")})
