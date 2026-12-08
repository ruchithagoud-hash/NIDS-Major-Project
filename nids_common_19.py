"""19-feature experiment: the 16 features of nids_common_16.FEATURES_16 plus duration, src_bytes, dst_bytes.

Nothing in nids_common.py / nids_common_16.py is changed. `last_flag` and attack-derived columns stay forbidden.
Both Logistic Regression and Random Forest are trained for this feature set (three classes).
"""
import nids_common as nc
import nids_common_16 as n16

EXTRA_FEATURES_19 = ["duration", "src_bytes", "dst_bytes"]

# Fixed order used by training AND prediction: the 16 features, then the three new ones.
FEATURES_19 = n16.FEATURES_16 + EXTRA_FEATURES_19
nc.assert_no_leakage(FEATURES_19)
assert len(FEATURES_19) == 19 and len(set(FEATURES_19)) == 19

MODELS_19_DIR = nc.MODELS_DIR / "features_19"
RESULTS_19_DIR = nc.RESULTS_DIR / "features_19"
MODEL_FILES_19 = {"lr": "model_lr_19.pkl", "rf": "model_rf_19.pkl"}
METADATA_FILE_19 = "model_metadata_19.json"

# Form limits. Wider than the observed Train.txt/Test.txt maxima
# (duration 57,715; src_bytes 1,379,963,888; dst_bytes 1,309,937,401).
EXTRA_SPECS_19 = {
    "duration":  dict(min=0, max=100000),
    "src_bytes": dict(min=0, max=2000000000),
    "dst_bytes": dict(min=0, max=2000000000),
}
