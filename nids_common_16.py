"""16-feature experiment: the 11 features of nids_common.FEATURES plus five content features.

The 11-feature code in nids_common.py is untouched. `last_flag` (NSL-KDD difficulty
level) and attack-derived columns stay forbidden (nids_common.assert_no_leakage).
"""
import nids_common as nc

EXTRA_FEATURES = ["hot", "num_failed_logins", "root_shell", "num_compromised", "num_file_creations"]

# Fixed order used by training AND prediction: the 11 original features, then the five new ones.
FEATURES_16 = nc.FEATURES + EXTRA_FEATURES
nc.assert_no_leakage(FEATURES_16)
assert len(FEATURES_16) == 16 and len(set(FEATURES_16)) == 16

MODELS_16_DIR = nc.MODELS_DIR / "features_16"
RESULTS_16_DIR = nc.RESULTS_DIR / "features_16"
MODEL_FILES_16 = {"lr": "model_lr_16.pkl", "rf": "model_rf_16.pkl"}

# Input limits for the form. Wider than the Train.txt maxima so that valid Test.txt
# records (hot up to 101, num_file_creations up to 100) are accepted.
EXTRA_SPECS = {
    "hot":                dict(min=0, max=1000),
    "num_failed_logins":  dict(min=0, max=100),
    "root_shell":         dict(choices={"0": "No", "1": "Yes"}),
    "num_compromised":    dict(min=0, max=10000),
    "num_file_creations": dict(min=0, max=1000),
}
