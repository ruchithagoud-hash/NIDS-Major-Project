"""Compare the saved 11-feature and 16-feature models on the untouched Test.txt.

Run:  python compare_11_vs_16.py      (needs models/ and models/features_16/ from the training scripts)
Loads the saved models only; nothing is retrained. Writes results/comparison_11_vs_16/.
"""
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

import nids_common as nc
import nids_common_16 as nc16

warnings.filterwarnings("ignore")
OUT = nc.RESULTS_DIR / "comparison_11_vs_16"; OUT.mkdir(parents=True, exist_ok=True)
test = nc.add_derived_features(nc.load_raw("Test")); test["y"] = nc.map_labels(test)
y = test["y"]
runs = {}
for algo, name in (("lr", "Logistic Regression"), ("rf", "Random Forest")):
    for fs, feats, path in ((11, nc.FEATURES, nc.MODELS_DIR / f"model_{algo}.pkl"),
                            (16, nc16.FEATURES_16, nc16.MODELS_16_DIR / nc16.MODEL_FILES_16[algo])):
        m = joblib.load(path); assert list(m.feature_names_in_) == feats
        runs[(name, fs)] = m.predict(test[feats])
per, overall = [], []
for (name, fs), p in runs.items():
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=range(5), zero_division=0)
    for i, c in enumerate(nc.CLASS_LABELS):
        per.append(dict(model=name, features=fs, **{"class": c}, precision=pr[i], recall=rc[i], f1=f1[i], support=int(sup[i])))
    overall.append(dict(model=name, features=fs, accuracy=accuracy_score(y, p), macro_precision=pr.mean(), macro_recall=rc.mean(), macro_f1=f1.mean()))
    pd.DataFrame(confusion_matrix(y, p, labels=range(5)), index=[f"actual_{c}" for c in nc.CLASS_LABELS],
                 columns=[f"pred_{c}" for c in nc.CLASS_LABELS]).to_csv(OUT / f"confusion_matrix_{name.split()[0].lower()}_{fs}.csv")
per, overall = pd.DataFrame(per), pd.DataFrame(overall)
per.round(4).to_csv(OUT / "per_class_11_vs_16.csv", index=False); overall.round(4).to_csv(OUT / "overall_11_vs_16.csv", index=False)
# change from 11 to 16 features (positive = 16 higher)
d = per.pivot_table(index=["model", "class"], columns="features", values=["precision", "recall", "f1"])
delta = pd.DataFrame({f"{m}_change_16_minus_11": d[m][16] - d[m][11] for m in ("precision", "recall", "f1")}).reset_index()
delta.round(4).to_csv(OUT / "per_class_change_16_minus_11.csv", index=False)
print(overall.round(4).to_string(index=False)); print(per[per["class"].isin(["R2L", "U2R"])].round(4).to_string(index=False))
