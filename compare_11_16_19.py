"""Compare the six saved three-class models (LR and RF on 11, 16 and 19 features) on Test.txt.
Evaluation only: loads the saved models, nothing is trained or tuned here.
Run: python compare_11_16_19.py   -> results/comparison_11_16_19/{overall.csv, per_class.csv}"""
import joblib
import pandas as pd
import nids_common as nc, nids_common_16 as n16, nids_common_19 as n19
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

test = nc.load_three_class("Test")
sets = {"11": (nc.FEATURES, {"lr": nc.MODELS_DIR / "model_lr.pkl", "rf": nc.MODELS_DIR / "model_rf.pkl"}),
        "16": (n16.FEATURES_16, {k: n16.MODELS_16_DIR / f for k, f in n16.MODEL_FILES_16.items()}),
        "19": (n19.FEATURES_19, {k: n19.MODELS_19_DIR / f for k, f in n19.MODEL_FILES_19.items()})}
overall, per = [], []
for fs, (feats, paths) in sets.items():
    for key, path in paths.items():
        m = joblib.load(path); pred = m.predict(test[feats]); name = {"lr": "Logistic Regression", "rf": "Random Forest"}[key]
        _, _, mf, _ = precision_recall_fscore_support(test.y, pred, average="macro", zero_division=0)
        mp, mr, _, _ = precision_recall_fscore_support(test.y, pred, average="macro", zero_division=0)
        overall.append(dict(features=int(fs), model=name, accuracy=accuracy_score(test.y, pred), macro_precision=mp, macro_recall=mr, macro_f1=mf))
        p, r, f, s = precision_recall_fscore_support(test.y, pred, labels=nc.CLASS_IDS, zero_division=0)
        for i, c in enumerate(nc.CLASS_LABELS): per.append(dict(features=int(fs), model=name, **{"class": c}, precision=p[i], recall=r[i], f1=f[i], support=int(s[i])))
out = nc.RESULTS_DIR / "comparison_11_16_19"; out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(overall).round(4).to_csv(out / "overall.csv", index=False); pd.DataFrame(per).round(4).to_csv(out / "per_class.csv", index=False)
print(pd.DataFrame(overall).round(4).to_string(index=False)); print(pd.DataFrame(per).round(4).to_string(index=False))
