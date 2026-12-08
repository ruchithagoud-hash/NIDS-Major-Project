"""Compare the saved 19-feature LR and RF on Test.txt (evaluation only; nothing is tuned here). Writes results/features_19/comparison_19_lr_rf.csv"""
import json, joblib, numpy as np, pandas as pd
import nids_common as nc, nids_common_19 as n19, r2l_tuning as rt
te = nc.add_derived_features(nc.load_raw("Test")); te["y"] = nc.map_labels(te); F = n19.FEATURES_19; rows = []
for name, f, mf in (("19 LR", n19.MODEL_FILE_19, n19.METADATA_FILE_19), ("19 RF", n19.MODEL_FILE_RF_19, n19.METADATA_FILE_RF_19)):
    m = joblib.load(n19.MODELS_19_DIR / f); P = m.predict_proba(te[F]); mult = json.loads((n19.MODELS_19_DIR / mf).read_text())["r2l_multiplier"]
    for tag, w in (("x1", 1), (f"x{mult} (selected)", mult)):
        if tag == "x1" and False: pass
        r = rt.metrics(te.y.values, (P * rt.weights(w)).argmax(1))
        d = dict(model=name, rule=tag, accuracy=r["accuracy"], macro_f1=r["macro_f1"], r2l_precision=r["precision"][3], r2l_recall=r["recall"][3], r2l_f1=r["f1"][3], r2l_fpr=r["fpr"][3],
                 u2r_precision=r["precision"][4], u2r_recall=r["recall"][4], u2r_f1=r["f1"][4])
        for i, c in enumerate(nc.CLASS_LABELS): d.update({f"{c}_precision": r["precision"][i], f"{c}_recall": r["recall"][i], f"{c}_f1": r["f1"][i]})
        rows.append(d)
pd.DataFrame(rows).round(4).to_csv(n19.RESULTS_19_DIR / "comparison_19_lr_rf.csv", index=False)
print(pd.DataFrame(rows).iloc[:, :11].round(4).to_string(index=False))
