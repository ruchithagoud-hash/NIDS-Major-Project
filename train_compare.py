"""Reproducible Logistic Regression vs Random Forest comparison on NSL-KDD (THREE classes: Normal, DOS, PROBE).

Run:  python train_compare.py

* Trains on NSL_Dataset/Train.txt, evaluates once on NSL_Dataset/Test.txt
  (the test file is never used for fitting or tuning).
* Both models get the same rows, the same 3-class target (R2L and U2R records are excluded), the same features in
  the same order, and are scored with exactly the same code.
* Writes everything to results/ and models/ (the original model.pkl is untouched; the earlier five-class models are archived in archive_five_class/).

Outputs
  models/model_lr.pkl, models/model_rf.pkl, models/model_metadata.json
  results/comparison_metrics.csv|json, per_class_metrics.csv, metrics.json
  results/classification_report_{lr,rf}.txt, confusion_matrix_{lr,rf}.{csv,png}
  results/model_comparison_chart.png, per_class_chart.png, label_mapping_report.csv
  results/supplementary/...  (side experiments, not used by the web app)
"""
import argparse
import json
import platform
import sys
import time
import warnings
from datetime import datetime, timezone

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_validate  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

import nids_common as nc  # noqa: E402

MODEL_NAMES = {"lr": "Logistic Regression", "rf": "Random Forest"}
COLORS = {"lr": "#2563eb", "rf": "#16a34a"}

LR_PARAMS = dict(max_iter=3000, class_weight="balanced", random_state=nc.RANDOM_STATE)
RF_PARAMS = dict(n_estimators=200, class_weight="balanced_subsample",
                 random_state=nc.RANDOM_STATE, n_jobs=-1)


# --------------------------------------------------------------- data prep ----
def prepare_data():
    train_raw, test_raw = nc.load_raw("Train"), nc.load_raw("Test")

    # Label check: every unique label in BOTH files must be mapped to Normal/DOS/PROBE or explicitly excluded
    # (R2L / U2R families). filter_three_class raises on anything else.
    rows = []
    for label in sorted(set(train_raw["attack"]) | set(test_raw["attack"])):
        if label in nc.ATTACK_MAP:
            cid, cname, used = nc.ATTACK_MAP[label], nc.CLASS_NAMES[nc.ATTACK_MAP[label]], "yes"
        elif label in nc.EXCLUDED_ATTACKS:
            cid, cname, used = "", "excluded (R2L/U2R family)", "no"
        else:
            raise ValueError(f"Unmapped attack label found: {label!r}")
        rows.append({"attack_label": label, "class_id": cid, "class_name": cname, "used_in_training_and_testing": used,
                     "train_count": int((train_raw["attack"] == label).sum()),
                     "test_count": int((test_raw["attack"] == label).sum())})
    label_report = pd.DataFrame(rows)
    train = nc.add_derived_features(nc.filter_three_class(train_raw)); train["y"] = nc.map_labels(train)
    test = nc.add_derived_features(nc.filter_three_class(test_raw));   test["y"] = nc.map_labels(test)
    print(f"  excluded R2L/U2R rows: train {len(train_raw) - len(train)}, test {len(test_raw) - len(test)}")
    return train, test, label_report


# ------------------------------------------------------------ model builders ----
def build_primary_models(features):
    lr = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(**LR_PARAMS))])
    rf = RandomForestClassifier(**RF_PARAMS)  # trees need no scaling
    return {"lr": lr, "rf": rf}


def build_full_models():
    """Supplementary experiment: every raw traffic column (one-hot for categoricals)."""
    cats = ["protocol_type", "service", "flag"]
    nums = [c for c in nc.RAW_COLUMNS if c not in cats + ["attack", "last_flag"]]
    onehot = OneHotEncoder(handle_unknown="ignore")
    lr_pre = ColumnTransformer([("num", StandardScaler(), nums), ("cat", onehot, cats)])
    rf_pre = ColumnTransformer([("num", "passthrough", nums), ("cat", onehot, cats)])
    return {"lr": Pipeline([("pre", lr_pre), ("clf", LogisticRegression(**LR_PARAMS))]),
            "rf": Pipeline([("pre", rf_pre), ("clf", RandomForestClassifier(**RF_PARAMS))])}, nums + cats


# ----------------------------------------------------------------- evaluation ----
def evaluate(model, X_train, y_train, X_test, y_test, run_cv):
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    pred = model.predict(X_test)
    predict_time = time.perf_counter() - t0

    labels = nc.CLASS_IDS
    out = {"accuracy": accuracy_score(y_test, pred)}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y_test, pred, average=avg, zero_division=0)
        out.update({f"{avg}_precision": p, f"{avg}_recall": r, f"{avg}_f1": f})
    p, r, f, s = precision_recall_fscore_support(y_test, pred, labels=labels, zero_division=0)
    out["per_class"] = {nc.CLASS_NAMES[c]: {"precision": p[i], "recall": r[i], "f1": f[i], "support": int(s[i])}
                        for i, c in enumerate(labels)}
    out["confusion_matrix"] = confusion_matrix(y_test, pred, labels=labels).tolist()
    out["classification_report"] = classification_report(
        y_test, pred, labels=labels, target_names=nc.CLASS_LABELS, digits=4, zero_division=0)
    out["train_time_s"] = train_time
    out["predict_time_s"] = predict_time
    out["predict_time_ms_per_sample"] = predict_time / len(X_test) * 1000
    out["classes_predicted"] = [nc.CLASS_NAMES[int(c)] for c in sorted(set(pred))]

    if run_cv:  # supplementary: 5-fold stratified CV on the TRAINING file only
        cv = cross_validate(clone(model), X_train, y_train, scoring=["accuracy", "f1_macro"],
                            cv=StratifiedKFold(5, shuffle=True, random_state=nc.RANDOM_STATE))
        out["cv_train_accuracy_mean"] = float(cv["test_accuracy"].mean())
        out["cv_train_macro_f1_mean"] = float(cv["test_f1_macro"].mean())
    return out, model, pred


def to_jsonable(o):
    if isinstance(o, dict):
        return {k: to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


# -------------------------------------------------------------------- plots ----
def plot_confusion(cm, title, path):
    cm = np.array(cm)
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(nc.CLASS_IDS)), nc.CLASS_LABELS)
    ax.set_yticks(range(len(nc.CLASS_IDS)), nc.CLASS_LABELS)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title(title)
    for i in range(len(nc.CLASS_IDS)):
        for j in range(len(nc.CLASS_IDS)):
            ax.text(j, i, f"{cm[i, j]}\n({norm[i, j] * 100:.1f}%)", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.5 else "#111827")
    fig.colorbar(im, ax=ax, fraction=0.046, label="Share of actual class")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_overall(res, title, path):
    metrics = [("accuracy", "Accuracy"), ("macro_precision", "Macro\nPrecision"), ("macro_recall", "Macro\nRecall"),
               ("macro_f1", "Macro F1"), ("weighted_f1", "Weighted F1")]
    x, w = np.arange(len(metrics)), 0.36
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for k, key in enumerate(("lr", "rf")):
        vals = [res[key][m] for m, _ in metrics]
        bars = ax.bar(x + (k - 0.5) * w, vals, w, label=MODEL_NAMES[key], color=COLORS[key])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, [m[1] for m in metrics])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (KDDTest+)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_per_class(res, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    x, w = np.arange(len(nc.CLASS_IDS)), 0.36
    for ax, metric in zip(axes, ("recall", "f1")):
        for k, key in enumerate(("lr", "rf")):
            vals = [res[key]["per_class"][c][metric] for c in nc.CLASS_LABELS]
            bars = ax.bar(x + (k - 0.5) * w, vals, w, label=MODEL_NAMES[key], color=COLORS[key])
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7.5)
        ax.set_xticks(x, [f"{c}\n(n={res['lr']['per_class'][c]['support']})" for c in nc.CLASS_LABELS])
        ax.set_title(f"Per-class {'recall' if metric == 'recall' else 'F1-score'}")
        ax.set_ylim(0, 1.08)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="upper right")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------- experiments ----
def run_experiment(name, title, models, X_train, X_test, y_train, y_test, out_dir, features, run_cv):
    out_dir.mkdir(parents=True, exist_ok=True)
    res, fitted = {}, {}
    for key, model in models.items():
        print(f"  [{name}] training + evaluating {MODEL_NAMES[key]} ...", flush=True)
        res[key], fitted[key], _ = evaluate(model, X_train, y_train, X_test, y_test, run_cv)

    overall_cols = ["accuracy", "macro_precision", "macro_recall", "macro_f1",
                    "weighted_precision", "weighted_recall", "weighted_f1",
                    "train_time_s", "predict_time_s", "predict_time_ms_per_sample"]
    if run_cv:
        overall_cols += ["cv_train_accuracy_mean", "cv_train_macro_f1_mean"]
    table = pd.DataFrame({MODEL_NAMES[k]: {c: res[k][c] for c in overall_cols} for k in res}).T
    table.index.name = "model"
    table.round(6).to_csv(out_dir / "comparison_metrics.csv")

    pc = [{"model": MODEL_NAMES[k], "class": c, **v} for k in res for c, v in res[k]["per_class"].items()]
    pd.DataFrame(pc).round(6).to_csv(out_dir / "per_class_metrics.csv", index=False)

    for k in res:
        (out_dir / f"classification_report_{k}.txt").write_text(
            f"{MODEL_NAMES[k]} - {title}\nFeatures ({len(features)}): {', '.join(features)}\n\n"
            + res[k]["classification_report"], encoding="utf-8")
        pd.DataFrame(res[k]["confusion_matrix"], index=[f"actual_{c}" for c in nc.CLASS_LABELS],
                     columns=[f"pred_{c}" for c in nc.CLASS_LABELS]).to_csv(out_dir / f"confusion_matrix_{k}.csv")
        plot_confusion(res[k]["confusion_matrix"], f"{MODEL_NAMES[k]} - confusion matrix",
                       out_dir / f"confusion_matrix_{k}.png")
    plot_overall(res, f"Logistic Regression vs Random Forest - {title}", out_dir / "model_comparison_chart.png")
    plot_per_class(res, f"{title}", out_dir / "per_class_chart.png")

    payload = {"experiment": name, "title": title, "features": list(features), "n_features": len(features),
               "train_rows": int(len(y_train)), "test_rows": int(len(y_test)),
               "class_names": nc.CLASS_NAMES, "models": res}
    (out_dir / "metrics.json").write_text(json.dumps(to_jsonable(payload), indent=2), encoding="utf-8")
    return res, fitted


def save_primary_models(fitted, res, features, train, test):
    nc.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(fitted["lr"], nc.MODELS_DIR / "model_lr.pkl", compress=3)
    joblib.dump(fitted["rf"], nc.MODELS_DIR / "model_rf.pkl", compress=3)
    scaler = fitted["lr"].named_steps["scaler"]
    meta = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features": list(features),
        "feature_order_note": "Inference DataFrames must use exactly this column order.",
        "excluded_features_note": ("last_flag (NSL-KDD difficulty level) is excluded: it is a dataset annotation, "
                                   "not observable traffic. attack-derived dummies are never used."),
        "class_names": {str(k): v for k, v in nc.CLASS_NAMES.items()},
        "risk_levels": {str(k): v for k, v in nc.RISK_LEVELS.items()},
        "attack_map": nc.ATTACK_MAP,
        "excluded_attacks": sorted(nc.EXCLUDED_ATTACKS),
        "classes_note": "Three-class system (Normal, DOS, PROBE). R2L and U2R records are excluded from training and evaluation.",
        "feature_encoding": {"flag_S0": "1 if flag == 'S0' else 0", "flag_SF": "1 if flag == 'SF' else 0",
                             "service_http": "1 if service == 'http' else 0"},
        "models": {
            "lr": {"file": "model_lr.pkl", "name": MODEL_NAMES["lr"], "pipeline": "StandardScaler -> LogisticRegression",
                   "params": LR_PARAMS,
                   "scaler_mean": dict(zip(features, scaler.mean_.tolist())),
                   "scaler_scale": dict(zip(features, scaler.scale_.tolist()))},
            "rf": {"file": "model_rf.pkl", "name": MODEL_NAMES["rf"], "pipeline": "RandomForestClassifier (no scaling)",
                   "params": {k: v for k, v in RF_PARAMS.items()}},
        },
        "train_rows": int(len(train)), "test_rows": int(len(test)),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
    }
    (nc.MODELS_DIR / "model_metadata.json").write_text(json.dumps(to_jsonable(meta), indent=2), encoding="utf-8")


def sanity_checks(fitted, features, label_report, test):
    nc.assert_no_leakage(features)
    assert list(features) == list(nc.FEATURES)
    for key, m in fitted.items():
        assert list(m.feature_names_in_) == list(features), f"{key}: feature order mismatch"
    kept = label_report[label_report["used_in_training_and_testing"] == "yes"]
    assert set(kept["class_id"]) == set(nc.CLASS_IDS), "every one of the three classes must have mapped labels"
    assert set(test["y"]) <= set(nc.CLASS_IDS)
    print("  checks passed: no leaky features, identical feature order for LR and RF, all labels mapped "
          f"({len(label_report)} unique labels, R2L/U2R excluded).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-cv", action="store_true", help="skip the 5-fold CV on the training file")
    ap.add_argument("--no-supplementary", action="store_true", help="skip the side experiments")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)

    print("Loading NSL-KDD ...")
    train, test, label_report = prepare_data()
    nc.RESULTS_DIR.mkdir(exist_ok=True)
    label_report.to_csv(nc.RESULTS_DIR / "label_mapping_report.csv", index=False)
    print(f"  train={len(train)} rows, test={len(test)} rows; unmapped labels: none")
    dist = pd.DataFrame({"train": train["y"].map(nc.CLASS_NAMES).value_counts(),
                         "test": test["y"].map(nc.CLASS_NAMES).value_counts()}).reindex(nc.CLASS_LABELS)
    dist.index.name = "class"
    dist.to_csv(nc.RESULTS_DIR / "class_distribution.csv")
    print(dist.to_string())

    # ---- PRIMARY experiment: 11 traffic features, used by the Flask app -------
    print("\nPRIMARY experiment (11 traffic features)")
    feats = nc.FEATURES
    res, fitted = run_experiment(
        "primary", "11 traffic features, KDDTest+", build_primary_models(feats),
        train[feats], test[feats], train["y"], test["y"], nc.RESULTS_DIR, feats, run_cv=not args.no_cv)
    sanity_checks(fitted, feats, label_report, test)
    save_primary_models(fitted, res, feats, train, test)

    # ---- SUPPLEMENTARY experiments (documented, not used by the app) ----------
    if not args.no_supplementary:
        sup = nc.RESULTS_DIR / "supplementary"
        print("\nSUPPLEMENTARY A: the original 12 features incl. last_flag (difficulty level)")
        f12 = nc.FEATURES_WITH_DIFFICULTY
        run_experiment("with_last_flag", "original 12 features incl. last_flag (difficulty level)",
                       build_primary_models(f12), train[f12], test[f12], train["y"], test["y"],
                       sup / "with_last_flag_12_features", f12, run_cv=False)
        print("\nSUPPLEMENTARY B: all 41 traffic columns (one-hot categoricals)")
        models, cols = build_full_models()
        run_experiment("all_41_features", "all 41 traffic columns", models,
                       train[cols], test[cols], train["y"], test["y"],
                       sup / "all_41_features", cols, run_cv=False)

    print("\n=== PRIMARY RESULTS (KDDTest+) ===")
    show = pd.read_csv(nc.RESULTS_DIR / "comparison_metrics.csv", index_col=0)
    print(show.round(4).T.to_string())
    for k in res:
        print(f"{MODEL_NAMES[k]} predicted classes: {res[k]['classes_predicted']}")
    print("\nDone. Models in models/, results in results/.")


if __name__ == "__main__":
    sys.exit(main())
