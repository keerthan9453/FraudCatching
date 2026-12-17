"""
EECS 4486 Project: Machine Learning for Fraud Detection (PaySim)

Runs every required step end to end and writes all results to an output folder:
  1. EDA (class balance, transaction types, amounts)        -> outputs/eda/
  2. Preprocessing (missing values, encoding, leakage drop,
     stratified 60/20/20 split, scaler fit on train only)    -> outputs/split_sizes.csv
  3. Two models: Logistic Regression and Random Forest
  4. Five scenarios: original, SMOTE oversampling and random undersampling,
     each at 1:1 and 7:3 (70% legit : 30% fraud) class ratios
     (resampling applied to the training set only)            -> outputs/class_distribution.csv
  5. Hyperparameter tuning on the validation set (PR-AUC)     -> outputs/tuning_log.csv
  6. Thresholds chosen on validation: best F1, and recall-first (highest
     precision subject to validation recall >= RECALL_TARGET), plus default 0.5
  7. Test-set metrics at all three thresholds                 -> outputs/results_test.csv
     TP/FP/FN/TN + recall/precision/F1/false alert rate table -> outputs/results_table.csv
     Recall-target trade-off (0.85/0.90/0.95 on validation)   -> outputs/recall_target_sweep_test.csv
  8. Plots: results tables, ROC, PR curves, importances       -> outputs/plots/
  9. Raw outputs (test labels, probabilities, predictions)    -> outputs/raw_predictions/

Usage:
    python fraud_pipeline.py --data PS_20174392719_1491204439457_log.csv
    python fraud_pipeline.py --data paysim.csv --nrows 1048575 --out outputs

The project dataset is the first 1,048,575 rows of the Kaggle PaySim file
(1,142 fraud cases). --nrows lets you take exactly that slice from the full file.
"""

import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score,
                             cohen_kappa_score, confusion_matrix, log_loss,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42

# Columns removed before training, with the reason (reported in the paper).
DROP_COLS = {
    "nameOrig": "customer ID, ~1M unique values; an identifier, not a behaviour",
    "nameDest": "recipient ID; identifier with very high cardinality",
    "isFlaggedFraud": "output of the simulator's own rule-based detector (flags "
                      "transfers > 200,000); derived from the fraud logic, so it "
                      "leaks label information and is not an input a model "
                      "should learn from",
}
MONEY_COLS = ["amount", "oldbalanceOrg", "newbalanceOrig",
              "oldbalanceDest", "newbalanceDest"]
TARGET = "isFraud"

MODELS = {
    "LogisticRegression": {
        "make": lambda p: LogisticRegression(max_iter=2000, solver="lbfgs",
                                             random_state=SEED, **p),
        "grid": {"C": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]},
    },
    "RandomForest": {
        "make": lambda p: RandomForestClassifier(n_estimators=100, n_jobs=-1,
                                                 random_state=SEED, **p),
        # max_features = number of input features m tried at each split (ch. 9)
        "grid": {"max_features": ["sqrt", 0.5], "max_depth": [10, 20, None],
                 "min_samples_leaf": [1, 5]},
    },
}

# Resampling ratios (training set only). sampling_strategy = minority / majority
# after resampling: 1.0 -> 50:50 (1:1); 3/7 -> 70% legit : 30% fraud (7:3).
RATIOS = {"1:1": 1.0, "7:3": 3 / 7}

SCENARIOS = {"Original": None}
for _tag, _r in RATIOS.items():
    SCENARIOS[f"SMOTE {_tag}"] = (lambda r=_r: SMOTE(
        sampling_strategy=r, k_neighbors=5, random_state=SEED))
for _tag, _r in RATIOS.items():
    SCENARIOS[f"Undersampling {_tag}"] = (lambda r=_r: RandomUnderSampler(
        sampling_strategy=r, random_state=SEED))

# Recall-first threshold rule (chosen on VALIDATION, never on test):
# among thresholds whose validation recall >= RECALL_TARGET, keep the one with
# the highest precision. Missing a fraud costs more than a false alert.
RECALL_TARGET = 0.851  # the course instructor's minimum recall
RECALL_SWEEP = [0.851, 0.90, 0.95]  # trade-off table (all chosen on validation)


# --------------------------------------------------------------------------- #
# 1. EDA
# --------------------------------------------------------------------------- #
def run_eda(df, out):
    d = os.path.join(out, "eda")
    os.makedirs(d, exist_ok=True)
    summary = {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "fraud": int(df[TARGET].sum()),
        "legit": int((df[TARGET] == 0).sum()),
        "fraud_rate_pct": float(100 * df[TARGET].mean()),
        "missing_values": {c: int(v) for c, v in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "isFlaggedFraud_count": int(df["isFlaggedFraud"].sum()),
        "unique_nameOrig": int(df["nameOrig"].nunique()),
        "unique_nameDest": int(df["nameDest"].nunique()),
        "step_range": [int(df["step"].min()), int(df["step"].max())],
    }
    with open(os.path.join(d, "eda_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    by_type = df.groupby("type")[TARGET].agg(transactions="count", fraud="sum")
    by_type["fraud_rate_pct"] = 100 * by_type["fraud"] / by_type["transactions"]
    by_type.to_csv(os.path.join(d, "fraud_by_type.csv"))

    df[MONEY_COLS + ["step"]].describe().T.to_csv(os.path.join(d, "numeric_describe.csv"))
    df.groupby(TARGET)[MONEY_COLS].median().T.to_csv(
        os.path.join(d, "median_by_class.csv"))

    # Balance-behaviour checks used in the leakage discussion
    fr = df[df[TARGET] == 1]
    lg = df[df[TARGET] == 0]
    patterns = pd.DataFrame({
        "pct_orig_drained_to_zero": [
            100 * (fr["newbalanceOrig"] == 0).mean(),
            100 * (lg["newbalanceOrig"] == 0).mean()],
        "pct_amount_equals_oldbalanceOrg": [
            100 * np.isclose(fr["amount"], fr["oldbalanceOrg"]).mean(),
            100 * np.isclose(lg["amount"], lg["oldbalanceOrg"]).mean()],
        "pct_dest_balances_both_zero": [
            100 * ((fr["oldbalanceDest"] == 0) & (fr["newbalanceDest"] == 0)).mean(),
            100 * ((lg["oldbalanceDest"] == 0) & (lg["newbalanceDest"] == 0)).mean()],
    }, index=["fraud", "legit"])
    patterns.to_csv(os.path.join(d, "balance_patterns.csv"))

    # Plots
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df[TARGET].value_counts().sort_index()
    ax.bar(["Legitimate (0)", "Fraud (1)"], counts.values, color=["#4C72B0", "#C44E52"])
    ax.set_yscale("log")
    ax.set_ylabel("Count (log scale)")
    ax.set_title("Class distribution")
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "class_distribution.png"), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    by_type["transactions"].plot.bar(ax=axes[0], color="#4C72B0")
    axes[0].set_title("Transactions by type")
    axes[0].set_ylabel("Count")
    by_type["fraud"].plot.bar(ax=axes[1], color="#C44E52")
    axes[1].set_title("Fraud cases by type")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "type_distribution.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    bins = np.linspace(0, np.log10(df["amount"].max() + 1), 60)
    ax.hist(np.log10(lg["amount"] + 1), bins=bins, density=True, alpha=0.6,
            label="Legitimate")
    ax.hist(np.log10(fr["amount"] + 1), bins=bins, density=True, alpha=0.6,
            label="Fraud", color="#C44E52")
    ax.set_xlabel("log10(amount + 1)")
    ax.set_ylabel("Density")
    ax.set_title("Transaction amount by class")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(d, "amount_by_class.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    step_rate = df.groupby("step")[TARGET].agg(["count", "sum"])
    ax.plot(step_rate.index, step_rate["count"], label="All transactions")
    ax2 = ax.twinx()
    ax2.plot(step_rate.index, step_rate["sum"], color="#C44E52", label="Fraud")
    ax.set_xlabel("step (hour of simulation)")
    ax.set_ylabel("Transactions")
    ax2.set_ylabel("Fraud cases", color="#C44E52")
    ax.set_title("Volume over time")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "step_volume.png"), dpi=150)
    plt.close(fig)
    return summary, by_type


# --------------------------------------------------------------------------- #
# 2. Preprocessing
# --------------------------------------------------------------------------- #
def build_features(df):
    """Stateless transforms only (no statistics learned from data)."""
    X = df.drop(columns=list(DROP_COLS) + [TARGET]).copy()
    for c in MONEY_COLS:
        X[c] = np.log1p(X[c].clip(lower=0))  # heavy right skew -> log scale
    X = pd.get_dummies(X, columns=["type"], prefix="type", dtype=float)
    return X, df[TARGET].astype(int).values


def split_and_scale(X, y, out):
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=SEED)
    X_va, X_te, y_va, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)

    scaler = StandardScaler().fit(X_tr)  # fit on training set ONLY
    cols = list(X.columns)
    X_tr = pd.DataFrame(scaler.transform(X_tr), columns=cols)
    X_va = pd.DataFrame(scaler.transform(X_va), columns=cols)
    X_te = pd.DataFrame(scaler.transform(X_te), columns=cols)

    sizes = pd.DataFrame([
        {"set": n, "total": len(yy), "positive": int(yy.sum()),
         "negative": int((yy == 0).sum()), "fraud_rate_pct": 100 * yy.mean()}
        for n, yy in [("train", y_tr), ("validation", y_va), ("test", y_te)]])
    sizes.to_csv(os.path.join(out, "split_sizes.csv"), index=False)
    return X_tr, X_va, X_te, y_tr, y_va, y_te, sizes


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def metrics_at(y, prob, thr):
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "threshold": thr, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "accuracy": (tp + tn) / len(y), "recall": rec, "precision": prec,
        "f1": f1, "FNR": 1 - rec, "false_alert_rate": 1 - prec if (tp + fp) else np.nan,
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "kappa": cohen_kappa_score(y, pred),
        "pr_auc": average_precision_score(y, prob), "roc_auc": roc_auc_score(y, prob),
        "log_loss": log_loss(y, np.clip(prob, 1e-15, 1 - 1e-15), labels=[0, 1]),
    }


def best_f1_threshold(y, prob):
    p, r, t = precision_recall_curve(y, prob)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    i = int(np.nanargmax(f1))
    return float(t[i]), float(f1[i])


def recall_target_threshold(y, prob, target):
    """Highest-precision threshold whose recall on (y, prob) is >= target.
    Returns (threshold, recall, precision) on the data it was chosen on."""
    p, r, t = precision_recall_curve(y, prob)
    p, r = p[:-1], r[:-1]
    ok = np.where(r >= target)[0]
    # argmax returns the first maximum, i.e. the LOWEST threshold among equally
    # precise ones: if precision is tied, catch as many frauds as possible.
    i = ok[np.argmax(p[ok])]
    return float(t[i]), float(r[i]), float(p[i])


# --------------------------------------------------------------------------- #
# Main experiment loop
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--nrows", type=int, default=None,
                    help="read only the first N rows (1048575 for the course version)")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    out = args.out
    for sub in ["plots", "raw_predictions", "models_info"]:
        os.makedirs(os.path.join(out, sub), exist_ok=True)

    t0 = time.time()
    df = pd.read_csv(args.data, nrows=args.nrows)
    print(f"Loaded {len(df):,} rows, {int(df[TARGET].sum()):,} fraud "
          f"({time.time()-t0:.1f}s)")

    summary, by_type = run_eda(df, out)
    print("Missing values:", sum(summary["missing_values"].values()))

    X, y = build_features(df)
    feature_names = list(X.columns)
    X_tr, X_va, X_te, y_tr, y_va, y_te, sizes = split_and_scale(X, y, out)
    print(sizes.to_string(index=False))
    del df, X

    rows, tuning, dist, sweep = [], [], [], []
    curves = {}  # (model, scenario) -> test probabilities
    val_probs = {}
    np.save(os.path.join(out, "raw_predictions", "y_val.npy"), y_va)

    for scen, make_sampler in SCENARIOS.items():
        if make_sampler is None:
            Xs, ys = X_tr, y_tr
        else:
            t = time.time()
            Xs, ys = make_sampler().fit_resample(X_tr, y_tr)
            print(f"[{scen}] resampled in {time.time()-t:.1f}s")
        dist.append({"scenario": scen, "total": len(ys), "positive": int(ys.sum()),
                     "negative": int((ys == 0).sum()),
                     "positive_pct": 100 * ys.mean()})
        print(f"[{scen}] train class counts: neg={int((ys==0).sum()):,} "
              f"pos={int(ys.sum()):,}")

        for mname, spec in MODELS.items():
            best = None
            for params in ParameterGrid(spec["grid"]):
                t = time.time()
                m = spec["make"](params).fit(Xs, ys)
                fit_s = time.time() - t
                pv = m.predict_proba(X_va)[:, 1]
                ap_va = average_precision_score(y_va, pv)
                tuning.append({"model": mname, "scenario": scen,
                               "params": json.dumps(params), "val_pr_auc": ap_va,
                               "fit_seconds": fit_s})
                print(f"  {mname:18s} {scen:13s} {params} val PR-AUC={ap_va:.4f} "
                      f"({fit_s:.1f}s)")
                if best is None or ap_va > best[0]:
                    best = (ap_va, params, m, pv, fit_s)

            ap_va, params, model, pv, fit_s = best
            thr, f1_va = best_f1_threshold(y_va, pv)
            thr_r, rec_va, prec_va = recall_target_threshold(y_va, pv, RECALL_TARGET)
            for tgt in RECALL_SWEEP:
                th_s, rv, pvv = recall_target_threshold(y_va, pv, tgt)
                sweep.append({"model": mname, "scenario": scen, "val_recall_target": tgt,
                              "threshold": th_s, "val_recall": rv, "val_precision": pvv})
            val_probs[(mname, scen)] = pv
            t = time.time()
            pt = model.predict_proba(X_te)[:, 1]
            pred_s = time.time() - t
            curves[(mname, scen)] = pt

            thr_label = f"val_recall>={RECALL_TARGET:.3f}"
            for label, th in [("default_0.5", 0.5), ("val_best_F1", thr),
                              (thr_label, thr_r)]:
                r = metrics_at(y_te, pt, th)
                r.update({"model": mname, "scenario": scen, "threshold_type": label,
                          "best_params": json.dumps(params), "val_pr_auc": ap_va,
                          "val_f1_at_thr": f1_va if label == "val_best_F1" else np.nan,
                          "val_recall_at_thr": rec_va if label == thr_label else np.nan,
                          "val_precision_at_thr": prec_va if label == thr_label else np.nan,
                          "fit_seconds": fit_s, "test_predict_seconds": pred_s,
                          "train_rows": len(ys)})
                rows.append(r)

            fname = f"{mname}_{scen.replace(' ', '_').replace(':', 'to')}"
            pd.DataFrame({"y_true": y_te, "prob_fraud": pt,
                          "pred_thr_0.5": (pt >= 0.5).astype(int),
                          f"pred_bestF1_thr_{thr:.6f}": (pt >= thr).astype(int),
                          f"pred_recall_first_thr_{thr_r:.6f}": (pt >= thr_r).astype(int)
                          }).to_csv(
                os.path.join(out, "raw_predictions", f"{fname}_test.csv"),
                index=False)
            np.save(os.path.join(out, "raw_predictions", f"{fname}_val_prob.npy"), pv)

            info = {"model": mname, "scenario": scen, "best_params": params,
                    "val_threshold_best_f1": thr,
                    f"val_threshold_recall_ge_{RECALL_TARGET}": thr_r}
            if mname == "LogisticRegression":
                info["coefficients"] = dict(zip(feature_names,
                                                model.coef_[0].round(4).tolist()))
            else:
                info["feature_importances"] = dict(zip(
                    feature_names, model.feature_importances_.round(4).tolist()))
            with open(os.path.join(out, "models_info", f"{fname}.json"), "w") as f:
                json.dump(info, f, indent=2)

    # ---------------- Save tables ----------------
    order = ["model", "scenario", "threshold_type", "threshold", "TP", "FP", "FN",
             "TN", "accuracy", "recall", "precision", "f1", "FNR",
             "false_alert_rate", "specificity", "kappa", "pr_auc", "roc_auc",
             "log_loss", "best_params",
             "val_pr_auc", "val_f1_at_thr", "val_recall_at_thr", "val_precision_at_thr", "fit_seconds", "test_predict_seconds",
             "train_rows"]
    res = pd.DataFrame(rows)[order]
    res.to_csv(os.path.join(out, "results_test.csv"), index=False)
    pd.DataFrame(tuning).to_csv(os.path.join(out, "tuning_log.csv"), index=False)
    pd.DataFrame(dist).to_csv(os.path.join(out, "class_distribution.csv"), index=False)

    # Recall-target sweep: thresholds picked on validation, evaluated once on test
    sw = []
    for s_ in sweep:
        m = metrics_at(y_te, curves[(s_["model"], s_["scenario"])], s_["threshold"])
        sw.append({**s_, **{k: m[k] for k in ["TP", "FP", "FN", "TN", "recall",
                                              "precision", "f1", "false_alert_rate",
                                              "specificity"]}})
    pd.DataFrame(sw).to_csv(os.path.join(out, "recall_target_sweep_test.csv"), index=False)

    # Plain results table (replaces the confusion-matrix plots)
    write_results_table(res, out)

    # ---------------- Plots ----------------
    make_plots(curves, y_te, res, feature_names, out)
    print(f"Done in {(time.time()-t0)/60:.1f} min. Results in {out}/")


def write_results_table(res, out):
    """TP/FP/FN/TN + recall/precision/F1/false-alert-rate per model, scenario and
    threshold, as CSV and as a rendered table image (one per threshold rule)."""
    cols = ["model", "scenario", "threshold_type", "threshold", "TP", "FP", "FN",
            "TN", "recall", "precision", "f1", "false_alert_rate"]
    t = res[cols].copy()
    t.to_csv(os.path.join(out, "results_table.csv"), index=False)
    for tt in t.threshold_type.unique():
        sub = t[t.threshold_type == tt]
        cell = [[("LR" if r.model == "LogisticRegression" else "RF"), r.scenario,
                 f"{r.threshold:.3f}", f"{r.TP:,}", f"{r.FP:,}", f"{r.FN:,}",
                 f"{r.TN:,}", f"{r.recall:.3f}", f"{r.precision:.3f}",
                 f"{r.f1:.3f}", f"{r.false_alert_rate:.3f}"]
                for r in sub.itertuples()]
        hdr = ["Model", "Scenario", "Thr", "TP", "FP", "FN", "TN", "Recall",
               "Precision", "F1", "False alert rate"]
        fig, ax = plt.subplots(figsize=(12, 0.42 * (len(cell) + 1) + 0.6))
        ax.axis("off")
        tb = ax.table(cellText=cell, colLabels=hdr, loc="center", cellLoc="center")
        tb.auto_set_font_size(False)
        tb.set_fontsize(10)
        tb.scale(1, 1.4)
        for j in range(len(hdr)):
            tb[0, j].set_facecolor("#DDE4EE")
            tb[0, j].set_text_props(weight="bold")
        for i, r in enumerate(sub.itertuples(), start=1):
            tb[i, 7].set_facecolor("#E3F1E3" if r.recall >= 0.851 else "#F6E0E0")
        ax.set_title(f"Test set results (209,715 transactions, 228 frauds), "
                     f"threshold rule: {tt}", fontsize=11)
        fig.tight_layout()
        safe = tt.replace(">=", "_ge_").replace(".", "p")
        fig.savefig(os.path.join(out, "plots", f"results_table_{safe}.png"), dpi=150)
        plt.close(fig)


def make_plots(curves, y_te, res, feature_names, out):
    pdir = os.path.join(out, "plots")
    scen_names = list(SCENARIOS)
    model_names = list(MODELS)

    # ROC and PR curves: one panel per model, scenarios overlaid
    base = y_te.mean()
    for kind in ["roc", "pr"]:
        fig, axes = plt.subplots(1, len(model_names), figsize=(6.5 * len(model_names), 5.5))
        for i, m in enumerate(model_names):
            ax = axes[i]
            for s in scen_names:
                p = curves[(m, s)]
                if kind == "roc":
                    fpr, tpr, _ = roc_curve(y_te, p)
                    ax.plot(fpr, tpr, label=f"{s} (AUC={roc_auc_score(y_te, p):.4f})")
                else:
                    pr, rc, _ = precision_recall_curve(y_te, p)
                    ax.plot(rc, pr, label=f"{s} (AP={average_precision_score(y_te, p):.4f})")
            if kind == "roc":
                ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Random")
                ax.set_xlabel("False positive rate")
                ax.set_ylabel("True positive rate (recall)")
            else:
                ax.axhline(base, color="k", ls="--", lw=0.8,
                           label=f"Random (prevalence={base:.4f})")
                ax.set_xlabel("Recall")
                ax.set_ylabel("Precision")
            ax.set_title(f"{m}: {'ROC' if kind=='roc' else 'Precision-Recall'} (test)")
            ax.legend(loc="lower right" if kind == "roc" else "lower left", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(pdir, f"{kind}_curves.png"), dpi=150)
        plt.close(fig)

    # Metric comparison bar chart (recall-first threshold chosen on validation)
    sub = res[res.threshold_type == f"val_recall>={RECALL_TARGET:.3f}"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, met in zip(axes, ["recall", "precision", "f1"]):
        piv = sub.pivot(index="scenario", columns="model", values=met).loc[scen_names]
        piv.plot.bar(ax=ax, rot=20)
        ax.set_title(f"Test {met} (val recall >= {RECALL_TARGET:.3f} threshold)")
        ax.set_ylim(0, 1.05)
        if met == "recall":
            ax.axhline(0.851, color="k", ls="--", lw=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(pdir, "metric_comparison.png"), dpi=150)
    plt.close(fig)

    # Feature importances of RF (original scenario) and LR coefficients
    try:
        with open(os.path.join(out, "models_info", "RandomForest_Original.json")) as f:
            fi = pd.Series(json.load(f)["feature_importances"]).sort_values()
        with open(os.path.join(out, "models_info", "LogisticRegression_Original.json")) as f:
            co = pd.Series(json.load(f)["coefficients"]).sort_values()
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        fi.plot.barh(ax=axes[0], color="#4C72B0")
        axes[0].set_title("Random Forest feature importance (Original)")
        co.plot.barh(ax=axes[1], color=np.where(co > 0, "#C44E52", "#4C72B0"))
        axes[1].set_title("Logistic Regression coefficients (Original, standardized)")
        fig.tight_layout()
        fig.savefig(os.path.join(pdir, "feature_importance.png"), dpi=150)
        plt.close(fig)
    except FileNotFoundError:
        pass


if __name__ == "__main__":
    main()
