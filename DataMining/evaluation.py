"""
Shared evaluation helpers: every member reports the SAME metrics in the SAME
format, so the group can stack all rows into one comparison table.
Works for binary and multi-class labels.

Covers the three categories used in this project:
  - Classification  (F1 macro for the 3 price bands)
  - Clustering      (Silhouette, Davies-Bouldin)
  - Frequent Pattern Mining (rule counts + top rules by lift)
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, davies_bouldin_score, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score,
                             roc_auc_score, silhouette_score)


def classification_metrics(name, model, X_test, y_test) -> dict:
    """Binary: metrics for the positive class (1). Multi-class: macro average."""
    y_pred = model.predict(X_test)
    binary = len(np.unique(y_test)) == 2
    avg = "binary" if binary else "macro"
    try:
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_test)
            auc = roc_auc_score(y_test, proba[:, 1]) if binary else \
                roc_auc_score(y_test, proba, multi_class="ovr")
        elif binary:
            auc = roc_auc_score(y_test, model.decision_function(X_test))
        else:
            auc = np.nan
    except Exception:
        auc = np.nan
    return {"Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, average=avg, zero_division=0),
            "Recall": recall_score(y_test, y_pred, average=avg, zero_division=0),
            "F1": f1_score(y_test, y_pred, average=avg, zero_division=0),
            "ROC_AUC": auc}


def regression_metrics(name, model, X_test, y_test) -> dict:
    """RMSE and MAE in the target's own unit, plus R2. (Kept for completeness.)"""
    y_pred = model.predict(X_test)
    return {"Model": name,
            "RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            "MAE": mean_absolute_error(y_test, y_pred),
            "R2": r2_score(y_test, y_pred)}


def clustering_metrics(name, X, labels, label=None) -> dict:
    """Silhouette (higher = better) and Davies-Bouldin (lower = better).
    Noise points (-1, e.g. DBSCAN) are excluded. If the true label is given
    (binary 0/1), also reports the lowest and highest positive rate per cluster."""
    X = np.asarray(X)
    labels = np.asarray(labels)
    mask = labels != -1
    k = len(set(labels[mask]))
    row = {"Model": name, "Clusters": k, "Noise_points": int((~mask).sum()),
           "Silhouette": silhouette_score(X[mask], labels[mask]) if k >= 2 else np.nan,
           "Davies_Bouldin": davies_bouldin_score(X[mask], labels[mask]) if k >= 2 else np.nan}
    if label is not None and pd.Series(label).nunique() == 2:
        rates = pd.Series(np.asarray(label)[mask]).groupby(labels[mask]).mean()
        row["Label_rate_min"], row["Label_rate_max"] = rates.min(), rates.max()
    return row


def fpm_metrics(name, frequent_itemsets, rules, min_support, min_confidence) -> dict:
    """One summary row for a frequent-pattern-mining run.
    frequent_itemsets / rules are the mlxtend-style DataFrames
    (rules may be None if you only mined itemsets)."""
    row = {"Model": name,
           "Min_support": min_support,
           "Min_confidence": min_confidence,
           "Frequent_itemsets": int(len(frequent_itemsets)),
           "Max_itemset_len": int(frequent_itemsets["itemsets"].apply(len).max())
                               if len(frequent_itemsets) else 0,
           "Rules": int(len(rules)) if rules is not None else 0}
    if rules is not None and len(rules):
        row["Best_lift"] = float(rules["lift"].max())
        row["Mean_confidence"] = float(rules["confidence"].mean())
    return row


def top_rules(rules, by="lift", n=10) -> pd.DataFrame:
    """Return the n strongest association rules as a readable table."""
    if rules is None or len(rules) == 0:
        return pd.DataFrame()
    fmt = lambda s: ", ".join(sorted(s))
    out = rules.copy()
    out["antecedents"] = out["antecedents"].apply(fmt)
    out["consequents"] = out["consequents"].apply(fmt)
    cols = ["antecedents", "consequents", "support", "confidence", "lift"]
    return out[cols].sort_values(by, ascending=False).head(n).round(3).reset_index(drop=True)


def results_table(rows) -> pd.DataFrame:
    """List of metric dicts -> rounded comparison table."""
    return pd.DataFrame(rows).set_index("Model").round(4)
