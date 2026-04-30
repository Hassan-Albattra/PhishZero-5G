"""
metrics.py — EdgePhish-5G Evaluation Metrics (PATCHED v3-aligned)
==================================================================
FIXES APPLIED:
  C-4  platt_calibrate(): threshold sweep on raw probabilities (replaces broken Platt sigmoid).
  M-6  aggregate_multiseed_results(): scipy.stats.t CI (not z=1.96).
  KEY  compute_metrics() returns both 'f1_score' AND 'f1' keys.
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional


from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix, average_precision_score,
)
from scipy import stats

logger = logging.getLogger("EdgePhish-5G.Evaluate")


def compute_metrics(
    y_true:    np.ndarray,
    y_pred:    np.ndarray,
    y_prob:    Optional[np.ndarray] = None,
    threshold: float = 0.50,
) -> Dict:
    """Compute classification metrics. Returns both 'f1_score' and 'f1' keys."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / max(fp + tn, 1)
    fnr = fn / max(fn + tp, 1)
    _f1 = float(f1_score(y_true, y_pred, zero_division=0))
    m = {
        "f1_score":  _f1, "f1": _f1,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "fpr":       float(fpr), "fnr": float(fnr),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "n": int(len(y_true)), "threshold": float(threshold),
    }
    if y_prob is not None:
        try:
            m["auroc"] = float(roc_auc_score(y_true, y_prob))
            m["auprc"] = float(average_precision_score(y_true, y_prob))
        except ValueError as e:
            logger.warning(f"[compute_metrics] AUROC/AUPRC failed: {e}")
    return m


def platt_calibrate(
    model,
    X_val:      np.ndarray,
    y_true_val: np.ndarray,
    target_fpr: float = 0.007,
) -> Dict:
    """Threshold calibration via direct sweep on raw model probabilities.

    Replaces the old Platt sigmoid approach which suffered from a
    TF-IDF/BERT token misalignment bug: splitting validation in half
    meant X_val[half:] (TF-IDF for URLs 25500+) was paired with
    tok_va[0:25500] (BERT tokens for URLs 0-25500), producing
    random predictions and inflated FPR (~19%).

    Uses the full validation set since no model fitting occurs —
    only threshold selection. No leakage risk because the model was
    trained on train-only data.
    """
    logger.info(
        f"[threshold_calibrate] target_fpr={target_fpr:.4f}  "
        f"n_val={len(X_val):,}"
    )

    # Get raw model probabilities on full validation set (aligned tokens)
    y_prob = model.predict_proba(X_val)[:, 1]

    # Sweep thresholds on raw probabilities
    results, best_tau, best_diff = [], 0.50, float("inf")
    for tau in np.arange(0.05, 0.955, 0.005):
        y_pred_tau = (y_prob >= tau).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true_val, y_pred_tau, labels=[0, 1]).ravel()
        fpr  = fp / max(fp + tn, 1)
        f1   = float(f1_score(y_true_val, y_pred_tau, zero_division=0))
        diff = abs(fpr - target_fpr)
        results.append({"tau": round(float(tau), 3), "fpr": round(float(fpr), 6),
                        "f1": round(f1, 6), "tp": int(tp), "fp": int(fp),
                        "tn": int(tn), "fn": int(fn)})
        if diff < best_diff:
            best_diff, best_tau = diff, float(tau)

    results_df = pd.DataFrame(results)
    best_row   = results_df[results_df["tau"] == round(best_tau, 3)].iloc[0]
    logger.info(
        f"[threshold_calibrate] tau*={best_tau:.3f}  "
        f"FPR={best_row['fpr']*100:.3f}%  F1={best_row['f1']*100:.2f}%"
    )
    return {
        "recommended_tau": best_tau,
        "fpr_at_tau":      float(best_row["fpr"]),
        "f1_at_tau":       float(best_row["f1"]),
        "threshold_table": results_df,
    }


def aggregate_multiseed_results(seed_results: List[Dict]) -> Dict:
    """FIX M-6: Use scipy.stats.t for CI (not z=1.96)."""
    if not seed_results:
        return {}
    metric_keys = [k for k, v in seed_results[0].items() if isinstance(v, (int, float))]
    n      = len(seed_results)
    t_crit = stats.t.ppf(0.975, df=max(n - 1, 1))
    agg    = {}
    for key in metric_keys:
        values = np.array([r[key] for r in seed_results], dtype=float)
        mean, std = float(np.mean(values)), float(np.std(values, ddof=1)) if n > 1 else 0.0
        sem  = std / np.sqrt(n) if n > 1 else 0.0
        ci   = t_crit * sem
        agg[key] = {"mean": round(mean,6), "std": round(std,6),
                    "sem": round(sem,6), "t95_ci": round(ci,6),
                    "values": values.tolist(), "n_seeds": n}
    return agg


def slice_stratified_eval(
    y_true: np.ndarray, y_pred: np.ndarray,
    y_prob: Optional[np.ndarray], slices: np.ndarray,
) -> Dict:
    """Per-5G-slice evaluation (eMBB / mMTC / URLLC)."""
    results = {}
    for s in np.unique(slices):
        mask = slices == s
        if mask.sum() < 10:
            logger.warning(f"[slice_eval] Slice '{s}' has {mask.sum()} samples — skipping.")
            continue
        results[s] = compute_metrics(
            y_true[mask], y_pred[mask],
            y_prob[mask] if y_prob is not None else None,
        )
        logger.info(
            f"  [{s}] F1={results[s]['f1']*100:.2f}%  "
            f"FPR={results[s]['fpr']*100:.3f}%  n={mask.sum():,}"
        )
    return results
