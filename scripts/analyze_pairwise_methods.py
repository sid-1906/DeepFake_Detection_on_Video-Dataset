#!/usr/bin/env python3
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments/source_disjoint_v1"
INPUT = EXP / "detailed_evaluation/test_predictions.csv"
OUT = EXP / "detailed_evaluation"
SEED = 42
BOOTSTRAPS = 2000


def calculate(g):
    y = g["y_true"].to_numpy(dtype=int)
    pred = g["y_pred"].to_numpy(dtype=int)
    prob = g["fake_probability"].to_numpy(dtype=float)

    result = {
        "n": len(g),
        "real_n": int((y == 0).sum()),
        "fake_n": int((y == 1).sum()),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "real_recall": recall_score(y, pred, pos_label=0, zero_division=0),
        "fake_precision": precision_score(y, pred, pos_label=1, zero_division=0),
        "fake_recall": recall_score(y, pred, pos_label=1, zero_division=0),
        "fake_f1": f1_score(y, pred, pos_label=1, zero_division=0),
        "brier_score": brier_score_loss(y, prob),
    }
    result["roc_auc"] = (
        roc_auc_score(y, prob) if len(np.unique(y)) == 2 else np.nan
    )
    result["average_precision"] = (
        average_precision_score(y, prob)
        if len(np.unique(y)) == 2 else np.nan
    )
    return result


def cluster_bootstrap(g, repetitions=BOOTSTRAPS, seed=SEED):
    # Resample source groups, retaining all rows belonging to each sampled group.
    rng = np.random.default_rng(seed)
    groups = g["source_group"].dropna().unique()
    metrics_to_ci = [
        "accuracy", "balanced_accuracy", "macro_f1",
        "roc_auc", "brier_score"
    ]
    samples = {m: [] for m in metrics_to_ci}

    if len(groups) < 2:
        return {f"{m}_ci95_low": np.nan for m in metrics_to_ci} | {
            f"{m}_ci95_high": np.nan for m in metrics_to_ci
        }

    grouped = {key: part for key, part in g.groupby("source_group")}
    for _ in range(repetitions):
        selected = rng.choice(groups, size=len(groups), replace=True)
        pieces = [grouped[key] for key in selected if key in grouped]
        if not pieces:
            continue
        boot = pd.concat(pieces, ignore_index=True)
        if boot["y_true"].nunique() < 2:
            continue
        result = calculate(boot)
        for m in metrics_to_ci:
            if np.isfinite(result[m]):
                samples[m].append(result[m])

    out = {}
    for m, values in samples.items():
        if values:
            out[f"{m}_ci95_low"] = float(np.percentile(values, 2.5))
            out[f"{m}_ci95_high"] = float(np.percentile(values, 97.5))
        else:
            out[f"{m}_ci95_low"] = np.nan
            out[f"{m}_ci95_high"] = np.nan
    return out


def main():
    if not INPUT.is_file():
        raise FileNotFoundError(INPUT)

    df = pd.read_csv(INPUT)
    required = {
        "method", "source_group", "y_true", "y_pred", "fake_probability"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Prediction CSV missing columns: {sorted(missing)}")

    methods = sorted(set(df["method"]) - {"original"})
    rows = []

    for method in methods:
        pair = df[df["method"].isin(["original", method])].copy()
        if pair["y_true"].nunique() != 2:
            raise RuntimeError(f"{method}: pair does not contain both classes")

        result = calculate(pair)
        result.update(cluster_bootstrap(pair))
        result["comparison"] = f"original_vs_{method}"
        result["method"] = method
        result["source_groups"] = pair["source_group"].nunique()
        rows.append(result)

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "pairwise_method_metrics.csv", index=False)

    display_cols = [
        "method", "n", "real_n", "fake_n",
        "accuracy", "balanced_accuracy", "macro_f1",
        "real_recall", "fake_precision", "fake_recall",
        "roc_auc", "average_precision", "brier_score",
        "macro_f1_ci95_low", "macro_f1_ci95_high",
    ]
    print(out[display_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nSaved:", OUT / "pairwise_method_metrics.csv")
    print("Bootstrap unit: source_group; repetitions:", BOOTSTRAPS)


if __name__ == "__main__":
    main()
