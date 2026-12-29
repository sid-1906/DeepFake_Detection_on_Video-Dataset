#!/usr/bin/env python3
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from multimodal_dataset import FFPPMultimodalDataset
from multimodal_model import MultimodalDeepfakeDetector

EXP = ROOT / "experiments/source_disjoint_v1"
CHECKPOINT = EXP / "checkpoints/multimodal_best.pt"
MANIFEST = EXP / "manifests/face_samples_test.json"
OUT = EXP / "detailed_evaluation"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
BOOTSTRAPS = 2000


def metrics(y, pred, prob):
    return {
        "n": int(len(y)),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "real_precision": precision_score(y, pred, pos_label=0, zero_division=0),
        "real_recall": recall_score(y, pred, pos_label=0, zero_division=0),
        "real_f1": f1_score(y, pred, pos_label=0, zero_division=0),
        "fake_precision": precision_score(y, pred, pos_label=1, zero_division=0),
        "fake_recall": recall_score(y, pred, pos_label=1, zero_division=0),
        "fake_f1": f1_score(y, pred, pos_label=1, zero_division=0),
        "roc_auc": roc_auc_score(y, prob) if len(np.unique(y)) == 2 else np.nan,
        "average_precision_fake_positive": (
            average_precision_score(y, prob)
            if len(np.unique(y)) == 2 else np.nan
        ),
        "brier_score": brier_score_loss(y, prob),
    }


def bootstrap_ci(y, pred, prob, repetitions=BOOTSTRAPS, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y)
    names = ["accuracy", "balanced_accuracy", "macro_f1", "roc_auc", "brier_score"]
    vals = {name: [] for name in names}

    for _ in range(repetitions):
        idx = rng.integers(0, n, n)
        # AUC is undefined if a bootstrap sample contains one class only.
        if len(np.unique(y[idx])) < 2:
            continue
        result = metrics(y[idx], pred[idx], prob[idx])
        for name in names:
            vals[name].append(result[name])

    ci = {}
    for name, arr in vals.items():
        ci[name + "_ci95_low"] = float(np.percentile(arr, 2.5))
        ci[name + "_ci95_high"] = float(np.percentile(arr, 97.5))
    return ci


def main():
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)
    if not MANIFEST.is_file():
        raise FileNotFoundError(MANIFEST)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    ds = FFPPMultimodalDataset(
        MANIFEST, image_size=224, sequence_length=8
    )
    loader = DataLoader(
        ds, batch_size=4, shuffle=False, num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    model = MultimodalDeepfakeDetector(
        feature_dim=int(checkpoint.get("feature_dim", 256)),
        pretrained_rgb=bool(checkpoint.get("pretrained_rgb", True)),
        sequence_length=int(checkpoint.get("sequence_length", 8)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    rows = []
    position = 0
    with torch.no_grad():
        for step, batch in enumerate(loader, 1):
            logits = model(
                batch["rgb"].to(device, non_blocking=True),
                batch["frequency"].to(device, non_blocking=True),
                batch["motion"].to(device, non_blocking=True),
            )
            prob = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            pred = logits.argmax(dim=1).cpu().numpy()
            y = batch["label"].cpu().numpy()

            for j in range(len(y)):
                meta = batch["metadata"]
                rows.append({
                    "path": meta["path"][j],
                    "method": meta["method"][j],
                    "source_group": meta["source_group"][j],
                    "y_true": int(y[j]),
                    "y_pred": int(pred[j]),
                    "fake_probability": float(prob[j]),
                })
            position += len(y)
            if step % 50 == 0:
                print(f"Evaluated batches: {step}")

    pred_df = pd.DataFrame(rows)
    pred_path = OUT / "test_predictions.csv"
    pred_df.to_csv(pred_path, index=False)

    y = pred_df["y_true"].to_numpy()
    pred = pred_df["y_pred"].to_numpy()
    prob = pred_df["fake_probability"].to_numpy()

    overall = metrics(y, pred, prob)
    overall.update(bootstrap_ci(y, pred, prob))
    overall["checkpoint_epoch"] = int(checkpoint.get("epoch", -1))
    overall["checkpoint_validation_macro_f1"] = float(
        checkpoint.get("best_macro_f1", np.nan)
    )
    overall["test_manifest_records"] = len(json.loads(MANIFEST.read_text()))
    overall["test_usable_records"] = len(ds)
    overall["skipped_by_loader"] = int(ds.skipped_records)
    overall["confusion_matrix_labels_real_fake"] = confusion_matrix(
        y, pred, labels=[0, 1]
    ).tolist()

    (OUT / "overall_metrics.json").write_text(
        json.dumps(overall, indent=2, allow_nan=True)
    )

    per_method = []
    for method, group in pred_df.groupby("method", sort=True):
        gy = group["y_true"].to_numpy()
        gp = group["y_pred"].to_numpy()
        gprob = group["fake_probability"].to_numpy()
        result = metrics(gy, gp, gprob)
        result["method"] = method
        per_method.append(result)

    per_method_df = pd.DataFrame(per_method)
    per_method_df.to_csv(OUT / "per_method_metrics.csv", index=False)

    print("\nOVERALL TEST METRICS")
    for key, value in overall.items():
        print(f"{key}: {value}")

    print("\nPER-METHOD METRICS")
    print(per_method_df.to_string(index=False))
    print("\nSaved:")
    print(pred_path)
    print(OUT / "overall_metrics.json")
    print(OUT / "per_method_metrics.csv")


if __name__ == "__main__":
    main()
