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
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

from multimodal_dataset import FFPPMultimodalDataset
from multimodal_model import MultimodalDeepfakeDetector

CHECKPOINT = ROOT / "experiments/source_disjoint_v1/checkpoints/multimodal_best.pt"
MANIFEST = ROOT / "experiments/source_disjoint_v1/manifests/face_samples_test.json"
OUT = ROOT / "experiments/source_disjoint_v1/explainability/modality_occlusion_results"

CONDITIONS = (
    "full",
    "rgb_suppressed",
    "frequency_suppressed",
    "motion_suppressed",
)


def metadata_value(metadata, key, index, default=""):
    value = metadata.get(key, default)
    if isinstance(value, (list, tuple)):
        return value[index]
    return value


def calculate_metrics(y_true, y_pred, fake_probability):
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    result = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "real_precision": float(
            tn / (tn + fn) if (tn + fn) else 0.0
        ),
        "real_recall": float(
            tn / (tn + fp) if (tn + fp) else 0.0
        ),
        "fake_precision": float(
            tp / (tp + fp) if (tp + fp) else 0.0
        ),
        "fake_recall": float(
            tp / (tp + fn) if (tp + fn) else 0.0
        ),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "mean_fake_probability": float(np.mean(fake_probability)),
        "brier_score": float(
            brier_score_loss(y_true, fake_probability)
        ),
    }

    if len(np.unique(y_true)) == 2:
        result["auroc"] = float(
            roc_auc_score(y_true, fake_probability)
        )
        result["average_precision_fake"] = float(
            average_precision_score(y_true, fake_probability)
        )
    else:
        result["auroc"] = None
        result["average_precision_fake"] = None

    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("=" * 72)
    print("FULL-TEST-SET MODALITY OCCLUSION SENSITIVITY")
    print("=" * 72)
    print("Device:", device)
    print("Checkpoint:", CHECKPOINT)
    print("Manifest:", MANIFEST)

    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)
    if not MANIFEST.exists():
        raise FileNotFoundError(MANIFEST)

    dataset = FFPPMultimodalDataset(
        MANIFEST,
        image_size=224,
        sequence_length=8,
    )
    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    print("Usable test videos:", len(dataset))
    print("Skipped records:", getattr(dataset, "skipped_records", 0))

    model = MultimodalDeepfakeDetector(
        feature_dim=256,
        pretrained_rgb=True,
        sequence_length=8,
    ).to(device)

    checkpoint = torch.load(CHECKPOINT, map_location=device)
    if "model_state_dict" not in checkpoint:
        raise RuntimeError("Checkpoint has no model_state_dict.")

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Loaded checkpoint epoch:", checkpoint.get("epoch", "unknown"))

    rows = []
    total_batches = len(loader)

    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, start=1):
            rgb = batch["rgb"].to(device)
            frequency = batch["frequency"].to(device)
            motion = batch["motion"].to(device)
            labels = batch["label"].cpu().numpy()

            # Full model and three single-modality suppression conditions.
            inputs = {
                "full": (rgb, frequency, motion),
                "rgb_suppressed": (
                    torch.zeros_like(rgb), frequency, motion
                ),
                "frequency_suppressed": (
                    rgb, torch.zeros_like(frequency), motion
                ),
                "motion_suppressed": (
                    rgb, frequency, torch.zeros_like(motion)
                ),
            }

            batch_outputs = {}
            for condition, (r, f, m) in inputs.items():
                logits = model(r, f, m)
                probabilities = torch.softmax(logits, dim=1)
                batch_outputs[condition] = {
                    "pred": probabilities.argmax(dim=1).cpu().numpy(),
                    "p_fake": probabilities[:, 1].cpu().numpy(),
                }

            metadata = batch.get("metadata", {})
            batch_size = len(labels)

            for i in range(batch_size):
                row = {
                    "path": metadata_value(metadata, "path", i),
                    "method": metadata_value(metadata, "method", i),
                    "source_group": metadata_value(
                        metadata, "source_group", i
                    ),
                    "y_true": int(labels[i]),
                }

                for condition in CONDITIONS:
                    row[f"{condition}_pred"] = int(
                        batch_outputs[condition]["pred"][i]
                    )
                    row[f"{condition}_p_fake"] = float(
                        batch_outputs[condition]["p_fake"][i]
                    )
                    row[f"{condition}_correct"] = int(
                        batch_outputs[condition]["pred"][i] == labels[i]
                    )

                full_pred = row["full_pred"]
                for condition in CONDITIONS[1:]:
                    row[f"{condition}_prediction_changed"] = int(
                        row[f"{condition}_pred"] != full_pred
                    )
                    row[f"{condition}_probability_delta"] = (
                        row[f"{condition}_p_fake"] - row["full_p_fake"]
                    )

                rows.append(row)

            if batch_index % 50 == 0 or batch_index == total_batches:
                print(f"Processed {batch_index}/{total_batches} batches")

    df = pd.DataFrame(rows)
    predictions_path = OUT / "test_occlusion_predictions.csv"
    df.to_csv(predictions_path, index=False)

    metrics = {}
    for condition in CONDITIONS:
        metrics[condition] = calculate_metrics(
            df["y_true"].to_numpy(),
            df[f"{condition}_pred"].to_numpy(),
            df[f"{condition}_p_fake"].to_numpy(),
        )

    transitions = {}
    full_correct = df["full_correct"].to_numpy()

    for condition in CONDITIONS[1:]:
        occluded_correct = df[f"{condition}_correct"].to_numpy()
        transitions[condition] = {
            "videos_with_prediction_changed": int(
                df[f"{condition}_prediction_changed"].sum()
            ),
            "probability_delta_mean": float(
                df[f"{condition}_probability_delta"].mean()
            ),
            "probability_delta_mean_absolute": float(
                df[f"{condition}_probability_delta"].abs().mean()
            ),
            "full_correct_to_occluded_incorrect": int(
                ((full_correct == 1) & (occluded_correct == 0)).sum()
            ),
            "full_incorrect_to_occluded_correct": int(
                ((full_correct == 0) & (occluded_correct == 1)).sum()
            ),
        }

    report = {
        "checkpoint": str(CHECKPOINT),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "manifest": str(MANIFEST),
        "device": str(device),
        "test_videos": int(len(df)),
        "label_convention": {"0": "REAL", "1": "FAKE"},
        "intervention": (
            "At inference, one complete modality tensor is replaced "
            "with zeros; model weights and all other inputs are unchanged."
        ),
        "metrics": metrics,
        "transitions_vs_full": transitions,
        "caution": (
            "Zero-input modality suppression is an inference-time "
            "sensitivity intervention. It may create out-of-distribution "
            "inputs and does not establish causal or independent "
            "contribution of a modality."
        ),
    }

    metrics_path = OUT / "occlusion_metrics.json"
    with metrics_path.open("w") as f:
        json.dump(report, f, indent=2)

    summary_rows = []
    for condition in CONDITIONS:
        summary_rows.append({
            "condition": condition,
            **metrics[condition],
        })
    pd.DataFrame(summary_rows).to_csv(
        OUT / "occlusion_metrics.csv", index=False
    )

    print()
    print("=" * 72)
    print("OCCLUSION RESULTS")
    print("=" * 72)
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print()
    print("Prediction transitions versus full model:")
    print(json.dumps(transitions, indent=2))
    print()
    print("Saved predictions:", predictions_path)
    print("Saved metrics:", metrics_path)
    print("Saved summary:", OUT / "occlusion_metrics.csv")


if __name__ == "__main__":
    main()
