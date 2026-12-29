#!/usr/bin/env python3

import os
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[3]
ABLATION_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ABLATION_DIR))

from multimodal_dataset import FFPPMultimodalDataset
from ablation_model import MultimodalDeepfakeDetector

NAME = os.environ.get("ABLATION_NAME", "").strip()

CONFIGS = {
    "rgb": ("rgb",),
    "rgb_frequency": ("rgb", "frequency"),
    "rgb_motion": ("rgb", "motion"),
}

if NAME not in CONFIGS:
    raise ValueError(
        f"ABLATION_NAME must be one of {list(CONFIGS)}"
    )

CHECKPOINT = (
    ROOT / "experiments/source_disjoint_v1/ablations"
    / NAME / "checkpoints/multimodal_best.pt"
)

MANIFEST = (
    ROOT / "experiments/source_disjoint_v1/manifests"
    / "face_samples_test.json"
)

OUTPUT = (
    ROOT / "experiments/source_disjoint_v1/ablations"
    / NAME / "test_predictions.csv"
)

if not CHECKPOINT.is_file():
    raise FileNotFoundError(CHECKPOINT)

if not MANIFEST.is_file():
    raise FileNotFoundError(MANIFEST)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Ablation:", NAME)
print("Device:", device)
print("Checkpoint:", CHECKPOINT)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=device,
    weights_only=False,
)

modalities = tuple(checkpoint.get("modalities", CONFIGS[NAME]))

if modalities != CONFIGS[NAME]:
    raise RuntimeError(
        f"Unexpected checkpoint modalities: {modalities}"
    )

model = MultimodalDeepfakeDetector(
    feature_dim=int(checkpoint.get("feature_dim", 256)),
    pretrained_rgb=bool(checkpoint.get("pretrained_rgb", True)),
    sequence_length=int(checkpoint.get("sequence_length", 8)),
    modalities=modalities,
).to(device)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Checkpoint epoch:", checkpoint.get("epoch"))
print("Checkpoint validation macro-F1:", checkpoint.get("best_macro_f1"))
print("Modalities:", modalities)

dataset = FFPPMultimodalDataset(
    MANIFEST,
    image_size=int(checkpoint.get("image_size", 224)),
    sequence_length=int(checkpoint.get("sequence_length", 8)),
)

loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=False,
    num_workers=0,
    pin_memory=(device.type == "cuda"),
)

print("Usable records:", len(dataset))
print("Skipped records:", getattr(dataset, "skipped_records", 0))

rows = []

with torch.no_grad():
    for step, batch in enumerate(loader, start=1):
        logits = model(
            batch["rgb"].to(device, non_blocking=True),
            batch["frequency"].to(device, non_blocking=True),
            batch["motion"].to(device, non_blocking=True),
        )

        probabilities = torch.softmax(logits, dim=1)[:, 1].cpu().tolist()
        predictions = logits.argmax(dim=1).cpu().tolist()
        labels = batch["label"].cpu().tolist()
        metadata = batch["metadata"]

        for i in range(len(labels)):
            rows.append({
                "path": metadata["path"][i],
                "method": metadata["method"][i],
                "source_group": metadata["source_group"][i],
                "y_true": int(labels[i]),
                "y_pred": int(predictions[i]),
                "fake_probability": float(probabilities[i]),
                "model": NAME,
                "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
            })

        if step % 50 == 0:
            print(f"Evaluated batches: {step}")

df = pd.DataFrame(rows)

if df["path"].duplicated().any():
    raise RuntimeError("Duplicate video paths in predictions.")

if df["source_group"].isna().any():
    raise RuntimeError("Missing source_group values.")

if df["y_true"].isna().any():
    raise RuntimeError("Missing true labels.")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("\nPrediction file saved:", OUTPUT)
print("Prediction rows:", len(df))
print("Unique source groups:", df["source_group"].nunique())
print("Class counts:", df["y_true"].value_counts().to_dict())
print("Confusion matrix counts:")
print(pd.crosstab(df["y_true"], df["y_pred"], rownames=["Actual"], colnames=["Predicted"]))
