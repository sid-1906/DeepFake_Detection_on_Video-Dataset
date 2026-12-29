import sys
import json
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, "scripts")

from multimodal_model import MultimodalDeepfakeDetector
from multimodal_dataset import FFPPMultimodalDataset


ROOT = Path(".")
CHECKPOINT = ROOT / "experiments/source_disjoint_v1/checkpoints/multimodal_best.pt"
MANIFEST = ROOT / "experiments/source_disjoint_v1/manifests/face_samples_test.json"
PREDICTIONS = ROOT / "experiments/source_disjoint_v1/detailed_evaluation/test_predictions.csv"

OUTPUT = ROOT / "experiments/source_disjoint_v1/explainability/motion_explainability_results"

DEVICE = torch.device("cpu")
NUM_CORRECT_FAKE = 2
NUM_FALSE_NEGATIVE = 2


def load_model():
    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=False,
    )

    model = MultimodalDeepfakeDetector(
        feature_dim=256,
        pretrained_rgb=True,
        sequence_length=8,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    return model


def select_samples():
    rows = []

    with PREDICTIONS.open(newline="") as f:
        for row in csv.DictReader(f):
            true_label = int(row["y_true"])
            predicted_label = int(row["y_pred"])

            if true_label == 1 and predicted_label == 1:
                category = "correct_fake"
            elif true_label == 1 and predicted_label == 0:
                category = "false_negative"
            else:
                continue

            row["_category"] = category
            rows.append(row)

    correct = [
        r for r in rows
        if r["_category"] == "correct_fake"
    ][:NUM_CORRECT_FAKE]

    false_negatives = [
        r for r in rows
        if r["_category"] == "false_negative"
    ][:NUM_FALSE_NEGATIVE]

    selected = correct + false_negatives

    if not selected:
        raise RuntimeError("No suitable fake test samples found.")

    print("Selected correctly classified fake videos:", len(correct))
    print("Selected false negatives:", len(false_negatives))

    return selected


def normalize_heatmap(heatmap):
    heatmap = np.maximum(heatmap, 0)

    maximum = float(heatmap.max())

    if maximum > 1e-12:
        heatmap = heatmap / maximum
    else:
        heatmap = np.zeros_like(heatmap)

    return heatmap


def save_frame_outputs(rgb_tensor, heatmap, output_dir, frame_index):
    rgb = (
        rgb_tensor.detach()
        .cpu()
        .permute(1, 2, 0)
        .numpy()
    )

    rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)

    heatmap = normalize_heatmap(heatmap)

    heatmap_uint8 = np.uint8(255 * heatmap)

    colored = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET,
    )

    original_bgr = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2BGR,
    )

    overlay = cv2.addWeighted(
        original_bgr,
        0.55,
        colored,
        0.45,
        0,
    )

    cv2.imwrite(
        str(output_dir / f"frame_{frame_index:02d}_original.png"),
        original_bgr,
    )

    cv2.imwrite(
        str(output_dir / f"frame_{frame_index:02d}_heatmap.png"),
        colored,
    )

    cv2.imwrite(
        str(output_dir / f"frame_{frame_index:02d}_overlay.png"),
        overlay,
    )


def explain_sample(model, dataset, record, sample_index):
    sample = dataset[sample_index]

    rgb = sample["rgb"].unsqueeze(0).to(DEVICE)
    frequency = sample["frequency"].unsqueeze(0).to(DEVICE)
    motion = sample["motion"].unsqueeze(0).to(DEVICE)

    captured = {}

    target_layer = model.motion_encoder.spatial.net[11]

    def forward_hook(module, inputs, output):
        captured["activations"] = output

    handle = target_layer.register_forward_hook(forward_hook)

    def attention_hook(module, inputs, output):
        captured["attention_logits"] = output

    attention_handle = model.temporal_attention.register_forward_hook(
        attention_hook
    )

    try:
        model.zero_grad(set_to_none=True)

        with torch.enable_grad():
            logits = model(rgb, frequency, motion)

            predicted_class = int(logits.argmax(dim=1).item())
            target_score = logits[0, predicted_class]

            activations = captured.get("activations")

            if activations is None:
                raise RuntimeError("Motion spatial activations were not captured.")

            gradients = torch.autograd.grad(
                outputs=target_score,
                inputs=activations,
                retain_graph=False,
                create_graph=False,
            )[0]

        # ConvNeXt final feature map:
        # [B*T, channels, height, width]
        weights = gradients.mean(
            dim=(2, 3),
            keepdim=True,
        )

        cam = torch.relu(
            (weights * activations).sum(dim=1)
        )

        cam = F.interpolate(
            cam.unsqueeze(1),
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)

        cam = cam.detach().cpu().numpy()

    finally:
        handle.remove()
        attention_handle.remove()

    attention_logits = captured.get("attention_logits")
    if attention_logits is None:
        raise RuntimeError("Temporal attention logits were not captured.")

    attention_weights = torch.softmax(
        attention_logits.detach(), dim=1
    )[0, :, 0].cpu().numpy()

    output_dir = OUTPUT / record["_category"] / f"sample_{sample_index:04d}"
    output_dir.mkdir(parents=True, exist_ok=True)

    for frame_index in range(8):
        heatmap = normalize_heatmap(cam[frame_index])

        save_frame_outputs(
            rgb[0, frame_index],
            heatmap,
            output_dir,
            frame_index,
        )

    probabilities = torch.softmax(logits.detach(), dim=1)[0]

    metadata = sample["metadata"]

    result = {
        "category": record["_category"],
        "video_path": metadata["path"],
        "method": metadata["method"],
        "source_group": metadata["source_group"],
        "true_label": int(sample["label"].item()),
        "predicted_label": predicted_class,
        "real_probability": float(probabilities[0].item()),
        "fake_probability": float(probabilities[1].item()),
        "real_logit": float(logits[0, 0].item()),
        "fake_logit": float(logits[0, 1].item()),
        "explained_class": predicted_class,
        "frames_explained": 8,
        "heatmap_method": "Video-level Grad-CAM on motion spatial encoder final GELU",
        "target_layer": "motion_encoder.spatial.net.11",
        "temporal_attention_weights": [
            float(x) for x in attention_weights
        ],
        "temporal_attention_sum": float(attention_weights.sum()),
        "temporal_attention_method": (
            "Softmax weights from the model temporal_attention module"
        ),
    }

    with (output_dir / "metadata.json").open("w") as f:
        json.dump(result, f, indent=2)

    print("\nExplained:", metadata["path"])
    print("Category:", record["_category"])
    print("True label:", result["true_label"])
    print("Predicted label:", predicted_class)
    print("Temporal attention weights:",
          [round(float(x), 4) for x in attention_weights])
    print("REAL probability:", round(result["real_probability"], 5))
    print("FAKE probability:", round(result["fake_probability"], 5))
    print("Saved:", output_dir)

    return result


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("Loading checkpoint on CPU...")
    model = load_model()

    print("Loading test dataset...")
    dataset = FFPPMultimodalDataset(
        MANIFEST,
        image_size=224,
        sequence_length=8,
    )

    print("Usable test videos:", len(dataset))
    print("Skipped records:", dataset.skipped_records)

    selected = select_samples()

    results = []

    for record in selected:
        # Match the prediction CSV path to the dataset record.
        target_path = record["path"]

        matching_index = None

        for i, dataset_record in enumerate(dataset.records):
            if dataset_record.get("path") == target_path:
                matching_index = i
                break

        if matching_index is None:
            print("WARNING: Could not match:", target_path)
            continue

        result = explain_sample(
            model,
            dataset,
            record,
            matching_index,
        )

        results.append(result)

    summary_path = OUTPUT / "summary.json"

    with summary_path.open("w") as f:
        json.dump(results, f, indent=2)

    print("\n======================================")
    print("MOTION EXPLAINABILITY COMPLETE")
    print("Videos explained:", len(results))
    print("Output directory:", OUTPUT)
    print("Summary:", summary_path)
    print("======================================")


if __name__ == "__main__":
    main()
