import torch
import sys

sys.path.insert(0, "scripts")

from multimodal_model import MultimodalDeepfakeDetector

CHECKPOINT = (
    "experiments/source_disjoint_v1/checkpoints/"
    "multimodal_best.pt"
)

checkpoint = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=False,
)

model = MultimodalDeepfakeDetector(
    feature_dim=256,
    pretrained_rgb=True,
    sequence_length=8,
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("\n===== MODEL MODULES =====")

for name, module in model.named_modules():
    if name and (
        "features" in name
        or "block" in name
        or "spatial" in name
        or "temporal" in name
        or "fusion" in name
        or "attention" in name
        or "classifier" in name
    ):
        print(f"{name}: {module.__class__.__name__}")

print("\n===== MODEL INPUT CHECK =====")

rgb = torch.randn(1, 8, 3, 224, 224)
frequency = torch.randn(1, 8, 2, 224, 224)
motion = torch.randn(1, 8, 2, 224, 224)

with torch.no_grad():
    logits = model(rgb, frequency, motion)

print("RGB shape:", tuple(rgb.shape))
print("Frequency shape:", tuple(frequency.shape))
print("Motion shape:", tuple(motion.shape))
print("Output logits shape:", tuple(logits.shape))
print("Output logits:", logits)
print("Predicted class:", logits.argmax(dim=1).item())

print("\nModel inspection completed.")
