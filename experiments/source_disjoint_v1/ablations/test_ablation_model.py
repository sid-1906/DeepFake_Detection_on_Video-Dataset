import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[3]
ABLATIONS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ABLATIONS))

from ablation_model import MultimodalDeepfakeDetector

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

cases = {
    "rgb": ("rgb",),
    "rgb_frequency": ("rgb", "frequency"),
    "rgb_motion": ("rgb", "motion"),
}

for name, modalities in cases.items():
    print(f"\nTesting {name}: {modalities}")
    model = MultimodalDeepfakeDetector(
        feature_dim=256,
        pretrained_rgb=False,
        sequence_length=8,
        modalities=modalities,
    ).to(device).eval()

    rgb = torch.rand(1, 8, 3, 224, 224, device=device)
    frequency = torch.rand(1, 8, 2, 224, 224, device=device)
    motion = torch.rand(1, 8, 2, 224, 224, device=device)

    with torch.no_grad():
        logits = model(rgb, frequency, motion)

    assert tuple(logits.shape) == (1, 2), (
        f"{name}: unexpected output shape {tuple(logits.shape)}"
    )
    print("PASS:", tuple(logits.shape))

    del model, rgb, frequency, motion, logits
    if device.type == "cuda":
        torch.cuda.empty_cache()

print("\nAll ablation architecture tests passed.")
