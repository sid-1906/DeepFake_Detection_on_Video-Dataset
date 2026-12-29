import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[3]
ABLATIONS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ABLATIONS))

from multimodal_dataset import FFPPMultimodalDataset
from ablation_model import MultimodalDeepfakeDetector

name = os.environ.get("ABLATION_NAME", "rgb")
configs = {
    "rgb": ("rgb",),
    "rgb_frequency": ("rgb", "frequency"),
    "rgb_motion": ("rgb", "motion"),
}
if name not in configs:
    raise ValueError(f"Unknown ablation: {name}")

manifest = ROOT / "experiments/source_disjoint_v1/manifests/face_samples_train.json"
dataset = FFPPMultimodalDataset(
    manifest,
    image_size=224,
    sequence_length=8,
)
if len(dataset) == 0:
    raise RuntimeError("Training dataset is empty.")

loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)
batch = next(iter(loader))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MultimodalDeepfakeDetector(
    feature_dim=256,
    pretrained_rgb=True,
    sequence_length=8,
    modalities=configs[name],
).to(device)
model.train()

inputs = [
    batch["rgb"].to(device),
    batch["frequency"].to(device),
    batch["motion"].to(device),
]
labels = batch["label"].to(device)

optimizer = torch.optim.AdamW(
    model.parameters(), lr=2e-5, weight_decay=1e-4
)
criterion = nn.CrossEntropyLoss()

optimizer.zero_grad(set_to_none=True)
logits = model(*inputs)
loss = criterion(logits, labels)

if not torch.isfinite(loss):
    raise RuntimeError(f"Non-finite loss: {loss.item()}")

loss.backward()
grad_count = sum(
    1 for p in model.parameters()
    if p.requires_grad and p.grad is not None
)
if grad_count == 0:
    raise RuntimeError("No trainable parameters received gradients.")

optimizer.step()

print("Ablation:", name)
print("Modalities:", configs[name])
print("Device:", device)
print("Batch size:", len(labels))
print("Logits shape:", tuple(logits.shape))
print("Labels:", labels.detach().cpu().tolist())
print("Loss:", round(loss.item(), 6))
print("Parameters receiving gradients:", grad_count)
print("SMOKE TRAINING PASSED — no checkpoint was written.")
