from pathlib import Path
import torch

checkpoint_path = Path(
    "experiments/source_disjoint_v1/checkpoints/multimodal_best.pt"
)

print("CHECKPOINT:", checkpoint_path)
print("EXISTS:", checkpoint_path.exists())

if not checkpoint_path.exists():
    raise SystemExit("Checkpoint not found. Stop here.")

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=False
)

print("\nCHECKPOINT METADATA")
for key in [
    "epoch",
    "best_val_macro_f1",
    "feature_dim",
    "sequence_length",
    "image_size",
    "pretrained_rgb",
    "modalities",
]:
    print(f"{key}: {checkpoint.get(key, 'NOT STORED')}")

print("\nSTATE DICTIONARY")
state = checkpoint.get("model_state_dict")
if state is None:
    raise RuntimeError("model_state_dict missing")

print("Number of parameters:", len(state))
for key in list(state.keys())[:15]:
    print(key, tuple(state[key].shape))

print("\nMODEL BRANCHES")
for prefix in [
    "rgb_encoder",
    "frequency_encoder",
    "motion_encoder",
    "modality_fusion",
    "temporal_encoder",
    "temporal_attention",
    "classifier",
]:
    count = sum(k.startswith(prefix + ".") for k in state)
    print(f"{prefix}: {count} parameter tensors")
