from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score

ROOT = Path("experiments/source_disjoint_v1")
ABL = ROOT / "ablations"
OUT = ABL / "group_bootstrap"
OUT.mkdir(parents=True, exist_ok=True)

FILES = {
    "RGB": ABL / "rgb/test_predictions.csv",
    "RGB+frequency": ABL / "rgb_frequency/test_predictions.csv",
    "RGB+motion": ABL / "rgb_motion/test_predictions.csv",
    "Full multimodal": ROOT / "detailed_evaluation/test_predictions.csv",
}

KEYS = ["path", "method", "source_group", "y_true"]
N_BOOT = 10000
SEED = 20261030

# --------------------------------------------------
# Load and validate predictions
# --------------------------------------------------

frames = {}

for model, path in FILES.items():
    if not path.is_file():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required = KEYS + ["y_pred", "fake_probability"]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"{model}: missing columns {missing}")

    if df[KEYS].isna().any().any():
        raise ValueError(f"{model}: missing identity or label values")

    if df["path"].duplicated().any():
        raise ValueError(f"{model}: duplicate video paths")

    df["y_true"] = df["y_true"].astype(int)
    df["y_pred"] = df["y_pred"].astype(int)

    if not set(df["y_true"].unique()).issubset({0, 1}):
        raise ValueError(f"{model}: unexpected true labels")
    if not set(df["y_pred"].unique()).issubset({0, 1}):
        raise ValueError(f"{model}: unexpected predicted labels")
    if not df["fake_probability"].between(0, 1).all():
        raise ValueError(f"{model}: invalid probabilities")

    frames[model] = df.sort_values("path").reset_index(drop=True)

    print(
        f"{model}: rows={len(df)}, "
        f"paths={df.path.nunique()}, "
        f"groups={df.source_group.nunique()}, "
        f"labels={df.y_true.value_counts().to_dict()}"
    )

# Identity and label alignment
reference = frames["RGB"][KEYS].copy()

for model, df in frames.items():
    check = df[KEYS].reset_index(drop=True)
    if not reference.reset_index(drop=True).equals(check):
        raise RuntimeError(
            f"{model}: video, source-group, method or label alignment differs"
        )

print("\nALIGNMENT VERIFIED")
print("All models have identical video paths, labels and source groups.")

# --------------------------------------------------
# Point estimates
# --------------------------------------------------

models = list(frames)
y = frames["RGB"]["y_true"].to_numpy()
groups = frames["RGB"]["source_group"].to_numpy()

preds = {
    name: frames[name]["y_pred"].to_numpy()
    for name in models
}

def macro_f1(actual, predicted):
    return f1_score(
        actual, predicted,
        labels=[0, 1],
        average="macro",
        zero_division=0
    )

point = {}

print("\nPOINT ESTIMATES")
for name in models:
    point[name] = macro_f1(y, preds[name])
    acc = accuracy_score(y, preds[name])
    print(
        f"{name}: accuracy={acc:.6f}, "
        f"macro-F1={point[name]:.6f}, "
        f"errors={(y != preds[name]).sum()}"
    )

# --------------------------------------------------
# Paired source-group bootstrap
# --------------------------------------------------

unique_groups = np.unique(groups)
group_indices = {
    g: np.flatnonzero(groups == g)
    for g in unique_groups
}

rng = np.random.default_rng(SEED)

pairs = [
    ("RGB+motion", "RGB"),
    ("RGB+motion", "RGB+frequency"),
    ("RGB+motion", "Full multimodal"),
]

boot_scores = {name: [] for name in models}
boot_diffs = {pair: [] for pair in pairs}

for b in range(N_BOOT):
    sampled_groups = rng.choice(
        unique_groups,
        size=len(unique_groups),
        replace=True
    )

    idx = np.concatenate([
        group_indices[g] for g in sampled_groups
    ])

    actual = y[idx]
    scores = {}

    for name in models:
        scores[name] = macro_f1(actual, preds[name][idx])
        boot_scores[name].append(scores[name])

    for pair in pairs:
        boot_diffs[pair].append(
            scores[pair[0]] - scores[pair[1]]
        )

    if (b + 1) % 2000 == 0:
        print(f"Bootstrap replicates: {b + 1}/{N_BOOT}")

# --------------------------------------------------
# Confidence intervals and paired differences
# --------------------------------------------------

rows = []

for name in models:
    values = np.asarray(boot_scores[name])
    rows.append({
        "comparison": name,
        "point_macro_f1": point[name],
        "ci95_low": np.percentile(values, 2.5),
        "ci95_high": np.percentile(values, 97.5),
        "bootstrap_unit": "source_group",
        "bootstrap_replicates": N_BOOT,
    })

pd.DataFrame(rows).to_csv(
    OUT / "model_group_bootstrap_ci.csv",
    index=False
)

diff_rows = []

for better, comparator in pairs:
    values = np.asarray(boot_diffs[(better, comparator)])
    diff = point[better] - point[comparator]

    diff_rows.append({
        "comparison": f"{better} minus {comparator}",
        "observed_macro_f1_difference": diff,
        "ci95_low": np.percentile(values, 2.5),
        "ci95_high": np.percentile(values, 97.5),
        "bootstrap_probability_difference_le_zero":
            np.mean(values <= 0),
        "bootstrap_probability_difference_ge_zero":
            np.mean(values >= 0),
        "bootstrap_replicates": N_BOOT,
        "bootstrap_unit": "source_group",
    })

diff_df = pd.DataFrame(diff_rows)
diff_df.to_csv(
    OUT / "paired_group_bootstrap_differences.csv",
    index=False
)

print("\nMODEL GROUP-BOOTSTRAP 95% CIs")
print(pd.DataFrame(rows).to_string(index=False))

print("\nPAIRED GROUP-BOOTSTRAP DIFFERENCES")
print(diff_df.to_string(index=False))

print("\nSaved results in:", OUT)
