from pathlib import Path
import pandas as pd

ROOT = Path("experiments/source_disjoint_v1")
ABL = ROOT / "ablations"

FILES = {
    "RGB": ABL / "rgb/test_predictions.csv",
    "RGB+frequency": ABL / "rgb_frequency/test_predictions.csv",
    "RGB+motion": ABL / "rgb_motion/test_predictions.csv",
    "Full multimodal": ROOT / "detailed_evaluation/test_predictions.csv",
}

frames = []

for model, path in FILES.items():
    df = pd.read_csv(path)
    df["model_name"] = model
    df["error"] = df["y_true"] != df["y_pred"]
    df["error_type"] = "correct"
    df.loc[(df.y_true == 0) & (df.y_pred == 1), "error_type"] = "false_positive"
    df.loc[(df.y_true == 1) & (df.y_pred == 0), "error_type"] = "false_negative"
    frames.append(df)

data = pd.concat(frames, ignore_index=True)

# Method-wise results
rows = []
for (model, method), g in data.groupby(["model_name", "method"]):
    real = g[g.y_true == 0]
    fake = g[g.y_true == 1]
    rows.append({
        "model": model,
        "method": method,
        "videos": len(g),
        "errors": int(g.error.sum()),
        "accuracy": (g.y_true == g.y_pred).mean(),
        "real_videos": len(real),
        "false_positives": int(((real.y_pred == 1)).sum()),
        "fake_videos": len(fake),
        "false_negatives": int(((fake.y_pred == 0)).sum()),
    })

summary = pd.DataFrame(rows)
out = ABL / "method_error_analysis"
out.mkdir(parents=True, exist_ok=True)

summary.to_csv(out / "method_wise_errors.csv", index=False)

# Error-type totals for each model
error_summary = (
    data.groupby(["model_name", "error_type"])
    .size()
    .unstack(fill_value=0)
    .reset_index()
)
error_summary.to_csv(out / "error_type_totals.csv", index=False)

# Videos where models disagree
wide = data.pivot(
    index=["path", "method", "source_group", "y_true"],
    columns="model_name",
    values="y_pred"
).reset_index()

model_cols = list(FILES.keys())
wide["number_of_disagreements"] = wide[model_cols].nunique(axis=1)
wide[wide.number_of_disagreements > 1].to_csv(
    out / "model_disagreements.csv", index=False
)

print("\nMETHOD-WISE ERROR ANALYSIS")
print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\nERROR TYPE TOTALS")
print(error_summary.to_string(index=False))

print("\nMODEL DISAGREEMENTS")
print("Videos on which at least two models disagree:",
      int((wide.number_of_disagreements > 1).sum()))

print("\nSaved files to:", out)
