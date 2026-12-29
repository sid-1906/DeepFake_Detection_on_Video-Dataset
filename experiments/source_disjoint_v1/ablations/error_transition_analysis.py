import pandas as pd
from pathlib import Path

base = Path("experiments/source_disjoint_v1")
abl = base / "ablations"

files = {
    "RGB": abl / "rgb/test_predictions.csv",
    "RGB+frequency": abl / "rgb_frequency/test_predictions.csv",
    "RGB+motion": abl / "rgb_motion/test_predictions.csv",
    "Full multimodal": base / "detailed_evaluation/test_predictions.csv",
}

frames = []
for model, path in files.items():
    df = pd.read_csv(path)
    df = df[["path", "method", "source_group", "y_true", "y_pred"]]
    df = df.rename(columns={"y_pred": model})
    frames.append(df)

merged = frames[0]
for df in frames[1:]:
    merged = merged.merge(
        df, on=["path", "method", "source_group", "y_true"],
        validate="one_to_one"
    )

models = list(files)
rows = []

for model in models[1:]:
    rgb_correct = merged["RGB"] == merged["y_true"]
    other_correct = merged[model] == merged["y_true"]

    rows.append({
        "comparison": f"{model} vs RGB",
        "both_correct": int((rgb_correct & other_correct).sum()),
        "RGB_fixes_lost": int((rgb_correct & ~other_correct).sum()),
        "errors_fixed": int((~rgb_correct & other_correct).sum()),
        "both_wrong": int((~rgb_correct & ~other_correct).sum()),
        "net_correct_change": int(other_correct.sum() - rgb_correct.sum())
    })

print("FULL TEST-SET ERROR TRANSITIONS")
print(pd.DataFrame(rows).to_string(index=False))

print("\nRGB+MOTION TRANSITIONS BY CATEGORY")
rgb_correct = merged["RGB"] == merged["y_true"]
motion_correct = merged["RGB+motion"] == merged["y_true"]

for method, g in merged.groupby("method"):
    rc = g["RGB"] == g["y_true"]
    mc = g["RGB+motion"] == g["y_true"]
    print(
        f"{method:16s} "
        f"n={len(g):3d} "
        f"RGB_correct={int(rc.sum()):3d} "
        f"motion_correct={int(mc.sum()):3d} "
        f"fixed={int((~rc & mc).sum()):3d} "
        f"new_errors={int((rc & ~mc).sum()):3d}"
    )

out = abl / "error_transition_analysis"
out.mkdir(exist_ok=True)
merged.to_csv(out / "aligned_all_model_predictions.csv", index=False)
pd.DataFrame(rows).to_csv(out / "overall_error_transitions.csv", index=False)

print("\nSaved to:", out)
