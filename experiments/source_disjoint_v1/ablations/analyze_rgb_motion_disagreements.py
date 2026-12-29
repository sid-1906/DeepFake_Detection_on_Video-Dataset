import pandas as pd

p = "experiments/source_disjoint_v1/ablations/method_error_analysis/model_disagreements.csv"
df = pd.read_csv(p)

models = ["RGB", "RGB+frequency", "RGB+motion", "Full multimodal"]

# Focus on videos where RGB and RGB+motion disagree
subset = df[df["RGB"] != df["RGB+motion"]].copy()

print("RGB vs RGB+motion disagreement videos:", len(subset))

for model in models:
    subset[model + "_correct"] = subset[model] == subset["y_true"]

print("\nOVERALL CORRECTNESS ON THESE VIDEOS")
for model in models:
    correct = int(subset[model + "_correct"].sum())
    print(f"{model:18s}: correct={correct:2d}, incorrect={len(subset)-correct:2d}")

print("\nDIRECT RGB vs RGB+MOTION")
rgb_correct = subset["RGB_correct"]
motion_correct = subset["RGB+motion_correct"]

print("RGB correct, motion incorrect:", int((rgb_correct & ~motion_correct).sum()))
print("Motion correct, RGB incorrect:", int((~rgb_correct & motion_correct).sum()))
print("Both correct:", int((rgb_correct & motion_correct).sum()))
print("Both incorrect:", int((~rgb_correct & ~motion_correct).sum()))

print("\nBY MANIPULATION METHOD")
rows = []
for method, g in subset.groupby("method"):
    rows.append({
        "method": method,
        "videos": len(g),
        "RGB_correct": int((g["RGB"] == g["y_true"]).sum()),
        "motion_correct": int((g["RGB+motion"] == g["y_true"]).sum()),
        "motion_wins": int(
            ((g["RGB"] != g["y_true"]) &
             (g["RGB+motion"] == g["y_true"])).sum()
        ),
        "RGB_wins": int(
            ((g["RGB"] == g["y_true"]) &
             (g["RGB+motion"] != g["y_true"])).sum()
        ),
    })

print(pd.DataFrame(rows).to_string(index=False))

print("\nREAL/FAKE DISTRIBUTION")
print(subset["y_true"].value_counts().rename(index={0:"REAL", 1:"FAKE"}).to_string())
