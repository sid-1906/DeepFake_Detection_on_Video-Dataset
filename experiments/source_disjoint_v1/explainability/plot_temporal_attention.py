import json
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(
    "experiments/source_disjoint_v1/explainability/"
    "motion_explainability_results"
)

OUT = ROOT / "attention_plots"
OUT.mkdir(exist_ok=True)

WIDTH, HEIGHT = 1000, 600

for p in sorted(ROOT.glob("*/*/metadata.json")):
    data = json.loads(p.read_text())
    weights = data["temporal_attention_weights"]

    if len(weights) != 8:
        raise ValueError(f"Expected 8 weights: {p}")

    image = np.full((HEIGHT, WIDTH, 3), 255, dtype=np.uint8)

    left, right = 100, 940
    top, bottom = 130, 475
    plot_height = bottom - top

    maximum = max(weights) * 1.2
    maximum = max(maximum, 0.01)

    cv2.putText(
        image, f'{data["method"]} | {data["category"]}',
        (100, 65), cv2.FONT_HERSHEY_SIMPLEX,
        0.85, (20, 20, 20), 2
    )

    cv2.putText(
        image, "Temporal attention weight",
        (100, 105), cv2.FONT_HERSHEY_SIMPLEX,
        0.55, (70, 70, 70), 1
    )

    cv2.line(image, (left, bottom), (right, bottom), (40, 40, 40), 2)

    bar_width = 55
    spacing = (right - left - 8 * bar_width) // 8

    for i, weight in enumerate(weights):
        x = left + spacing // 2 + i * (bar_width + spacing)
        bar_height = int((weight / maximum) * plot_height)
        y = bottom - bar_height

        cv2.rectangle(
            image, (x, y), (x + bar_width, bottom),
            (180, 100, 35), -1
        )

        cv2.putText(
            image, f"{weight:.3f}",
            (x - 5, y - 12), cv2.FONT_HERSHEY_SIMPLEX,
            0.48, (20, 20, 20), 1
        )

        cv2.putText(
            image, f"Frame {i + 1}",
            (x - 8, bottom + 30), cv2.FONT_HERSHEY_SIMPLEX,
            0.42, (30, 30, 30), 1
        )

    cv2.putText(
        image, "Attention weights sum to 1.0",
        (100, 545), cv2.FONT_HERSHEY_SIMPLEX,
        0.55, (70, 70, 70), 1
    )

    output = OUT / f"{p.parent.parent.name}_{p.parent.name}.png"
    cv2.imwrite(str(output), image)
    print("Saved:", output)

print("\nAll temporal attention plots generated.")
