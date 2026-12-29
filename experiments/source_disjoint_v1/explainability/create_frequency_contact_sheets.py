from pathlib import Path
import cv2
import numpy as np

ROOT = Path(
    "experiments/source_disjoint_v1/explainability/frequency_gradcam_results"
)
OUT = ROOT / "frequency_contact_sheets"
OUT.mkdir(exist_ok=True)

samples = [
    ROOT / "correct_fake/sample_0001",
    ROOT / "correct_fake/sample_0003",
    ROOT / "false_negative/sample_0000",
    ROOT / "false_negative/sample_0013",
]

for sample in samples:
    panels = []

    for i in range(8):
        original = cv2.imread(str(sample / f"frame_{i:02d}_original.png"))
        overlay = cv2.imread(str(sample / f"frame_{i:02d}_overlay.png"))

        if original is None or overlay is None:
            raise FileNotFoundError(f"Missing image in {sample}, frame {i}")

        original = cv2.resize(original, (224, 224))
        overlay = cv2.resize(overlay, (224, 224))

        panel = np.hstack([original, overlay])
        cv2.putText(
            panel, f"Frame {i}: Original | Grad-CAM",
            (5, 18), cv2.FONT_HERSHEY_SIMPLEX,
            0.45, (255, 255, 255), 1, cv2.LINE_AA
        )
        panels.append(panel)

    sheet = np.vstack(panels)
    output = OUT / f"{sample.parent.name}_{sample.name}.jpg"
    cv2.imwrite(str(output), sheet)
    print("Saved:", output)

print("Contact sheets complete.")
