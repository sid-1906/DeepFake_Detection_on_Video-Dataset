#!/usr/bin/env python3

import json
import hashlib
import html
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "experiments/source_disjoint_v1/explainability"
OUT = BASE / "integrated_reports"

PREDICTIONS = (
    ROOT / "experiments/source_disjoint_v1/detailed_evaluation/"
    "test_predictions.csv"
)
OCCLUSION = (
    BASE / "modality_occlusion_results/test_occlusion_predictions.csv"
)

BRANCHES = {
    "RGB": BASE / "rgb_gradcam_results",
    "Frequency": BASE / "frequency_gradcam_results",
    "Motion": BASE / "motion_explainability_results",
}

CONDITIONS = [
    "full",
    "rgb_suppressed",
    "frequency_suppressed",
    "motion_suppressed",
]


def read_json(path):
    with path.open() as f:
        return json.load(f)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe(value):
    return html.escape(str(value))


def relative_asset(path, report_dir):
    return html.escape(Path(path).resolve().relative_to(
        report_dir.resolve()
    ).as_posix()) if False else html.escape(
        __import__("os").path.relpath(
            Path(path).resolve(), report_dir.resolve()
        )
    )


def image_block(path, caption, report_dir, width="100%"):
    if not path.exists():
        return (
            f'<p class="missing">Image unavailable: {safe(path.name)}</p>'
        )
    src = relative_asset(path, report_dir)
    return (
        f'<figure><a href="{src}" target="_blank">'
        f'<img src="{src}" style="width:{width}" loading="lazy"></a>'
        f'<figcaption>{safe(caption)}</figcaption></figure>'
    )


def find_sample_folder(branch_root, category, sample_id):
    folder = branch_root / category / sample_id
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing explanation folder: {folder}")
    return folder


def make_table(headers, rows):
    head = "".join(f"<th>{safe(x)}</th>" for x in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{x}</td>" for x in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def verify_metadata(metadata_items):
    reference = metadata_items[0]
    keys = [
        "video_path", "method", "source_group",
        "true_label", "predicted_label",
    ]
    for item in metadata_items[1:]:
        for key in keys:
            if item.get(key) != reference.get(key):
                raise ValueError(
                    f"Metadata mismatch for {key}: "
                    f"{reference.get(key)} != {item.get(key)}"
                )
    return reference


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    for path in [PREDICTIONS, OCCLUSION]:
        if not path.exists():
            raise FileNotFoundError(path)

    predictions = pd.read_csv(PREDICTIONS)
    occlusion = pd.read_csv(OCCLUSION)

    join_keys = ["path", "method", "source_group", "y_true"]

    if predictions.duplicated(join_keys).any():
        raise ValueError("Duplicate records in detailed predictions.")
    if occlusion.duplicated(join_keys).any():
        raise ValueError("Duplicate records in occlusion predictions.")

    merged = predictions.merge(
        occlusion,
        on=join_keys,
        how="outer",
        validate="one_to_one",
        indicator=True,
        suffixes=("_eval", "_occ"),
    )

    if not (merged["_merge"] == "both").all():
        raise ValueError("Prediction and occlusion CSV records do not align.")

    if (merged["y_pred"] != merged["full_pred"]).any():
        raise ValueError("Full-model predicted classes do not match.")

    merged = merged.drop(columns="_merge")

    # The two evaluation scripts ran inference separately. Retain and report
    # any small probability differences rather than requiring exact equality.
    probability_difference = (
        merged["fake_probability"] - merged["full_p_fake"]
    ).abs()

    print(
        "Maximum full-model probability difference:",
        float(probability_difference.max()),
    )
    print(
        "Mean full-model probability difference:",
        float(probability_difference.mean()),
    )

    if not set(merged["y_true"].unique()).issubset({0, 1}):
        raise ValueError("Unexpected ground-truth label values.")

    if not set(merged["y_pred"].unique()).issubset({0, 1}):
        raise ValueError("Unexpected prediction label values.")

    # The four selected cases are identified by their existing explanation metadata.
    selected = []
    for branch_name, branch_root in BRANCHES.items():
        for metadata_path in sorted(branch_root.glob("**/metadata.json")):
            meta = read_json(metadata_path)
            selected.append((
                meta["category"],
                metadata_path.parent.name,
                branch_name,
            ))

    # Unique case folders are identified from RGB metadata.
    rgb_metadata_paths = sorted(
        (BRANCHES["RGB"]).glob("**/metadata.json")
    )
    if len(rgb_metadata_paths) != 4:
        raise ValueError(
            f"Expected 4 RGB case metadata files; found {len(rgb_metadata_paths)}"
        )

    index_items = []

    for rgb_meta_path in rgb_metadata_paths:
        rgb_meta = read_json(rgb_meta_path)
        category = rgb_meta["category"]
        sample_id = rgb_meta_path.parent.name

        metadata_items = []
        folders = {}

        for branch_name, branch_root in BRANCHES.items():
            folder = find_sample_folder(
                branch_root, category, sample_id
            )
            meta_path = folder / "metadata.json"
            if not meta_path.exists():
                raise FileNotFoundError(meta_path)
            folders[branch_name] = folder
            metadata_items.append(read_json(meta_path))

        meta = verify_metadata(metadata_items)

        match = merged[
            (merged["path"] == meta["video_path"])
            & (merged["method"] == meta["method"])
            & (merged["source_group"] == meta["source_group"])
            & (merged["y_true"] == meta["true_label"])
        ]

        if len(match) != 1:
            raise ValueError(
                f"Expected exactly one prediction record for {meta['video_path']}; "
                f"found {len(match)}"
            )

        record = match.iloc[0]
        report_dir = OUT / f"{category}_{sample_id}"
        report_dir.mkdir(parents=True, exist_ok=True)

        true_label = int(record["y_true"])
        predicted = int(record["y_pred"])
        fake_probability = float(record["fake_probability"])
        real_probability = 1.0 - fake_probability

        label_name = lambda x: "FAKE" if int(x) == 1 else "REAL"
        correctness = "Correct" if true_label == predicted else "Incorrect"

        video_path = ROOT / meta["video_path"]
        video_exists = video_path.is_file()
        video_hash = sha256_file(video_path) if video_exists else None

        # Classification information.
        classification_rows = [
            ["Benchmark ground truth", label_name(true_label)],
            ["Model prediction", label_name(predicted)],
            ["Prediction outcome", correctness],
            ["REAL probability", f"{real_probability:.6f}"],
            ["FAKE probability", f"{fake_probability:.6f}"],
            ["Manipulation category", safe(meta["method"])],
            ["Source group", safe(meta["source_group"])],
        ]

        classification_table = make_table(
            ["Field", "Value"], classification_rows
        )

        # Modality occlusion.
        occlusion_rows = []
        for condition in CONDITIONS:
            pred = int(record[f"{condition}_pred"])
            prob = float(record[f"{condition}_p_fake"])
            correct = bool(record[f"{condition}_correct"])
            if condition == "full":
                delta = 0.0
                changed = "—"
            else:
                delta = float(
                    record[f"{condition}_probability_delta"]
                )
                changed = (
                    "Yes" if bool(
                        record[f"{condition}_prediction_changed"]
                    ) else "No"
                )

            occlusion_rows.append([
                safe(condition.replace("_", " ")),
                label_name(pred),
                f"{prob:.6f}",
                "Correct" if correct else "Incorrect",
                changed,
                f"{delta:+.6f}",
            ])

        occlusion_table = make_table(
            [
                "Input condition", "Prediction", "Fake probability",
                "Outcome", "Prediction changed?", "Fake probability change",
            ],
            occlusion_rows,
        )

        # Branch explanation figures.
        branch_sections = []
        for branch_name, folder in folders.items():
            overlay_images = [
                folder / f"frame_{i:02d}_overlay.png"
                for i in range(8)
            ]
            original_images = [
                folder / f"frame_{i:02d}_original.png"
                for i in range(8)
            ]
            heatmap_images = [
                folder / f"frame_{i:02d}_heatmap.png"
                for i in range(8)
            ]

            contact = None
            if branch_name == "RGB":
                contact = (
                    BRANCHES["RGB"] / "contact_sheets"
                    / f"{category}_{sample_id}.jpg"
                )
            elif branch_name == "Frequency":
                contact = (
                    BRANCHES["Frequency"] / "frequency_contact_sheets"
                    / f"{category}_{sample_id}.jpg"
                )

            section = f"<h3>{safe(branch_name)} explanation</h3>"

            if contact and contact.exists():
                section += image_block(
                    contact, f"{branch_name} eight-frame contact sheet",
                    report_dir,
                )

            section += "<h4>Frame-level overlays</h4><div class='gallery'>"
            for i, image_path in enumerate(overlay_images):
                section += image_block(
                    image_path, f"{branch_name} overlay — frame {i + 1}",
                    report_dir, "100%",
                )
            section += "</div>"

            section += (
                "<details><summary>View original frames and heatmaps</summary>"
                "<div class='gallery'>"
            )
            for i, (original, heatmap) in enumerate(
                zip(original_images, heatmap_images)
            ):
                section += image_block(
                    original, f"Original frame {i + 1}", report_dir
                )
                section += image_block(
                    heatmap, f"{branch_name} heatmap — frame {i + 1}",
                    report_dir,
                )
            section += "</div></details>"

            branch_meta = read_json(folder / "metadata.json")
            section += (
                f"<p><b>Attribution method:</b> "
                f"{safe(branch_meta.get('heatmap_method', 'Not specified'))}"
                f"<br><b>Target layer:</b> "
                f"{safe(branch_meta.get('target_layer', 'Not specified'))}</p>"
            )
            branch_sections.append(section)

        # Temporal attention.
        motion_meta = read_json(
            folders["Motion"] / "metadata.json"
        )
        weights = motion_meta.get("temporal_attention_weights", [])
        attention_plot = (
            BRANCHES["Motion"] / "attention_plots"
            / f"{category}_{sample_id}.png"
        )

        attention_section = ""
        if weights:
            if len(weights) != 8:
                raise ValueError(
                    f"Expected 8 attention weights, found {len(weights)}"
                )
            attention_rows = [
                [f"Frame {i + 1}", f"{float(w):.6f}"]
                for i, w in enumerate(weights)
            ]
            attention_section += make_table(
                ["Frame", "Attention weight"], attention_rows
            )
            attention_section += (
                f"<p>Sum of weights: "
                f"{sum(float(w) for w in weights):.6f}</p>"
            )
        else:
            attention_section += "<p>No temporal attention weights found.</p>"

        if attention_plot.exists():
            attention_section += image_block(
                attention_plot,
                "Temporal attention across the eight sampled frames",
                report_dir,
            )

        # Video integrity information.
        if video_exists:
            integrity = (
                f"<p><b>Video file:</b> {safe(meta['video_path'])}</p>"
                f"<p><b>SHA-256:</b><br><code>{video_hash}</code></p>"
                "<p>Hash calculated from the locally available file at report "
                "generation time. This records file identity for this analysis; "
                "it does not establish provenance, acquisition history or chain "
                "of custody.</p>"
            )
        else:
            integrity = (
                f"<p>Source video not found at the expected project path: "
                f"<code>{safe(meta['video_path'])}</code>. "
                "No source-video hash was calculated.</p>"
            )

        title = f"{meta['method']} — {sample_id}"
        report_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{safe(title)} — Examiner-facing report</title>
<style>
body {{font-family:Arial,sans-serif;max-width:1100px;margin:30px auto;padding:0 18px;line-height:1.55;color:#20242a}}
h1,h2,h3 {{line-height:1.25}}
h1 {{font-size:27px}}
h2 {{border-bottom:1px solid #bbb;padding-bottom:6px;margin-top:32px}}
table {{border-collapse:collapse;width:100%;margin:14px 0 24px}}
th,td {{border:1px solid #ccc;padding:9px;text-align:left;vertical-align:top}}
th {{background:#f1f3f5}}
figure {{margin:8px 0 20px;max-width:100%}}
figure img {{height:auto;display:block;border:1px solid #ddd}}
figcaption {{font-size:13px;color:#555;margin-top:5px}}
.gallery {{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}}
.gallery figure {{min-width:0}}
code {{overflow-wrap:anywhere}}
.notice {{background:#fff6df;border-left:4px solid #c28b18;padding:14px;margin:18px 0}}
.missing {{color:#a33}}
small,.muted {{color:#555}}
</style>
</head>
<body>
<p><a href="../index.html">← All selected reports</a></p>
<h1>Explainable Multimodal Deepfake Forensic Decision-Support Framework</h1>
<h2>Preliminary examination report</h2>
<p><b>Case sample:</b> {safe(sample_id)} |
<b>Category:</b> {safe(category)}</p>
<div class="notice">
<b>Important interpretation notice:</b> This is a research-system output
for preliminary decision support. A classification, probability, heatmap,
attention weight or modality-sensitivity result is not proof of authenticity
or manipulation, and does not establish legal admissibility. Independent
forensic examination is required.
</div>

<h2>1. Video identification and classification</h2>
{classification_table}
<p><b>Video path:</b> <code>{safe(meta['video_path'])}</code></p>

<h2>2. RGB, frequency and motion explanations</h2>
<p>Heatmaps visualise model attribution at the selected network layers.
They do not identify verified manipulation artifacts.</p>
{''.join(branch_sections)}

<h2>3. Temporal attention</h2>
<p>Attention weights describe the model's temporal aggregation over the
sampled sequence. They should not be interpreted as causal explanations
or proof that a frame contains manipulation.</p>
{attention_section}

<h2>4. Modality-occlusion sensitivity</h2>
<p>Each condition suppresses one input modality by replacing its tensor
with zeros at inference time. These interventions measure sensitivity of
this trained model and may introduce out-of-distribution inputs. They are
not equivalent to retraining modality ablations.</p>
{occlusion_table}

<h2>5. File integrity record</h2>
{integrity}

<h2>6. Examiner-facing interpretation</h2>
<p>The model output may be used to flag this video for further review.
An examiner should independently assess source provenance, file integrity,
acquisition and handling records, encoding history, relevant original
recordings, and other available evidence. The visual explanations indicate
which internal representations influenced model behaviour; they do not
verify the presence of manipulation.</p>

<h2>7. Limitations</h2>
<ul>
<li>This is a selected case study, not a representative sample of all test videos.</li>
<li>Grad-CAM is a model-attribution visualisation and may be spatially coarse.</li>
<li>Temporal attention weights are descriptive and not necessarily causal.</li>
<li>Zero-input occlusion may create unfamiliar inputs for the trained model.</li>
<li>Model confidence is not a calibrated forensic certainty.</li>
<li>Benchmark labels and predictions do not establish legal authenticity or admissibility.</li>
</ul>
<p class="muted">Generated from existing experiment outputs. No model retraining
or checkpoint modification was performed to create this report.</p>
</body>
</html>
"""

        report_path = report_dir / "report.html"
        report_path.write_text(report_html, encoding="utf-8")

        index_items.append({
            "title": title,
            "category": category,
            "method": meta["method"],
            "outcome": correctness,
            "probability": fake_probability,
            "path": report_path.relative_to(OUT).as_posix(),
        })

        print("Created:", report_path)

    # Combined index.
    rows = []
    for item in index_items:
        rows.append([
            safe(item["title"]),
            safe(item["category"]),
            safe(item["method"]),
            safe(item["outcome"]),
            f"{item['probability']:.6f}",
            f'<a href="{safe(item["path"])}">Open report</a>',
        ])

    index_table = make_table(
        [
            "Sample", "Case category", "Manipulation method",
            "Model outcome", "Fake probability", "Report",
        ],
        rows,
    )

    index_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Integrated examiner-facing reports</title>
<style>
body {{font-family:Arial,sans-serif;max-width:1100px;margin:35px auto;padding:0 18px;line-height:1.55}}
table {{border-collapse:collapse;width:100%;margin:18px 0}}
th,td {{border:1px solid #ccc;padding:10px;text-align:left}}
th {{background:#f1f3f5}}
.notice {{background:#fff6df;border-left:4px solid #c28b18;padding:14px}}
</style>
</head>
<body>
<h1>Explainable Multimodal Deepfake Forensic Decision-Support Framework</h1>
<h2>Integrated examiner-facing case reports</h2>
<p>Four selected test-set cases with RGB, frequency and motion explanations,
temporal attention, modality-occlusion sensitivity and file-integrity records.</p>
<div class="notice"><b>Research-use notice:</b> These reports support preliminary
review only. Model outputs are not proof of manipulation, authenticity or
legal admissibility.</div>
{index_table}
<p>All reports are generated from saved experiment outputs. The original
checkpoint, predictions and explanation files remain unchanged.</p>
</body>
</html>
"""

    (OUT / "index.html").write_text(index_html, encoding="utf-8")

    print("\n" + "=" * 72)
    print("INTEGRATED REPORT GENERATION COMPLETE")
    print("=" * 72)
    print("Reports created:", len(index_items))
    print("Output directory:", OUT)
    print("Index:", OUT / "index.html")


if __name__ == "__main__":
    main()
