"""Summarise the ablation runs from their saved validation metrics.

Every number written by this script is read from a val_metrics.json produced by
src/train.py. If a run is missing, its row says so instead of showing a number.
The ablations were evaluated on the validation split only (seed 42).

Outputs
    results/ablations/ablation_summary.csv
    results/ablations/ablation_summary.json
    results/figures/ablation_component_contributions.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = ROOT / "results"

# (experiment name used in the table, result folder, config, what differs from the proposed recipe)
RUNS = [
    ("Baseline CNN (Scratch)", RESULTS / "baseline" / "seed42", "configs/baseline.yaml",
     "Different model: 3-block scratch CNN (reference)"),
    ("ResNet-18 (Frozen Backbone)", RESULTS / "ablations" / "ablation_a1_resnet18_frozen" / "seed42",
     "configs/ablations/a1_resnet18_frozen.yaml",
     "Only the head trains; no augmentation, label smoothing, class weights or dropout"),
    ("ResNet-18 (Full Fine-Tuning)", RESULTS / "ablations" / "ablation_a1_resnet18_full" / "seed42",
     "configs/ablations/a1_resnet18_full.yaml",
     "All layers from epoch 1 at lr 1e-4; no augmentation, label smoothing, class weights or dropout"),
    ("Staged ResNet-18 (No Augmentation)", RESULTS / "ablations" / "ablation_a4_staged_noaug_weighted" / "seed42",
     "configs/ablations/a4_staged_noaug_weighted.yaml",
     "No augmentation, no label smoothing, dropout 0"),
    ("Staged ResNet-18 (Unweighted CE)", RESULTS / "ablations" / "ablation_a3_staged_aug_ls" / "seed42",
     "configs/ablations/a3_staged_aug_ls.yaml",
     "Plain cross-entropy instead of class-weighted, dropout 0"),
    ("Full Proposed Model", RESULTS / "proposed" / "seed42", "configs/proposed.yaml",
     "None (reference)"),
]


def load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main() -> None:
    out_dir = RESULTS / "ablations"
    fig_dir = RESULTS / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, folder, config, change in RUNS:
        m = load(folder / "val_metrics.json")
        rows.append({
            "experiment": name,
            "config_file": config,
            "change_vs_proposed": change,
            "status": "Trained & Evaluated" if m else "missing: run not found",
            "val_macro_f1": f"{m['macro_f1']:.4f}" if m else "",
            "val_balanced_acc": f"{m['balanced_accuracy']:.4f}" if m else "",
            "val_virus_recall": f"{m['per_class']['VIRUS']['recall']:.4f}" if m else "",
            "val_bacteria_recall": f"{m['per_class']['BACTERIA']['recall']:.4f}" if m else "",
        })

    seed_f1 = [m["macro_f1"] for s in (42, 43, 44)
               if (m := load(RESULTS / "proposed" / f"seed{s}" / "val_metrics.json"))]

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "ablation_summary.csv", index=False)
    (out_dir / "ablation_summary.json").write_text(json.dumps({
        "split": "validation",
        "seed": 42,
        "test_evaluated": False,
        "proposed_val_macro_f1_seeds_42_44": [round(v, 4) for v in seed_f1],
        "rows": rows,
    }, indent=2), encoding="utf-8")
    print(df[["experiment", "val_macro_f1", "val_balanced_acc", "val_virus_recall"]].to_string(index=False))

    done = df[df["val_macro_f1"] != ""].copy()
    done["f1"] = done["val_macro_f1"].astype(float)
    done = done.sort_values("f1")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    if len(seed_f1) > 1:
        ax.axvspan(min(seed_f1), max(seed_f1), color="0.85", label="proposed, seeds 42-44")
    colors = ["#2f6fb3" if e == "Full Proposed Model" else "0.55" for e in done["experiment"]]
    ax.scatter(done["f1"], done["experiment"], color=colors, s=60, zorder=3)
    for f1, name in zip(done["f1"], done["experiment"]):
        ax.annotate(f"{f1:.3f}", (f1, name), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=8)
    ax.set_xlim(0.55, 0.85)
    ax.set_xlabel("Validation macro-F1 (seed 42, N = 817)")
    ax.set_title("Pretraining does most of the work; other changes stay near seed noise", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "ablation_component_contributions.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
