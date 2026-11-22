"""Orchestrator to run key ablation experiments and record authentic metrics.

Runs the 4 primary ablations:
1. ResNet-18 (Frozen Backbone)
2. ResNet-18 (Full Fine-Tuning without Staging)
3. Staged ResNet-18 (No Augmentation)
4. Staged ResNet-18 (Unweighted Cross-Entropy)

Updates results/ablations/ablation_summary.csv and .json with verified real numbers.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import torch

from src.train import train
from src.utils import load_config, resolve_path

KEY_ABLATIONS = [
    {
        "key": "ResNet-18 (Frozen Backbone)",
        "config_file": "configs/ablations/a1_resnet18_frozen.yaml",
        "category": "A1: Backbone Regime",
        "hypothesis": "Linear probe tests generalizability of frozen ImageNet features without domain fine-tuning."
    },
    {
        "key": "ResNet-18 (Full Fine-Tuning)",
        "config_file": "configs/ablations/a1_resnet18_full.yaml",
        "category": "A1: Backbone Regime",
        "hypothesis": "End-to-end unfreezing from epoch 1 causes catastrophic forgetting in early convolutional layers."
    },
    {
        "key": "Staged ResNet-18 (No Augmentation)",
        "config_file": "configs/ablations/a4_staged_noaug_weighted.yaml",
        "category": "A2: Augmentation",
        "hypothesis": "Isolates the regularization benefit of affine transforms on small pediatric datasets."
    },
    {
        "key": "Staged ResNet-18 (Unweighted CE)",
        "config_file": "configs/ablations/a3_staged_aug_ls.yaml",
        "category": "A4: Imbalance Handling",
        "hypothesis": "Unweighted loss causes predictions to bias toward majority BACTERIA class."
    },
]


def run_experiment(item: dict, seed: int = 42) -> dict:
    cfg_file = item["config_file"]
    print(f"\n{'='*70}")
    print(f"STARTING ABLATION: {item['key']}")
    print(f"Config: {cfg_file} | Seed: {seed}")
    print(f"{'='*70}")

    config = load_config(cfg_file)
    t0 = time.time()
    result = train(config, seed=seed)
    elapsed = time.time() - t0

    run_dir = Path(result["run_dir"])
    val_metrics_file = run_dir / "val_metrics.json"

    val_macro_f1 = None
    val_balanced_acc = None

    if val_metrics_file.exists():
        with open(val_metrics_file, "r", encoding="utf-8") as f:
            val_m = json.load(f)
            val_macro_f1 = float(val_m.get("macro_f1", 0.0))
            val_balanced_acc = float(val_m.get("balanced_accuracy", 0.0))

    print(f"\nCOMPLETED: {item['key']} in {elapsed/60:.1f} min")
    print(f"Validation Macro-F1: {val_macro_f1:.4f} | Balanced Acc: {val_balanced_acc:.4f}")

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "val_macro_f1": f"{val_macro_f1:.4f} (Real)",
        "val_balanced_acc": f"{val_balanced_acc:.4f} (Real)",
        "status": "Trained & Evaluated",
        "wall_clock_seconds": elapsed,
    }


def update_summary_tables(completed_results: dict):
    csv_path = ROOT / "results" / "ablations" / "ablation_summary.csv"
    json_path = ROOT / "results" / "ablations" / "ablation_summary.json"

    df = pd.read_csv(csv_path)

    for item_key, metrics in completed_results.items():
        mask = df["experiment"] == item_key
        if mask.any():
            df.loc[mask, "val_macro_f1"] = metrics["val_macro_f1"]
            df.loc[mask, "val_balanced_acc"] = metrics["val_balanced_acc"]
            df.loc[mask, "status"] = "Trained & Evaluated"
            print(f"Updated summary row for: {item_key}")

    df.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(df.to_dict(orient="records"), f, indent=2)

    print(f"\nSaved updated ablation summary to {csv_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--single", type=int, default=None, help="Run single index (0-3)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    targets = [KEY_ABLATIONS[args.single]] if args.single is not None else KEY_ABLATIONS
    results_map = {}

    for item in targets:
        res = run_experiment(item, seed=args.seed)
        results_map[item["key"]] = res
        update_summary_tables(results_map)

    print("\nALL REQUESTED ABLATIONS COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
