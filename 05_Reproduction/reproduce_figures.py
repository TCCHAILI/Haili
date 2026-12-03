"""Regenerate paper figures from archived experiment tables."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "03_Figures/Reproduced"
OUT.mkdir(parents=True, exist_ok=True)


def find(name: str) -> Path:
    matches = list((ROOT / "02_Experiments").rglob(name))
    if not matches:
        raise FileNotFoundError(name)
    return matches[0]


def main() -> None:
    t1 = pd.read_csv(find("T1_probability_baselines.csv"))
    v = t1[t1.split.eq("validation")].sort_values("formal_table1_auroc", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(v.method, v.formal_table1_auroc)
    ax.set_ylabel("VALIDATION AUROC")
    ax.tick_params(axis="x", rotation=60, labelsize=7)
    fig.tight_layout(); fig.savefig(OUT / "baseline_comparison.png", dpi=120); plt.close(fig)

    g = pd.read_csv(find("T2_group_ablation.csv"))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(g.config, g.auroc_delta_vs_full)
    ax.set_ylabel("AUROC delta vs Full")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout(); fig.savefig(OUT / "ablation.png", dpi=120); plt.close(fig)

    t5 = pd.read_csv(find("T5_existing_split_comparison.csv"))
    fig, ax = plt.subplots(figsize=(8, 4))
    for ver, z in t5[t5.score_version.eq("isotonic")].groupby("score_version"):
        ax.plot(z["split"], z["auroc"], "o-", label=ver)
    ax.set_ylabel("AUROC (formal probability version)")
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "ood_comparison.png", dpi=120); plt.close(fig)
    print(f"figures written to {OUT}")


if __name__ == "__main__":
    main()
