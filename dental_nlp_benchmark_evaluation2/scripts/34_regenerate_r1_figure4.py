"""Regenerate historical R1 Figure 4 using manuscript Table 5."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

OUT = Path("figures_r2")
OUT.mkdir(parents=True, exist_ok=True)

# Historical R1 test macro-F1 values from Table 5.
# Preserve full numerical precision.
results = {
    "Diagnosis prediction": {
        "original": [0.91763, 0.99893, 1.00000],
        "prompt_disjoint": [0.88940, 0.95741, 0.95918],
    },
    "Internal procedure-code prediction": {
        "original": [0.95842, 1.00000, 1.00000],
        "prompt_disjoint": [0.86784, 0.90323, 0.90323],
    },
}

models = [
    "Rule-based",
    "TF-IDF",
    "Bio_ClinicalBERT",
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

x = np.arange(len(models))
width = 0.34

fig, axes = plt.subplots(
    2, 1,
    figsize=(4.5, 5.8),
    sharey=True,
)

colors = ["#1F77B4", "#FF7F0E"]

for ax, (task, values) in zip(axes, results.items()):

    original = ax.bar(
        x - width / 2,
        values["original"],
        width,
        label="Original record-level",
        color=colors[0],
        edgecolor="black",
        linewidth=0.4,
    )

    disjoint = ax.bar(
        x + width / 2,
        values["prompt_disjoint"],
        width,
        label="Source-prompt-ID-disjoint",
        color=colors[1],
        edgecolor="black",
        linewidth=0.4,
        hatch="//",
    )

    ax.bar_label(
        original,
        fmt="%.3f",
        padding=3,
        fontsize=8,
    )

    ax.bar_label(
        disjoint,
        fmt="%.3f",
        padding=3,
        fontsize=8,
    )

    ax.set_title(task, fontweight="bold")
    ax.set_ylabel("Test macro-F1")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 1.15)
    ax.set_yticks(np.arange(0, 1.01, 0.2))

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.25,
    )

    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.99),
    frameon=False,
    ncol=1,
)

fig.tight_layout(rect=(0, 0, 1, 0.89))

name = "fig_r1_04_baseline_comparison"

for extension in ["png", "pdf", "svg"]:
    path = OUT / f"{name}.{extension}"

    fig.savefig(
        path,
        dpi=600,
        bbox_inches="tight",
        facecolor="white",
    )

    print("Generated:", path)

plt.close(fig)

print("\nFIGURE 4 GENERATION: PASSED")
print("Models: 3")
print("Tasks: 2")
print("Partition strategies: 2")
print("Historical metric values: 12")
print("Additional training: None")
print("Additional inference: None")
