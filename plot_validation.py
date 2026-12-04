"""Render the README figure from the synthetic validation run."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from demo import run_validation


def main():
    _, figure_data = run_validation()
    fig, ax = plt.subplots(figsize=(5.7, 5.0), layout="constrained")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E3EAF0", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Synthetic connection tests", loc="left", weight="bold")
    observed, predicted = figure_data
    low = np.floor(min(observed.min(), predicted.min()) / 5) * 5
    high = np.ceil(max(observed.max(), predicted.max()) / 5) * 5
    ax.plot([low, high], [low, high], "--", color="#617080", label="Perfect agreement")
    ax.scatter(observed, predicted, s=24, color="#146D83", alpha=0.75,
               edgecolors="white", linewidths=0.35, label="Held-out specimens")
    ax.set(xlim=(low, high), ylim=(low, high), aspect="equal",
           xlabel="Synthetic load capacity (kN)", ylabel="Predicted load capacity (kN)")
    ax.legend(frameon=False, loc="upper left")
    fig.savefig("validation.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
