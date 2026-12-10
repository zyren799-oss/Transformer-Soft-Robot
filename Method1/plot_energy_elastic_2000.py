"""Plot the recorded ten-disk errors for an Energy Elastic run."""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, StrMethodFormatter
import numpy as np

from energy_elastic_2000 import MODELS, ROOT


def main(pairs):
    checkpoints = ROOT / f"output/benchmark_{pairs}/energy_elastic_pcs/checkpoints"
    output = ROOT / f"results/method1_energy_elastic_{pairs}_curves"
    fig, (train, val) = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.21, top=0.79, wspace=0.14)
    fig.suptitle("Energy Elastic | Method1 learning curves", fontsize=17, fontweight="bold", y=0.97)
    fig.text(0.5, 0.89, f"{pairs:,} pairs: {pairs * 8 // 10:,} train / "
             f"{pairs // 10} validation / {pairs // 10} test",
             ha="center", color="#475569")
    colors = ("#0072B2", "#00815F", "#C44E00")
    for (folder, (label, model)), color, style in zip(MODELS.items(), colors, ("-", "--", "-.")):
        report = json.loads((checkpoints / folder / "report.json").read_text(encoding="utf-8"))
        history = report["models"][model]
        epochs = np.arange(1, report["epochs"] + 1)
        training, validation = (np.asarray(history[key]) for key in ("train_mm", "validation_mm"))
        for ax, values in ((train, training), (val, validation)):
            if values.shape != epochs.shape or not np.all(np.isfinite(values) & (values > 0)):
                raise ValueError(f"Invalid error history for {label}")
            ax.plot(epochs, values, color=color, linestyle=style, linewidth=1.85, label=label)
        best = history["best_epoch"]
        if best != int(np.argmin(validation)) + 1:
            raise ValueError(f"Invalid best epoch for {label}")
        val.scatter(best, validation[best - 1], color=color, edgecolors="white", s=65, zorder=4)

    for ax, title in ((train, "Training set"), (val, "Validation set")):
        ax.set(title=title, xlabel="Epoch", xlim=(0, 81), ylim=(2.6, 155), yscale="log")
        ax.set_xticks([1, 20, 40, 60, 80])
        ax.yaxis.set_major_locator(FixedLocator([3, 5, 10, 20, 50, 100]))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.grid(axis="y", color="#dbe2ea", linewidth=0.8)
        ax.tick_params(axis="y", which="minor", left=False)
        ax.spines[["top", "right"]].set_visible(False)
    train.set_ylabel("Mean ten-disk position error (mm, log scale)")
    train.legend(loc="upper right", frameon=False)
    fig.text(0.5, 0.05, "Dots mark the lowest validation error for each model. Curves are unsmoothed.",
             ha="center", color="#475569", fontsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    for extension in (".png", ".svg"):
        fig.savefig(output.with_suffix(extension), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, choices=(1000, 2000), default=2000)
    main(parser.parse_args().pairs)
