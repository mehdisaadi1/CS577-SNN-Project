"""Aggregate results/sweep/*/*.json (other models) into a table and figures.

Outputs:
    results/sweep_summary.md
    results/figures/sweep_depth.png       D before / after, accuracy vs depth
    results/figures/sweep_width.png       same vs width
    results/figures/sweep_variance_d32.png variance per layer, 32-layer model
"""

import glob
import json
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SWEEP_DIR = "results/sweep"
FIG_DIR = "results/figures"
COLORS = {"selu": "#257de0", "elu": "#f47230"}
LABELS = {"selu": "SELU", "elu": "ELU"}
DEPTHS = [4, 8, 16, 32]   # at width 128
WIDTHS = [64, 128, 512]   # at depth 8


def load():
    runs = {}
    for path in glob.glob(os.path.join(SWEEP_DIR, "*", "*.json")):
        with open(path) as f:
            r = json.load(f)
        key = (r["config"]["depth"], r["config"]["width"], r["activation"])
        runs.setdefault(key, []).append(r)
    return runs


def ms(values):
    return st.mean(values), (st.stdev(values) if len(values) > 1 else 0.0)


def parts(h):
    L = len(h["layer_mean"])
    return (sum(abs(m) for m in h["layer_mean"]) / L,
            sum(abs(v - 1) for v in h["layer_var"]) / L)


METRICS = {
    "D_init": lambda r: r["history"][0]["D"],
    "D_final": lambda r: r["history"][-1]["D"],
    "mean_part": lambda r: parts(r["history"][-1])[0],
    "var_part": lambda r: parts(r["history"][-1])[1],
    "acc": lambda r: 100 * r["history"][-1]["val_acc"],
    "var_last_init": lambda r: r["history"][0]["layer_var"][-1],
    "var_last_final": lambda r: r["history"][-1]["layer_var"][-1],
    "corr_init": lambda r: st.mean(r["diagnostics"]["init"]["corr_ratio"][1:]),
    "corr_final": lambda r: st.mean(r["diagnostics"]["final"]["corr_ratio"][1:]),
    "within_last": lambda r: r["diagnostics"]["final"]["var_within"][-1],
    "between_last": lambda r: r["diagnostics"]["final"]["var_between"][-1],
}


def agg(runs, d, w, act, metric):
    return ms([METRICS[metric](r) for r in runs[(d, w, act)]])


def table(runs):
    configs = sorted({(d, w) for d, w, _ in runs}, key=lambda c: (c[1] != 128, c))
    lines = [
        "# SELU vs ELU on other models",
        "",
        "Same protocol as the main ablation (SGD lr 0.01, batch 128, 20 epochs, "
        "seeds 0-2, identical initial weights and batches for SELU and ELU). "
        "Mean ± std over seeds. *Corr. ratio* = Var(actual) / Var(independent "
        "inputs), averaged over layers 2..L (layer 1 sees raw pixels).",
        "",
        "| Model | Act. | D init | D final | mean part | var. part | "
        "var. last layer (init → final) | corr. ratio (init → final) | "
        "val. acc. (%) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for d, w in configs:
        for act in ("selu", "elu"):
            if (d, w, act) not in runs:
                continue
            g = lambda m: agg(runs, d, w, act, m)
            f = lambda m, p=2: "{:.{p}f} ± {:.{p}f}".format(*g(m), p=p)
            lines.append(
                f"| {d} × {w} | {LABELS[act]} | {f('D_init')} | {f('D_final')} | "
                f"{g('mean_part')[0]:.2f} | {g('var_part')[0]:.2f} | "
                f"{g('var_last_init')[0]:.2f} → {g('var_last_final')[0]:.2f} | "
                f"{g('corr_init')[0]:.2f} → {g('corr_final')[0]:.2f} | "
                f"{f('acc', 1)} |")
    return "\n".join(lines) + "\n"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


def three_panels(runs, xs, key_of, xlabel, fname, title):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, metric, ylabel in (
        (axes[0], "D_init", "D before training"),
        (axes[1], "D_final", "D after 20 epochs"),
        (axes[2], "acc", "Validation accuracy (%)"),
    ):
        for act in ("selu", "elu"):
            pts = [agg(runs, *key_of(x), act, metric) for x in xs]
            ax.errorbar(xs, [m for m, _ in pts], yerr=[s for _, s in pts],
                        color=COLORS[act], linewidth=2, marker="o",
                        markersize=6, capsize=3, label=LABELS[act])
        ax.set_xscale("log", base=2)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(x) for x in xs])
        ax.minorticks_off()
        ax.set_xlabel(xlabel)
        ax.set_title(ylabel, fontsize=11)
        style(ax)
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylim(bottom=0)
    axes[0].legend(frameon=False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, fname), dpi=150)
    plt.close(fig)


def variance_d32(runs):
    d, w = 32, 128
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    layers = list(range(1, d + 1))
    for ax, idx, title in ((axes[0], 0, "Before training"),
                           (axes[1], -1, "After 20 epochs")):
        ax.axhline(1.0, color="#9c9c9c", linewidth=1, linestyle=":")
        for act in ("selu", "elu"):
            v = [st.mean(r["history"][idx]["layer_var"][l]
                         for r in runs[(d, w, act)]) for l in range(d)]
            ax.plot(layers, v, color=COLORS[act], linewidth=2,
                    label=LABELS[act])
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("Hidden layer")
        style(ax)
    axes[0].set_ylabel("Variance of activations")
    axes[0].set_ylim(bottom=0)
    axes[0].legend(frameon=False)
    fig.suptitle("32-layer model (width 128), mean of 3 seeds; "
                 "dotted line = target variance 1", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "sweep_variance_d32.png"), dpi=150)
    plt.close(fig)


def main():
    runs = load()
    os.makedirs(FIG_DIR, exist_ok=True)
    text = table(runs)
    with open("results/sweep_summary.md", "w") as f:
        f.write(text)
    print(text)
    three_panels(runs, DEPTHS, lambda d: (d, 128), "Depth (hidden layers)",
                 "sweep_depth.png", "Effect of depth (width 128)")
    three_panels(runs, WIDTHS, lambda w: (8, w), "Width (neurons per layer)",
                 "sweep_width.png", "Effect of width (depth 8)")
    variance_d32(runs)
    print(f"Figures written to {FIG_DIR}/")


if __name__ == "__main__":
    main()
