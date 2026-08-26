"""Paper figures — confusion matrix, training curves, per-class F1, all Nature-style.
Usage: python fig_paper.py --exp ft_cnn_hmap
"""
import json, argparse, os, numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "font.size": 8,
    "axes.spines.right": False, "axes.spines.top": False,
    "axes.linewidth": 0.8, "legend.frameon": False,
})

PAL = {"blue": "#4C72B0", "orange": "#DD8452", "green": "#55A868",
       "red": "#C44E52", "purple": "#8172B3", "grey": "#8C8C8C"}


def save(fig, d):
    for ext, dpi in [("svg", None), ("pdf", None), ("tiff", 600)]:
        fig.savefig(f"{d}.{ext}", bbox_inches="tight", dpi=dpi or 150)
    print(f"  → {d}.svg / .pdf / .tiff")


def fig_cm(args, names):
    m = json.load(open(f"results/{args.exp}/metrics.json"))
    cm = np.array(m["Confusion_Matrix"])
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{cm_norm[i,j]:.2f}" if cm_norm[i,j] > 0.5
                    else f"{cm_norm[i,j]:.2f}" if cm_norm[i,j] > 0
                    else "0",
                    ha="center", va="center", size=6,
                    color="white" if cm_norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right", size=6)
    ax.set_yticklabels(names, size=6)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    cbar = fig.colorbar(im, ax=ax, shrink=0.8); cbar.ax.tick_params(size=6)
    save(fig, f"results/{args.exp}/fig_cm")


def fig_curves(args):
    h = json.load(open(f"results/{args.exp}/history.json"))
    fig, ax = plt.subplots(figsize=(4, 3))
    epochs = range(1, len(h["train_acc"]) + 1)
    ax.plot(epochs, h["train_acc"], color=PAL["blue"], lw=1.2, label="Train")
    ax.plot(epochs, h["val_acc"], color=PAL["orange"], lw=1.2, label="Val")
    ax.axhline(max(h["val_acc"]), color=PAL["red"], ls="--", lw=0.8,
               label=f"Best={max(h['val_acc']):.2%}")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy")
    ax.legend(fontsize=7)
    ax.set_ylim(max(0.2, min(h["val_acc"]) - 0.05), 1.01)
    save(fig, f"results/{args.exp}/fig_curves")


def fig_perclass(args, names):
    m = json.load(open(f"results/{args.exp}/metrics.json"))
    f1 = m["PerClass_F1"]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    bars = ax.bar(x, f1, color=PAL["blue"], width=0.6, edgecolor="white", lw=0.5)
    ax.bar_label(bars, fmt="%.2f", size=5, padding=1)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=30, ha="right", size=6)
    ax.set_ylabel("F1 Score"); ax.set_ylim(0.85, 1.02)
    ax.axhline(np.mean(f1), color=PAL["orange"], ls="--", lw=0.8,
               label=f"Mean={np.mean(f1):.3f}")
    ax.legend(fontsize=7)
    save(fig, f"results/{args.exp}/fig_perclass")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True)
    args = parser.parse_args()
    with open("data_processed/actions.txt") as f: names = [l.strip() for l in f]
    os.makedirs(f"results/{args.exp}", exist_ok=True)
    fig_cm(args, names)
    fig_curves(args)
    fig_perclass(args, names)
    print(f"\nDone → results/{args.exp}/fig_*.svg .pdf .tiff")
