"""Nature-quality Doppler point cloud visualization.
Usage: python vis_doppler_nature.py --exp ft_cnn_hmap --samples 3
Output: SVG + PDF + TIFF per sample
"""
import torch, argparse, yaml, json, os, numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from joint_network import EndToEndGestureModel
from train_real import RealGestureDataset
from torch.utils.data import DataLoader

# ── Nature rcParams ──
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 8,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
    "figure.dpi": 150,
})

# ── Color palette ──
PALETTE = {
    "in_xyz": "#4C72B0",    # steel blue for input
    "out_xyz": "#DD8452",   # warm orange for output
    "grid": "#E5E5E5",
}

DOPS = ["cm.wmv"]  # dummy, use manual method


def save_pub(fig, filename):
    fig.savefig(f"{filename}.svg", bbox_inches="tight")
    fig.savefig(f"{filename}.pdf", bbox_inches="tight")
    fig.savefig(f"{filename}.tiff", dpi=600, bbox_inches="tight")
    print(f"  → {filename}.svg .pdf .tiff")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True)
    parser.add_argument("--samples", type=int, default=3,
                        help="Samples per class")
    parser.add_argument("--output", default="results/vis_nature")
    args = parser.parse_args()

    with open("cfgs/setting.yaml") as f: cfg = yaml.safe_load(f)
    with open("data_processed/file_label_map_v2_5d.json") as f: flm = json.load(f)
    with open("data_processed/actions.txt") as f: names = [l.strip() for l in f]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen_pts = cfg["model"]["gen_points"]
    ds = RealGestureDataset(flm, "data_processed/doppler_stats.npz",
                            "data_processed/hmap_norm.npz",
                            target_points=gen_pts, split="val")
    loader = DataLoader(ds, batch_size=1, shuffle=True)

    model = EndToEndGestureModel(cfg)
    model.load_state_dict(torch.load(f"results/{args.exp}/best_model.pth",
                                     map_location=device, weights_only=True))
    model.to(device).eval()

    os.makedirs(args.output, exist_ok=True)

    per_class = {i: 0 for i in range(len(names))}
    with torch.no_grad():
        for data, hmap, label in loader:
            cid = label.item()
            if per_class[cid] >= args.samples:
                if all(v >= args.samples for v in per_class.values()):
                    break
                continue
            per_class[cid] += 1

            data, hmap = data.to(device), hmap.to(device)
            _, _, dense = model(data, device, hmap)

            pts_in = data[0].cpu().numpy()
            pts_out = dense[0].cpu().numpy()
            cls_name = names[cid].replace("_", " ")

            # ── Two-panel figure ──
            fig = plt.figure(figsize=(7.2, 3.6), constrained_layout=True)
            gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.15],
                                   wspace=0.05)

            ax1 = fig.add_subplot(gs[0], projection="3d")
            ax2 = fig.add_subplot(gs[1], projection="3d")

            for ax in (ax1, ax2):
                ax.xaxis.pane.fill = False
                ax.yaxis.pane.fill = False
                ax.zaxis.pane.fill = False
                ax.xaxis.pane.set_edgecolor(PALETTE["grid"])
                ax.yaxis.pane.set_edgecolor(PALETTE["grid"])
                ax.zaxis.pane.set_edgecolor(PALETTE["grid"])
                ax.grid(True, color=PALETTE["grid"], linewidth=0.3)
                ax.tick_params(labelsize=6, pad=2)

            dopp_in = pts_in[:, 3]
            dopp_out = pts_out[:, 3]

            ax1.scatter(pts_in[:, 0], pts_in[:, 1], pts_in[:, 2],
                        c=dopp_in, cmap="coolwarm", s=4,
                        vmin=-1, vmax=1, alpha=0.8, linewidths=0)
            ax2.scatter(pts_out[:, 0], pts_out[:, 1], pts_out[:, 2],
                        c=dopp_out, cmap="coolwarm", s=2,
                        vmin=-1, vmax=1, alpha=0.7, linewidths=0)

            ax1.set_title(f"Sparse input ({len(pts_in)} pts)\n{cls_name}", size=9,
                          pad=8)
            ax2.set_title(f"Dense output ({len(pts_out)} pts)", size=9,
                          pad=8)

            # Colorbar
            sm = plt.cm.ScalarMappable(cmap="coolwarm",
                                       norm=mpl.colors.Normalize(-1, 1))
            sm.set_array([])
            cbar = fig.colorbar(sm, ax=[ax1, ax2], shrink=0.55, pad=0.12,
                                aspect=18, label="Normalised Doppler velocity")
            cbar.ax.tick_params(labelsize=6)

            # Panel labels
            fig.text(0.01, 0.97, "a", fontweight="bold", size=10,
                     va="top", ha="left")
            fig.text(0.50, 0.97, "b", fontweight="bold", size=10,
                     va="top", ha="left")

            base = f"{args.output}/{cls_name}_{per_class[cid]}"
            save_pub(fig, base)
            plt.close(fig)

    print(f"\nDone. {sum(per_class.values())} figures saved to {args.output}/")


if __name__ == "__main__":
    main()
