"""Pure point cloud zoom-in: input vs reconstruction — 5D, no heatmap, no CNN."""
import torch, yaml, json, os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 8,
    "axes.spines.right": False, "axes.spines.top": False,
})

with open("cfgs/setting.yaml") as f: cfg = yaml.safe_load(f)
with open("data_processed/file_label_map_train.json") as f: items = list(json.load(f).items())
with open("data_processed/actions.txt") as f: names = [l.strip() for l in f]
np.random.seed(0); np.random.shuffle(items)

from joint_network import EndToEndGestureModel
device = "cuda" if torch.cuda.is_available() else "cpu"
gen_pts = cfg["model"]["gen_points"]
model = EndToEndGestureModel(cfg).to(device).eval()

os.makedirs("results/vis_pure", exist_ok=True)

# Doppler stats for normalization
ds = np.load("data_processed/doppler_stats.npz")
d_max, d_min = float(ds["max"]), float(ds["min"])

count = 0
for fpath, label in items[:4]:
    pts_raw = np.load(fpath).astype(np.float32)  # (N,5)
    n_orig = len(pts_raw)
    cls = names[label]; count += 1

    xyz, dopp, fi = pts_raw[:,:3], pts_raw[:,3], pts_raw[:,4:5]
    c = xyz.mean(0); xyz_c = xyz - c
    xyz_c = xyz_c / (np.sqrt((xyz_c**2).sum(1, keepdims=True)).max()+1e-8)
    ma = max(abs(d_max), abs(d_min))
    dopp_n = np.clip(dopp/(ma+1e-8), -1, 1)
    fi_n = fi/2.5-1
    v = np.concatenate([xyz_c, dopp_n[:,None], fi_n], axis=1)

    if n_orig < gen_pts:
        r = np.random.randint(0, n_orig, gen_pts-n_orig)
        p = v[r]; p[:,:3] += np.random.randn(len(r),3)*0.005
        v = np.concatenate([v, p])
    else:
        v = v[:gen_pts]
    data = torch.from_numpy(v).unsqueeze(0).to(device)

    with torch.no_grad():
        _, _, dense = model(data, device)
    pts_in = data[0].cpu().numpy()
    pts_out = dense[0].cpu().numpy()

    real_mask = np.zeros(gen_pts, dtype=bool); real_mask[:n_orig] = True
    n_real = real_mask.sum()
    center_real = pts_in[real_mask, :3].mean(0)
    r_zoom = np.sqrt(((pts_in[real_mask,:3]-center_real)**2).sum(1)).max()*1.5+0.05

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    ax = axes[0]; ax.set_facecolor("#F8F8F8")
    ax.scatter(pts_in[real_mask,0], pts_in[real_mask,1], c=pts_in[real_mask,3],
               cmap="coolwarm", s=8, alpha=0.9, linewidths=0, label=f"Real ({n_real})")
    ax.scatter(pts_in[~real_mask,0], pts_in[~real_mask,1], c="#CCC", s=2, alpha=0.15,
               linewidths=0, label=f"Pad ({gen_pts-n_real})")
    ax.set_xlim(center_real[0]-r_zoom, center_real[0]+r_zoom)
    ax.set_ylim(center_real[1]-r_zoom, center_real[1]+r_zoom)
    ax.set_title(f"Input: {cls}  [{n_real}+{gen_pts-n_real}]", fontsize=9)
    ax.set_aspect("equal"); ax.legend(fontsize=6)

    ax = axes[1]; ax.set_facecolor("#F8F8F8")
    ax.scatter(pts_out[:,0], pts_out[:,1], c=pts_out[:,3], cmap="coolwarm", s=1,
               alpha=0.6, linewidths=0)
    ax.set_xlim(center_real[0]-r_zoom, center_real[0]+r_zoom)
    ax.set_ylim(center_real[1]-r_zoom, center_real[1]+r_zoom)
    ax.set_title(f"Reconstruction: {len(pts_out)} pts", fontsize=9)
    ax.set_aspect("equal")

    ax = axes[2]; ax.set_facecolor("#F8F8F8")
    ax.scatter(pts_out[:,0], pts_out[:,1], c="#DD8452", s=1, alpha=0.4, linewidths=0,
               label="Reconstructed")
    ax.scatter(pts_in[real_mask,0], pts_in[real_mask,1], c="#4C72B0", s=15, alpha=0.9,
               linewidths=0, marker="o", label=f"Input real ({n_real})")
    ax.set_xlim(center_real[0]-r_zoom, center_real[0]+r_zoom)
    ax.set_ylim(center_real[1]-r_zoom, center_real[1]+r_zoom)
    ax.set_title("Overlay: input vs output", fontsize=9)
    ax.set_aspect("equal"); ax.legend(fontsize=6)

    base = f"results/vis_pure/{cls}_{count}"
    fig.tight_layout()
    for fmt, dpi in [("svg",None),("pdf",None),("png",200)]:
        fig.savefig(f"{base}.{fmt}", bbox_inches="tight", dpi=dpi or 150)
    plt.close()
    print(f"  {cls}_{count}: {n_real} real / {gen_pts} total")

print("\nDone -> results/vis_pure/")
