"""Radar data preprocessing: DBSCAN denoising + 6-frame temporal fusion.
Input:  raw CSV files with columns [frame, point number, x, y, z, intensity]
Output: .npy files with 4D point clouds [X, Y, Z, Intensity] per window
"""
import os, json, argparse, numpy as np, pandas as pd
from tqdm import tqdm
from sklearn.cluster import DBSCAN


def process_file(fpath, window_size=6, stride=6, eps=0.8, min_samples=2,
                 min_points=10):
    """Process one CSV/XLSX file into 6-frame 4D windows with DBSCAN denoising."""
    fname = os.path.basename(fpath)

    try:
        df = pd.read_csv(fpath) if fpath.endswith('.csv') else pd.read_excel(fpath)
    except Exception:
        return []

    df.columns = [c.lower().strip() for c in df.columns]

    # Column detection
    f_col = next((c for c in df.columns if 'frame' in c), None)
    x_col = next((c for c in df.columns if c == 'x'), None)
    y_col = next((c for c in df.columns if c == 'y'), None)
    z_col = next((c for c in df.columns if c == 'z'), None)
    i_col = next((c for c in df.columns
                  if 'intensity' in c or 'doppler' in c or 'v' in c), None)

    if f_col is None or z_col is None or i_col is None:
        print(f"  SKIP {fname}: missing frame/Z/intensity column")
        return []

    unique_frames = sorted(df[f_col].unique())
    windows = []

    for i in range(0, len(unique_frames) - window_size + 1, stride):
        wf = unique_frames[i:i + window_size]
        subset = df[df[f_col].isin(wf)]

        # Fuse all 6 frames into one point cloud
        pts_raw = np.zeros((len(subset), 4), dtype=np.float32)
        pts_raw[:, 0] = subset[x_col].values
        pts_raw[:, 1] = subset[y_col].values
        pts_raw[:, 2] = subset[z_col].values
        pts_raw[:, 3] = subset[i_col].values

        if len(pts_raw) < min_points:
            continue

        # DBSCAN denoising on XYZ coordinates
        clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(pts_raw[:, :3])
        labels = clustering.labels_
        core_mask = labels != -1  # keep only core + border points

        if core_mask.sum() < min_points // 2:
            continue

        pts_clean = pts_raw[core_mask]
        windows.append((pts_clean, i))

    return windows


def main():
    parser = argparse.ArgumentParser(
        description="Radar CSV to 4D .npy windows with DBSCAN denoising")
    parser.add_argument("--input", required=True,
                        help="Directory containing action subfolders with CSV/XLSX files")
    parser.add_argument("--output", default="data_processed/windowed_6frames",
                        help="Output directory for .npy files")
    parser.add_argument("--window", type=int, default=6, help="Frames per window")
    parser.add_argument("--stride", type=int, default=6, help="Window stride")
    parser.add_argument("--eps", type=float, default=0.8, help="DBSCAN eps (meters)")
    parser.add_argument("--min_samples", type=int, default=2, help="DBSCAN min_samples")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # Enumerate action folders
    actions = sorted([d for d in os.listdir(args.input)
                      if os.path.isdir(os.path.join(args.input, d))])
    print(f"Actions found ({len(actions)}): {actions}")

    with open("data_processed/actions.txt", "w") as f:
        for a in actions:
            f.write(a + "\n")

    file_label_map = {}
    all_intensity = []
    total_samples = 0

    for aidx, act in enumerate(actions):
        act_dir = os.path.join(args.input, act)
        files = [f for f in os.listdir(act_dir) if f.endswith(('.xlsx', '.csv'))]
        print(f"\n[{act}] {len(files)} files")

        for fname in tqdm(files, desc=f"  {act}"):
            fpath = os.path.join(act_dir, fname)
            windows = process_file(
                fpath,
                window_size=args.window,
                stride=args.stride,
                eps=args.eps,
                min_samples=args.min_samples,
            )

            base = fname.rsplit(".", 1)[0]
            for pts_clean, win_idx in windows:
                all_intensity.append(pts_clean[:, 3])

                save_name = f"{act}_{base}_win{win_idx:04d}.npy"
                save_path = os.path.join(args.output, save_name)
                np.save(save_path, pts_clean)
                file_label_map[save_path] = aidx
                total_samples += 1

    # Save metadata
    with open("data_processed/file_label_map_v2.json", "w") as f:
        json.dump(file_label_map, f)

    if all_intensity:
        all_intensity = np.concatenate(all_intensity)
        i_mean, i_std = float(all_intensity.mean()), float(all_intensity.std())
    else:
        i_mean, i_std = 0.0, 1.0

    np.savez("data_processed/intensity_stats.npz", mean=i_mean, std=i_std)
    print(f"\nDone: {total_samples} samples, "
          f"intensity mean={i_mean:.4f} std={i_std:.4f}")


if __name__ == "__main__":
    main()
