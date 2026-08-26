"""Fixed preprocessing — correct physics for mmDoppler radar data.
- Doppler = normalized dopplerIdx (bin 0-255 -> [-1,1], 128=zero)
- Spatial = (X, Y) 2D only (TI radar has no elevation Z)
- NO Gaussian noise in padding — replicate raw points only
- Points sorted by FrameIdx to preserve temporal order
- Output: (N,4) = [X, Y, Doppler_norm, FrameIdx_norm]
"""
import os, json, argparse, numpy as np, pandas as pd
from tqdm import tqdm


def window_from_rows(rows, window=15, stride=5, min_frames=2):
    samples, all_dopp, total = [], [], 0
    N = len(rows)
    for i in tqdm(range(0, N - window + 1, stride),
                  desc=f"  win{window} s{stride}", leave=False):
        wr = rows[i:i + window]
        valid = []
        for fi, r in enumerate(wr):
            m = np.array(r["doppz"], dtype=np.int64)
            if m.shape == (16, 256):
                valid.append((fi, r))
        if len(valid) < min_frames:
            continue
        pts_list = []
        for fi, row in valid:
            x = np.array(row["x_coord"], dtype=np.float32)
            y = np.array(row["y_coord"], dtype=np.float32)
            d_idx = np.clip(np.array(row["dopplerIdx"], dtype=np.int64), 0, 255)
            n = min(len(x), len(y), len(d_idx))
            if n < 2:
                continue
            # Doppler = normalized bin index. Bin 128 = zero velocity.
            doppler = (d_idx[:n].astype(np.float32) - 128.0) / 128.0
            frame_idx = np.full(n, fi, dtype=np.float32)
            # (N,4): [X, Y, Doppler_norm, FrameIdx]
            pts = np.stack([x[:n], y[:n], doppler, frame_idx], axis=1)
            pts_list.append(pts)
            all_dopp.append(doppler)
        if len(pts_list) < min_frames:
            continue
        merged = np.concatenate(pts_list, axis=0)
        # Sort by FrameIdx to preserve temporal trajectory
        merged = merged[np.argsort(merged[:, 3])]
        try:
            act = str(int(wr[window // 2]["activity"]))
        except (ValueError, TypeError, KeyError):
            continue
        samples.append((merged, act))
        total += 1
    return samples, np.concatenate(all_dopp) if all_dopp else np.zeros(0), total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=os.path.expanduser("~/wengbo"))
    parser.add_argument("--output", default="data_processed/radar_2d")
    parser.add_argument("--window", type=int, default=15)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--split_ratio", type=float, default=0.8)
    args = parser.parse_args()

    os.makedirs(f"{args.output}/train", exist_ok=True)
    os.makedirs(f"{args.output}/val", exist_ok=True)
    os.makedirs("data_processed", exist_ok=True)

    pkl_files = [f for f in os.listdir(args.input) if f.endswith(".pkl")]
    if not pkl_files:
        print(f"ERROR: no .pkl in {args.input}"); return
    print(f"Found {len(pkl_files)} pkl: {pkl_files}")

    from collections import defaultdict
    all_doppler = []
    all_samples, action_names = [], set()

    for pkl_name in sorted(pkl_files):
        fpath = os.path.join(args.input, pkl_name)
        print(f"\nProcessing {pkl_name} ({os.path.getsize(fpath)/1e6:.1f} MB)")
        df = pd.read_pickle(fpath)
        critical = ["x_coord", "y_coord", "dopplerIdx"]
        df = df.dropna(subset=[c for c in critical if c in df.columns])
        all_rows = [df.iloc[i] for i in range(len(df))]

        samples, dopp_data, _ = window_from_rows(all_rows, window=args.window, stride=args.stride)
        all_doppler.append(dopp_data)
        for merged, act in samples:
            action_names.add(act)
            all_samples.append((merged, act))

    # Stratified temporal split: per-class first 80% -> train
    class_groups = defaultdict(list)
    for m, a in all_samples:
        class_groups[a].append((m, a))
    train_samples, val_samples = [], []
    for act in sorted(class_groups.keys()):
        items = class_groups[act]
        split_idx = int(len(items) * args.split_ratio)
        train_samples.extend(items[:split_idx])
        val_samples.extend(items[split_idx:])

    for tag, slist, d in [("train", train_samples, {}),
                           ("val", val_samples, {})]:
        for i, (merged, act) in enumerate(tqdm(slist, desc=f"Writing {tag}")):
            fn = f"sample_{i:06d}_act{act}"
            np.save(os.path.join(args.output, tag, f"{fn}.npy"), merged)
            d[os.path.join(args.output, tag, f"{fn}.npy")] = act
        with open(f"data_processed/file_label_map_{tag}.json", "w") as f:
            sorted_acts = sorted(action_names, key=int)
            act_to_idx = {n: i for i, n in enumerate(sorted_acts)}
            json.dump({k: act_to_idx[v] for k, v in d.items()}, f)

    total = len(train_samples) + len(val_samples)
    with open("data_processed/actions.txt", "w") as f:
        for a in sorted(action_names, key=int): f.write(a + "\n")

    all_d = np.concatenate(all_doppler)
    np.savez("data_processed/doppler_stats.npz", max=float(all_d.max()), min=float(all_d.min()))
    print(f"\nTrain:{len(train_samples)} Val:{len(val_samples)} Total:{total}")
    print(f"Doppler (bin-normalized): [{all_d.min():.3f}, {all_d.max():.3f}]")
    print(f"Format: [X, Y, Doppler_bin_norm, FrameIdx]  — 2D+Doppler point cloud")


if __name__ == "__main__":
    main()
