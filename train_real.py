"""Fixed training — clean 2D radar points (X,Y,Doppler,FrameIdx).
- NO Gaussian noise padding (raw replicate only)
- FrameIdx normalized to [-1,1]
- SA1 in_channel=4: X(0),Y(1),Doppler(2),FrameIdx(3)
- Points pre-sorted by FrameIdx in preprocessing
- Unit sphere normalization removed (preserve physical amplitude)
"""
import torch, torch.nn as nn, argparse, yaml, json, os, numpy as np
from tqdm import tqdm
from joint_network import EndToEndGestureModel
from torch.utils.data import Dataset, DataLoader


class RadarDataset(Dataset):
    def __init__(self, file_label_map, doppler_stats, target_points=1024):
        self.items = list(file_label_map.items())
        self.target_points = target_points
        ds = np.load(doppler_stats)
        self.d_max, self.d_min = float(ds["max"]), float(ds["min"])

    def __len__(self): return len(self.items)

    def __getitem__(self, idx):
        fpath, label = self.items[idx]
        pts = np.load(fpath).astype(np.float32)  # (N,4): [X,Y,Doppler,FrameIdx]

        x, y, doppler, fi = pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3]

        # Center X,Y (subtract centroid, preserve scale)
        cx, cy = x.mean(), y.mean()
        x, y = x - cx, y - cy

        # Doppler already normalized to [-1,1] in preprocessing
        # (bin 0-255 -> (idx-128)/128)

        # FrameIdx: window index 0..14 -> [-1, 1]
        fi = (fi / 7.0) - 1.0

        v = np.stack([x, y, doppler, fi], axis=1)  # (N,4)

        # Pad to fixed size — replicate WITHOUT Gaussian noise
        curr = len(v)
        if curr < self.target_points:
            n_pad = self.target_points - curr
            rep_idx = np.random.randint(0, curr, n_pad)
            p = v[rep_idx]  # raw replicate only
            v = np.concatenate([v, p], axis=0)
        else:
            v = v[np.random.choice(curr, self.target_points, replace=False)]

        # Re-sort by FrameIdx after padding to preserve temporal order
        v = v[np.argsort(v[:, 3])]
        return torch.from_numpy(v), torch.tensor(label, dtype=torch.long)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True)
    parser.add_argument("--phase", type=int, default=2, choices=[1, 2])
    parser.add_argument("--weight", type=float, default=2.0)
    parser.add_argument("--use_mask", type=int, default=1)
    parser.add_argument("--pretrained", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    if args.phase == 2 and args.pretrained is None:
        print("ERROR: --phase 2 needs --pretrained"); return

    with open("data_processed/file_label_map_train.json") as f: tm = json.load(f)
    with open("data_processed/file_label_map_val.json") as f: vm = json.load(f)
    with open("cfgs/setting.yaml") as f: cfg = yaml.safe_load(f)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Phase {args.phase} | {dev} | T:{len(tm)} V:{len(vm)}")

    gp = cfg["model"]["gen_points"]
    tds = RadarDataset(tm, "data_processed/doppler_stats.npz", target_points=gp)
    vds = RadarDataset(vm, "data_processed/doppler_stats.npz", target_points=gp)
    tl = DataLoader(tds, args.batch, True, num_workers=args.workers, pin_memory=True, drop_last=True)
    vl = DataLoader(vds, args.batch, False, num_workers=args.workers, pin_memory=True)

    model = EndToEndGestureModel(cfg, pretrained_path=args.pretrained).to(dev)
    os.makedirs(f"results/{args.exp}", exist_ok=True)
    um = bool(args.use_mask)

    if args.phase == 1:
        print("\n=== STAGE 1 ===")
        for p in model.classifier.parameters(): p.requires_grad = False
        opt = torch.optim.Adam(model.upsampler.parameters(), lr=1e-4, weight_decay=1e-5)
        bl, pa = float("inf"), 0
        for ep in range(args.epochs):
            model.train(); tl_ = 0
            for data, _ in tqdm(tl, desc=f"S1 E{ep+1:03d}", leave=False):
                data = data.to(dev); opt.zero_grad()
                _, rl, _ = model(data, dev); loss = rl.mean()
                loss.backward(); opt.step(); tl_ += loss.item()
            avg = tl_ / len(tl)
            print(f"S1 E{ep+1:03d}: Loss={avg:.6f}")
            if avg < bl: bl = avg; pa = 0; torch.save(model.state_dict(), f"results/{args.exp}/best_model.pth")
            else: pa += 1
            if pa >= 30: print(f"Early stop E{ep+1}"); break
        print(f"Best={bl:.6f}"); return

    print("\n=== STAGE 2 ===")
    opt = torch.optim.Adam([
        {"params": model.upsampler.parameters(),  "lr": 1e-6},
        {"params": model.classifier.parameters(), "lr": 3e-4},
    ], weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    crit = nn.CrossEntropyLoss()
    best_acc, pa = 0.0, 0

    for ep in range(args.epochs):
        model.train(); co, to = 0, 0
        for data, labels in tqdm(tl, desc=f"S2 E{ep+1:03d}", leave=False):
            data, labels = data.to(dev), labels.to(dev); opt.zero_grad()
            logits, rl, _ = model(data, dev)
            loss = crit(logits, labels) + 0.02 * rl.mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); co += logits.argmax(1).eq(labels).sum().item(); to += labels.size(0)
        ta = co / to
        model.eval(); co, to = 0, 0
        with torch.no_grad():
            for data, labels in vl:
                data, labels = data.to(dev), labels.to(dev)
                logits, _, _ = model(data, dev)
                co += logits.argmax(1).eq(labels).sum().item(); to += labels.size(0)
        va = co / to
        print(f"S2 E{ep+1:03d}: T={ta:.4f} V={va:.4f}"); sch.step()
        if va > best_acc: best_acc = va; pa = 0; torch.save(model.state_dict(), f"results/{args.exp}/best_model.pth")
        else: pa += 1
        if pa >= 10: print(f"Early stop E{ep+1}"); break

    print(f"Done. Best Val Acc: {best_acc:.4f}")


if __name__ == "__main__":
    main()
