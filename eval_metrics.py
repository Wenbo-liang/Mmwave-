"""Comprehensive evaluation — 14 metrics (classification + point cloud + radar).
Usage: python eval_metrics.py --exp ft_cnn_hmap
Output: results/{exp}/metrics.json
"""
import torch, argparse, yaml, json, os, numpy as np
from tqdm import tqdm
from sklearn.metrics import (classification_report, confusion_matrix,
                              f1_score, precision_recall_fscore_support)
from scipy.optimize import linear_sum_assignment
from joint_network import EndToEndGestureModel
from train_real import RealGestureDataset
from torch.utils.data import DataLoader


# ═══ Point Cloud Metrics ═══
def chamfer_l2(pred, gt):
    d = torch.cdist(pred[:, :3], gt[:, :3])
    return float(d.min(dim=1)[0].mean() + d.min(dim=0)[0].mean()) / 2.0

def hausdorff(pred, gt):
    d = torch.cdist(pred[:, :3], gt[:, :3])
    return float(max(d.min(dim=1)[0].max(), d.min(dim=0)[0].max()))

def approx_emd(pred, gt, n_sample=256):
    ip = torch.randperm(len(pred))[:min(n_sample, len(pred))]
    ig = torch.randperm(len(gt))[:min(n_sample, len(gt))]
    d = torch.cdist(pred[ip, :3], gt[ig, :3]).cpu().numpy()
    ri, ci = linear_sum_assignment(d)
    return float(d[ri, ci].mean())

def f_score_at(pred, gt, thresh=0.01):
    d = torch.cdist(pred[:, :3], gt[:, :3])
    p = float((d.min(dim=1)[0] < thresh).float().mean())
    r = float((d.min(dim=0)[0] < thresh).float().mean())
    return 2 * p * r / (p + r + 1e-8) if p + r > 0 else 0.0

# ═══ Radar-Specific Metrics ═══
def spatial_vce(dense, k=8):
    xyz, dopp = dense[:, :3], dense[:, 3]
    d = torch.cdist(xyz, xyz)
    _, ni = torch.topk(d, min(k + 1, len(xyz)), dim=1, largest=False)
    nb = dopp[ni[:, 1:]]
    return float(((nb - dopp.unsqueeze(1)) ** 2).mean())

def temporal_vce(dense):
    fi = dense[:, 10]
    uf = torch.unique(fi).long()
    if len(uf) < 2:
        return 0.0
    loss, cnt = 0.0, 0
    for i in range(len(uf) - 1):
        p0 = dense[fi == uf[i]]
        p1 = dense[fi == uf[i + 1]]
        if len(p0) == 0 or len(p1) == 0:
            continue
        idx = torch.cdist(p1[:, :3], p0[:, :3]).argmin(dim=1)
        loss += float(torch.abs(p1[:, 3] - p0[idx, 3]).mean())
        cnt += 1
    return loss / cnt if cnt > 0 else 0.0

def doppler_mean_error(inp, out):
    return float(torch.abs(inp[:, 3].mean() - out[:, 3].mean()))

def doppler_std_error(inp, out):
    return float(torch.abs(inp[:, 3].std() - out[:, 3].std()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    with open("cfgs/setting.yaml") as f: cfg = yaml.safe_load(f)
    with open("data_processed/file_label_map_v2_5d.json") as f: flm = json.load(f)
    with open("data_processed/actions.txt") as f: names = [l.strip() for l in f]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen_pts = cfg["model"]["gen_points"]
    ds = RealGestureDataset(flm, "data_processed/doppler_stats.npz",
                            "data_processed/hmap_norm.npz",
                            target_points=gen_pts, split="val")
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False,
                        num_workers=4, pin_memory=True)
    print(f"Val samples: {len(ds)} | Loading model...")

    model = EndToEndGestureModel(cfg)
    model.load_state_dict(torch.load(f"results/{args.exp}/best_model.pth",
                                     map_location=device))
    model.to(device).eval()

    all_preds, all_labels = [], []
    pc = {"CD": [], "HD": [], "EMD": [], "F1_01": [], "F1_02": [], "F1_05": []}
    rd = {"VCE_s": [], "VCE_t": [], "DME": [], "DSE": []}

    with torch.no_grad():
        for data, hmap, labels in tqdm(loader, desc="Evaluating"):
            data, hmap, labels = data.to(device), hmap.to(device), labels.to(device)
            logits, _, dense = model(data, device, hmap)
            preds = logits.argmax(1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

            for b in range(len(labels)):
                inp, out = data[b].cpu(), dense[b].cpu()
                pc["CD"].append(chamfer_l2(inp, out))
                pc["HD"].append(hausdorff(inp, out))
                pc["EMD"].append(approx_emd(inp, out))
                pc["F1_01"].append(f_score_at(inp, out, 0.01))
                pc["F1_02"].append(f_score_at(inp, out, 0.02))
                pc["F1_05"].append(f_score_at(inp, out, 0.05))
                rd["VCE_s"].append(spatial_vce(out))
                rd["VCE_t"].append(temporal_vce(out))
                rd["DME"].append(doppler_mean_error(inp, out))
                rd["DSE"].append(doppler_std_error(inp, out))

    # Classification
    acc = np.mean(np.array(all_preds) == np.array(all_labels))
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted")
    per_class = precision_recall_fscore_support(all_labels, all_preds, average=None)
    cm = confusion_matrix(all_labels, all_preds)

    results = {
        # ── Classification ──
        "Accuracy": round(acc, 4),
        "Macro_F1": round(macro_f1, 4),
        "Weighted_F1": round(weighted_f1, 4),
        "PerClass_Precision": [round(x, 4) for x in per_class[0].tolist()],
        "PerClass_Recall": [round(x, 4) for x in per_class[1].tolist()],
        "PerClass_F1": [round(x, 4) for x in per_class[2].tolist()],
        "Confusion_Matrix": cm.tolist(),
        # ── Point Cloud Reconstruction ──
        "Chamfer_L2": round(np.mean(pc["CD"]), 6),
        "Hausdorff": round(np.mean(pc["HD"]), 6),
        "EMD_approx": round(np.mean(pc["EMD"]), 6),
        "F1_at_0.01": round(np.mean(pc["F1_01"]), 4),
        "F1_at_0.02": round(np.mean(pc["F1_02"]), 4),
        "F1_at_0.05": round(np.mean(pc["F1_05"]), 4),
        # ── Radar Physical ──
        "VCE_spatial": round(np.mean(rd["VCE_s"]), 6),
        "VCE_temporal": round(np.mean(rd["VCE_t"]), 6),
        "Doppler_Mean_Error": round(np.mean(rd["DME"]), 6),
        "Doppler_Std_Error": round(np.mean(rd["DSE"]), 6),
    }

    out_path = f"results/{args.exp}/metrics.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  Evaluation: {args.exp}")
    print(f"{'='*60}")
    print(f"  Accuracy:         {results['Accuracy']:.2%}")
    print(f"  Macro F1:         {results['Macro_F1']:.4f}")
    print(f"  Weighted F1:      {results['Weighted_F1']:.4f}")
    print(f"{'─'*40}")
    print(f"  Chamfer L2:       {results['Chamfer_L2']:.6f}")
    print(f"  Hausdorff:        {results['Hausdorff']:.6f}")
    print(f"  EMD_approx:       {results['EMD_approx']:.6f}")
    print(f"  F1@0.01/0.02/0.05:{results['F1_at_0.01']:.3f} / {results['F1_at_0.02']:.3f} / {results['F1_at_0.05']:.3f}")
    print(f"{'─'*40}")
    print(f"  VCE_spatial:      {results['VCE_spatial']:.6f}")
    print(f"  VCE_temporal:     {results['VCE_temporal']:.6f}")
    print(f"  Doppler_Mean_Err: {results['Doppler_Mean_Error']:.6f}")
    print(f"  Doppler_Std_Err:  {results['Doppler_Std_Error']:.6f}")
    print(f"{'─'*40}")
    print(f"  Per-class F1:     {dict(zip(names, results['PerClass_F1']))}")
    print(f"\n  Saved to: {out_path}")


if __name__ == "__main__":
    main()
