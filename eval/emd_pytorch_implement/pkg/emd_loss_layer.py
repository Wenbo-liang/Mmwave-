import torch
import torch.nn as nn

class EMDLoss(nn.Module):
    """Earth Mover Distance Loss - Mock using Chamfer distance for Windows."""
    def __init__(self):
        super().__init__()

    def forward(self, pred, gt):
        B = pred.size(0)
        diff = pred.unsqueeze(2) - gt.unsqueeze(1)
        dist = torch.sum(diff ** 2, dim=-1)
        min_pred_to_gt = torch.min(dist, dim=2)[0]
        min_gt_to_pred = torch.min(dist, dim=1)[0]
        return min_pred_to_gt.sum(dim=1) + min_gt_to_pred.sum(dim=1)

    def to(self, device):
        return self

    def cuda(self):
        return self
