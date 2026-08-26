import torch
import torch.nn as nn

# Mock EMDLoss for non-Linux environments
# Uses Chamfer distance as fallback

class EMDLoss(nn.Module):
    """Earth Mover Distance Loss - Mock using Chamfer distance."""
    def __init__(self):
        super().__init__()

    def forward(self, pred, gt):
        B = pred.size(0)
        diff = pred.unsqueeze(2) - gt.unsqueeze(1)  # B,N,M,3
        dist = torch.sum(diff ** 2, dim=-1)  # B,N,M
        min_pred_to_gt = torch.min(dist, dim=2)[0]  # B,N
        min_gt_to_pred = torch.min(dist, dim=1)[0]  # B,M
        return min_pred_to_gt.sum(dim=1) + min_gt_to_pred.sum(dim=1)  # B

    def to(self, device):
        return self

    def cuda(self):
        return self
