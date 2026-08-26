"""Fixed joint network — 2D point cloud (+ dummy Z for upsampler).
Input: (N,4) = [X, Y, Doppler_norm, FrameIdx_norm]
Upsampler: pads dummy Z=0 -> 4D engine
Classifier: PointNet++ with 2D spatial + Doppler + FrameIdx
"""
import torch, torch.nn as nn, torch.nn.functional as F, os
from model4spu_imr import Network_Model


class RadarSPU_IMR_Joint(Network_Model):
    def forward_joint(self, data_input, device, doppler_weight=2.0,
                      use_doppler_mask=False):
        B, N, C = data_input.shape
        # Pad dummy Z=0 for 4D upsampler engine: [X,Y,0,Doppler]
        z_dummy = torch.zeros(B, N, 1, device=data_input.device)
        sparse_4d = torch.cat([data_input[:, :, :2], z_dummy,
                                data_input[:, :, 2:3]], dim=-1)
        dense_4d, recon_loss = self.forward_dense(sparse_4d, device,
                                                    doppler_weight, use_doppler_mask)
        # Strip Z_dummy: [X_recon, Y_recon, Doppler_recon]
        dense_clean = torch.cat([dense_4d[:, :, :2], dense_4d[:, :, 3:4]], dim=-1)

        if C >= 4:
            with torch.no_grad():
                pts_4d = torch.cat([data_input[:, :, :2], z_dummy,
                                    data_input[:, :, 2:4]], dim=-1)
                dists = torch.cdist(dense_4d[:, :, :3], pts_4d[:, :, :3])
                frame_idx = torch.gather(pts_4d[:, :, 3:4].expand(-1, -1, N),
                                         1, dists.argmin(dim=-1).unsqueeze(-1))
                dense = torch.cat([dense_clean, frame_idx], dim=-1)  # [X,Y,Doppler,FrameIdx]
        else:
            dense = dense_clean
        return dense, recon_loss


# ==================== PointNet++ Operators ====================
def square_distance(src, dst):
    B,N,_=src.shape; _,M,_=dst.shape
    d=-2*torch.matmul(src,dst.permute(0,2,1))
    d+=torch.sum(src**2,-1).view(B,N,1); d+=torch.sum(dst**2,-1).view(B,1,M)
    return d

def index_points(points,idx):
    B=points.shape[0]; v=list(idx.shape); v[1:]=[1]*(len(v)-1)
    r=list(idx.shape); r[0]=1
    bi=torch.arange(B,dtype=torch.long,device=points.device).view(v).repeat(r)
    return points[bi,idx,:]

def fps(xyz,npoint):
    B,N,C=xyz.shape; centroids=torch.zeros(B,npoint,dtype=torch.long,device=xyz.device)
    distance=torch.ones(B,N,device=xyz.device)*1e10
    farthest=torch.randint(0,N,(B,),dtype=torch.long,device=xyz.device)
    bi=torch.arange(B,dtype=torch.long,device=xyz.device)
    for i in range(npoint):
        centroids[:,i]=farthest
        c=xyz[bi,farthest,:].view(B,1,-1)
        dist=torch.sum((xyz[...,:2]-c[...,:2])**2,-1)
        distance=torch.where(dist<distance,dist,distance)
        farthest=torch.max(distance,-1)[1]
    return centroids

def qbp(radius,nsample,xyz,new_xyz):
    B,N,C=xyz.shape; _,S,_=new_xyz.shape
    gi=torch.arange(N,dtype=torch.long,device=xyz.device).view(1,1,N).repeat([B,S,1])
    sd=square_distance(new_xyz,xyz); gi[sd>radius**2]=N
    gi=gi.sort(dim=-1)[0][:,:,:nsample]; gf=gi[:,:,0].view(B,S,1).repeat([1,1,nsample])
    gi[gi==N]=gf[gi==N]; return gi


class PointNetSetAbstraction(nn.Module):
    def __init__(self,npoint,radius,nsample,in_channel,mlp):
        super().__init__()
        self.npoint,self.radius,self.nsample=npoint,radius,nsample
        self.mlp_c=nn.ModuleList(); self.mlp_bn=nn.ModuleList()
        lc=in_channel
        for oc in mlp: self.mlp_c.append(nn.Conv2d(lc,oc,1)); self.mlp_bn.append(nn.BatchNorm2d(oc)); lc=oc

    def forward(self, xyz, points):
        B,N,C=xyz.shape
        fi=fps(xyz,self.npoint); nxyz=index_points(xyz,fi)
        idx=qbp(self.radius,self.nsample,xyz,nxyz)
        gxyz=index_points(xyz,idx)-nxyz.view(B,self.npoint,1,C)
        if points is not None: gp=index_points(points,idx); np_=torch.cat([gxyz,gp],dim=-1)
        else: np_=gxyz
        np_=np_.permute(0,3,2,1)
        for i,conv in enumerate(self.mlp_c): np_=F.relu(self.mlp_bn[i](conv(np_)))
        return nxyz,torch.max(np_,2)[0].permute(0,2,1)


class PointNetPlusPlus_Classifier(nn.Module):
    """2D spatial (X,Y) + Doppler + FrameIdx. in_channel=4 for SA1."""
    def __init__(self, num_classes):
        super().__init__()
        # SA1: spatial=2D (X,Y), points=2D (Doppler+FrameIdx) -> in_channel=4
        self.sa1 = PointNetSetAbstraction(npoint=64, radius=0.5, nsample=32,
                                          in_channel=4, mlp=[64, 64, 128])
        # SA2: spatial=2D from l1_xyz, points=128D from l1_points -> in_channel=130
        self.sa2 = PointNetSetAbstraction(npoint=16, radius=0.8, nsample=32,
                                          in_channel=128+2, mlp=[128, 128, 256])
        self.fc = nn.Sequential(
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, xyz_feat):
        spatial_xyz = xyz_feat[:, :, :2]    # X, Y
        features = xyz_feat[:, :, 2:]       # Doppler, FrameIdx
        l1_xyz, l1_points = self.sa1(spatial_xyz, features)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        x = torch.max(l2_points, 1)[0]
        return self.fc(x)


class EndToEndGestureModel(nn.Module):
    def __init__(self, cfg, num_classes=None, pretrained_path=None):
        super().__init__()
        with open("data_processed/actions.txt") as f: nc = len(f.readlines())
        self.upsampler = RadarSPU_IMR_Joint(cfg)
        self.classifier = PointNetPlusPlus_Classifier(nc)
        if pretrained_path and os.path.exists(pretrained_path):
            st = torch.load(pretrained_path, map_location="cpu")
            ud = {k.replace("upsampler.",""):v for k,v in st.items() if k.startswith("upsampler.")}
            self.upsampler.load_state_dict(ud, strict=False)

    def forward(self, sparse_pts, device, doppler_weight=2.0,
                use_doppler_mask=True):
        dense, recon_loss = self.upsampler.forward_joint(
            sparse_pts, device, doppler_weight, use_doppler_mask)
        logits = self.classifier(dense)
        return logits, recon_loss, dense
