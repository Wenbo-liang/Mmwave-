#!/bin/bash
# SPU_IMR_V9 Phase 0 Server Setup
# Run this ONCE after uploading the folder

set -e

echo "=== Installing Python dependencies ==="
pip install -r requirements.txt

echo ""
echo "=== Compiling EMD C++ extension ==="
cd eval/emd_pytorch_implement
python setup.py install
cd ../..

echo ""
echo "=== Verifying environment ==="
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'GPU count: {torch.cuda.device_count()}')
for i in range(torch.cuda.device_count()):
    print(f'  GPU {i}: {torch.cuda.get_device_name(i)}, {torch.cuda.get_device_properties(i).total_mem/1e9:.1f} GB')
"

echo ""
echo "=== Checking critical imports ==="
python -c "
from tools import utils; print('tools.utils OK')
from eval.emd_pytorch_implement.pkg.emd_loss_layer import EMDLoss; print('EMD OK')
from point_transformer_pytorch import PointTransformerLayer; print('PT OK')
from joint_network import EndToEndGestureModel; print('Model import OK')
"

echo ""
echo "=== Setup complete! ==="
echo "Data: copy windowed_6frames/*.npy into data_processed/windowed_6frames/"
echo ""
echo "Launch training:"
echo "  CUDA_VISIBLE_DEVICES=4 python train_real.py --exp dopp_mask_w2_g16_4d --weight 2.0 --use_mask 1 --epochs 60 --batch 32 --workers 8"
