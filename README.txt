SPU_IMR_V9 Phase 0 — 服务器部署包
======================================

上传到服务器后:

1. 数据: 把 data_processed/windowed_6frames/*.npy 上传到
   data_processed/windowed_6frames/ (116,815 个 .npy 文件)

2. 安装:
   chmod +x setup_server.sh
   bash setup_server.sh

3. 启动训练:
   CUDA_VISIBLE_DEVICES=4 python train_real.py \
       --exp dopp_mask_w2_g16_4d \
       --weight 2.0 --use_mask 1 \
       --epochs 120 --batch 32 --workers 8

4. (可选) 重新预处理:
   python run_radar_preprocessing.py \
       --input /path/to/raw_data \
       --output data_processed/windowed_6frames \
       --eps 0.8 --min_samples 2

==== v2.1 更新日志 ====
- 统一第四通道为 Intensity (反射强度)，物理语义明确
- Padding 逻辑: XYZ 可微扰，Intensity 保持原值不变
- 新增强度一致性损失: 空间近邻点的强度应平滑 (KNN局部方差)
- Mask 策略: 低强度区域优先 Mask，迫使从高反射区推理微动作
- 验证阶段打印 IntVar (强度局部方差) 指标
- 新增 run_radar_preprocessing.py (DBSCAN 去噪 + 6帧融合)
