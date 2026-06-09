import os
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

# ================= 导入数据集与你的骨干网络 =================
from dataset import get_loader 
from backbones import DualBackboneWithSAM2  # 引入你写的双骨干

# ================= 1. 日志系统配置 =================
def get_logger(log_file):
    logger = logging.getLogger('Pure_Baseline_Training')
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
        stream_handler = logging.StreamHandler()
        formatter = logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
        file_handler.setFormatter(formatter)
        stream_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)
    return logger

# ================= 2. 纯净版网络基线 (无任何自定义创新模块) =================
class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class PureBaselineNet(nn.Module):
    def __init__(self, decoder_dim=64):
        super().__init__()
        # 1. 骨干网络 (RGB: SAM2+LoRA, Depth: Res2Net)
        self.backbone = DualBackboneWithSAM2()
        
        # 2. 尺度特征维度定义
        self.rgb_dims = [144, 288, 576, 1152]
        self.depth_dims = [256, 512, 1024, 2048]
        
        # 3. 降维卷积 (直接 Concat 后降维到 decoder_dim)
        self.reducers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(r + d, decoder_dim, 1, bias=False),
                nn.BatchNorm2d(decoder_dim),
                nn.ReLU(inplace=True)
            ) for r, d in zip(self.rgb_dims, self.depth_dims)
        ])
        
        # 4. 基础 FPN 结构
        self.smoothers = nn.ModuleList([ConvBlock(decoder_dim, decoder_dim) for _ in range(3)])
        self.heads = nn.ModuleList([nn.Conv2d(decoder_dim, 1, 1) for _ in range(4)])
        self.edge_head = nn.Conv2d(decoder_dim, 1, 1)

    def forward(self, rgb, depth):
        target_size = rgb.shape[2:]
        
        # 特征提取
        rgb_feats, depth_feats = self.backbone(rgb, depth)
        
        # 暴力拼接与对齐
        p_feats = []
        for i in range(4):
            r_feat = rgb_feats[i]
            d_feat = depth_feats[i]
            
            if d_feat.shape[2:] != r_feat.shape[2:]:
                d_feat = F.interpolate(d_feat, size=r_feat.shape[2:], mode='bilinear', align_corners=False)
                
            fused = torch.cat([r_feat, d_feat], dim=1)
            p_feats.append(self.reducers[i](fused))
            
        p1, p2, p3, p4 = p_feats
        
        # 经典 FPN 自顶向下融合
        p4_up = F.interpolate(p4, size=p3.shape[2:], mode='bilinear', align_corners=False)
        p3_fused = self.smoothers[0](p3 + p4_up)
        
        p3_up = F.interpolate(p3_fused, size=p2.shape[2:], mode='bilinear', align_corners=False)
        p2_fused = self.smoothers[1](p2 + p3_up)
        
        p2_up = F.interpolate(p2_fused, size=p1.shape[2:], mode='bilinear', align_corners=False)
        p1_fused = self.smoothers[2](p1 + p2_up)
        
        # 预测输出
        pred_L4 = self.heads[3](p4)
        pred_L3 = self.heads[2](p3_fused)
        pred_L2 = self.heads[1](p2_fused)
        pred_final = self.heads[0](p1_fused)
        pred_edge = self.edge_head(p1_fused)
        
        return {
            "final": F.interpolate(pred_final, size=target_size, mode='bilinear', align_corners=False),
            "edge": F.interpolate(pred_edge, size=target_size, mode='bilinear', align_corners=False),
            "s2": F.interpolate(pred_L2, size=target_size, mode='bilinear', align_corners=False),
            "s3": F.interpolate(pred_L3, size=target_size, mode='bilinear', align_corners=False),
            "s4": F.interpolate(pred_L4, size=target_size, mode='bilinear', align_corners=False)
        }

# ================= 3. 纯净版损失函数 (剔除一切不确定性损失) =================
class PureBaselineLoss(nn.Module):
    def __init__(self, edge_weight=1.0):
        super().__init__()
        self.edge_weight = edge_weight

    def generate_edge_tensor(self, mask):
        dilated = F.max_pool2d(mask, kernel_size=5, stride=1, padding=2)
        return dilated - mask

    def structure_loss(self, pred, mask):
        weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
        wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction='none')
        wbce = (weit * wbce).sum(dim=(2,3)) / (weit.sum(dim=(2,3)) + 1e-8)
        pred_sigmoid = torch.sigmoid(pred)
        inter = ((pred_sigmoid * mask) * weit).sum(dim=(2,3))
        union = ((pred_sigmoid + mask) * weit).sum(dim=(2,3))
        wiou = 1 - (inter + 1) / (union - inter + 1)
        return (wbce + wiou).mean()

    def forward(self, preds_dict, gt_mask):
        loss_final = self.structure_loss(preds_dict['final'], gt_mask)
        loss_s2 = self.structure_loss(preds_dict['s2'], gt_mask)
        loss_s3 = self.structure_loss(preds_dict['s3'], gt_mask)
        loss_s4 = self.structure_loss(preds_dict['s4'], gt_mask)
        ds_loss = loss_final + loss_s2 + loss_s3 + loss_s4

        gt_edge = self.generate_edge_tensor(gt_mask)
        edge_loss = F.binary_cross_entropy_with_logits(preds_dict['edge'], gt_edge)

        # 纯基线：只有深监督和边缘损失
        return ds_loss + self.edge_weight * edge_loss

# ================= 4. 核心功能函数 =================
def train_epoch(model, dataloader, optimizer, criterion, epoch, device, scaler):
    model.train()
    total_loss = 0.0
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} Train", leave=False)
    for images, depths, gts in pbar:
        images, depths, gts = images.to(device), depths.to(device), gts.to(device)
        
        optimizer.zero_grad()
        
        # AMP 混合精度前向传播 (解决显存溢出核心方案)
        with autocast():
            outputs = model(images, depths)
            loss = criterion(outputs, gts)
            
        # AMP 反向传播
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item()
        pbar.set_postfix({'Loss': f"{loss.item():.4f}"})
    return total_loss / len(dataloader)

def evaluate_mae(model, dataloader, device):
    model.eval()
    total_mae = 0.0
    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Evaluating", leave=False)
        for images, depths, gts in pbar:
            images, depths, gts = images.to(device), depths.to(device), gts.to(device)
            # AMP 混合精度推理
            with autocast():
                outputs = model(images, depths)
            pred_prob = torch.sigmoid(outputs['final'])
            mae = torch.mean(torch.abs(pred_prob - gts)).item()
            total_mae += mae
    return total_mae / len(dataloader)

# ================= 5. 主程序入口 =================
if __name__ == '__main__':
    # --- 超参数与路径配置 ---
    EPOCHS = 70
    # 由于你的 Baseline 包含了 25M 的 Res2Net50 且参数未冻结，显存占用极大。
    # 这里默认设置为 4。如果你使用 AMP 后显存依然不够，请改为 2。
    BATCH_SIZE = 6 
    IMG_SIZE = 512  # 为了防止 16G 显存炸掉，建议 baseline 用 384 测试，若想上 512 请把 BATCH_SIZE 设为 2
    
    SAVE_DIR = './checkpoints'
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    # 你的数据集路径
    TRAIN_ROOT = '/home/dell/LZM/data/TrainDataset/' 
    VAL_ROOT = '/home/dell/LZM/data/TestDataset/CAMO/'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger = get_logger(os.path.join(SAVE_DIR, 'baseline_training.log'))
    logger.info(f"🚀 PURE Baseline Initializing on {device}...")

    train_loader = get_loader(TRAIN_ROOT, BATCH_SIZE, IMG_SIZE, is_train=True)
    val_loader = get_loader(VAL_ROOT, BATCH_SIZE, IMG_SIZE, is_train=False)
    
    # 实例化纯骨干模型
    model = PureBaselineNet(decoder_dim=64).to(device)
    criterion = PureBaselineLoss(edge_weight=1.0).to(device)
    
    # 分层学习率：骨干网络(Res2Net/LoRA)用 1e-4，新加的解码器头用 1e-3
    backbone_params = []
    decoder_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if 'backbone' in name:
            backbone_params.append(param)
        else:
            decoder_params.append(param)
            
    optimizer = AdamW([
        {'params': backbone_params, 'lr': 1e-4}, 
        {'params': decoder_params, 'lr': 1e-3}   
    ], weight_decay=1e-4)

    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    
    # 初始化 AMP 缩放器
    scaler = GradScaler()

    # --- 开始训练循环 ---
    best_mae = float('inf')
    best_model_path = os.path.join(SAVE_DIR, 'backbones_best.pth')
    
    logger.info("🔥 Baseline Training Loop Started!")
    for epoch in range(1, EPOCHS + 1):
        avg_train_loss = train_epoch(model, train_loader, optimizer, criterion, epoch, device, scaler)
        avg_val_mae = evaluate_mae(model, val_loader, device)
        scheduler.step()
        
        logger.info(f"[Epoch {epoch:03d}/{EPOCHS}] Train Loss: {avg_train_loss:.4f} | Val MAE: {avg_val_mae:.4f}")
        
        if avg_val_mae < best_mae:
            improvement = best_mae - avg_val_mae
            best_mae = avg_val_mae
            logger.info(f"    🌟 New Baseline Best MAE! Improved by {improvement:.4f}. Saving -> {best_model_path}")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'best_mae': best_mae,
            }, best_model_path)

    logger.info(f"✅ Baseline Training Completed! Overall Best Val MAE: {best_mae:.4f}")