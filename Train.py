import os
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

# ================= 导入你编写的模块 =================
from dataset import get_loader 
from model.model_uamr_fpn import UAMR_SAM2_FPN_Net


# ================= 1. 日志系统配置 =================
def get_logger(log_file):
    logger = logging.getLogger('UAMR_Training')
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

# ================= 2. 联合损失函数 =================
class UAMR_FPN_Loss(nn.Module):
    def __init__(self, uncertainty_weight=0.1, edge_weight=1.0):
        super().__init__()
        self.u_weight = uncertainty_weight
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

        u_loss = 0.0
        if 'u_d' in preds_dict and 'u_f' in preds_dict:
            base_bce = F.binary_cross_entropy_with_logits(preds_dict['final'], gt_mask, reduction='none')
            u_d, u_f = preds_dict['u_d'], preds_dict['u_f']
            loss_d = 0.5 * torch.exp(-u_d) * base_bce + 0.5 * u_d
            loss_f = 0.5 * torch.exp(-u_f) * base_bce + 0.5 * u_f
            u_loss = (loss_d + loss_f).mean()

        total_loss = ds_loss + self.edge_weight * edge_loss + self.u_weight * u_loss
        return total_loss

# ================= 3. 核心功能函数 =================
def train_epoch(model, dataloader, optimizer, criterion, epoch, device, logger):
    model.train()
    total_loss = 0.0
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} Train", leave=False)
    for images, depths, gts in pbar:
        images, depths, gts = images.to(device), depths.to(device), gts.to(device)
        
        optimizer.zero_grad()
        outputs = model(images, depths)
        loss = criterion(outputs, gts)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        optimizer.step()
        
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
            outputs = model(images, depths)
            pred_prob = torch.sigmoid(outputs['final'])
            mae = torch.mean(torch.abs(pred_prob - gts)).item()
            total_mae += mae
    return total_mae / len(dataloader)

# ================= 4. 主程序入口 =================
if __name__ == '__main__':
    # --- 超参数与路径配置 ---
    EPOCHS = 70
    BATCH_SIZE = 6
    IMG_SIZE = 512
    SAVE_DIR = './checkpoints'
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    TRAIN_ROOT = '/home/dell/LZM/data/TrainDataset/' 
    VAL_ROOT = '/home/dell/LZM/data/TestDataset/CAMO/'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger = get_logger(os.path.join(SAVE_DIR, 'training_process.log'))
    logger.info(f"🚀 UAMR Framework Initializing on {device}...")

    train_loader = get_loader(TRAIN_ROOT, BATCH_SIZE, IMG_SIZE, is_train=True)
    val_loader = get_loader(VAL_ROOT, BATCH_SIZE, IMG_SIZE, is_train=False)
    
    # 🌟 修改点 1：移除 requires_grad=False。因为在使用 LoRA 时，LoRA 层自带 requires_grad=True，其他层会被自动冻结。
    model = UAMR_SAM2_FPN_Net().to(device)
    
    criterion = UAMR_FPN_Loss(uncertainty_weight=0.1, edge_weight=1.0).to(device)
    
    # 🌟 修改点 2：极其核心的“分层学习率 (Layer-wise LR)”
    backbone_params = []
    decoder_params = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # 带有 'backbone' 名字的参数 (即 LoRA 的权重)，放入低学习率组
        if 'backbone' in name:
            backbone_params.append(param)
        # 新加的 FPN, UAMR 等模块，放入高学习率组
        else:
            decoder_params.append(param)
            
    optimizer = AdamW([
        {'params': backbone_params, 'lr': 1e-4}, # LoRA 微调：步子要稳
        {'params': decoder_params, 'lr': 1e-3}   # 从头训练：步子要快
    ], weight_decay=1e-4)

    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    # --- 开始训练循环 ---
    best_mae = float('inf')
    best_model_path = os.path.join(SAVE_DIR, 'UAMR_SAM2_FPN_best(UDPG).pth')
    
    logger.info("🔥 Training Loop Started!")
    for epoch in range(1, EPOCHS + 1):
        avg_train_loss = train_epoch(model, train_loader, optimizer, criterion, epoch, device, logger)
        avg_val_mae = evaluate_mae(model, val_loader, device)
        scheduler.step()
        
        logger.info(f"[Epoch {epoch:03d}/{EPOCHS}] Train Loss: {avg_train_loss:.4f} | Val MAE: {avg_val_mae:.4f}")
        
        if avg_val_mae < best_mae:
            improvement = best_mae - avg_val_mae
            best_mae = avg_val_mae
            logger.info(f"    🌟 New Best MAE! Improved by {improvement:.4f}. Saving -> {best_model_path}")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'best_mae': best_mae,
            }, best_model_path)

    logger.info(f"✅ Training Completed! Overall Best Val MAE: {best_mae:.4f}")