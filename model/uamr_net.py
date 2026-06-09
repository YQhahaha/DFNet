import torch
import torch.nn as nn
import torch.nn.functional as F
from backbones import SAM2Backbone


# 高频特征提取器 (复用之前的基础版本)
class HighFreqExtractor(nn.Module):
    def __init__(self, radius_ratio=0.1):
        super().__init__()
        self.radius_ratio = radius_ratio 

    def forward(self, x):
        B, C, H, W = x.shape
        fft_x = torch.fft.fft2(x, norm="ortho")
        fft_x_shifted = torch.fft.fftshift(fft_x)
        
        center_h, center_w = H // 2, W // 2
        radius = int(min(H, W) * self.radius_ratio)
        
        y, x_grid = torch.meshgrid(
            torch.arange(H, device=x.device), 
            torch.arange(W, device=x.device), 
            indexing='ij'
        )
        distance = (y - center_h)**2 + (x_grid - center_w)**2
        
        mask = torch.ones((H, W), device=x.device)
        mask[distance <= radius**2] = 0
        mask = mask.unsqueeze(0).unsqueeze(0) 
        
        fft_x_filtered = fft_x_shifted * mask
        ifft_x_shifted = torch.fft.ifftshift(fft_x_filtered)
        return torch.fft.ifft2(ifft_x_shifted, norm="ortho").real

# 不确定性估计头 (Uncertainty Head)
class UncertaintyHead(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # 1. 提取模态特定特征
        self.feat_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        # 2. 预测不确定性图 (输出单通道，值域0-1)
        self.uncertainty_conv = nn.Sequential(
            nn.Conv2d(in_channels, 1, 3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        feat = self.feat_conv(x)
        uncertainty = self.uncertainty_conv(x)
        return feat, uncertainty
    
class MutualRectification(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(0.5)) # 频域指导深度的强度
        self.beta = nn.Parameter(torch.tensor(0.5))  # 深度指导频域的强度
        
        # 用于提取频域特征的空间梯度(边缘)
        self.edge_extractor = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        
        # 深度掩膜生成器
        self.depth_mask_gen = nn.Sequential(
            nn.Conv2d(channels, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, feat_d, uncert_d, feat_f, uncert_f):
        """
        feat_d, uncert_d: 深度特征与深度不确定性
        feat_f, uncert_f: 频域特征与频域不确定性
        """
        # 1. 频域锐化深度 (当深度不确定且频域确定时)
        # 提取高频特征的空间梯度
        grad_f = self.edge_extractor(feat_f) 
        # 联合置信度权重: (1 - U_f) * U_d
        weight_f2d = (1.0 - uncert_f) * uncert_d
        feat_d_new = feat_d + self.alpha * weight_f2d * grad_f
        
        # 2. 深度过滤频域 (当频域不确定且深度确定时)
        depth_mask = self.depth_mask_gen(feat_d)
        # 联合置信度权重: (1 - U_d) * U_f
        weight_d2f = (1.0 - uncert_d) * uncert_f
        # 使用掩膜抑制高频噪声
        feat_f_new = feat_f * (1.0 - self.beta * weight_d2f * (1.0 - depth_mask))
        
        return feat_d_new, feat_f_new
    
class UncertaintyAwareFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, feat_d, uncert_d, feat_f, uncert_f):
        # 计算基于不确定性的权重 (类似 Softmax 机制)
        # uncert 越小，exp(-uncert) 越大，权重越高
        weight_d = torch.exp(-uncert_d) / (torch.exp(-uncert_d) + torch.exp(-uncert_f) + 1e-6)
        weight_f = torch.exp(-uncert_f) / (torch.exp(-uncert_d) + torch.exp(-uncert_f) + 1e-6)
        
        # 动态加权融合
        fused_feat = weight_d * feat_d + weight_f * feat_f
        return self.fusion_conv(fused_feat)

# 定制化损失函数 (在训练脚本中调用)
def uncertainty_loss(pred_mask, gt_mask, uncertainty_map):
    """
    基于衰减正则化的不确定性损失
    Formula: L = 1/2 * exp(-U) * ||pred - gt||^2 + 1/2 * U
    """
    # 基础的 MSE 或 BCE 损失 (这里以 L2 距离为例，实际可用 BCE)
    base_loss = F.mse_loss(torch.sigmoid(pred_mask), gt_mask, reduction='none')
    
    # 引入不确定性
    # U 越大，第一项惩罚越小，但第二项的线性惩罚会增大
    loss = 0.5 * torch.exp(-uncertainty_map) * base_loss + 0.5 * uncertainty_map
    
    return loss.mean()

class UAMR_Net(nn.Module):
    def __init__(self, base_channels=64):
        super().__init__()
        # 这里为了演示，使用简单的卷积层替代大模型Backbone。
        # 实际使用中，你可以替换为 DINOv3 提取的特征图
        self.rgb_encoder = nn.Conv2d(3, base_channels, kernel_size=7, padding=3)
        self.depth_encoder = nn.Conv2d(1, base_channels, kernel_size=7, padding=3)
        
        self.freq_extractor = HighFreqExtractor(radius_ratio=0.15)
        
        # 不确定性头
        self.depth_u_head = UncertaintyHead(base_channels, base_channels)
        self.freq_u_head = UncertaintyHead(base_channels, base_channels)
        
        # 互校验与融合
        self.mutual_rectify = MutualRectification(base_channels)
        self.fusion = UncertaintyAwareFusion(base_channels)
        
        # 最终解码器 (结合 RGB 原始语义)
        self.decoder = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, 1, 1) # 输出最终的分割 Logits
        )

    def forward(self, rgb, depth):
        # 1. 基础特征提取
        feat_rgb = self.rgb_encoder(rgb)
        raw_feat_depth = self.depth_encoder(depth)
        
        # 2. 提取高频特征
        raw_feat_freq = self.freq_extractor(feat_rgb)
        
        # 3. 预测特征与不确定性
        feat_d, u_d = self.depth_u_head(raw_feat_depth)
        feat_f, u_f = self.freq_u_head(raw_feat_freq)
        
        # 4. 互校验 (动态博弈)
        feat_d_rect, feat_f_rect = self.mutual_rectify(feat_d, u_d, feat_f, u_f)
        
        # 5. 不确定性融合
        fused_df = self.fusion(feat_d_rect, u_d, feat_f_rect, u_f)
        
        # 6. 结合 RGB 全局语义进行解码
        final_feat = torch.cat([feat_rgb, fused_df], dim=1)
        pred_mask = self.decoder(final_feat)
        
        # 注意：在训练模式下，我们需要返回不确定性图以计算 Loss
        if self.training:
            return pred_mask, u_d, u_f
        return pred_mask
    

class SAM2_Baseline_Net(nn.Module):
    def __init__(self, base_channels=64, sam_model_size='large', lora_r=32):
        super().__init__()
        
        # 1. 保留核心：SAM 2 Backbone
        # 假设 SAM2Backbone 已经定义好
        self.rgb_backbone = SAM2Backbone(model_size=sam_model_size, lora_r=lora_r)
        
        # 2. 保留适配器：将 SAM 最高层降维v
        self.sam_adapter = nn.Sequential(
            nn.Conv2d(1152, 256, kernel_size=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, base_channels, kernel_size=3, padding=1)
        )
        
        # 3. 保留极简解码器
        self.decoder = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, 1, 1)
        )

    def forward(self, rgb, depth=None): # depth设为None，兼容原有的数据加载器
        # --- A. 提取 RGB 特征 ---
        sam_features = self.rgb_backbone(rgb)
        
        # 取出最高维特征 (1152) 进行降维
        top_feat = sam_features[-1] 
        feat_rgb = self.sam_adapter(top_feat)
        
        # --- B. 极简解码 ---
        pred_mask_small = self.decoder(feat_rgb)
        
        # --- C. 强行上采样 ---
        # 这正是我们怀疑会导致 MAE 升高的那个“暴力双线性插值”
        pred_mask = F.interpolate(pred_mask_small, size=rgb.shape[2:], mode='bilinear', align_corners=False)
        
        # 训练和测试模式都返回相同的结构（用伪不确定性兼容 Loss 接口，或者你可以直接在 train.py 修改 loss 调用）
        if self.training:
            # 返回全0的 dummy 不确定性张量，强行兼容你现在的 train.py 接口
            dummy_u = torch.zeros_like(pred_mask).to(rgb.device)
            return pred_mask, dummy_u, dummy_u 
        return pred_mask

# ================= 极简测试脚本 =================
if __name__ == "__main__":
    # 模拟 BatchSize=2, RGB(3通道), Depth(单通道)
    dummy_rgb = torch.randn(2, 3, 256, 256)
    dummy_depth = torch.randn(2, 1, 256, 256)
    
    model = UAMR_Net(base_channels=64)
    model.train()
    
    pred_mask, u_d, u_f = model(dummy_rgb, dummy_depth)
    
    print(f"Prediction Shape: {pred_mask.shape}")
    print(f"Depth Uncertainty Shape: {u_d.shape}")
    print(f"Freq Uncertainty Shape: {u_f.shape}")