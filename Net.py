import torch
import torch.nn as nn
import torch.nn.functional as F

# 假设这里已经导入了你写的 SAM2Backbone, 以及我们之前写的 UAMR 组件
from backbones import SAM2Backbone
from model.uamr_net import HighFreqExtractor, UncertaintyHead, MutualRectification, UncertaintyAwareFusion

class UAMR_SAM2_Net(nn.Module):
    def __init__(self, base_channels=64, sam_model_size='large', lora_r=32):
        super().__init__()
        
        # 1. 挂载你写的强力 SAM 2 + LoRA Backbone (用于 RGB 流)
        self.rgb_backbone = SAM2Backbone(model_size=sam_model_size, lora_r=lora_r)
        
        # SAM 2 Large 输出维度 [144, 288, 576, 1152]。
        # 为了融合语义与细节，我们取最高层 (1152) 包含最强语义，和第二层 (288) 包含一定细节。
        # 这里用一个简单的投影模块将 SAM 的特征降维到 UAMR 需要的 base_channels
        self.sam_adapter = nn.Sequential(
            nn.Conv2d(1152, 256, kernel_size=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, base_channels, kernel_size=3, padding=1)
        )
        
        # 2. 深度流 Backbone (这里保持轻量，因为 DAM 生成的深度图已经很高级了)
        # 也可以用一个轻量的 ResNet34，这里用简单卷积做演示
        self.depth_encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, base_channels, kernel_size=3, padding=1, stride=2)
            # 根据 SAM 输出的特征图尺寸(通常是输入尺寸的 1/16 或 1/32)，这里需要增加下采样
            # 保证 depth_feat 和 rgb_feat 的 H, W 一致
        )
        
        # ================= UAMR 核心组件 =================
        self.freq_extractor = HighFreqExtractor(radius_ratio=0.15)
        self.depth_u_head = UncertaintyHead(base_channels, base_channels)
        self.freq_u_head = UncertaintyHead(base_channels, base_channels)
        self.mutual_rectify = MutualRectification(base_channels)
        self.fusion = UncertaintyAwareFusion(base_channels)
        
        # 最终解码器 (通过上采样恢复到原图分辨率)
        self.decoder = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, 1, 1)
        )

    def forward(self, rgb, depth):
        # --- A. 提取 RGB 特征 (SAM 2) ---
        sam_features = self.rgb_backbone(rgb)
        # 假设 sam_features 是一个列表 [feat_stage1, feat_stage2, feat_stage3, feat_stage4]
        # 我们取出最后一层高维特征进行投影
        top_feat = sam_features[-1] 
        feat_rgb = self.sam_adapter(top_feat) # Shape: [B, base_channels, H/32, W/32]
        
        # --- B. 提取 Depth 特征 ---
        feat_depth = self.depth_encoder(depth)
        # 强制对齐尺寸 (如果 stride 计算有微小偏差的话)
        if feat_depth.shape[2:] != feat_rgb.shape[2:]:
            feat_depth = F.interpolate(feat_depth, size=feat_rgb.shape[2:], mode='bilinear', align_corners=False)
        
        # --- C. 提取频域特征 ---
        # 注意：频域提取是基于特征层的
        raw_feat_freq = self.freq_extractor(feat_rgb)
        
        # --- D. 不确定性估计与互校验 ---
        feat_d, u_d = self.depth_u_head(feat_depth)
        feat_f, u_f = self.freq_u_head(raw_feat_freq)
        feat_d_rect, feat_f_rect = self.mutual_rectify(feat_d, u_d, feat_f, u_f)
        
        # --- E. 融合与解码 ---
        fused_df = self.fusion(feat_d_rect, u_d, feat_f_rect, u_f)
        final_feat = torch.cat([feat_rgb, fused_df], dim=1)
        
        # 生成初始 Mask
        pred_mask_small = self.decoder(final_feat)
        
        # 上采样回原图尺寸 (为了计算 Loss)
        pred_mask = F.interpolate(pred_mask_small, size=rgb.shape[2:], mode='bilinear', align_corners=False)
        u_d_up = F.interpolate(u_d, size=rgb.shape[2:], mode='bilinear', align_corners=False)
        u_f_up = F.interpolate(u_f, size=rgb.shape[2:], mode='bilinear', align_corners=False)
        
        if self.training:
            return pred_mask, u_d_up, u_f_up
        return pred_mask