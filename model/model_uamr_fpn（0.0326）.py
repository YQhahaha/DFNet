import torch
import torch.nn as nn
import torch.nn.functional as F

# 导入你写好的 Baseline Backbone (请确保路径正确)
from backbones import SAM2Backbone

# ================= 1. 基础组件 =================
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

# ================= 2. UAMR 核心插件模块 =================
class HighFreqExtractor(nn.Module):
    def __init__(self, radius_ratio=0.15):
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

class UncertaintyHead(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.feat_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.uncertainty_conv = nn.Sequential(
            nn.Conv2d(in_channels, 1, 3, padding=1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.feat_conv(x), self.uncertainty_conv(x)

class MutualRectification(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.beta = nn.Parameter(torch.tensor(0.5))  
        self.edge_extractor = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.depth_mask_gen = nn.Sequential(nn.Conv2d(channels, 1, 1), nn.Sigmoid())

    def forward(self, feat_d, uncert_d, feat_f, uncert_f):
        grad_f = self.edge_extractor(feat_f) 
        weight_f2d = (1.0 - uncert_f) * uncert_d
        feat_d_new = feat_d + self.alpha * weight_f2d * grad_f
        
        depth_mask = self.depth_mask_gen(feat_d)
        weight_d2f = (1.0 - uncert_d) * uncert_f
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
        weight_d = torch.exp(-uncert_d) / (torch.exp(-uncert_d) + torch.exp(-uncert_f) + 1e-6)
        weight_f = torch.exp(-uncert_f) / (torch.exp(-uncert_d) + torch.exp(-uncert_f) + 1e-6)
        fused_feat = weight_d * feat_d + weight_f * feat_f
        return self.fusion_conv(fused_feat)


# ================= 3. 终极网络: UAMR 融合你的 FPN =================
class UAMR_SAM2_FPN_Net(nn.Module):
    def __init__(self, requires_grad=False):
        super().__init__()
        
        # self.backbone = SAM2BaselineBackbone(model_size='large', requires_grad=requires_grad)
        self.backbone = SAM2Backbone(model_size='large', lora_r=32)
        self.dims = [144, 288, 576, 1152]
        self.decoder_dim = 64
        
        self.depth_encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(True),
            nn.Conv2d(32, self.decoder_dim, 3, stride=2, padding=1),
            nn.BatchNorm2d(self.decoder_dim), nn.ReLU(True)
        )
        
        self.reducers = nn.ModuleList([nn.Conv2d(dim, self.decoder_dim, 1) for dim in self.dims])
        self.smoothers = nn.ModuleList([ConvBlock(self.decoder_dim, self.decoder_dim) for _ in range(3)])
        
        self.freq_extractor = HighFreqExtractor(radius_ratio=0.15)
        self.depth_u_head = UncertaintyHead(self.decoder_dim, self.decoder_dim)
        self.freq_u_head = UncertaintyHead(self.decoder_dim, self.decoder_dim)
        self.mutual_rectify = MutualRectification(self.decoder_dim)
        self.fusion = UncertaintyAwareFusion(self.decoder_dim)
        
        # 🌟 关键修改 1：移除暴力的倍增卷积，替换为单通道映射
        self.uamr_refiner = ConvBlock(self.decoder_dim, self.decoder_dim)
        
        # 🌟 关键修改 2：初始化门控参数 gamma 为 0！(Do No Harm 原则)
        self.gamma = nn.Parameter(torch.zeros(1))
        
        self.heads = nn.ModuleList([nn.Conv2d(self.decoder_dim, 1, 1) for _ in range(4)])
        self.edge_head = nn.Conv2d(self.decoder_dim, 1, 1)
        self.final_head = nn.Conv2d(self.decoder_dim, 1, 1)

    def forward(self, rgb, depth):
        target_size = rgb.shape[2:]
        
        # --- 阶段 A: FPN ---
        feats = self.backbone(rgb) 
        p_feats = [reducer(f) for reducer, f in zip(self.reducers, feats)]
        p1, p2, p3, p4 = p_feats
        
        p4_up = F.interpolate(p4, size=p3.shape[2:], mode='bilinear', align_corners=False)
        p3_fused = self.smoothers[0](p3 + p4_up)
        
        p3_up = F.interpolate(p3_fused, size=p2.shape[2:], mode='bilinear', align_corners=False)
        p2_fused = self.smoothers[1](p2 + p3_up)
        
        p2_up = F.interpolate(p2_fused, size=p1.shape[2:], mode='bilinear', align_corners=False)
        p1_fused = self.smoothers[2](p1 + p2_up) 
        
        pred_L4 = self.heads[3](p4)
        pred_L3 = self.heads[2](p3_fused)
        pred_L2 = self.heads[1](p2_fused)
        pred_edge = self.edge_head(p1_fused)
        
        # --- 阶段 B: UAMR ---
        feat_depth = self.depth_encoder(depth)
        
        # 🌟 关键修改 3：在 FPN 融合前（p1 本身）提取频域，避开 FPN 融合引入的语义波纹
        raw_feat_freq = self.freq_extractor(p1)
        
        feat_d, u_d = self.depth_u_head(feat_depth)
        feat_f, u_f = self.freq_u_head(raw_feat_freq)
        feat_d_rect, feat_f_rect = self.mutual_rectify(feat_d, u_d, feat_f, u_f)
        fused_df = self.fusion(feat_d_rect, u_d, feat_f_rect, u_f)
        
        # --- 阶段 C: 零初始化残差融合 ---
        # 🌟 关键修改 4：弃用 cat！使用残差门控。
        # 第一轮训练时 gamma 是 0，final_feat = p1_fused，网络表现等于纯 Baseline 0.085！
        # 随后 UAMR 学会了提取真特征，gamma 变大，突破 0.085 瓶颈！
        refined_uamr = self.uamr_refiner(fused_df)
        final_feat = p1_fused + self.gamma * refined_uamr
        
        pred_final = self.final_head(final_feat)
        
        output_dict = {
            "final": F.interpolate(pred_final, size=target_size, mode='bilinear', align_corners=False),
            "edge": F.interpolate(pred_edge, size=target_size, mode='bilinear', align_corners=False),
            "s2": F.interpolate(pred_L2, size=target_size, mode='bilinear', align_corners=False),
            "s3": F.interpolate(pred_L3, size=target_size, mode='bilinear', align_corners=False),
            "s4": F.interpolate(pred_L4, size=target_size, mode='bilinear', align_corners=False)
        }
        
        if self.training:
            output_dict["u_d"] = F.interpolate(u_d, size=target_size, mode='bilinear', align_corners=False)
            output_dict["u_f"] = F.interpolate(u_f, size=target_size, mode='bilinear', align_corners=False)
            
        return output_dict