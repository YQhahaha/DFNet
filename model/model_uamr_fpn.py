import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# 导入你写好的 Baseline Backbone (请确保路径正确)
from backbones import SAM2Backbone

# ================= 0. UDPG 提示生成模块 (V3 自适应阈值版) =================
class UDPG_Module(nn.Module):
    """
    不确定性驱动的模态提示生成器与交叉注意力解码器
    带有空间排斥 (Spatial NMS) 与 自适应绝对置信度截断
    """
    def __init__(self, dim=64):
        super().__init__()
        self.dim = dim
        
        # 提示点位置编码 MLP
        self.point_encoder = nn.Sequential(
            nn.Linear(2, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, dim)
        )
        
        # 区分正向(Positive)和负向(Negative)提示的可学习状态向量
        self.pos_state = nn.Parameter(torch.randn(1, 1, dim))
        self.neg_state = nn.Parameter(torch.randn(1, 1, dim))
        
        # 跨模态提示交叉注意力 (Cross-Attention)
        self.cross_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        
        # 🌟 UDPG 专属零初始化门控
        self.gamma_udpg = nn.Parameter(torch.zeros(1))

    def extract_points(self, score_map, max_k=8, threshold=0.7):
        """ 空间 NMS 排斥 + 自适应阈值动态提示 """
        B, C, H, W = score_map.shape
        
        # 1. 空间排斥 (Spatial NMS) - 7x7 池化防止扎堆
        kernel_size = 7
        pad = kernel_size // 2
        local_max = F.max_pool2d(score_map, kernel_size=kernel_size, stride=1, padding=pad)
        keep_mask = (local_max == score_map).float()
        score_map_nms = score_map * keep_mask
        
        # 2. 全局排序提取前 max_k 名
        flat_map = score_map_nms.view(B, -1)
        values, indices = torch.sort(flat_map, dim=1, descending=True)
        
        values = values[:, :max_k]
        indices = indices[:, :max_k]
        
        # 3. 自适应绝对置信度截断！得分低于阈值的锚点将被静默为 0
        valid_mask = (values >= threshold).float()
        values = values * valid_mask 
        
        # 切断坐标索引的梯度
        indices = indices.detach() 
        
        # 计算 2D 坐标
        y = (indices // W).float() / H
        x = (indices % W).float() / W
        coords = torch.stack([x, y], dim=-1) # Shape: (B, max_k, 2)
        
        return coords, values.unsqueeze(-1)

    def forward(self, features, coarse_mask, u_d, u_f):
        B, C, H, W = features.shape
        
        # 1. 自动提示生成
        prob_mask = torch.sigmoid(coarse_mask)
        pos_score_map = prob_mask * (1.0 - u_d)
        neg_score_map = (1.0 - prob_mask) * u_f
        
        # 提取点 (正向要求 >0.7 的确信度，负向要求 >0.6)
        pos_coords, pos_scores = self.extract_points(pos_score_map, max_k=8, threshold=0.7)
        neg_coords, neg_scores = self.extract_points(neg_score_map, max_k=8, threshold=0.6)
        
        # 2. 提示点位置编码
        pos_embed = (self.point_encoder(pos_coords) + self.pos_state) * pos_scores
        neg_embed = (self.point_encoder(neg_coords) + self.neg_state) * neg_scores
        prompts = torch.cat([pos_embed, neg_embed], dim=1)
        
        # 3. 提示交叉注意力解码
        feat_flat = features.flatten(2).transpose(1, 2) 
        attn_out, _ = self.cross_attn(query=feat_flat, key=prompts, value=prompts)
        
        # 恢复空间维度并进行零初始化残差注入
        attn_out = self.norm(attn_out)
        attn_out = attn_out.transpose(1, 2).view(B, C, H, W)
        refined_features = features + self.gamma_udpg * attn_out
        
        return refined_features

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

# ================= 2. UAMR 核心插件模块 (带 MSCU) =================
class ContextualUncertaintyHead(nn.Module):
    """ 多尺度上下文不确定性评估头 (MSCU Head) """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.feat_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        mid_c = in_channels // 2
        # 并行空洞卷积，聚合多尺度上下文
        self.u_conv_local = nn.Conv2d(in_channels, mid_c, 3, padding=1, dilation=1)
        self.u_conv_mid = nn.Conv2d(in_channels, mid_c, 3, padding=3, dilation=3)
        self.u_conv_global = nn.Conv2d(in_channels, mid_c, 3, padding=5, dilation=5)
        
        self.u_fusion = nn.Sequential(
            nn.Conv2d(mid_c * 3, mid_c, 3, padding=1),
            nn.BatchNorm2d(mid_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_c, 1, 1)
        )
        # 🌟 温度缩放系数：让 Sigmoid 两极分化，更好适配 UDPG 阈值
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, x):
        feat = self.feat_conv(x)
        
        u_local = F.relu(self.u_conv_local(x))
        u_mid = F.relu(self.u_conv_mid(x))
        u_global = F.relu(self.u_conv_global(x))
        
        u_cat = torch.cat([u_local, u_mid, u_global], dim=1)
        logits = self.u_fusion(u_cat)
        
        uncert = torch.sigmoid(logits / self.temperature)
        return feat, uncert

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

# ================= 3. 终极网络: UAMR + MSCU + UDPG =================
class UAMR_SAM2_FPN_Net(nn.Module):
    def __init__(self, requires_grad=False):
        super().__init__()
        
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
        
        # 🌟 接入多尺度不确定性评估头 MSCU
        self.depth_u_head = ContextualUncertaintyHead(self.decoder_dim, self.decoder_dim)
        self.freq_u_head = ContextualUncertaintyHead(self.decoder_dim, self.decoder_dim)
        
        self.mutual_rectify = MutualRectification(self.decoder_dim)
        self.fusion = UncertaintyAwareFusion(self.decoder_dim)
        
        self.uamr_refiner = ConvBlock(self.decoder_dim, self.decoder_dim)
        
        # UAMR 融合门控
        self.gamma = nn.Parameter(torch.zeros(1))

        # UDPG 提示纠偏分支
        self.coarse_head = nn.Conv2d(self.decoder_dim, 1, 1)
        self.udpg = UDPG_Module(dim=self.decoder_dim)
        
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
        
        # --- 阶段 B: UAMR (MSCU 加持) ---
        feat_depth = self.depth_encoder(depth)
        raw_feat_freq = self.freq_extractor(p1)
        
        feat_d, u_d = self.depth_u_head(feat_depth)
        feat_f, u_f = self.freq_u_head(raw_feat_freq)
        feat_d_rect, feat_f_rect = self.mutual_rectify(feat_d, u_d, feat_f, u_f)
        fused_df = self.fusion(feat_d_rect, u_d, feat_f_rect, u_f)
        
        # --- 阶段 C: 零初始化残差融合 ---
        refined_uamr = self.uamr_refiner(fused_df)
        final_feat = p1_fused + self.gamma * refined_uamr

        # --- 阶段 D: UDPG 自动提示重构 ---
        pred_coarse = self.coarse_head(final_feat)
        prompt_refined_feat = self.udpg(final_feat, pred_coarse.detach(), u_d, u_f)
        
        pred_final = self.final_head(prompt_refined_feat)

        output_dict = {
            "final": F.interpolate(pred_final, size=target_size, mode='bilinear', align_corners=False),
            "coarse": F.interpolate(pred_coarse, size=target_size, mode='bilinear', align_corners=False),
            "edge": F.interpolate(pred_edge, size=target_size, mode='bilinear', align_corners=False),
            "s2": F.interpolate(pred_L2, size=target_size, mode='bilinear', align_corners=False),
            "s3": F.interpolate(pred_L3, size=target_size, mode='bilinear', align_corners=False),
            "s4": F.interpolate(pred_L4, size=target_size, mode='bilinear', align_corners=False)
        }
        
        if self.training:
            output_dict["u_d"] = F.interpolate(u_d, size=target_size, mode='bilinear', align_corners=False)
            output_dict["u_f"] = F.interpolate(u_f, size=target_size, mode='bilinear', align_corners=False)
            
        return output_dict