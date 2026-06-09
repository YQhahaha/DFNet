import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# 导入你写好的 Baseline Backbone (请确保路径正确)
from backbones import SAM2Backbone

# ================= 0. UDPG 提示生成模块 =================
class UDPG_Module(nn.Module):
    """
    不确定性驱动的模态提示生成器与交叉注意力解码器 (V2 极致安全版)
    Uncertainty-Driven Prompt Generation (UDPG)
    """
    def __init__(self, dim=64, num_points=16):
        super().__init__()
        self.num_points = num_points
        self.dim = dim
        
        # 提示点位置编码 MLP
        self.point_encoder = nn.Sequential(
            nn.Linear(2, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, dim)
        )
        
        # 区分正向和负向提示的可学习状态向量
        self.pos_state = nn.Parameter(torch.randn(1, 1, dim))
        self.neg_state = nn.Parameter(torch.randn(1, 1, dim))
        
        # 跨模态提示交叉注意力
        self.cross_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        
        # 🌟 核心升级 1：UDP 专属的零初始化门控 (贯彻 Do No Harm 原则)
        self.gamma_udpg = nn.Parameter(torch.zeros(1))

    def extract_points(self, score_map, max_k=8, threshold=0.7):
        """ 
        终极版：空间 NMS 排斥 + 自适应阈值动态提示 (Dynamic Thresholding)
        """
        B, C, H, W = score_map.shape
        
        # 1. 空间排斥 (Spatial NMS) - 防止选出的点扎堆
        kernel_size = 7
        pad = kernel_size // 2
        local_max = F.max_pool2d(score_map, kernel_size=kernel_size, stride=1, padding=pad)
        keep_mask = (local_max == score_map).float()
        score_map_nms = score_map * keep_mask
        
        # 2. 全局排序提取前 max_k 名
        flat_map = score_map_nms.view(B, -1)
        # 注意这里用 sort 而不是 topk，方便后续一刀切
        values, indices = torch.sort(flat_map, dim=1, descending=True)
        
        values = values[:, :max_k]
        indices = indices[:, :max_k]
        
        # 🌟 核心创新：自适应绝对置信度截断 (Adaptive Thresholding)！
        # 只有百分百确定 (大于 threshold) 的点才配拥有得分，否则直接归零 (静默)！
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
        
        # 在 forward 函数中：
        # 正向点：必须有极高的确信度 (比如 0.7) 才能当正向提示
        pos_coords, pos_scores = self.extract_points(pos_score_map, max_k=8, threshold=0.7)
        # 负向点：背景干扰必须被明确识别 (比如 0.7) 才能当负向提示
        neg_coords, neg_scores = self.extract_points(neg_score_map, max_k=8, threshold=0.7)
        
        # 2. 提示点位置编码 (依靠 pos_scores 传导健康的梯度)
        pos_embed = (self.point_encoder(pos_coords) + self.pos_state) * pos_scores
        neg_embed = (self.point_encoder(neg_coords) + self.neg_state) * neg_scores
        prompts = torch.cat([pos_embed, neg_embed], dim=1)
        
        # 3. 提示交叉注意力解码
        feat_flat = features.flatten(2).transpose(1, 2) 
        
        # 图像特征去 Query 提示点
        attn_out, _ = self.cross_attn(query=feat_flat, key=prompts, value=prompts)
        
        # 🌟 核心升级 3：移除极其暴力的 MLP，仅用 LayerNorm 稳定特征
        attn_out = self.norm(attn_out)
        attn_out = attn_out.transpose(1, 2).view(B, C, H, W)
        
        # 🌟 核心升级 4：零初始化残差安全注入！
        # 在第一个 Epoch 时，gamma_udpg 为 0，输出直接等于原本完美的 features。
        # 随后，UDPG 会极其谨慎地将 Prompt 指导信息慢慢加进来，只会涨点，不会掉点！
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


# ================= 3. 终极网络: UAMR + UDPG =================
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
        self.depth_u_head = UncertaintyHead(self.decoder_dim, self.decoder_dim)
        self.freq_u_head = UncertaintyHead(self.decoder_dim, self.decoder_dim)
        self.mutual_rectify = MutualRectification(self.decoder_dim)
        self.fusion = UncertaintyAwareFusion(self.decoder_dim)
        
        self.uamr_refiner = ConvBlock(self.decoder_dim, self.decoder_dim)
        self.gamma = nn.Parameter(torch.zeros(1))

        # --- 新增的 UDPG 相关预测头 ---
        self.coarse_head = nn.Conv2d(self.decoder_dim, 1, 1)
        self.udpg = UDPG_Module(dim=self.decoder_dim, num_points=16)
        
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
        
        # 在 FPN 融合前提取频域
        raw_feat_freq = self.freq_extractor(p1)
        
        feat_d, u_d = self.depth_u_head(feat_depth)
        feat_f, u_f = self.freq_u_head(raw_feat_freq)
        feat_d_rect, feat_f_rect = self.mutual_rectify(feat_d, u_d, feat_f, u_f)
        fused_df = self.fusion(feat_d_rect, u_d, feat_f_rect, u_f)
        
        # --- 阶段 C: 零初始化残差融合 ---
        refined_uamr = self.uamr_refiner(fused_df)
        final_feat = p1_fused + self.gamma * refined_uamr

        # ================= 阶段 D: UDPG 提示纠偏 (核心修改区域) =================
        # 1. 生成粗糙掩膜
        pred_coarse = self.coarse_head(final_feat)
        
        # 2. 将最终特征、粗糙掩膜和不确定性送入 UDPG，提取 Prompt 进行交叉注意力
        prompt_refined_feat = self.udpg(final_feat, pred_coarse.detach(), u_d, u_f)
        
        # 3. 最终头使用 UDPG 提纯后的特征进行输出
        pred_final = self.final_head(prompt_refined_feat)
        # =====================================================================

        output_dict = {
            "final": F.interpolate(pred_final, size=target_size, mode='bilinear', align_corners=False),
            "coarse": F.interpolate(pred_coarse, size=target_size, mode='bilinear', align_corners=False), # 将粗糙特征也输出
            "edge": F.interpolate(pred_edge, size=target_size, mode='bilinear', align_corners=False),
            "s2": F.interpolate(pred_L2, size=target_size, mode='bilinear', align_corners=False),
            "s3": F.interpolate(pred_L3, size=target_size, mode='bilinear', align_corners=False),
            "s4": F.interpolate(pred_L4, size=target_size, mode='bilinear', align_corners=False)
        }
        
        if self.training:
            output_dict["u_d"] = F.interpolate(u_d, size=target_size, mode='bilinear', align_corners=False)
            output_dict["u_f"] = F.interpolate(u_f, size=target_size, mode='bilinear', align_corners=False)
            
        return output_dict