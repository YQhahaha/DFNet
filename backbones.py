import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import timm
import sys
import math

# --- 1. 标准 LoRA 层 ---
class LoRALinear(nn.Module):
    def __init__(self, linear_layer, r=32, alpha=16, dropout=0.05):
        super().__init__()
        self.in_features = linear_layer.in_features
        self.out_features = linear_layer.out_features
        self.weight = linear_layer.weight
        self.bias = linear_layer.bias
        
        # 冻结原始参数
        self.weight.requires_grad = False
        if self.bias is not None:
            self.bias.requires_grad = False
            
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        self.dropout = nn.Dropout(p=dropout)
        
        # LoRA 矩阵
        self.lora_A = nn.Parameter(torch.zeros(r, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, r))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        result = F.linear(x, self.weight, self.bias)
        result += (self.dropout(x) @ self.lora_A.transpose(0, 1) @ self.lora_B.transpose(0, 1)) * self.scaling
        return result

# --- 2. 深度分支 ---
class Res2NetBackbone(nn.Module):
    def __init__(self, model_name='res2net50_26w_4s'):
        super().__init__()
        self.model = timm.create_model(model_name, pretrained=False, features_only=True, out_indices=(1, 2, 3, 4))
        path = './pretrained/res2net50.bin'
        if os.path.exists(path):
            self.model.load_state_dict(torch.load(path, map_location='cpu'), strict=False)

    def forward(self, x):
        return self.model(x)

# --- 3. SAM 2 Backbone (LoRA版) ---
sam2_root = "/home/dell/LZM/sam2" # 请确保路径正确
if sam2_root not in sys.path:
    sys.path.append(sam2_root)

try:
    from sam2.modeling.backbones.hieradet import Hiera
    print("✅ Successfully imported Hiera.")
except ImportError as e:
    print(f"❌ Error: {e}")
    Hiera = None

class SAM2Backbone(nn.Module):
    def __init__(self, model_size='large', lora_r=32):
        super().__init__()
        
        if Hiera is None: raise ImportError("Install SAM 2 dependencies.")

        if model_size == 'large':
            hiera_args = dict(embed_dim=144, num_heads=2, stages=[2, 6, 36, 4],
                              global_att_blocks=[23, 33, 43], window_pos_embed_bkg_spatial_size=[7, 7])
            ckpt_path = "./pretrained/sam2_hiera_large.pt"
            # SAM 2 Large 原生输出通道数 (无Adapter调整)
            self.embed_dims = [144, 288, 576, 1152]
        else:
            raise ValueError(f"Unknown size: {model_size}")

        print(f"🚀 [Backbone] Building SAM 2 ({model_size}) + LoRA (r={lora_r})...")
        self.model = Hiera(**hiera_args)
        
        if os.path.exists(ckpt_path):
            state_dict = torch.load(ckpt_path, map_location="cpu").get("model", {})
            prefix = "image_encoder.trunk."
            new_state_dict = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
            self.model.load_state_dict(new_state_dict, strict=True)
            print("    -> Weights loaded.")
        
        # 冻结参数并注入 LoRA
        for param in self.model.parameters(): param.requires_grad = False
        self._inject_lora(self.model, lora_r)

    def _inject_lora(self, model, r):
        for name, module in model.named_children():
            if isinstance(module, nn.Linear):
                if "q" in name or "v" in name or "proj" in name:
                    if "head" not in name:
                        setattr(model, name, LoRALinear(module, r=r, alpha=2*r, dropout=0.1))
            else:
                self._inject_lora(module, r)

    def forward(self, x):
        return self.model(x)

class DualBackboneWithSAM2(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb_net = SAM2Backbone(model_size='large', lora_r=32)
        self.depth_net = Res2NetBackbone()
        
    def forward(self, rgb, depth):
        rgb_feats = self.rgb_net(rgb)
        if depth.shape[1] == 1: depth = depth.repeat(1, 3, 1, 1)
        depth_feats = self.depth_net(depth)
        return rgb_feats, depth_feats