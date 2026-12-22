import torch
import torch.nn as nn
from einops import rearrange
from mamba_ssm import Mamba


# ============================================================
# LAGPE: Local and Global Prior Encoding
# ------------------------------------------------------------
# 对应论文: LAGPE。
# 从 Span / H_pol / A / alpha_pol 四张物理先验图出发，
# 导出空间对齐的 local prior (空间先验图) 与
# patch 级 global prior vector (全局先验向量)。
# ============================================================
class LAGPE(nn.Module):
    def __init__(self, phys_channels=4, embed_dim=128):
        super().__init__()
        self.local_encoder = nn.Sequential(
            nn.Conv2d(phys_channels, embed_dim // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(embed_dim // 2, embed_dim, kernel_size=1)
        )
        self.global_encoder = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(phys_channels, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim * 2)
        )

    def forward(self, phys_feat):
        local_prior = self.local_encoder(phys_feat)      # [B, C, H, W]
        global_prior = self.global_encoder(phys_feat)    # [B, 2*C]
        return local_prior, global_prior


# ============================================================
# Spatial FiLM (inside MMASF)
# ------------------------------------------------------------
# 对应论文: MMASF 中 "uses the local prior to guide spatial FiLM
# after each Mamba unit"。
# ============================================================
class SpatialFiLM(nn.Module):
    def __init__(self, dim, reduction=8):
        super().__init__()
        hidden = max(dim // reduction, 16)
        self.prior_encoder = nn.Sequential(
            nn.Conv2d(dim, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, dim * 2, kernel_size=1)
        )
        self.scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, local_prior):
        gamma, beta = self.prior_encoder(local_prior).chunk(2, dim=1)
        alpha = torch.sigmoid(self.scale)
        gamma = alpha * torch.tanh(gamma)
        beta = alpha * torch.tanh(beta)
        return x * (1.0 + gamma) + beta


# ============================================================
# Multi-Scale Tokenizer (inside MMASF)
# ------------------------------------------------------------
# 对应论文: MMASF 中 "tokenizes each patch at multiple scales"。
# ============================================================
class MultiScaleTokenizer(nn.Module):
    def __init__(self, in_channels=9, dim=128, use_ms=True, single_kernel=7):
        super().__init__()
        self.use_ms = use_ms
        self.proj = nn.Conv2d(in_channels, dim, kernel_size=1)
        self.act = nn.GELU()
        if use_ms:
            self.conv3 = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
            self.conv5 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
            self.conv7 = nn.Conv2d(dim, dim, 7, padding=3, groups=dim)
            self.fusion = nn.Sequential(
                nn.Conv2d(dim * 3, dim, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(dim, dim, kernel_size=1)
            )
        else:
            padding = single_kernel // 2
            self.single_conv = nn.Conv2d(dim, dim, single_kernel, padding=padding, groups=dim)

    def forward(self, x):
        x = self.proj(x)
        if self.use_ms:
            f3 = self.act(self.conv3(x))
            f5 = self.act(self.conv5(x))
            f7 = self.act(self.conv7(x))
            self._f3 = f3.detach().cpu()
            self._f5 = f5.detach().cpu()
            self._f7 = f7.detach().cpu()
            self._f3_mean = f3.mean().item()
            self._f3_std = f3.std().item()
            self._f3_norm = f3.norm().item()
            self._f5_mean = f5.mean().item()
            self._f5_std = f5.std().item()
            self._f5_norm = f5.norm().item()
            self._f7_mean = f7.mean().item()
            self._f7_std = f7.std().item()
            self._f7_norm = f7.norm().item()
            concat = torch.cat([f3, f5, f7], dim=1)
            fused = self.fusion(concat)
            self._fused_mean = fused.mean().item()
            self._fused_std = fused.std().item()
            self._fused_norm = fused.norm().item()
        else:
            fused = self.act(self.single_conv(x))
        return fused.flatten(2).transpose(1, 2)


# ============================================================
# MMASF: Multiscale Mamba and Spatial FiLM
# ------------------------------------------------------------
# 对应论文: MMASF。
# 多尺度 tokenization + 若干 Mamba 单元 + 每个 Mamba 单元之后
# 使用 local prior 引导的 Spatial FiLM。
# ============================================================
class MMASF(nn.Module):
    def __init__(self, in_channels=9, dim=128, depth=3, window_size=30,
                 d_state=16, d_conv=3, expand=1, dropout=0., drop_path=0.,
                 use_ms=True, single_kernel=7):
        super().__init__()
        self.dim = dim
        self.tokenizer = MultiScaleTokenizer(
            in_channels=in_channels, dim=dim,
            use_ms=use_ms, single_kernel=single_kernel
        )
        self.tokenizer_norm = nn.LayerNorm(dim)
        self.pos_embed = nn.Parameter(torch.randn(1, window_size * window_size, dim) * 0.02)

        self.depth = depth
        self.mamba_layers = nn.ModuleList([
            Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)
            for _ in range(depth)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(depth)])
        self.dropouts = nn.ModuleList([
            nn.Dropout(dropout) if dropout > 0 else nn.Identity() for _ in range(depth)
        ])
        self.spatial_films = nn.ModuleList([
            SpatialFiLM(dim) for _ in range(depth)
        ])
        self.final_norm = nn.LayerNorm(dim)
        self.final_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, img, local_prior):
        B, _, H, W = img.shape
        x = self.tokenizer(img)
        x = self.tokenizer_norm(x)
        self._token_mean = x.mean().item()
        self._token_std = x.std().item()
        self._token_norm = x.norm().item()

        pos = self.pos_embed
        if pos.shape[1] != x.shape[1]:
            pos = pos.permute(0, 2, 1).reshape(1, -1, int(pos.shape[1] ** 0.5), -1)
            pos = nn.functional.interpolate(pos, size=(H, W), mode='bilinear', align_corners=False)
            pos = pos.flatten(2).permute(0, 2, 1)
        x = x + pos

        for i in range(self.depth):
            shortcut = x
            x = self.norms[i](x)
            with torch.cuda.amp.autocast(enabled=False):
                x = self.mamba_layers[i](x.float())
            x_2d = x.transpose(1, 2).reshape(B, -1, H, W)
            x_2d = self.spatial_films[i](x_2d, local_prior)
            x = x_2d.flatten(2).transpose(1, 2)
            x = self.dropouts[i](x)
            x = shortcut + x

        x = self.final_norm(x)
        x = self.final_dropout(x)
        return x, H, W


# ============================================================
# EOCG: Encoder Output Channel Gating
# ------------------------------------------------------------
# 对应论文: EOCG。
# 使用 global prior vector 与 pooled token features
# 重加权 encoder 输出通道。
# ============================================================
class EOCG(nn.Module):
    def __init__(self, dim, reduction=4):
        super().__init__()
        hidden = max(dim // reduction, 16)
        self.feature_gate = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim)
        )
        # 接收 LAGPE 输出的 patch 级 global prior vector
        self.prior_gate = nn.Sequential(
            nn.Linear(dim * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim)
        )
        # 初始 -2.2 -> sigmoid(-2.2) ≈ 0.1
        self.gate_scale = nn.Parameter(torch.tensor(-2.2))

    def forward(self, x, global_prior):
        x_pool = x.mean(dim=1)                     # [B, dim]
        feature_gate = self.feature_gate(x_pool)   # [B, dim]
        prior_gate = self.prior_gate(global_prior) # [B, dim]
        gate = torch.sigmoid(feature_gate + prior_gate)
        alpha = torch.sigmoid(self.gate_scale)
        return x * (1.0 + alpha * gate.unsqueeze(1))


class EOCGBlock(nn.Module):
    def __init__(self, dim, use_eocg=True):
        super().__init__()
        self.use_eocg = use_eocg
        self.gate = EOCG(dim) if use_eocg else nn.Identity()

    def forward(self, x, global_prior):
        if self.use_eocg:
            x = self.gate(x, global_prior)
        return x


# ============================================================
# SGARR: Spatial Gating and Residual Refinement
# ------------------------------------------------------------
# 对应论文: SGARR。
# 用 prior maps 对恢复后特征网格上的残差更新做空间门控，
# 然后进行分类。
# ============================================================
class SGARR(nn.Module):
    def __init__(self, dim, num_classes, use_sgarr=True):
        super().__init__()
        self.use_sgarr = use_sgarr
        if use_sgarr:
            self.refine_conv = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
            self.gate_conv = nn.Conv2d(4, 1, kernel_size=1)
            self.res_scale = nn.Parameter(torch.tensor(-2.0))
        self.head = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(dim, num_classes)

        self._last_residual_norm = 0.0
        self._last_x_norm = 0.0
        self._last_scaled_residual_norm = 0.0
        self._last_res_ratio = 0.0
        self._last_gate_mean = 0.0
        self._last_scale = 0.0

    def forward(self, x, prior_maps):
        B, L, C = x.shape
        H = W = int(L ** 0.5)
        x_2d = x.transpose(1, 2).reshape(B, C, H, W)

        if self.use_sgarr:
            gate = torch.sigmoid(self.gate_conv(prior_maps))
            refine = self.refine_conv(x_2d)
            residual = refine * gate

            with torch.no_grad():
                x_norm = x_2d.norm()
                res_norm = residual.norm()
                scale = 0.2 * torch.sigmoid(self.res_scale)
                scaled_res_norm = (scale * residual).norm()
                ratio = scaled_res_norm / (x_norm + 1e-8)

                self._last_x_norm = x_norm.item()
                self._last_residual_norm = res_norm.item()
                self._last_scaled_residual_norm = scaled_res_norm.item()
                self._last_res_ratio = ratio.item()
                self._last_gate_mean = gate.mean().item()
                self._last_scale = scale.item()

            x_2d = x_2d + scale * residual

        feat = self.head(x_2d).flatten(1)
        self.extracted_features = feat.detach().cpu()
        return self.fc(feat)


# ============================================================
# DuPolM: Dual-Prior Polarimetric Mamba
# ------------------------------------------------------------
# 对应论文: DuPolM。
# 流程:
#   1) LAGPE -> local prior map + patch-level global prior vector
#   2) MMASF -> 多尺度 Mamba + 每单元 Spatial FiLM (由 local prior 引导)
#   3) EOCG  -> 用 global prior + pooled tokens 重加权 encoder 输出通道
#   4) SGARR -> 用 prior maps 做空间门控的残差精化, 再分类
# ============================================================
class DuPolM(nn.Module):
    def __init__(self, num_classes, in_channels=9, dim=128, depth=3,
                 d_state=8, d_conv=3, expand=1, dropout=0.1, drop_path=0.0,
                 use_ms=True, use_eocg=True, use_lagpe=False,
                 use_sgarr=True, window_size=30, single_kernel=7, **kwargs):
        super().__init__()
        self.dim = dim
        self.use_lagpe = use_lagpe
        self.use_sgarr = use_sgarr

        self.lagpe = LAGPE(phys_channels=4, embed_dim=dim) if use_lagpe else None

        self.mmasf = MMASF(
            in_channels=in_channels, dim=dim, depth=depth,
            window_size=window_size, d_state=d_state, d_conv=d_conv,
            expand=expand, dropout=dropout, drop_path=drop_path,
            use_ms=use_ms, single_kernel=single_kernel
        )

        self.eocg = EOCGBlock(dim, use_eocg=use_eocg and use_lagpe)
        self.sgarr = SGARR(dim, num_classes, use_sgarr=use_sgarr and use_lagpe)

    def forward(self, img, phys_feat=None):
        B, _, H, W = img.shape

        if self.use_lagpe and phys_feat is not None:
            local_prior, global_prior = self.lagpe(phys_feat)
            self._last_local_prior = local_prior.detach().cpu()
        else:
            local_prior = torch.zeros(B, self.dim, H, W, device=img.device)
            global_prior = torch.zeros(B, self.dim * 2, device=img.device)
            phys_feat = torch.zeros(B, 4, H, W, device=img.device)
            self._last_local_prior = local_prior.detach().cpu()

        x, H, W = self.mmasf(img, local_prior)
        x = self.eocg(x, global_prior)
        out = self.sgarr(x, phys_feat)
        return out