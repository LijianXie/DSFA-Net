"""
Spatial-Frequency Collaborative Decoupling and Adaptive Gating Network (DSFANet)
for High-Resolution Remote Sensing Image Semantic Segmentation.
"""

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import DropPath, to_2tuple


# ==============================================================================
# Part 1: Dual-Domain Core Modules (LightLKA, Global Filter, SCAG)
# ==============================================================================

class LightLKA(nn.Module):
    """
    Lightweight Large Kernel Attention (LightLKA) module (Section III-C).
    Decomposes large-kernel convolution into a depth-wise dilated convolution
    (DW-D-Conv) followed by a point-wise convolution (PW-Conv).
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=7, padding=9, groups=dim, dilation=3)
        self.pw = nn.Conv2d(dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.pw(self.dw(x))


class GlobalFilter(nn.Module):
    """
    2D-FFT-based Global Filter module (Section III-D).
    Modulates spatial features in the complex frequency domain with O(N log N)
    complexity via a learnable global complex weight matrix.
    """

    def __init__(self, dim: int, h: int, w: int):
        super().__init__()
        self.complex_weight = nn.Parameter(
            torch.randn(dim, h, w // 2 + 1, 2, dtype=torch.float32) * 0.02
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x_freq = torch.fft.rfft2(x, dim=(2, 3), norm='ortho')
        weight = torch.view_as_complex(self.complex_weight)
        x_freq = x_freq * weight.unsqueeze(0)
        return torch.fft.irfft2(x_freq, s=(H, W), dim=(2, 3), norm='ortho')


class SCAG(nn.Module):
    """
    Scene-Context-Aware Gating (SCAG) module (Section III-E).
    Aggregates global channel-wise statistics to generate two independent
    Sigmoid gating scalars (alpha, beta) for adaptive spatial-frequency fusion.
    """

    def __init__(self, dim: int, reduction: int = 16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(dim, dim // reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // reduction, 2, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor):
        w = self.pool(x)
        w = self.fc(w).flatten(1)
        alpha, beta = w[:, 0:1], w[:, 1:2]
        return alpha, beta


# ==============================================================================
# Part 2: Dual-Branch Hybrid Encoder (CNN Spatial Branch & GSS Branch)
# ==============================================================================

class CNNSpatialBranch(nn.Module):
    """
    Hierarchical CNN Spatial Branch (Section III-B-1).
    Captures multi-scale local high-frequency geometric priors across three
    downsampling stages with channels [64, 128, 256].
    """

    def __init__(self, in_chans: int = 3, base_chans: int = 64):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(
                    in_chans if i == 0 else base_chans * (2 ** (i - 1)),
                    base_chans * (2 ** i),
                    kernel_size=3,
                    padding=1
                ),
                nn.BatchNorm2d(base_chans * (2 ** i)),
                nn.ReLU(inplace=True),
                LightLKA(base_chans * (2 ** i)),
                nn.MaxPool2d(kernel_size=2)
            ) for i in range(3)
        ])

    def forward(self, x: torch.Tensor):
        skips = []
        for layer in self.layers:
            x = layer(x)
            skips.append(x)
        # Returned from deep to shallow: [256 (H/8), 128 (H/4), 64 (H/2)]
        return skips[::-1]


class PatchEmbedding(nn.Module):
    """
    Non-overlapping Patch Embedding layer for the GSS branch (Section III-B-2).
    """

    def __init__(self, img_size: int = 256, patch_size: int = 16, in_chans: int = 3, embed_dim: int = 192):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.BatchNorm2d(embed_dim)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = self.norm(x)
        return self.act(x)


class GSSBlock(nn.Module):
    """
    Dual-Domain Global Spectral-Spatial (GSS) Block (Section III-B-2).
    Replaces quadratic self-attention with parallel spatial (LightLKA) and
    frequency (GlobalFilter) streams fused dynamically via SCAG.
    """

    def __init__(self, dim: int, mlp_ratio: float = 2.0, drop_path: float = 0.0, h: int = 16, w: int = 16):
        super().__init__()
        self.norm = nn.BatchNorm2d(dim)
        self.lka = LightLKA(dim)
        self.gf = GlobalFilter(dim, h, w)
        self.scag = SCAG(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Conv2d(hidden_dim, dim, kernel_size=1),
            nn.Dropout(0.1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm(x)
        f_spa = self.lka(y)
        f_freq = self.gf(y)
        alpha, beta = self.scag(y)

        dual_out = alpha.unsqueeze(-1).unsqueeze(-1) * f_spa + beta.unsqueeze(-1).unsqueeze(-1) * f_freq
        x = x + self.drop_path(dual_out)
        x = x + self.drop_path(self.mlp(self.norm(x)))
        return x


# ==============================================================================
# Part 3: Progressive Attention-Guided Decoder (PixelShuffle & AFB)
# ==============================================================================

def l2_norm(x: torch.Tensor) -> torch.Tensor:
    return torch.einsum("bcn, bn->bcn", x, 1.0 / (torch.norm(x, p=2, dim=-2) + 1e-6))


class LinearAttention(nn.Module):
    """
    Linear-Complexity O(N) Self-Attention module used inside AFB (Section III-F).
    Computes the Global Context Descriptor (K^T * V) prior to multiplying by Q,
    with L2 normalization and a learnable scaling factor gamma initialized to 0.
    """

    def __init__(self, in_channels: int, key_channels: int = None, scale: int = 8):
        super().__init__()
        self.scale = scale
        self.in_channels = in_channels
        self.key_channels = key_channels if key_channels is not None else in_channels // scale

        self.query_conv = nn.Conv2d(in_channels, self.key_channels, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels, self.key_channels, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        N = H * W

        Q = self.query_conv(x).view(B, -1, N)  # [B, C', N]
        K = self.key_conv(x).view(B, -1, N)    # [B, C', N]
        V = self.value_conv(x).view(B, -1, N)  # [B, C, N]

        Q = l2_norm(Q).permute(0, 2, 1)        # [B, N, C']
        K = l2_norm(K)                         # [B, C', N]

        # Global Context Descriptor: K^T * V -> [B, C', C]
        global_context = torch.einsum('bcn, bdn -> bcd', K, V)
        # Attention output: Q * global_context -> [B, N, C]
        out = torch.einsum('bnc, bcd -> bnd', Q, global_context)
        out = out.permute(0, 2, 1).view(B, C, H, W)

        return self.gamma * out + x


class AttentionFusionBlock(nn.Module):
    """
    Attention Fusion Block (AFB) (Section III-F).
    Aligns deep upsampled features and shallow CNN skip features via 1x1 projections,
    fuses them via a 3x3 convolution, and refines representations with LinearAttention.
    """

    def __init__(self, skip_channels: int, up_channels: int, out_channels: int):
        super().__init__()
        self.skip_proj = nn.Sequential(
            nn.Conv2d(skip_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.up_proj = nn.Sequential(
            nn.Conv2d(up_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.fusion = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            LinearAttention(out_channels, scale=8)
        )

    def forward(self, skip: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        skip = self.skip_proj(skip)
        up = self.up_proj(up)

        if skip.shape[2:] != up.shape[2:]:
            up = F.interpolate(up, size=skip.shape[2:], mode='bilinear', align_corners=False)

        x = torch.cat([skip, up], dim=1)
        return self.fusion(x)


class PixelShuffleUpsample(nn.Module):
    """
    Sub-pixel Upsampling block using PixelShuffle to avoid checkerboard artifacts (Section III-F).
    """

    def __init__(self, in_channels: int, out_channels: int, scale: int = 2):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels * (scale ** 2), kernel_size=1)
        self.ps = nn.PixelShuffle(scale)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.ps(self.conv(x))))


# ==============================================================================
# Part 4: DSFANet Overall Architecture
# ==============================================================================

class DSFANet(nn.Module):
    """
    Dual Spatial-Frequency Attention Network (DSFANet).

    Args:
        img_size (int or tuple): Input image resolution. Default: 256.
        patch_size (int): Patch size for the GSS branch. Default: 16.
        in_chans (int): Number of input image channels. Default: 3.
        num_classes (int): Number of semantic segmentation classes. Default: 6.
        embed_dim (int): Feature embedding dimension C_trans in the GSS branch. Default: 192.
        depth (int): Number of GSS blocks L. Default: 4.
        mlp_ratio (float): Expansion ratio of MLP hidden dimension. Default: 2.0.
        drop_path_rate (float): Stochastic depth rate. Default: 0.1.
    """

    def __init__(
        self,
        img_size: int = 256,
        patch_size: int = 16,
        in_chans: int = 3,
        num_classes: int = 6,
        embed_dim: int = 192,
        depth: int = 4,
        mlp_ratio: float = 2.0,
        drop_path_rate: float = 0.1
    ):
        super().__init__()
        self.img_size = to_2tuple(img_size)
        h, w = self.img_size[0] // patch_size, self.img_size[1] // patch_size

        # 1. Dual-Branch Hybrid Encoder
        self.cnn_branch = CNNSpatialBranch(in_chans=in_chans, base_chans=64)
        self.patch_embed = PatchEmbedding(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim
        )
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.gss_blocks = nn.ModuleList([
            GSSBlock(dim=embed_dim, mlp_ratio=mlp_ratio, drop_path=dpr[i], h=h, w=w)
            for i in range(depth)
        ])

        # 2. Global Context Injection (Residual macro-context pooling)
        self.global_context_injection = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True)
        )

        # 3. Progressive Attention-Guided Decoder
        self.up1 = PixelShuffleUpsample(embed_dim, 128)
        self.up2 = PixelShuffleUpsample(128, 64)
        self.up3 = PixelShuffleUpsample(64, 64)
        self.up4 = PixelShuffleUpsample(64, 64)

        skip_channels = [256, 128, 64]
        self.afb1 = AttentionFusionBlock(skip_channels=skip_channels[0], up_channels=128, out_channels=128)
        self.afb2 = AttentionFusionBlock(skip_channels=skip_channels[1], up_channels=64, out_channels=64)
        self.afb3 = AttentionFusionBlock(skip_channels=skip_channels[2], up_channels=64, out_channels=64)

        # 4. Prediction Heads (Main Head + Asymmetric Deep Supervision Aux Heads)
        self.main_head = nn.Conv2d(64, num_classes, kernel_size=1)
        self.aux_head1 = nn.Conv2d(128, num_classes, kernel_size=1)  # Attached to AFB_1
        self.aux_head2 = nn.Conv2d(64, num_classes, kernel_size=1)   # Attached to AFB_2

    def forward(self, x: torch.Tensor):
        B, _, H, W = x.shape

        # --- Phase 1: Dual-Branch Hybrid Encoding ---
        # CNN Spatial Branch: [256 (H/8), 128 (H/4), 64 (H/2)]
        cnn_skips = self.cnn_branch(x)

        # Dual-Domain Global Spectral-Spatial (GSS) Branch: [B, 192, H/16, W/16]
        x_gss = self.patch_embed(x)
        for blk in self.gss_blocks:
            x_gss = blk(x_gss)

        # Residual Global Context Injection
        x_gss = x_gss + self.global_context_injection(x_gss)

        # --- Phase 2: Progressive Attention-Guided Decoding ---
        # Stage 1: H/16 -> H/8
        g = self.up1(x_gss)
        g = self.afb1(cnn_skips[0], g)
        aux1 = self.aux_head1(g) if self.training else None

        # Stage 2: H/8 -> H/4
        g = self.up2(g)
        g = self.afb2(cnn_skips[1], g)
        aux2 = self.aux_head2(g) if self.training else None

        # Stage 3: H/4 -> H/2 (No auxiliary head to preserve sharp spatial boundaries)
        g = self.up3(g)
        g = self.afb3(cnn_skips[2], g)

        # Stage 4: H/2 -> H
        g = self.up4(g)
        main_out = self.main_head(g)

        if self.training:
            aux1_out = F.interpolate(aux1, size=(H, W), mode='bilinear', align_corners=False)
            aux2_out = F.interpolate(aux2, size=(H, W), mode='bilinear', align_corners=False)
            return main_out, aux1_out, aux2_out

        return main_out


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = DSFANet(
        img_size=256,
        patch_size=16,
        in_chans=3,
        num_classes=6,
        embed_dim=192,
        depth=4
    ).to(device)

    # Note: BatchNorm2d after AdaptiveAvgPool2d(1) requires batch_size >= 2 in train mode
    dummy_train = torch.randn(2, 3, 256, 256).to(device)
    dummy_eval = torch.randn(1, 3, 256, 256).to(device)

    # 1. Verify output shapes in Train & Eval modes
    model.train()
    main_out, aux1_out, aux2_out = model(dummy_train)
    print("[Train Mode - Deep Supervision ON]")
    print(f"  Main Output: {main_out.shape}")
    print(f"  Aux1 Output: {aux1_out.shape}")
    print(f"  Aux2 Output: {aux2_out.shape}")

