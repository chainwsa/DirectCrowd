import torch
import torch.nn as nn
import torch.nn.functional as F
from layers import Attention, Mlp, DropPath


def modulate(x, shift, scale):
    """
    AdaLN modulation.
    x: [B, N, C] input features
    shift: [B, C] shift term
    scale: [B, C] scale term
    Returns: modulated features
    """
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class CrossAttention(nn.Module):
    """
    Cross-attention: Query from x, Key/Value from context.
    Uses PyTorch's built-in Flash Attention.
    """
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads

        # Query: from the current input x (noisy patches)
        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        # Key/Value: from encoder features
        self.kv_proj = nn.Linear(dim, dim * 2, bias=qkv_bias)

        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, context):
        """
        Args:
            x: [B, N, C] - noisy patches (produce Query)
            context: [B, L, C] - encoder features (produce Key/Value)
        """
        B, N, C = x.shape
        M = context.shape[1]
        head_dim = C // self.num_heads

        # 1. Query [B, Heads, N, HeadDim]
        q = self.q_proj(x).reshape(B, N, self.num_heads, head_dim).permute(0, 2, 1, 3).contiguous()

        # 2. Key & Value [B, Heads, M, HeadDim]; use chunk to avoid head mixups
        kv = self.kv_proj(context) # [B, M, 2*C]
        k, v = kv.chunk(2, dim=-1) # [B, M, C], [B, M, C]

        k = k.reshape(B, M, self.num_heads, head_dim).permute(0, 2, 1, 3).contiguous()
        v = v.reshape(B, M, self.num_heads, head_dim).permute(0, 2, 1, 3).contiguous()

        # 3. Flash Attention
        x = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_drop if self.training else 0.0,
            is_causal=False
        )

        # 4. Output Projection
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class DirectBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0., drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()

        # 1. Self-attention (models correlations within the noise)
        self.norm1 = norm_layer(dim, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)

        # 2. Cross-attention
        self.norm2 = norm_layer(dim, elementwise_affine=False, eps=1e-6)
        self.cross_attn = CrossAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)

        # 3. MLP
        self.norm3 = norm_layer(dim, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        # AdaLN modulation from time_emb.
        # 9 * dim: three sub-blocks (SA, CA, MLP), each needing (shift, scale, gate)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 9 * dim, bias=True)
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x, c, context):
        """
        x: Noisy Patches [B, N, C]
        c: Time Embedding [B, C]
        context: Encoder Features [B, N, C] (Key/Value for cross-attention)
        """
        # Split into the 9 modulation parameters
        (
            shift_msa, scale_msa, gate_msa,
            shift_cross, scale_cross, gate_cross,
            shift_mlp, scale_mlp, gate_mlp
        ) = self.adaLN_modulation(c).chunk(9, dim=1)

        # Block 1: Self-Attention
        x_norm = self.norm1(x)
        x_modulated = modulate(x_norm, shift_msa, scale_msa)
        attn_out = self.attn(x_modulated)
        x = x + gate_msa.unsqueeze(1) * self.drop_path(attn_out)

        # Block 2: Cross-attention with AdaLN gating.
        # Decoder queries attend to encoder Key/Value:
        # x = x + gate_cross * CrossAttn(x, context)
        x_norm = self.norm2(x)
        x_modulated = modulate(x_norm, shift_cross, scale_cross)
        cross_out = self.cross_attn(x_modulated, context)
        x = x + gate_cross.unsqueeze(1) * self.drop_path(cross_out)

        # Block 3: MLP
        x_norm = self.norm3(x)
        x_modulated = modulate(x_norm, shift_mlp, scale_mlp)
        mlp_out = self.mlp(x_modulated)
        x = x + gate_mlp.unsqueeze(1) * self.drop_path(mlp_out)

        return x


# Backward-compatible alias for older imports/checkpoints.
DiTBlock = DirectBlock


class FinalLayer(nn.Module):
    """
    Final DiT layer, also using AdaLN modulation.
    """
    def __init__(self, dim, patch_dim):
        super().__init__()
        self.norm_final = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(dim, patch_dim, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 2 * dim, bias=True)  # shift, scale
        )

    def forward(self, x, c):
        """
        Args:
            x: [B, N, C] input features
            c: [B, C] condition vector

        Returns:
            [B, N, patch_dim] output
        """
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x
