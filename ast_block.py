import torch
import torch.nn as nn
from layers import Mlp, Attention, DropPath
from condition_modules import EncoderTemporalAdapter


# === Encoder Block ===

class AstBlock(nn.Module):  # Adaptive Spatio-Temporal Block
    """
    Adaptive encoder block.
    - combines spatial attention with a temporal adapter
    - processes spatial and temporal features in parallel
    - supports a learnable adapter scale
    """

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None,
                 drop=0., attn_drop=0., drop_path=0., act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm, init_values=None):
        """
        Args:
            dim: feature dimension
            num_heads: number of attention heads
            mlp_ratio: MLP hidden ratio
            qkv_bias: enable QKV bias
            qk_scale: QK scaling
            drop: dropout rate
            attn_drop: attention dropout rate
            drop_path: stochastic depth rate
            act_layer: activation layer
            norm_layer: normalization layer
            init_values: optional init value
        """
        super().__init__()

        # Spatial attention branch
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
            attn_drop=attn_drop, proj_drop=drop
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        # MLP branch
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=drop
        )

        # Temporal adapter branch
        self.temporal_adapter = EncoderTemporalAdapter(dim)
        self.norm_t = norm_layer(dim)
        self.scale_t = nn.Parameter(torch.ones(dim) * 0.2)  # learnable scale

    def forward(self, x, T, mask=None):
        """
        Args:
            x: [B, N, C] input feature sequence
            T: temporal size
            mask: [B, N_full] optional, True marks masked tokens
        Returns:
            [B, N, C] processed feature sequence
        """
        # Spatial attention branch
        x_norm = self.norm1(x)
        x_s = self.attn(x_norm)

        # Temporal adapter branch
        x_norm_t = self.norm_t(x)
        if mask is not None:
            B, N_vis, C = x_norm_t.shape
            x_full = x_norm_t.new_zeros(B, mask.shape[1], C)
            x_full[~mask] = x_norm_t.flatten(0, 1)
            x_full_t = self.temporal_adapter(x_full, T=T) - x_full
            x_t = x_full_t[~mask].reshape(B, N_vis, C)
        else:
            x_t = self.temporal_adapter(x_norm_t, T=T) - x_norm_t  # residual temporal adaptation

        # Parallel fusion: spatial attention + scaled temporal adaptation
        x = x + self.drop_path(x_s + x_t * self.scale_t)

        # MLP
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x
