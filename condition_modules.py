import torch
import torch.nn as nn


class EncoderTemporalAdapter(nn.Module):
    """
    Temporal adapter for the encoder.
    - 1D depthwise convolution for temporal modeling
    - keeps spatial dimensions independent
    - identity initialization for training stability
    """

    def __init__(self, dim, kernel_size=3):
        """
        Args:
            dim: feature dimension
            kernel_size: convolution kernel size, default 3
        """
        super().__init__()

        # Depthwise conv: each channel modeled independently along time
        self.conv = nn.Conv1d(
            dim, dim,
            kernel_size,
            padding=kernel_size//2,
            groups=dim,  # depthwise separable
            bias=True
        )

        self._init_weights()

    def _init_weights(self):
        """Identity init: only the center weight is 1, the rest are 0."""
        nn.init.constant_(self.conv.weight, 0)

        # Set center tap to 1 for an identity mapping
        mid_idx = self.conv.kernel_size[0] // 2
        with torch.no_grad():
            self.conv.weight[:, 0, mid_idx] = 1.0

        if self.conv.bias is not None:
            nn.init.constant_(self.conv.bias, 0)

    def forward(self, x, T):
        """
        Args:
            x: [B, N, C] input feature sequence
            T: temporal size
        Returns:
            [B, N, C] temporally modeled features
        """
        B, N, C = x.shape

        # Fall back to identity when N is not divisible by T
        if N % T != 0:
            return x

        S = N // T  # spatial tokens per frame

        # Reshape and reorder: [B, T, S, C] -> [B, S, C, T] -> [B*S, C, T]
        x = x.view(B, T, S, C).permute(0, 2, 3, 1).reshape(B * S, C, T)

        # Temporal convolution
        x = self.conv(x)  # [B*S, C, T]

        # Restore shape: [B*S, C, T] -> [B, S, C, T] -> [B, T, S, C] -> [B, N, C]
        x = x.reshape(B, S, C, T).permute(0, 3, 1, 2).reshape(B, N, C)

        return x


class ConditionConstructionLayer(nn.Module):
    """
    Condition Construction Layer (CCL).

    It performs Feature Restore: projected visible tokens are scattered back to
    their original positions, while masked positions are filled with a learnable
    mask token plus positional embedding. The output keeps the same dense token
    layout as the decoder denoising sequence.
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x_vis, mask_token, pos_embed, mask):
        """
        Args:
            x_vis: [B, N_vis, C] projected visible encoder features.
            mask_token: [1, 1, C] learnable placeholder for missing positions.
            pos_embed: [1, N, C] full positional embedding.
            mask: [B, N], True means masked/missing token.
        Returns:
            [B, N, C] feature-restored dense condition sequence.
        """
        B, _, C = x_vis.shape
        if C != self.dim:
            raise ValueError(
                f"CCL Error: feature dim {C} does not match layer dim {self.dim}"
            )

        mask = mask.to(device=x_vis.device, dtype=torch.bool)
        N = pos_embed.shape[1]
        if mask.shape != (B, N):
            raise ValueError(
                f"CCL Error: mask shape {tuple(mask.shape)} does not match {(B, N)}"
            )

        full_pos_embed = pos_embed.expand(B, -1, -1).type_as(x_vis).to(x_vis.device)
        pos_emd_vis = full_pos_embed[~mask].reshape(B, -1, C)
        pos_emd_mask = full_pos_embed[mask].reshape(B, -1, C)

        if pos_emd_vis.shape[1] != x_vis.shape[1]:
            raise ValueError(
                f"CCL Error: visible token count {x_vis.shape[1]} does not match "
                f"mask visible count {pos_emd_vis.shape[1]}"
            )

        x_full = torch.zeros_like(full_pos_embed)
        x_full[~mask] = (x_vis + pos_emd_vis).flatten(0, 1)
        x_full[mask] = (mask_token.type_as(x_vis) + pos_emd_mask).flatten(0, 1)
        return x_full


class VisibleMemoryOnly(nn.Module):
    """
    Visible Memory Only condition ablation.

    It discards the feature-restored dense condition and exposes only the
    projected visible-token memory to the diffusion decoder. Decoder queries
    remain dense; only cross-attention K/V become sparse visible tokens.

    The signature keeps compatibility with the older bridge-style call:
    module(x_full, x_vis_mem=x_vis_mem, T=T, mask=mask).
    """

    def forward(self, x=None, x_vis_mem=None, T=None, mask=None):
        if x_vis_mem is None:
            return x
        return x_vis_mem
