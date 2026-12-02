# Standard Library
from functools import partial
import math

# Third Party Library
import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
from timm.models.layers import trunc_normal_ as __call_trunc_normal_
from einops import rearrange

# First Party Library
from layers import Block, PatchEmbed, get_sinusoid_encoding_table
from ast_block import AstBlock
from dit_block import DirectBlock, FinalLayer
from condition_modules import ConditionConstructionLayer


def trunc_normal_(tensor, mean=0.0, std=1.0):
    __call_trunc_normal_(tensor, mean=mean, std=std, a=-std, b=std)


# Timestep encoding (sinusoidal positional embedding)
class SinusoidalPosEmbed(nn.Module):
    def __init__(self, dim, theta=10000):
        super().__init__()
        self.dim = dim
        self.theta = theta

    def forward(self, x):
        # x: [B] (time steps)
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(self.theta) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class ASTformer(nn.Module):  # Adaptive Spatio-Temporal Transformer
    """Vision Transformer with support for patch or hybrid CNN input stage"""
    def __init__(self, **kwargs):
        super().__init__()

        self.num_classes = kwargs.get('num_classes', 0)
        self.embed_dim = kwargs.get('embed_dim', 768)
        self.tubelet_size = kwargs.get('tubelet_size', 2)


        self.patch_embed = PatchEmbed(
            img_size=kwargs.get('img_size', 224),
            patch_size=kwargs.get('patch_size', 16),
            in_chans=kwargs.get('in_chans', 3),
            embed_dim=self.embed_dim,
            num_frames=kwargs.get('num_frames', 16),
            tubelet_size=self.tubelet_size,
        )
        num_patches = self.patch_embed.num_patches
        self.use_checkpoint = kwargs.get('use_checkpoint', False)

        # Pos Embed
        if kwargs.get('use_learnable_pos_emb', False):
            self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, self.embed_dim))
        else:
            self.pos_embed = get_sinusoid_encoding_table(num_patches, self.embed_dim)

        depth = kwargs.get('depth', 12)
        dpr = [x.item() for x in torch.linspace(0, kwargs.get('drop_path_rate', 0.), depth)]

        self.blocks = nn.ModuleList([
            AstBlock(
                dim=self.embed_dim,
                num_heads=kwargs.get('num_heads', 12),
                mlp_ratio=kwargs.get('mlp_ratio', 4.),
                qkv_bias=kwargs.get('qkv_bias', False),
                qk_scale=kwargs.get('qk_scale', None),
                drop=kwargs.get('drop_rate', 0.),
                attn_drop=kwargs.get('attn_drop_rate', 0.),
                    drop_path=dpr[i],
                norm_layer=kwargs.get('norm_layer', nn.LayerNorm),
                init_values=kwargs.get('init_values', None),
                )
                for i in range(depth)
        ])
        self.norm = kwargs.get('norm_layer', nn.LayerNorm)(self.embed_dim)
        self.head = nn.Identity()  # encoder needs no head

        if kwargs.get('use_learnable_pos_emb', False):
            trunc_normal_(self.pos_embed, std=0.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x, mask):
        _, _, T_raw, _, _ = x.shape
        T_feat = T_raw // self.tubelet_size
        x = self.patch_embed(x)

        if self.pos_embed.shape[1] == x.shape[1] + 1:
            pos_embed = self.pos_embed[:, 1:, :]
        else:
            pos_embed = self.pos_embed
        x = x + pos_embed.type_as(x).to(x.device).clone().detach()

        B, _, C = x.shape
        x_vis = x[~mask].reshape(B, -1, C)

        if self.use_checkpoint:
            for blk in self.blocks:
                def create_custom_forward(module, T_val, mask_val):
                    def custom_forward(x_in): return module(x_in, T=T_val, mask=mask_val)
                    return custom_forward
                x_vis = checkpoint.checkpoint(create_custom_forward(blk, T_feat, mask), x_vis)
        else:
            for blk in self.blocks:
                x_vis = blk(x_vis, T=T_feat, mask=mask)

        x_vis = self.norm(x_vis)
        return x_vis

    def forward(self, x, mask):
        return self.forward_features(x, mask)


#  Direct Decoder (JiT-style Diffusion Decoder)
class DirectDiT(nn.Module):
    """
    JiT (Just image Transformer) style diffusion decoder.
    Input: noisy density + time + condition (encoder features)
    Output: clean density (x-prediction)
    """
    def __init__(
        self,
        patch_size=16,
        in_chans=1, # density map channels
        embed_dim=512,
        depth=8,
        num_heads=8,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        norm_layer=nn.LayerNorm,
        init_values=None,
        num_patches=196,
        tubelet_size=2,
        use_checkpoint=False,
        num_frames=16,
        bottleneck_dim=None, # bottleneck dimension
    ):
        super().__init__()

        # Patch dimension (e.g. 1 * 2 * 16 * 16 = 512)
        self.patch_dim = in_chans * tubelet_size * patch_size**2
        self.embed_dim = embed_dim
        self.use_checkpoint = use_checkpoint
        self.T_feat_default = num_frames // tubelet_size

        # 1. Input projection with optional bottleneck
        if bottleneck_dim is not None and bottleneck_dim > 0:
            print(f"JiT Decoder: using bottleneck embedding (dim={bottleneck_dim})")
            self.input_proj = nn.Sequential(
                nn.Linear(self.patch_dim, bottleneck_dim),
                nn.LayerNorm(bottleneck_dim),
                nn.Linear(bottleneck_dim, embed_dim)
            )
        else:
            self.input_proj = nn.Linear(self.patch_dim, embed_dim)

        # 2. Time embedding
        self.time_embed = SinusoidalPosEmbed(embed_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim)
        )

        # 3. Decoder Transformer Blocks
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            DirectBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[i]
            ) for i in range(depth)
        ])

        # 4. DiT final layer (AdaLN-modulated output head)
        self.final_layer = FinalLayer(dim=embed_dim, patch_dim=self.patch_dim)

        # DiT-specific initialization
        self.apply(self._init_weights)
        self.apply(self._init_dit_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            # Only initialize when LayerNorm has learnable parameters
            if m.elementwise_affine:
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

    def _init_dit_weights(self, m):
        """DiT zero-init so each block starts as an identity mapping."""
        if isinstance(m, DirectBlock):
            # Zero the last AdaLN layer so the block starts as identity
            nn.init.constant_(m.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(m.adaLN_modulation[-1].bias, 0)
        elif isinstance(m, FinalLayer):
            # Zero-init the FinalLayer AdaLN as well
            nn.init.constant_(m.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(m.adaLN_modulation[-1].bias, 0)

    def forward(self, x, t, condition, pos_embed=None):
        """
        DiT-style forward.
        x: [B, N, patch_dim] Noisy Density Patches
        t: [B] Time steps
        condition: [B, N, embed_dim] CCL-restored condition features
        pos_embed: [1, N, embed_dim] Position Embeddings
        """
        # 1. Input projection
        x = self.input_proj(x)  # [B, N, embed_dim]

        # Add positional embedding
        if pos_embed is not None:
            x = x + pos_embed

        # 2. Build condition c for AdaLN.
        # DiT: c = time embedding (no positional information)
        t_emb = self.time_embed(t)  # [B, embed_dim]
        c = self.time_mlp(t_emb)    # [B, embed_dim]

        # 3. Condition is injected only through cross-attention inside the blocks,
        # not added directly to x (a hard add pollutes the noise distribution).

        # 4. DiT blocks (condition passed through)
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x, c, condition)
            else:
                x = blk(x, c, condition)

        # 5. DiT final layer (with AdaLN modulation)
        x_pred = self.final_layer(x, c)  # [B, N, patch_dim]

        return x_pred


# Backward-compatible alias for older imports
JiTDiffusionDecoder = DirectDiT


# Main model: DirectCrowd
class DirectCrowd(nn.Module):
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        encoder_in_chans=3,
        encoder_num_classes=0,
        encoder_embed_dim=768,
        encoder_depth=12,
        encoder_num_heads=12,
        decoder_in_chans=1, # density map has 1 channel
        decoder_num_classes=0, # unused, computed internally
        decoder_embed_dim=512,
        decoder_depth=8,
        decoder_num_heads=8,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        norm_layer=nn.LayerNorm,
        init_values=0.0,
        use_learnable_pos_emb=False,
        use_checkpoint=False,
        num_frames=16,
        tubelet_size=2,
        num_classes=0,
        in_chans=0,
        # Diffusion-related parameters
        bottleneck_dim=None,
        noise_scale=1.0,
        num_sampling_steps=10,
        train_noise_schedule="linear",
        inference_noise_schedule="linear",
        max_density_threshold=12.0, # max density threshold for normalization
        shift_n_div=8, # number of temporal-shift splits
        logit_loc=-0.8,
        logit_scale=0.8,
    ):
        super().__init__()

        # Store noise scale and other diffusion parameters
        self.noise_scale = noise_scale
        self.num_sampling_steps = num_sampling_steps
        self.train_noise_schedule = train_noise_schedule
        self.inference_noise_schedule = inference_noise_schedule
        self.max_density_threshold = max_density_threshold

        # Logit-Normal sampling hyperparameters
        self.loc = logit_loc
        self.scale = logit_scale

        # 1. Encoder
        self.encoder = ASTformer(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=encoder_in_chans,
            num_classes=encoder_num_classes,
            embed_dim=encoder_embed_dim,
            depth=encoder_depth,
            num_heads=encoder_num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            norm_layer=norm_layer,
            init_values=init_values,
            num_frames=num_frames,
            tubelet_size=tubelet_size,
            use_checkpoint=use_checkpoint,
            use_learnable_pos_emb=use_learnable_pos_emb,
        )

        # 2. Decoder (with bottleneck_dim)
        self.decoder = DirectDiT(
            patch_size=patch_size,
            in_chans=decoder_in_chans,
            embed_dim=decoder_embed_dim,
            depth=decoder_depth,
            num_heads=decoder_num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            norm_layer=norm_layer,
            init_values=init_values,
            num_patches=self.encoder.patch_embed.num_patches,
            tubelet_size=tubelet_size,
            use_checkpoint=use_checkpoint,
            num_frames=num_frames,
            bottleneck_dim=bottleneck_dim,
        )

        # Condition Construction Layer: Feature Restore only.
        # Keeps the decoder condition aligned with the full density token sequence
        # without extra concatenation or rewriting of the condition distribution.
        self.condition_construction_layer = ConditionConstructionLayer(
            dim=decoder_embed_dim,
        )

        self.encoder_to_decoder = nn.Linear(encoder_embed_dim, decoder_embed_dim, bias=False)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))

        # Decoder positional embedding (full frame)
        self.pos_embed = get_sinusoid_encoding_table(
            self.encoder.patch_embed.num_patches, decoder_embed_dim
        )

        trunc_normal_(self.mask_token, std=0.02)

        self.patch_size = patch_size
        self.tubelet_size = tubelet_size

        # Diffusion parameters
        self.num_sampling_steps = num_sampling_steps
        self.train_noise_schedule = train_noise_schedule
        self.inference_noise_schedule = inference_noise_schedule
        self.noise_scale = noise_scale

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"pos_embed", "cls_token", "mask_token"}

    def forward_condition_construction(self, x, mask):
        """
        Run Encoder + Feature Restore.
        Returns the full condition features [B, N_total, C_dec].
        """
        # 1. Encoder -> sparse tokens
        x_vis = self.encoder(x, mask) # [B, N_vis, C_e]
        x_vis = self.encoder_to_decoder(x_vis) # [B, N_vis, C_d]
        B, N_vis, C = x_vis.shape

        # 2. Condition Construction Layer: Feature Restore.
        # CCL restores sparse visible tokens into the full condition sequence,
        # aligned with the decoder denoising tokens.
        return self.condition_construction_layer(
            x_vis=x_vis,
            mask_token=self.mask_token,
            pos_embed=self.pos_embed,
            mask=mask,
        ) # [B, N_total, C_d]

    # Helper: linear noising (rectified flow / simple VP style)
    def add_noise(self, x_start, noise, t):
        # Simple linear schedule: z_t = t * x + (1-t) * noise; t normalized to [0, 1]
        t_norm = t.view(-1, 1, 1) / 1000.0
        # JiT predicts x; use a simple linear interpolation here
        return t_norm * x_start + (1 - t_norm) * noise

    def forward(self, x, mask, gt_density=None):
        """
        Forward pass:
        - predict x (pred_x0)
        - output v (pred_v, target_v) for the main loss
        - output weight_factor to dynamically balance the counting loss
        """
        # 1. Encoder forward
        condition = self.forward_condition_construction(x, mask)

        # Prepare positional embedding
        current_pos_embed = self.pos_embed.type_as(x).to(x.device).clone().detach()

        if gt_density is None:
            return self.sample(condition, pos_embed=current_pos_embed)

        # === Training path ===
        B = gt_density.shape[0]
        device = gt_density.device

        # Logit-Normal sampling
        t_logits = torch.randn(B, device=device) * self.scale + self.loc
        t = torch.sigmoid(t_logits)

        # Normalize data
        target_x0 = torch.clamp((gt_density / self.max_density_threshold) - 1.0, min=-1.0, max=1.0)

        # Add noise
        noise = torch.randn_like(target_x0) * self.noise_scale
        t_expand = t.view(-1, 1, 1)
        noisy_input = t_expand * target_x0 + (1 - t_expand) * noise

        # Model prediction (predict x0)
        pred_x0 = self.decoder(noisy_input, t, condition, pos_embed=current_pos_embed)

        # Cast back to float32 to avoid FP16 overflow
        pred_x0 = pred_x0.float()
        target_x0 = target_x0.float()

        # 1. Clipped denominator for numerical stability (JiT uses clamp_min=0.05)
        denom = (1 - t_expand).clamp(min=0.05)

        # 2. v_pred derived from x_pred: v = (x - z) / (1-t)
        pred_v = (pred_x0 - noisy_input) / denom

        # 3. v_target derived from x_target
        target_v = (target_x0 - noisy_input) / denom

        # 4. Dynamic weight factor.
        # V-loss scales X-loss by 1/(1-t)^2, so the counting loss must be scaled
        # by the same factor or it is ignored at high-noise steps.
        # Pass out the batch-average factor.
        weight_factor = (1.0 / (denom ** 2)).mean()

        # Returns: v for main loss, x for count loss, factor to balance the weights
        return pred_v, target_v, pred_x0, target_x0, weight_factor

    @torch.no_grad()
    def sample(self, condition, noise_scale=None, pos_embed=None):
        """
        Heun sampler (second-order predictor-corrector).
        Roughly 2x slower than Euler but far more accurate, yielding sharper head detail.
        """
        B = condition.shape[0]
        N = pos_embed.shape[1] if pos_embed is not None else self.encoder.patch_embed.num_patches
        device = condition.device
        patch_dim = self.decoder.patch_dim

        # 1. Initial noise
        scale = noise_scale if noise_scale is not None else self.noise_scale
        x_t = torch.randn(B, N, patch_dim, device=device) * scale

        # 2. Sampling steps
        num_steps = self.num_sampling_steps
        times = torch.linspace(0, 1, num_steps + 1, device=device)

        for i in range(num_steps):
            t_curr = times[i]
            t_next = times[i+1]
            dt = t_next - t_curr

            # --- Step 1: Euler predictor ---
            t_input = t_curr.expand(B)
            pred_x0 = self.decoder(x_t, t_input, condition, pos_embed=pos_embed)

            # Current velocity v
            denom = (1 - t_curr).clamp(min=1e-5)
            d_curr = (pred_x0 - x_t) / denom

            # Tentative Euler step
            x_next_euler = x_t + d_curr * dt

            # --- Step 2: Heun corrector ---
            # Skip the correction on the last step to avoid division by zero
            if i < num_steps - 1:
                t_next_input = t_next.expand(B)
                pred_x0_next = self.decoder(x_next_euler, t_next_input, condition, pos_embed=pos_embed)

                denom_next = (1 - t_next).clamp(min=1e-5)
                d_next = (pred_x0_next - x_next_euler) / denom_next

                # Average the endpoint velocities for a more accurate step
                d_avg = (d_curr + d_next) / 2.0
                x_t = x_t + d_avg * dt
            else:
                x_t = x_next_euler

        # 3. Denormalize
        x_out = (x_t + 1.0) * self.max_density_threshold
        return torch.clamp(x_out, min=0.0)


def get_model(cfg):
    # Safely read diffusion parameters (in case the config is not updated)
    diff_cfg = getattr(cfg.model, 'diffusion', None)
    bottleneck_dim = getattr(diff_cfg, 'bottleneck_dim', None) if diff_cfg else None
    noise_scale = getattr(diff_cfg, 'noise_scale', 1.0) if diff_cfg else 1.0
    logit_loc = getattr(diff_cfg, 'logit_loc', -0.8) if diff_cfg else -0.8
    logit_scale = getattr(diff_cfg, 'logit_scale', 0.8) if diff_cfg else 0.8

    print(
        f"Diffusion Params: bottleneck_dim={bottleneck_dim}, "
        f"noise_scale={noise_scale}, logit_loc={logit_loc}, logit_scale={logit_scale}"
    )

    if cfg.model.size == "base":
        model = DirectCrowd(
            img_size=cfg.model.input_size,
            patch_size=cfg.model.patch_size,
            in_chans=1,
            tubelet_size=cfg.model.tublet_size,
            num_frames=cfg.dataset.num_frames,
            encoder_in_chans=1,
            encoder_embed_dim=768,
            encoder_depth=12,
            encoder_num_heads=12,
            # Decoder
            decoder_in_chans=1,
            decoder_embed_dim=384,
            decoder_num_heads=6,
            decoder_depth=cfg.model.decoder_depth, # usually 4
            mlp_ratio=4,
            qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            drop_path_rate=cfg.model.drop_path,
            use_checkpoint=cfg.model.use_checkpoint,
            bottleneck_dim=bottleneck_dim,
            noise_scale=noise_scale,
            num_sampling_steps=cfg.model.diffusion.num_sampling_steps,
            train_noise_schedule=cfg.model.diffusion.train_noise_schedule,
            inference_noise_schedule=cfg.model.diffusion.inference_noise_schedule,
            max_density_threshold=cfg.model.diffusion.max_density_threshold,
            shift_n_div=cfg.model.shift_n_div, # temporal-shift parameter
            logit_loc=logit_loc,
            logit_scale=logit_scale,
        )

    elif cfg.model.size == "small":
        model = DirectCrowd(
            img_size=cfg.model.input_size,
            patch_size=cfg.model.patch_size,
            in_chans=1,
            tubelet_size=cfg.model.tublet_size,
            num_frames=cfg.dataset.num_frames,
            encoder_in_chans=1,
            encoder_embed_dim=384,
            encoder_depth=12,
            encoder_num_heads=6,
            # Decoder
            decoder_in_chans=1,
            decoder_embed_dim=192,
            decoder_num_heads=3,
            decoder_depth=cfg.model.decoder_depth,
            mlp_ratio=4,
            qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            drop_path_rate=cfg.model.drop_path,
            use_checkpoint=cfg.model.use_checkpoint,
            bottleneck_dim=bottleneck_dim,
            noise_scale=noise_scale,
            num_sampling_steps=cfg.model.diffusion.num_sampling_steps,
            train_noise_schedule=cfg.model.diffusion.train_noise_schedule,
            inference_noise_schedule=cfg.model.diffusion.inference_noise_schedule,
            max_density_threshold=cfg.model.diffusion.max_density_threshold,
            shift_n_div=cfg.model.shift_n_div, # temporal-shift parameter
            logit_loc=logit_loc,
            logit_scale=logit_scale,
        )

    return model


# Backward-compatible alias for older imports
DiffCrowdMAE = DirectCrowd


if __name__ == "__main__":
    from omegaconf import OmegaConf

    cfg = OmegaConf.create(
        {
            "model": {
                "input_size": 80,
                "num_frames": 20,
                "tublet_size": 4,
                "patch_size": 8,
                "model": "DirectCrowd",
                "drop_path": 0.0,
                "decoder_depth": 4,
                "use_checkpoint": False,
                "size": "small",
            },
            "augmentation": {
                "train": {
                    "RandomHorizontalFlip": {"apply": True, "p": 0.5},
                    "RandomVerticalFlip": {"apply": True, "p": 0.5},
                },
            },
            "dataset": {
                "data_dir": "data/stanford",
                "num_frames": 20,
            },
            "forecast": {"obs_frames": 8, "pred_frames": 12},
        }
    )
    patch_size = 8
    tublet_size = 4
    videos = torch.rand([4, 1, 20, 80, 80])
    mask = torch.zeros([4, 500])
    mask[:, 200:] = 1.0
    videos_patch = rearrange(
        videos,
        "b c (t p0) (h p1) (w p2) -> b (t h w) (p0 p1 p2 c)",
        p0=tublet_size,  # tubelet size
        p1=patch_size,
        p2=patch_size,
    )

    bool_masked_pos = mask.flatten(1).to(torch.bool)
    B, _, C = videos_patch.shape
    labels = videos_patch[bool_masked_pos].reshape(B, -1, C)
    model = get_model(cfg)
    outputs = model(videos, bool_masked_pos)
    print(f"Outputs: {outputs.shape}")
