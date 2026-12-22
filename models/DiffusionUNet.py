from __future__ import annotations
import math
import numpy as np
import importlib.util
import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from monai.networks.blocks import Convolution, MLPBlock
from monai.networks.layers.factories import Pool
from torch import nn

# To install xformers, use pip install xformers==0.0.16rc401
if importlib.util.find_spec("xformers") is not None:
    import xformers
    import xformers.ops

    has_xformers = True
else:
    xformers = None
    has_xformers = False

__all__ = ["DiffusionModelUNet"]

def get_timestep_embedding(timesteps: torch.Tensor, embedding_dim: int, max_period: int = 10000) -> torch.Tensor:
    """
    Create sinusoidal timestep embeddings following the implementation in Ho et al. "Denoising Diffusion Probabilistic
    Models" https://arxiv.org/abs/2006.11239.

    Args:
        timesteps: a 1-D Tensor of N indices, one per batch element.
        embedding_dim: the dimension of the output.
        max_period: controls the minimum frequency of the embeddings.
    """
    if timesteps.ndim != 1:
        raise ValueError("Timesteps should be a 1d-array")

    half_dim = embedding_dim // 2
    exponent = -math.log(max_period) * torch.arange(start=0, end=half_dim, dtype=torch.float32, device=timesteps.device)
    freqs = torch.exp(exponent / half_dim)

    args = timesteps[:, None].float() * freqs[None, :]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    # zero pad
    if embedding_dim % 2 == 1:
        embedding = torch.nn.functional.pad(embedding, (0, 1, 0, 0))

    return embedding


class Downsample(nn.Module):
    """
    Downsampling layer.

    Args:
        spatial_dims: number of spatial dimensions.
        num_channels: number of input channels.
        use_conv: if True uses Convolution instead of Pool average to perform downsampling. In case that use_conv is
            False, the number of output channels must be the same as the number of input channels.
        out_channels: number of output channels.
        padding: controls the amount of implicit zero-paddings on both sides for padding number of points
            for each dimension.
    """

    def __init__(
        self, spatial_dims: int, num_channels: int, use_conv: bool, out_channels: int | None = None, padding: int = 1
    ) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.out_channels = out_channels or num_channels
        self.use_conv = use_conv
        if use_conv:
            self.op = Convolution(
                spatial_dims=spatial_dims,
                in_channels=self.num_channels,
                out_channels=self.out_channels,
                strides=2,
                kernel_size=3,
                padding=padding,
                conv_only=True,
            )
        else:
            if self.num_channels != self.out_channels:
                raise ValueError("num_channels and out_channels must be equal when use_conv=False")
            self.op = Pool[Pool.AVG, spatial_dims](kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor, emb: torch.Tensor | None = None) -> torch.Tensor:
        del emb
        if x.shape[1] != self.num_channels:
            raise ValueError(
                f"Input number of channels ({x.shape[1]}) is not equal to expected number of channels "
                f"({self.num_channels})"
            )
        return self.op(x)

class Upsample(nn.Module):
    """
    Upsampling layer with an optional convolution.

    Args:
        spatial_dims: number of spatial dimensions.
        num_channels: number of input channels.
        use_conv: if True uses Convolution instead of Pool average to perform downsampling.
        out_channels: number of output channels.
        padding: controls the amount of implicit zero-paddings on both sides for padding number of points for each
            dimension.
    """

    def __init__(
        self, spatial_dims: int, num_channels: int, use_conv: bool, out_channels: int | None = None, padding: int = 1
    ) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.out_channels = out_channels or num_channels
        self.use_conv = use_conv
        if use_conv:
            self.conv = Convolution(
                spatial_dims=spatial_dims,
                in_channels=self.num_channels,
                out_channels=self.out_channels,
                strides=1,
                kernel_size=3,
                padding=padding,
                conv_only=True,
            )
        else:
            self.conv = None

    def forward(self, x: torch.Tensor, emb: torch.Tensor | None = None) -> torch.Tensor:
        del emb
        if x.shape[1] != self.num_channels:
            raise ValueError("Input channels should be equal to num_channels")

        # Cast to float32 to as 'upsample_nearest2d_out_frame' op does not support bfloat16
        # https://github.com/pytorch/pytorch/issues/86679
        dtype = x.dtype
        if dtype == torch.bfloat16:
            x = x.to(torch.float32)

        x = F.interpolate(x, scale_factor=2.0, mode="nearest")

        # If the input is bfloat16, we cast back to bfloat16
        if dtype == torch.bfloat16:
            x = x.to(dtype)

        if self.use_conv:
            x = self.conv(x)
        return x
    
class GaussianFourierProjection(nn.Module):
    """
    Gaussian Fourier Embeddings for scalar inputs (Age, CDR).
    Helps the MLP learn high-frequency functions (Spectral Bias problem).
    """
    def __init__(self, embed_dim=256, scale=2.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.scale = scale
        # Randomly initialized B matrix, not trainable
        self.register_buffer("B", torch.randn(embed_dim // 2, 1) * scale)

    def forward(self, x):
        # x: [Batch, 1], normalized to range like [-1, 1] or [0, 1]
        x_proj = (2 * torch.pi * x) @ self.B.T
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)

class ConditionEmbedding(nn.Module):
    """
    Handles scalar/categorical inputs with Learnable Null Embedding for CFG.
    """
    def __init__(self, input_dim, embed_dim, type='scalar', gff_scale=2.0, num_classes=None):
        super().__init__()
        self.type = type
        
        if type == 'scalar':
            self.gff = GaussianFourierProjection(embed_dim, scale=gff_scale)
            # MLP to process GFF features
            self.mlp = nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.SiLU(),
                nn.Linear(embed_dim, embed_dim)
            )
        elif type == 'categorical':
            if num_classes is None:
                raise ValueError("num_classes must be specified for categorical embedding")
            self.num_classes = int(num_classes)
            self.embedding = nn.Embedding(self.num_classes, embed_dim)
        
        # Learnable Null Embedding for missing data / unconditional generation
        self.null_embedding = nn.Parameter(torch.randn((1, embed_dim)))

    def forward(self, x, mask=None, invalid_index: int = -1):
        """
        x: scalar -> [B, 1], categorical -> [B]
        mask: [B] or [B,1], 1=valid/keep, 0=drop/null
        invalid_index: categorical input that indicates invalid category (e.g., -1), will be replaced with null_embedding
        """
        if self.type == 'scalar':
            # x: [B, 1] -> GFF -> [B, D] -> MLP -> [B, D]
            emb = self.gff(x)
            emb = self.mlp(emb)
        else:
            # x: [B] -> Emb -> [B, D]
            # Find valid category
            x = x.long()
            valid = (x != invalid_index) & (x >= 0) & (x < self.num_classes)
            
            # For invalid categories, set to 0 (or any valid index) to get an embedding, then we'll mask it out later
            x_safe = torch.where(valid, x, torch.zeros_like(x))
            emb = self.embedding(x_safe)

            # Invalid categories will be masked out to null_embedding, valid categories keep their embedding
            emb = torch.where(valid.unsqueeze(1), emb, self.null_embedding)
        
        # Apply mask for CFG: if mask=0, replace with null_embedding; if mask=1, keep original embedding
        if mask is not None:
            # Broadcast mask to match embedding dim
            # mask: [B] -> [B, 1]
            if mask.ndim == 1:
                mask = mask.view(mask.shape[0])
            mask = mask.to(device=emb.device, dtype=emb.dtype).unsqueeze(1)  # [B,1]
            emb = mask * emb + (1.0 - mask) * self.null_embedding
            
        return emb

def zero_module(module: nn.Module) -> nn.Module:
    for p in module.parameters():
        p.detach().zero_()
    return module

class AdaptiveGroupNorm(nn.Module):
    """
    Adaptive GroupNorm (AdaGN) conditioned on an embedding.

    This implements:
        y = GN(x; affine=False)
        (gamma, beta) = Linear(emb)  -> shape [B, 2C]
        out = y * (1 + gamma) + beta

    Args:
        num_groups: number of groups for GroupNorm.
        num_channels: channel dimension C of input x.
        emb_channels: dimension of conditioning embedding.
        eps: numerical stability term.
        zero_init: if True, initializes gamma/beta projection to zero for stable start.
    """
    def __init__(
        self,
        num_groups: int,
        num_channels: int,
        emb_channels: int,
        eps: float = 1e-6,
        zero_init: bool = True,
    ) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(num_groups=num_groups, num_channels=num_channels, eps=eps, affine=False)
        self.proj = nn.Sequential(nn.SiLU(), nn.Linear(emb_channels, 2 * num_channels))
        if zero_init:
            # start as identity modulation: gamma=0, beta=0
            last = self.proj[1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        """
        x:   [B,C,H,W] or [B,C,H,W,D]
        emb: [B, E]
        """
        h = self.norm(x)
        style = self.proj(emb)  # [B, 2C]
        # broadcast to spatial dims
        while style.ndim < x.ndim:
            style = style.unsqueeze(-1)
        gamma, beta = style.chunk(2, dim=1)
        return h * (1 + gamma) + beta

class ResnetBlock(nn.Module):
    """
    ResnetBlock with AdaGN (Adaptive Group Normalization).
    Instead of adding time embedding, we project the global embedding (Time+Cond)
    to Scale and Shift parameters to modulate the features.
    """
    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        temb_channels: int,
        out_channels: int | None = None,
        up: bool = False,
        down: bool = False,
        norm_num_groups: int = 32,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.spatial_dims = spatial_dims
        self.in_channels = in_channels
        self.out_channels = out_channels or in_channels
        self.up = up
        self.down = down

        # Standard layers
        self.adagn1 = AdaptiveGroupNorm(min(in_channels // 4, norm_num_groups), in_channels, temb_channels, eps=norm_eps, zero_init=False)
        self.conv1 = Convolution(spatial_dims, in_channels, self.out_channels, strides=1, kernel_size=3, padding=1, conv_only=True)
        self.nonlinearity = nn.SiLU()

        # time -> additive bias (out_channels)
        self.time_proj = nn.Sequential(nn.SiLU(), nn.Linear(temb_channels, self.out_channels))

        # AdaGN on hidden (cond)
        self.adagn2 = AdaptiveGroupNorm(min(self.out_channels // 4, norm_num_groups), self.out_channels, temb_channels, eps=norm_eps, zero_init=False)
        self.conv2 = zero_module(Convolution(spatial_dims, self.out_channels, self.out_channels, strides=1, kernel_size=3, padding=1, conv_only=True))

        # Upsample/Downsample logic
        self.upsample = self.downsample = None
        if self.up:
            self.upsample = Upsample(spatial_dims, in_channels, use_conv=False)
        elif down:
            self.downsample = Downsample(spatial_dims, in_channels, use_conv=False)

        # Skip connection
        if self.out_channels == in_channels:
            self.skip_connection = nn.Identity()
        else:
            self.skip_connection = Convolution(spatial_dims, in_channels, self.out_channels, strides=1, kernel_size=1, padding=0, conv_only=True)

    def forward(self, x: torch.Tensor, temb: torch.Tensor, cemb: torch.Tensor) -> torch.Tensor:
        h = self.adagn1(x, cemb)
        h = self.nonlinearity(h)

        if self.upsample is not None:
            x = self.upsample(x)
            h = self.upsample(h)
        elif self.downsample is not None:
            x = self.downsample(x)
            h = self.downsample(h)

        h = self.conv1(h)

        tb = self.time_proj(temb)
        if self.spatial_dims == 2:
            h = h + tb[:, :, None, None]
        else:
            h = h + tb[:, :, None, None, None]

        h = self.adagn2(h, cemb)
        h = self.nonlinearity(h)
        h = self.conv2(h)

        return self.skip_connection(x) + h


class AttentionBlock(nn.Module):
    """
    Self-Attention Block.
    Maintains anatomical topology.
    """
    def __init__(self, spatial_dims: int, num_channels: int, num_head_channels: int | None = None, norm_num_groups: int = 32, norm_eps: float = 1e-6) -> None:
        super().__init__()
        self.spatial_dims = spatial_dims
        self.num_heads = num_channels // num_head_channels if num_head_channels is not None else 1
        self.scale = 1 / math.sqrt(num_channels / self.num_heads)
        self.norm = nn.GroupNorm(num_groups=norm_num_groups, num_channels=num_channels, eps=norm_eps, affine=True)
        self.to_q = nn.Linear(num_channels, num_channels)
        self.to_k = nn.Linear(num_channels, num_channels)
        self.to_v = nn.Linear(num_channels, num_channels)
        self.proj_attn = zero_module(nn.Linear(num_channels, num_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        residual = x
        
        # Flatten spatial dims
        if self.spatial_dims == 2:
             batch, channel, height, width = x.shape
        else:
             batch, channel, height, width, depth = x.shape

        h = self.norm(x).view(batch, channel, -1).permute(0, 2, 1)

        q = self.to_q(h)
        k = self.to_k(h)
        v = self.to_v(h)

        # Multi-head reshape
        head_dim = channel // self.num_heads
        q = q.reshape(batch, -1, self.num_heads, head_dim).permute(0, 2, 1, 3)
        k = k.reshape(batch, -1, self.num_heads, head_dim).permute(0, 2, 1, 3)
        v = v.reshape(batch, -1, self.num_heads, head_dim).permute(0, 2, 1, 3)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        out = torch.matmul(attn, v)
        out = out.permute(0, 2, 1, 3).reshape(batch, -1, channel)
        out = self.proj_attn(out)

        # Unflatten
        if self.spatial_dims == 2:
            out = out.permute(0, 2, 1).reshape(batch, channel, height, width)
        else:
            out = out.permute(0, 2, 1).reshape(batch, channel, height, width, depth)

        return residual + out

class AttnDownBlock(nn.Module):
    def __init__(self, spatial_dims, in_channels, out_channels, temb_channels, num_res_blocks, **kwargs):
        super().__init__()
        self.resnets = nn.ModuleList()
        self.attentions = nn.ModuleList()
        
        for i in range(num_res_blocks):
            inc = in_channels if i == 0 else out_channels
            self.resnets.append(ResnetBlock(spatial_dims, inc, temb_channels, out_channels))
            self.attentions.append(AttentionBlock(spatial_dims, out_channels, num_head_channels=kwargs.get('num_head_channels')))

        if kwargs.get('add_downsample', True):
            self.downsampler = Downsample(spatial_dims, out_channels, use_conv=True, out_channels=out_channels)
        else:
            self.downsampler = None

    def forward(self, hidden_states, temb, cemb, **kwargs):
        output_states = []
        for resnet, attn in zip(self.resnets, self.attentions):
            hidden_states = resnet(hidden_states, temb, cemb)
            hidden_states = attn(hidden_states)
            output_states.append(hidden_states)

        if self.downsampler is not None:
            hidden_states = self.downsampler(hidden_states)
            # output_states.append(hidden_states)
        return hidden_states, output_states

class DownBlock(nn.Module):
    def __init__(self, spatial_dims, in_channels, out_channels, temb_channels, num_res_blocks, **kwargs):
        super().__init__()
        self.resnets = nn.ModuleList()
        for i in range(num_res_blocks):
            inc = in_channels if i == 0 else out_channels
            self.resnets.append(ResnetBlock(spatial_dims, inc, temb_channels, out_channels))
            
        if kwargs.get('add_downsample', True):
            self.downsampler = Downsample(spatial_dims, out_channels, use_conv=True, out_channels=out_channels)
        else:
            self.downsampler = None

    def forward(self, hidden_states, temb, cemb, **kwargs):
        output_states = []
        for resnet in self.resnets:
            hidden_states = resnet(hidden_states, temb, cemb)
            output_states.append(hidden_states)

        if self.downsampler is not None:
            hidden_states = self.downsampler(hidden_states)
            # output_states.append(hidden_states)
        return hidden_states, output_states

class AttnMidBlock(nn.Module):
    def __init__(self, spatial_dims, in_channels, temb_channels, **kwargs):
        super().__init__()
        self.resnet_1 = ResnetBlock(spatial_dims, in_channels, temb_channels, in_channels)
        self.attention = AttentionBlock(spatial_dims, in_channels, num_head_channels=kwargs.get('num_head_channels'))
        self.resnet_2 = ResnetBlock(spatial_dims, in_channels, temb_channels, in_channels)

    def forward(self, hidden_states, temb, cemb, **kwargs):
        hidden_states = self.resnet_1(hidden_states, temb, cemb)
        hidden_states = self.attention(hidden_states)
        hidden_states = self.resnet_2(hidden_states, temb, cemb)
        return hidden_states
    

class AttnUpBlock(nn.Module):
    def __init__(
        self,
        spatial_dims,
        in_channels,          # current hidden channels BEFORE concat
        skip_channels,        # channels of skip tensors at this stage
        out_channels,
        temb_channels,
        num_res_blocks,
        **kwargs,
    ):
        super().__init__()
        self.resnets = nn.ModuleList()
        self.attentions = nn.ModuleList()

        # Upsample FIRST (to match skip spatial size), keep channels as in_channels
        if kwargs.get("add_upsample", True):
            self.upsampler = Upsample(spatial_dims, in_channels, use_conv=True, out_channels=in_channels)
        else:
            self.upsampler = None

        for i in range(num_res_blocks):
            inc = (in_channels + skip_channels) if i == 0 else (out_channels + skip_channels)
            self.resnets.append(ResnetBlock(spatial_dims, inc, temb_channels, out_channels))
            self.attentions.append(
                AttentionBlock(spatial_dims, out_channels, num_head_channels=kwargs.get("num_head_channels"))
            )

    def forward(self, hidden_states, temb, cemb, res_hidden_states_tuple=None, **kwargs):
        if self.upsampler is not None:
            hidden_states = self.upsampler(hidden_states)

        if res_hidden_states_tuple is None:
            res_hidden_states_tuple = []

        for resnet, attn in zip(self.resnets, self.attentions):
            skip = res_hidden_states_tuple.pop()
            if skip.shape[2:] != hidden_states.shape[2:]:
                raise ValueError(
                    f"Skip spatial mismatch: skip={tuple(skip.shape)} vs h={tuple(hidden_states.shape)}"
                )
            hidden_states = torch.cat([hidden_states, skip], dim=1)
            hidden_states = resnet(hidden_states, temb, cemb)
            hidden_states = attn(hidden_states)

        return hidden_states


class UpBlock(nn.Module):
    def __init__(
        self,
        spatial_dims,
        in_channels,          # current hidden channels BEFORE concat
        skip_channels,        # channels of skip tensors at this stage
        out_channels,
        temb_channels,
        num_res_blocks,
        **kwargs,
    ):
        super().__init__()
        self.resnets = nn.ModuleList()

        if kwargs.get("add_upsample", True):
            self.upsampler = Upsample(spatial_dims, in_channels, use_conv=True, out_channels=in_channels)
        else:
            self.upsampler = None

        for i in range(num_res_blocks):
            inc = (in_channels + skip_channels) if i == 0 else (out_channels + skip_channels)
            self.resnets.append(ResnetBlock(spatial_dims, inc, temb_channels, out_channels))

    def forward(self, hidden_states, temb, cemb, res_hidden_states_tuple=None, **kwargs):
        if self.upsampler is not None:
            hidden_states = self.upsampler(hidden_states)

        if res_hidden_states_tuple is None:
            res_hidden_states_tuple = []

        for resnet in self.resnets:
            skip = res_hidden_states_tuple.pop()
            if skip.shape[2:] != hidden_states.shape[2:]:
                raise ValueError(
                    f"Skip spatial mismatch: skip={tuple(skip.shape)} vs h={tuple(hidden_states.shape)}"
                )
            hidden_states = torch.cat([hidden_states, skip], dim=1)
            hidden_states = resnet(hidden_states, temb, cemb)

        return hidden_states


class DiffusionModelUNet(nn.Module):
    """
    Uni-Brain: Unified Manifold Navigator.
    Conditioning: Scalar (Age, CDR) + Categorical (Modality, Sex, APOE) -> AdaGN.
    Topology: Self-Attention Injection.
    """
    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        out_channels: int,
        num_res_blocks: Sequence[int] | int = (2, 2, 2, 2),
        num_channels: Sequence[int] = (32, 64, 64, 64),
        attention_levels: Sequence[bool] = (False, False, True, True),
        num_head_channels: Sequence[int] = (8, 8, 4, 4),
        norm_num_groups: int = 32,
        # --- Uni-Brain Params ---
        num_modalities: int = 4, # MRI, AB, Tau, FDG
        num_sex: int = 2,
        num_apoe: int = 2, # Neg, Pos
        gff_scale_age: float = 2.0,
        gff_scale_cdr: float = 2.0,
    ) -> None:
        super().__init__()
        self.num_channels = num_channels
        
        # 1. Condition Encoders
        self.embed_dim = num_channels[0] * 4 # Global embedding dim
        
        # Categorical Embeddings
        self.modality_emb = ConditionEmbedding(1, self.embed_dim, type='categorical', num_classes=num_modalities)
        self.sex_emb = ConditionEmbedding(1, self.embed_dim, type='categorical', num_classes=num_sex)
        self.apoe_emb = ConditionEmbedding(1, self.embed_dim, type='categorical', num_classes=num_apoe)
        
        # Continuous Embeddings (GFF)
        self.age_emb = ConditionEmbedding(1, self.embed_dim, type='scalar', gff_scale=gff_scale_age)
        self.cdr_emb = ConditionEmbedding(1, self.embed_dim, type='scalar', gff_scale=gff_scale_cdr)
        
        # Time Embedding
        self.time_emb = nn.Sequential(
            nn.Linear(num_channels[0], self.embed_dim),
            nn.SiLU(),
            nn.Linear(self.embed_dim, self.embed_dim)
        )

        self.missing_proj = nn.Linear(2, self.embed_dim)
        self.cond_fuser = nn.Sequential(
            nn.Linear(self.embed_dim * 5 + self.embed_dim, self.embed_dim),
            nn.SiLU(),
            nn.Linear(self.embed_dim, self.embed_dim),
        )
        
        # Input Convolution
        self.conv_in = Convolution(spatial_dims, in_channels * 2, num_channels[0], strides=1, kernel_size=3, padding=1, conv_only=True)

        # UNet Structure Setup (Down -> Mid -> Up)
        self.down_blocks = nn.ModuleList([])
        output_channel = num_channels[0]
        
        for i in range(len(num_channels)):
            input_channel = output_channel
            output_channel = num_channels[i]
            is_final_block = i == len(num_channels) - 1
            
            # Select block type: Attention (Self) or Regular
            if attention_levels[i]:
                block = AttnDownBlock(spatial_dims, input_channel, output_channel, self.embed_dim, num_res_blocks[i], add_downsample=not is_final_block, num_head_channels=num_head_channels[i])
            else:
                block = DownBlock(spatial_dims, input_channel, output_channel, self.embed_dim, num_res_blocks[i], add_downsample=not is_final_block)
            self.down_blocks.append(block)

        self.mid_block = AttnMidBlock(spatial_dims, num_channels[-1], self.embed_dim, num_head_channels=num_head_channels[-1])

        self.up_blocks = nn.ModuleList([])
        in_ch = num_channels[-1]
        up_count = 0
        for si in reversed(range(len(num_channels))):
            out_ch = num_channels[si]
            skip_ch = num_channels[si]
            n_res = num_res_blocks[si]
            add_upsample = (up_count != 0)  # top stage: no upsample

            if attention_levels[si]:
                block = AttnUpBlock(
                    spatial_dims=spatial_dims,
                    in_channels=in_ch,
                    skip_channels=skip_ch,
                    out_channels=out_ch,
                    temb_channels=self.embed_dim,
                    num_res_blocks=n_res,
                    add_upsample=add_upsample,
                    num_head_channels=num_head_channels[si],
                )
            else:
                block = UpBlock(
                    spatial_dims=spatial_dims,
                    in_channels=in_ch,
                    skip_channels=skip_ch,
                    out_channels=out_ch,
                    temb_channels=self.embed_dim,
                    num_res_blocks=n_res,
                    add_upsample=add_upsample,
                )
            self.up_blocks.append(block)
            in_ch = out_ch  # next stage input
            up_count += 1

        self.conv_out = Convolution(spatial_dims, num_channels[0], out_channels, strides=1, kernel_size=1, padding=0, conv_only=True)
    
    def _to_B(
            self,
            x: torch.Tensor,
            m: torch.Tensor
        ) -> torch.Tensor:
            m = m.to(device=x.device, dtype=x.dtype)
            if m.ndim > 1:
                m = m.view(m.shape[0])  # squeeze to [B]
            return m
    
    def _as_cat(
            self,
            B: int,
            x: torch.Tensor,
            v: torch.Tensor
        ) -> torch.Tensor:
            """Return categorical tensor shaped [B] (long). Accepts [B], [B,1], or scalar."""
            if not torch.is_tensor(v):
                v = torch.as_tensor(v, device=x.device)
            v = v.to(device=x.device)
            if v.ndim == 0:
                v = v.view(1).repeat(B)
            elif v.ndim == 2 and v.shape[1] == 1:
                v = v[:, 0]
            elif v.ndim != 1:
                v = v.view(B)
            return v.long()

    def _as_scalar(
            self,
            B: int,
            x: torch.Tensor,
            v: torch.Tensor
        ) -> torch.Tensor:
        """Return scalar tensor shaped [B,1] (float). Accepts [B], [B,1], or scalar."""
        if not torch.is_tensor(v):
            v = torch.as_tensor(v, device=x.device)
        v = v.to(device=x.device, dtype=x.dtype)
        if v.ndim == 0:
            v = v.view(1, 1).repeat(B, 1)
        elif v.ndim == 1:
            v = v.view(B, 1)
        elif v.ndim == 2 and v.shape[1] == 1:
            pass
        else:
            v = v.view(B, 1)
        return v
    
    def forward(
        self,
        x: torch.Tensor,
        ref: torch.Tensor,
        timesteps: torch.Tensor,
        # Uni-Brain Context
        context: dict,
        context_mask: dict, # [B], 1=keep, 0=drop
        # CFG Masks for global conditions
        cond_mask: torch.Tensor | None = None, # [B], 1=keep all conditions, 0=unconditional (drop all)
    ):
        
        expected_ndim = 2 + self.conv_in.spatial_dims  # [B,C] + spatial dims (monai Convolution stores spatial_dims)
        if x.ndim != expected_ndim:
            raise ValueError(f"UNet expected x.ndim={expected_ndim} but got {x.ndim}, x.shape={tuple(x.shape)}")
        
        # 1. Calculate Embeddings
        t_emb = get_timestep_embedding(timesteps, self.num_channels[0]).to(x.dtype)
        emb_t = self.time_emb(t_emb)
        
        # Apply masks (if None, assume valid)
        B = x.shape[0]
        if cond_mask is None:
            cond_mask = torch.ones(B, device=x.device, dtype=x.dtype)
        else:
            # ensure [B]
            cond_mask = cond_mask.to(device=x.device, dtype=x.dtype).view(-1)

        if context_mask is not None:
            # Inject Conditions (Summation strategy, or Concatenation -> Projection)
            # Here we sum them, as they all project to the same embed_dim
            modality = self._as_cat(B, x, context['modality']) # [B]
            sex = self._as_cat(B, x, context['sex']) # [B]
            apoe = self._as_cat(B, x, context['apoe']) # [B]
            age = self._as_scalar(B, x, context['age']) # [B, 1]
            cdr = self._as_scalar(B, x, context['cdr']) # [B, 1]

            apoe_mask = context_mask.get("apoe", torch.ones(B, device=x.device, dtype=x.dtype))
            cdr_mask = context_mask.get("cdr", torch.ones(B, device=x.device, dtype=x.dtype))

            apoe_mask = self._to_B(x, apoe_mask)
            cdr_mask = self._to_B(x, cdr_mask)

            e_mod = self.modality_emb(modality)                         # no CFG
            e_sex = self.sex_emb(sex, cond_mask)                        # CFG
            e_apo = self.apoe_emb(apoe, cond_mask * apoe_mask)          # CFG + missing
            e_age = self.age_emb(age, cond_mask)                        # CFG
            e_cdr = self.cdr_emb(cdr, cond_mask * cdr_mask) 

            miss = torch.stack([apoe_mask, cdr_mask], dim=1).to(x.dtype)  # [B,2]
            e_miss = self.missing_proj(miss)  # [B,embed_dim]

            emb_cond = self.cond_fuser(torch.cat([e_mod, e_sex, e_apo, e_age, e_cdr, e_miss], dim=1))
        else:
            modality = self._as_cat(B, x, context['modality']) # [B]
            emb_cond = self.modality_emb(modality)  # Only modality conditioning, no CFG
        
        # 2. UNet Forward
        h = self.conv_in(torch.cat([x, ref], dim=1))  # concat input and reference along channel dim 
        
        down_res = []
        for block in self.down_blocks:
            h, res = block(h, emb_t, emb_cond)
            down_res.extend(res)
            
        h = self.mid_block(h, emb_t, emb_cond)
        
        for block in self.up_blocks:
            h = block(h, emb_t, emb_cond, res_hidden_states_tuple=down_res)

        if len(down_res) != 0:
            raise ValueError(f"Not all skip states were consumed. Remaining={len(down_res)}")
        
        h = self.conv_out(h)
        return h
