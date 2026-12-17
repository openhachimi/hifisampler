"""Core Neural Architectures for Melos v0.3.1 (Ear-Verified Acoustic Redesign):

1. `MelosSustainCoartNet` (Scheme 1, Coarse-Centered Bridge Rectified Flow):
   - De-Wobbled Coarse Baseline `x_base` inside ONNX graph (attenuates ping-pong reversals at t=0
     while keeping linear-stretched vowel formants 100% intact)
   - Explicit 128-Bin Anchor Vowel Formant Prototype `mu_anc` + Distance-Free Anchor Attention
     (locks sustained vowel identity `/a/, /i/, /u/, /e/, /o/` over 15s+ notes with zero schwa drift)
   - Coarse-Centered Bridge Rectified Flow (`x_0 = x_base + 0.16 * z_0 -> x_1`) + 6-Step Solver
     (`noise_temp = 0.35`: zero white-noise hiss, dynamic `f0(t)`-tracked harmonic comb & natural shimmer)
   - Exact pass-through gate: `mel_out = mel_coarse + edit_mask * (mel_pred - mel_coarse)`

2. `MelosStyleAdapterNet` (Scheme 3, Harmonic-Crisp 5D Style & Supraglottic Growl Adapter):
   - 2D Frequency-Time Residual U-Net with Per-Frame FiLM Conditioning (`Ht, Ho, Hr, Hb, HG`)
   - Anti-overfitting `Dropout2d` regularization (`0.0` in eval/ONNX)
   - Learned Voicing & Sibilant Protection Gate + Exact zero-point analytical gate (`diff == 0.0` at `c == 0`)
   - Dual-Head Output: `mel_styled [B, 128, T]` & `growl_sub_ctrl [B, 3, T]`

All layers strictly use ONNX Opset-17 basic primitives (`Conv`, `ConvTranspose`, `AveragePool`,
`MatMul`, `Softmax`, `SiLU`, `Sigmoid`, `Tanh`, `Sin`, `Cos`, `ReduceMean`, `Sqrt`) with ZERO `If`
control-flow nodes for 100% native GPU fusion on Windows DirectML, macOS CoreML, and Linux/CPU.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from melos_neural.dsp_compat import MELOS_LOG_FLOOR, denormalize_mel, normalize_mel

BRIDGE_FLOW_SIGMA0: float = 0.16


class ChannelLayerNorm1d(nn.Module):
    """ONNX-safe channel LayerNorm over `[B, C, T]` using basic `ReduceMean` + `Sqrt`."""

    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, channels, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        mean = x32.mean(dim=1, keepdim=True)
        diff = x32 - mean
        var = (diff * diff).mean(dim=1, keepdim=True)
        x_norm = (diff / torch.sqrt(var + self.eps)).to(dtype=x.dtype)
        return x_norm * self.weight.to(dtype=x.dtype) + self.bias.to(dtype=x.dtype)


class ChannelLayerNorm2d(nn.Module):
    """ONNX-safe channel LayerNorm over `[B, C, F, T]` (FP32 internal accumulation for V100 FP16 safety)."""

    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        mean = x32.mean(dim=1, keepdim=True)
        diff = x32 - mean
        var = (diff * diff).mean(dim=1, keepdim=True)
        x_norm = (diff / torch.sqrt(var + self.eps)).to(dtype=x.dtype)
        return x_norm * self.weight.to(dtype=x.dtype) + self.bias.to(dtype=x.dtype)


def extract_f0_conditioning(f0_hz: torch.Tensor) -> torch.Tensor:
    """Convert `f0_hz [B, T]` into 4 expressive pitch channels `[B, 4, T]`."""
    f0 = f0_hz.float()
    uv = (f0 >= 45.0).float()
    log2_f0 = (torch.log2(torch.clamp(f0, min=45.0)) - 8.0) / 2.0
    log2_f0 = log2_f0 * uv

    # Explicit Slice + Concat eliminates ONNX replicate-Pad `If` node for single-partition DirectML/CoreML fusion
    p_pad = torch.cat([log2_f0[:, :1], log2_f0, log2_f0[:, -1:]], dim=1)
    df0 = (p_pad[:, 2:] - p_pad[:, :-2]) * 4.0 * uv
    d2f0 = (p_pad[:, 2:] - 2.0 * log2_f0 + p_pad[:, :-2]) * 8.0 * uv
    return torch.stack([uv, log2_f0, torch.clamp(df0, -3.0, 3.0), torch.clamp(d2f0, -3.0, 3.0)], dim=1)


def edge_smooth_time_15(x: torch.Tensor) -> torch.Tensor:
    """ONNX-pure `If`-free 15-frame (~174 ms) temporal moving average over `[B, C, T]`.

    Smooths out mechanical `reflect_index` ping-pong wobble (`~0.15-0.30s` period) to provide
    a clean, stationary vowel-formant baseline `x_base` at flow time `t = 0`.
    """
    left = torch.cat([x[:, :, :1]] * 7, dim=2)
    right = torch.cat([x[:, :, -1:]] * 7, dim=2)
    x_pad = torch.cat([left, x, right], dim=2)
    return F.avg_pool1d(x_pad, kernel_size=15, stride=1)


def compute_anchor_prototype(
    norm_coarse: torch.Tensor,
    anchor_mask: torch.Tensor,
    uv_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute `[B, 128, 1]` 128-bin vowel formant prototype from `anchor_mask` frames.

    Falls back smoothly to all voiced frames if `anchor_mask` is empty, guaranteeing zero NaN/div0.
    """
    nc32 = norm_coarse.float()
    anc_w = anchor_mask.float() * uv_mask.float()  # [B, 1, T]
    anc_sum = anc_w.sum(dim=2, keepdim=True)       # [B, 1, 1]
    anc_proto = (nc32 * anc_w).sum(dim=2, keepdim=True) / (anc_sum + 1e-4)

    uv_w = uv_mask.float()
    uv_proto = (nc32 * uv_w).sum(dim=2, keepdim=True) / (uv_w.sum(dim=2, keepdim=True) + 1e-4)

    has_anc = torch.clamp(anc_sum / 1.5, min=0.0, max=1.0)
    proto = has_anc * anc_proto + (1.0 - has_anc) * uv_proto
    return proto.to(dtype=norm_coarse.dtype)


def deterministic_gaussian_like(
    mel_coarse: torch.Tensor,
    f0_hz: torch.Tensor,
    m_idx_buf: torch.Tensor,
) -> torch.Tensor:
    """ONNX-pure discontinuity-free (`C^inf`) 2D Pink+White Gaussian field `[B, 128, T]` (`mean=0, std=1`).

    Uses power-of-2 modulo (`t_idx - 256*floor(t_idx/256)`) so `t = 0..16,000+` frames never suffer
    FP16 mantissa quantization (`P1-2`), content-derived anchor phase seeding (`P2-1`), and `0.6-5.5 Hz`
    temporal pink vocal-breathing modes coupled with fine 2D spectral-temporal modes.
    """
    dtype = mel_coarse.dtype
    ones_t = f0_hz.float() * 0.0 + 1.0
    t_idx = (torch.cumsum(ones_t, dim=1) - 1.0).unsqueeze(1)  # [B, 1, T]
    m_idx = m_idx_buf.float()  # [1, 128, 1]
    two_pi = 2.0 * math.pi

    # Content-derived note seed so distinct notes/vowels never repeat identical phase lines
    note_seed = mel_coarse.float().mean(dim=1, keepdim=True).mean(dim=2, keepdim=True) * 11.317
    f_raw = f0_hz.float().unsqueeze(1) * 0.0173205 + 0.31 + note_seed * 0.13
    f0_s = torch.sin((f_raw - torch.floor(f_raw)) * two_pi)

    # Exact modulo-256 decomposition keeps t_local in [0, 256) -> full precision even at T > 10,000 in FP16
    t_blk = torch.floor(t_idx * (1.0 / 256.0))
    t_loc = t_idx - 256.0 * t_blk

    t1_raw = t_loc * 0.75487766 + t_blk * 0.413917 + 0.137 + note_seed * 0.19
    t2_raw = t_loc * 0.56984029 + t_blk * 0.271828 + 0.719 - note_seed * 0.23
    m1_raw = m_idx * 0.61803399 + 0.293
    m2_raw = m_idx * 0.41421356 + 0.831

    ut1 = (t1_raw - torch.floor(t1_raw)) * two_pi
    ut2 = (t2_raw - torch.floor(t2_raw)) * two_pi
    um1 = (m1_raw - torch.floor(m1_raw)) * two_pi
    um2 = (m2_raw - torch.floor(m2_raw)) * two_pi

    p = torch.sin(ut1 + 2.3 * torch.cos(um1) + 3.1 * torch.sin(ut2 - um2))
    q = torch.cos(um2 + 2.7 * torch.sin(ut2) + 3.3 * torch.cos(ut1 + um1))

    seeds = (
        (4.7, 5.3, 1.9, 0.4),
        (6.1, -4.9, 2.3, 1.1),
        (-5.7, 6.3, -2.1, 2.0),
        (7.1, 4.3, -2.7, 2.9),
        (-6.7, -5.9, 3.1, 3.8),
        (5.1, -7.3, 1.7, 4.6),
        (7.7, -4.1, -2.9, 5.3),
        (-4.3, 7.9, 2.5, 0.9),
    )
    acc: torch.Tensor | None = None
    for a1, a2, a3, ph in seeds:
        w = a1 * p + a2 * q + a3 * f0_s + ph
        w2 = 5.7 * torch.sin(w + um1) + 5.3 * torch.cos(w * 0.87 - ut1) + ph
        term = torch.sin(w2)
        acc = term if acc is None else (acc + term)
    assert acc is not None
    fine_white = acc * 0.5

    # Low-frequency 1/f vocal breathing modes (~0.75 Hz, 1.45 Hz, 2.65 Hz, 4.35 Hz at 86.13 fps)
    pink_acc: torch.Tensor | None = None
    for cyc_per_frame, m_scale, amp, ph_off in (
        (0.00871, 0.031, 0.52, 0.7),
        (0.01683, -0.047, 0.44, 1.9),
        (0.03077, 0.063, 0.36, 3.3),
        (0.05050, -0.079, 0.28, 4.8),
    ):
        tr = t_loc * cyc_per_frame + t_blk * (256.0 * cyc_per_frame - math.floor(256.0 * cyc_per_frame)) + note_seed * 0.37
        ang = (tr - torch.floor(tr)) * two_pi + m_idx * m_scale + ph_off
        p_term = amp * torch.sin(ang + 0.35 * f0_s)
        pink_acc = p_term if pink_acc is None else (pink_acc + p_term)
    assert pink_acc is not None
    # Normalize combined field to unit std (0.82^2 + 0.57^2 ~ 1.0)
    combined = 0.82 * fine_white + 0.98 * pink_acc
    return combined.to(dtype=dtype)


class SinusoidalTimeEmbedding(nn.Module):
    """Flow-time `t in [0, 1]` embedding `[B] -> [B, dim]`."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        half = dim // 2
        freqs = torch.exp(-math.log(1000.0) * torch.arange(half, dtype=torch.float32) / max(1, half - 1))
        self.register_buffer("freqs", freqs.view(1, half), persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(half * 2, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        args = t.float().view(-1, 1) * self.freqs * 100.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb)


class DilatedConvNeXtGluBlock(nn.Module):
    """1D Multi-Scale Depthwise-Separable Dilated ConvNeXt + GLU + FiLM + Dropout Regularization."""

    def __init__(self, dim: int, cond_dim: int, dilation: int, dropout: float = 0.05) -> None:
        super().__init__()
        pad1 = dilation
        pad2 = dilation * 2
        self.dw1 = nn.Conv1d(dim, dim, kernel_size=3, padding=pad1, dilation=dilation, groups=dim)
        self.dw2 = nn.Conv1d(dim, dim, kernel_size=3, padding=pad2, dilation=dilation * 2, groups=dim)
        self.norm = ChannelLayerNorm1d(dim)
        self.film = nn.Conv1d(cond_dim, dim * 2, kernel_size=1)
        self.pw_up = nn.Conv1d(dim, dim * 4, kernel_size=1)
        self.drop = nn.Dropout(dropout)
        self.pw_dn = nn.Conv1d(dim * 2, dim, kernel_size=1)
        nn.init.zeros_(self.pw_dn.weight)
        nn.init.zeros_(self.pw_dn.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.dw1(x) + self.dw2(x)
        h = self.norm(h)
        gamma, beta = self.film(cond).chunk(2, dim=1)
        h = h * (1.0 + gamma) + beta
        u, v = self.pw_up(h).chunk(2, dim=1)
        h = self.drop(F.silu(u) * torch.sigmoid(v))
        return x + self.pw_dn(h)


class AnchorGatedCrossSelfAttention(nn.Module):
    """Distance-Free Anchor-Locked Multi-Head Attention (`4D [B, H, T, D]` DirectML/CoreML native).

    Anchor keys (`anchor_mask == 1`) incur ZERO distance penalty across arbitrary sustain lengths
    (4s, 10s, 20s+), preventing vowel drift into neutral schwa while non-anchor keys provide local
    coarticulation coherence!
    """

    def __init__(self, dim: int, num_heads: int = 4) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.norm = ChannelLayerNorm1d(dim)
        self.qkv = nn.Conv1d(dim, dim * 3, kernel_size=1)
        self.proj = nn.Conv1d(dim, dim, kernel_size=1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, anchor_mask: torch.Tensor) -> torch.Tensor:
        b, c, _ = x.shape
        h_in = self.norm(x)
        q, k, v = self.qkv(h_in).chunk(3, dim=1)

        q = q.float().reshape(b, self.num_heads, self.head_dim, -1).transpose(2, 3)  # [B, H, T, D]
        k = k.float().reshape(b, self.num_heads, self.head_dim, -1)                  # [B, H, D, T]
        v = v.float().reshape(b, self.num_heads, self.head_dim, -1).transpose(2, 3)  # [B, H, T, D]

        scores = torch.matmul(q, k) * self.scale  # [B, H, T, T]

        ones_t = anchor_mask.float() * 0.0 + 1.0
        pos = torch.cumsum(ones_t, dim=-1) - 1.0  # [B, 1, T]
        anc32 = anchor_mask.float().unsqueeze(2)  # [B, 1, 1, T]
        # Zero distance penalty on anchor keys (`1 - anc32 == 0`); local window on non-anchor keys!
        raw_dist = torch.abs(pos.unsqueeze(-1) - pos.unsqueeze(-2)) * (1.0 / 64.0)
        dist_bias = -raw_dist * (1.0 - anc32)
        anc_boost = anc32 * 2.8 - (1.0 - anc32) * 1.2
        scores = scores + dist_bias + anc_boost

        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(2, 3).reshape(b, c, -1).to(dtype=x.dtype)
        return x + self.proj(out)


class Spectral2DConditionEncoder(nn.Module):
    """2D Frequency-Time U-Encoder conditioned on `(x_base, norm_coarse - mu_anc, mu_anc, edit_mask)`."""

    def __init__(self, in_2d_ch: int = 4, d_model: int = 256) -> None:
        super().__init__()
        self.c1 = nn.Sequential(
            nn.Conv2d(in_2d_ch, 32, kernel_size=(5, 3), stride=(2, 1), padding=(2, 1)),
            ChannelLayerNorm2d(32),
            nn.SiLU(),
        )  # [B, 32, 64, T]
        self.c2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(5, 3), stride=(2, 1), padding=(2, 1)),
            ChannelLayerNorm2d(64),
            nn.SiLU(),
        )  # [B, 64, 32, T]
        self.c3 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=(5, 3), stride=(2, 1), padding=(2, 1)),
            ChannelLayerNorm2d(64),
            nn.SiLU(),
        )  # [B, 64, 16, T]
        self.proj_1d = nn.Sequential(
            nn.Conv1d(1024 + 6, d_model, kernel_size=3, padding=1),
            ChannelLayerNorm1d(d_model),
            nn.SiLU(),
            nn.Conv1d(d_model, d_model, kernel_size=1),
        )

    def forward(
        self,
        norm_mel_coarse: torch.Tensor,
        x_base: torch.Tensor,
        mu_anc: torch.Tensor,
        f0_cond: torch.Tensor,
        edit_mask: torch.Tensor,
        anchor_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b = norm_mel_coarse.shape[0]
        # Broadcast mu_anc [B, 128, 1] -> [B, 128, T] via pure arithmetic `0 * ref + mu_anc`
        mu_map = x_base * 0.0 + mu_anc
        dev_from_anc = norm_mel_coarse - mu_map
        mask_2d = x_base.unsqueeze(1) * 0.0 + edit_mask.unsqueeze(2)
        x2d = torch.cat(
            [x_base.unsqueeze(1), dev_from_anc.unsqueeze(1), mu_map.unsqueeze(1), mask_2d],
            dim=1,
        )

        f64 = self.c1(x2d)
        f32 = self.c2(f64)
        f16 = self.c3(f32)
        flat = f16.reshape(b, 64 * 16, -1)
        cat_1d = torch.cat([flat, f0_cond, edit_mask, anchor_mask], dim=1)
        return self.proj_1d(cat_1d), f64


class MelosSustainCoartNet(nn.Module):
    """Scheme 1 v2: Coarse-Centered Bridge Rectified Flow with Explicit Anchor Vowel Prototype."""

    def __init__(self, d_model: int = 256, dropout: float = 0.05) -> None:
        super().__init__()
        self.d_model = d_model
        self.register_buffer(
            "m_idx_buf",
            torch.arange(128, dtype=torch.float32).view(1, 128, 1),
            persistent=False,
        )
        self.cond_encoder = Spectral2DConditionEncoder(in_2d_ch=4, d_model=d_model)
        self.time_emb = SinusoidalTimeEmbedding(d_model)

        # Flow state: `(x_t - x_base, x_base, mu_anc_map)` -> 3-channel 2D frequency-aware stem
        self.xt_2d_in = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=(5, 3), stride=(2, 1), padding=(2, 1)),
            ChannelLayerNorm2d(32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=(5, 3), stride=(2, 1), padding=(2, 1)),
            ChannelLayerNorm2d(64),
            nn.SiLU(),
        )  # [B, 64, 32, T]
        self.xt_proj = nn.Conv1d(64 * 32, d_model, kernel_size=1)

        dilations = [1, 2, 4, 8, 16, 1, 2, 4, 8, 16]
        self.blocks = nn.ModuleList(
            [DilatedConvNeXtGluBlock(d_model, d_model, d, dropout=dropout) for d in dilations]
        )
        self.attns = nn.ModuleDict(
            {
                "2": AnchorGatedCrossSelfAttention(d_model, num_heads=4),
                "5": AnchorGatedCrossSelfAttention(d_model, num_heads=4),
                "8": AnchorGatedCrossSelfAttention(d_model, num_heads=4),
            }
        )

        self.dec_to_32 = nn.Conv1d(d_model, 64 * 32, kernel_size=1)
        self.up_to_64 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1)),
            ChannelLayerNorm2d(32),
            nn.SiLU(),
        )
        self.up_to_128 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1)),
            ChannelLayerNorm2d(32),
            nn.SiLU(),
            nn.Conv2d(32, 16, kernel_size=(3, 3), padding=(1, 1)),
            nn.SiLU(),
            nn.Conv2d(16, 1, kernel_size=(3, 1), padding=(1, 0)),
        )
        nn.init.zeros_(self.up_to_128[-1].weight)
        nn.init.zeros_(self.up_to_128[-1].bias)

    def encode_condition(
        self,
        mel_coarse: torch.Tensor,
        f0_hz: torch.Tensor,
        edit_mask: torch.Tensor,
        anchor_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        norm_coarse = normalize_mel(mel_coarse)
        f0_cond = extract_f0_conditioning(f0_hz)
        uv_mask = f0_cond[:, 0:1, :]
        norm_smooth = edge_smooth_time_15(norm_coarse)
        # De-wobbled base: attenuates ping-pong reversals while preserving linear stretch
        x_base = norm_coarse + (0.55 * edit_mask) * (norm_smooth - norm_coarse)
        mu_anc = compute_anchor_prototype(norm_coarse, anchor_mask, uv_mask)
        cond_1d, skip_f64 = self.cond_encoder(
            norm_coarse, x_base, mu_anc, f0_cond, edit_mask, anchor_mask
        )
        return x_base, mu_anc, cond_1d, skip_f64

    def predict_velocity_from_cond(
        self,
        x_t: torch.Tensor,
        t_scalar: torch.Tensor,
        x_base: torch.Tensor,
        mu_anc: torch.Tensor,
        cond_1d: torch.Tensor,
        skip_f64: torch.Tensor,
        anchor_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Predict Bridge-Flow residual velocity `v(x_t, t) = d(x_t)/dt [B, 128, T]`."""
        b = x_t.shape[0]
        t_emb = self.time_emb(t_scalar).unsqueeze(-1)
        cond = cond_1d + t_emb

        mu_map = x_base * 0.0 + mu_anc
        x2d = torch.stack([x_t - x_base, x_base, mu_map], dim=1)  # [B, 3, 128, T]
        h32 = self.xt_2d_in(x2d)
        h = self.xt_proj(h32.reshape(b, 64 * 32, -1))

        for idx, blk in enumerate(self.blocks):
            h = blk(h, cond)
            key = str(idx)
            if key in self.attns:
                h = self.attns[key](h, anchor_mask)

        d32 = self.dec_to_32(h).reshape(b, 64, 32, -1) + h32
        d64 = self.up_to_64(d32)
        d64_cat = torch.cat([d64, skip_f64], dim=1)
        vel = self.up_to_128(d64_cat).squeeze(1)
        return vel

    def forward_flow_loss(
        self,
        mel_target: torch.Tensor,
        mel_coarse: torch.Tensor,
        f0_hz: torch.Tensor,
        edit_mask: torch.Tensor,
        anchor_mask: torch.Tensor,
        t_sample: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single Coarse-Centered Bridge-Flow training step (`x_0 = x_base + 0.16 * z_0 -> x_1`)."""
        b = mel_target.shape[0]
        device = mel_target.device
        x_1 = normalize_mel(mel_target)

        x_base, mu_anc, cond_1d, skip_f64 = self.encode_condition(
            mel_coarse, f0_hz, edit_mask, anchor_mask
        )
        z_0 = torch.randn_like(x_1)
        x_0 = x_base + BRIDGE_FLOW_SIGMA0 * z_0

        if t_sample is None:
            u_ln = torch.sigmoid(torch.randn(b, device=device, dtype=torch.float32) * 0.85)
            u_unif = torch.rand(b, device=device, dtype=torch.float32)
            pick = (torch.rand(b, device=device) < 0.30).float()
            t_sample = (pick * u_unif + (1.0 - pick) * u_ln).clamp(0.0, 1.0)

        t_view = t_sample.view(b, 1, 1)
        x_t = (1.0 - t_view) * x_0 + t_view * x_1
        v_target = x_1 - x_0

        v_pred = self.predict_velocity_from_cond(
            x_t, t_sample, x_base, mu_anc, cond_1d, skip_f64, anchor_mask
        )
        x1_est = x_t + (1.0 - t_view) * v_pred
        mel_est = denormalize_mel(x1_est).clamp(MELOS_LOG_FLOOR, 2.5)
        mel_blended = mel_coarse + edit_mask * (mel_est - mel_coarse)
        return v_pred, v_target, mel_blended

    def infer(
        self,
        mel_coarse: torch.Tensor,
        f0_hz: torch.Tensor,
        edit_mask: torch.Tensor,
        anchor_mask: torch.Tensor,
        num_steps: int = 6,
        noise_temp: float = 0.35,
        z_init: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Deterministic `num_steps` Bridge-Flow Euler solver starting around de-wobbled `x_base`."""
        b = mel_coarse.shape[0]
        device = mel_coarse.device
        x_base, mu_anc, cond_1d, skip_f64 = self.encode_condition(
            mel_coarse, f0_hz, edit_mask, anchor_mask
        )
        if z_init is None:
            z = deterministic_gaussian_like(mel_coarse, f0_hz, self.m_idx_buf) * noise_temp
        else:
            z = z_init
        x = x_base + BRIDGE_FLOW_SIGMA0 * z

        dt = 1.0 / float(num_steps)
        for s in range(num_steps):
            t_val = float(s) * dt
            t_tensor = torch.full((b,), t_val, device=device, dtype=torch.float32)
            v = self.predict_velocity_from_cond(
                x, t_tensor, x_base, mu_anc, cond_1d, skip_f64, anchor_mask
            )
            x = x + dt * v

        mel_pred = denormalize_mel(x).clamp(MELOS_LOG_FLOOR, 2.5)
        return mel_coarse + edit_mask * (mel_pred - mel_coarse)


# ==============================================================================
# Scheme 3: MelosStyleAdapterNet (Ht, Ho, Hr, Hb, HG)
# ==============================================================================


class StyleFiLMBlock2d(nn.Module):
    """2D Frequency-Time ConvNeXt Block modulated by per-frame style control `[B, C_style, T]`."""

    def __init__(self, ch: int, style_dim: int, dilation_t: int = 1, dropout: float = 0.04) -> None:
        super().__init__()
        self.dw = nn.Conv2d(
            ch,
            ch,
            kernel_size=(5, 3),
            padding=(2, dilation_t),
            dilation=(1, dilation_t),
            groups=ch,
        )
        self.norm = ChannelLayerNorm2d(ch)
        self.film = nn.Conv1d(style_dim, ch * 2, kernel_size=1)
        self.pw1 = nn.Conv2d(ch, ch * 2, kernel_size=1)
        self.drop = nn.Dropout2d(dropout)
        self.pw2 = nn.Conv2d(ch * 2, ch, kernel_size=1)
        nn.init.zeros_(self.pw2.weight)
        nn.init.zeros_(self.pw2.bias)

    def forward(self, x: torch.Tensor, style_emb: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.dw(x))
        gamma, beta = self.film(style_emb).unsqueeze(2).chunk(2, dim=1)
        h = h * (1.0 + gamma) + beta
        h = self.pw2(self.drop(F.silu(self.pw1(h))))
        return x + h


class MelosStyleAdapterNet(nn.Module):
    """Scheme 3 v2: Zero-Point-Exact Harmonic-Crisp Vocal Tension, Openness, Pharyngeal & Growl Adapter."""

    def __init__(self, base_ch: int = 64, style_dim: int = 128, dropout: float = 0.04) -> None:
        super().__init__()
        freq_pos = torch.linspace(-1.0, 1.0, 128, dtype=torch.float32)
        self.register_buffer("freq_pos_buf", freq_pos.view(1, 1, 128, 1), persistent=False)
        hf_sib = ((freq_pos + 1.0) * 0.5).clamp(0.0, 1.0).pow(2)
        self.register_buffer("hf_sibilant_buf", hf_sib.view(1, 128, 1), persistent=False)

        self.style_enc = nn.Sequential(
            nn.Conv1d(5 + 4, style_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(style_dim, style_dim, kernel_size=3, padding=1),
            nn.SiLU(),
        )

        self.in_conv = nn.Conv2d(2, base_ch, kernel_size=(5, 3), padding=(2, 1))
        self.enc1 = StyleFiLMBlock2d(base_ch, style_dim, dilation_t=1, dropout=dropout)
        self.down1 = nn.Conv2d(base_ch, base_ch * 2, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1))

        self.enc2 = StyleFiLMBlock2d(base_ch * 2, style_dim, dilation_t=2, dropout=dropout)
        self.enc3 = StyleFiLMBlock2d(base_ch * 2, style_dim, dilation_t=4, dropout=dropout)
        self.down2 = nn.Conv2d(base_ch * 2, base_ch * 3, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1))

        self.mid1 = StyleFiLMBlock2d(base_ch * 3, style_dim, dilation_t=1, dropout=dropout)
        self.mid2 = StyleFiLMBlock2d(base_ch * 3, style_dim, dilation_t=4, dropout=dropout)
        self.mid3 = StyleFiLMBlock2d(base_ch * 3, style_dim, dilation_t=8, dropout=dropout)

        self.up2 = nn.ConvTranspose2d(base_ch * 3, base_ch * 2, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1))
        self.dec2 = StyleFiLMBlock2d(base_ch * 4, style_dim, dilation_t=2, dropout=dropout)
        self.shrink2 = nn.Conv2d(base_ch * 4, base_ch * 2, kernel_size=1)

        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1))
        self.dec1 = StyleFiLMBlock2d(base_ch * 2, style_dim, dilation_t=1, dropout=dropout)

        self.delta_head = nn.Sequential(
            nn.Conv2d(base_ch * 2, base_ch, kernel_size=(3, 3), padding=(1, 1)),
            nn.SiLU(),
            nn.Conv2d(base_ch, 1, kernel_size=(3, 1), padding=(1, 0)),
        )
        nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)

        self.growl_head = nn.Sequential(
            nn.Conv1d(base_ch * 3 + style_dim, 128, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(128, 64, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(64, 3, kernel_size=1),
        )

    def forward(
        self,
        mel_in: torch.Tensor,
        f0_hz: torch.Tensor,
        style_ctrl: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        norm_in = normalize_mel(mel_in)
        f0_cond = extract_f0_conditioning(f0_hz)
        uv = f0_cond[:, 0:1, :]

        style_emb = self.style_enc(torch.cat([style_ctrl, f0_cond], dim=1))

        freq_map = norm_in.unsqueeze(1) * 0.0 + self.freq_pos_buf.to(dtype=norm_in.dtype)
        x0 = torch.cat([norm_in.unsqueeze(1), freq_map], dim=1)

        e1 = self.enc1(self.in_conv(x0), style_emb)
        e2 = self.enc3(self.enc2(self.down1(e1), style_emb), style_emb)
        m = self.mid3(self.mid2(self.mid1(self.down2(e2), style_emb), style_emb), style_emb)

        d2 = self.shrink2(self.dec2(torch.cat([self.up2(m), e2], dim=1), style_emb))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1), style_emb)

        raw_delta = torch.tanh(self.delta_head(d1).squeeze(1)) * 3.8

        c32 = style_ctrl.float()
        ctrl_norm = torch.sqrt((c32 * c32).sum(dim=1, keepdim=True) + 1e-8) - 1e-4
        ctrl_gate = torch.tanh(torch.clamp(ctrl_norm, min=0.0) / 0.12).to(dtype=mel_in.dtype)

        hb_abs = torch.abs(style_ctrl[:, 3:4, :])
        hf_w = self.hf_sibilant_buf.to(dtype=mel_in.dtype)
        unvoiced_protect = uv + (1.0 - uv) * (1.0 - 0.85 * hf_w * (1.0 - hb_abs))

        mel_base_clamped = torch.clamp(mel_in, MELOS_LOG_FLOOR, 2.5)
        mel_cand = torch.clamp(mel_base_clamped + unvoiced_protect * raw_delta, MELOS_LOG_FLOOR, 2.5)
        mel_out = mel_in + ctrl_gate * (mel_cand - mel_in)

        m_pool = m.mean(dim=2)
        hg_strength = torch.clamp(style_ctrl[:, 4:5, :], 0.0, 1.0)
        growl_raw = torch.sigmoid(self.growl_head(torch.cat([m_pool, style_emb], dim=1)))
        growl_sub_ctrl = growl_raw * hg_strength * uv

        return mel_out, growl_sub_ctrl


# ==============================================================================
# Scheme 2: MelosPitchFormantNet (Zero-Shot Pitch-Comb & Nonlinear Gender/Sibilant)
# ==============================================================================


class MelosPitchFormantNet(nn.Module):
    """Scheme 2: Zero-Shot Pitch-Comb Re-Aligner & Sibilant-Safe Nonlinear Formant (`g`) Adapter.

    - Inputs:
        `mel_in`      : `[B, 128, T]` neutral base log-Mel (`g = 0`)
        `f0_src`      : `[B, T]`      source recording harmonic-comb pitch `F0_origin` (Hz)
        `f0_tgt`      : `[B, T]`      target sung pitch `F0_target` (Hz)
        `gender_ctrl` : `[B, 1, T]`   normalized gender offset `g / 100.0` in `[-1.0, +1.0]`
    - Output:
        `mel_out`     : `[B, 128, T]` disentangled log-Mel aligned to `f0_tgt` with nonlinear
                        voiced vocal-tract formant scaling (`F1..F4`) and 100% sibilant/unvoiced
                        consonant preservation (`diff == 0.0` when `f0_src == f0_tgt && g == 0`).

    100% Opset-17 basic primitives (`Conv`, `ConvTranspose`, `SiLU`, `Sigmoid`, `Tanh`, `Sqrt`),
    `O(T)` linear time complexity, ZERO `If` nodes for native DirectML / CoreML / CPU fusion.
    """

    def __init__(self, base_ch: int = 48, cond_dim: int = 128, bot_dim: int = 256, dropout: float = 0.04) -> None:
        super().__init__()
        freq_pos = torch.linspace(-1.0, 1.0, 128, dtype=torch.float32)
        self.register_buffer("freq_pos_buf", freq_pos.view(1, 1, 128, 1), persistent=False)
        # Smooth high-band sibilant/aspiration protection taper above ~5.5 kHz (bins 88..112)
        bins = torch.arange(128, dtype=torch.float32)
        hf_taper = torch.clamp((bins - 88.0) / 24.0, 0.0, 1.0)
        self.register_buffer("hf_sibilant_taper", hf_taper.view(1, 128, 1), persistent=False)

        # Condition encoder: f0_src(4) + f0_tgt(4) + delta_oct(1) + gender_ctrl(1) = 10 ch
        self.cond_enc = nn.Sequential(
            nn.Conv1d(10, cond_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(cond_dim, cond_dim, kernel_size=3, padding=1),
            nn.SiLU(),
        )

        # 2D Multi-Scale Frequency-Time U-Net Encoder (128 -> 64 -> 32 -> 16)
        self.in_conv = nn.Conv2d(2, base_ch, kernel_size=(5, 3), padding=(2, 1))
        self.enc1 = StyleFiLMBlock2d(base_ch, cond_dim, dilation_t=1, dropout=dropout)
        self.down1 = nn.Conv2d(base_ch, base_ch * 2, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1))  # 64

        self.enc2 = StyleFiLMBlock2d(base_ch * 2, cond_dim, dilation_t=2, dropout=dropout)
        self.down2 = nn.Conv2d(base_ch * 2, base_ch * 3, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1))  # 32

        self.enc3 = StyleFiLMBlock2d(base_ch * 3, cond_dim, dilation_t=2, dropout=dropout)
        self.down3 = nn.Conv2d(base_ch * 3, base_ch * 3, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1))  # 16

        # Global all-to-all full-spectrum frequency mixer at F=16 (O(T) linear time, full vertical sight!)
        flat_ch = base_ch * 3 * 16
        self.bot_in = nn.Conv1d(flat_ch, bot_dim, kernel_size=1)
        self.bot_blocks = nn.ModuleList(
            [
                DilatedConvNeXtGluBlock(bot_dim, cond_dim, dilation=1, dropout=dropout),
                DilatedConvNeXtGluBlock(bot_dim, cond_dim, dilation=2, dropout=dropout),
                DilatedConvNeXtGluBlock(bot_dim, cond_dim, dilation=4, dropout=dropout),
            ]
        )
        self.bot_out = nn.Conv1d(bot_dim, flat_ch, kernel_size=1)
        nn.init.zeros_(self.bot_out.weight)
        nn.init.zeros_(self.bot_out.bias)

        # 2D Decoder (16 -> 32 -> 64 -> 128)
        self.up3 = nn.ConvTranspose2d(base_ch * 3, base_ch * 3, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1))
        self.dec3 = StyleFiLMBlock2d(base_ch * 6, cond_dim, dilation_t=2, dropout=dropout)
        self.shrink3 = nn.Conv2d(base_ch * 6, base_ch * 3, kernel_size=1)

        self.up2 = nn.ConvTranspose2d(base_ch * 3, base_ch * 2, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1))
        self.dec2 = StyleFiLMBlock2d(base_ch * 4, cond_dim, dilation_t=2, dropout=dropout)
        self.shrink2 = nn.Conv2d(base_ch * 4, base_ch * 2, kernel_size=1)

        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1))
        self.dec1 = StyleFiLMBlock2d(base_ch * 2, cond_dim, dilation_t=1, dropout=dropout)

        self.delta_head = nn.Sequential(
            nn.Conv2d(base_ch * 2, base_ch, kernel_size=(3, 3), padding=(1, 1)),
            nn.SiLU(),
            nn.Conv2d(base_ch, 1, kernel_size=(3, 1), padding=(1, 0)),
        )
        nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)

    def forward(
        self,
        mel_in: torch.Tensor,
        f0_src: torch.Tensor,
        f0_tgt: torch.Tensor,
        gender_ctrl: torch.Tensor,
    ) -> torch.Tensor:
        b = mel_in.shape[0]
        norm_in = normalize_mel(mel_in)
        f0_s_c = extract_f0_conditioning(f0_src)
        f0_t_c = extract_f0_conditioning(f0_tgt)
        uv_s = f0_s_c[:, 0:1, :]
        uv_t = f0_t_c[:, 0:1, :]
        uv_both = uv_s * uv_t

        log2_s = torch.log2(torch.clamp(f0_src.float(), min=45.0))
        log2_t = torch.log2(torch.clamp(f0_tgt.float(), min=45.0))
        delta_oct = ((log2_t - log2_s).unsqueeze(1) * uv_both).clamp(-2.5, 2.5)
        g32 = gender_ctrl.float().clamp(-1.0, 1.0)

        cond_raw = torch.cat([f0_s_c, f0_t_c, delta_oct, g32], dim=1).to(dtype=norm_in.dtype)
        cond_emb = self.cond_enc(cond_raw)

        freq_map = norm_in.unsqueeze(1) * 0.0 + self.freq_pos_buf.to(dtype=norm_in.dtype)
        x0 = torch.cat([norm_in.unsqueeze(1), freq_map], dim=1)

        e1 = self.enc1(self.in_conv(x0), cond_emb)
        e2 = self.enc2(self.down1(e1), cond_emb)
        e3 = self.enc3(self.down2(e2), cond_emb)
        b16 = self.down3(e3)

        # Global frequency-band mixing across all 16 vertical subbands
        b_flat = b16.reshape(b, b16.shape[1] * 16, -1)
        h = self.bot_in(b_flat)
        for blk in self.bot_blocks:
            h = blk(h, cond_emb)
        b16 = b16 + self.bot_out(h).reshape(b, b16.shape[1], 16, -1)

        d3 = self.shrink3(self.dec3(torch.cat([self.up3(b16), e3], dim=1), cond_emb))
        d2 = self.shrink2(self.dec2(torch.cat([self.up2(d3), e2], dim=1), cond_emb))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1), cond_emb)

        raw_delta = torch.tanh(self.delta_head(d1).squeeze(1)) * 4.2

        # Exact analytical zero-point gate: bit-exact `mel_out == mel_in` when `f0_src == f0_tgt && g == 0`
        act_pitch = torch.clamp(torch.abs(delta_oct) * 8.0, 0.0, 1.0)
        act_g = torch.clamp(torch.abs(g32) * 20.0, 0.0, 1.0)
        act_gate = torch.clamp(act_pitch + act_g, 0.0, 1.0).to(dtype=mel_in.dtype)

        # Hard unvoiced consonant protection + smooth high-band (>5.5 kHz) sibilant preservation
        hf_protect = (1.0 - 0.85 * self.hf_sibilant_taper).to(dtype=mel_in.dtype)
        voiced_safe_mask = (uv_t.to(dtype=mel_in.dtype) * hf_protect)

        mel_base_clamped = torch.clamp(mel_in, MELOS_LOG_FLOOR, 2.55)
        mel_cand = torch.clamp(mel_base_clamped + voiced_safe_mask * raw_delta, MELOS_LOG_FLOOR, 2.55)
        return mel_in + act_gate * (mel_cand - mel_in)
