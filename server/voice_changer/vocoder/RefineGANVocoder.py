"""
Embedded RefineGAN decoder for RVC voice changer.

Key design:
  - SineGenerator: synthesises harmonic excitation from F0
  - AdaIN: adaptive instance normalisation with learnable Gaussian noise
  - ResBlock: stacked dilated + unit-dilation conv residual pairs
  - ParallelResBlock: three parallel ResBlocks (kernels 3/7/11) averaged
  - _RefineGANGenerator:
      F0 → SineGenerator → pre_conv → sinc-kaiser multi-scale downsamples
      z   → mel_conv (+ speaker cond) → concat with lowest F0 scale
           → iterative Upsample + ParallelResBlock (fusing each F0 scale)
           → conv_post + tanh → waveform
"""

import math
import logging
from typing import Any, List, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchaudio import transforms as tat

try:
    from torch.nn.utils.parametrizations import weight_norm
except ImportError:          # PyTorch < 1.8 fallback
    from torch.nn.utils import weight_norm  # type: ignore[assignment]

from torch.nn.utils import remove_weight_norm

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers (inlined to avoid dependency on Applio's commons module)
# ---------------------------------------------------------------------------

def _safe_remove_weight_norm(m: nn.Module) -> None:
    """Safely remove weight norm or parametrization hook from a module."""
    if not isinstance(m, nn.Module):
        return
    # PyTorch 2.0+ parametrizations
    try:
        from torch.nn.utils.parametrize import remove_parametrizations
        if hasattr(m, "parametrizations") and "weight" in m.parametrizations:
            remove_parametrizations(m, "weight")
            return
    except Exception:
        pass
    # Legacy PyTorch weight_norm hook
    try:
        remove_weight_norm(m)
    except Exception:
        pass


def _get_padding(kernel_size: int, dilation: int = 1) -> int:
    """Same-length padding for a causal-free dilated Conv1d."""
    return (kernel_size * dilation - dilation) // 2


def _init_weights(m: nn.Module, mean: float = 0.0, std: float = 0.01) -> None:
    """Initialise Conv weight with a small normal distribution."""
    if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)):
        m.weight.data.normal_(mean, std)


def _precompute_kaiser_sinc_kernel(
    orig_ratio: int,
    new_ratio: int,
    lowpass_filter_width: int = 64,
    rolloff: float = 0.9475937167399596,
    beta: float = 14.769656459379492,
) -> torch.Tensor:
    """
    Precompute a Kaiser-windowed sinc FIR resampling kernel (polyphase form).

    Returns shape (new_ratio, 1, 2*width) for use with F.conv1d(stride=orig_ratio).
    Functionally identical to torchaudio.functional.resample(sinc_interp_kaiser)
    but materialised once at __init__ so it can live as an nn.Buffer and be
    cast to any dtype (including FP16) via the normal .to() / .half() path.

    Algorithm mirrors torchaudio/_resample.py::_get_sinc_resample_kernel.
    """
    import math as _math
    base_freq = min(orig_ratio, new_ratio) * rolloff
    width = _math.ceil(lowpass_filter_width * orig_ratio / base_freq)

    kernels = []
    for i in range(new_ratio):
        t = torch.arange(-width, width, dtype=torch.float64) + i / new_ratio
        t = t * base_freq / orig_ratio
        t = t.clamp(-lowpass_filter_width, lowpass_filter_width)

        # Sinc  sinc(πt) = sin(πt)/(πt), with sinc(0)=1
        kernel = torch.where(
            t == 0,
            torch.ones_like(t),
            torch.sin(_math.pi * t) / (_math.pi * t),
        )
        # Kaiser window  I₀(β√(1-(t/M)²)) / I₀(β)
        arg = beta * torch.sqrt(torch.clamp(1.0 - (t / lowpass_filter_width) ** 2, min=0.0))
        window = torch.special.i0(arg) / torch.special.i0(torch.tensor(beta, dtype=torch.float64))
        kernel = kernel * window
        kernels.append(kernel)

    scale = base_freq / orig_ratio
    out = torch.stack(kernels).view(new_ratio, 1, -1).float() * scale
    return out  # (new_ratio, 1, 2*width)


# ---------------------------------------------------------------------------
# RefineGAN building blocks
# ---------------------------------------------------------------------------

class _Fp32Resample(nn.Module):
    """Precomputed Kaiser-sinc resampler that preserves float32 kernel precision across .half() calls."""

    def __init__(
        self,
        orig_freq: int,
        new_freq: int,
        lowpass_filter_width: int = 64,
        rolloff: float = 0.9475937167399596,
        beta: float = 14.769656459379492,
    ):
        super().__init__()
        self.resampler = tat.Resample(
            orig_freq=orig_freq,
            new_freq=new_freq,
            lowpass_filter_width=lowpass_filter_width,
            rolloff=rolloff,
            resampling_method="sinc_interp_kaiser",
            beta=beta,
            dtype=torch.float32,
        )

    def _apply(self, fn):
        orig_kernel = getattr(self.resampler, "kernel", None)
        if orig_kernel is not None:
            probe_out = fn(torch.empty(0, dtype=torch.float32, device=orig_kernel.device))
            target_device = probe_out.device
            super()._apply(fn)
            self.resampler.kernel = orig_kernel.to(device=target_device, dtype=torch.float32)
        else:
            super()._apply(fn)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.resampler(x.float())


class _SineGenerator(nn.Module):
    """
    Harmonic sine excitation source driven by F0.

    Generates voiced sine waves + harmonics; replaces them with Gaussian
    noise in unvoiced regions.

    Args:
        samp_rate       : audio sample rate (Hz)
        harmonic_num    : number of additional harmonic overtones (0 = F0 only)
        sine_amp        : amplitude of sine waveforms
        noise_std       : std-dev of additive Gaussian noise for voiced regions
        voiced_threshold: F0 threshold below which a frame is treated as unvoiced
    """

    def __init__(
        self,
        samp_rate: int,
        harmonic_num: int = 0,
        sine_amp: float = 0.1,
        noise_std: float = 0.003,
        voiced_threshold: float = 0.0,
        dc_offset_correction: bool = False,
    ):
        super().__init__()
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        self.harmonic_num = harmonic_num
        self.dim = harmonic_num + 1
        self.sampling_rate = samp_rate
        self.voiced_threshold = voiced_threshold
        self.dc_offset_correction = dc_offset_correction

        # Linearly mix harmonics → 1 channel, then apply tanh
        self.merge = nn.Sequential(
            nn.Linear(self.dim, 1, bias=False),
            nn.Tanh(),
        )

    def _f02uv(self, f0: torch.Tensor) -> torch.Tensor:
        """Binary voiced/unvoiced mask from F0 values."""
        return (f0 > self.voiced_threshold).float()

    def _f02sine(
        self, f0_values: torch.Tensor, init_phase: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Convert F0 (B, T, dim) to sine waves (B, T, dim).
        Uses phase accumulation to handle discontinuities at pitch changes.
        """
        rad_values = (f0_values / self.sampling_rate) % 1.0

        # Random initial phase for harmonics (not for the fundamental)
        if self.harmonic_num > 0:
            rand_ini = torch.rand(
                f0_values.shape[0], f0_values.shape[2],
                device=f0_values.device, dtype=f0_values.dtype,
            )
            rand_ini[:, 0].zero_()
            rad_values[:, 0, :].add_(rand_ini)

        # Cumulative phase with wrap-around correction
        tmp = torch.cumsum(rad_values, dim=1) % 1.0
        idx = (tmp[:, 1:, :] - tmp[:, :-1, :]) < 0
        shift = torch.zeros_like(rad_values)
        shift[:, 1:, :] = idx.to(rad_values.dtype) * -1.0

        phase_acc = torch.cumsum(rad_values + shift, dim=1)
        if init_phase is not None:
            harm_mult = torch.arange(
                1, self.dim + 1, device=rad_values.device, dtype=rad_values.dtype
            ).reshape(1, 1, -1)
            phase_acc = phase_acc + init_phase.to(
                device=rad_values.device, dtype=rad_values.dtype
            ).reshape(1, 1, 1) * harm_mult

        sines = torch.sin(phase_acc * (2.0 * math.pi))
        return sines

    def forward(
        self, f0: torch.Tensor, init_phase: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            f0: (B, T, 1) — F0 contour at waveform sample rate
        Returns:
            (B, T, 1) — harmonic + noise excitation signal
        """
        # Phase accumulation via cumsum is precision-sensitive: always run in float32
        # to avoid overflow when operating in FP16 mode (float16 max ≈ 65504).
        target_dtype = f0.dtype
        f0_fp32 = f0.float()
        with torch.no_grad():
            if self.harmonic_num > 0:
                f0_buf = torch.zeros(
                    f0_fp32.shape[0], f0_fp32.shape[1], self.dim,
                    device=f0_fp32.device, dtype=torch.float32
                )
                f0_buf[:, :, 0] = f0_fp32[:, :, 0]
                for i in range(self.harmonic_num):
                    f0_buf[:, :, i + 1] = f0_buf[:, :, 0] * (i + 2)
            else:
                f0_buf = f0_fp32

            sine_waves = self._f02sine(f0_buf, init_phase=init_phase) * self.sine_amp

            uv = self._f02uv(f0_fp32)
            noise_amp = uv * self.noise_std + (1.0 - uv) * (self.sine_amp / 3.0)
            noise = noise_amp * torch.randn_like(sine_waves)

            sine_waves = sine_waves * uv + noise

        if self.dc_offset_correction:
            sine_waves = sine_waves - sine_waves.mean(dim=1, keepdim=True)

        return self.merge(sine_waves.to(target_dtype))


class _AdaIN(nn.Module):
    """
    Adaptive Instance Normalisation with learnable Gaussian noise injection.

    A tiny learnable scale controls the variance of per-sample noise,
    allowing the generator to model stochastic fine structure.
    """

    def __init__(self, channels: int, leaky_relu_slope: float = 0.2):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels) * 1e-4)
        self.leaky_relu_slope = leaky_relu_slope
        self.activation = nn.LeakyReLU(leaky_relu_slope)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gaussian = torch.randn_like(x)
        gaussian.mul_(self.weight.view(1, -1, 1))
        gaussian.add_(x)
        return F.leaky_relu(gaussian, self.leaky_relu_slope, inplace=True)


class _ResBlock(nn.Module):
    """
    Residual block: for each dilation d, applies
        x ← x + Conv1d(LReLU(Conv1d(LReLU(x), d)), 1)
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int = 7,
        dilation: tuple = (1, 3, 5),
        leaky_relu_slope: float = 0.2,
    ):
        super().__init__()
        self.leaky_relu_slope = leaky_relu_slope

        self.convs1 = nn.ModuleList([
            weight_norm(
                nn.Conv1d(
                    channels, channels, kernel_size,
                    dilation=d,
                    padding=_get_padding(kernel_size, d),
                )
            )
            for d in dilation
        ])
        self.convs1.apply(_init_weights)

        self.convs2 = nn.ModuleList([
            weight_norm(
                nn.Conv1d(
                    channels, channels, kernel_size,
                    dilation=1,
                    padding=_get_padding(kernel_size, 1),
                )
            )
            for _ in dilation
        ])
        self.convs2.apply(_init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, self.leaky_relu_slope)
            xt = c1(xt)
            xt = F.leaky_relu(xt, self.leaky_relu_slope, inplace=True)
            xt = c2(xt)
            xt.add_(x)
            x = xt
        return x

    def remove_weight_norm(self):
        for c in list(self.convs1) + list(self.convs2):
            _safe_remove_weight_norm(c)


class _ParallelResBlock(nn.Module):
    """
    Parallel multi-kernel residual block with AdaIN.

    Applies ``len(kernel_sizes)`` independent ResBlocks in parallel and
    returns their mean — each wrapped by two AdaIN layers.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_sizes: tuple = (3, 7, 11),
        dilation: tuple = (1, 3, 5),
        leaky_relu_slope: float = 0.2,
    ):
        super().__init__()

        self.input_conv = nn.Conv1d(in_channels, out_channels, 7, padding=3)
        self.input_conv.apply(_init_weights)

        self.blocks = nn.ModuleList([
            nn.Sequential(
                _AdaIN(channels=out_channels, leaky_relu_slope=leaky_relu_slope),
                _ResBlock(
                    out_channels,
                    kernel_size=ks,
                    dilation=dilation,
                    leaky_relu_slope=leaky_relu_slope,
                ),
                _AdaIN(channels=out_channels, leaky_relu_slope=leaky_relu_slope),
            )
            for ks in kernel_sizes
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_conv(x)
        # average across the parallel branches (TorchScript-friendly without intermediate stack)
        acc: Optional[torch.Tensor] = None
        for blk in self.blocks:
            y = blk(x)
            if acc is None:
                acc = y
            else:
                acc.add_(y)
        assert acc is not None
        acc.mul_(1.0 / float(len(self.blocks)))
        return acc

    def remove_weight_norm(self):
        _safe_remove_weight_norm(self.input_conv)
        for blk in self.blocks:
            if hasattr(blk, "__getitem__") and len(blk) > 1 and hasattr(blk[1], "remove_weight_norm"):
                blk[1].remove_weight_norm()


class _RefineGANGenerator(nn.Module):
    """
    RefineGAN Generator.

    Forward:
        mel  : (B, num_mels, T)      — latent z from the VITS flow model
        f0   : (B, T)                — F0 in Hz (0 = unvoiced)
        g    : (B, gin_channels, 1)  — speaker embedding (optional)
    Returns:
        (B, 1, T × upp)              — audio waveform in [-1, 1]

    Architecture:
        1. F0 → upsample to waveform length → SineGenerator → pre_conv
           → sinc-kaiser anti-alias downsamples × len(upsample_rates)
        2. mel_conv(mel) [+ cond(g)] → concat with coarsest F0 branch
        3. Iterative Upsample(linear) + cat(F0 branch) + ParallelResBlock
        4. conv_post → tanh
    """

    def __init__(
        self,
        sample_rate: int = 32000,
        upsample_rates: tuple = (10, 8, 2, 2),   # product = 320 → 100 fps @ 32 kHz
        num_mels: int = 192,                       # RVC inter_channels
        start_channels: int = 16,
        gin_channels: int = 256,
        upsample_initial_channel: int = 512,
        leaky_relu_slope: float = 0.2,
    ):
        super().__init__()
        self.upsample_rates = upsample_rates
        self.leaky_relu_slope = leaky_relu_slope
        self.upp: int = int(math.prod(upsample_rates))

        # --- Harmonic source ---
        self.m_source = _SineGenerator(sample_rate)

        # 1-channel sine → start_channels
        self.pre_conv = weight_norm(
            nn.Conv1d(1, start_channels, 7, padding=3)
        )

        # Multi-scale F0 downsampling branches with precomputed Kaiser-sinc kernels
        channels = start_channels
        size = self.upp
        self.downsample_blocks = nn.ModuleList()
        self.down_resamplers = nn.ModuleList()
        self.df0: list = []                       # [(old_T_factor, new_T_factor), …]
        for i, _ in enumerate(upsample_rates):
            new_size = int(size / upsample_rates[-(i + 1)])
            self.df0.append((size, new_size))
            g = math.gcd(size, new_size)
            self.down_resamplers.append(
                _Fp32Resample(
                    orig_freq=size // g,
                    new_freq=new_size // g,
                    lowpass_filter_width=16,
                    rolloff=0.9475937167399596,
                    beta=14.769656459379492,
                )
            )
            size = new_size
            new_ch = channels * 2
            self.downsample_blocks.append(
                weight_norm(nn.Conv1d(channels, new_ch, 7, padding=3))
            )
            channels = new_ch

        # --- Mel / latent z projection ---
        ch = upsample_initial_channel
        self.mel_conv = weight_norm(
            nn.Conv1d(num_mels, ch // 2, 7, padding=3)
        )
        self.mel_conv.apply(_init_weights)

        self.has_cond = gin_channels > 0
        if self.has_cond:
            self.cond = nn.Conv1d(gin_channels, ch // 2, 1)
        else:
            self.cond = nn.Identity()

        # --- Decoder ---
        self.upsample_blocks = nn.ModuleList()
        self.upsample_conv_blocks = nn.ModuleList()
        for rate in upsample_rates:
            new_ch = ch // 2
            self.upsample_blocks.append(
                nn.Upsample(scale_factor=rate, mode="linear")
            )
            # in_channels = ch (mel branch) + ch // 4 (F0 branch at this scale)
            self.upsample_conv_blocks.append(
                _ParallelResBlock(
                    in_channels=ch + ch // 4,
                    out_channels=new_ch,
                    kernel_sizes=(3, 7, 11),
                    dilation=(1, 3, 5),
                    leaky_relu_slope=leaky_relu_slope,
                )
            )
            ch = new_ch

        self.conv_post = weight_norm(
            nn.Conv1d(ch, 1, 7, padding=3, bias=False)
        )
        self.conv_post.apply(_init_weights)

    def forward(
        self,
        mel: torch.Tensor,
        f0: torch.Tensor,
        g: Optional[torch.Tensor] = None,
        n_res: Optional[int] = None,
        init_phase: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        target_dtype = self.pre_conv.weight.dtype
        mel = mel.to(target_dtype)
        f0 = f0.to(target_dtype)
        if g is not None:
            g = g.to(target_dtype)

        if n_res is not None:
            if n_res != mel.shape[-1]:
                mel = F.interpolate(mel, size=n_res, mode="linear")
            if n_res != f0.shape[-1]:
                orig_f0_len = f0.shape[-1]
                f0 = (
                    F.interpolate(f0.unsqueeze(1).float(), size=n_res, mode="nearest").squeeze(1)
                    * (orig_f0_len / float(n_res))
                ).to(target_dtype)

        f0_frames = mel.shape[-1]

        # Upsample F0 to full waveform resolution without voiced/unvoiced boundary chirps:
        # extend neighboring voiced F0 into adjacent unvoiced frames before linear interpolation,
        # then mask strictly by frame-level nearest-upsampled voiced flags.
        voiced = f0 > 0.0
        f0_prev = torch.cat([f0[:, :1], f0[:, :-1]], dim=1)
        f0_next = torch.cat([f0[:, 1:], f0[:, -1:]], dim=1)
        both_voiced = (f0_prev > 0.0) & (f0_next > 0.0)
        neighbor_f0 = torch.where(
            both_voiced,
            0.5 * (f0_prev + f0_next),
            torch.where(f0_prev > 0.0, f0_prev, f0_next),
        )
        f0_interp_in = torch.where(voiced, f0, neighbor_f0)
        f0_up = F.interpolate(
            f0_interp_in.unsqueeze(1), size=f0_frames * self.upp, mode="linear"
        )                                                    # (B, 1, T*upp)
        uv_up = F.interpolate(
            voiced.to(target_dtype).unsqueeze(1), size=f0_frames * self.upp, mode="nearest"
        )
        f0_up = f0_up * uv_up

        # Voiced/unvoiced sine harmonics excitation
        har = self.m_source(f0_up.transpose(1, 2), init_phase=init_phase).transpose(1, 2)   # (B, 1, T*upp)

        # pre_conv: 1 ch → start_channels
        x = self.pre_conv(har)

        # Build F0 down-branches using precomputed Kaiser-sinc resamplers
        downs: List[torch.Tensor] = []
        for blk, down_resampler in zip(self.downsample_blocks, self.down_resamplers):
            x = F.leaky_relu(x, self.leaky_relu_slope)
            downs.append(x)
            x = down_resampler(x.float().contiguous()).to(target_dtype)
            x = blk(x)

        # Mel/z projection + optional speaker conditioning
        mel = self.mel_conv(mel)
        if self.has_cond and g is not None:
            mel = mel + self.cond(g)

        # Concat mel branch with the coarsest F0 branch
        x = torch.cat([mel, x], dim=1)

        # Decode: linear upsample + fuse next F0 branch + ParallelResBlock
        n_downs = len(downs)
        for i, (ups, res) in enumerate(zip(self.upsample_blocks, self.upsample_conv_blocks)):
            down = downs[n_downs - 1 - i]
            x = F.leaky_relu(x, self.leaky_relu_slope, inplace=True)
            x = ups(x)
            x = torch.cat([x, down], dim=1)
            x = res(x)

        x = F.leaky_relu(x, self.leaky_relu_slope, inplace=True)
        x = self.conv_post(x)
        return torch.tanh_(x)

    def remove_weight_norm(self):
        _safe_remove_weight_norm(self.pre_conv)
        _safe_remove_weight_norm(self.mel_conv)
        _safe_remove_weight_norm(self.conv_post)
        for blk in self.downsample_blocks:
            _safe_remove_weight_norm(blk)
        for blk in self.upsample_conv_blocks:
            if hasattr(blk, "remove_weight_norm"):
                blk.remove_weight_norm()


# ---------------------------------------------------------------------------
# RefineGAN Next detection & normalization helpers
# ---------------------------------------------------------------------------

_NEXT_PRE_CONV_KEYS = (
    "dec.pre_conv.parametrizations.weight.original0",
    "dec.pre_conv.weight_g",
    "dec.pre_conv.weight",
    "pre_conv.parametrizations.weight.original0",
    "pre_conv.weight_g",
    "pre_conv.weight",
)


def is_refinegan_next_state_dict(state_dict: Mapping[str, Any]) -> bool:
    """Return True if a generator state_dict matches the RefineGAN Next architecture."""
    if not isinstance(state_dict, Mapping):
        return False

    for key in state_dict:
        if key.startswith("dec.filters.") or key.startswith("filters."):
            return True

    for key in _NEXT_PRE_CONV_KEYS:
        tensor = state_dict.get(key)
        if isinstance(tensor, torch.Tensor) and tensor.ndim >= 1 and tensor.shape[0] > 16:
            return True

    return False


def is_refinegan_next_safetensors(sf_handle: Any) -> bool:
    """Return True if a safetensors handle contains a RefineGAN Next generator."""
    keys = list(sf_handle.keys())
    for key in keys:
        if key.startswith("dec.filters.") or key.startswith("filters."):
            return True

    key_set = set(keys)
    for key in _NEXT_PRE_CONV_KEYS:
        if key not in key_set:
            continue
        try:
            shape = sf_handle.get_slice(key).get_shape()
        except Exception:
            shape = sf_handle.get_tensor(key).shape
        if len(shape) >= 1 and shape[0] > 16:
            return True

    return False


def resolve_vocoder_type(
    raw_vocoder: Any,
    state_dict: Optional[Mapping[str, Any]] = None,
) -> str:
    """Normalize vocoder identifier to 'refinegan_next', 'refinegan', or 'embedded'."""
    if not isinstance(raw_vocoder, str):
        return "embedded"

    normalized = raw_vocoder.strip().lower()
    for ch in ("-", "_", " ", "(", ")"):
        normalized = normalized.replace(ch, "")

    if normalized in ("refinegannext", "refineganlegacy"):
        return "refinegan_next"
    if normalized == "refinegan":
        if state_dict is not None and is_refinegan_next_state_dict(state_dict):
            return "refinegan_next"
        return "refinegan"
    return "embedded"


# ---------------------------------------------------------------------------
# RefineGAN Next building blocks (early-2025 Applio pretrains, e.g. KLM50_RFG)
# ---------------------------------------------------------------------------

class _NextResBlock(nn.Module):
    """Residual block with multiple dilated convolutions (RefineGAN Next)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        dilation: tuple = (1, 3, 5),
        leaky_relu_slope: float = 0.2,
    ):
        super().__init__()
        self.leaky_relu_slope = leaky_relu_slope
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.convs1 = nn.ModuleList([
            weight_norm(
                nn.Conv1d(
                    in_channels=in_channels if idx == 0 else out_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    stride=1,
                    dilation=d,
                    padding=_get_padding(kernel_size, d),
                )
            )
            for idx, d in enumerate(dilation)
        ])
        self.convs1.apply(_init_weights)

        self.convs2 = nn.ModuleList([
            weight_norm(
                nn.Conv1d(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    stride=1,
                    dilation=d,
                    padding=_get_padding(kernel_size, d),
                )
            )
            for d in dilation
        ])
        self.convs2.apply(_init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        idx = 0
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, self.leaky_relu_slope)
            xt = c1(xt)
            xt = F.leaky_relu(xt, self.leaky_relu_slope, inplace=True)
            xt = c2(xt)
            if idx != 0 or self.in_channels == self.out_channels:
                xt.add_(x)
            x = xt
            idx += 1
        return x

    def remove_weight_norm(self):
        for c in list(self.convs1) + list(self.convs2):
            _safe_remove_weight_norm(c)


class _NextAdaIN(nn.Module):
    """Adaptive Instance Normalisation layer (RefineGAN Next)."""

    def __init__(self, channels: int, leaky_relu_slope: float = 0.2):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.leaky_relu_slope = leaky_relu_slope
        self.activation = nn.LeakyReLU(leaky_relu_slope)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gaussian = torch.randn_like(x)
        gaussian.mul_(self.weight.view(1, -1, 1))
        gaussian.add_(x)
        return F.leaky_relu(gaussian, self.leaky_relu_slope, inplace=True)


class _NextParallelResBlock(nn.Module):
    """Parallel residual block (RefineGAN Next)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_sizes: tuple = (3, 7, 11),
        dilation: tuple = (1, 3, 5),
        leaky_relu_slope: float = 0.2,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.input_conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=7,
            stride=1,
            padding=3,
        )

        self.blocks = nn.ModuleList([
            nn.Sequential(
                _NextAdaIN(channels=out_channels, leaky_relu_slope=leaky_relu_slope),
                _NextResBlock(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    kernel_size=ks,
                    dilation=dilation,
                    leaky_relu_slope=leaky_relu_slope,
                ),
                _NextAdaIN(channels=out_channels, leaky_relu_slope=leaky_relu_slope),
            )
            for ks in kernel_sizes
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_conv(x)
        acc: Optional[torch.Tensor] = None
        for blk in self.blocks:
            y = blk(x)
            if acc is None:
                acc = y
            else:
                acc.add_(y)
        assert acc is not None
        acc.mul_(1.0 / float(len(self.blocks)))
        return acc

    def remove_weight_norm(self):
        for blk in self.blocks:
            if hasattr(blk, "__getitem__") and len(blk) > 1 and hasattr(blk[1], "remove_weight_norm"):
                blk[1].remove_weight_norm()


class _RefineGANNextGenerator(nn.Module):
    """RefineGAN Next generator matching early-2025 Applio pretrains (e.g. KLM50_RFG)."""

    def __init__(
        self,
        sample_rate: int = 44100,
        upsample_rates: tuple = (8, 8, 2, 2),
        num_mels: int = 128,
        start_channels: int = 16,
        gin_channels: int = 256,
        upsample_initial_channel: int = 512,
        leaky_relu_slope: float = 0.2,
    ):
        super().__init__()
        self.upsample_rates = upsample_rates
        self.leaky_relu_slope = leaky_relu_slope
        self.upp: int = int(math.prod(upsample_rates))

        self.m_source = _SineGenerator(sample_rate, dc_offset_correction=True)

        self.pre_conv = weight_norm(
            nn.Conv1d(
                in_channels=1,
                out_channels=upsample_initial_channel // 2,
                kernel_size=7,
                stride=1,
                padding=3,
                bias=False,
            )
        )

        stride_f0s = [
            int(math.prod(upsample_rates[i + 1 :])) if i + 1 < len(upsample_rates) else 1
            for i in range(len(upsample_rates))
        ]

        channels = upsample_initial_channel

        self.downsample_blocks = nn.ModuleList([])
        for i, _ in enumerate(upsample_rates):
            stride = stride_f0s[i]
            kernel = 1 if stride == 1 else stride * 2 - stride % 2
            padding = 0 if stride == 1 else (kernel - stride) // 2

            self.downsample_blocks.append(
                nn.Conv1d(
                    in_channels=1,
                    out_channels=channels // (2 ** (i + 2)),
                    kernel_size=kernel,
                    stride=stride,
                    padding=padding,
                )
            )

        self.mel_conv = weight_norm(
            nn.Conv1d(
                in_channels=num_mels,
                out_channels=channels // 2,
                kernel_size=7,
                stride=1,
                padding=3,
            )
        )

        self.has_cond = gin_channels > 0
        if self.has_cond:
            self.cond = nn.Conv1d(gin_channels, channels // 2, 1)
        else:
            self.cond = nn.Identity()

        self.upsample_blocks = nn.ModuleList([])
        self.upsample_conv_blocks = nn.ModuleList([])
        self.filters = nn.ModuleList([])

        for rate in upsample_rates:
            new_channels = channels // 2
            self.upsample_blocks.append(nn.Upsample(scale_factor=rate, mode="linear"))

            low_pass = nn.Conv1d(
                channels,
                channels,
                kernel_size=15,
                padding=7,
                groups=channels,
                bias=False,
            )
            low_pass.weight.data.fill_(1.0 / 15)
            self.filters.append(low_pass)

            self.upsample_conv_blocks.append(
                _NextParallelResBlock(
                    in_channels=channels + channels // 4,
                    out_channels=new_channels,
                    kernel_sizes=(3, 7, 11),
                    dilation=(1, 3, 5),
                    leaky_relu_slope=leaky_relu_slope,
                )
            )

            channels = new_channels

        self.conv_post = weight_norm(
            nn.Conv1d(
                in_channels=channels,
                out_channels=1,
                kernel_size=7,
                stride=1,
                padding=3,
            )
        )

    def forward(
        self,
        mel: torch.Tensor,
        f0: torch.Tensor,
        g: Optional[torch.Tensor] = None,
        n_res: Optional[int] = None,
        init_phase: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        target_dtype = self.pre_conv.weight.dtype
        mel = mel.to(target_dtype)
        f0 = f0.to(target_dtype)
        if g is not None:
            g = g.to(target_dtype)

        if n_res is not None:
            if n_res != mel.shape[-1]:
                mel = F.interpolate(mel, size=n_res, mode="linear")
            if n_res != f0.shape[-1]:
                orig_f0_len = f0.shape[-1]
                f0 = (
                    F.interpolate(f0.unsqueeze(1).float(), size=n_res, mode="nearest").squeeze(1)
                    * (orig_f0_len / float(n_res))
                ).to(target_dtype)

        f0_frames = mel.shape[-1]

        voiced = f0 > 0.0
        f0_prev = torch.cat([f0[:, :1], f0[:, :-1]], dim=1)
        f0_next = torch.cat([f0[:, 1:], f0[:, -1:]], dim=1)
        both_voiced = (f0_prev > 0.0) & (f0_next > 0.0)
        neighbor_f0 = torch.where(
            both_voiced,
            0.5 * (f0_prev + f0_next),
            torch.where(f0_prev > 0.0, f0_prev, f0_next),
        )
        f0_interp_in = torch.where(voiced, f0, neighbor_f0)
        f0_up = F.interpolate(
            f0_interp_in.unsqueeze(1), size=f0_frames * self.upp, mode="linear"
        )
        uv_up = F.interpolate(
            voiced.to(target_dtype).unsqueeze(1), size=f0_frames * self.upp, mode="nearest"
        )
        f0_up = f0_up * uv_up

        har_source = self.m_source(f0_up.transpose(1, 2), init_phase=init_phase).transpose(1, 2)

        if (
            self.upp >= 8
            and self.upp % 2 == 0
            and f0_frames > 0
            and self.pre_conv.bias is None
            and self.pre_conv.weight.shape[-1] == 7
        ):
            w = self.pre_conv.weight
            w_eff = torch.zeros(w.shape[0], w.shape[1], 8, device=w.device, dtype=w.dtype)
            half_w = 0.5 * w
            w_eff[:, :, :7] = half_w
            w_eff[:, :, 1:] = w_eff[:, :, 1:] + half_w
            start = self.upp // 2 - 4
            end = start + (f0_frames - 1) * self.upp + 8
            x = F.conv1d(har_source[:, :, start:end], w_eff, stride=self.upp)
        else:
            x = self.pre_conv(har_source)
            x = F.interpolate(x, size=f0_frames, mode="linear")

        mel = self.mel_conv(mel)
        if self.has_cond and g is not None:
            mel = mel + self.cond(g)
        x = torch.cat([mel, x], dim=1)

        for ups, res, down, flt in zip(
            self.upsample_blocks,
            self.upsample_conv_blocks,
            self.downsample_blocks,
            self.filters,
        ):
            x = F.leaky_relu(x, self.leaky_relu_slope, inplace=True)
            x = ups(x)
            x = flt(x)
            x = torch.cat([x, down(har_source)], dim=1)
            x = res(x)

        x = F.leaky_relu(x, self.leaky_relu_slope, inplace=True)
        x = self.conv_post(x)
        return torch.tanh_(x)

    def remove_weight_norm(self):
        _safe_remove_weight_norm(self.pre_conv)
        _safe_remove_weight_norm(self.mel_conv)
        _safe_remove_weight_norm(self.conv_post)
        for blk in self.upsample_conv_blocks:
            if hasattr(blk, "remove_weight_norm"):
                blk.remove_weight_norm()

