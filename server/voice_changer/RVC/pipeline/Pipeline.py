from concurrent.futures import ThreadPoolExecutor
import logging
import math
import os
import sys
from typing import Optional

import faiss
from faiss import IndexIVFFlat
import faiss.contrib.torch_utils
import torch
import torch.nn.functional as F

from const import F0_MEL_MIN, F0_MEL_MAX, HUBERT_SAMPLE_RATE, WINDOW_SIZE
from voice_changer.audio_effects.AudioEffectsManager import AudioEffectsManager
from voice_changer.common.AudioDSP import ReflectKaiserResampler, apply_stft_vtln, map_f0_distribution
from voice_changer.common.TorchUtils import StaticCUDAGraphRunner, circular_write
from voice_changer.common.deviceManager.DeviceManager import DeviceManager
from voice_changer.embedder.Embedder import Embedder
from voice_changer.pitch_extractor.PitchExtractor import PitchExtractor
from voice_changer.RVC.inferencer.Inferencer import Inferencer
from voice_changer.utils.SystemPriority import register_current_thread_mmcss
from voice_changer.utils.Timer import Timer2

logger = logging.getLogger(__name__)

_AUTO_TUNE_MIDI_MAP = {
    "G4": 67, "G#4": 68, "A4": 69, "A#4": 70, "B4": 71,
    "C5": 72, "C#5": 73, "D5": 74, "D#5": 75, "E5": 76,
    "F5": 77, "F#5": 78, "G5": 79, "A5": 81, "C6": 84,
}
_MAX_INDEX_TOP_K = 16


_AUTOTUNE_ZERO_CONSTS: dict[torch.device, torch.Tensor] = {}


def _causal_autotune_smooth(
    target_hz: torch.Tensor,
    voiced_mask: torch.Tensor,
    init_val: torch.Tensor,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = target_hz.device
    zero_t = _AUTOTUNE_ZERO_CONSTS.get(dev)
    if zero_t is None:
        zero_t = torch.tensor(0.0, dtype=torch.float32, device=dev)
        _AUTOTUNE_ZERO_CONSTS[dev] = zero_t
    n = int(target_hz.shape[0])
    last_val = init_val.reshape(()).to(dtype=torch.float32)
    inv_alpha = 1.0 - alpha
    out_list = []
    for t in range(n):
        tgt = target_hz[t]
        vm = voiced_mask[t]
        has_prev = last_val > 0.0
        blended = torch.where(has_prev, alpha * last_val + inv_alpha * tgt, tgt)
        val = torch.where(vm, blended, zero_t)
        out_list.append(val)
        last_val = val
    return torch.stack(out_list), last_val


class Pipeline:
    embedder: Embedder
    inferencer: Inferencer
    pitchExtractor: PitchExtractor

    index: IndexIVFFlat | None
    index_reconstruct: torch.Tensor | None

    model_sr: int
    device: torch.device
    audio_effects_manager: Optional[AudioEffectsManager]

    def __init__(
        self,
        embedder: Embedder,
        inferencer: Inferencer,
        pitchExtractor: PitchExtractor,
        index: IndexIVFFlat | None,
        index_reconstruct: torch.Tensor | None,
        use_f0: bool,
        model_sr: int,
        embChannels: int,
        audio_effects_manager: Optional[AudioEffectsManager] = None,
        index_search_device: str = "auto",
        index_path: Optional[str] = None,
    ):
        self.embedder = embedder
        self.inferencer = inferencer
        self.pitchExtractor = pitchExtractor
        logger.info(
            "Pipeline components: inferencer=%s, embedder=%s, pitch=%s",
            type(self.inferencer).__name__,
            type(self.embedder).__name__,
            type(self.pitchExtractor).__name__,
        )
        logger.debug(
            "Pipeline components (full): inferencer=%s, embedder=%s, pitch=%s",
            self.inferencer,
            self.embedder,
            self.pitchExtractor,
        )

        self.device_manager = DeviceManager.get_instance()
        self.device = self.device_manager.device
        self.is_half = self.device_manager.use_fp16()
        self.dtype = self.device_manager.get_torch_dtype()

        self.index = index
        self.index_reconstruct = index_reconstruct
        self.use_index = index is not None and self.index_reconstruct is not None
        self.use_gpu_index = sys.platform == 'linux' and '+cu' in torch.__version__ and self.device.type == 'cuda'
        self.use_f0 = use_f0

        self.model_sr = model_sr
        self.model_window = model_sr // 100

        # GPU-resident FAISS replacement for Windows/MPS when faiss-gpu is unavailable
        self.use_torch_gpu_index = False
        self._gpu_index_norms: Optional[torch.Tensor] = None
        self._gpu_index_norms_match: Optional[torch.Tensor] = None
        self._gpu_index_unit: Optional[torch.Tensor] = None
        self._gpu_index_fp16_disabled: bool = False
        self._index_path: Optional[str] = index_path if (index_path and os.path.isfile(index_path)) else None
        self._index_search_device: str = "auto"
        self._prev_index_delta_raw: Optional[torch.Tensor] = None
        self._prev_index_gate: Optional[torch.Tensor] = None
        self._prev_index_guide: Optional[torch.Tensor] = None
        self._index_prep_graph_runner: Optional[StaticCUDAGraphRunner] = None
        self._index_scalar_tensors: dict[str, tuple[torch.Tensor, float]] = {}
        if self.use_index:
            self._ensure_ivf_nprobe(self.index)
            self.set_index_search_device(index_search_device)

        self.settings = None
        self.last_f0_smoothed: Optional[torch.Tensor | float] = None
        self._nsf_phase: torch.Tensor = torch.zeros(1, device=self.device, dtype=torch.float32)
        self._online_src_log2_ema: Optional[float] = None
        self._online_src_voiced_frames: int = 0
        self._online_src_cfg_key: Optional[tuple] = None
        self._feat_align_tgt_mean: Optional[torch.Tensor] = None
        self._feat_align_tgt_std: Optional[torch.Tensor] = None
        self._feat_align_src_mean: Optional[torch.Tensor] = None
        self._feat_align_src_var: Optional[torch.Tensor] = None
        self._feat_align_initialized: Optional[torch.Tensor] = None

        # Share external AudioEffectsManager when provided (used for autoTune parameters)
        if audio_effects_manager is not None:
            self.audio_effects_manager = audio_effects_manager
        else:
            try:
                self.audio_effects_manager = AudioEffectsManager()
            except Exception as e:
                logger.error(f"Failed to initialize AudioEffectsManager: {e}")
                self.audio_effects_manager = None

        # Persistent worker thread for Pitch || Embedder concurrency
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="PipelineEmbedder")

        # Persistent device streams from DeviceManager
        self._pitch_stream = self.device_manager.pitch_stream
        self._embedder_stream = self.device_manager.embedder_stream
        self._infer_stream = self.device_manager.infer_stream

        # Cached small scalar tensors & formant resamplers
        self._cached_plen_val: Optional[int] = None
        self._cached_plen_tensor: Optional[torch.Tensor] = None
        self._cached_sid_val: Optional[int] = None
        self._cached_sid_tensor: Optional[torch.Tensor] = None
        self._formant_resamplers: dict[tuple[int, int], ReflectKaiserResampler] = {}

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def close(self) -> None:
        self.reset_post_graph()
        self._post_graph_runner = None
        self.reset_index_prep_graph()
        self._index_prep_graph_runner = None
        inferencer = getattr(self, "inferencer", None)
        if inferencer is not None:
            close = getattr(inferencer, "close", None)
            if callable(close):
                close()
            else:
                reset = getattr(inferencer, "reset_cuda_graph", None)
                if callable(reset):
                    reset()
            self.inferencer = None
        executor = getattr(self, "_executor", None)
        if executor is not None:
            executor.shutdown(wait=False)
            self._executor = None
        self._cached_plen_tensor = None
        self._cached_sid_tensor = None
        self._cached_plen_val = None
        self._cached_sid_val = None
        self._f0_gain_cache = None
        self._nsf_phase = None
        self._formant_resamplers.clear()
        self.index = None
        self.index_reconstruct = None
        self._feat_align_tgt_mean = None
        self._feat_align_tgt_std = None
        self._feat_align_src_mean = None
        self._feat_align_src_var = None
        self._feat_align_initialized = None
        self.big_npy = None
        self.embedder = None
        self.pitchExtractor = None
        self.audio_effects_manager = None
        self._gpu_index_norms = None
        self._gpu_index_norms_match = None
        self._gpu_index_unit = None
        self._prev_index_delta_raw = None
        self._prev_index_gate = None
        self._prev_index_guide = None
        self._index_scalar_tensors.clear()

    def reset_online_pitch_state(self) -> None:
        """Reset online speaker F0 center EMA state."""
        self._online_src_log2_ema = None
        self._online_src_voiced_frames = 0
        self._online_src_cfg_key = None

    def _get_nsf_phase_tensor(self, device: Optional[torch.device] = None) -> torch.Tensor:
        target_dev = device or getattr(self, "device", torch.device("cpu"))
        val = getattr(self, "_nsf_phase", None)
        if isinstance(val, torch.Tensor) and val.numel() == 1:
            t = val.detach().to(device=target_dev, dtype=torch.float32).reshape(1)
            self._nsf_phase = t
            return t
        t = torch.tensor([float(val or 0.0)], device=target_dev, dtype=torch.float32)
        self._nsf_phase = t
        return t

    def reset_phase_state(self) -> None:
        """Reset cross-chunk NSF harmonic phase accumulator."""
        val = getattr(self, "_nsf_phase", None)
        if isinstance(val, torch.Tensor) and val.numel() == 1:
            val.zero_()
            self._nsf_phase = val.reshape(1)
        else:
            target_dev = getattr(self, "device", torch.device("cpu"))
            self._nsf_phase = torch.zeros(1, device=target_dev, dtype=torch.float32)

    def getPipelineInfo(self):
        inferencerInfo = self.inferencer.getInferencerInfo() if self.inferencer else {}
        embedderInfo = self.embedder.get_embedder_info()
        pitchExtractorInfo = self.pitchExtractor.getPitchExtractorInfo()
        return {"inferencer": inferencerInfo, "embedder": embedderInfo, "pitchExtractor": pitchExtractorInfo}

    def setPitchExtractor(self, pitchExtractor: PitchExtractor):
        self.pitchExtractor = pitchExtractor

    def configure_audio_effects(self, settings: dict) -> None:
        """Configure audio effects from settings."""
        if self.audio_effects_manager is None:
            return
        from voice_changer.audio_effects.AudioEffectsConfig import AudioEffectsConfig
        AudioEffectsConfig.configure_effects_from_settings(self.audio_effects_manager, settings)

    def _get_active_autotune(self):
        if self.audio_effects_manager is None:
            return None
        for effect in self.audio_effects_manager.input_effects:
            if effect.effect_type == "autoTune" and effect.is_enabled():
                return effect
        return None

    def _apply_autotune_tail(
        self, f0: torch.Tensor, auto_tune_effect, new_frames: int
    ) -> torch.Tensor:
        if new_frames <= 0 or f0.numel() == 0:
            return f0

        ceiling_str = auto_tune_effect.parameters.get("pitchCeiling", "Off")
        retune_speed = float(auto_tune_effect.parameters.get("retuneSpeed", 35.0))
        ceiling_midi = _AUTO_TUNE_MIDI_MAP.get(ceiling_str, 0)

        # Vectorized chromatic semitone snapping in MIDI (log2) domain with subtle vibrato deadzone
        f0_tail = f0[-new_frames:].float()
        voiced_mask = f0_tail > 0
        midi = torch.where(
            voiced_mask,
            69.0 + 12.0 * torch.log2(torch.clamp(f0_tail, min=1e-3) / 440.0),
            torch.zeros_like(f0_tail),
        )
        midi_snapped = torch.round(midi)
        if ceiling_midi > 0:
            midi_snapped = torch.clamp(midi_snapped, max=float(ceiling_midi))
        diff = midi - midi_snapped
        deadzone = 0.15
        snap_weight = torch.clamp(diff.abs() / deadzone, 0.0, 1.0).square()
        target_midi = torch.where(
            voiced_mask,
            midi - diff * snap_weight,
            torch.zeros_like(f0_tail),
        )
        if ceiling_midi > 0:
            target_midi = torch.where(
                voiced_mask,
                torch.clamp(target_midi, max=float(ceiling_midi)),
                target_midi,
            )

        # Sequential causal exponential smoothing in MIDI domain (perceptually uniform across registers)
        alpha = math.exp(-10.0 / max(1.0, retune_speed))
        last_attr = self.last_f0_smoothed
        if isinstance(last_attr, torch.Tensor):
            init_hz = last_attr.detach().to(device=f0.device, dtype=torch.float32).reshape(())
        elif last_attr is not None and float(last_attr) > 0.0:
            init_hz = torch.tensor(float(last_attr), dtype=torch.float32, device=f0.device)
        else:
            init_hz = torch.tensor(0.0, dtype=torch.float32, device=f0.device)
        init_midi = torch.where(
            init_hz > 0.0,
            69.0 + 12.0 * torch.log2(torch.clamp(init_hz, min=1e-3) / 440.0),
            torch.zeros_like(init_hz),
        )

        smoothed_midi, last_midi_t = _causal_autotune_smooth(
            target_midi, voiced_mask, init_midi, alpha
        )
        smoothed_tail = torch.where(
            voiced_mask,
            440.0 * torch.pow(2.0, (smoothed_midi - 69.0) / 12.0),
            torch.zeros_like(f0_tail),
        )
        last_val_t = torch.where(
            last_midi_t > 0.0,
            440.0 * torch.pow(2.0, (last_midi_t - 69.0) / 12.0),
            torch.zeros_like(last_midi_t),
        )
        self.last_f0_smoothed = last_val_t.detach()
        f0_out = f0.clone()
        f0_out[-new_frames:] = smoothed_tail.to(dtype=f0.dtype)
        return f0_out

    @staticmethod
    def _stabilize_f0(
        f0: torch.Tensor,
        max_gap_frames: Optional[int] = None,
        max_gap_semitones: float = 4.0,
        pitch_mode: str = "speech",
    ) -> torch.Tensor:
        """Bridge short interior V-UV-V dropouts via log-linear interpolation and apply spike-safe voiced filtering."""
        T = f0.shape[0]
        if T < 3:
            return f0

        is_singing = str(pitch_mode).strip().lower() == "singing"
        if max_gap_frames is None:
            eff_gaps = 2 if is_singing else 1
        else:
            eff_gaps = min(2, int(max_gap_frames)) if is_singing else int(max_gap_frames)
        eff_semi = min(3.0, max_gap_semitones) if is_singing else max_gap_semitones

        x = f0.float().clone()
        voiced = x > 0
        unvoiced = ~voiced
        log_orig = torch.log(x.clamp_min(1e-6))
        log_max_ratio = math.log(2.0 ** (eff_semi / 12.0))

        # Step A: Bridge short V-UV-V gaps (1..3 frames) using cached masks and log pitches
        if eff_gaps >= 1 and T >= 3:
            mask1 = (
                voiced[:-2]
                & unvoiced[1:-1]
                & voiced[2:]
                & ((log_orig[2:] - log_orig[:-2]).abs() <= log_max_ratio)
            )
            interp1 = torch.exp(0.5 * (log_orig[:-2] + log_orig[2:]))
            x[1:-1] = torch.where(mask1, interp1, x[1:-1])

        if eff_gaps >= 2 and T >= 4:
            log_l2, log_r2 = log_orig[:-3], log_orig[3:]
            mask2 = (
                voiced[:-3]
                & unvoiced[1:-2]
                & unvoiced[2:-1]
                & voiced[3:]
                & ((log_r2 - log_l2).abs() <= log_max_ratio)
            )
            x[1:-2] = torch.where(mask2, torch.exp((2.0 / 3.0) * log_l2 + (1.0 / 3.0) * log_r2), x[1:-2])
            x[2:-1] = torch.where(mask2, torch.exp((1.0 / 3.0) * log_l2 + (2.0 / 3.0) * log_r2), x[2:-1])

        if eff_gaps >= 3 and T >= 5:
            log_l3, log_r3 = log_orig[:-4], log_orig[4:]
            mask3 = (
                voiced[:-4]
                & unvoiced[1:-3]
                & unvoiced[2:-2]
                & unvoiced[3:-1]
                & voiced[4:]
                & ((log_r3 - log_l3).abs() <= log_max_ratio)
            )
            x[1:-3] = torch.where(mask3, torch.exp(0.75 * log_l3 + 0.25 * log_r3), x[1:-3])
            x[2:-2] = torch.where(mask3, torch.exp(0.50 * log_l3 + 0.50 * log_r3), x[2:-2])
            x[3:-1] = torch.where(mask3, torch.exp(0.25 * log_l3 + 0.75 * log_r3), x[3:-1])

        # Step B: Spike-only 3-frame median filter on fully-voiced windows; preserves rapid tone inflections
        # and natural vibrato peaks while suppressing extreme single-frame octave/glitch spikes.
        left, mid, right = x[:-2], x[1:-1], x[2:]
        all_voiced = (left > 0) & (mid > 0) & (right > 0)
        med = torch.median(torch.stack([left, mid, right], dim=0), dim=0).values
        spike_r = 2.0 ** ((3.0 if is_singing else 2.5) / 12.0)
        neigh_r = 2.0 ** (2.0 / 12.0)
        l_safe = torch.clamp(left, min=1e-6)
        m_safe = torch.clamp(mid, min=1e-6)
        r_safe = torch.clamp(right, min=1e-6)
        is_spike = (
            all_voiced
            & ((m_safe / l_safe > spike_r) | (l_safe / m_safe > spike_r))
            & ((m_safe / r_safe > spike_r) | (r_safe / m_safe > spike_r))
            & (r_safe / l_safe <= neigh_r)
            & (l_safe / r_safe <= neigh_r)
        )
        x[1:-1] = torch.where(is_spike, med, mid)
        if T >= 4:
            tail4 = x[-4:]
            tail_voiced = (tail4 > 0).all()
            t_safe = torch.clamp(tail4, min=1e-6)
            step_ratios = torch.maximum(t_safe[1:] / t_safe[:-1], t_safe[:-1] / t_safe[1:])
            steady_r = 2.0 ** (0.8 / 12.0)
            is_steady_tail = tail_voiced & (step_ratios <= steady_r).all()
            damped_m2 = torch.exp(0.75 * torch.log(t_safe[2]) + 0.25 * torch.log(t_safe[1]))
            damped_m1 = torch.exp(0.65 * torch.log(t_safe[3]) + 0.35 * torch.log(damped_m2))
            x[-2] = torch.where(is_steady_tail, damped_m2, x[-2])
            x[-1] = torch.where(is_steady_tail, damped_m1, x[-1])
        return x.to(dtype=f0.dtype)

    def _get_post_graph_runner(self, like: torch.Tensor):
        if like.device.type != "cuda" or not DeviceManager.get_instance().use_cuda_graph():
            return None
        runner = getattr(self, "_post_graph_runner", None)
        if runner is None:
            runner = StaticCUDAGraphRunner(self._pitch_post_core, warmup_steps=3, name="PitchPost", max_graphs=4)
            self._post_graph_runner = runner
        return runner

    def reset_post_graph(self) -> None:
        runner = getattr(self, "_post_graph_runner", None)
        if runner is not None:
            runner.reset()

    def _get_f0_gain_tensor(self, f0_up_key: float, like: torch.Tensor) -> torch.Tensor:
        """Persistent 0-d device scalar 2**(key/12); refreshed only when the key changes."""
        key = (float(f0_up_key), like.device, like.dtype)
        cached = getattr(self, "_f0_gain_cache", None)
        if cached is None or cached[0] != key:
            t = torch.tensor(2 ** (float(f0_up_key) / 12), dtype=like.dtype, device=like.device)
            cached = (key, t)
            self._f0_gain_cache = cached
        return cached[1]

    def _pitch_post_core(self, f0, raw_conf, gain_t, pitch_mode):
        orig_voiced = f0 > 0
        f0 = f0 * gain_t
        f0 = self._stabilize_f0(f0, pitch_mode=pitch_mode)
        raw_conf = raw_conf.reshape(-1).float()
        orig_voiced_1d = orig_voiced.reshape(-1)
        if raw_conf.shape[0] != f0.shape[0]:
            if orig_voiced_1d.shape[0] == f0.shape[0]:
                raw_conf = torch.where(
                    orig_voiced_1d & (f0 > 0),
                    torch.ones_like(f0, dtype=torch.float32),
                    torch.where(
                        f0 > 0,
                        torch.full_like(f0, 0.2, dtype=torch.float32),
                        torch.zeros_like(f0, dtype=torch.float32),
                    ),
                )
            else:
                raw_conf = (f0 > 0).float()
        else:
            if orig_voiced_1d.shape[0] == f0.shape[0]:
                bridged_conf = torch.clamp(raw_conf, min=0.0, max=0.20)
                voiced_conf = torch.clamp(raw_conf, min=0.35, max=1.0)
                raw_conf = torch.where(
                    f0 > 0,
                    torch.where(orig_voiced_1d, voiced_conf, bridged_conf),
                    torch.zeros_like(raw_conf),
                )
            else:
                raw_conf = torch.where(
                    f0 > 0,
                    torch.clamp(raw_conf, min=0.35, max=1.0),
                    torch.zeros_like(raw_conf),
                )
        mel_scale = 254.0 / (F0_MEL_MAX - F0_MEL_MIN)
        mel_bias = 1.0 - F0_MEL_MIN * mel_scale
        f0_mel = torch.log1p(f0 * (1.0 / 700.0))
        f0_mel.mul_(1127.0 * mel_scale).add_(mel_bias).clamp_(1.0, 255.0).round_()
        f0_coarse = f0_mel.long()
        f0_coarse.masked_fill_(f0 == 0, 0)
        return f0, f0_coarse, raw_conf

    def extract_pitch(
        self,
        audio: torch.Tensor,
        pitch: torch.Tensor | None,
        pitchf: torch.Tensor | None,
        f0_up_key: float,
        pitch_hop_frames: Optional[int] = None,
        pitch_scratch: Optional[torch.Tensor] = None,
        pitchf_scratch: Optional[torch.Tensor] = None,
        pitch_dist_cfg: Optional[dict] = None,
        voicing_conf: Optional[torch.Tensor] = None,
        voicing_conf_scratch: Optional[torch.Tensor] = None,
        tail_frames: int = 0,
        formant_pitch_comp: float = 0.0,
        left_trim_frames: int = 0,
        var_match_enabled: bool = False,
        var_match_damping: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if getattr(self.pitchExtractor, "type", "") in ("rmvpe_fcpe", "hpa_rmvpe_fcpe") and hasattr(
            self.pitchExtractor, "extract_with_confidence"
        ):
            f0, raw_conf = self.pitchExtractor.extract_with_confidence(
                audio,
                HUBERT_SAMPLE_RATE,
                WINDOW_SIZE,
                hop_frames=pitch_hop_frames,
                tail_frames=tail_frames,
            )
        elif hasattr(self.pitchExtractor, "extract_with_confidence"):
            f0, raw_conf = self.pitchExtractor.extract_with_confidence(
                audio,
                HUBERT_SAMPLE_RATE,
                WINDOW_SIZE,
            )
        else:
            f0 = self.pitchExtractor.extract(
                audio,
                HUBERT_SAMPLE_RATE,
                WINDOW_SIZE,
            )
            raw_conf = (f0 > 0).float()

        auto_tune_effect = self._get_active_autotune()
        pitch_mode = str(pitch_dist_cfg.get("pitch_mode", "speech")) if pitch_dist_cfg is not None else "speech"
        cfg_active = (
            pitch_dist_cfg is not None
            and float(pitch_dist_cfg.get("src_mean", 0.0)) > 0.0
            and float(pitch_dist_cfg.get("tgt_mean", 0.0)) > 0.0
        )
        # Default path (no pitch-distribution mapping / autotune): the whole post-extraction tail
        # (key shift, V-UV bridging, spike filter, confidence blend, mel coarse) is pure tensor math
        # with static shapes -> one CUDA Graph replay instead of ~100 tiny launches.
        post_runner = (
            None if (cfg_active or auto_tune_effect is not None) else self._get_post_graph_runner(f0)
        )
        if post_runner is not None:
            gain_t = self._get_f0_gain_tensor(f0_up_key, f0)
            f0, f0_coarse, raw_conf = post_runner.run((f0, raw_conf, gain_t), (pitch_mode,))
        else:
            orig_voiced = f0 > 0
            pitch_mode = str(pitch_dist_cfg.get("pitch_mode", "speech")) if pitch_dist_cfg is not None else "speech"

            if (
                pitch_dist_cfg is not None
                and float(pitch_dist_cfg.get("src_mean", 0.0)) > 0.0
                and float(pitch_dist_cfg.get("tgt_mean", 0.0)) > 0.0
            ):
                f0 = self._stabilize_f0(f0, pitch_mode=pitch_mode)
                base_src_mean = float(pitch_dist_cfg["src_mean"])
                tgt_mean_val = float(pitch_dist_cfg["tgt_mean"])
                effective_src_mean = base_src_mean
                if pitch_mode == "speech" and pitch_hop_frames is not None and pitch_hop_frames > 0 and f0.numel() > 0:
                    cfg_key = (round(base_src_mean, 4), round(tgt_mean_val, 4))
                    if self._online_src_cfg_key != cfg_key or not isinstance(self._online_src_log2_ema, torch.Tensor):
                        self._online_src_cfg_key = cfg_key
                        self._online_src_log2_ema = torch.tensor(base_src_mean, device=f0.device, dtype=torch.float32)
                        self._online_src_voiced_frames_t = torch.zeros((), device=f0.device, dtype=torch.float32)
                        self._online_src_voiced_frames = 0

                    hop_n = min(int(pitch_hop_frames), int(f0.shape[0]))
                    f0_new = f0[-hop_n:].float()
                    log2_new = torch.log2(f0_new.clamp_min(1e-3))
                    inlier = (f0_new >= 55.0) & (f0_new <= 800.0) & ((log2_new - base_src_mean).abs() <= 1.2)
                    inlier_f = inlier.to(dtype=torch.float32)
                    n_v_t = inlier_f.sum()
                    sum_log2_t = torch.where(inlier, log2_new, torch.zeros_like(log2_new)).sum()
                    mean_log2_t = sum_log2_t / n_v_t.clamp_min(1.0)
                    alpha = 1.0 / 1500.0
                    decay = torch.pow(torch.tensor(1.0 - alpha, device=f0.device), n_v_t)
                    has_voiced = n_v_t > 0
                    self._online_src_log2_ema = torch.where(
                        has_voiced,
                        decay * self._online_src_log2_ema + (1.0 - decay) * mean_log2_t,
                        self._online_src_log2_ema,
                    )
                    self._online_src_voiced_frames_t = self._online_src_voiced_frames_t + n_v_t
                    drift = (self._online_src_log2_ema - base_src_mean).clamp(-2.0 / 12.0, 2.0 / 12.0)
                    ramp = (self._online_src_voiced_frames_t / 300.0).clamp(0.0, 1.0)
                    eff_mean_t = base_src_mean + drift * ramp
                    n_v_val, eff_mean_val = torch.stack((n_v_t, eff_mean_t)).tolist()
                    n_v_host = int(round(n_v_val))
                    if n_v_host > 0:
                        self._online_src_voiced_frames += n_v_host
                    effective_src_mean = float(eff_mean_val)

                f0 = map_f0_distribution(
                    f0,
                    src_log2_mean=effective_src_mean,
                    src_log2_std=float(pitch_dist_cfg.get("src_std", 0.0)),
                    tgt_log2_mean=tgt_mean_val,
                    tgt_log2_std=float(pitch_dist_cfg.get("tgt_std", 0.0)),
                    tgt_f0_p10=float(pitch_dist_cfg.get("tgt_p10", 0.0)),
                    tgt_f0_p90=float(pitch_dist_cfg.get("tgt_p90", 0.0)),
                    pitch_scale=float(pitch_dist_cfg.get("pitch_scale", 1.0)),
                    pitch_offset_semitones=float(pitch_dist_cfg.get("pitch_offset", 0.0)) - float(formant_pitch_comp),
                    pitch_mode=pitch_mode,
                    var_match_enabled=var_match_enabled,
                    var_match_damping=var_match_damping,
                )
            else:
                f0 = f0 * (2 ** (f0_up_key / 12))
                f0 = self._stabilize_f0(f0, pitch_mode=pitch_mode)

            raw_conf = raw_conf.reshape(-1).float()
            orig_voiced_1d = orig_voiced.reshape(-1)
            if raw_conf.shape[0] != f0.shape[0]:
                if orig_voiced_1d.shape[0] == f0.shape[0]:
                    raw_conf = torch.where(
                        orig_voiced_1d & (f0 > 0),
                        torch.ones_like(f0, dtype=torch.float32),
                        torch.where(
                            f0 > 0,
                            torch.full_like(f0, 0.2, dtype=torch.float32),
                            torch.zeros_like(f0, dtype=torch.float32),
                        ),
                    )
                else:
                    raw_conf = (f0 > 0).float()
            else:
                if orig_voiced_1d.shape[0] == f0.shape[0]:
                    bridged_conf = torch.clamp(raw_conf, min=0.0, max=0.20)
                    voiced_conf = torch.clamp(raw_conf, min=0.35, max=1.0)
                    raw_conf = torch.where(
                        f0 > 0,
                        torch.where(orig_voiced_1d, voiced_conf, bridged_conf),
                        torch.zeros_like(raw_conf),
                    )
                else:
                    raw_conf = torch.where(
                        f0 > 0,
                        torch.clamp(raw_conf, min=0.35, max=1.0),
                        torch.zeros_like(raw_conf),
                    )

            auto_tune_effect = self._get_active_autotune()
            hop_frames = (
                min(pitch_hop_frames, f0.shape[0])
                if (pitch_hop_frames is not None and pitch_hop_frames > 0)
                else f0.shape[0]
            )
            if auto_tune_effect is not None:
                f0 = self._apply_autotune_tail(f0, auto_tune_effect, hop_frames)

            mel_scale = 254.0 / (F0_MEL_MAX - F0_MEL_MIN)
            mel_bias = 1.0 - F0_MEL_MIN * mel_scale
            f0_mel = torch.log1p(f0 * (1.0 / 700.0))
            f0_mel.mul_(1127.0 * mel_scale).add_(mel_bias).clamp_(1.0, 255.0).round_()
            f0_coarse = f0_mel.long()
            f0_coarse.masked_fill_(f0 == 0, 0)

        if pitch is not None and pitchf is not None:
            if pitch_hop_frames is not None:
                # Shift buffers by exact hop of new audio frames to stay aligned with convert_buffer
                hop = min(max(0, pitch_hop_frames), pitchf.shape[0])
                if hop > 0:
                    keep = pitchf.shape[0] - hop
                    if keep > 0:
                        if pitch_scratch is not None and pitch_scratch.shape == pitch.shape:
                            pitch_scratch[:keep].copy_(pitch[hop:])
                            pitch[:keep].copy_(pitch_scratch[:keep])
                        else:
                            pitch[:keep] = pitch[hop:].detach().clone()
                        if pitchf_scratch is not None and pitchf_scratch.shape == pitchf.shape:
                            pitchf_scratch[:keep].copy_(pitchf[hop:])
                            pitchf[:keep].copy_(pitchf_scratch[:keep])
                        else:
                            pitchf[:keep] = pitchf[hop:].detach().clone()
                        if voicing_conf is not None:
                            if voicing_conf_scratch is not None and voicing_conf_scratch.shape == voicing_conf.shape:
                                voicing_conf_scratch[:keep].copy_(voicing_conf[hop:])
                                voicing_conf[:keep].copy_(voicing_conf_scratch[:keep])
                            else:
                                voicing_conf[:keep] = voicing_conf[hop:].detach().clone()

                    # When autoTune is active, only write the causally smoothed tail so prior frames stay smooth.
                    # Also discard left_trim_frames guard-band frames so RMVPE edge artifacts never overwrite clean history.
                    valid_len = max(0, int(f0.shape[0]) - max(0, int(left_trim_frames)))
                    write_len = hop if auto_tune_effect is not None else min(valid_len, pitchf.shape[0])
                    if write_len > 0:
                        pitch[-write_len:] = f0_coarse[-write_len:].to(dtype=pitch.dtype)
                        pitchf[-write_len:] = f0[-write_len:].to(dtype=pitchf.dtype)
                        if voicing_conf is not None:
                            voicing_conf[-write_len:] = raw_conf[-write_len:].to(dtype=voicing_conf.dtype)
                        if auto_tune_effect is not None and write_len < pitchf.shape[0] and f0.shape[0] > write_len:
                            seam_voiced = f0[-(write_len + 1)] > 0
                            pitch[-(write_len + 1)] = torch.where(
                                seam_voiced, pitch[-(write_len + 1)], torch.zeros_like(pitch[-(write_len + 1)])
                            )
                            pitchf[-(write_len + 1)] = torch.where(
                                seam_voiced, pitchf[-(write_len + 1)], torch.zeros_like(pitchf[-(write_len + 1)])
                            )
            else:
                circular_write(f0_coarse, pitch, scratch=pitch_scratch)
                circular_write(f0, pitchf, scratch=pitchf_scratch)
                if voicing_conf is not None:
                    circular_write(raw_conf, voicing_conf, scratch=voicing_conf_scratch)
        else:
            pitch = f0_coarse
            pitchf = f0
            voicing_conf = raw_conf

        if voicing_conf is None:
            voicing_conf = (pitchf > 0).float()

        return pitch.unsqueeze(0), pitchf.unsqueeze(0), voicing_conf.unsqueeze(0)

    def set_index_search_device(self, search_device: str) -> None:
        mode = str(search_device).strip().lower()
        if mode not in ("auto", "gpu", "cpu"):
            mode = "auto"
        if mode != getattr(self, "_index_search_device", None):
            self.reset_index_prep_graph()
        self._index_search_device = mode
        if not self.use_index or self.index_reconstruct is None:
            return

        if mode == "cpu":
            freed_gpu = False
            if self.index_reconstruct.device.type != "cpu" or self.index_reconstruct.dtype != torch.float32:
                self.index_reconstruct = (
                    self.index_reconstruct.detach().to(device="cpu", dtype=torch.float32).contiguous()
                )
                freed_gpu = True
            if self._gpu_index_norms is not None:
                self._gpu_index_norms = None
                freed_gpu = True
            if self._gpu_index_norms_match is not None:
                self._gpu_index_norms_match = None
                freed_gpu = True
            if getattr(self, "_gpu_index_unit", None) is not None:
                self._gpu_index_unit = None
                freed_gpu = True
            self._gpu_index_fp16_disabled = False
            self.use_torch_gpu_index = False
            if getattr(self, "index", None) is None and getattr(self, "_index_path", None):
                try:
                    self.index = faiss.read_index(self._index_path)
                    self._ensure_ivf_nprobe(self.index)
                except Exception as e:
                    logger.warning(f"Failed to reload CPU FAISS index from {self._index_path}: {e}")
            if freed_gpu:
                if self.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                elif self.device.type == "mps" and hasattr(torch, "mps"):
                    torch.mps.empty_cache()
                logger.info("Offloaded RVC index tensors to CPU and released GPU memory.")
            return

        if not self.use_gpu_index and self.device.type in ("cuda", "mps"):
            dm = getattr(self, "device_manager", None)
            can_fp16 = self.device.type == "cuda" and (
                dm.fp16_available if dm is not None else torch.cuda.is_available()
            )
            fp16_disabled = getattr(self, "_gpu_index_fp16_disabled", False)
            if (
                self.use_torch_gpu_index
                and self.index_reconstruct.device == self.device
                and self.index_reconstruct.dtype in (torch.float16, torch.float32)
                and self._gpu_index_norms is not None
                and self._gpu_index_norms_match is not None
                and (
                    self.index_reconstruct.dtype == torch.float16
                    or not can_fp16
                    or fp16_disabled
                )
            ):
                return
            try:
                bank_f32 = self.index_reconstruct.detach().to(
                    device=self.device, dtype=torch.float32
                ).contiguous()
                ntotal = bank_f32.shape[0]
                norms = torch.empty(ntotal, dtype=torch.float32, device=self.device)
                chunk_sz = 65536
                for start in range(0, ntotal, chunk_sz):
                    end = min(start + chunk_sz, ntotal)
                    norms[start:end] = torch.sum(bank_f32[start:end] ** 2, dim=1)
                self._gpu_index_norms = norms

                use_fp16_bank = (
                    can_fp16
                    and ntotal > 0
                    and float(norms.max().item()) <= 30000.0
                    and float(bank_f32.abs().max().item()) <= 60000.0
                )
                self._gpu_index_fp16_disabled = not use_fp16_bank
                if use_fp16_bank:
                    self.index_reconstruct = bank_f32.to(dtype=torch.float16).contiguous()
                    self._gpu_index_norms_match = norms.to(dtype=torch.float16).unsqueeze(0).contiguous()
                else:
                    self.index_reconstruct = bank_f32
                    self._gpu_index_norms_match = norms.unsqueeze(0).contiguous()
                unit_f32 = bank_f32 / torch.sqrt(norms.clamp_min(1e-12)).unsqueeze(1)
                self._gpu_index_unit = unit_f32.to(dtype=self.index_reconstruct.dtype).contiguous()
                self.use_torch_gpu_index = True
                if getattr(self, "_index_path", None) and getattr(self, "index", None) is not None:
                    self.index = None
                logger.info(
                    f"Enabled zero-copy PyTorch GPU index search ({ntotal} vectors, dtype={self.index_reconstruct.dtype})."
                )
            except Exception as e:
                logger.warning(f"Failed to prepare PyTorch GPU index search, falling back to CPU FAISS: {e}")
                self.use_torch_gpu_index = False
                self._gpu_index_norms = None
                self._gpu_index_norms_match = None
                self._gpu_index_unit = None
        elif self.use_gpu_index and self.index_reconstruct.device != self.device:
            self.index_reconstruct = self.index_reconstruct.to(
                device=self.device, dtype=torch.float32
            ).contiguous()

    def reset_index_state(self) -> None:
        self._prev_index_delta_raw = None
        self._prev_index_gate = None
        self._prev_index_guide = None
        self._feat_align_tgt_mean = None
        self._feat_align_tgt_std = None
        self._feat_align_src_mean = None
        self._feat_align_src_var = None
        self._feat_align_initialized = None

    def _ensure_feat_align_target_stats(
        self, channels: int, device: torch.device
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        bank = self.index_reconstruct
        if bank is None or bank.ndim != 2 or int(bank.shape[1]) != int(channels) or bank.shape[0] == 0:
            return None, None
        cached_mean = self._feat_align_tgt_mean
        cached_std = self._feat_align_tgt_std
        if (
            cached_mean is None
            or cached_std is None
            or cached_mean.device != device
            or cached_mean.shape != (1, 1, channels)
        ):
            bank_f32 = bank.detach().to(device=device, dtype=torch.float32)
            mean = bank_f32.mean(dim=0)
            std = torch.nan_to_num(bank_f32.std(dim=0), nan=1e-4, posinf=1e-4, neginf=1e-4).clamp(min=1e-4)
            self._feat_align_tgt_mean = mean.reshape(1, 1, channels)
            self._feat_align_tgt_std = std.reshape(1, 1, channels)
            self._feat_align_src_mean = None
            self._feat_align_src_var = None
            self._feat_align_initialized = None
        return self._feat_align_tgt_mean, self._feat_align_tgt_std

    def _apply_feature_alignment(
        self, feats: torch.Tensor, pitchf: torch.Tensor | None, strength: float
    ) -> torch.Tensor:
        if feats.ndim != 3 or feats.shape[0] != 1 or feats.shape[1] == 0:
            return feats
        _, frames, channels = feats.shape
        feats_f32 = feats.float()
        if pitchf is not None and pitchf.numel() > 0:
            voiced = (pitchf.reshape(-1).to(device=feats.device) > 0)[::2]
            if voiced.numel() < frames:
                voiced = F.pad(voiced, (0, frames - voiced.numel()), value=False)
            voiced = voiced[:frames]
            voiced_mask = voiced.to(dtype=torch.float32).reshape(1, frames, 1)
        else:
            frame_norm = torch.linalg.vector_norm(feats_f32, ord=2, dim=-1, keepdim=True)
            voiced_mask = (frame_norm > frame_norm.mean() * 0.2).to(dtype=torch.float32)

        tgt_mean, tgt_std = self._ensure_feat_align_target_stats(channels, feats.device)
        if tgt_mean is None or tgt_std is None:
            return feats
        count = voiced_mask.sum(dim=1, keepdim=True)
        denom = count.clamp_min(1.0)
        block_mean = (feats_f32 * voiced_mask).sum(dim=1, keepdim=True) / denom
        diff = feats_f32 - block_mean
        block_var = (diff * diff * voiced_mask).sum(dim=1, keepdim=True) / denom
        valid = count >= 2.0

        src_mean = getattr(self, "_feat_align_src_mean", None)
        src_var = getattr(self, "_feat_align_src_var", None)
        init_state = getattr(self, "_feat_align_initialized", None)
        if (
            src_mean is None
            or src_var is None
            or init_state is None
            or src_mean.device != feats.device
            or src_var.device != feats.device
            or init_state.device != feats.device
        ):
            src_mean = torch.zeros((1, 1, channels), device=feats.device, dtype=torch.float32)
            src_var = torch.zeros_like(src_mean)
            init_state = torch.zeros((1, 1, 1), device=feats.device, dtype=torch.bool)

        momentum = 0.08
        first_init = (~init_state) & valid
        ema_update = init_state & valid
        ema_mean = (1.0 - momentum) * src_mean + momentum * block_mean
        ema_var = (1.0 - momentum) * src_var + momentum * block_var
        new_mean = torch.where(first_init, block_mean, torch.where(ema_update, ema_mean, src_mean))
        new_var = torch.where(first_init, block_var, torch.where(ema_update, ema_var, src_var))
        self._feat_align_src_mean = new_mean.detach()
        self._feat_align_src_var = new_var.detach()
        self._feat_align_initialized = (init_state | valid).detach()

        aligned = (feats_f32 - new_mean) * torch.rsqrt(new_var + 1e-4) * tgt_std + tgt_mean
        apply_mask = voiced_mask * ema_update.to(dtype=torch.float32)
        out = feats_f32 + float(strength) * apply_mask * (aligned - feats_f32)
        return out.to(dtype=feats.dtype)

    def _get_index_prep_graph_runner(self, like: torch.Tensor):
        if like.device.type != "cuda" or not DeviceManager.get_instance().use_cuda_graph():
            return None
        runner = getattr(self, "_index_prep_graph_runner", None)
        if runner is None:
            runner = StaticCUDAGraphRunner(
                self._index_and_blend_core,
                warmup_steps=3,
                name="IndexPrep",
                max_graphs=4,
            )
            self._index_prep_graph_runner = runner
        return runner

    def reset_index_prep_graph(self) -> None:
        runner = getattr(self, "_index_prep_graph_runner", None)
        if runner is not None:
            runner.reset()

    def _copy_index_history(self, name: str, value: torch.Tensor) -> torch.Tensor:
        current = getattr(self, name, None)
        if (
            current is None
            or current.shape != value.shape
            or current.device != value.device
            or current.dtype != value.dtype
        ):
            current = torch.empty_like(value)
            setattr(self, name, current)
        current.copy_(value)
        return current

    def _index_and_blend_core(
        self,
        feats_in: torch.Tensor,
        audio_16k: torch.Tensor,
        pitch_in: torch.Tensor,
        pitchf_in: torch.Tensor,
        voicing_conf_in: torch.Tensor,
        prev_delta: torch.Tensor,
        prev_guide: torch.Tensor,
        index_rate_t: torch.Tensor,
        protect_t: torch.Tensor,
        gate_strength_t: torch.Tensor,
        index_smooth_t: torch.Tensor,
        top_k_t: torch.Tensor,
        *core_args,
    ):
        """Tensor-only index retrieval, temporal smoothing, protection and feature fusion."""
        # Accept the legacy private call shape used by existing graph tests, plus the
        # extra tensor input used by the voiced-boost graph path.
        if len(core_args) == 5:
            voiced_boost_t = None
            skip_offset, audio_feats_len, pitch_hop_frames, use_f0, search_device = core_args
        elif len(core_args) == 6:
            voiced_boost_t, skip_offset, audio_feats_len, pitch_hop_frames, use_f0, search_device = core_args
        else:
            raise TypeError("invalid index blend core arguments")
        feats_orig_slice = feats_in[0, skip_offset:]
        index_audio, index_gate = self._search_index_with_gate(
            feats_orig_slice.float(), top_k=top_k_t, gate_strength=gate_strength_t, search_device=search_device
        )
        delta_raw_unsmoothed = (index_audio.to(dtype=feats_in.dtype) - feats_orig_slice) * index_gate.to(
            dtype=feats_in.dtype
        )
        guide_seq = feats_orig_slice
        hop_10ms = pitch_hop_frames if pitch_hop_frames >= 1 else None
        hop_20ms = hop_10ms // 2 if (hop_10ms is not None and hop_10ms >= 2) else None
        delta_raw = self._smooth_index_temporal(
            delta_raw_unsmoothed,
            index_smooth_t,
            prev_seq=prev_delta,
            hop_20ms=hop_20ms,
            hop_10ms=hop_10ms,
            guide_seq=guide_seq,
            prev_guide_seq=prev_guide,
        )

        up_start = skip_offset * 2
        rem = audio_feats_len - up_start
        out_feats = self._upscale(feats_in)[:, :audio_feats_len, :]
        out_pitch = pitch_in[:, -audio_feats_len:] if use_f0 else pitch_in
        out_pitchf = pitchf_in[:, -audio_feats_len:] if use_f0 else pitchf_in
        out_conf = voicing_conf_in[:, -audio_feats_len:] if use_f0 else voicing_conf_in

        if rem > 0:
            delta_up = self._upscale(delta_raw.unsqueeze(0))[:, :rem, :]
            # Always compute the fricative envelope. On short audio, use unity, matching the old None path.
            fric_scale = torch.ones((1, rem, 1), device=feats_in.device, dtype=torch.float32)
            if audio_16k.numel() >= audio_feats_len * WINDOW_SIZE:
                seg = audio_16k[up_start * WINDOW_SIZE : audio_feats_len * WINDOW_SIZE].float().view(
                    rem, WINDOW_SIZE
                )
                e_tot = torch.mean(seg * seg, dim=1)
                diff = seg[:, 1:] - seg[:, :-1]
                e_diff = torch.mean(diff * diff, dim=1)
                hf_ratio = torch.sqrt(e_diff / (e_tot + 1e-8))
                consonant_keep = torch.where(
                    e_tot > 1e-7,
                    torch.clamp((hf_ratio - 0.85) / 0.55, 0.0, 1.0),
                    torch.zeros_like(hf_ratio),
                )
                fric_scale = (1.0 - 0.85 * consonant_keep).view(1, rem, 1)

            if use_f0:
                conf_slice = out_conf[:, up_start:audio_feats_len].clamp(0.0, 1.0)
                pitchf_slice = out_pitchf[:, up_start:audio_feats_len]
                # Continuous protect ramp from 0.0 -> 0.5 (no cliff at 0.49 -> 0.50).
                protect_eff = (protect_t.to(dtype=out_feats.dtype) * 2.0).clamp(0.0, 1.0)
                protect_blend = (protect_eff + (1.0 - protect_eff) * conf_slice).unsqueeze(-1)
                scale = protect_blend * fric_scale.to(dtype=out_feats.dtype)
            else:
                scale = fric_scale.to(dtype=out_feats.dtype)
            eff_rate = index_rate_t.to(dtype=out_feats.dtype)
            if use_f0 and voiced_boost_t is not None:
                voiced_weight = torch.maximum(
                    ((conf_slice - 0.35) / 0.35).clamp(0.0, 1.0),
                    (pitchf_slice > 0.0).to(dtype=conf_slice.dtype) * conf_slice.clamp(0.2, 1.0),
                ).to(dtype=out_feats.dtype).unsqueeze(-1)
                base_rate = index_rate_t.to(dtype=out_feats.dtype)
                boosted_rate = torch.clamp(base_rate * 1.25, max=1.0)
                eff_rate = base_rate + voiced_boost_t.to(dtype=out_feats.dtype) * voiced_weight * (
                    boosted_rate - base_rate
                )
            effective_scale = eff_rate * scale
            orig_slice = out_feats[:, up_start:audio_feats_len, :]
            updated = orig_slice + delta_up * effective_scale
            orig_norm = torch.linalg.vector_norm(orig_slice.float(), dim=-1, keepdim=True)
            upd_norm = torch.linalg.vector_norm(updated.float(), dim=-1, keepdim=True)
            norm_ratio = (orig_norm / upd_norm.clamp_min(1e-6)).clamp(0.85, 1.15)
            has_norm = (orig_norm > 1e-4) & (upd_norm > 1e-4)
            updated = torch.where(has_norm, updated * norm_ratio.to(dtype=updated.dtype), updated)
            out_feats[:, up_start:audio_feats_len, :] = updated
        return out_feats, out_pitch, out_pitchf, out_conf, delta_raw_unsmoothed, guide_seq, index_gate

    def _get_index_scalar_tensor(self, name: str, value: float, like: torch.Tensor) -> torch.Tensor:
        """Return a persistent scalar input buffer, refreshed without changing its address."""
        entry = self._index_scalar_tensors.get(name)
        if entry is None:
            tensor = torch.tensor(float(value), device=like.device, dtype=torch.float32)
            self._index_scalar_tensors[name] = (tensor, float(value))
            return tensor
        tensor, old_value = entry
        if tensor.device != like.device:
            tensor = torch.tensor(float(value), device=like.device, dtype=torch.float32)
            old_value = float(value)
        elif old_value != float(value):
            tensor.fill_(float(value))
            old_value = float(value)
        self._index_scalar_tensors[name] = (tensor, old_value)
        return tensor

    @staticmethod
    def _ensure_ivf_nprobe(index, min_nprobe: int = 32) -> None:
        if (
            index is None
            or not isinstance(index, faiss.Index)
            or not type(index).__module__.startswith("faiss")
        ):
            return
        try:
            ivf = faiss.extract_index_ivf(index)
        except Exception:
            return
        if ivf is None:
            return
        nlist = int(getattr(ivf, "nlist", 0) or 0)
        cur = int(getattr(ivf, "nprobe", 0) or 0)
        if nlist > 0:
            target = min(nlist, int(min_nprobe))
            if cur < target:
                ivf.nprobe = target
                logger.info(f"Adjusted FAISS IVF nprobe from {cur} to {target} (nlist={nlist}).")

    @staticmethod
    def _pad_index_seq_1frame(
        seq: torch.Tensor,
        prev_seq: Optional[torch.Tensor],
        eff_hop_10ms: Optional[int],
    ) -> torch.Tensor:
        if (
            prev_seq is not None
            and eff_hop_10ms is not None
            and eff_hop_10ms >= 1
            and prev_seq.ndim == 2
            and prev_seq.shape[1] == seq.shape[1]
            and prev_seq.device == seq.device
        ):
            prev_c = prev_seq.to(dtype=seq.dtype)
            h = eff_hop_10ms // 2
            if eff_hop_10ms % 2 == 0:
                if 1 <= h <= prev_c.shape[0]:
                    left_pad = prev_c[h - 1 : h]
                else:
                    left_pad = seq[0:1]
            else:
                if h >= 1 and h + 1 <= prev_c.shape[0]:
                    left_pad = 0.5 * (prev_c[h - 1 : h] + prev_c[h : h + 1])
                elif prev_c.shape[0] >= 1:
                    left_pad = prev_c[0:1]
                else:
                    left_pad = seq[0:1]
        else:
            left_pad = seq[0:1]
        right_pad = seq[-1:]
        return torch.cat([left_pad, seq, right_pad], dim=0)

    @staticmethod
    def _smooth_index_temporal(
        seq: torch.Tensor,
        smooth: float | torch.Tensor,
        prev_seq: Optional[torch.Tensor] = None,
        hop_20ms: Optional[int] = None,
        hop_10ms: Optional[int] = None,
        guide_seq: Optional[torch.Tensor] = None,
        prev_guide_seq: Optional[torch.Tensor] = None,
        sim_low: float = 0.72,
        sim_high: float = 0.92,
    ) -> torch.Tensor:
        if seq.shape[0] < 2:
            return seq
        smooth_is_tensor = isinstance(smooth, torch.Tensor)
        s = (
            smooth.to(device=seq.device, dtype=seq.dtype).clamp(0.0, 1.0)
            if smooth_is_tensor
            else max(0.0, min(1.0, float(smooth)))
        )
        if not smooth_is_tensor and s <= 1e-6:
            return seq
        eff_hop_10ms = (
            int(hop_10ms)
            if (hop_10ms is not None and int(hop_10ms) >= 1)
            else (int(hop_20ms) * 2 if (hop_20ms is not None and int(hop_20ms) >= 1) else None)
        )
        padded = Pipeline._pad_index_seq_1frame(seq, prev_seq, eff_hop_10ms)
        left = padded[:-2]
        center = padded[1:-1]
        right = padded[2:]

        if guide_seq is not None and guide_seq.ndim == 2 and guide_seq.shape[0] == seq.shape[0]:
            guide_padded = Pipeline._pad_index_seq_1frame(guide_seq, prev_guide_seq, eff_hop_10ms)
            g_norm = F.normalize(guide_padded.float(), p=2, dim=-1, eps=1e-6)
            sim_l = (g_norm[1:-1] * g_norm[:-2]).sum(dim=-1, keepdim=True)
            sim_r = (g_norm[1:-1] * g_norm[2:]).sum(dim=-1, keepdim=True)
            denom = max(1e-6, float(sim_high) - float(sim_low))
            e_l = torch.clamp((sim_l - float(sim_low)) / denom, 0.0, 1.0)
            e_r = torch.clamp((sim_r - float(sim_low)) / denom, 0.0, 1.0)
            w_l = (0.25 * s) * e_l.to(dtype=seq.dtype)
            w_r = (0.25 * s) * e_r.to(dtype=seq.dtype)
            w_c = 1.0 - w_l - w_r
            smoothed = w_l * left + w_c * center + w_r * right
            return torch.where(s <= 1e-6, seq, smoothed) if smooth_is_tensor else smoothed

        w = 0.25 * s
        smoothed = w * (left + right) + (1.0 - 2.0 * w) * center
        return torch.where(s <= 1e-6, seq, smoothed) if smooth_is_tensor else smoothed

    @staticmethod
    def _compute_index_gate(
        score: torch.Tensor,
        q_norms: torch.Tensor,
        gate_s: float | torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        rel_dist = score[:, 0] / (q_norms.squeeze(1) + 1e-6)
        raw_gate = torch.clamp((1.2 - rel_dist) / 0.6, 0.0, 1.0)
        if isinstance(gate_s, torch.Tensor):
            gate_s_t = gate_s.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
            gate = 1.0 - gate_s_t * (1.0 - raw_gate)
            return torch.where(gate_s_t <= 1e-6, torch.ones_like(gate), gate).unsqueeze(-1)
        gate_s = max(0.0, min(1.0, float(gate_s)))
        if gate_s <= 1e-6:
            return torch.ones((q_norms.shape[0], 1), dtype=torch.float32, device=device)
        return (1.0 - gate_s * (1.0 - raw_gate)).unsqueeze(-1)

    @staticmethod
    def _align_index_norm(
        retrieved: torch.Tensor,
        q_l2: torch.Tensor,
        min_ratio: float = 0.85,
        max_ratio: float = 1.15,
    ) -> torch.Tensor:
        r_f32 = retrieved.float()
        r_l2 = torch.linalg.vector_norm(r_f32, dim=1, keepdim=True).clamp_min(1e-6)
        target_l2 = torch.clamp(r_l2, min=q_l2 * float(min_ratio), max=q_l2 * float(max_ratio))
        scale = torch.where(q_l2 > 1e-6, target_l2 / r_l2, torch.ones_like(r_l2))
        return (r_f32 * scale).to(dtype=retrieved.dtype)

    def _search_index_with_gate(
        self,
        audio: torch.Tensor,
        top_k: int | torch.Tensor = 5,
        gate_strength: float | torch.Tensor = 1.0,
        search_device: str = "auto",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(top_k, torch.Tensor):
            return self._search_index_with_gate_dynamic_gpu(audio, top_k, gate_strength)
        top_k = max(1, min(_MAX_INDEX_TOP_K, int(top_k)))
        gate_s = (
            gate_strength.to(device=self.device, dtype=torch.float32).clamp(0.0, 1.0)
            if isinstance(gate_strength, torch.Tensor)
            else max(0.0, min(1.0, float(gate_strength)))
        )
        mode = str(search_device).strip().lower()
        if mode not in ("auto", "gpu", "cpu"):
            mode = "auto"
        if (
            getattr(self, "use_index", False)
            and self.device.type in ("cuda", "mps")
            and mode != getattr(self, "_index_search_device", None)
        ):
            self.set_index_search_device(mode)
        q_f32 = audio.float()
        q_norms = torch.sum(q_f32 ** 2, dim=1, keepdim=True)
        use_torch_gpu = (
            mode != "cpu"
            and self.use_torch_gpu_index
            and self._gpu_index_norms is not None
        )
        if use_torch_gpu:
            q_unit_f32 = F.normalize(q_f32, p=2, dim=1, eps=1e-6)
            unit_q_norms = torch.ones_like(q_norms)
            q_l2 = torch.sqrt(q_norms.clamp_min(1e-12))
            log_q_l2 = torch.log(q_l2)
            log_bank_l2 = 0.5 * torch.log(self._gpu_index_norms.clamp_min(1e-12))
            norm_penalty_lambda = 0.20

            q_unit_match = q_unit_f32.to(dtype=self.index_reconstruct.dtype)
            unit_bank = getattr(self, "_gpu_index_unit", None)
            if (
                unit_bank is None
                or unit_bank.shape != self.index_reconstruct.shape
                or unit_bank.device != self.index_reconstruct.device
            ):
                inv_norm = torch.rsqrt(self._gpu_index_norms.clamp_min(1e-12)).unsqueeze(1)
                unit_bank = (self.index_reconstruct.float() * inv_norm).to(dtype=self.index_reconstruct.dtype)
            ntotal = self.index_reconstruct.shape[0]
            k_eff = min(top_k, ntotal)
            norms_match = getattr(self, "_gpu_index_norms_match", None)

            if norms_match is not None:
                k_cand = min(max(k_eff * 4, 16), ntotal)
                if ntotal <= 131072:
                    sims = torch.matmul(q_unit_match, unit_bank.t())
                    _, ix = torch.topk(sims, k=k_cand, dim=1, largest=True)
                else:
                    chunk_sz = 65536
                    cand_scores = []
                    cand_indices = []
                    for start in range(0, ntotal, chunk_sz):
                        end = min(start + chunk_sz, ntotal)
                        sims = torch.matmul(q_unit_match, unit_bank[start:end].t())
                        sc, idx = torch.topk(sims, k=min(k_cand, end - start), dim=1, largest=True)
                        cand_scores.append(sc)
                        cand_indices.append(idx + start)
                    all_scores = torch.cat(cand_scores, dim=1)
                    all_indices = torch.cat(cand_indices, dim=1)
                    _, pos = torch.topk(all_scores, k=k_cand, dim=1, largest=True)
                    ix = torch.gather(all_indices, 1, pos)

                cand_unit = unit_bank[ix].float()
                cos_k = torch.sum(q_unit_f32.unsqueeze(1) * cand_unit, dim=2).clamp(-1.0, 1.0)
                log_norm_diff = log_q_l2 - log_bank_l2[ix]
                score = (2.0 * (1.0 - cos_k) + norm_penalty_lambda * (log_norm_diff ** 2)).clamp_min_(1e-8)
                cand = self.index_reconstruct[ix].float()
                if k_cand > k_eff:
                    score, sel = torch.topk(score, k=k_eff, dim=1, largest=False)
                    cand = torch.gather(cand, 1, sel.unsqueeze(-1).expand(-1, -1, cand.shape[2]))
                gate = self._compute_index_gate(score, unit_q_norms, gate_s, self.device)
                if k_eff == 1:
                    out = self._align_index_norm(cand[:, 0], q_l2)
                    return out.to(dtype=self.index_reconstruct.dtype), gate
                weight = torch.square(1.0 / (score + 1e-6))
                weight.div_(weight.sum(dim=1, keepdim=True))
                out = torch.sum(cand * weight.unsqueeze(2), dim=1)
                return self._align_index_norm(out, q_l2), gate

            if ntotal <= 131072:
                sims = torch.matmul(q_unit_match, unit_bank.t()).float().clamp(-1.0, 1.0)
                log_norm_diff = log_q_l2 - log_bank_l2.unsqueeze(0)
                dist2 = (2.0 * (1.0 - sims) + norm_penalty_lambda * (log_norm_diff ** 2)).clamp_min_(1e-8)
                score, ix = torch.topk(dist2, k=k_eff, dim=1, largest=False)
            else:
                chunk_sz = 65536
                cand_scores = []
                cand_indices = []
                for start in range(0, ntotal, chunk_sz):
                    end = min(start + chunk_sz, ntotal)
                    sims = torch.matmul(q_unit_match, unit_bank[start:end].t()).float().clamp(-1.0, 1.0)
                    log_norm_diff = log_q_l2 - log_bank_l2[start:end].unsqueeze(0)
                    dist2 = (
                        2.0 * (1.0 - sims) + norm_penalty_lambda * (log_norm_diff ** 2)
                    ).clamp_min_(1e-8)
                    sc, idx = torch.topk(dist2, k=min(k_eff, end - start), dim=1, largest=False)
                    cand_scores.append(sc)
                    cand_indices.append(idx + start)
                all_scores = torch.cat(cand_scores, dim=1)
                all_indices = torch.cat(cand_indices, dim=1)
                score, pos = torch.topk(all_scores, k=k_eff, dim=1, largest=False)
                ix = torch.gather(all_indices, 1, pos)

            gate = self._compute_index_gate(score, unit_q_norms, gate_s, self.device)
            if k_eff == 1:
                out = self._align_index_norm(self.index_reconstruct[ix.squeeze(1)], q_l2)
                return out.to(dtype=self.index_reconstruct.dtype), gate
            weight = torch.square(1.0 / (score + 1e-6))
            weight /= weight.sum(dim=1, keepdim=True)
            out = torch.sum(self.index_reconstruct[ix].float() * weight.unsqueeze(2), dim=1)
            return self._align_index_norm(out, q_l2), gate

        # CPU / Linux faiss-gpu fallback
        if getattr(self, "index", None) is None and getattr(self, "_index_path", None):
            self.index = faiss.read_index(self._index_path)
            self._ensure_ivf_nprobe(self.index)
        k_eff = min(top_k, self.index.ntotal)
        query = audio if self.use_gpu_index else audio.detach().cpu()
        reconstruct_dev = self.index_reconstruct.device
        if k_eff == 1:
            score, ix = self.index.search(query, 1)
            score = score.to(self.device).float()
            ix_gather = ix.to(reconstruct_dev)
            gate = self._compute_index_gate(score, q_norms, gate_s, self.device)
            return self.index_reconstruct[ix_gather.squeeze(1)].to(self.device), gate

        score, ix = self.index.search(query, k=k_eff)
        score = score.to(self.device).float()
        ix_gather = ix.to(reconstruct_dev)
        gate = self._compute_index_gate(score, q_norms, gate_s, self.device)
        weight = torch.square(1.0 / (score + 1e-6))
        weight /= weight.sum(dim=1, keepdim=True)
        cand = self.index_reconstruct[ix_gather].to(device=self.device, dtype=torch.float32)
        return torch.sum(cand * weight.unsqueeze(2), dim=1), gate

    def _search_index_with_gate_dynamic_gpu(
        self, audio: torch.Tensor, top_k_t: torch.Tensor, gate_strength: float | torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """GPU search with a fixed output width; top_k changes through a device scalar."""
        bank = self.index_reconstruct
        ntotal = bank.shape[0]
        max_k = min(_MAX_INDEX_TOP_K, ntotal)
        if max_k <= 0:
            empty = audio.new_zeros(audio.shape)
            return empty, audio.new_ones((audio.shape[0], 1), dtype=torch.float32)
        k_t = top_k_t.reshape(()).to(device=audio.device, dtype=torch.int64).clamp(1, max_k)
        q = audio.float()
        q_norms = torch.sum(q * q, dim=1, keepdim=True)
        q_l2 = torch.sqrt(q_norms.clamp_min(1e-12))
        q_unit = F.normalize(q, p=2, dim=1, eps=1e-6)
        unit_bank = self._gpu_index_unit
        rank = torch.arange(max_k, device=audio.device, dtype=torch.int64).view(1, -1)
        keep_rank = rank < k_t
        norms_match = self._gpu_index_norms_match

        if norms_match is not None:
            pre_k = min(_MAX_INDEX_TOP_K * 4, ntotal)
            candidate_count = torch.maximum(k_t * 4, torch.full_like(k_t, 16)).clamp(max=ntotal)
            if ntotal <= 131072:
                sims = torch.matmul(q_unit.to(dtype=unit_bank.dtype), unit_bank.t())
                _, ix = torch.topk(sims, k=pre_k, dim=1, largest=True)
                cand_rank = torch.arange(pre_k, device=audio.device).view(1, -1)
                cand_valid = cand_rank < candidate_count
            else:
                cand_ixs = []
                cand_sims = []
                chunk_sz = 65536
                for start in range(0, ntotal, chunk_sz):
                    end = min(start + chunk_sz, ntotal)
                    local_k = min(pre_k, end - start)
                    sims = torch.matmul(q_unit.to(dtype=unit_bank.dtype), unit_bank[start:end].t())
                    local_scores, local_ix = torch.topk(sims, k=local_k, dim=1, largest=True)
                    cand_ixs.append(local_ix + start)
                    cand_sims.append(local_scores)
                ix = torch.cat(cand_ixs, dim=1)
                all_sims = torch.cat(cand_sims, dim=1)
                _, global_pos = torch.topk(all_sims, k=pre_k, dim=1, largest=True)
                ix = torch.gather(ix, 1, global_pos)
                global_rank = torch.arange(pre_k, device=audio.device).view(1, -1)
                cand_valid = global_rank < candidate_count
            cand_unit = unit_bank[ix].float()
            cos = torch.sum(q_unit.unsqueeze(1) * cand_unit, dim=2).clamp(-1.0, 1.0)
            log_q = torch.log(q_l2)
            log_bank = 0.5 * torch.log(self._gpu_index_norms.clamp_min(1e-12))
            log_diff = log_q - log_bank[ix]
            candidate_score = (2.0 * (1.0 - cos) + 0.20 * (log_diff ** 2)).clamp_min(1e-8)
            candidate_score = candidate_score.masked_fill(~cand_valid, float("inf"))
            score, pos = torch.topk(candidate_score, k=max_k, dim=1, largest=False)
            ix = torch.gather(ix, 1, pos)
        else:
            if ntotal <= 131072:
                sims = torch.matmul(q_unit.to(dtype=bank.dtype), unit_bank.t()).float().clamp(-1.0, 1.0)
                log_diff = torch.log(q_l2) - 0.5 * torch.log(self._gpu_index_norms.clamp_min(1e-12)).unsqueeze(0)
                dist = (2.0 * (1.0 - sims) + 0.20 * (log_diff ** 2)).clamp_min(1e-8)
                score, ix = torch.topk(dist, k=max_k, dim=1, largest=False)
            else:
                cand_scores = []
                cand_indices = []
                chunk_sz = 65536
                for start in range(0, ntotal, chunk_sz):
                    end = min(start + chunk_sz, ntotal)
                    sims = torch.matmul(q_unit.to(dtype=bank.dtype), unit_bank[start:end].t()).float().clamp(-1.0, 1.0)
                    log_diff = torch.log(q_l2) - 0.5 * torch.log(self._gpu_index_norms[start:end].clamp_min(1e-12)).unsqueeze(0)
                    dist = (2.0 * (1.0 - sims) + 0.20 * (log_diff ** 2)).clamp_min(1e-8)
                    sc, local_ix = torch.topk(dist, k=min(max_k, end - start), dim=1, largest=False)
                    cand_scores.append(sc)
                    cand_indices.append(local_ix + start)
                score_all = torch.cat(cand_scores, dim=1)
                ix_all = torch.cat(cand_indices, dim=1)
                score, pos = torch.topk(score_all, k=max_k, dim=1, largest=False)
                ix = torch.gather(ix_all, 1, pos)

        gate = self._compute_index_gate(score, torch.ones_like(q_norms), gate_strength, audio.device)
        cand = bank[ix].float()
        weight = torch.square(1.0 / (score + 1e-6)) * keep_rank.to(dtype=score.dtype)
        weight = weight / weight.sum(dim=1, keepdim=True).clamp_min(1e-20)
        out = torch.sum(cand * weight.unsqueeze(2), dim=1)
        return self._align_index_norm(out, q_l2).to(dtype=bank.dtype), gate

    def _search_index(self, audio: torch.Tensor, top_k: int = 1) -> torch.Tensor:
        retrieved, _ = self._search_index_with_gate(audio, top_k=top_k)
        return retrieved

    @staticmethod
    def _compute_fricative_index_scale(
        audio_16k: torch.Tensor,
        up_start: int,
        audio_feats_len: int,
    ) -> Optional[torch.Tensor]:
        rem = audio_feats_len - up_start
        if rem <= 0 or audio_16k.numel() < audio_feats_len * WINDOW_SIZE:
            return None
        seg = audio_16k[up_start * WINDOW_SIZE : audio_feats_len * WINDOW_SIZE].float().view(
            rem, WINDOW_SIZE
        )
        e_tot = torch.mean(seg * seg, dim=1)
        diff = seg[:, 1:] - seg[:, :-1]
        e_diff = torch.mean(diff * diff, dim=1)
        hf_ratio = torch.sqrt(e_diff / (e_tot + 1e-8))
        consonant_keep = torch.where(
            e_tot > 1e-7,
            torch.clamp((hf_ratio - 0.85) / 0.55, 0.0, 1.0),
            torch.zeros_like(hf_ratio),
        )
        return (1.0 - 0.85 * consonant_keep).view(1, rem, 1)

    def _upscale(self, feats: torch.Tensor) -> torch.Tensor:
        return torch.stack([feats, feats], dim=2).flatten(1, 2)

    def _get_cached_plen(self, audio_feats_len: int) -> torch.Tensor:
        if (
            self._cached_plen_tensor is None
            or self._cached_plen_val != audio_feats_len
            or self._cached_plen_tensor.device != self.device
        ):
            self._cached_plen_val = audio_feats_len
            self._cached_plen_tensor = torch.tensor([audio_feats_len], device=self.device, dtype=torch.int64)
        return self._cached_plen_tensor

    def _get_cached_sid(self, sid: int) -> torch.Tensor:
        if (
            self._cached_sid_tensor is None
            or self._cached_sid_val != sid
            or self._cached_sid_tensor.device != self.device
        ):
            self._cached_sid_val = sid
            self._cached_sid_tensor = torch.tensor([sid], device=self.device, dtype=torch.int64)
        return self._cached_sid_tensor

    def exec(
        self,
        sid: int,
        audio: torch.Tensor,
        pitch: torch.Tensor | None,
        pitchf: torch.Tensor | None,
        f0_up_key: float,
        index_rate: float,
        audio_feats_len: int,
        silence_front: int,
        embOutputLayer: int,
        useFinalProj: bool,
        skip_head: int,
        return_length: int,
        protect: float = 0.5,
        pitch_hop_frames: Optional[int] = None,
        pitch_scratch: Optional[torch.Tensor] = None,
        pitchf_scratch: Optional[torch.Tensor] = None,
        formant_shift: float = 0.0,
        pitch_dist_cfg: Optional[dict] = None,
        voicing_conf: Optional[torch.Tensor] = None,
        voicing_conf_scratch: Optional[torch.Tensor] = None,
        tail_frames: int = 0,
        output_sr: Optional[int] = None,
        index_top_k: int = 5,
        index_gate_strength: float = 1.0,
        index_smooth: float = 0.35,
        index_search_device: str = "auto",
        hop_frames_exact: Optional[float] = None,
        exp_feat_align_enabled: bool = False,
        exp_feat_align_strength: float = 0.35,
        exp_f0_var_match_enabled: bool = False,
        exp_f0_var_match_damping: float = 0.5,
        exp_index_voiced_boost: bool = False,
        exp_pre_vtln_enabled: bool = False,
        exp_pre_vtln_warp: float = 1.0,
    ) -> torch.Tensor:
        with Timer2("Pipeline-Exec", False) as t:
            assert audio.dim() == 1, audio.dim()

            effective_formant_shift = float(formant_shift)
            formant_factor = 2.0 ** (effective_formant_shift / 12.0)
            scaled_window = max(1, int(math.floor(formant_factor * self.model_window)))
            if scaled_window != self.model_window and return_length > 0:
                formant_length = max(1, int(math.ceil(return_length * formant_factor)))
                formant_pitch_comp = effective_formant_shift
                effective_f0_up_key = f0_up_key - effective_formant_shift
            else:
                formant_length = return_length
                formant_pitch_comp = 0.0
                effective_f0_up_key = f0_up_key
            t.record("pre-process")

            # Pitch extraction and feature extraction in parallel via persistent executor
            audio_emb = audio.to(dtype=self.dtype).view(1, -1)
            ensure_graph = getattr(self.embedder, "ensure_graph", None)
            if ensure_graph is not None:
                needs_capture = getattr(self.embedder, "needs_graph_capture", None)
                should_capture = (
                    needs_capture(audio_emb, embOutputLayer, useFinalProj)
                    if needs_capture is not None
                    else True
                )
                if should_capture:
                    if self.use_f0 and self._executor is not None:
                        if self._embedder_stream is not None:
                            self._embedder_stream.wait_stream(torch.cuda.current_stream(self.device))

                        def _capture_on_worker():
                            if self._embedder_stream is not None:
                                with torch.cuda.stream(self._embedder_stream):
                                    ensure_graph(audio_emb, embOutputLayer, useFinalProj)
                            else:
                                ensure_graph(audio_emb, embOutputLayer, useFinalProj)

                        self._executor.submit(_capture_on_worker).result()
                    else:
                        ensure_graph(audio_emb, embOutputLayer, useFinalProj)
            if self.use_f0:
                def _run_feats_worker():
                    try:
                        register_current_thread_mmcss("high")
                    except Exception:
                        pass
                    if self._embedder_stream is not None:
                        with torch.cuda.stream(self._embedder_stream):
                            audio_for_emb = audio
                            if exp_pre_vtln_enabled and abs(float(exp_pre_vtln_warp) - 1.0) > 1e-3:
                                audio_for_emb = apply_stft_vtln(audio, float(exp_pre_vtln_warp))
                            worker_audio_emb = audio_for_emb.to(dtype=self.dtype).view(1, -1)
                            return self.embedder.extract_features(
                                worker_audio_emb, embOutputLayer, useFinalProj
                            )
                    audio_for_emb = audio
                    if exp_pre_vtln_enabled and abs(float(exp_pre_vtln_warp) - 1.0) > 1e-3:
                        audio_for_emb = apply_stft_vtln(audio, float(exp_pre_vtln_warp))
                    worker_audio_emb = audio_for_emb.to(dtype=self.dtype).view(1, -1)
                    return self.embedder.extract_features(worker_audio_emb, embOutputLayer, useFinalProj)

                if self._embedder_stream is not None:
                    self._embedder_stream.wait_stream(torch.cuda.current_stream(self.device))
                fut_feats = self._executor.submit(_run_feats_worker)

                pitch_ok = False
                guard_frames = (
                    min(6, silence_front // WINDOW_SIZE)
                    if (silence_front > 0 and pitch_hop_frames is not None)
                    else 0
                )
                pitch_audio = audio[silence_front - guard_frames * WINDOW_SIZE :]
                try:
                    if self._pitch_stream is not None:
                        cur = torch.cuda.current_stream(self.device)
                        self._pitch_stream.wait_stream(cur)
                        with torch.cuda.stream(self._pitch_stream):
                            pitch, pitchf, voicing_conf = self.extract_pitch(
                                pitch_audio,
                                pitch,
                                pitchf,
                                effective_f0_up_key,
                                pitch_hop_frames=pitch_hop_frames,
                                pitch_scratch=pitch_scratch,
                                pitchf_scratch=pitchf_scratch,
                                pitch_dist_cfg=pitch_dist_cfg,
                                voicing_conf=voicing_conf,
                                voicing_conf_scratch=voicing_conf_scratch,
                                tail_frames=tail_frames,
                                formant_pitch_comp=formant_pitch_comp,
                                left_trim_frames=guard_frames,
                                var_match_enabled=exp_f0_var_match_enabled,
                                var_match_damping=exp_f0_var_match_damping,
                            )
                        cur.wait_stream(self._pitch_stream)
                    else:
                        pitch, pitchf, voicing_conf = self.extract_pitch(
                            pitch_audio,
                            pitch,
                            pitchf,
                            effective_f0_up_key,
                            pitch_hop_frames=pitch_hop_frames,
                            pitch_scratch=pitch_scratch,
                            pitchf_scratch=pitchf_scratch,
                            pitch_dist_cfg=pitch_dist_cfg,
                            voicing_conf=voicing_conf,
                            voicing_conf_scratch=voicing_conf_scratch,
                            tail_frames=tail_frames,
                            formant_pitch_comp=formant_pitch_comp,
                            left_trim_frames=guard_frames,
                            var_match_enabled=exp_f0_var_match_enabled,
                            var_match_damping=exp_f0_var_match_damping,
                        )
                    pitch_ok = True
                finally:
                    if pitch_ok:
                        feats = fut_feats.result()
                        if self._embedder_stream is not None:
                            torch.cuda.current_stream(self.device).wait_stream(self._embedder_stream)
                    else:
                        try:
                            fut_feats.result()
                        except Exception as feats_err:
                            logger.debug(f"Embedder worker also failed during pitch error cleanup: {feats_err}")
                        if self._embedder_stream is not None:
                            try:
                                torch.cuda.current_stream(self.device).wait_stream(self._embedder_stream)
                            except Exception:
                                pass
            else:
                pitch, pitchf, voicing_conf = None, None, None
                audio_for_emb = audio
                if exp_pre_vtln_enabled and abs(float(exp_pre_vtln_warp) - 1.0) > 1e-3:
                    audio_for_emb = apply_stft_vtln(audio, float(exp_pre_vtln_warp))
                audio_emb = audio_for_emb.to(dtype=self.dtype).view(1, -1)
                feats = self.embedder.extract_features(audio_emb, embOutputLayer, useFinalProj)

            feats = torch.cat((feats, feats[:, -1:, :]), 1)
            if exp_feat_align_enabled and exp_feat_align_strength > 0.0:
                feats = self._apply_feature_alignment(feats, pitchf, float(exp_feat_align_strength))
            t.record("extract-pitch-and-feats")

            def _run_infer_stage(
                feats_in: torch.Tensor,
                pitch_in: torch.Tensor | None,
                pitchf_in: torch.Tensor | None,
                voicing_conf_in: torch.Tensor | None,
            ) -> torch.Tensor:
                # Index feature retrieval & protect blending (single upscale)
                is_active_index = self.use_index and index_rate > 0

                if is_active_index:
                    flow_head = max(skip_head - 24, 0)
                    skip_offset = flow_head // 2
                    # Normalize the search mode before choosing/capturing the graph path.
                    requested_mode = str(index_search_device).strip().lower()
                    if requested_mode not in ("auto", "gpu", "cpu"):
                        requested_mode = "auto"
                    if requested_mode != self._index_search_device:
                        self.set_index_search_device(requested_mode)

                    if (
                        self.use_torch_gpu_index
                        and self.device.type == "cuda"
                        and self._index_search_device != "cpu"
                    ):

                        feats_orig_slice = feats_in[0, skip_offset:]
                        if self._prev_index_delta_raw is None:
                            self._prev_index_delta_raw = torch.empty_like(feats_orig_slice)
                            self._prev_index_delta_raw.copy_(feats_orig_slice[:1].expand_as(feats_orig_slice))
                        if self._prev_index_guide is None:
                            self._prev_index_guide = torch.empty_like(feats_orig_slice)
                            self._prev_index_guide.copy_(feats_orig_slice[:1].expand_as(feats_orig_slice))
                        index_rate_t = self._get_index_scalar_tensor("index_rate", index_rate, feats_in)
                        protect_t = self._get_index_scalar_tensor("protect", protect, feats_in)
                        gate_strength_t = self._get_index_scalar_tensor("index_gate_strength", index_gate_strength, feats_in)
                        index_smooth_t = self._get_index_scalar_tensor("index_smooth", index_smooth, feats_in)
                        top_k_t = self._get_index_scalar_tensor("top_k", index_top_k, feats_in)
                        voiced_boost_t = self._get_index_scalar_tensor(
                            "exp_index_voiced_boost", 1.0 if exp_index_voiced_boost else 0.0, feats_in
                        )
                        pitch_arg = pitch_in if pitch_in is not None else feats_in.new_empty((0,))
                        pitchf_arg = pitchf_in if pitchf_in is not None else feats_in.new_empty((0,))
                        conf_arg = voicing_conf_in if voicing_conf_in is not None else feats_in.new_empty((0,))
                        runner = self._get_index_prep_graph_runner(feats_in)
                        core_args = (
                            feats_in,
                            audio,
                            pitch_arg,
                            pitchf_arg,
                            conf_arg,
                            self._prev_index_delta_raw,
                            self._prev_index_guide,
                            index_rate_t,
                            protect_t,
                            gate_strength_t,
                            index_smooth_t,
                            top_k_t,
                            voiced_boost_t,
                        )
                        core_scalars = (
                            skip_offset,
                            audio_feats_len,
                            int(pitch_hop_frames or 0),
                            bool(self.use_f0),
                            self._index_search_device,
                        )
                        if runner is not None and self._index_search_device != "cpu":
                            (
                                feats_in,
                                pitch_out,
                                pitchf_out,
                                conf_out,
                                delta_unsmoothed,
                                guide_unsmoothed,
                                index_gate,
                            ) = runner.run(core_args, scalar_args=core_scalars)
                        else:
                            (
                                feats_in,
                                pitch_out,
                                pitchf_out,
                                conf_out,
                                delta_unsmoothed,
                                guide_unsmoothed,
                                index_gate,
                            ) = self._index_and_blend_core(*core_args, *core_scalars)
                        self._prev_index_gate = index_gate.detach()
                        self._prev_index_delta_raw = self._copy_index_history(
                            "_prev_index_delta_raw", delta_unsmoothed
                        )
                        self._prev_index_guide = self._copy_index_history(
                            "_prev_index_guide", guide_unsmoothed
                        )
                        if self.use_f0:
                            pitch_in, pitchf_in, voicing_conf_in = pitch_out, pitchf_out, conf_out
                    else:
                        # Preserve the existing FAISS / non-CUDA behavior.
                        feats_orig_slice = feats_in[0, skip_offset:]
                        index_audio, index_gate = self._search_index_with_gate(
                            feats_orig_slice.float(),
                            top_k=index_top_k,
                            gate_strength=index_gate_strength,
                            search_device=index_search_device,
                        )
                        hop_10ms = int(pitch_hop_frames) if (pitch_hop_frames is not None and int(pitch_hop_frames) >= 1) else None
                        hop_20ms = hop_10ms // 2 if (hop_10ms is not None and hop_10ms >= 2) else None
                        self._prev_index_gate = index_gate.detach()
                        delta_raw = (index_audio.to(dtype=feats_in.dtype) - feats_orig_slice) * index_gate.to(dtype=feats_in.dtype)
                        delta_raw_unsmoothed = delta_raw.detach()
                        guide_unsmoothed = feats_orig_slice.detach()
                        delta_raw = self._smooth_index_temporal(
                            delta_raw,
                            index_smooth,
                            prev_seq=getattr(self, "_prev_index_delta_raw", None),
                            hop_20ms=hop_20ms,
                            hop_10ms=hop_10ms,
                            guide_seq=feats_orig_slice,
                            prev_guide_seq=getattr(self, "_prev_index_guide", None),
                        )
                        self._prev_index_delta_raw = self._copy_index_history(
                            "_prev_index_delta_raw", delta_raw_unsmoothed
                        )
                        self._prev_index_guide = self._copy_index_history("_prev_index_guide", guide_unsmoothed)
                        up_start = skip_offset * 2
                        rem = audio_feats_len - up_start
                        fric_scale = self._compute_fricative_index_scale(audio, up_start, audio_feats_len)
                        if self.use_f0:
                            pitch_in = pitch_in[:, -audio_feats_len:]
                            pitchf_in = pitchf_in[:, -audio_feats_len:]
                            voicing_conf_in = voicing_conf_in[:, -audio_feats_len:]
                        feats_in = self._upscale(feats_in)[:, :audio_feats_len, :]
                        if rem > 0:
                            delta_up = self._upscale(delta_raw.unsqueeze(0))[:, :rem, :]
                            scale = torch.ones(
                                (1, rem, 1), device=feats_in.device, dtype=feats_in.dtype
                            )
                            if self.use_f0:
                                conf_slice = voicing_conf_in[:, up_start:audio_feats_len].clamp(0.0, 1.0)
                                protect_eff = max(0.0, min(1.0, float(protect) * 2.0))
                                scale = scale * (
                                    protect_eff + (1.0 - protect_eff) * conf_slice
                                ).to(dtype=feats_in.dtype).unsqueeze(-1)
                            if fric_scale is not None:
                                scale = scale * fric_scale.to(dtype=feats_in.dtype)
                            eff_rate = torch.full(
                                (1, rem, 1), index_rate, device=feats_in.device, dtype=feats_in.dtype
                            )
                            if self.use_f0 and exp_index_voiced_boost:
                                conf_slice = voicing_conf_in[:, up_start:audio_feats_len].clamp(0.0, 1.0)
                                pitchf_slice = pitchf_in[:, up_start:audio_feats_len]
                                voiced_weight = torch.maximum(
                                    ((conf_slice - 0.35) / 0.35).clamp(0.0, 1.0),
                                    (pitchf_slice > 0.0).to(dtype=conf_slice.dtype) * conf_slice.clamp(0.2, 1.0),
                                ).to(dtype=feats_in.dtype).unsqueeze(-1)
                                boosted_rate = min(1.0, index_rate * 1.25)
                                eff_rate = index_rate + voiced_weight * (boosted_rate - index_rate)
                            effective_scale = eff_rate * scale
                            orig_slice = feats_in[:, up_start:audio_feats_len, :]
                            updated = orig_slice + delta_up * effective_scale
                            orig_norm = torch.linalg.vector_norm(orig_slice.float(), dim=-1, keepdim=True)
                            upd_norm = torch.linalg.vector_norm(updated.float(), dim=-1, keepdim=True)
                            norm_ratio = (orig_norm / upd_norm.clamp_min(1e-6)).clamp(0.85, 1.15)
                            has_norm = (orig_norm > 1e-4) & (upd_norm > 1e-4)
                            feats_in[:, up_start:audio_feats_len, :] = torch.where(
                                has_norm, updated * norm_ratio.to(dtype=updated.dtype), updated
                            )
                        if self.use_f0:
                            pitch_in = pitch_in[:, -audio_feats_len:]
                            pitchf_in = pitchf_in[:, -audio_feats_len:]
                else:
                    self.reset_index_state()
                    feats_in = self._upscale(feats_in)[:, :audio_feats_len, :]
                    if self.use_f0:
                        pitch_in = pitch_in[:, -audio_feats_len:]
                        pitchf_in = pitchf_in[:, -audio_feats_len:]

                p_len = self._get_cached_plen(audio_feats_len)
                sid_t = self._get_cached_sid(sid)
                t.record("mid-precess")

                target_sr_ctx = int(output_sr) if (output_sr is not None and int(output_sr) > 0) else int(self.model_sr)
                resample_context = (int(scaled_window) * int(self.model_sr)) != (int(self.model_window) * target_sr_ctx)
                total_feat_frames = int(feats_in.shape[1])
                ctx_lead = min(int(skip_head), 2) if resample_context and return_length > 0 else 0
                ctx_tail = min(max(0, total_feat_frames - (int(skip_head) + int(return_length))), 2) if resample_context and return_length > 0 else 0
                skip_head_infer = int(skip_head) - ctx_lead
                return_length_infer = int(return_length) + ctx_lead + ctx_tail
                if formant_length == return_length or return_length <= 0:
                    formant_length_infer = return_length_infer
                else:
                    formant_length_infer = max(
                        1,
                        int(round(return_length_infer * (float(formant_length) / float(return_length)))),
                    )
                pitchf_infer = (
                    pitchf_in * (formant_length_infer / float(return_length_infer))
                    if (
                        self.use_f0
                        and pitchf_in is not None
                        and formant_length_infer != return_length_infer
                        and return_length_infer > 0
                    )
                    else pitchf_in
                )

                if self.use_f0 and getattr(self.inferencer, "supports_init_phase", False):
                    init_phase_t = self._get_nsf_phase_tensor(self.device)
                    if ctx_lead > 0 and pitchf_infer is not None:
                        lead_f0 = pitchf_infer[0, skip_head_infer:skip_head].float()
                        frame_sec = float(self.model_window) / float(max(1, self.model_sr))
                        lead_phase_delta = lead_f0.sum() * frame_sec
                        init_phase_t = torch.remainder(init_phase_t - lead_phase_delta.reshape(1), 1.0)
                    out = self.inferencer.infer(
                        feats_in,
                        p_len,
                        pitch_in,
                        pitchf_infer,
                        sid_t,
                        skip_head_infer,
                        return_length_infer,
                        formant_length_infer,
                        init_phase=init_phase_t,
                    ).float()
                else:
                    out = self.inferencer.infer(
                        feats_in, p_len, pitch_in, pitchf_infer, sid_t, skip_head_infer, return_length_infer, formant_length_infer
                    ).float()
                if (
                    self.use_f0
                    and pitchf_in is not None
                    and hop_frames_exact is not None
                    and float(hop_frames_exact) > 0.0
                ):
                    flow_head = max(skip_head - 24, 0)
                    dec_head = skip_head - flow_head
                    dec_lead = (
                        min(2, min(dec_head, skip_head))
                        if (formant_length == return_length and dec_head > 0 and skip_head > 0)
                        else 0
                    )
                    start_idx = max(0, skip_head - dec_lead)
                    f0_seg = pitchf_in[0, start_idx:].float()
                    n_seg = int(f0_seg.shape[0])
                    if n_seg > 0:
                        frame_sec = float(self.model_window) / float(max(1, self.model_sr))
                        n_full = min(int(math.floor(float(hop_frames_exact))), n_seg)
                        frac = max(0.0, float(hop_frames_exact) - float(n_full))
                        delta_t = (
                            f0_seg[:n_full].sum() * frame_sec
                            if n_full > 0
                            else torch.zeros((), device=f0_seg.device, dtype=torch.float32)
                        )
                        if frac > 1e-6 and n_full < n_seg:
                            delta_t = delta_t + f0_seg[n_full] * (frac * frame_sec)
                        cur_phase = self._get_nsf_phase_tensor(f0_seg.device)
                        self._nsf_phase = torch.remainder(cur_phase + delta_t.reshape(1), 1.0).detach()
                t.record("infer")

                target_sr = int(output_sr) if (output_sr is not None and int(output_sr) > 0) else int(self.model_sr)
                orig_num = int(scaled_window) * int(self.model_sr)
                new_num = int(self.model_window) * int(target_sr)
                g = math.gcd(orig_num, new_num)
                orig_r, new_r = orig_num // g, new_num // g

                if orig_r != new_r and return_length > 0 and out.numel() > 0:
                    resampler_key = (orig_r, new_r)
                    resampler = self._formant_resamplers.get(resampler_key)
                    if resampler is None:
                        if len(self._formant_resamplers) >= 32:
                            self._formant_resamplers.clear()
                        resampler = ReflectKaiserResampler(
                            orig_freq=orig_r,
                            new_freq=new_r,
                        ).to(self.device)
                        self._formant_resamplers[resampler_key] = resampler
                    if scaled_window != self.model_window:
                        slice_len = min(out.shape[-1], return_length_infer * scaled_window)
                        out = resampler(out[:slice_len])
                    else:
                        out = resampler(out)
                    target_len = max(1, int(round(return_length * (self.model_window / float(self.model_sr)) * target_sr)))
                    if ctx_lead > 0:
                        lead_samples = int(round(ctx_lead * (self.model_window / float(self.model_sr)) * target_sr))
                        if out.shape[-1] >= target_len + lead_samples:
                            out = out[lead_samples:]
                    if out.shape[-1] > target_len:
                        out = out[:target_len]
                    elif out.shape[-1] < target_len:
                        out = F.pad(out, (0, target_len - out.shape[-1]))
                return out

            infer_stream = getattr(self, "_infer_stream", None)
            if infer_stream is not None:
                cur_stream = torch.cuda.current_stream(self.device)
                infer_stream.wait_stream(cur_stream)
                with torch.cuda.stream(infer_stream):
                    out_audio = _run_infer_stage(feats, pitch, pitchf, voicing_conf)
                cur_stream.wait_stream(infer_stream)
            else:
                out_audio = _run_infer_stage(feats, pitch, pitchf, voicing_conf)

        return out_audio
