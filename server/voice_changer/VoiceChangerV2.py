import logging
import math
from typing import Any, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F

from const import VoiceChangerType
from data.ModelSlot import ModelSlots
from Exceptions import VoiceChangerIsNotSelectedException
from voice_changer.common.AudioDSP import AdaptiveNoiseGate, StatefulAutoGainControl, StatefulPeakLimiter, soft_knee_limit_np
from voice_changer.common.deviceManager.DeviceManager import DeviceManager
from voice_changer.IORecorder import IORecorder
from voice_changer.utils.RealtimeGC import RealtimeGCScheduler
from voice_changer.utils.Timer import Timer2
from voice_changer.utils.VoiceChangerModel import AudioInOutFloat, VoiceChangerModel
from voice_changer.VoiceChangerSettings import VoiceChangerSettings

logger = logging.getLogger(__name__)


class VoiceChangerV2:
    def __init__(self, settings: VoiceChangerSettings):
        self.settings = settings

        self.block_frame = self._compute_block_frame()
        self.crossfade_frame = int(self.settings.crossFadeOverlapSize * self.settings.outputSampleRate)
        self.extra_frame = int(self.settings.extraConvertSize * self.settings.inputSampleRate)
        self.sola_search_frame = max(1, int(round(0.016 * self.settings.outputSampleRate)))

        self.vcmodel: VoiceChangerModel | None = None
        self.device_manager = DeviceManager.get_instance()
        self.sola_buffer: torch.Tensor | None = None
        self._zero_offset: torch.Tensor | None = None
        self._was_voiced: bool = False
        self._last_sola_offset: int = 0
        self._agc = StatefulAutoGainControl()
        self._peak_limiter = StatefulPeakLimiter(threshold=0.85, ceiling=0.98)

        self.io_recorder = IORecorder(
            self.settings.inputSampleRate,
            self.settings.outputSampleRate,
        )
        if self.settings.recordIO:
            self.io_recorder.open(self.settings.inputSampleRate, self.settings.outputSampleRate)
        self._generate_strength()

        # Optional background audio mixer & shared audio effects manager
        self.audio_mixer = None
        self.audio_effects_manager = None
        self._suppress_warmup: int = 0
        self._pt_gate = AdaptiveNoiseGate()
        self._pt_was_gated_open: bool = False
        self._pt_resampler = None
        self._vc_dirty: bool = False
        self._gc_scheduler = RealtimeGCScheduler()

    def __del__(self):
        scheduler = getattr(self, "_gc_scheduler", None)
        if scheduler is not None:
            try:
                scheduler.restore()
            except Exception:
                pass

    def begin_batch_update(self) -> None:
        self._suppress_warmup += 1

    def end_batch_update(self) -> None:
        self._suppress_warmup = max(0, self._suppress_warmup - 1)

    def _compute_block_frame(self) -> int:
        return max(
            128,
            int(round((self.settings.serverReadChunkSize * 128 / 48000.0) * self.settings.inputSampleRate)),
        )

    def _compute_out_block_size(self, in_block_size: int) -> int:
        in_sr = int(self.settings.inputSampleRate)
        out_sr = int(self.settings.outputSampleRate)
        if in_sr == out_sr or in_sr <= 0:
            return int(in_block_size)
        return max(1, int(round(in_block_size * out_sr / float(in_sr))))

    def set_audio_mixer(self, mixer):
        self.audio_mixer = mixer

    def set_audio_effects_manager(self, manager):
        self.audio_effects_manager = manager
        if self.vcmodel is not None and hasattr(self.vcmodel, "set_audio_effects_manager"):
            self.vcmodel.set_audio_effects_manager(manager)

    def _warmup_post_sola(self, audio: torch.Tensor) -> None:
        """Warm up SOLA conv1d kernels, coherence lerp, post-RMS, and post-formant filter without touching CPU effects/mixer."""
        if audio is None or audio.numel() == 0:
            return
        pre_sola_len = int(audio.shape[0])
        needed_conv = self.crossfade_frame + self.sola_search_frame
        coherence = None
        if self.sola_buffer is not None and self.sola_ones is not None and needed_conv > 0:
            if audio.shape[0] < needed_conv:
                conv_in_1d = F.pad(audio, (0, needed_conv - audio.shape[0]))
            else:
                conv_in_1d = audio[:needed_conv]
            conv_input = conv_in_1d[None, None, :]
            cor_nom = F.conv1d(conv_input, self.sola_buffer[None, None, :])
            cor_den = torch.sqrt(F.conv1d(conv_input ** 2, self.sola_ones) + 1e-8)
            scores = cor_nom[0, 0] / cor_den[0, 0]
            sola_sum_sq = torch.dot(self.sola_buffer, self.sola_buffer)
            sola_l2 = torch.sqrt(sola_sum_sq + 1e-8)
            norm_scores = scores / sola_l2
            offsets_f = self._sola_offsets[: norm_scores.shape[0]]
            dist_frac = offsets_f / float(max(1, self.sola_search_frame))
            best_offset = torch.argmax(norm_scores - 0.08 * (dist_frac * dist_frac))
            corr_peak = torch.clamp(norm_scores[best_offset], 0.0, 1.0)
            coherence = torch.clamp((corr_peak - 0.25) / 0.50, 0.0, 1.0)

        out_block_frame = self._compute_out_block_size(self.block_frame)
        needed_out = out_block_frame + self.crossfade_frame
        if audio.shape[0] < needed_out:
            audio_pad = F.pad(audio, (0, needed_out - audio.shape[0]))
        else:
            audio_pad = audio
        if coherence is not None and self.sola_buffer is not None and self.crossfade_frame > 0:
            win_in = torch.lerp(self.fade_in_power_window, self.fade_in_window, coherence)
            win_out = torch.lerp(self.fade_out_power_window, self.fade_out_window, coherence)
            _ = audio_pad[: self.crossfade_frame] * win_in + self.sola_buffer * win_out
        mixed = audio_pad[: out_block_frame]
        voicing_gate = self._extract_voicing_gate(0, out_block_frame, pre_sola_len)
        if self.vcmodel is not None and getattr(type(self.vcmodel), "apply_post_sola_rms", None) is not None:
            mixed = self.vcmodel.apply_post_sola_rms(
                mixed, 0, out_block_frame, pre_sola_len, voicing_conf=voicing_gate
            )
        if self.vcmodel is not None and hasattr(self.vcmodel, "formant_filter") and self.vcmodel.formant_filter is not None:
            _ = self.vcmodel.formant_filter.apply_post(mixed, voicing_conf=voicing_gate)

    def warmup(self, step: int = 5, total: int = 5) -> None:
        if self._suppress_warmup > 0 or self.vcmodel is None:
            return
        if getattr(type(self.vcmodel), "warmup", None) is None:
            return
        if not getattr(self.vcmodel, "_init_succeeded", True):
            return
        try:
            self.vcmodel.warmup(
                block_frame=self.block_frame,
                on_audio_out=self._warmup_post_sola,
                step=step,
                total=total,
            )
        finally:
            self._was_voiced = False
            self._last_sola_offset = 0
            self._vc_dirty = False
            self._agc.reset()
            self._peak_limiter.reset()
            if self.sola_buffer is not None:
                self.sola_buffer.zero_()

    def initialize(self, vcmodel: VoiceChangerModel):
        if self.vcmodel is not None and self.vcmodel is not vcmodel:
            old = self.vcmodel
            self.vcmodel = None
            close = getattr(old, "close", None)
            if callable(close):
                close()
            del old
            self._gc_scheduler.collect_maintenance(generation=2, clear_cuda_cache=True)
        self.vcmodel = vcmodel
        if self.audio_effects_manager is not None and hasattr(self.vcmodel, "set_audio_effects_manager"):
            self.vcmodel.set_audio_effects_manager(self.audio_effects_manager)
        self.vcmodel.realloc(self.block_frame, self.extra_frame, self.crossfade_frame, self.sola_search_frame)
        self.vcmodel.initialize()
        self._was_voiced = False
        self._last_sola_offset = 0
        self._vc_dirty = False
        self._agc.reset()
        self._peak_limiter.reset()
        if self.sola_buffer is not None:
            self.sola_buffer.zero_()
        self.warmup(step=5, total=5)
        self._gc_scheduler.collect_maintenance(generation=2, clear_cuda_cache=True)

    def set_slot_info(self, slot_info: ModelSlots):
        dispose = getattr(self.vcmodel, "dispose_pipeline", None)
        if callable(dispose) and dispose():
            self._gc_scheduler.collect_maintenance(generation=2, clear_cuda_cache=True)
        self.vcmodel.set_slot_info(slot_info)
        if self.audio_effects_manager is not None and hasattr(self.vcmodel, "set_audio_effects_manager"):
            self.vcmodel.set_audio_effects_manager(self.audio_effects_manager)
        self.vcmodel.realloc(self.block_frame, self.extra_frame, self.crossfade_frame, self.sola_search_frame)
        self.vcmodel.initialize()
        self._was_voiced = False
        self._last_sola_offset = 0
        self._vc_dirty = False
        self._agc.reset()
        self._peak_limiter.reset()
        if self.sola_buffer is not None:
            self.sola_buffer.zero_()
        self.warmup(step=5, total=5)
        self._gc_scheduler.collect_maintenance(generation=2, clear_cuda_cache=True)

    def get_type(self) -> VoiceChangerType:
        if self.vcmodel is None:
            return "None"
        return self.vcmodel.voiceChangerType

    def set_input_sample_rate(self):
        if self.settings.recordIO:
            self.io_recorder.open(self.settings.inputSampleRate, self.settings.outputSampleRate)

        self.block_frame = self._compute_block_frame()
        self.extra_frame = int(self.settings.extraConvertSize * self.settings.inputSampleRate)
        self.crossfade_frame = int(self.settings.crossFadeOverlapSize * self.settings.outputSampleRate)
        self.sola_search_frame = max(1, int(round(0.016 * self.settings.outputSampleRate)))
        self._generate_strength()
        self._agc.reset()
        self._peak_limiter.reset()
        self._pt_gate.reset()
        self._pt_was_gated_open = False
        self._pt_resampler = None

        if self.vcmodel is not None:
            self.vcmodel.set_sampling_rate(self.settings.inputSampleRate, self.settings.outputSampleRate)
            self.vcmodel.realloc(self.block_frame, self.extra_frame, self.crossfade_frame, self.sola_search_frame)

    def set_output_sample_rate(self):
        if self.settings.recordIO:
            self.io_recorder.open(self.settings.inputSampleRate, self.settings.outputSampleRate)

        self.crossfade_frame = int(self.settings.crossFadeOverlapSize * self.settings.outputSampleRate)
        self.sola_search_frame = max(1, int(round(0.016 * self.settings.outputSampleRate)))
        self._generate_strength()
        self._agc.reset()
        self._peak_limiter.reset()
        self._pt_gate.reset()
        self._pt_was_gated_open = False
        self._pt_resampler = None
        if self.vcmodel is not None:
            self.vcmodel.set_sampling_rate(self.settings.inputSampleRate, self.settings.outputSampleRate)
            self.vcmodel.realloc(self.block_frame, self.extra_frame, self.crossfade_frame, self.sola_search_frame)

    def get_info(self):
        if self.vcmodel is not None:
            return self.vcmodel.get_info()
        return {}

    def update_settings(self, key: str, val: Any, old_val: Any):
        if key == "serverReadChunkSize":
            self.block_frame = self._compute_block_frame()
        elif key == 'gpu':
            self._generate_strength()
        elif key == "inputSampleRate":
            self.set_input_sample_rate()
        elif key == "outputSampleRate":
            self.set_output_sample_rate()
        elif key == 'extraConvertSize':
            self.extra_frame = int(val * self.settings.inputSampleRate)
        elif key == 'crossFadeOverlapSize':
            self.crossfade_frame = int(val * self.settings.outputSampleRate)
            self._generate_strength()
        elif key == 'recordIO':
            enable = int(val)
            if enable == 1:
                self.io_recorder.open(self.settings.inputSampleRate, self.settings.outputSampleRate)
            else:
                self.io_recorder.close()
        elif key == 'passThrough':
            self._pt_gate.reset()
            self._pt_was_gated_open = False
            self._agc.reset()
            self._peak_limiter.reset()

            if self._pt_resampler is not None:
                self._pt_resampler.reset()
        elif key == 'agcEnabled':
            self._agc.reset()
            self._peak_limiter.reset()

        if self.vcmodel is not None:
            if key in {'gpu', 'serverReadChunkSize', 'extraConvertSize', 'crossFadeOverlapSize', 'silenceFront', 'forceFp32', 'inferencePrecision', 'lookaheadSize'}:
                self.vcmodel.realloc(self.block_frame, self.extra_frame, self.crossfade_frame, self.sola_search_frame)
                self._was_voiced = False
                self._last_sola_offset = 0
                self._vc_dirty = False
                self._agc.reset()
                self._peak_limiter.reset()
                if self.sola_buffer is not None:
                    self.sola_buffer.zero_()

            self.vcmodel.update_settings(key, val, old_val)

            if key in {'gpu', 'forceFp32', 'inferencePrecision', 'disableJit', 'useTensorRT', 'useONNX', 'useCudaGraph'}:
                self.warmup(step=5, total=5)
            elif key == 'f0Detector':
                self.warmup(step=2, total=2)
            elif key in {'serverReadChunkSize', 'extraConvertSize', 'crossFadeOverlapSize', 'silenceFront', 'inputSampleRate', 'outputSampleRate', 'formantShift', 'lookaheadSize'}:
                self.warmup(step=1, total=1)

    def collect_gc(self, *, clear_cuda_cache: bool = True) -> int:
        return self._gc_scheduler.collect_maintenance(generation=2, clear_cuda_cache=clear_cuda_cache)

    def on_stream_stop(self) -> int:
        return self._gc_scheduler.on_stream_stop(clear_cuda_cache=True)

    def _generate_strength(self):
        linspace = torch.linspace(
            0.0,
            1.0,
            steps=self.crossfade_frame,
            device=self.device_manager.device,
            dtype=torch.float32,
        )
        # Equal-gain Hann crossfade (sin^2 + cos^2 == 1) prevents +3 dB bumps on phase-aligned SOLA signals;
        # Equal-power crossfade (sin / cos) prevents -3 dB dips on uncorrelated unvoiced/fricative signals.
        self.fade_in_window: torch.Tensor = torch.sin(0.5 * np.pi * linspace) ** 2
        self.fade_out_window: torch.Tensor = torch.cos(0.5 * np.pi * linspace) ** 2
        self.fade_in_power_window: torch.Tensor = torch.sin(0.5 * np.pi * linspace)
        self.fade_out_power_window: torch.Tensor = torch.cos(0.5 * np.pi * linspace)
        self._fade_u_sq = self.fade_in_window.square()
        self._fade_v_sq = self.fade_out_window.square()
        self._fade_two_uv = 2.0 * self.fade_in_window * self.fade_out_window

        short_len = min(
            self.crossfade_frame,
            max(1, int(round(0.015 * self.settings.outputSampleRate))),
        )
        self.short_crossfade_frame: int = short_len
        if short_len > 1:
            short_lin = torch.linspace(
                0.0,
                1.0,
                steps=short_len,
                device=self.device_manager.device,
                dtype=torch.float32,
            )
            self.short_fade_in_power_window: torch.Tensor = torch.sin(0.5 * np.pi * short_lin)
            self.short_fade_out_power_window: torch.Tensor = torch.cos(0.5 * np.pi * short_lin)
        else:
            self.short_fade_in_power_window = torch.ones(
                short_len,
                device=self.device_manager.device,
                dtype=torch.float32,
            )
            self.short_fade_out_power_window = torch.zeros(
                short_len,
                device=self.device_manager.device,
                dtype=torch.float32,
            )

        cold_len = min(
            self.crossfade_frame,
            max(1, int(round(0.0015 * self.settings.outputSampleRate))),
        )
        if cold_len > 1:
            cold_lin = torch.linspace(
                0.0,
                1.0,
                steps=cold_len,
                device=self.device_manager.device,
                dtype=torch.float32,
            )
            self.cold_fade_in_window: torch.Tensor = torch.sin(0.5 * np.pi * cold_lin) ** 2
        else:
            self.cold_fade_in_window = torch.ones(
                cold_len,
                device=self.device_manager.device,
                dtype=torch.float32,
            )

        self.sola_buffer = torch.zeros(self.crossfade_frame, device=self.device_manager.device, dtype=torch.float32)
        self.sola_ones = torch.ones(1, 1, self.crossfade_frame, device=self.device_manager.device, dtype=torch.float32)
        self._sola_offsets = torch.arange(
            self.sola_search_frame + 1, device=self.device_manager.device, dtype=torch.float32
        )
        self._zero_offset = torch.tensor(0, device=self.device_manager.device, dtype=torch.int64)
        self._was_voiced = False
        self._last_sola_offset = 0
        logger.info(f'Allocated SOLA buffer size: {self.crossfade_frame}')

    def get_processing_sampling_rate(self) -> int:
        if self.vcmodel is None:
            return 0
        return self.vcmodel.get_processing_sampling_rate()

    def _flush_silence_sola_np(self, block_size: int) -> np.ndarray:
        """Fade out residual SOLA overlap buffer smoothly on voiced->silence transition."""
        mixed_np = np.zeros(block_size, dtype=np.float32)
        if self._was_voiced and self.sola_buffer is not None:
            fade_len = min(block_size, self.crossfade_frame)
            block_t = torch.zeros(block_size, device=self.sola_buffer.device, dtype=torch.float32)
            if fade_len > 0:
                tail_t = self.sola_buffer[:fade_len] * self.fade_out_window[:fade_len]
                if self.vcmodel is not None:
                    last_g = getattr(self.vcmodel, "_rms_gain_ema_t", None)
                    if isinstance(last_g, torch.Tensor) and last_g.numel() == 1:
                        tail_t = tail_t * last_g.to(device=tail_t.device, dtype=tail_t.dtype)
                block_t[:fade_len] = tail_t
            ff = getattr(self.vcmodel, "formant_filter", None)
            if ff is not None and callable(getattr(ff, "apply_post", None)):
                filtered = ff.apply_post(block_t)
                if isinstance(filtered, torch.Tensor) and filtered.shape == block_t.shape:
                    block_t = filtered
                if callable(getattr(ff, "reset", None)):
                    ff.reset()
            mixed_np = block_t.detach().to(dtype=torch.float32).cpu().numpy()
            self.sola_buffer.zero_()
            self._was_voiced = False
            self._last_sola_offset = 0
        return mixed_np

    def _apply_agc_np(self, mixed_np: np.ndarray) -> np.ndarray:
        """Apply optional stateful RMS-tracking AGC to voice signal."""
        if getattr(self.settings, "agcEnabled", False):
            return self._agc.process(mixed_np, sample_rate=self.settings.outputSampleRate)
        return mixed_np

    def _apply_limiter_np(self, mixed_np: np.ndarray) -> np.ndarray:
        """Apply stateful peak limiter and soft-knee safety ceiling."""
        mixed_np = self._peak_limiter.process(mixed_np, sample_rate=self.settings.outputSampleRate)
        return soft_knee_limit_np(mixed_np, threshold=0.985, ceiling=0.999)

    def _apply_post_cpu_chain(self, mixed_np: np.ndarray, block_size: int) -> np.ndarray:
        """Run non-overlapping output effects, voice AGC, background mixing, and peak limiting on CPU."""
        if self.audio_effects_manager is not None:
            mixed_np = self.audio_effects_manager.process_output_chain_np(
                mixed_np, sample_rate=self.settings.outputSampleRate
            )

        # Level only the voice stream before mixing background audio so BGM never pumps
        mixed_np = self._apply_agc_np(mixed_np)

        if self.audio_mixer is not None:
            try:
                bg_np = self.audio_mixer.render_numpy(block_size, self.settings.outputSampleRate)
                if bg_np is not None:
                    mixed_np = mixed_np + bg_np
            except Exception:
                pass

        return self._apply_limiter_np(mixed_np)

    def _extract_voicing_gate(
        self, sola_offset: int, out_block_size: int, pre_sola_len: int
    ) -> Optional[torch.Tensor]:
        vc_ret = getattr(self.vcmodel, "_last_voicing_conf", None)
        if (
            vc_ret is None
            or not isinstance(vc_ret, torch.Tensor)
            or vc_ret.numel() == 0
            or pre_sola_len <= 0
            or out_block_size <= 0
        ):
            return None
        n_frames = int(vc_ret.shape[0])
        samples_per_frame = pre_sola_len / float(n_frames)
        if samples_per_frame <= 0.0:
            return None
        i0 = max(0, min(n_frames - 1, int(math.floor(sola_offset / samples_per_frame))))
        i1 = max(i0 + 1, min(n_frames, int(math.ceil((sola_offset + out_block_size) / samples_per_frame))))
        return vc_ret[i0:i1]

    def _apply_passthrough_gate_np(self, audio_in: np.ndarray) -> tuple[np.ndarray, float]:
        if audio_in.size == 0:
            return np.empty(0, dtype=np.float32), 0.0

        gate_active, vol = self._pt_gate.evaluate(
            audio_in,
            sample_rate=self.settings.inputSampleRate,
            silent_threshold_db=self.settings.silentThreshold,
            vad_enabled=bool(getattr(self.settings, "vadEnabled", False)),
            vad_threshold=float(getattr(self.settings, "vadThreshold", 0.45)),
        )

        if gate_active:
            out = np.array(audio_in, dtype=np.float32, copy=True)
            if not self._pt_was_gated_open:
                fade_len = min(64, int(out.shape[0]))
                if fade_len > 1:
                    lin = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
                    out[:fade_len] *= np.square(np.sin(0.5 * np.pi * lin)).astype(np.float32)
                elif fade_len == 1:
                    out[0] = 0.0
                self._pt_was_gated_open = True
            return out, vol

        out = np.zeros(audio_in.shape[0], dtype=np.float32)
        if self._pt_was_gated_open:
            fade_len = min(128, int(audio_in.shape[0]))
            if fade_len > 1:
                lin = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
                out[:fade_len] = audio_in[:fade_len] * np.square(np.cos(0.5 * np.pi * lin)).astype(np.float32)
            self._pt_was_gated_open = False
        return out, vol

    def process_passthrough(self, audio_in: AudioInOutFloat) -> tuple[AudioInOutFloat, float]:
        audio_np = np.asarray(audio_in, dtype=np.float32).reshape(-1)
        block_size = int(audio_np.shape[0])
        if block_size == 0:
            return np.empty(0, dtype=np.float32), 0.0

        use_effects = bool(getattr(self.settings, "passThroughEffects", False))
        if use_effects and self.audio_effects_manager is not None:
            audio_np = self.audio_effects_manager.process_input_chain_np(
                audio_np, sample_rate=self.settings.inputSampleRate
            )

        gated_np, vol = self._apply_passthrough_gate_np(audio_np)

        in_sr = int(self.settings.inputSampleRate)
        out_sr = int(self.settings.outputSampleRate)
        if in_sr != out_sr and gated_np.size > 0:
            if (
                self._pt_resampler is None
                or self._pt_resampler.orig_freq != in_sr
                or self._pt_resampler.new_freq != out_sr
            ):
                from voice_changer.common.ServerAEC import NumpyCausalPolyphaseResampler

                self._pt_resampler = NumpyCausalPolyphaseResampler(in_sr, out_sr)
            gated_np = self._pt_resampler.process(gated_np)

        out_block_size = int(gated_np.shape[0])
        if self._was_voiced and out_block_size > 0:
            fade_len = min(out_block_size, self.crossfade_frame)
            sola_tail = self._flush_silence_sola_np(out_block_size)
            if fade_len > 0:
                fade_in_np = self.fade_in_window[:fade_len].detach().cpu().numpy()
                gated_np[:fade_len] *= fade_in_np
            gated_np = gated_np + sola_tail
        elif self._was_voiced:
            if self.sola_buffer is not None:
                self.sola_buffer.zero_()
            self._was_voiced = False
            self._last_sola_offset = 0

        if self._vc_dirty:
            if self.vcmodel is not None and hasattr(self.vcmodel, "reset_state"):
                self.vcmodel.reset_state()
            self._vc_dirty = False

        if use_effects:
            mixed_np = self._apply_post_cpu_chain(gated_np, out_block_size)
        else:
            mixed_np = self._apply_agc_np(gated_np)
            mixed_np = self._apply_limiter_np(mixed_np)
        self._gc_scheduler.on_idle_frame()
        return mixed_np, vol

    def process_audio(self, audio_in: AudioInOutFloat) -> tuple[AudioInOutFloat, float]:
        try:
            return self._process_audio_impl(audio_in)
        except Exception:
            self._gc_scheduler.on_stream_stop(clear_cuda_cache=False)
            raise

    def _process_audio_impl(self, audio_in: AudioInOutFloat) -> tuple[AudioInOutFloat, float]:
        self._vc_dirty = True
        block_size = int(audio_in.shape[0])

        if block_size > 0 and block_size != self.block_frame and self.vcmodel is not None:
            self.block_frame = block_size
            self.vcmodel.realloc(self.block_frame, self.extra_frame, self.crossfade_frame, self.sola_search_frame)
            self._was_voiced = False
            self._agc.reset()
            self._peak_limiter.reset()
            if self.sola_buffer is not None:
                self.sola_buffer.zero_()

        # Input effects on continuous non-overlapping incoming block
        if self.audio_effects_manager is not None:
            audio_in = self.audio_effects_manager.process_input_chain_np(
                audio_in, sample_rate=self.settings.inputSampleRate
            )

        self._gc_scheduler.begin_voiced()
        supports_post_rms = getattr(type(self.vcmodel), "apply_post_sola_rms", None) is not None
        if supports_post_rms:
            audio, vol = self.vcmodel.inference(audio_in, defer_rms_envelope=True)
        else:
            audio, vol = self.vcmodel.inference(audio_in)
        out_block_size = self._compute_out_block_size(block_size)

        if audio is None:
            mixed_np = self._flush_silence_sola_np(out_block_size)
            mixed_np = self._apply_post_cpu_chain(mixed_np, out_block_size)
            self._gc_scheduler.end_voiced()
            self._gc_scheduler.on_idle_frame()
            return mixed_np, vol

        # Single-sync SOLA alignment
        tail_ratio_t = None
        if getattr(type(self.vcmodel), "_compute_tail_voiced_ratio_tensor", None) is not None:
            tail_ratio_t = self.vcmodel._compute_tail_voiced_ratio_tensor()

        coherence = None
        coherence_val = 1.0
        if not self._was_voiced:
            is_cold_start = True
            sola_offset = 0
        else:
            conv_min_len = self.crossfade_frame + self.sola_search_frame
            if audio.shape[0] < conv_min_len:
                audio = F.pad(audio, (0, conv_min_len - int(audio.shape[0])))
            sola_sum_sq = torch.dot(self.sola_buffer, self.sola_buffer)
            sola_energy = sola_sum_sq / float(self.crossfade_frame)
            conv_input = audio[None, None, : self.crossfade_frame + self.sola_search_frame]
            cor_nom = F.conv1d(conv_input, self.sola_buffer[None, None, :])
            cor_den = torch.sqrt(F.conv1d(conv_input ** 2, self.sola_ones) + 1e-8)
            scores = cor_nom[0, 0] / cor_den[0, 0]
            sola_l2 = torch.sqrt(sola_sum_sq + 1e-8)
            norm_scores = scores / sola_l2
            offsets_f = self._sola_offsets[: norm_scores.shape[0]]
            dist_frac = (offsets_f - float(self._last_sola_offset)) / float(max(1, self.sola_search_frame))
            guided_scores = norm_scores - 0.08 * (dist_frac * dist_frac)
            best_offset = torch.argmax(guided_scores)
            corr_peak = torch.clamp(norm_scores[best_offset], 0.0, 1.0)
            coherence = torch.clamp((corr_peak - 0.25) / 0.50, 0.0, 1.0)
            sync_items = [
                (sola_energy < 1e-6).to(torch.float32),
                best_offset.to(torch.float32),
                coherence.to(torch.float32),
            ]
            if tail_ratio_t is not None:
                sync_items.append(tail_ratio_t.to(device=self.sola_buffer.device, dtype=torch.float32))
            sync_vals = torch.stack(sync_items).tolist()
            is_cold_start = bool(int(round(sync_vals[0])))
            sola_offset = 0 if is_cold_start else int(round(sync_vals[1]))
            coherence_val = float(sync_vals[2])
            if not is_cold_start and coherence_val < 0.15:
                sola_offset = min(max(0, int(self._last_sola_offset)), self.sola_search_frame)
            if tail_ratio_t is not None and len(sync_vals) > 3:
                self.vcmodel._last_tail_voiced_ratio = float(sync_vals[3])

        self._last_sola_offset = sola_offset
        pre_sola_len = int(audio.shape[0])
        audio = audio[sola_offset:]
        needed = out_block_size + self.crossfade_frame
        if audio.shape[0] < needed:
            audio = F.pad(audio, (0, needed - audio.shape[0]))

        if is_cold_start:
            cold_len = min(
                int(self.cold_fade_in_window.shape[0]),
                audio.shape[0],
                self.crossfade_frame,
            )
            if cold_len > 0:
                cold_w = self.cold_fade_in_window[:cold_len]
                audio[:cold_len] = (
                    audio[:cold_len] * cold_w
                    + self.sola_buffer[:cold_len] * (1.0 - cold_w)
                )
        elif coherence is not None and coherence_val < 0.15 and self.short_crossfade_frame < self.crossfade_frame:
            sf = self.short_crossfade_frame
            audio[:sf].mul_(self.short_fade_in_power_window).addcmul_(
                self.sola_buffer[:sf], self.short_fade_out_power_window
            )
        else:
            if coherence is not None:
                corr_peak = torch.clamp(corr_peak, 0.0, 1.0)
                denom = torch.rsqrt(torch.clamp(
                    self._fade_u_sq + self._fade_v_sq + corr_peak * self._fade_two_uv,
                    min=1e-6,
                ))
                win_in = self.fade_in_window * denom
                win_out = self.fade_out_window * denom
            else:
                win_in = self.fade_in_window
                win_out = self.fade_out_window
            audio[: self.crossfade_frame].mul_(win_in).addcmul_(self.sola_buffer, win_out)

        self.sola_buffer[:] = audio[out_block_size : out_block_size + self.crossfade_frame]
        self._was_voiced = True

        mixed = audio[: out_block_size]

        voicing_gate = self._extract_voicing_gate(sola_offset, out_block_size, pre_sola_len)
        if supports_post_rms:
            mixed = self.vcmodel.apply_post_sola_rms(
                mixed, sola_offset, out_block_size, pre_sola_len, voicing_conf=voicing_gate
            )

        # Post-filter (minimum-phase formant filter) on SOLA-stitched continuous stream
        if hasattr(self.vcmodel, "formant_filter") and self.vcmodel.formant_filter is not None:
            mixed = self.vcmodel.formant_filter.apply_post(mixed, voicing_conf=voicing_gate)

        # Single GPU->CPU transfer for the entire pipeline
        mixed_np = mixed.detach().cpu().numpy().astype(np.float32, copy=False)
        mixed_np = self._apply_post_cpu_chain(mixed_np, out_block_size)
        self._gc_scheduler.end_voiced()
        return mixed_np, vol

    def skip_audio(self, audio_in: AudioInOutFloat) -> tuple[AudioInOutFloat, float]:
        """Advance audio context without running heavy neural inference when packets arrive stale."""
        self._vc_dirty = True
        block_size = audio_in.shape[0]
        if self.audio_effects_manager is not None:
            audio_in = self.audio_effects_manager.process_input_chain_np(
                audio_in, sample_rate=self.settings.inputSampleRate
            )
        if hasattr(self.vcmodel, "feed_context"):
            try:
                self.vcmodel.feed_context(audio_in, preserve_speech_state=True)
            except TypeError:
                self.vcmodel.feed_context(audio_in)

        out_block_size = self._compute_out_block_size(block_size)
        mixed_np = self._flush_silence_sola_np(out_block_size)
        mixed_np = self._apply_post_cpu_chain(mixed_np, out_block_size)
        vol = float(np.sqrt(np.mean(np.square(audio_in, dtype=np.float32)))) if audio_in.size > 0 else 0.0
        return mixed_np, vol

    @torch.no_grad()
    def on_request(self, audio_in: AudioInOutFloat) -> tuple[AudioInOutFloat, float, list[Union[int, float]]]:
        if self.vcmodel is None:
            raise VoiceChangerIsNotSelectedException("Voice Changer is not selected.")

        with Timer2("main-process", True) as t:
            result, vol = self.process_audio(audio_in)

        mainprocess_time = t.secs

        if self.settings.recordIO:
            self.io_recorder.write_input((np.clip(audio_in, -1.0, 1.0) * 32767).astype(np.int16).tobytes())
            self.io_recorder.write_output((np.clip(result, -1.0, 1.0) * 32767).astype(np.int16).tobytes())

        return result, vol, [0, mainprocess_time, 0]

    @torch.no_grad()
    def on_passthrough_request(self, audio_in: AudioInOutFloat) -> tuple[AudioInOutFloat, float, list[Union[int, float]]]:
        with Timer2("main-process", True) as t:
            result, vol = self.process_passthrough(audio_in)

        mainprocess_time = t.secs

        if self.settings.recordIO:
            self.io_recorder.write_input((np.clip(audio_in, -1.0, 1.0) * 32767).astype(np.int16).tobytes())
            self.io_recorder.write_output((np.clip(result, -1.0, 1.0) * 32767).astype(np.int16).tobytes())

        return result, vol, [0, mainprocess_time, 0]

    @torch.no_grad()
    def on_skip_request(self, audio_in: AudioInOutFloat) -> tuple[AudioInOutFloat, float, list[Union[int, float]]]:
        if self.vcmodel is None:
            raise VoiceChangerIsNotSelectedException("Voice Changer is not selected.")
        result, vol = self.skip_audio(audio_in)
        return result, vol, [0.0, 0.0, 0.0]

    @torch.no_grad()
    def export2onnx(self):
        return self.vcmodel.export2onnx()

    def get_current_model_settings(self) -> dict:
        return self.vcmodel.get_model_current()
