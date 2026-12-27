"""
VoiceChangerV2向け
"""
import json
import gc
import logging
import math
import os
from time import perf_counter
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torchaudio import transforms as tat

from const import EnumInferenceTypes, HUBERT_SAMPLE_RATE, WINDOW_SIZE
from data.ModelSlot import RVCModelSlot, saveSlotInfo
from Exceptions import PipelineNotInitializedException
from settings import get_settings
from voice_changer.common.AudioDSP import (
    AdaptiveNoiseGate,
    CausalPolyphaseResampler,
    MinimumPhaseFormantFilter,
    ReflectKaiserResampler,
    StatefulHighPassFilter,
    StatefulTorchHighPassFilter,
    _select_uniform_active_audio,
    _to_mono_float32,
    apply_speech_rms_envelope,
)
from voice_changer.common.TorchUtils import StaticCUDAGraphRunner, circular_write
from voice_changer.common.deviceManager.DeviceManager import DeviceManager
from voice_changer.embedder.EmbedderManager import EmbedderManager
from voice_changer.pitch_extractor.PitchExtractorManager import PitchExtractorManager
from voice_changer.RVC.pipeline.Pipeline import Pipeline
from voice_changer.RVC.pipeline.PipelineGenerator import createPipeline
from voice_changer.utils.VoiceChangerModel import AudioInOutFloat, VoiceChangerModel
from voice_changer.VoiceChangerSettings import VoiceChangerSettings

logger = logging.getLogger(__name__)


class BypassResampler(torch.nn.Module):
    def forward(self, x):
        return x


class RVCr2(VoiceChangerModel):
    def __init__(self, slotInfo: RVCModelSlot, settings: VoiceChangerSettings):
        self.voiceChangerType = "RVC"

        self.device_manager = DeviceManager.get_instance()
        EmbedderManager.initialize()
        PitchExtractorManager.initialize()
        self.settings = settings
        self.params = get_settings()

        self.pipeline: Pipeline | None = None
        self._audio_effects_manager = None

        self.convert_buffer: torch.Tensor | None = None
        self.pitch_buffer: torch.Tensor | None = None
        self.pitchf_buffer: torch.Tensor | None = None
        self.voicing_conf_buffer: torch.Tensor | None = None
        self._audio_scratch: torch.Tensor | None = None
        self._convert_scratch: torch.Tensor | None = None
        self._pitch_scratch: torch.Tensor | None = None
        self._pitchf_scratch: torch.Tensor | None = None
        self._voicing_conf_scratch: torch.Tensor | None = None
        self._last_voicing_conf: Optional[torch.Tensor] = None
        self._last_voicing_audio_len: int = 0

        self.return_length = 0
        self.skip_head = 0
        self.tail_frames = 0
        self.silence_front = 0
        self.slotInfo = slotInfo

        self.resampler_in: CausalPolyphaseResampler | None = None
        self.resampler_out: torch.nn.Module | None = None
        self.formant_filter = MinimumPhaseFormantFilter().to(self.device_manager.device)
        self._input_hpf = StatefulHighPassFilter(cutoff_hz=65.0)
        self._torch_input_hpf = StatefulTorchHighPassFilter(cutoff_hz=65.0)

        self.input_sample_rate = self.settings.inputSampleRate
        self.output_sample_rate = self.settings.outputSampleRate

        # Convert dB to RMS
        self.inputSensitivity = 10 ** (self.settings.silentThreshold / 20)

        self.dtype = self.device_manager.get_torch_dtype()
        self.is_half = self.dtype != torch.float32
        self._progress_callback: Optional[Callable[[int, int, str], None]] = None
        self._progress_complete_callback: Optional[Callable[[], None]] = None

        self._pitch_sample_acc: int = 0
        self._rms_gain_ema_t: torch.Tensor | None = None
        self._last_rms_ref_16k: Optional[torch.Tensor] = None
        self._last_tail_voiced_ratio: Optional[float] = None
        self._noise_gate = AdaptiveNoiseGate()
        self._last_block_frame: int = 0
        self._last_pitch_hop_frames: int = 4
        self._init_succeeded: bool = False
        self._pitch_dist_cache_key = None
        self._pitch_dist_cfg: Optional[dict] = None

    @property
    def _gate_open(self) -> bool:
        return self._noise_gate.is_open

    @_gate_open.setter
    def _gate_open(self, value: bool) -> None:
        self._noise_gate.is_open = bool(value)

    @property
    def _gate_hangover_chunks(self) -> int:
        return self._noise_gate.hangover_chunks

    @_gate_hangover_chunks.setter
    def _gate_hangover_chunks(self, value: int) -> None:
        self._noise_gate.hangover_chunks = int(value)

    def set_audio_effects_manager(self, manager) -> None:
        self._audio_effects_manager = manager
        if self.pipeline is not None:
            self.pipeline.audio_effects_manager = manager

    def set_progress_callback(self, callback: Optional[Callable[[int, int, str], None]]):
        """Register a callback to receive model loading progress updates."""
        self._progress_callback = callback

    def set_progress_complete_callback(self, callback: Optional[Callable[[], None]]):
        self._progress_complete_callback = callback

    def _emit_progress(
        self,
        step: int,
        total: int,
        label: str,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> None:
        cb = progress_callback if progress_callback is not None else self._progress_callback
        if cb is not None:
            try:
                cb(step, total, label)
            except Exception:
                pass

    def initialize(self, force_reload: bool = False, progress_callback: Optional[Callable[[int, int, str], None]] = None):
        logger.info("Initializing...")
        self._init_succeeded = False

        if self.settings.useONNX and not self.slotInfo.modelFileOnnx:
            self.export2onnx()

        _cb = progress_callback if progress_callback is not None else self._progress_callback

        try:
            disposed = self.dispose_pipeline()
            if disposed:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            self.pipeline = createPipeline(
                self.slotInfo,
                self.settings.f0Detector,
                self.settings.useONNX,
                force_reload,
                progress_callback=_cb,
                audio_effects_manager=self._audio_effects_manager,
                index_search_device=str(getattr(self.settings, "indexSearchDevice", "auto")),
            )
            if self.pipeline is not None:
                self.pipeline.settings = self.settings
                if self._audio_effects_manager is None:
                    self._audio_effects_manager = self.pipeline.audio_effects_manager

            if self.pipeline is not None and hasattr(self.settings, 'audioEffects'):
                self.pipeline.configure_audio_effects(self.settings.to_dict())
                logger.info("Initial audio effects configuration loaded")
        except Exception as e:  # NOQA
            logger.error("Failed to create pipeline.")
            logger.exception(e)
            return

        # 処理は16Kで実施(Pitch, embed, (infer))
        self.resampler_in = CausalPolyphaseResampler(
            orig_freq=self.input_sample_rate,
            new_freq=HUBERT_SAMPLE_RATE,
        ).to(self.device_manager.device)

        if self.slotInfo.samplingRate == self.output_sample_rate:
            self.resampler_out = BypassResampler().to(self.device_manager.device)
        else:
            self.resampler_out = ReflectKaiserResampler(
                orig_freq=self.slotInfo.samplingRate,
                new_freq=self.output_sample_rate,
            ).to(self.device_manager.device)

        self.formant_filter = MinimumPhaseFormantFilter().to(self.device_manager.device)
        self._sync_formant_filter()

        try:
            model_vocoder = getattr(self.slotInfo, "vocoder", "embedded")
            logger.info(f"Model initialization auto-detected model vocoder → '{model_vocoder}'")
        except Exception as _e:
            logger.warning(f"Could not check model vocoder: {_e}")

        self._init_succeeded = True
        logger.info("Initialized.")

    def dispose_pipeline(self) -> bool:
        runner = getattr(self, "_rms_graph_runner", None)
        old_pipeline = getattr(self, "pipeline", None)
        disposed = runner is not None or old_pipeline is not None
        if runner is not None:
            try:
                runner.reset()
            finally:
                self._rms_graph_runner = None
        self.pipeline = None
        if old_pipeline is not None:
            close = getattr(old_pipeline, "close", None)
            if callable(close):
                close()
            del old_pipeline
        return disposed

    def close(self) -> None:
        self.dispose_pipeline()
        self.resampler_in = None
        self.resampler_out = None
        self.audio_buffer = None
        self.convert_buffer = None
        self.pitch_buffer = None
        self.pitchf_buffer = None
        self.voicing_conf_buffer = None
        self._audio_scratch = None
        self._convert_scratch = None
        self._pitch_scratch = None
        self._pitchf_scratch = None
        self._voicing_conf_scratch = None
        self._last_voicing_conf = None
        self._rms_gain_ema_t = None
        self._last_rms_ref_16k = None
        self.formant_filter = None

    def set_sampling_rate(self, input_sample_rate: int, output_sample_rate: int):
        if self.input_sample_rate != input_sample_rate:
            self.input_sample_rate = input_sample_rate
            self.resampler_in = CausalPolyphaseResampler(
                orig_freq=self.input_sample_rate,
                new_freq=HUBERT_SAMPLE_RATE,
            ).to(self.device_manager.device)
        if self.output_sample_rate != output_sample_rate:
            self.output_sample_rate = output_sample_rate
            if self.slotInfo.samplingRate == self.output_sample_rate:
                self.resampler_out = BypassResampler().to(self.device_manager.device)
            else:
                self.resampler_out = ReflectKaiserResampler(
                    orig_freq=self.slotInfo.samplingRate,
                    new_freq=self.output_sample_rate,
                ).to(self.device_manager.device)
            self.formant_filter.reset()

    def change_pitch_extractor(self):
        self._emit_progress(1, 2, "Loading pitch extractor...")
        pitchExtractor = PitchExtractorManager.getPitchExtractor(
            self.settings.f0Detector, False
        )
        self.pipeline.setPitchExtractor(pitchExtractor)

    def update_settings(self, key: str, val, old_val):
        if key in {"gpu", "forceFp32", "inferencePrecision", "disableJit", "useTensorRT"}:
            self.dtype = self.device_manager.get_torch_dtype()
            self.is_half = self.dtype != torch.float32
            self.initialize(True)
        elif key == 'useONNX':
            self.initialize()
        elif key == 'useCudaGraph' and self.pipeline is not None:
            self.reset_rms_graph()
            if hasattr(self.pipeline, 'reset_post_graph'):
                self.pipeline.reset_post_graph()
            if hasattr(self.pipeline.embedder, 'sync_cuda_graph'):
                self.pipeline.embedder.sync_cuda_graph()
            if hasattr(self.pipeline.inferencer, "reset_cuda_graph"):
                self.pipeline.inferencer.reset_cuda_graph()
            rm = getattr(self.pipeline.pitchExtractor, "rmvpe", None)
            if rm is not None and hasattr(rm, "reset_cuda_graph"):
                rm.reset_cuda_graph()
        elif key == "f0Detector" and self.pipeline is not None:
            self.change_pitch_extractor()
        elif key == "indexSearchDevice" and self.pipeline is not None and hasattr(self.pipeline, "set_index_search_device"):
            self.pipeline.set_index_search_device(str(val))
        elif key == 'silentThreshold':
            self.inputSensitivity = 10 ** (self.settings.silentThreshold / 20)

    def set_slot_info(self, slotInfo: RVCModelSlot):
        self.slotInfo = slotInfo

    def get_info(self):
        data = {}
        if self.pipeline is not None:
            pipelineInfo = self.pipeline.getPipelineInfo()
            data["pipelineInfo"] = pipelineInfo
        else:
            data["pipelineInfo"] = "None"
        return data

    def get_processing_sampling_rate(self):
        return self.slotInfo.samplingRate

    def realloc(self, block_frame: int, extra_frame: int, crossfade_frame: int, sola_search_frame: int):
        self.dtype = self.device_manager.get_torch_dtype()
        self.is_half = self.dtype != torch.float32
        self._last_block_frame = int(block_frame)

        out_sr = max(1, int(self.output_sample_rate or self.input_sample_rate))
        block_frame_16k = int(block_frame / self.input_sample_rate * HUBERT_SAMPLE_RATE)
        crossfade_frame_16k = int(crossfade_frame / out_sr * HUBERT_SAMPLE_RATE)
        extra_frame_16k = int(extra_frame / self.input_sample_rate * HUBERT_SAMPLE_RATE)

        lookahead_sec = max(0.0, min(0.04, float(getattr(self.settings, "lookaheadSize", 0.0))))
        tail_frames = int(round(lookahead_sec * (HUBERT_SAMPLE_RATE / float(WINDOW_SIZE))))

        out_block_sec = block_frame / float(max(1, self.input_sample_rate))
        out_extra_sec = (crossfade_frame + sola_search_frame) / float(out_sr)
        return_size_16k = int(math.ceil((out_block_sec + out_extra_sec) * HUBERT_SAMPLE_RATE))
        return_frames = (return_size_16k + WINDOW_SIZE - 1) // WINDOW_SIZE
        extra_frames = extra_frame_16k // WINDOW_SIZE
        total_frames = return_frames + extra_frames + tail_frames
        # Align total frames to even count (WINDOW_SIZE * 2 = 320 @16kHz = HuBERT stride)
        # by absorbing 1 padding frame into left context (skip_head) so SOLA right-alignment stays exact.
        if total_frames % 2 != 0:
            total_frames += 1
            extra_frames += 1

        self.convert_feature_size_16k = total_frames
        convert_size_16k = total_frames * WINDOW_SIZE

        self.skip_head = extra_frames
        self.return_length = return_frames
        self.tail_frames = tail_frames
        self.silence_front = max(0, (self.skip_head - 12) * WINDOW_SIZE) if self.settings.silenceFront else 0

        audio_buffer_size = block_frame_16k + crossfade_frame_16k
        dev = self.device_manager.device
        self.audio_buffer = torch.zeros(audio_buffer_size, dtype=torch.float32, device=dev)
        self.convert_buffer = torch.zeros(convert_size_16k, dtype=torch.float32, device=dev)
        self.rms_ref_buffer = torch.zeros_like(self.convert_buffer)
        self.pitch_buffer = torch.zeros(self.convert_feature_size_16k + 1, dtype=torch.int64, device=dev)
        self.pitchf_buffer = torch.zeros(self.convert_feature_size_16k + 1, dtype=self.dtype, device=dev)
        self.voicing_conf_buffer = torch.zeros(self.convert_feature_size_16k + 1, dtype=torch.float32, device=dev)

        self._audio_scratch = torch.empty_like(self.audio_buffer)
        self._convert_scratch = torch.empty_like(self.convert_buffer)
        self._rms_ref_scratch = torch.empty_like(self.rms_ref_buffer)
        self._pitch_scratch = torch.empty_like(self.pitch_buffer)
        self._pitchf_scratch = torch.empty_like(self.pitchf_buffer)
        self._voicing_conf_scratch = torch.empty_like(self.voicing_conf_buffer)

        self._pitch_sample_acc = 0
        self._rms_gain_ema_t = None
        self._last_rms_ref_16k = None
        self._last_tail_voiced_ratio = None
        self._last_voicing_conf = None
        self._last_voicing_audio_len = 0
        self._noise_gate.reset()
        self._input_hpf.reset()
        self._torch_input_hpf.reset()
        if self.resampler_in is not None and hasattr(self.resampler_in, "reset"):
            self.resampler_in.reset()
        self.formant_filter.reset()
        if self.pipeline is not None:
            if hasattr(self.pipeline, "reset_online_pitch_state"):
                self.pipeline.reset_online_pitch_state()
            if hasattr(self.pipeline, "reset_phase_state"):
                self.pipeline.reset_phase_state()

        logger.info(f'Allocated audio buffer size: {audio_buffer_size}')
        logger.info(f'Allocated convert buffer size: {convert_size_16k} (tail_frames={tail_frames})')
        logger.info(f'Allocated pitchf buffer size: {self.convert_feature_size_16k + 1}')

    def reset_state(self) -> None:
        """Reset streaming buffers and filter/F0 state without reallocating memory."""
        for attr in ("audio_buffer", "convert_buffer", "rms_ref_buffer", "pitch_buffer", "pitchf_buffer", "voicing_conf_buffer"):
            buf = getattr(self, attr, None)
            if buf is not None:
                buf.zero_()
        self._pitch_sample_acc = 0
        self._rms_gain_ema_t = None
        self._last_rms_ref_16k = None
        self._last_tail_voiced_ratio = None
        self._last_voicing_conf = None
        self._last_voicing_audio_len = 0
        self._noise_gate.reset()
        self._input_hpf.reset()
        self._torch_input_hpf.reset()
        if self.resampler_in is not None and hasattr(self.resampler_in, "reset"):
            self.resampler_in.reset()
        if self.formant_filter is not None:
            self.formant_filter.reset()
        self._last_tail_voiced_ratio = None
        if self.pipeline is not None:
            self.pipeline.last_f0_smoothed = None
            if hasattr(self.pipeline, "reset_online_pitch_state"):
                self.pipeline.reset_online_pitch_state()
            if hasattr(self.pipeline, "reset_phase_state"):
                self.pipeline.reset_phase_state()
            if hasattr(self.pipeline.pitchExtractor, "reset"):
                self.pipeline.pitchExtractor.reset()

    def _sync_formant_filter(self) -> None:
        active = bool(getattr(self.settings, "formantProfileActive", False))
        self.formant_filter.update_config(
            active=active,
            target_env=getattr(self.settings, "formantProfileTargetEnvelope", "[]"),
            target_sr=getattr(self.settings, "formantProfileTargetSr", 0),
            input_env=getattr(self.settings, "formantProfileInputEnvelope", "[]"),
            input_sr=getattr(self.settings, "formantProfileInputSr", 0),
            strength=getattr(self.settings, "formantProfileStrength", 0.35),
            pre_sr=HUBERT_SAMPLE_RATE,
            post_sr=self.output_sample_rate,
            device=self.device_manager.device,
        )

        stats_str = str(getattr(self.settings, "formantProfilePitchStats", "{}") or "{}")
        pitch_scale = float(getattr(self.settings, "formantProfilePitchScale", 1.0))
        pitch_offset = float(getattr(self.settings, "formantProfilePitchOffset", 0.0))
        pitch_mode = str(getattr(self.settings, "formantProfilePitchMode", "speech") or "speech")
        pitch_mode = "singing" if pitch_mode.strip().lower() == "singing" else "speech"
        pitch_key = (active, stats_str, pitch_scale, pitch_offset, pitch_mode)
        if pitch_key != self._pitch_dist_cache_key:
            prev_cfg = self._pitch_dist_cfg
            self._pitch_dist_cache_key = pitch_key
            if not active:
                self._pitch_dist_cfg = None
            else:
                try:
                    parsed = json.loads(stats_str) if isinstance(stats_str, str) else stats_str
                    if (
                        isinstance(parsed, dict)
                        and float(parsed.get("src_mean", 0.0)) > 0.0
                        and float(parsed.get("tgt_mean", 0.0)) > 0.0
                    ):
                        self._pitch_dist_cfg = {
                            "src_mean": float(parsed["src_mean"]),
                            "src_std": float(parsed.get("src_std", 0.0)),
                            "tgt_mean": float(parsed["tgt_mean"]),
                            "tgt_std": float(parsed.get("tgt_std", 0.0)),
                            "tgt_p10": float(parsed.get("tgt_p10", 0.0)),
                            "tgt_p90": float(parsed.get("tgt_p90", 0.0)),
                            "pitch_scale": pitch_scale,
                            "pitch_offset": pitch_offset,
                            "pitch_mode": pitch_mode,
                        }
                    else:
                        self._pitch_dist_cfg = None
                except Exception:
                    self._pitch_dist_cfg = None

            prev_pair = (
                (round(float(prev_cfg["src_mean"]), 4), round(float(prev_cfg["tgt_mean"]), 4))
                if isinstance(prev_cfg, dict)
                else None
            )
            new_pair = (
                (round(float(self._pitch_dist_cfg["src_mean"]), 4), round(float(self._pitch_dist_cfg["tgt_mean"]), 4))
                if isinstance(self._pitch_dist_cfg, dict)
                else None
            )
            if prev_pair != new_pair and self.pipeline is not None and hasattr(self.pipeline, "reset_online_pitch_state"):
                self.pipeline.reset_online_pitch_state()

    def _shift_pitch_buffers_zero(self, pitch_hop_frames: int) -> None:
        if self.pitch_buffer is None or self.pitchf_buffer is None:
            return
        hop = min(max(0, pitch_hop_frames), self.pitchf_buffer.shape[0])
        if hop > 0:
            keep = self.pitchf_buffer.shape[0] - hop
            if keep > 0:
                if self._pitch_scratch is not None:
                    self._pitch_scratch[:keep].copy_(self.pitch_buffer[hop:])
                    self.pitch_buffer[:keep].copy_(self._pitch_scratch[:keep])
                else:
                    self.pitch_buffer[:keep] = self.pitch_buffer[hop:].detach().clone()
                if self._pitchf_scratch is not None:
                    self._pitchf_scratch[:keep].copy_(self.pitchf_buffer[hop:])
                    self.pitchf_buffer[:keep].copy_(self._pitchf_scratch[:keep])
                else:
                    self.pitchf_buffer[:keep] = self.pitchf_buffer[hop:].detach().clone()
                if self.voicing_conf_buffer is not None:
                    if self._voicing_conf_scratch is not None:
                        self._voicing_conf_scratch[:keep].copy_(self.voicing_conf_buffer[hop:])
                        self.voicing_conf_buffer[:keep].copy_(self._voicing_conf_scratch[:keep])
                    else:
                        self.voicing_conf_buffer[:keep] = self.voicing_conf_buffer[hop:].detach().clone()
            self.pitch_buffer[-hop:].zero_()
            self.pitchf_buffer[-hop:].zero_()
            if self.voicing_conf_buffer is not None:
                self.voicing_conf_buffer[-hop:].zero_()
        self._last_tail_voiced_ratio = None
        if self.pipeline is not None:
            self.pipeline.last_f0_smoothed = None
            if hasattr(self.pipeline, "reset_online_pitch_state"):
                self.pipeline.reset_online_pitch_state()
            if hasattr(self.pipeline, "reset_phase_state"):
                self.pipeline.reset_phase_state()
            if hasattr(self.pipeline.pitchExtractor, "reset"):
                self.pipeline.pitchExtractor.reset()

    def _shift_pitch_buffers_hold(self, pitch_hop_frames: int) -> None:
        if self.pitch_buffer is None or self.pitchf_buffer is None:
            return
        hop = min(max(0, pitch_hop_frames), self.pitchf_buffer.shape[0])
        if hop > 0:
            keep = self.pitchf_buffer.shape[0] - hop
            if keep > 0:
                if self._pitch_scratch is not None:
                    self._pitch_scratch[:keep].copy_(self.pitch_buffer[hop:])
                    self.pitch_buffer[:keep].copy_(self._pitch_scratch[:keep])
                else:
                    self.pitch_buffer[:keep] = self.pitch_buffer[hop:].detach().clone()
                if self._pitchf_scratch is not None:
                    self._pitchf_scratch[:keep].copy_(self.pitchf_buffer[hop:])
                    self.pitchf_buffer[:keep].copy_(self._pitchf_scratch[:keep])
                else:
                    self.pitchf_buffer[:keep] = self.pitchf_buffer[hop:].detach().clone()
                if self.voicing_conf_buffer is not None:
                    if self._voicing_conf_scratch is not None:
                        self._voicing_conf_scratch[:keep].copy_(self.voicing_conf_buffer[hop:])
                        self.voicing_conf_buffer[:keep].copy_(self._voicing_conf_scratch[:keep])
                    else:
                        self.voicing_conf_buffer[:keep] = self.voicing_conf_buffer[hop:].detach().clone()

                last_pitch = self.pitch_buffer[keep - 1 : keep]
                last_pitchf = self.pitchf_buffer[keep - 1 : keep]
                self.pitch_buffer[-hop:].copy_(last_pitch.expand(hop))
                self.pitchf_buffer[-hop:].copy_(last_pitchf.expand(hop))
                if self.voicing_conf_buffer is not None:
                    last_conf = self.voicing_conf_buffer[keep - 1 : keep]
                    self.voicing_conf_buffer[-hop:].copy_(last_conf.expand(hop) * 0.5)

                if self.pipeline is not None and getattr(self.slotInfo, "f0", True):
                    model_sr = int(getattr(self.pipeline, "model_sr", 0) or getattr(self.slotInfo, "samplingRate", 32000) or 32000)
                    model_win = int(getattr(self.pipeline, "model_window", 0) or max(1, model_sr // 100))
                    frame_sec = float(model_win) / float(max(1, model_sr))
                    delta_t = last_pitchf.float().reshape(1) * (float(hop) * frame_sec)
                    if hasattr(self.pipeline, "_get_nsf_phase_tensor"):
                        cur_phase = self.pipeline._get_nsf_phase_tensor(last_pitchf.device)
                        self.pipeline._nsf_phase = torch.remainder(cur_phase + delta_t.to(device=cur_phase.device), 1.0).detach()
            else:
                self.pitch_buffer[-hop:].zero_()
                self.pitchf_buffer[-hop:].zero_()
                if self.voicing_conf_buffer is not None:
                    self.voicing_conf_buffer[-hop:].zero_()
        self._last_tail_voiced_ratio = None

    def _prepare_16k_input(self, audio_in: AudioInOutFloat) -> tuple[torch.Tensor, int]:
        if isinstance(audio_in, torch.Tensor) and audio_in.is_cuda:
            audio_in_t = self._torch_input_hpf.process(audio_in.detach(), self.input_sample_rate)
        else:
            if isinstance(audio_in, torch.Tensor):
                audio_np = audio_in.detach().cpu().numpy()
            else:
                audio_np = np.asarray(audio_in, dtype=np.float32)
            audio_hp = self._input_hpf.process(audio_np, self.input_sample_rate)
            audio_in_t = torch.as_tensor(audio_hp, dtype=torch.float32, device=self.device_manager.device)
        audio_in_16k = self.resampler_in(audio_in_t)
        self._sync_formant_filter()

        self._pitch_sample_acc += int(audio_in_16k.shape[0])
        pitch_hop_frames = self._pitch_sample_acc // WINDOW_SIZE
        self._pitch_sample_acc %= WINDOW_SIZE

        return audio_in_16k, pitch_hop_frames

    def feed_context(
        self, audio_in: AudioInOutFloat, preserve_speech_state: bool = False, context_scale: float = 1.0
    ) -> None:
        """Advance resampler/conversion context buffers when a chunk's inference is skipped."""
        if self.pipeline is None or self.resampler_in is None:
            return
        audio_in_16k, pitch_hop_frames = self._prepare_16k_input(audio_in)
        ref_buf = getattr(self, "rms_ref_buffer", None)
        if ref_buf is not None:
            circular_write(audio_in_16k, ref_buf, scratch=getattr(self, "_rms_ref_scratch", None))
        context_16k = audio_in_16k * float(context_scale)
        circular_write(context_16k, self.audio_buffer, scratch=self._audio_scratch)
        circular_write(context_16k, self.convert_buffer, scratch=self._convert_scratch)
        if preserve_speech_state:
            self._shift_pitch_buffers_hold(pitch_hop_frames)
        else:
            self._shift_pitch_buffers_zero(pitch_hop_frames)

    @torch.no_grad()
    def convert_offline(
        self,
        audio_in: AudioInOutFloat,
        sample_rate: int,
        max_duration_sec: float = 30.0,
        pitch_dist_cfg: Optional[dict] = None,
        formant_shift_override: Optional[float] = None,
    ) -> tuple[np.ndarray, int]:
        """
        Convert an offline dry vocal sample through the active RVC pipeline using
        streaming-aligned chunk shapes (preserving TensorRT/ONNX/JIT shape caches
        and leaving live streaming buffers untouched).
        """
        if self.pipeline is None:
            raise PipelineNotInitializedException()

        sr_in = max(1, int(sample_rate))
        if isinstance(audio_in, torch.Tensor):
            audio_np = audio_in.detach().cpu().numpy()
        else:
            audio_np = np.asarray(audio_in, dtype=np.float32)
        audio_np = _to_mono_float32(audio_np)

        out_sr = int(self.output_sample_rate or self.slotInfo.samplingRate or 48000)
        if audio_np.size == 0:
            return np.empty(0, dtype=np.float32), out_sr

        audio_np = _select_uniform_active_audio(audio_np, sr_in, max_duration_sec)
        dev = self.device_manager.device

        audio_t = torch.as_tensor(audio_np, dtype=torch.float32, device=dev)
        if sr_in != HUBERT_SAMPLE_RATE:
            resampler_temp = tat.Resample(
                orig_freq=sr_in,
                new_freq=HUBERT_SAMPLE_RATE,
                lowpass_filter_width=32,
                rolloff=0.95,
                resampling_method="sinc_interp_kaiser",
                beta=10.0,
                dtype=torch.float32,
            ).to(dev)
            audio_16k = resampler_temp(audio_t)
        else:
            audio_16k = audio_t

        n_16k = int(audio_16k.shape[0])
        if n_16k == 0:
            return np.empty(0, dtype=np.float32), out_sr

        if (
            self.convert_buffer is not None
            and getattr(self, "convert_feature_size_16k", 0) > 0
            and self.return_length > 0
        ):
            feats_len = int(self.convert_feature_size_16k)
            skip_head = int(self.skip_head)
            return_length = int(self.return_length)
            silence_front = int(self.silence_front)
        else:
            feats_len = 100
            skip_head = 20
            return_length = 80
            silence_front = 0

        overlap_frames = min(4, max(0, return_length // 4))
        step_frames = max(1, return_length - overlap_frames)
        step_16k = step_frames * WINDOW_SIZE
        left_pad_16k = skip_head * WINDOW_SIZE
        win_16k = feats_len * WINDOW_SIZE

        padded_16k = F.pad(audio_16k, (left_pad_16k, win_16k))
        n_chunks = (n_16k + step_16k - 1) // step_16k

        out_per_frame = out_sr * (WINDOW_SIZE / float(HUBERT_SAMPLE_RATE))
        expected_chunk_len = max(1, int(round(return_length * out_per_frame)))
        step_out = max(1, int(round(step_frames * out_per_frame)))
        overlap_out = max(0, expected_chunk_len - step_out)
        target_out_len = max(1, int(round(n_16k * (out_sr / float(HUBERT_SAMPLE_RATE)))))

        out_buf_len = max(target_out_len, (n_chunks - 1) * step_out + expected_chunk_len)
        out_buf = torch.zeros(out_buf_len, dtype=torch.float32, device=dev)

        if overlap_out > 0:
            lin = torch.linspace(0.0, 1.0, steps=overlap_out, device=dev, dtype=torch.float32)
            fade_in = torch.sin(0.5 * np.pi * lin) ** 2
            fade_out = torch.cos(0.5 * np.pi * lin) ** 2
        else:
            fade_in = None
            fade_out = None

        tmp_pitch = torch.zeros(feats_len + 1, dtype=torch.int64, device=dev)
        tmp_pitchf = torch.zeros(feats_len + 1, dtype=self.dtype, device=dev)
        tmp_voicing_conf = torch.zeros(feats_len + 1, dtype=torch.float32, device=dev)
        offline_tail_frames = (
            int(getattr(self, "tail_frames", 0) or 0)
            if (self.convert_buffer is not None and getattr(self, "convert_feature_size_16k", 0) > 0)
            else 0
        )
        formant_shift = (
            float(formant_shift_override)
            if formant_shift_override is not None
            else float(getattr(self.settings, "formantShift", 0.0))
        )

        saved_last_f0 = self.pipeline.last_f0_smoothed
        self.pipeline.last_f0_smoothed = None
        saved_nsf_phase = getattr(self.pipeline, "_nsf_phase", 0.0)
        if isinstance(saved_nsf_phase, torch.Tensor):
            saved_nsf_phase = saved_nsf_phase.detach().clone()
        if hasattr(self.pipeline, "reset_phase_state"):
            self.pipeline.reset_phase_state()
        saved_pe_cent = getattr(self.pipeline.pitchExtractor, "_last_voiced_cent", None)
        if hasattr(self.pipeline.pitchExtractor, "reset"):
            self.pipeline.pitchExtractor.reset()
        try:
            for k in range(n_chunks):
                pos_16k = k * step_16k
                chunk_16k = padded_16k[pos_16k : pos_16k + win_16k]
                tmp_pitch.zero_()
                tmp_pitchf.zero_()
                tmp_voicing_conf.zero_()

                is_native_pipeline = isinstance(self.pipeline, Pipeline)
                exec_kwargs = {"formant_shift": formant_shift}
                if pitch_dist_cfg is not None:
                    exec_kwargs["pitch_dist_cfg"] = pitch_dist_cfg
                if offline_tail_frames > 0 or is_native_pipeline:
                    exec_kwargs["voicing_conf"] = tmp_voicing_conf
                    exec_kwargs["tail_frames"] = offline_tail_frames
                if is_native_pipeline:
                    exec_kwargs["output_sr"] = out_sr
                    exec_kwargs["index_top_k"] = int(getattr(self.settings, "indexTopK", 5))
                    exec_kwargs["index_gate_strength"] = float(getattr(self.settings, "indexGateStrength", 1.0))
                    exec_kwargs["index_smooth"] = float(getattr(self.settings, "indexSmooth", 0.35))
                    exec_kwargs["index_search_device"] = str(getattr(self.settings, "indexSearchDevice", "auto"))
                    exec_kwargs["exp_feat_align_enabled"] = self.settings.expFeatAlignEnabled
                    exec_kwargs["exp_feat_align_strength"] = self.settings.expFeatAlignStrength
                    exec_kwargs["exp_f0_var_match_enabled"] = self.settings.expF0VarMatchEnabled
                    exec_kwargs["exp_f0_var_match_damping"] = self.settings.expF0VarMatchDamping
                    exec_kwargs["exp_index_voiced_boost"] = self.settings.expIndexVoicedBoost
                    exec_kwargs["exp_pre_vtln_enabled"] = self.settings.expPreVtlnEnabled
                    exec_kwargs["exp_pre_vtln_warp"] = self.settings.expPreVtlnWarp

                audio_model = self.pipeline.exec(
                    self.settings.dstId,
                    chunk_16k,
                    tmp_pitch,
                    tmp_pitchf,
                    self.settings.tran,
                    self.settings.indexRatio,
                    feats_len,
                    silence_front,
                    self.slotInfo.embOutputLayer,
                    self.slotInfo.useFinalProj,
                    skip_head,
                    return_length,
                    self.settings.protect,
                    **exec_kwargs,
                )

                if not is_native_pipeline and self.resampler_out is not None:
                    chunk_out = self.resampler_out(audio_model.float())
                else:
                    chunk_out = audio_model.float()

                chunk_out = chunk_out.reshape(-1)
                if chunk_out.shape[0] > expected_chunk_len:
                    chunk_out = chunk_out[:expected_chunk_len]
                elif chunk_out.shape[0] < expected_chunk_len:
                    chunk_out = F.pad(chunk_out, (0, expected_chunk_len - chunk_out.shape[0]))

                out_pos = k * step_out
                has_next = k + 1 < n_chunks

                if k == 0 or overlap_out <= 0:
                    if has_next and overlap_out > 0 and fade_out is not None:
                        out_buf[out_pos : out_pos + step_out] = chunk_out[:step_out]
                        out_buf[out_pos + step_out : out_pos + expected_chunk_len] = (
                            chunk_out[step_out:] * fade_out
                        )
                    else:
                        out_buf[out_pos : out_pos + expected_chunk_len] = chunk_out
                else:
                    if fade_in is not None:
                        out_buf[out_pos : out_pos + overlap_out] += (
                            chunk_out[:overlap_out] * fade_in
                        )
                    if has_next and overlap_out > 0 and fade_out is not None:
                        if step_out > overlap_out:
                            out_buf[out_pos + overlap_out : out_pos + step_out] = chunk_out[
                                overlap_out:step_out
                            ]
                        out_buf[out_pos + step_out : out_pos + expected_chunk_len] = (
                            chunk_out[step_out:] * fade_out
                        )
                    else:
                        out_buf[out_pos + overlap_out : out_pos + expected_chunk_len] = (
                            chunk_out[overlap_out:]
                        )
        finally:
            self.pipeline.last_f0_smoothed = saved_last_f0
            if hasattr(self.pipeline, "_nsf_phase"):
                self.pipeline._nsf_phase = saved_nsf_phase
            if saved_pe_cent is not None:
                self.pipeline.pitchExtractor._last_voiced_cent = saved_pe_cent

        out_np = out_buf[:target_out_len].detach().cpu().numpy().astype(np.float32, copy=False)
        return out_np, out_sr

    def convert(self, audio_in: AudioInOutFloat, sample_rate: int) -> torch.Tensor:
        out_np, _ = self.convert_offline(audio_in, sample_rate)
        return torch.as_tensor(out_np, dtype=torch.float32, device=self.device_manager.device)

    def _compute_tail_voiced_ratio_tensor(self) -> Optional[torch.Tensor]:
        if self.pipeline is None or not getattr(self.pipeline, "use_f0", False):
            return None
        if not hasattr(self, "pitchf_buffer") or self.pitchf_buffer is None or self.pitchf_buffer.numel() == 0:
            return None
        hop = min(max(2, int(self._last_pitch_hop_frames)), int(self.pitchf_buffer.shape[0]))
        tail = self.pitchf_buffer[-hop:]
        return (tail > 0.0).float().mean()

    def _has_sustained_f0(self) -> bool:
        if self.pipeline is None or not getattr(self.pipeline, "use_f0", False):
            return False
        if self._last_tail_voiced_ratio is not None:
            return self._last_tail_voiced_ratio >= 0.25
        ratio_t = self._compute_tail_voiced_ratio_tensor()
        if ratio_t is None:
            return False
        return float(ratio_t.item()) >= 0.25

    def apply_post_sola_rms(
        self,
        mixed: torch.Tensor,
        sola_offset: int,
        out_block_size: int,
        pre_sola_len: int,
        voicing_conf: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        rms_mix_rate = float(getattr(self.settings, "rmsMixRate", 0.0))
        if rms_mix_rate <= 1e-4:
            return mixed
        ref = self._last_rms_ref_16k
        if (
            ref is None
            or not isinstance(ref, torch.Tensor)
            or ref.numel() == 0
            or pre_sola_len <= 0
            or out_block_size <= 0
        ):
            return mixed
        n_ref = int(ref.shape[0])
        scale = n_ref / float(pre_sola_len)
        s0 = max(0, min(n_ref - 1, int(round(sola_offset * scale))))
        s1 = max(s0 + 1, min(n_ref, int(round((sola_offset + out_block_size) * scale))))
        ref_slice = ref[s0:s1]
        rms_model_sr = int(self.output_sample_rate or self.slotInfo.samplingRate or 40000)
        runner = self._get_rms_graph_runner(mixed)
        prev_gain = self._rms_gain_ema_t
        if runner is not None and prev_gain is not None and prev_gain.device == mixed.device:
            # Static-shape CUDA Graph: collapses ~180 tiny elementwise launches into one replay.
            has_vc = voicing_conf is not None and voicing_conf.numel() > 0
            tensors = (ref_slice, mixed, prev_gain)
            if has_vc:
                tensors = tensors + (voicing_conf,)
            scaled, self._rms_gain_ema_t = runner.run(tensors, (int(rms_model_sr), float(rms_mix_rate), has_vc))
            return scaled
        scaled, self._rms_gain_ema_t = apply_speech_rms_envelope(
            ref_slice,
            mixed,
            model_sr=rms_model_sr,
            rms_mix_rate=rms_mix_rate,
            prev_gain=self._rms_gain_ema_t,
            hop_samples=None,
            voicing_conf=voicing_conf,
        )
        return scaled

    def _get_rms_graph_runner(self, like: torch.Tensor):
        if like.device.type != "cuda" or not DeviceManager.get_instance().use_cuda_graph():
            return None
        runner = getattr(self, "_rms_graph_runner", None)
        if runner is None:
            runner = StaticCUDAGraphRunner(self._rms_graph_fn, warmup_steps=3, name="PostRMS", max_graphs=6)
            self._rms_graph_runner = runner
        return runner

    def _rms_graph_fn(self, *args):
        # args = (ref_slice, mixed, prev_gain[, voicing_conf], model_sr, mix_rate, has_vc)
        *tensors, model_sr, mix_rate, has_vc = args
        return apply_speech_rms_envelope(
            tensors[0],
            tensors[1],
            model_sr=model_sr,
            rms_mix_rate=mix_rate,
            prev_gain=tensors[2],
            hop_samples=None,
            voicing_conf=tensors[3] if has_vc else None,
        )

    def reset_rms_graph(self) -> None:
        runner = getattr(self, "_rms_graph_runner", None)
        if runner is not None:
            runner.reset()

    def inference(
        self,
        audio_in: AudioInOutFloat,
        bypass_silence_gate: bool = False,
        defer_rms_envelope: bool = False,
    ):
        if self.pipeline is None:
            raise PipelineNotInitializedException()

        if bypass_silence_gate:
            audio_f32 = np.asarray(audio_in, dtype=np.float32).reshape(-1)
            vol = float(np.sqrt(np.mean(np.square(audio_f32, dtype=np.float32)))) if audio_f32.size > 0 else 0.0
        else:
            gate_active, vol = self._noise_gate.evaluate(
                audio_in,
                sample_rate=self.input_sample_rate,
                silent_threshold_db=self.settings.silentThreshold,
                vad_enabled=bool(getattr(self.settings, "vadEnabled", False)),
                vad_threshold=float(getattr(self.settings, "vadThreshold", 0.45)),
                f0_voiced_fn=self._has_sustained_f0,
            )
            if not gate_active:
                # When a neural/DSP denoiser (DFN3 / NS) is active, stationary mic noise/hum is
                # already suppressed upstream, so feed raw audio into context buffers to preserve
                # soft speech onsets. Without a denoiser, attenuate by -12 dB to avoid noise pollution.
                denoiser_active = bool(
                    getattr(self.settings, "noiseSuppression", False)
                    or getattr(self.settings, "noiseSuppression2", False)
                )
                self.feed_context(
                    np.asarray(audio_in, dtype=np.float32),
                    context_scale=1.0 if denoiser_active else 0.25,
                )
                if hasattr(self.pipeline.pitchExtractor, "reset"):
                    self.pipeline.pitchExtractor.reset()
                if hasattr(self.pipeline, "reset_index_state"):
                    self.pipeline.reset_index_state()
                if hasattr(self.pipeline, "reset_phase_state"):
                    self.pipeline.reset_phase_state()
                if self._rms_gain_ema_t is not None:
                    self._rms_gain_ema_t = 0.9 * self._rms_gain_ema_t + 0.1
                self._last_voicing_conf = None
                self._last_voicing_audio_len = 0
                self._last_rms_ref_16k = None
                self._last_tail_voiced_ratio = None
                return None, vol

        audio_in_16k, pitch_hop_frames = self._prepare_16k_input(audio_in)
        self._last_pitch_hop_frames = max(1, int(pitch_hop_frames))
        circular_write(audio_in_16k, self.audio_buffer, scratch=self._audio_scratch)
        circular_write(audio_in_16k, self.convert_buffer, scratch=self._convert_scratch)
        ref_buf = getattr(self, "rms_ref_buffer", None)
        if ref_buf is not None:
            circular_write(audio_in_16k, ref_buf, scratch=getattr(self, "_rms_ref_scratch", None))

        tail_frames = int(getattr(self, "tail_frames", 0) or 0)
        if self.convert_buffer is not None and self.return_length > 0:
            ref_buf = getattr(self, "rms_ref_buffer", None)
            if ref_buf is None:
                ref_buf = self.convert_buffer
            end_16k = max(0, int(ref_buf.shape[0]) - tail_frames * WINDOW_SIZE)
            start_16k = max(0, end_16k - int(self.return_length) * WINDOW_SIZE)
            rms_ref_16k = ref_buf[start_16k:end_16k]
        else:
            rms_ref_16k = self.audio_buffer

        calibration_active = bool(getattr(self.settings, "formantProfileActive", False))
        effective_formant_shift = (
            float(getattr(self.settings, "formantProfileFormantShift", 0.0))
            if calibration_active
            else float(getattr(self.settings, "formantShift", 0.0))
        )
        pitch_dist_cfg = self._pitch_dist_cfg if calibration_active else None

        is_native_pipeline = isinstance(self.pipeline, Pipeline)
        exec_extra = (
            {
                "output_sr": self.output_sample_rate,
                "index_top_k": int(getattr(self.settings, "indexTopK", 5)),
                "index_gate_strength": float(getattr(self.settings, "indexGateStrength", 1.0)),
                "index_smooth": float(getattr(self.settings, "indexSmooth", 0.35)),
                "index_search_device": str(getattr(self.settings, "indexSearchDevice", "auto")),
                "hop_frames_exact": float(audio_in_16k.shape[0]) / float(WINDOW_SIZE),
                "exp_feat_align_enabled": self.settings.expFeatAlignEnabled,
                "exp_feat_align_strength": self.settings.expFeatAlignStrength,
                "exp_f0_var_match_enabled": self.settings.expF0VarMatchEnabled,
                "exp_f0_var_match_damping": self.settings.expF0VarMatchDamping,
                "exp_index_voiced_boost": self.settings.expIndexVoicedBoost,
                "exp_pre_vtln_enabled": self.settings.expPreVtlnEnabled,
                "exp_pre_vtln_warp": self.settings.expPreVtlnWarp,
            }
            if is_native_pipeline
            else {}
        )

        audio_model = self.pipeline.exec(
            self.settings.dstId,
            self.convert_buffer,
            self.pitch_buffer,
            self.pitchf_buffer,
            self.settings.tran,
            self.settings.indexRatio,
            self.convert_feature_size_16k,
            self.silence_front,
            self.slotInfo.embOutputLayer,
            self.slotInfo.useFinalProj,
            self.skip_head,
            self.return_length,
            self.settings.protect,
            pitch_hop_frames=pitch_hop_frames,
            pitch_scratch=self._pitch_scratch,
            pitchf_scratch=self._pitchf_scratch,
            formant_shift=effective_formant_shift,
            pitch_dist_cfg=pitch_dist_cfg,
            voicing_conf=self.voicing_conf_buffer,
            voicing_conf_scratch=self._voicing_conf_scratch,
            tail_frames=tail_frames,
            **exec_extra,
        )

        self._last_tail_voiced_ratio = None
        if defer_rms_envelope:
            self._last_rms_ref_16k = rms_ref_16k.detach()
        else:
            self._last_rms_ref_16k = None
            rms_mix_rate = float(getattr(self.settings, "rmsMixRate", 0.0))
            if rms_mix_rate > 1e-4:
                rms_model_sr = (
                    int(self.output_sample_rate or self.slotInfo.samplingRate or 40000)
                    if is_native_pipeline
                    else int(self.slotInfo.samplingRate or 40000)
                )
                in_n = int(audio_in.numel()) if isinstance(audio_in, torch.Tensor) else int(np.asarray(audio_in).reshape(-1).shape[0])
                rms_hop_samples = max(1, int(round(in_n * (rms_model_sr / float(max(1, self.input_sample_rate))))))
                audio_model, self._rms_gain_ema_t = apply_speech_rms_envelope(
                    rms_ref_16k,
                    audio_model,
                    model_sr=rms_model_sr,
                    rms_mix_rate=rms_mix_rate,
                    prev_gain=self._rms_gain_ema_t,
                    hop_samples=rms_hop_samples,
                )

        audio_out = audio_model if is_native_pipeline else self.resampler_out(audio_model)

        # Exact length alignment via trim/pad (avoids linear-interpolation aliasing)
        expected_len = int(round(self.return_length * (WINDOW_SIZE / HUBERT_SAMPLE_RATE) * self.output_sample_rate))
        if audio_out.dim() == 1 and audio_out.shape[-1] != expected_len:
            if audio_out.shape[-1] > expected_len:
                audio_out = audio_out[:expected_len]
            else:
                audio_out = F.pad(audio_out, (0, expected_len - audio_out.shape[-1]))

        if (
            self.slotInfo.f0
            and self.voicing_conf_buffer is not None
            and self.return_length > 0
            and self.convert_feature_size_16k > 0
        ):
            vc_all = self.voicing_conf_buffer[-self.convert_feature_size_16k :]
            vc_ret = vc_all[self.skip_head : self.skip_head + self.return_length]
            self._last_voicing_conf = vc_ret.detach() if vc_ret.numel() > 0 else None
            self._last_voicing_audio_len = int(audio_out.shape[-1])
        else:
            self._last_voicing_conf = None
            self._last_voicing_audio_len = 0

        return audio_out, vol

    def warmup(
        self,
        block_frame: Optional[int] = None,
        on_audio_out: Optional[Callable[[torch.Tensor], None]] = None,
        step: int = 5,
        total: int = 5,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> None:
        """
        Pre-compile and warm up the full inference pipeline (TensorRT engines, TorchScript
        JIT kernel fusion, cuDNN autotuning, and CUDA lazy modules) using deterministic
        synthetic voiced audio, then reset all streaming state.
        """
        if self.pipeline is None or self.convert_buffer is None or self.resampler_in is None:
            return

        if block_frame is not None and block_frame > 0:
            n_samples = int(block_frame)
        elif self._last_block_frame > 0:
            n_samples = self._last_block_frame
        else:
            n_samples = max(
                128,
                int(round((self.settings.serverReadChunkSize * 128 / 48000.0) * self.input_sample_rate)),
            )

        dev = self.device_manager.device
        warmup_runs = 3 if dev.type == "cuda" else 1

        # These stable phase labels let the loading panel show what the warmup
        # is doing without exposing implementation details in the UI contract.
        self._emit_progress(
            step, total, f"warmup:prepare:{warmup_runs}", progress_callback=progress_callback
        )

        t = np.arange(n_samples, dtype=np.float32) / float(max(1, self.input_sample_rate))
        dummy_audio = (0.15 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32, copy=False)

        logger.info(
            f"Warming up pipeline ({warmup_runs} pass(es), chunk={n_samples} samples @ {self.input_sample_rate}Hz, device={dev})..."
        )
        t0 = perf_counter()
        try:
            with torch.no_grad():
                defer_rms = on_audio_out is not None
                for run_index in range(warmup_runs):
                    self._emit_progress(
                        step,
                        total,
                        f"warmup:pass:{run_index + 1}:{warmup_runs}",
                        progress_callback=progress_callback,
                    )
                    out_audio, _ = self.inference(
                        dummy_audio,
                        bypass_silence_gate=True,
                        defer_rms_envelope=defer_rms,
                    )
                    if on_audio_out is not None and out_audio is not None:
                        on_audio_out(out_audio)
                if dev.type == "cuda":
                    self._emit_progress(
                        step, total, f"warmup:sync:{warmup_runs}", progress_callback=progress_callback
                    )
                    torch.cuda.synchronize(dev)
            elapsed_ms = (perf_counter() - t0) * 1000.0
            logger.info(f"Pipeline warmup completed in {elapsed_ms:.1f} ms.")
        except Exception as e:
            logger.warning(f"Pipeline warmup failed (will warm up on first live chunk): {e}")
        finally:
            self._emit_progress(
                step, total, f"warmup:reset:{warmup_runs}", progress_callback=progress_callback
            )
            self.reset_state()
            # Signal the end of warmup so clients that opened a progress panel
            # from the progress stream can dismiss it, including on failure.
            if self._progress_complete_callback is not None:
                try:
                    self._progress_complete_callback()
                except Exception:
                    logger.debug("Failed to emit pipeline warmup completion", exc_info=True)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def export2onnx(self):
        from voice_changer.RVC.onnx_exporter.export2onnx import export2onnx
        modelSlot = self.slotInfo

        if modelSlot.isONNX:
            logger.error(f"{modelSlot.modelFile} is already in ONNX format.")
            return

        output_path = export2onnx(modelSlot)

        self.slotInfo.modelFileOnnx = os.path.basename(output_path)
        self.slotInfo.modelTypeOnnx = EnumInferenceTypes.onnxRVC.value if self.slotInfo.f0 else EnumInferenceTypes.onnxRVCNono.value
        saveSlotInfo(self.params.model_dir, self.slotInfo.modelId, self.slotInfo)

    def get_model_current(self) -> dict:
        return [
            {
                "key": "defaultTune",
                "val": self.settings.tran,
            },
            {
                "key": "defaultIndexRatio",
                "val": self.settings.indexRatio,
            },
            {
                "key": "defaultFormantShift",
                "val": self.settings.formantShift,
            },
        ]
