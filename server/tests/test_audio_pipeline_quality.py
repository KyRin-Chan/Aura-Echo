import asyncio
import collections
import heapq
import math
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import torch
import torch.nn.functional as F

SERVER_DIR = Path(__file__).resolve().parents[1]
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

import json
from scipy import signal as scipy_signal

from data.ModelSlot import RVCModelSlot
from voice_changer.common.AudioDSP import (
    AdaptiveNoiseGate,
    CausalPolyphaseResampler,
    MinimumPhaseFormantFilter,
    StatefulAutoGainControl,
    StatefulPeakLimiter,
    _select_uniform_active_audio,
    analyze_voice_acoustics,
    compute_residual_match_eq_curve,
    map_f0_distribution,
    soft_knee_limit_np,
)
from voice_changer.common.deviceManager.DeviceManager import DeviceManager
from voice_changer.common.TorchUtils import StaticCUDAGraphRunner
from voice_changer.Local.ServerAudio import Float32RingBuffer, ServerAudio
from voice_changer.pitch_extractor.RMVPEFcpePitchExtractor import RMVPEFcpePitchExtractor
from voice_changer.RVC.pipeline.Pipeline import Pipeline
from voice_changer.RVC.RVCr2 import BypassResampler, RVCr2
from voice_changer.vocoder.RefineGANVocoder import _RefineGANGenerator
from voice_changer.VoiceChangerSettings import VoiceChangerSettings
from voice_changer.VoiceChangerV2 import VoiceChangerV2
from webserver.sio.MMVC_Namespace import MMVC_Namespace


def _run_coro(coro):
    """Run an async coroutine using a socket-free minimal asyncio event loop."""
    class _LocalLoop(asyncio.AbstractEventLoop):
        """Socket-free minimal asyncio loop for deterministic coroutine testing."""

        def __init__(self):
            self._ready = collections.deque()
            self._scheduled = []
            self._closed = False

        def is_running(self):
            return not self._closed

        def is_closed(self):
            return self._closed

        def close(self):
            self._closed = True

        def time(self):
            return time.monotonic()

        def get_debug(self):
            return False

        def create_future(self):
            return asyncio.Future(loop=self)

        def create_task(self, c, *, name=None, context=None):
            return asyncio.Task(c, loop=self, name=name, context=context)

        def call_soon(self, cb, *args, context=None):
            h = asyncio.Handle(cb, args, self, context)
            self._ready.append(h)
            return h

        def call_later(self, delay, cb, *args, context=None):
            return self.call_at(self.time() + delay, cb, *args, context=context)

        def call_at(self, when, cb, *args, context=None):
            th = asyncio.TimerHandle(when, cb, args, self, context)
            heapq.heappush(self._scheduled, th)
            return th

        def _timer_handle_cancelled(self, handle):
            pass

        def run_in_executor(self, executor, func, *args):
            fut = self.create_future()
            try:
                fut.set_result(func(*args))
            except BaseException as exc:
                fut.set_exception(exc)
            return fut

        def call_exception_handler(self, ctx):
            if "exception" in ctx:
                raise ctx["exception"]

        def run_until_complete(self, fut):
            asyncio._set_running_loop(self)
            try:
                task = asyncio.ensure_future(fut, loop=self)
                while not task.done():
                    now = self.time()
                    while self._scheduled and self._scheduled[0]._when <= now:
                        th = heapq.heappop(self._scheduled)
                        if not th._cancelled:
                            self._ready.append(th)
                    if not self._ready and self._scheduled:
                        dt = max(0.0, self._scheduled[0]._when - self.time())
                        if dt > 0:
                            time.sleep(dt)
                        now = self.time()
                        while self._scheduled and self._scheduled[0]._when <= now:
                            th = heapq.heappop(self._scheduled)
                            if not th._cancelled:
                                self._ready.append(th)
                    for _ in range(len(self._ready)):
                        h = self._ready.popleft()
                        if not h._cancelled:
                            h._run()
                return task.result()
            finally:
                asyncio._set_running_loop(None)

    loop = _LocalLoop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _compute_thd(signal: np.ndarray, fundamental_hz: float, sr: int) -> float:
    """Measure Total Harmonic Distortion (ratio of harmonic RMS to fundamental RMS)."""
    win = np.hanning(len(signal))
    spec = np.abs(np.fft.rfft(signal * win))
    freqs = np.fft.rfftfreq(len(signal), d=1.0 / sr)
    fund_idx = int(np.argmin(np.abs(freqs - fundamental_hz)))
    f_pow = float(np.sum(spec[max(0, fund_idx - 2) : fund_idx + 3] ** 2))
    harm_pow = 0.0
    for k in range(2, 8):
        h_hz = k * fundamental_hz
        if h_hz >= sr * 0.48:
            break
        h_idx = int(np.argmin(np.abs(freqs - h_hz)))
        harm_pow += float(np.sum(spec[max(0, h_idx - 2) : h_idx + 3] ** 2))
    return math.sqrt(harm_pow / max(f_pow, 1e-12))


class TestAudioPipelineQuality(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        DeviceManager.get_instance().initialize(-1, True, True, False)

    def test_sola_equal_gain_unity(self):
        settings = VoiceChangerSettings()
        settings.inputSampleRate = 48000
        settings.outputSampleRate = 48000
        settings.crossFadeOverlapSize = 0.04
        settings.serverReadChunkSize = 24  # 3072 samples (64 ms)
        settings.extraConvertSize = 0.1

        vc = VoiceChangerV2(settings)
        win_sum = vc.fade_in_window + vc.fade_out_window
        self.assertTrue(
            torch.allclose(win_sum, torch.ones_like(win_sum), atol=1e-6),
            f"SOLA crossfade windows must sum to 1.0, max err={(win_sum - 1.0).abs().max().item()}",
        )

        block = vc.block_frame
        needed = block + vc.crossfade_frame + vc.sola_search_frame
        sample_cursor = {"pos": 0}
        freq = 200.0  # Exact integer period (240 samples) at 48 kHz
        sr = 48000

        stub_model = MagicMock()
        stub_model.voiceChangerType = "RVC"
        stub_model.formant_filter = None

        def _fake_infer(audio_in):
            start = sample_cursor["pos"]
            idx = torch.arange(start, start + needed, dtype=torch.float32)
            sample_cursor["pos"] += block
            return 0.5 * torch.sin(2.0 * math.pi * freq * idx / sr), 0.35

        stub_model.inference.side_effect = _fake_infer
        vc.initialize(stub_model)

        outputs = []
        for _ in range(6):
            dummy_in = np.zeros(block, dtype=np.float32)
            out_np, _ = vc.process_audio(dummy_in)
            outputs.append(out_np)

        # Check blocks 2..5 (steady state after initial fade-in from zero buffer)
        stitched = np.concatenate(outputs[2:])
        ref_idx = np.arange(2 * block, 6 * block, dtype=np.float32)
        ref = 0.5 * np.sin(2.0 * math.pi * freq * ref_idx / sr)
        self.assertLess(float(np.max(np.abs(stitched - ref))), 1e-4)

        boundary_window = int(0.005 * sr)
        for b_idx in range(1, len(outputs[2:])):
            pos = b_idx * block
            seg = stitched[pos - boundary_window : pos + boundary_window]
            ref_seg = ref[pos - boundary_window : pos + boundary_window]
            boundary_rms = float(np.sqrt(np.mean(seg ** 2)))
            ref_rms = float(np.sqrt(np.mean(ref_seg ** 2)))
            diff_db = abs(20.0 * math.log10(max(boundary_rms, 1e-8) / max(ref_rms, 1e-8)))
            self.assertLess(diff_db, 0.05, f"SOLA boundary ripple too high: {diff_db:.4f} dB")

    def test_sample_rate_block_frame_scaling_and_autorealloc(self):
        for sr, chunk in [(44100, 192), (48000, 192), (96000, 192), (44100, 48)]:
            settings = VoiceChangerSettings()
            settings.inputSampleRate = sr
            settings.outputSampleRate = sr
            settings.serverReadChunkSize = chunk
            vc = VoiceChangerV2(settings)
            expected = int(round((chunk * 128 / 48000.0) * sr))
            self.assertEqual(vc.block_frame, expected)

        # Auto-realloc when incoming client block differs from configured block_frame
        settings = VoiceChangerSettings()
        settings.inputSampleRate = 48000
        settings.outputSampleRate = 48000
        settings.serverReadChunkSize = 192
        vc = VoiceChangerV2(settings)
        self.assertEqual(vc.block_frame, 24576)

        stub_model = MagicMock()
        stub_model.voiceChangerType = "RVC"
        stub_model.formant_filter = None
        stub_model.inference.side_effect = lambda x: (
            torch.ones(len(x) + vc.crossfade_frame + vc.sola_search_frame, dtype=torch.float32) * 0.25,
            0.25,
        )
        vc.initialize(stub_model)
        stub_model.realloc.reset_mock()

        out_np, _ = vc.process_audio(np.ones(1024, dtype=np.float32) * 0.25)
        self.assertEqual(vc.block_frame, 1024)
        stub_model.realloc.assert_called_once_with(1024, vc.extra_frame, vc.crossfade_frame, vc.sola_search_frame)
        self.assertEqual(out_np.shape[0], 1024)

        # Second steady-state block has populated SOLA buffer and non-zero output throughout
        out_np2, _ = vc.process_audio(np.ones(1024, dtype=np.float32) * 0.25)
        self.assertEqual(out_np2.shape[0], 1024)
        self.assertGreater(float(np.min(np.abs(out_np2))), 0.01)

    def test_silence_context_and_gate_hangover(self):
        settings = VoiceChangerSettings()
        settings.inputSampleRate = 48000
        settings.outputSampleRate = 48000
        settings.silentThreshold = -40  # inputSensitivity = 0.01
        settings.crossFadeOverlapSize = 0.04
        settings.extraConvertSize = 0.1
        settings.serverReadChunkSize = 24  # 3072 samples

        slot = RVCModelSlot(samplingRate=48000, f0=True)
        rvc = RVCr2(slot, settings)
        mock_pipeline = MagicMock()
        rvc.pipeline = mock_pipeline
        rvc.resampler_in = CausalPolyphaseResampler(48000, 16000)
        rvc.resampler_out = BypassResampler()
        rvc.realloc(3072, int(0.1 * 48000), int(0.04 * 48000), int(0.012 * 48000))

        expected_model_samples = rvc.return_length * (48000 // 100)
        mock_pipeline.exec.return_value = torch.zeros(expected_model_samples, dtype=torch.float32)

        # 1. Voiced chunk arms hangover = 2
        voiced = 0.2 * np.sin(2.0 * math.pi * 200.0 * np.arange(3072, dtype=np.float32) / 48000.0)
        out_v, _ = rvc.inference(voiced)
        self.assertIsNotNone(out_v)
        self.assertEqual(mock_pipeline.exec.call_count, 1)

        # 2. Two sub-threshold chunks stay open due to hangover
        low_level = 0.002 * np.sin(2.0 * math.pi * 200.0 * np.arange(3072, dtype=np.float32) / 48000.0)
        for _ in range(2):
            out_h, _ = rvc.inference(low_level)
            self.assertIsNotNone(out_h)
        self.assertEqual(mock_pipeline.exec.call_count, 3)

        # 3. Third sub-threshold chunk skips inference, feeds real audio into convert_buffer & resampler history
        rvc.convert_buffer.zero_()
        rvc.resampler_in.history.zero_()
        out_s, vol_s = rvc.inference(low_level)
        self.assertIsNone(out_s)
        self.assertAlmostEqual(vol_s, float(np.sqrt(np.mean(low_level ** 2))), places=5)
        self.assertEqual(mock_pipeline.exec.call_count, 3)
        self.assertEqual(rvc.convert_buffer.dtype, torch.float32)
        self.assertGreater(float(rvc.convert_buffer[-1024:].abs().max().item()), 1e-4)
        self.assertGreater(float(rvc.resampler_in.history.abs().max().item()), 1e-4)

        # 4. Late-in-chunk onset (silent first ~90%, voiced last 20ms) opens gate despite low full-chunk RMS
        rvc.realloc(9216, int(0.1 * 48000), int(0.04 * 48000), int(0.012 * 48000))
        mock_pipeline.exec.reset_mock()
        late_onset = np.zeros(9216, dtype=np.float32)
        late_onset[-960:] = 0.022 * np.sin(
            2.0 * math.pi * 200.0 * np.arange(960, dtype=np.float32) / 48000.0
        )
        self.assertLess(float(np.sqrt(np.mean(late_onset ** 2))), rvc.inputSensitivity)
        out_late, _ = rvc.inference(late_onset)
        self.assertIsNotNone(out_late)
        self.assertTrue(rvc._gate_open)
        self.assertEqual(mock_pipeline.exec.call_count, 1)

        # 5. Hysteresis (-3 dB hold) keeps gate armed at -42 dB while open, but rejects when closed
        borderline = 0.0112 * np.sin(2.0 * math.pi * 200.0 * np.arange(9216, dtype=np.float32) / 48000.0)
        out_hyst, _ = rvc.inference(borderline)
        self.assertIsNotNone(out_hyst)
        self.assertTrue(rvc._gate_open)
        self.assertEqual(mock_pipeline.exec.call_count, 2)

        rvc.reset_state()
        out_closed, _ = rvc.inference(borderline)
        self.assertIsNone(out_closed)
        self.assertFalse(rvc._gate_open)
        self.assertEqual(mock_pipeline.exec.call_count, 2)

    def test_cold_start_sola_and_denoised_silence_context(self):
        # 1. Cold-start SOLA uses ~1.5 ms anti-click ramp instead of attenuating 40 ms onset
        settings = VoiceChangerSettings()
        settings.inputSampleRate = 48000
        settings.outputSampleRate = 48000
        settings.crossFadeOverlapSize = 0.04  # 1920 samples (40 ms)
        settings.serverReadChunkSize = 24  # 3072 samples
        settings.extraConvertSize = 0.1

        vc = VoiceChangerV2(settings)
        block = vc.block_frame
        needed = block + vc.crossfade_frame + vc.sola_search_frame

        stub_model = MagicMock()
        stub_model.voiceChangerType = "RVC"
        stub_model.formant_filter = None
        stub_model.inference.side_effect = lambda _x: (
            torch.ones(needed, dtype=torch.float32) * 0.5,
            0.35,
        )
        vc.initialize(stub_model)
        self.assertFalse(vc._was_voiced)

        out_np, _ = vc.process_audio(np.zeros(block, dtype=np.float32))
        cold_len = int(vc.cold_fade_in_window.shape[0])
        self.assertLess(abs(float(out_np[0])), 1e-5)
        self.assertGreater(float(np.min(out_np[cold_len : vc.crossfade_frame])), 0.49)

        # 2. Closed gate preserves full-amplitude context when denoiser (DFN3/NS) is active
        rvc_settings = VoiceChangerSettings()
        rvc_settings.inputSampleRate = 48000
        rvc_settings.outputSampleRate = 48000
        rvc_settings.silentThreshold = -40  # inputSensitivity = 0.01
        rvc_settings.crossFadeOverlapSize = 0.04
        rvc_settings.extraConvertSize = 0.1
        rvc_settings.serverReadChunkSize = 24
        rvc_settings.noiseSuppression = False
        rvc_settings.noiseSuppression2 = False

        slot = RVCModelSlot(samplingRate=48000, f0=True)
        rvc = RVCr2(slot, rvc_settings)
        rvc.pipeline = MagicMock()
        rvc.resampler_in = CausalPolyphaseResampler(48000, 16000)
        rvc.resampler_out = BypassResampler()
        rvc.realloc(3072, int(0.1 * 48000), int(0.04 * 48000), int(0.012 * 48000))

        low_level = 0.002 * np.sin(2.0 * math.pi * 200.0 * np.arange(3072, dtype=np.float32) / 48000.0)

        out_no_ns, _ = rvc.inference(low_level)
        self.assertIsNone(out_no_ns)
        peak_no_ns = float(rvc.convert_buffer[-1024:].abs().max().item())

        rvc.reset_state()
        rvc_settings.noiseSuppression2 = True
        out_with_dfn3, _ = rvc.inference(low_level)
        self.assertIsNone(out_with_dfn3)
        peak_with_dfn3 = float(rvc.convert_buffer[-1024:].abs().max().item())

        self.assertGreater(peak_with_dfn3 / max(peak_no_ns, 1e-9), 3.5)

    def test_stateful_peak_limiter_and_thd(self):
        sr = 48000
        limiter = StatefulPeakLimiter(threshold=0.85, ceiling=0.98, attack_ms=1.0, release_ms=80.0)

        # Sub-threshold audio stays linear (exact)
        quiet = 0.5 * np.sin(2.0 * math.pi * 440.0 * np.arange(2048, dtype=np.float32) / sr)
        self.assertTrue(np.allclose(limiter.process(quiet, sr), quiet, atol=1e-7))

        # Sustained loud signal at 1.3 amplitude across blocks
        limiter.reset()
        t = np.arange(16384, dtype=np.float32) / sr
        loud = 1.3 * np.sin(2.0 * math.pi * 440.0 * t)
        chunks = [limiter.process(loud[i : i + 1024], sr) for i in range(0, len(loud), 1024)]
        out_stateful = np.concatenate(chunks)

        # Steady-state second half
        tail_stateful = out_stateful[8192:]
        self.assertLessEqual(float(np.max(np.abs(tail_stateful))), 0.985)

        out_soft = soft_knee_limit_np(loud, threshold=0.85, ceiling=0.98)
        out_hard = np.clip(loud, -1.0, 1.0)

        thd_stateful = _compute_thd(tail_stateful, 440.0, sr)
        thd_soft = _compute_thd(out_soft[8192:], 440.0, sr)
        thd_hard = _compute_thd(out_hard[8192:], 440.0, sr)

        self.assertLess(thd_stateful, 0.01, f"StatefulPeakLimiter THD unexpectedly high: {thd_stateful:.4f}")
        self.assertLess(thd_stateful * 3.0, thd_soft)
        self.assertLess(thd_stateful * 5.0, thd_hard)

        # Safety limiter in VoiceChangerV2 prevents >1.0 hard clipping even with agcEnabled=False
        settings = VoiceChangerSettings()
        settings.agcEnabled = False
        vc = VoiceChangerV2(settings)
        hot = np.full(1024, 1.4, dtype=np.float32)
        safe = vc._apply_post_cpu_chain(hot, 1024)
        self.assertLess(float(np.max(np.abs(safe))), 1.0)

    def test_stateful_auto_gain_control_boosts_quiet_and_protects_silence(self):
        sr = 48000
        agc = StatefulAutoGainControl()

        # 1. Quiet speech (~ -33.5 dBFS RMS) is boosted toward -18 dBFS with low THD
        t = np.arange(72000, dtype=np.float32) / sr
        quiet_speech = 0.03 * np.sin(2.0 * math.pi * 440.0 * t)
        in_rms = float(np.sqrt(np.mean(np.square(quiet_speech))))
        chunks = [agc.process(quiet_speech[i : i + 1024], sr) for i in range(0, len(quiet_speech), 1024)]
        out_quiet = np.concatenate(chunks)
        tail = out_quiet[48000:]
        out_rms = float(np.sqrt(np.mean(np.square(tail))))
        gain_db_measured = 20.0 * math.log10(out_rms / in_rms)
        self.assertGreater(gain_db_measured, 10.0)
        self.assertGreater(out_rms, 0.09)
        self.assertLess(out_rms, 0.16)
        self.assertLess(_compute_thd(tail, 440.0, sr), 0.01)

        # 2. Sub-noise-floor signal (~ -63 dBFS RMS) stays at unity gain (not amplified)
        agc.reset()
        t_sil = np.arange(24000, dtype=np.float32) / sr
        noise_floor = 0.001 * np.sin(2.0 * math.pi * 440.0 * t_sil)
        out_noise = np.concatenate([agc.process(noise_floor[i : i + 1024], sr) for i in range(0, len(noise_floor), 1024)])
        self.assertTrue(np.allclose(out_noise, noise_floor, atol=1e-5))

        # 3. Loud signal (amp 0.9, ~ -3.9 dBFS RMS) is smoothly attenuated
        agc.reset()
        t_loud = np.arange(24000, dtype=np.float32) / sr
        loud = 0.9 * np.sin(2.0 * math.pi * 440.0 * t_loud)
        out_loud = np.concatenate([agc.process(loud[i : i + 1024], sr) for i in range(0, len(loud), 1024)])
        loud_tail_rms = float(np.sqrt(np.mean(np.square(out_loud[12000:]))))
        self.assertLess(loud_tail_rms, 0.25)
        self.assertLessEqual(float(np.max(np.abs(out_loud))), 0.91)

        # 4. Speech -> silence holds briefly, then decays gain back toward unity
        agc.reset()
        for i in range(0, 57600, 1024):
            agc.process(quiet_speech[i : i + 1024], sr)
        self.assertGreater(agc._gain_db, 12.0)

        silence = np.full(1024, 0.0002, dtype=np.float32)
        for _ in range(5):  # ~106 ms (< hold_ms=250 ms)
            agc.process(silence, sr)
        self.assertGreater(agc._gain_db, 12.0)

        for _ in range(180):  # ~3.8 s (> hold_ms + idle_release_ms)
            agc.process(silence, sr)
        self.assertLess(abs(agc._gain_db), 2.0)

        # 5. VoiceChangerV2 applies AGC to voice BEFORE mixing BGM so BGM is never pumped
        settings = VoiceChangerSettings()
        settings.agcEnabled = True
        settings.outputSampleRate = sr
        vc = VoiceChangerV2(settings)
        mock_mixer = MagicMock()
        mock_mixer.render_numpy.side_effect = lambda n, sample_rate: np.full(n, 0.1, dtype=np.float32)
        vc.set_audio_mixer(mock_mixer)

        voice_out = None
        for i in range(0, 61440, 1024):
            voice_out = vc._apply_post_cpu_chain(quiet_speech[i : i + 1024], 1024)
        voice_only_rms = float(np.sqrt(np.mean(np.square(voice_out - 0.1))))
        self.assertGreater(voice_only_rms, 0.08)

        vc._agc.reset()
        sil_with_bgm = vc._apply_post_cpu_chain(np.zeros(1024, dtype=np.float32), 1024)
        self.assertTrue(np.allclose(sil_with_bgm, 0.1, atol=1e-5))

    def test_formant_shift_pipeline_exec(self):
        captured = {}

        class DummyEmbedder:
            def extract_features(self, feats, embOutputLayer=9, useFinalProj=True):
                n_frames = feats.shape[1] // 320
                return torch.zeros((1, n_frames, 768), dtype=feats.dtype, device=feats.device)

        class DummyPitchExtractor:
            def extract(self, audio, sr, window):
                n_frames = audio.shape[0] // window + 1
                return torch.full((n_frames,), 200.0, dtype=torch.float32, device=audio.device)

        class DummyInferencer:
            is_refinegan = False

            def infer(self, feats, p_len, pitch, pitchf, sid, skip_head, return_length, formant_length):
                captured["pitchf_mean"] = float(pitchf.mean().item())
                captured["formant_length"] = int(formant_length)
                captured["return_length"] = int(return_length)
                return torch.ones(formant_length * 400, dtype=torch.float32, device=feats.device) * 0.2

        pipe = Pipeline(
            embedder=DummyEmbedder(),
            inferencer=DummyInferencer(),
            pitchExtractor=DummyPitchExtractor(),
            index=None,
            index_reconstruct=None,
            use_f0=True,
            model_sr=40000,
            embChannels=768,
        )

        audio_16k = torch.zeros(30 * 160, dtype=torch.float32)
        try:
            for shift in (3.0, -3.0):
                captured.clear()
                out = pipe.exec(
                    sid=0,
                    audio=audio_16k,
                    pitch=None,
                    pitchf=None,
                    f0_up_key=0.0,
                    index_rate=0.0,
                    audio_feats_len=30,
                    silence_front=0,
                    embOutputLayer=9,
                    useFinalProj=True,
                    skip_head=10,
                    return_length=20,
                    protect=0.33,
                    formant_shift=shift,
                )
                expected_fl = math.ceil(20 * (2.0 ** (shift / 12.0)))
                self.assertEqual(captured["formant_length"], expected_fl)
                expected_pitchf = 200.0 * (2.0 ** (-shift / 12.0)) * (expected_fl / 20.0)
                self.assertAlmostEqual(captured["pitchf_mean"], expected_pitchf, delta=1.5)
                self.assertEqual(out.shape[0], 20 * 400)
        finally:
            pipe._executor.shutdown(wait=True)

    def test_socketio_per_sid_fifo_and_stale_skip(self):
        async def _run():
            call_order = []
            emit_order = []
            skipped_tags = []

            class FakeManager:
                def setEmitTo(self, fn):
                    pass

                def setProgressEmitTo(self, fn):
                    pass

                async def _async_change(self, arr):
                    tag = int(round(float(arr[0]) * 32768.0))
                    call_order.append(("change", tag))
                    await asyncio.sleep(0.08 if tag == 1 else 0.01)
                    return np.full_like(arr, float(tag) / 32768.0), 0.1, [0, 0.01, 0], None

                def change_voice(self, arr):
                    return self._async_change(arr)

                def skip_voice(self, arr):
                    tag = int(round(float(arr[0]) * 32768.0))
                    call_order.append(("skip", tag))
                    skipped_tags.append(tag)
                    return np.zeros_like(arr), 0.0, [0, 0, 0], None

            async def _fake_to_thread(func, *args, **kwargs):
                res = func(*args, **kwargs)
                if asyncio.iscoroutine(res):
                    return await res
                return res

            ns = MMVC_Namespace("/test", FakeManager())

            async def fake_emit(event, data, to=None):
                if event == "response":
                    out_arr = np.frombuffer(data[1], dtype=np.int16)
                    emit_order.append(int(out_arr[0]))

            ns.emit = fake_emit
            ns.on_connect("sid1", {}, None)

            with patch("webserver.sio.MMVC_Namespace.asyncio.to_thread", side_effect=_fake_to_thread):
                now_ms = round(time.time() * 1000)
                pkt1 = (now_ms, np.full(128, 1, dtype=np.int16).tobytes())
                pkt2 = (now_ms + 1, np.full(128, 2, dtype=np.int16).tobytes())
                await asyncio.gather(ns.on_request_message("sid1", pkt1), ns.on_request_message("sid1", pkt2))
                self.assertEqual(call_order, [("change", 1), ("change", 2)])
                self.assertEqual(emit_order, [1, 2])

                # Now test stalling packet >150ms triggers post-lock stale skip
                call_order.clear()
                emit_order.clear()
                skipped_tags.clear()

                async def slow_first(arr):
                    tag = int(round(float(arr[0]) * 32768.0))
                    call_order.append(("change", tag))
                    if tag == 10:
                        await asyncio.sleep(0.20)
                    return np.full_like(arr, float(tag) / 32768.0), 0.1, [0, 0.01, 0], None

                ns.voiceChangerManager.change_voice = slow_first
                now_ms = round(time.time() * 1000)
                pkt10 = (now_ms, np.full(128, 10, dtype=np.int16).tobytes())
                pkt20 = (now_ms + 1, np.full(128, 20, dtype=np.int16).tobytes())
                await asyncio.gather(ns.on_request_message("sid1", pkt10), ns.on_request_message("sid1", pkt20))
                self.assertEqual(call_order, [("change", 10), ("skip", 20)])
                self.assertEqual(skipped_tags, [20])

        _run_coro(_run())

    def test_server_audio_backlog_drop_feeds_context(self):
        settings = VoiceChangerSettings()
        block_frame = 512
        skip_tags = []
        audio_tags = []

        sa = ServerAudio(MagicMock(), settings)
        sa._block_frame = block_frame
        sa._out_sr = 48000
        sa._last_diag_log_ts = -10.0
        sa._worker_in_buf = np.zeros(block_frame, dtype=np.float32)
        sa._worker_skip_buf = np.zeros(block_frame, dtype=np.float32)
        sa.in_ring = Float32RingBuffer(block_frame * 8)
        sa.out_ring = Float32RingBuffer(block_frame * 8)

        def _on_skip(buf):
            skip_tags.append(float(buf[0]))
            return np.zeros_like(buf), 0.0, [0.0, 0.0, 0.0], None

        def _on_audio(buf):
            tag = float(buf[0])
            audio_tags.append(tag)
            return np.full(block_frame, tag, dtype=np.float32), 0.2, [0.0, 0.01, 0.0], None

        def _emit_to(_vol, _perf, _err):
            sa._stop_event.set()

        sa.callbacks.on_skip_audio = _on_skip
        sa.callbacks.on_audio = _on_audio
        sa.callbacks.emit_to = _emit_to

        for tag in (1.0, 2.0, 3.0):
            sa.in_ring.write(np.full(block_frame, tag, dtype=np.float32))

        sa._stop_event.clear()
        sa._in_event.set()
        with self.assertLogs("voice_changer.Local.ServerAudio", level="WARNING") as cm:
            sa._inference_worker_loop()

        self.assertEqual(skip_tags, [1.0, 2.0])
        self.assertEqual(audio_tags, [3.0])
        self.assertEqual(sa.out_ring.available(), block_frame)
        out_probe = np.zeros(block_frame, dtype=np.float32)
        sa.out_ring.read_into(out_probe)
        self.assertTrue(np.allclose(out_probe, 3.0))
        self.assertTrue(any("2 stale input chunk(s) skipped" in msg for msg in cm.output))

    def test_server_audio_adaptive_jitter_cushion_and_decay(self):
        settings = VoiceChangerSettings()
        settings.serverInputAudioGain = 1.0
        settings.serverOutputAudioGain = 1.0
        block_frame = 2048

        sa = ServerAudio(MagicMock(), settings)
        sa._start_worker_and_rings(block_frame, has_monitor=False, sample_rate=48000)
        sa._stop_event.set()
        sa._in_event.set()
        sa._worker_thread.join(timeout=2.0)

        self.assertEqual(sa._out_sr, 48000)
        self.assertEqual(sa._out_target_cushion, 0)
        self.assertEqual(sa._out_max_cushion, 4096)
        self.assertEqual(sa._out_decay_threshold, max(1, int(round(10.0 * 48000 / block_frame))))

        indata = np.zeros((block_frame, 1), dtype=np.float32)
        outdata = np.zeros((block_frame, 1), dtype=np.float32)
        voiced_block = np.full(block_frame, 0.5, dtype=np.float32)
        quiet_block = np.full(block_frame, 1e-4, dtype=np.float32)

        # Startup silence before first output block should not count as an underrun
        sa.audio_stream_callback(indata, outdata, block_frame, None, None)
        self.assertEqual(sa._out_underrun_count, 0)
        self.assertEqual(sa._out_target_cushion, 0)
        self.assertFalse(sa._out_has_started)
        self.assertTrue(np.allclose(outdata, 0.0))

        # Normal playback starts once 1 block arrives
        sa.out_ring.write(voiced_block)
        sa.audio_stream_callback(indata, outdata, block_frame, None, None)
        self.assertTrue(sa._out_has_started)
        self.assertFalse(sa._out_underrun)
        self.assertEqual(sa._out_target_cushion, 0)
        self.assertGreater(float(np.max(np.abs(outdata))), 0.4)

        # Forced underrun increases adaptive cushion by 1 block
        sa.audio_stream_callback(indata, outdata, block_frame, None, None)
        self.assertTrue(sa._out_underrun)
        self.assertEqual(sa._out_underrun_count, 1)
        self.assertEqual(sa._out_target_cushion, block_frame)

        # Recovery holds silence until frames + block_frame (4096) samples accumulate
        sa.out_ring.write(voiced_block)
        sa.audio_stream_callback(indata, outdata, block_frame, None, None)
        self.assertTrue(sa._out_underrun)
        self.assertEqual(sa.out_ring.available(), block_frame)
        self.assertTrue(np.allclose(outdata, 0.0))

        sa.out_ring.write(voiced_block)
        sa.audio_stream_callback(indata, outdata, block_frame, None, None)
        self.assertFalse(sa._out_underrun)
        self.assertEqual(sa.out_ring.available(), block_frame)

        # One late inference cycle (no new block written) is absorbed by the cushion without underrun
        sa.audio_stream_callback(indata, outdata, block_frame, None, None)
        self.assertFalse(sa._out_underrun)
        self.assertEqual(sa._out_underrun_count, 1)
        self.assertEqual(sa.out_ring.available(), 0)

        # Producer catches up with 2 blocks -> cushion restored
        sa.out_ring.write(voiced_block)
        sa.out_ring.write(voiced_block)
        sa.audio_stream_callback(indata, outdata, block_frame, None, None)
        self.assertEqual(sa.out_ring.available(), block_frame)

        # Decay back to 0 after _out_decay_threshold stable callbacks on quiet audio
        for _ in range(sa._out_decay_threshold):
            sa.out_ring.write(quiet_block)
            sa.audio_stream_callback(indata, outdata, block_frame, None, None)

        self.assertEqual(sa._out_target_cushion, 0)
        self.assertFalse(sa._out_underrun)

        # Next callback trims excess cushion cleanly via crossfade so latency drops to baseline
        sa.out_ring.write(quiet_block)
        sa.audio_stream_callback(indata, outdata, block_frame, None, None)
        self.assertEqual(sa.out_ring.available(), 0)
        self.assertTrue(np.all(np.isfinite(outdata)))

        # Second underrun increments _out_underrun_count to 2 and raises cushion to block_frame
        sa.audio_stream_callback(indata, outdata, block_frame, None, None)
        self.assertTrue(sa._out_underrun)
        self.assertEqual(sa._out_underrun_count, 2)
        self.assertEqual(sa._out_target_cushion, block_frame)

        # Recover from second underrun
        sa.out_ring.write(voiced_block)
        sa.out_ring.write(voiced_block)
        sa.audio_stream_callback(indata, outdata, block_frame, None, None)
        self.assertFalse(sa._out_underrun)
        self.assertEqual(sa.out_ring.available(), block_frame)

        # After >=2 underruns, quiet decay preserves the 1-block cushion floor instead of dropping to 0
        for _ in range(sa._out_decay_threshold + 2):
            sa.out_ring.write(quiet_block)
            sa.audio_stream_callback(indata, outdata, block_frame, None, None)
        self.assertEqual(sa._out_target_cushion, block_frame)
        self.assertEqual(sa.out_ring.available(), block_frame)

        # Async comm_active mode initializes and preserves a 1-block cushion floor even with 0 underruns
        mock_comm_cap = MagicMock()
        mock_comm_cap.start.return_value = True
        mock_comm_cap.is_running = True
        mock_comm_cap.os_aec_active = True
        mock_comm_cap.os_ns_active = True
        with patch("voice_changer.Local.ServerAudio.WasapiCommCapture", return_value=mock_comm_cap):
            comm_active = sa._start_worker_and_rings(
                block_frame, has_monitor=False, sample_rate=48000, use_win_comm_aec=True
            )
        sa._stop_event.set()
        sa._in_event.set()
        sa._worker_thread.join(timeout=2.0)
        self.assertTrue(comm_active)
        self.assertEqual(sa._out_min_cushion, block_frame)
        self.assertEqual(sa._out_target_cushion, block_frame)

        out_only = np.zeros((block_frame, 1), dtype=np.float32)
        sa.out_ring.write(voiced_block)
        sa.audio_output_only_callback(out_only, block_frame, None, None)
        self.assertTrue(sa._out_underrun)
        self.assertTrue(np.allclose(out_only, 0.0))

        sa.out_ring.write(voiced_block)
        sa.audio_output_only_callback(out_only, block_frame, None, None)
        self.assertFalse(sa._out_underrun)
        self.assertEqual(sa.out_ring.available(), block_frame)

        for _ in range(sa._out_decay_threshold + 2):
            sa.out_ring.write(quiet_block)
            sa.audio_output_only_callback(out_only, block_frame, None, None)
        self.assertEqual(sa._out_underrun_count, 0)
        self.assertEqual(sa._out_target_cushion, block_frame)
        self.assertEqual(sa.out_ring.available(), block_frame)

    def test_server_audio_out_ring_high_water_crossfade(self):
        settings = VoiceChangerSettings()
        settings.serverInputAudioGain = 1.0
        settings.serverOutputAudioGain = 1.0
        block_frame = 2048

        sa = ServerAudio(MagicMock(), settings)
        sa._start_worker_and_rings(block_frame, has_monitor=False, sample_rate=48000)
        sa._stop_event.set()
        sa._in_event.set()
        sa._worker_thread.join(timeout=2.0)

        indata = np.zeros((block_frame, 1), dtype=np.float32)
        outdata = np.zeros((block_frame, 1), dtype=np.float32)

        sa._out_underrun = False
        sa._out_has_started = True
        sa._out_target_cushion = block_frame

        t = np.arange(block_frame * 7, dtype=np.float32)
        sine = 0.4 * np.sin(2.0 * math.pi * 220.0 * t / 48000.0)
        sa.out_ring.write(sine)

        sa.audio_stream_callback(indata, outdata, block_frame, None, None)
        self.assertTrue(np.all(np.isfinite(outdata)))
        self.assertFalse(sa._out_underrun)
        self.assertEqual(sa.out_ring.available(), block_frame)

    def _make_stub_pipeline(self, model_sr: int = 48000):
        pipeline = MagicMock()
        pipeline.last_f0_smoothed = 180.0
        pipeline.inferencer = MagicMock()

        def _exec(
            sid,
            audio,
            pitch,
            pitchf,
            f0_up_key,
            index_rate,
            audio_feats_len,
            silence_front,
            embOutputLayer,
            useFinalProj,
            skip_head,
            return_length,
            protect,
            **kwargs,
        ):
            out_len = max(1, int(return_length) * (model_sr // 100))
            t = torch.arange(out_len, dtype=torch.float32, device=audio.device)
            return 0.25 * torch.sin(2.0 * math.pi * 220.0 * t / float(model_sr))

        pipeline.exec.side_effect = _exec
        return pipeline

    def test_warmup_on_initialize_bypasses_silence_gate_and_resets_state(self):
        settings = VoiceChangerSettings()
        settings.inputSampleRate = 48000
        settings.outputSampleRate = 48000
        settings.serverReadChunkSize = 24  # 3072 samples
        settings.extraConvertSize = 0.1
        settings.crossFadeOverlapSize = 0.04
        settings.silentThreshold = 0  # High gate (inputSensitivity=1.0) > dummy RMS

        slot = RVCModelSlot(samplingRate=48000, f0=True)
        rvc = RVCr2(slot, settings)
        progress_events = []
        rvc.set_progress_callback(lambda step, total, label: progress_events.append((step, total, label)))

        stub_pipeline = self._make_stub_pipeline(48000)

        def _fake_create_pipeline(*args, progress_callback=None, **kwargs):
            if progress_callback:
                for step, lbl in (
                    (1, "Loading voice model..."),
                    (2, "Loading embedder..."),
                    (3, "Loading pitch extractor..."),
                    (4, "Loading FAISS index..."),
                ):
                    progress_callback(step, 5, lbl)
            return stub_pipeline

        vc = VoiceChangerV2(settings)
        with patch("voice_changer.RVC.RVCr2.createPipeline", side_effect=_fake_create_pipeline):
            vc.initialize(rvc)

        self.assertEqual([e[:2] for e in progress_events], [(1, 5), (2, 5), (3, 5), (4, 5), (5, 5)])
        self.assertEqual(progress_events[-1][2], "Compiling & warming up...")
        self.assertEqual(stub_pipeline.exec.call_count, 1)

        # All streaming buffers & filter states must be cleanly reset after warmup
        self.assertFalse(vc._was_voiced)
        self.assertIsNone(rvc._rms_gain_ema_t)
        self.assertEqual(rvc._pitch_sample_acc, 0)
        self.assertEqual(rvc._gate_hangover_chunks, 0)
        self.assertIsNone(stub_pipeline.last_f0_smoothed)
        for buf in (rvc.audio_buffer, rvc.convert_buffer, rvc.pitch_buffer, rvc.pitchf_buffer, vc.sola_buffer):
            self.assertEqual(float(buf.abs().max().item()), 0.0)
        self.assertEqual(float(rvc.resampler_in.history.abs().max().item()), 0.0)

    def test_update_settings_realloc_order_and_warmup_triggers(self):
        settings = VoiceChangerSettings()
        settings.inputSampleRate = 48000
        settings.outputSampleRate = 48000
        settings.serverReadChunkSize = 24
        settings.extraConvertSize = 0.1
        settings.crossFadeOverlapSize = 0.04

        slot = RVCModelSlot(samplingRate=48000, f0=True)
        rvc = RVCr2(slot, settings)
        progress_events = []
        rvc.set_progress_callback(lambda step, total, label: progress_events.append((step, total, label)))

        stub_pipeline = self._make_stub_pipeline(48000)
        vc = VoiceChangerV2(settings)
        with patch("voice_changer.RVC.RVCr2.createPipeline", return_value=stub_pipeline):
            vc.initialize(rvc)

        # 1. forceFp32 must reallocate buffers BEFORE RVCr2.initialize(True) and warmup at 5/5
        call_order = []
        orig_realloc = rvc.realloc
        orig_init = rvc.initialize
        orig_warmup = rvc.warmup

        def _spy_realloc(*a, **kw):
            call_order.append("realloc")
            return orig_realloc(*a, **kw)

        def _spy_init(*a, **kw):
            call_order.append("initialize")
            return orig_init(*a, **kw)

        def _spy_warmup(*a, **kw):
            call_order.append(("warmup", kw.get("step"), kw.get("total")))
            return orig_warmup(*a, **kw)

        progress_events.clear()
        stub_pipeline.exec.reset_mock()
        with (
            patch.object(rvc, "realloc", side_effect=_spy_realloc),
            patch.object(rvc, "initialize", side_effect=_spy_init),
            patch.object(rvc, "warmup", side_effect=_spy_warmup),
            patch("voice_changer.RVC.RVCr2.createPipeline", return_value=stub_pipeline),
        ):
            settings.forceFp32 = 1
            vc.update_settings("forceFp32", 1, 0)

        self.assertEqual(call_order, ["realloc", "initialize", ("warmup", 5, 5)])
        self.assertEqual(progress_events[-1][:2], (5, 5))
        self.assertEqual(stub_pipeline.exec.call_count, 1)

        # 2. f0Detector emits 1/2 (pitch extractor) and 2/2 (warmup)
        progress_events.clear()
        stub_pipeline.exec.reset_mock()
        with patch("voice_changer.RVC.RVCr2.PitchExtractorManager.getPitchExtractor", return_value=MagicMock()):
            settings.f0Detector = "fcpe"
            vc.update_settings("f0Detector", "fcpe", "rmvpe_onnx")

        self.assertEqual(
            progress_events,
            [(1, 2, "Loading pitch extractor..."), (2, 2, "Compiling & warming up...")],
        )
        self.assertEqual(stub_pipeline.exec.call_count, 1)

        # 3. serverReadChunkSize reallocates and warms up with 1/1
        progress_events.clear()
        stub_pipeline.exec.reset_mock()
        settings.serverReadChunkSize = 48
        vc.update_settings("serverReadChunkSize", 48, 24)
        self.assertEqual(vc.block_frame, 6144)
        self.assertEqual(progress_events, [(1, 1, "Compiling & warming up...")])
        self.assertEqual(stub_pipeline.exec.call_count, 1)

        # 4. formantShift warms up with 1/1
        progress_events.clear()
        stub_pipeline.exec.reset_mock()
        settings.formantShift = 2.0
        vc.update_settings("formantShift", 2.0, 0.0)
        self.assertEqual(progress_events, [(1, 1, "Compiling & warming up...")])
        self.assertEqual(stub_pipeline.exec.call_count, 1)

    def test_batch_update_single_warmup_and_server_audio_rounding(self):
        from voice_changer.VoiceChangerManager import VoiceChangerManager

        settings = VoiceChangerSettings()
        settings.inputSampleRate = 48000
        settings.outputSampleRate = 48000
        settings.serverAudioSampleRate = 44100
        settings.serverReadChunkSize = 48

        class _StubModel:
            voiceChangerType = "RVC"
            _init_succeeded = True
            formant_filter = None

            def __init__(self):
                self.warmup_calls = []

            def set_sampling_rate(self, in_sr, out_sr):
                pass

            def realloc(self, *args):
                pass

            def update_settings(self, *args):
                pass

            def warmup(self, **kwargs):
                self.warmup_calls.append(kwargs)

        vc = VoiceChangerV2(settings)
        stub_model = _StubModel()
        vc.vcmodel = stub_model

        mgr = VoiceChangerManager.__new__(VoiceChangerManager)
        mgr.settings = settings
        mgr.device_manager = DeviceManager.get_instance()
        mgr.vc = vc
        mgr.server_audio = MagicMock()
        mgr.audio_effects_manager = None
        mgr.audio_mixer = None
        mgr.emitToFuncs = []
        mgr.progressEmitFuncs = []
        mgr.store_setting = MagicMock()
        mgr.get_info = MagicMock(return_value={})

        # Batching inside VoiceChangerV2 suppresses intermediate warmups
        vc.begin_batch_update()
        try:
            vc.warmup(step=1, total=1)
        finally:
            vc.end_batch_update()
        self.assertEqual(len(stub_model.warmup_calls), 0)

        # Compound enableServerAudio change warms up exactly once at the end
        mgr.update_settings("enableServerAudio", 1)
        self.assertEqual(settings.inputSampleRate, 44100)
        self.assertEqual(settings.outputSampleRate, 44100)
        self.assertEqual(len(stub_model.warmup_calls), 1)
        self.assertEqual(stub_model.warmup_calls[0]["step"], 1)
        self.assertEqual(stub_model.warmup_calls[0]["total"], 1)

        # ServerAudio block_frame rounding matches VoiceChangerV2._compute_block_frame() at 44100 Hz
        settings.serverInputDeviceId = 0
        settings.serverOutputDeviceId = 1
        settings.serverMonitorDeviceId = -1
        captured_frames = []

        sa = ServerAudio(MagicMock(), settings)
        fake_dev = MagicMock()
        fake_dev.hostAPI = "MME"
        fake_dev.maxInputChannels = 1
        fake_dev.maxOutputChannels = 2

        with (
            patch("voice_changer.Local.ServerAudio.reinitialize_portaudio"),
            patch.object(sa, "getServerInputAudioDevice", return_value=fake_dev),
            patch.object(sa, "getServerOutputAudioDevice", side_effect=[fake_dev, None]),
            patch("voice_changer.Local.ServerAudio.checkSamplingRate", return_value=True),
            patch.object(sa, "run_no_monitor", side_effect=lambda bf, *a, **kw: captured_frames.append(bf)),
        ):
            sa.start()

        self.assertEqual(len(captured_frames), 1)
        expected_block_frame = vc._compute_block_frame()  # round(48*128/48000*44100) == 5645 (vs int() == 5644)
        self.assertEqual(captured_frames[0], expected_block_frame)
        self.assertEqual(captured_frames[0], 5645)

    def test_cache_control_middleware_headers_and_passthrough(self):
        from webserver.restapi.mods.CacheControl import CacheControlMiddleware

        async def _run():
            seen_scopes = []
            response_status = 200
            response_headers = []

            async def inner_app(scope, receive, send):
                seen_scopes.append(scope)
                if scope["type"] == "http":
                    await send(
                        {
                            "type": "http.response.start",
                            "status": response_status,
                            "headers": list(response_headers),
                        }
                    )
                    await send({"type": "http.response.body", "body": b"ok"})

            mw = CacheControlMiddleware(inner_app)

            async def _invoke(scope):
                sent = []

                async def receive():
                    return {"type": "http.request", "body": b""}

                async def send(msg):
                    sent.append(msg)

                await mw(scope, receive, send)
                return sent

            # 1. Non-hashed routes strip conditional request headers and ETag/Last-Modified, and emit strict no-store
            for path in (
                "/",
                "/index.html",
                "/info",
                "/assets/gui_settings/GUI.json",
                "/model_dir/0/thumbnail.png",
                "/tmp/merged.pth",
            ):
                seen_scopes.clear()
                response_status = 200
                response_headers = [
                    (b"content-type", b"application/octet-stream"),
                    (b"etag", b'"abc123"'),
                    (b"last-modified", b"Sat, 21 Nov 2026 00:00:00 GMT"),
                    (b"cache-control", b"public, max-age=60"),
                ]
                msgs = await _invoke(
                    {
                        "type": "http",
                        "path": path,
                        "headers": [
                            (b"host", b"127.0.0.1"),
                            (b"if-none-match", b'"abc123"'),
                            (b"if-modified-since", b"Sat, 21 Nov 2026 00:00:00 GMT"),
                        ],
                    }
                )
                req_hdrs = {k.lower() for k, _ in seen_scopes[-1]["headers"]}
                self.assertNotIn(b"if-none-match", req_hdrs, path)
                self.assertNotIn(b"if-modified-since", req_hdrs, path)
                self.assertIn(b"host", req_hdrs, path)

                resp_hdrs = {k.lower(): v for k, v in msgs[0]["headers"]}
                self.assertNotIn(b"etag", resp_hdrs, path)
                self.assertNotIn(b"last-modified", resp_hdrs, path)
                self.assertEqual(
                    resp_hdrs[b"cache-control"],
                    b"no-store, no-cache, must-revalidate, max-age=0",
                    path,
                )
                self.assertEqual(resp_hdrs[b"pragma"], b"no-cache", path)
                self.assertEqual(resp_hdrs[b"expires"], b"0", path)

            # 2. Content-hashed top-level assets get immutable on 200 and no-store on 404
            for path in ("/index.a1b2c3d4.js", "/0cf801b9e5b16f080bb9.ico"):
                response_status = 200
                response_headers = [(b"content-type", b"application/javascript")]
                msgs = await _invoke({"type": "http", "path": path, "headers": []})
                resp_hdrs = {k.lower(): v for k, v in msgs[0]["headers"]}
                self.assertEqual(resp_hdrs[b"cache-control"], b"public, max-age=31536000, immutable", path)

                response_status = 404
                msgs_404 = await _invoke({"type": "http", "path": path, "headers": []})
                resp_404_hdrs = {k.lower(): v for k, v in msgs_404[0]["headers"]}
                self.assertEqual(
                    resp_404_hdrs[b"cache-control"],
                    b"no-store, no-cache, must-revalidate, max-age=0",
                    path,
                )

            # 3. WebSocket and lifespan scopes pass through untouched
            for scope_type in ("websocket", "lifespan"):
                seen_scopes.clear()
                orig = {"type": scope_type, "path": "/ws/voice"}
                await _invoke(orig)
                self.assertIs(seen_scopes[-1], orig)

        _run_coro(_run())

    def test_analyze_voice_acoustics_sr_invariance_and_voicing(self):
        sr_48 = 48000
        # 1.0 s voiced vowel at 200 Hz with vocal-tract resonances at F1=600 Hz, F2=1600 Hz
        t_v = np.arange(sr_48, dtype=np.float32) / float(sr_48)
        f0_true = 200.0
        harmonics = sum(
            (1.0 / k) * np.sin(2.0 * math.pi * (k * f0_true) * t_v)
            for k in range(1, 20)
        ).astype(np.float32)

        def _resonator(x, fc_hz, bw_hz, sr):
            r = math.exp(-math.pi * bw_hz / sr)
            w0 = 2.0 * math.pi * fc_hz / sr
            b = np.array([1.0 - r], dtype=np.float64)
            a = np.array([1.0, -2.0 * r * math.cos(w0), r * r], dtype=np.float64)
            return scipy_signal.lfilter(b, a, x).astype(np.float32)

        voiced_seg = _resonator(harmonics, 600.0, 90.0, sr_48) + 0.7 * _resonator(
            harmonics, 1600.0, 120.0, sr_48
        )
        voiced_seg *= 0.2 / max(float(np.std(voiced_seg)), 1e-6)

        # 0.6 s loud unvoiced fricative (> 4.2 kHz white noise)
        rng = np.random.default_rng(42)
        noise = rng.normal(0.0, 1.0, int(0.6 * sr_48)).astype(np.float32)
        sos_hp = scipy_signal.butter(4, 4200.0, btype="highpass", fs=sr_48, output="sos")
        fric_seg = scipy_signal.sosfilt(sos_hp, noise).astype(np.float32)
        fric_seg *= 0.2 / max(float(np.std(fric_seg)), 1e-6)

        silence_seg = np.zeros(int(0.4 * sr_48), dtype=np.float32)
        y_48 = np.concatenate([voiced_seg, fric_seg, silence_seg])
        y_16 = scipy_signal.resample_poly(y_48, 1, 3).astype(np.float32)

        res_48 = analyze_voice_acoustics(y_48, sr_48)
        res_16 = analyze_voice_acoustics(y_16, 16000)

        self.assertAlmostEqual(res_48["f0"], f0_true, delta=f0_true * 0.02)
        self.assertAlmostEqual(res_16["f0"], f0_true, delta=f0_true * 0.02)
        self.assertGreater(res_48["voiced_ratio"], 0.35)
        self.assertLess(res_48["voiced_ratio"], 0.80)
        self.assertGreater(res_16["voiced_ratio"], 0.35)
        self.assertLess(res_16["voiced_ratio"], 0.80)

        rel_cent_diff = abs(res_48["centroid"] - res_16["centroid"]) / max(res_48["centroid"], 1.0)
        self.assertLess(
            rel_cent_diff,
            0.06,
            f"Formant centroid drifted across SR: 48k={res_48['centroid']:.1f}, 16k={res_16['centroid']:.1f}",
        )

    def test_residual_match_eq_identity_cap_and_rms(self):
        sr = 48000
        filt = MinimumPhaseFormantFilter()
        dev = torch.device("cpu")

        # 1. Pre-filter is an exact pass-through
        x_pre = torch.linspace(-0.5, 0.5, 640, dtype=torch.float32)
        self.assertTrue(torch.equal(filt.apply_pre(x_pre), x_pre))

        # 2. Identity response when target_env == base_env (no double coloring)
        n_bins = 1025
        freqs = np.linspace(0.0, sr / 2.0, n_bins)
        base_env = 1.0 + 1.5 * np.exp(-0.5 * ((freqs - 650.0) / 180.0) ** 2) + 0.8 * np.exp(
            -0.5 * ((freqs - 2100.0) / 300.0) ** 2
        )
        base_json = json.dumps(base_env.tolist())
        filt.update_config(
            active=True,
            target_env=base_json,
            target_sr=sr,
            input_env=base_json,
            input_sr=sr,
            strength=1.0,
            pre_sr=16000,
            post_sr=sr,
            device=dev,
        )
        t = np.arange(4096, dtype=np.float32) / float(sr)
        sig = (
            0.25 * np.sin(2.0 * math.pi * 300.0 * t)
            + 0.20 * np.sin(2.0 * math.pi * 1200.0 * t)
            + 0.15 * np.sin(2.0 * math.pi * 3500.0 * t)
        ).astype(np.float32)
        out_id = torch.cat(
            [filt.apply_post(torch.from_numpy(sig[i : i + 1024])) for i in range(0, len(sig), 1024)]
        ).numpy()
        self.assertLess(float(np.max(np.abs(out_id - sig))), 1e-4)

        # 3. Extreme +/-20 dB gap is capped at <= 6 dB and rolled off at DC & ultrasonic edges
        extreme_tgt = np.ones_like(freqs)
        extreme_tgt += 9.0 * np.exp(-0.5 * ((freqs - 2200.0) / 250.0) ** 2)  # +20 dB
        extreme_tgt *= np.where(freqs < 55.0, 10.0, 1.0)
        extreme_tgt *= np.where(freqs > 14000.0, 10.0, 1.0)
        delta_extreme, _, _, max_db = compute_residual_match_eq_curve(
            extreme_tgt.tolist(), sr, np.ones_like(freqs).tolist(), sr, post_sr=sr, max_db=6.0
        )
        self.assertLessEqual(max_db, 6.05)
        f_grid = np.linspace(0.0, sr / 2.0, delta_extreme.shape[0])
        ln_to_db = 20.0 / math.log(10.0)
        self.assertLess(float(np.max(np.abs(delta_extreme[f_grid <= 55.0])) * ln_to_db), 0.05)
        self.assertLess(float(np.max(np.abs(delta_extreme[f_grid >= 10000.0])) * ln_to_db), 0.05)

        # 4. +4 dB high-shelf target tilt boosts high/low ratio & preserves overall RMS within +/-0.5 dB
        t_long = np.arange(16384, dtype=np.float32) / float(sr)
        speech_like = sum(
            (1.0 / k) * np.sin(2.0 * math.pi * (k * 200.0) * t_long) for k in range(1, 22)
        ).astype(np.float32)
        speech_like *= 0.25 / max(float(np.std(speech_like)), 1e-6)
        speech_env = analyze_voice_acoustics(speech_like, sr)["envelope"]
        speech_freqs = np.linspace(0.0, sr / 2.0, speech_env.shape[0])
        tilt_db = 4.0 * (1.0 / (1.0 + np.exp(-(speech_freqs - 1500.0) / 350.0)) - 0.5)
        tilt_tgt = speech_env * (10.0 ** (tilt_db / 20.0))
        speech_env_json = json.dumps(speech_env.tolist())
        filt.reset()
        filt.update_config(
            active=True,
            target_env=json.dumps(tilt_tgt.tolist()),
            target_sr=sr,
            input_env=speech_env_json,
            input_sr=sr,
            strength=1.0,
            pre_sr=16000,
            post_sr=sr,
            device=dev,
        )
        out_tilt = torch.cat(
            [
                filt.apply_post(torch.from_numpy(speech_like[i : i + 1024]))
                for i in range(0, len(speech_like), 1024)
            ]
        ).numpy()
        tail_in = speech_like[4096:]
        tail_out = out_tilt[4096:]
        rms_diff_db = abs(
            20.0
            * math.log10(
                max(float(np.sqrt(np.mean(tail_out ** 2))), 1e-8)
                / max(float(np.sqrt(np.mean(tail_in ** 2))), 1e-8)
            )
        )
        self.assertLess(rms_diff_db, 0.5, f"RMS drift too large: {rms_diff_db:.3f} dB")

        spec_in = np.abs(np.fft.rfft(tail_in * np.hanning(len(tail_in))))
        spec_out = np.abs(np.fft.rfft(tail_out * np.hanning(len(tail_out))))
        f_spec = np.fft.rfftfreq(len(tail_in), d=1.0 / sr)
        low_b = (f_spec >= 200.0) & (f_spec <= 800.0)
        high_b = (f_spec >= 2000.0) & (f_spec <= 4500.0)
        ratio_in = float(np.sum(spec_in[high_b] ** 2) / max(np.sum(spec_in[low_b] ** 2), 1e-12))
        ratio_out = float(np.sum(spec_out[high_b] ** 2) / max(np.sum(spec_out[low_b] ** 2), 1e-12))
        self.assertGreater(ratio_out, ratio_in * 1.15)

        # 5. Legacy vowel-dict envelope & mid-stream strength updates remain finite
        legacy_json = json.dumps(
            {"close": tilt_tgt.tolist(), "open": tilt_tgt.tolist(), "front": tilt_tgt.tolist()}
        )
        for s_val in (0.4, 0.85, 0.0):
            filt.update_config(
                active=True,
                target_env=legacy_json,
                target_sr=sr,
                input_env=base_json,
                input_sr=sr,
                strength=s_val,
                pre_sr=16000,
                post_sr=sr,
                device=dev,
            )
            chunk_out = filt.apply_post(torch.from_numpy(speech_like[:1024])).numpy()
            self.assertTrue(np.all(np.isfinite(chunk_out)))

    def test_match_eq_hf_cap_and_voicing_gate(self):
        sr = 48000
        n_bins = 1025
        freqs = np.linspace(0.0, sr / 2.0, n_bins)
        base_env = np.ones_like(freqs)
        extreme_tgt = (
            1.0
            + 9.0 * np.exp(-0.5 * ((freqs - 2200.0) / 250.0) ** 2)
            + 9.0 * np.exp(-0.5 * ((freqs - 6000.0) / 350.0) ** 2)
        )
        delta_hf, _, _, _ = compute_residual_match_eq_curve(
            extreme_tgt.tolist(),
            sr,
            base_env.tolist(),
            sr,
            post_sr=sr,
            max_db=6.0,
            hf_max_db=3.0,
            smooth_octaves=0.25,
        )
        f_grid = np.linspace(0.0, sr / 2.0, delta_hf.shape[0])
        ln_to_db = 20.0 / math.log(10.0)
        band_2k = (f_grid >= 1800.0) & (f_grid <= 2600.0)
        band_6k = (f_grid >= 5500.0) & (f_grid <= 6500.0)
        max_2k_db = float(np.max(np.abs(delta_hf[band_2k])) * ln_to_db)
        max_6k_db = float(np.max(np.abs(delta_hf[band_6k])) * ln_to_db)
        self.assertGreater(max_2k_db, 5.0)
        self.assertLessEqual(max_2k_db, 6.05)
        self.assertGreater(max_6k_db, 2.0)
        self.assertLessEqual(max_6k_db, 3.05)

        # Voicing gate: unvoiced chunks stay dry while voiced chunks receive full EQ
        t = np.arange(1024 * 20, dtype=np.float32) / float(sr)
        sig = (0.20 * np.sin(2.0 * math.pi * 350.0 * t) + 0.25 * np.sin(2.0 * math.pi * 3000.0 * t)).astype(
            np.float32
        )
        env_base = np.ones_like(freqs)
        tilt_db = 4.0 * (1.0 / (1.0 + np.exp(-(freqs - 1500.0) / 350.0)) - 0.5)
        env_tgt = env_base * (10.0 ** (tilt_db / 20.0))

        filt_gated = MinimumPhaseFormantFilter()
        filt_ref = MinimumPhaseFormantFilter()
        for f in (filt_gated, filt_ref):
            f.update_config(
                active=True,
                target_env=json.dumps(env_tgt.tolist()),
                target_sr=sr,
                input_env=json.dumps(env_base.tolist()),
                input_sr=sr,
                strength=1.0,
                pre_sr=16000,
                post_sr=sr,
                device=torch.device("cpu"),
            )

        out_gated_chunks = []
        out_ref_chunks = []
        for idx in range(20):
            s = idx * 1024
            chunk = torch.from_numpy(sig[s : s + 1024])
            vc = torch.zeros(4, dtype=torch.float32) if idx < 10 else torch.ones(4, dtype=torch.float32)
            og = filt_gated.apply_post(chunk, voicing_conf=vc).numpy()
            oref = filt_ref.apply_post(chunk, voicing_conf=None).numpy()
            self.assertTrue(np.all(np.isfinite(og)))
            out_gated_chunks.append(og)
            out_ref_chunks.append(oref)

        # Settled unvoiced chunk (idx=9) closely matches dry input
        dry_unvoiced = sig[9 * 1024 : 10 * 1024]
        self.assertLess(float(np.max(np.abs(out_gated_chunks[9] - dry_unvoiced))), 0.015)

        # Settled voiced chunk (idx=19) matches ungated reference and differs from dry input
        dry_voiced = sig[19 * 1024 : 20 * 1024]
        self.assertLess(float(np.max(np.abs(out_gated_chunks[19] - out_ref_chunks[19]))), 0.015)
        self.assertGreater(float(np.max(np.abs(out_gated_chunks[19] - dry_voiced))), 0.03)

    def test_refinegan_formant_shift_pitch_invariance(self):
        gen = _RefineGANGenerator(
            sample_rate=40000,
            upsample_rates=(10, 10, 2, 2),
            num_mels=16,
            gin_channels=0,
        )
        gen.eval()
        captured_f0 = []
        orig_m_source = gen.m_source

        class _SpySource(torch.nn.Module):
            def forward(self, f0_up):
                captured_f0.append(f0_up.detach().clone())
                return orig_m_source(f0_up)

        gen.m_source = _SpySource()

        mel = torch.randn(1, 16, 20, dtype=torch.float32)
        f0 = torch.full((1, 20), 200.0, dtype=torch.float32)

        with torch.no_grad():
            out_scaled = gen(mel, f0, g=None, n_res=25)
        self.assertEqual(out_scaled.shape[-1], 25 * gen.upp)
        self.assertAlmostEqual(float(captured_f0[-1].mean().item()), 200.0 * (20.0 / 25.0), delta=0.5)

        captured_f0.clear()
        with torch.no_grad():
            out_same = gen(mel, f0, g=None, n_res=20)
        self.assertEqual(out_same.shape[-1], 20 * gen.upp)
        self.assertAlmostEqual(float(captured_f0[-1].mean().item()), 200.0, delta=0.5)

        # Verify TorchScript compatibility after removing weight_norm
        gen.m_source = orig_m_source
        gen.remove_weight_norm()
        scripted = torch.jit.script(gen)
        with torch.no_grad():
            jit_out = scripted(mel, f0, None, 25)
        self.assertEqual(jit_out.shape[-1], 25 * gen.upp)

    def test_rvc_convert_offline_matches_streaming_shape(self):
        settings = VoiceChangerSettings()
        settings.inputSampleRate = 48000
        settings.outputSampleRate = 48000
        settings.crossFadeOverlapSize = 0.04
        settings.extraConvertSize = 0.1
        settings.serverReadChunkSize = 24

        slot = RVCModelSlot(samplingRate=48000, f0=True)
        rvc = RVCr2(slot, settings)
        recorded_calls = []

        mock_pipeline = MagicMock()
        mock_pipeline.last_f0_smoothed = 123.45

        def _fake_exec(
            sid,
            audio,
            pitch,
            pitchf,
            f0_up_key,
            index_rate,
            audio_feats_len,
            silence_front,
            embOutputLayer,
            useFinalProj,
            skip_head,
            return_length,
            protect,
            formant_shift=0.0,
            **_kwargs,
        ):
            recorded_calls.append(
                {
                    "audio_len": int(audio.shape[0]),
                    "pitch_len": int(pitch.shape[0]),
                    "pitchf_len": int(pitchf.shape[0]),
                    "feats_len": int(audio_feats_len),
                    "skip_head": int(skip_head),
                    "return_length": int(return_length),
                }
            )
            return torch.ones(return_length * 480, dtype=torch.float32, device=audio.device) * 0.25

        mock_pipeline.exec.side_effect = _fake_exec
        rvc.pipeline = mock_pipeline
        rvc.resampler_in = CausalPolyphaseResampler(48000, 16000)
        rvc.resampler_out = BypassResampler()
        rvc.realloc(3072, int(0.1 * 48000), int(0.04 * 48000), int(0.012 * 48000))
        rvc.convert_buffer.zero_()

        t = np.arange(72000, dtype=np.float32) / 48000.0  # 1.5 s @ 48 kHz
        audio_in = (0.3 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)

        out_np, out_sr = rvc.convert_offline(audio_in, 48000)
        self.assertEqual(out_sr, 48000)
        self.assertEqual(out_np.shape[0], 72000)
        self.assertGreater(len(recorded_calls), 0)

        for call_info in recorded_calls:
            self.assertEqual(call_info["audio_len"], rvc.convert_feature_size_16k * 160)
            self.assertEqual(call_info["pitch_len"], rvc.convert_feature_size_16k + 1)
            self.assertEqual(call_info["pitchf_len"], rvc.convert_feature_size_16k + 1)
            self.assertEqual(call_info["feats_len"], rvc.convert_feature_size_16k)
            self.assertEqual(call_info["skip_head"], rvc.skip_head)
            self.assertEqual(call_info["return_length"], rvc.return_length)

        # Live streaming state and buffers remain untouched
        self.assertEqual(float(rvc.convert_buffer.abs().max().item()), 0.0)
        self.assertEqual(mock_pipeline.last_f0_smoothed, 123.45)

    def test_pipeline_stabilize_f0_gap_bridging_and_median(self):
        # 1-frame interior gap -> geometric mean (default speech mode max_gap_frames=1)
        f0_1 = torch.tensor([200.0, 200.0, 0.0, 220.0, 220.0], dtype=torch.float32)
        out_1 = Pipeline._stabilize_f0(f0_1)
        self.assertAlmostEqual(float(out_1[2].item()), math.sqrt(200.0 * 220.0), places=3)

        # 2-frame and 3-frame interior gaps -> preserved as unvoiced in default speech mode
        f0_2 = torch.tensor([200.0, 200.0, 0.0, 0.0, 240.0, 240.0], dtype=torch.float32)
        out_2_speech = Pipeline._stabilize_f0(f0_2)
        self.assertTrue(torch.all(out_2_speech[2:4] == 0.0))

        # Singing mode bridges up to 2-frame gaps automatically (within 3.0 st threshold)
        f0_2_sing = torch.tensor([200.0, 200.0, 0.0, 0.0, 230.0, 230.0], dtype=torch.float32)
        out_2_sing = Pipeline._stabilize_f0(f0_2_sing, pitch_mode="singing")
        exp2_sing_a = math.exp((2.0 / 3.0) * math.log(200.0) + (1.0 / 3.0) * math.log(230.0))
        exp2_sing_b = math.exp((1.0 / 3.0) * math.log(200.0) + (2.0 / 3.0) * math.log(230.0))
        self.assertAlmostEqual(float(out_2_sing[2].item()), exp2_sing_a, places=3)
        self.assertAlmostEqual(float(out_2_sing[3].item()), exp2_sing_b, places=3)

        # Explicit max_gap_frames=3 still bridges 2-frame and 3-frame gaps
        exp2_a = math.exp((2.0 / 3.0) * math.log(200.0) + (1.0 / 3.0) * math.log(240.0))
        exp2_b = math.exp((1.0 / 3.0) * math.log(200.0) + (2.0 / 3.0) * math.log(240.0))
        out_2 = Pipeline._stabilize_f0(f0_2, max_gap_frames=3)
        self.assertAlmostEqual(float(out_2[2].item()), exp2_a, places=3)
        self.assertAlmostEqual(float(out_2[3].item()), exp2_b, places=3)

        f0_3 = torch.tensor([200.0, 200.0, 0.0, 0.0, 0.0, 240.0, 240.0], dtype=torch.float32)
        out_3_speech = Pipeline._stabilize_f0(f0_3)
        self.assertTrue(torch.all(out_3_speech[2:5] == 0.0))
        out_3 = Pipeline._stabilize_f0(f0_3, max_gap_frames=3)
        for idx, w in [(2, 0.25), (3, 0.50), (4, 0.75)]:
            expected = math.exp((1.0 - w) * math.log(200.0) + w * math.log(240.0))
            self.assertAlmostEqual(float(out_3[idx].item()), expected, places=3)

        # 4-frame interior gap -> remains unvoiced (0.0) even with max_gap_frames=3
        f0_4 = torch.tensor([200.0, 200.0, 0.0, 0.0, 0.0, 0.0, 220.0, 220.0], dtype=torch.float32)
        out_4 = Pipeline._stabilize_f0(f0_4, max_gap_frames=3)
        self.assertTrue(torch.all(out_4[2:6] == 0.0))

        # Gap with > 4 semitones pitch jump (e.g. 200 -> 0 -> 400 Hz) -> not bridged
        f0_jump = torch.tensor([200.0, 200.0, 0.0, 400.0, 400.0], dtype=torch.float32)
        out_jump = Pipeline._stabilize_f0(f0_jump)
        self.assertEqual(float(out_jump[2].item()), 0.0)

        # Leading/trailing unvoiced frames stay 0.0
        f0_edges = torch.tensor([0.0, 0.0, 210.0, 210.0, 0.0, 0.0], dtype=torch.float32)
        out_edges = Pipeline._stabilize_f0(f0_edges)
        self.assertTrue(torch.all(out_edges[:2] == 0.0))
        self.assertTrue(torch.all(out_edges[-2:] == 0.0))
        self.assertTrue(torch.all(out_edges[2:4] == 210.0))

        # Single-frame octave spike removed by 3-frame voiced median filter
        f0_spike = torch.tensor([220.0, 220.0, 440.0, 220.0, 220.0], dtype=torch.float32)
        out_spike = Pipeline._stabilize_f0(f0_spike)
        self.assertTrue(torch.allclose(out_spike, torch.full((5,), 220.0)))

        # Monotonic glide and V/UV boundary frames preserved
        f0_glide = torch.tensor([0.0, 200.0, 210.0, 220.0, 230.0, 0.0], dtype=torch.float32)
        out_glide = Pipeline._stabilize_f0(f0_glide)
        self.assertTrue(torch.allclose(out_glide, f0_glide))

    def test_rmvpe_fcpe_hysteresis_and_cross_chunk_continuity(self):
        # 1. Sustain band (conf between sustain=0.020 and onset=0.032) stays voiced when preceded by voiced frames
        f0_r = torch.tensor([220.0, 220.0, 222.0, 224.0, 225.0], dtype=torch.float32)
        conf_r = torch.tensor([0.20, 0.20, 0.029, 0.029, 0.20], dtype=torch.float32)
        f0_f = torch.tensor([220.0, 220.0, 222.0, 224.0, 225.0], dtype=torch.float32)
        conf_f = torch.tensor([0.05, 0.05, 0.0045, 0.0045, 0.05], dtype=torch.float32)

        fused_sustain = RMVPEFcpePitchExtractor.fuse_predictions(
            f0_r, conf_r, f0_f, conf_f, initial_prev_cent=0.0
        )
        self.assertTrue(torch.all(fused_sustain > 0.0))
        self.assertAlmostEqual(float(fused_sustain[2].item()), 222.0, delta=1.5)

        # 2. Same sustain-band confidence starting from silence (initial_prev_cent=0.0) is rejected
        f0_cold = torch.tensor([220.0, 222.0, 220.0, 220.0], dtype=torch.float32)
        conf_r_cold = torch.tensor([0.029, 0.029, 0.20, 0.20], dtype=torch.float32)
        conf_f_cold = torch.tensor([0.0045, 0.0045, 0.05, 0.05], dtype=torch.float32)

        fused_cold = RMVPEFcpePitchExtractor.fuse_predictions(
            f0_cold, conf_r_cold, f0_cold, conf_f_cold, initial_prev_cent=0.0
        )
        self.assertEqual(float(fused_cold[0].item()), 0.0)
        self.assertEqual(float(fused_cold[1].item()), 0.0)
        self.assertGreater(float(fused_cold[2].item()), 200.0)

        # 3. Passing initial_prev_cent from a prior chunk allows frame 0 in sustain band to stay voiced
        prev_cent_220 = 1200.0 * math.log2(220.0 / 10.0)
        fused_cont = RMVPEFcpePitchExtractor.fuse_predictions(
            f0_cold, conf_r_cold, f0_cold, conf_f_cold, initial_prev_cent=prev_cent_220
        )
        self.assertGreater(float(fused_cont[0].item()), 210.0)
        self.assertGreater(float(fused_cont[1].item()), 210.0)

        # 4. Large octave divergence still hard-switches via causal continuity (never averages to ~330 Hz)
        f0_r_oct = torch.tensor([220.0, 220.0, 440.0, 220.0], dtype=torch.float32)
        conf_r_oct = torch.tensor([0.20, 0.20, 0.15, 0.20], dtype=torch.float32)
        f0_f_oct = torch.tensor([220.0, 220.0, 220.0, 220.0], dtype=torch.float32)
        conf_f_oct = torch.tensor([0.05, 0.05, 0.05, 0.05], dtype=torch.float32)

        fused_oct = RMVPEFcpePitchExtractor.fuse_predictions(
            f0_r_oct, conf_r_oct, f0_f_oct, conf_f_oct, initial_prev_cent=0.0
        )
        self.assertLess(abs(float(fused_oct[2].item()) - 220.0), 15.0)

    def test_rmvpe_fcpe_fast_path_length_align_and_tail_cent(self):
        # 1. Empty tensor handling
        empty = torch.empty(0, dtype=torch.float32)
        out_empty, cent_empty = RMVPEFcpePitchExtractor._fuse_predictions_np(
            empty, empty, empty, empty
        )
        self.assertEqual(out_empty.shape, (0,))
        self.assertEqual(out_empty.dtype, np.float32)
        self.assertEqual(cent_empty, 0.0)
        out_empty_t = RMVPEFcpePitchExtractor.fuse_predictions(empty, empty, empty, empty)
        self.assertEqual(out_empty_t.shape, (0,))
        self.assertEqual(out_empty_t.dtype, torch.float32)

        # 2. Fast path: all frames agree with high confidence (no arbitration triggered)
        f0_r = torch.tensor([200.0, 210.0, 220.0, 230.0, 240.0], dtype=torch.float32)
        conf_r = torch.full((5,), 0.25, dtype=torch.float32)
        f0_f = torch.tensor([201.0, 211.0, 221.0, 231.0, 241.0], dtype=torch.float32)
        conf_f = torch.full((5,), 0.08, dtype=torch.float32)

        f0_np, tail_cent = RMVPEFcpePitchExtractor._fuse_predictions_np(
            f0_r, conf_r, f0_f, conf_f, initial_prev_cent=0.0
        )
        self.assertEqual(f0_np.dtype, np.float32)
        self.assertTrue(np.all((f0_np >= 200.0) & (f0_np <= 241.5)))
        expected_tail_cent = 1200.0 * math.log2(float(f0_np[-1]) / 10.0)
        self.assertAlmostEqual(tail_cent, expected_tail_cent, places=4)

        f0_t = RMVPEFcpePitchExtractor.fuse_predictions(f0_r, conf_r, f0_f, conf_f)
        self.assertEqual(f0_t.dtype, torch.float32)
        self.assertTrue(torch.allclose(f0_t, torch.from_numpy(f0_np)))

        # 3. Mismatched FCPE length (< T and > T)
        f0_f_short = torch.tensor([200.0, 210.0, 220.0], dtype=torch.float32)
        conf_f_short = torch.full((3,), 0.08, dtype=torch.float32)
        out_short = RMVPEFcpePitchExtractor.fuse_predictions(f0_r, conf_r, f0_f_short, conf_f_short)
        self.assertEqual(out_short.shape, (5,))
        self.assertTrue(torch.all(out_short > 0.0))

        f0_f_long = torch.tensor([201.0, 211.0, 221.0, 231.0, 241.0, 251.0, 261.0], dtype=torch.float32)
        conf_f_long = torch.full((7,), 0.08, dtype=torch.float32)
        out_long = RMVPEFcpePitchExtractor.fuse_predictions(f0_r, conf_r, f0_f_long, conf_f_long)
        self.assertEqual(out_long.shape, (5,))
        self.assertTrue(torch.allclose(out_long, f0_t))

        # 4. Single-model voiced + trailing silence updates tail_cent from last voiced frame within tail
        f0_r_tail = torch.tensor([220.0, 220.0, 0.0, 0.0], dtype=torch.float32)
        conf_r_tail = torch.tensor([0.20, 0.20, 0.0, 0.0], dtype=torch.float32)
        f0_f_tail = torch.tensor([220.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        conf_f_tail = torch.tensor([0.05, 0.0, 0.0, 0.0], dtype=torch.float32)
        f0_np_tail, cent_tail = RMVPEFcpePitchExtractor._fuse_predictions_np(
            f0_r_tail, conf_r_tail, f0_f_tail, conf_f_tail
        )
        self.assertGreater(float(f0_np_tail[1]), 210.0)
        self.assertEqual(float(f0_np_tail[2]), 0.0)
        self.assertAlmostEqual(cent_tail, 1200.0 * math.log2(float(f0_np_tail[1]) / 10.0), places=4)

    def test_rmvpe_fcpe_tail_single_fcpe_and_glide_sustain(self):
        # 1. Tail frames where RMVPE drops to 0 and only FCPE stays voiced (conf=0.007) with natural glide remain voiced
        f0_r = torch.tensor([220.0, 220.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        conf_r = torch.tensor([0.20, 0.20, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        f0_f = torch.tensor([220.0, 220.0, 220.0, 210.0, 198.0, 188.0], dtype=torch.float32)
        conf_f = torch.tensor([0.05, 0.05, 0.007, 0.007, 0.007, 0.007], dtype=torch.float32)

        fused_tail = RMVPEFcpePitchExtractor.fuse_predictions(
            f0_r, conf_r, f0_f, conf_f, initial_prev_cent=0.0
        )
        self.assertTrue(torch.all(fused_tail > 0.0))
        self.assertAlmostEqual(float(fused_tail[-1].item()), 188.0, delta=1.5)

        # 2. Tail frame where only FCPE is in sustain band (conf=0.0055) after voiced speech stays voiced
        f0_r_sus = torch.tensor([220.0, 220.0, 0.0], dtype=torch.float32)
        conf_r_sus = torch.tensor([0.20, 0.20, 0.0], dtype=torch.float32)
        f0_f_sus = torch.tensor([220.0, 220.0, 212.0], dtype=torch.float32)
        conf_f_sus = torch.tensor([0.05, 0.05, 0.0055], dtype=torch.float32)

        fused_sus = RMVPEFcpePitchExtractor.fuse_predictions(
            f0_r_sus, conf_r_sus, f0_f_sus, conf_f_sus, initial_prev_cent=0.0
        )
        self.assertGreater(float(fused_sus[2].item()), 200.0)

        # 3. Cold-start single-model weak FCPE (conf=0.007 from silence) is still rejected
        f0_r_cold = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)
        conf_r_cold = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)
        f0_f_cold = torch.tensor([220.0, 220.0, 220.0], dtype=torch.float32)
        conf_f_cold = torch.tensor([0.007, 0.007, 0.007], dtype=torch.float32)

        fused_cold = RMVPEFcpePitchExtractor.fuse_predictions(
            f0_r_cold, conf_r_cold, f0_f_cold, conf_f_cold, initial_prev_cent=0.0
        )
        self.assertTrue(torch.all(fused_cold == 0.0))

        # 4. Single-model octave jump during voiced speech (220 -> 440 Hz with conf_f=0.007) is rejected
        f0_r_jump = torch.tensor([220.0, 220.0, 0.0], dtype=torch.float32)
        conf_r_jump = torch.tensor([0.20, 0.20, 0.0], dtype=torch.float32)
        f0_f_jump = torch.tensor([220.0, 220.0, 440.0], dtype=torch.float32)
        conf_f_jump = torch.tensor([0.05, 0.05, 0.007], dtype=torch.float32)

        fused_jump = RMVPEFcpePitchExtractor.fuse_predictions(
            f0_r_jump, conf_r_jump, f0_f_jump, conf_f_jump, initial_prev_cent=0.0
        )
        self.assertEqual(float(fused_jump[2].item()), 0.0)

    def test_protect_setting_persists_across_initialize_and_restart(self):
        import tempfile
        from voice_changer.VoiceChangerManager import VoiceChangerManager

        slot_info = RVCModelSlot(
            modelId="0",
            voiceChangerType="RVC",
            defaultTune=4.0,
            defaultFormantShift=1.2,
            defaultIndexRatio=0.6,
            defaultProtect=0.5,
        )

        def _make_stub_manager(settings_obj: VoiceChangerSettings) -> VoiceChangerManager:
            mgr = VoiceChangerManager.__new__(VoiceChangerManager)
            mgr.settings = settings_obj
            mgr.device_manager = DeviceManager.get_instance()
            mgr.modelSlotManager = MagicMock()
            mgr.modelSlotManager.get_slot_info.return_value = slot_info
            mgr.vc = MagicMock()
            mgr.vc.get_type.return_value = "RVC"
            mgr.vc.vcmodel = None
            mgr.server_audio = MagicMock()
            mgr.audio_effects_manager = None
            mgr.audio_mixer = None
            mgr.emitToFuncs = []
            mgr.progressEmitFuncs = []
            mgr.get_info = MagicMock(return_value={})
            return mgr

        with tempfile.TemporaryDirectory() as tmpdir:
            stored_path = Path(tmpdir) / "stored_setting.json"
            with patch("voice_changer.VoiceChangerManager.STORED_SETTING_FILE", str(stored_path)):
                # 1. Updating protect stores it in settings and persists it to stored_setting.json
                settings = VoiceChangerSettings()
                mgr = _make_stub_manager(settings)
                mgr.update_settings("protect", "0.25")
                self.assertAlmostEqual(mgr.settings.protect, 0.25, places=6)
                with open(stored_path, "r", encoding="utf-8") as f:
                    saved_data = json.load(f)
                self.assertAlmostEqual(float(saved_data["protect"]), 0.25, places=6)

                # 2. Initializing a model updates per-model defaults without overwriting protect
                mgr.initialize("0")
                self.assertAlmostEqual(mgr.settings.tran, 4.0, places=6)
                self.assertAlmostEqual(mgr.settings.formantShift, 1.2, places=6)
                self.assertAlmostEqual(mgr.settings.indexRatio, 0.6, places=6)
                self.assertAlmostEqual(mgr.settings.protect, 0.25, places=6)

                # 3. Simulated server restart reloads stored_setting.json and runs initialize("0")
                restarted_settings = VoiceChangerSettings()
                with open(stored_path, "r", encoding="utf-8") as f:
                    restarted_settings.set_properties(json.load(f))
                restarted_mgr = _make_stub_manager(restarted_settings)
                restarted_mgr.initialize("0")
                self.assertAlmostEqual(restarted_mgr.settings.protect, 0.25, places=6)

                # 4. get_model_current() only exposes per-model defaults, not defaultProtect
                rvc = RVCr2.__new__(RVCr2)
                rvc.pipeline = None
                rvc.settings = restarted_settings
                self.assertEqual(
                    [item["key"] for item in rvc.get_model_current()],
                    ["defaultTune", "defaultIndexRatio", "defaultFormantShift"],
                )

    def test_server_aec_delay_erle_double_talk_and_chunk_sizes(self):
        from voice_changer.common.ServerAEC import ServerAEC

        sr = 48000
        n_total = int(sr * 3.0)
        t = np.arange(n_total, dtype=np.float32) / sr
        rng = np.random.default_rng(123)

        # Colored speech-like far-end playback reference with amplitude modulation
        ref = np.convolve(
            rng.standard_normal(n_total).astype(np.float32),
            np.ones(16, dtype=np.float32) / 16.0,
        )[:n_total] * 0.4
        ref *= (0.2 + 0.8 * np.maximum(0.0, np.sin(2.0 * np.pi * 3.0 * t))).astype(np.float32)

        # Synthetic room impulse response with 115ms speaker+air bulk delay
        rir = np.zeros(800, dtype=np.float32)
        rir[0] = 1.2
        rir[160] = -0.45
        rir[450] = 0.2
        delay = int(0.115 * sr)
        echo_raw = np.convolve(ref, rir)[:n_total]
        echo = np.concatenate([np.zeros(delay, dtype=np.float32), echo_raw[: n_total - delay]])

        # Double-talk voiced near-end speech burst in [1.5s, 2.2s]
        near = np.zeros(n_total, dtype=np.float32)
        dt_mask = (t >= 1.5) & (t <= 2.2)
        near[dt_mask] = (
            0.22 * np.sin(2.0 * np.pi * 260.0 * t[dt_mask])
            + 0.14 * np.sin(2.0 * np.pi * 520.0 * t[dt_mask])
        ).astype(np.float32)
        mic = (echo + near).astype(np.float32)

        def _best_lag_corr(a: np.ndarray, b: np.ndarray, max_lag: int = 1800) -> float:
            return max(
                float(np.corrcoef(a[:-k] if k > 0 else a, b[k:])[0, 1])
                for k in range(0, max_lag, 5)
            )

        for bs in (128, 2048, 5645, 24576):
            aec = ServerAEC(sr, echo_cancellation=True, noise_suppression=True)
            self.assertEqual(aec.backend, "webrtc")
            out = np.empty_like(mic)
            for i in range(0, n_total, bs):
                end = min(n_total, i + bs)
                chunk_out = aec.process(mic[i:end], ref[i:end])
                self.assertEqual(chunk_out.shape[0], end - i)
                out[i:end] = chunk_out
            self.assertFalse(np.any(np.isnan(out)))

            echo_only = (t >= 0.8) & (t <= 1.4)
            post_dt = (t >= 2.4) & (t <= 2.95)
            erle_pre = 10.0 * np.log10(
                np.mean(echo[echo_only] ** 2) / (np.mean(out[echo_only] ** 2) + 1e-12)
            )
            erle_post = 10.0 * np.log10(
                np.mean(echo[post_dt] ** 2) / (np.mean(out[post_dt] ** 2) + 1e-12)
            )
            dt_corr = _best_lag_corr(near[dt_mask], out[dt_mask])

            self.assertGreater(erle_pre, 25.0)
            self.assertGreater(erle_post, 25.0)
            self.assertGreater(dt_corr, 0.85)

        # Silent reference preserves near-end voiced signal (accounting for ~18.7ms QMF+FIFO shift)
        aec_silent = ServerAEC(sr, echo_cancellation=True, noise_suppression=False)
        clean_in = (0.3 * np.sin(2.0 * np.pi * 300.0 * t[:16384])).astype(np.float32)
        silent_out = aec_silent.process(clean_in, np.zeros_like(clean_in))
        self.assertGreater(_best_lag_corr(clean_in[2400:], silent_out[2400:]), 0.99)
        rms_in = float(np.sqrt(np.mean(clean_in[2400:] ** 2)))
        rms_out = float(np.sqrt(np.mean(silent_out[2400:] ** 2)))
        self.assertGreater(rms_out / rms_in, 0.90)

    def test_server_audio_echo_cancel_lifecycle_and_worker(self):
        settings = VoiceChangerSettings()
        self.assertFalse(settings.echoCancel)
        self.assertFalse(settings.noiseSuppression)
        self.assertFalse(settings.noiseSuppression2)
        settings.echoCancel = "true"
        settings.noiseSuppression = "1"
        settings.noiseSuppression2 = "1"
        self.assertTrue(settings.echoCancel)
        self.assertTrue(settings.noiseSuppression)
        self.assertTrue(settings.noiseSuppression2)
        settings.echoCancel = "0"
        settings.noiseSuppression = "false"
        settings.noiseSuppression2 = "off"
        self.assertFalse(settings.echoCancel)
        self.assertFalse(settings.noiseSuppression)
        self.assertFalse(settings.noiseSuppression2)
        self.assertEqual(settings.noiseSuppression2Strength, "medium")
        settings.noiseSuppression2Strength = "STRONG"
        self.assertEqual(settings.noiseSuppression2Strength, "strong")
        settings.noiseSuppression2Strength = "weak"
        self.assertEqual(settings.noiseSuppression2Strength, "weak")
        settings.noiseSuppression2Strength = "invalid_level"
        self.assertEqual(settings.noiseSuppression2Strength, "medium")

        sa = ServerAudio(MagicMock(), settings)
        sa.running = True
        sa._out_sr = 48000
        sa._block_frame = 2048
        sa._worker_in_buf = np.zeros(2048, dtype=np.float32)

        mock_comm = MagicMock()
        mock_comm.is_running = True
        mock_comm.os_aec_active = True
        mock_comm.os_ns_active = True
        mock_comm.start.return_value = True

        mock_dfn3 = MagicMock()
        mock_dfn3.available = True
        mock_dfn3.sample_rate = 48000
        mock_dfn3.strength = "medium"
        mock_dfn3.process.side_effect = lambda x: x * 0.5

        with (
            patch("voice_changer.Local.ServerAudio.WasapiCommCapture", return_value=mock_comm) as mock_comm_cls,
            patch("voice_changer.Local.ServerAudio.ServerDFN3", return_value=mock_dfn3),
            patch("voice_changer.Local.ServerAudio.sd.OutputStream") as mock_out_stream,
            patch("voice_changer.Local.ServerAudio.sd.Stream") as mock_duplex_stream,
        ):
            # 1. Windows Communications capture mode opens OutputStream with audio_output_only_callback
            sa._open_primary_stream(2048, 1, 1, None, None, 0, 1, 48000, True)
            mock_out_stream.assert_called_once()
            self.assertEqual(
                mock_out_stream.call_args.kwargs["callback"],
                sa.audio_output_only_callback,
            )
            mock_duplex_stream.assert_not_called()

            # Non-Comm mode falls back to duplex sd.Stream
            sa._open_primary_stream(2048, 1, 1, None, None, 0, 1, 48000, False)
            mock_duplex_stream.assert_called_once()

            try:
                # 2. echoCancel=True starts WasapiCommCapture via _start_worker_and_rings
                sa.running = True
                settings.echoCancel = True
                comm_active = sa._start_worker_and_rings(
                    2048,
                    False,
                    sample_rate=48000,
                    input_device_name="Mic 1",
                    use_win_comm_aec=True,
                )
                self.assertTrue(comm_active)
                mock_comm_cls.assert_called_once()
                mock_comm.start.assert_called_once()
                self.assertIs(sa._comm_capture, mock_comm)
                self.assertIsNone(sa._ns_processor)
                self.assertIsNone(sa._dfn3)

                # 3. noiseSuppression=True updates Windows DEEP_NS when OS APO is active without stacking WebRTC NS1
                settings.noiseSuppression = True
                sa.update_settings("noiseSuppression", True, False)
                mock_comm.set_deep_noise_suppression.assert_called_with(True)
                self.assertIsNone(sa._ns_processor)

                # 4. noiseSuppression2=True activates streaming ServerDFN3 and syncs strength in-place
                settings.noiseSuppression2 = True
                sa.update_settings("noiseSuppression2", True, False)
                self.assertIs(sa._dfn3, mock_dfn3)
                settings.noiseSuppression2Strength = "weak"
                sa.update_settings("noiseSuppression2Strength", "weak", "medium")
                mock_dfn3.set_strength.assert_called_with("weak")
                sa._worker_in_buf[:] = 0.4
                sa._apply_input_processing(sa._worker_in_buf)
                mock_dfn3.process.assert_called_once()
                self.assertAlmostEqual(float(sa._worker_in_buf[0]), 0.2, places=5)

                # 5. Disabling noiseSuppression2 clears DFN3
                settings.noiseSuppression2 = False
                sa.update_settings("noiseSuppression2", False, True)
                self.assertIsNone(sa._dfn3)

                # 6. Virtual device without OS APO falls back to WebRTC NS1 even while Comm capture runs
                mock_comm.os_aec_active = False
                mock_comm.os_ns_active = False
                sa._sync_audio_processing_state(True)
                self.assertIsNotNone(sa._ns_processor)
                self.assertFalse(sa._ns_processor.echo_cancellation)
                self.assertTrue(sa._ns_processor.noise_suppression)

                # 7. Toggling echoCancel off while running restarts via sa.start()
                with patch.object(sa, "start") as mock_restart:
                    settings.echoCancel = False
                    sa.update_settings("echoCancel", False, True)
                    mock_restart.assert_called_once()

                # 8. stop() tears down Comm capture and input processors
                sa.stop()
                mock_comm.stop.assert_called_once()
                self.assertIsNone(sa._comm_capture)
                self.assertIsNone(sa._ns_processor)
                self.assertIsNone(sa._dfn3)

                # 9. Starting with use_win_comm_aec=False uses standalone WebRTC NS1; toggling off clears it
                settings.noiseSuppression = True
                sa.running = True
                comm_active2 = sa._start_worker_and_rings(
                    2048,
                    False,
                    sample_rate=48000,
                    input_device_name="Mic 1",
                    use_win_comm_aec=False,
                )
                self.assertFalse(comm_active2)
                self.assertIsNone(sa._comm_capture)
                self.assertIsNotNone(sa._ns_processor)
                self.assertFalse(sa._ns_processor.echo_cancellation)
                self.assertTrue(sa._ns_processor.noise_suppression)

                settings.noiseSuppression = False
                sa.update_settings("noiseSuppression", False, True)
                self.assertIsNone(sa._ns_processor)
            finally:
                sa.stop()

    def test_server_aec_48k_and_44k_noise_suppression_quality(self):
        from voice_changer.common.ServerAEC import ServerAEC

        rng = np.random.default_rng(7)

        def _measure_ns_suppression_db(sr: int, aec_on: bool) -> float:
            n = sr * 3
            noise = rng.standard_normal(n).astype(np.float32)
            noise = (noise / np.sqrt(np.mean(noise ** 2)) * 0.0316).astype(np.float32)  # -30 dBFS
            aec = ServerAEC(sr, echo_cancellation=aec_on, noise_suppression=True, ns_level=2)
            out = np.empty_like(noise)
            bs = 2048
            z = np.zeros(bs, dtype=np.float32)
            for i in range(0, n, bs):
                end = min(n, i + bs)
                out[i:end] = aec.process(noise[i:end], z[: end - i] if aec_on else None)
            seg_in = noise[int(1.5 * sr) :]
            seg_out = out[int(1.5 * sr) :]
            return 10.0 * math.log10(
                (float(np.mean(seg_in ** 2)) + 1e-12) / (float(np.mean(seg_out ** 2)) + 1e-12)
            )

        self.assertGreater(_measure_ns_suppression_db(48000, aec_on=False), 15.0)
        self.assertGreater(_measure_ns_suppression_db(48000, aec_on=True), 15.0)
        self.assertGreater(_measure_ns_suppression_db(44100, aec_on=False), 15.0)

        # Clean 440 Hz tone at 48 kHz must remain distortion-free (no 100 Hz modulation sidebands)
        sr = 48000
        t = np.arange(sr * 2, dtype=np.float32) / sr
        sine = (0.3 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
        for aec_on in (False, True):
            aec = ServerAEC(sr, echo_cancellation=aec_on, noise_suppression=True, ns_level=2)
            out = np.empty_like(sine)
            z = np.zeros(2048, dtype=np.float32)
            for i in range(0, len(sine), 2048):
                end = min(len(sine), i + 2048)
                out[i:end] = aec.process(sine[i:end], z[: end - i] if aec_on else None)
            seg = out[sr:]
            win = np.hanning(len(seg))
            spec = np.abs(np.fft.rfft(seg * win))
            freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
            f0_mask = (freqs >= 435.0) & (freqs <= 445.0)
            sinad_db = 10.0 * math.log10(
                float(np.sum(spec[f0_mask] ** 2)) / (float(np.sum(spec[~f0_mask] ** 2)) + 1e-12)
            )
            self.assertGreater(sinad_db, 50.0, f"SINAD too low for aec_on={aec_on}: {sinad_db:.2f} dB")

        # 70 Hz HPF + NS attenuates 50 Hz hum strongly when echo_cancellation=False
        hum = (0.25 * np.sin(2.0 * math.pi * 50.0 * t)).astype(np.float32)
        aec_hpf = ServerAEC(sr, echo_cancellation=False, noise_suppression=True, ns_level=2)
        out_hum = aec_hpf.process(hum, None)
        hum_atten_db = 10.0 * math.log10(
            float(np.mean(hum[sr:] ** 2)) / (float(np.mean(out_hum[sr:] ** 2)) + 1e-12)
        )
        self.assertGreater(hum_atten_db, 15.0)

    def test_wasapi_loopback_causal_alignment_and_resampler(self):
        from voice_changer.common.ServerAEC import NumpyCausalPolyphaseResampler, ServerAEC
        from voice_changer.Local.WasapiLoopback import WasapiLoopbackCapture

        # 1. Polyphase resampler accuracy and exact sample counts across 10ms chunks
        for src_sr, dst_sr in ((44100, 48000), (96000, 48000)):
            resamp = NumpyCausalPolyphaseResampler(src_sr, dst_sr)
            t = np.arange(src_sr, dtype=np.float32) / float(src_sr)
            sig = (0.4 * np.sin(2.0 * math.pi * 1000.0 * t)).astype(np.float32)
            step = src_sr // 100
            outs = [resamp.process(sig[i : i + step]) for i in range(0, src_sr, step)]
            y = np.concatenate(outs)
            self.assertEqual(y.shape[0], dst_sr)
            seg = y[dst_sr // 4 : (3 * dst_sr) // 4]
            win = np.hanning(len(seg))
            spec = np.abs(np.fft.rfft(seg * win))
            freqs = np.fft.rfftfreq(len(seg), 1.0 / dst_sr)
            m = (freqs >= 990.0) & (freqs <= 1010.0)
            sinad = 10.0 * math.log10(float(np.sum(spec[m] ** 2)) / (float(np.sum(spec[~m] ** 2)) + 1e-12))
            self.assertGreater(sinad, 70.0)

        # 2. Underrun recovery tracks debt without injecting a 60ms zero-hole into ring
        cap = WasapiLoopbackCapture(48000)
        ring = cap._ensure_ring()
        cap._running = True
        cap._thread = MagicMock(is_alive=lambda: True)
        ring.write(np.arange(1, 501, dtype=np.float32))
        out_u = cap.read_chunk(1024)
        self.assertTrue(np.allclose(out_u[:500], np.arange(1, 501, dtype=np.float32)))
        self.assertTrue(np.all(out_u[500:] == 0.0))
        self.assertEqual(ring.available(), 0)
        self.assertEqual(cap._underrun_debt, 524)

        ring.write(np.arange(1000, 2524, dtype=np.float32))
        out_next = cap.read_chunk(1000)
        self.assertTrue(np.allclose(out_next, np.arange(1524, 2524, dtype=np.float32)))
        self.assertEqual(cap._underrun_debt, 0)

        # 3. Wall-clock simulation with 50ms loopback pre-start and +33ms real acoustic+driver delay
        sr = 48000
        ms = sr // 1000
        block_frame = 2048
        sim_ms = 3200
        n_total = sim_ms * ms
        t = np.arange(n_total, dtype=np.float32) / float(sr)
        f0 = 150.0 + 60.0 * np.sin(2.0 * np.pi * 1.3 * t) + 30.0 * np.sin(2.0 * np.pi * 3.7 * t)
        ph = 2.0 * np.pi * np.cumsum(f0) / float(sr)
        far_src = (
            (0.35 * np.sin(ph) + 0.25 * np.sin(2.0 * ph) + 0.20 * np.sin(3.0 * ph))
            * ((0.5 + 0.5 * np.sin(2.0 * np.pi * 2.5 * t)) ** 2)
            * 0.6
        ).astype(np.float32)

        l_loop = 10 * ms
        l_echo = 43 * ms  # +33ms true delay relative to loopback packet arrival
        startup_gap_ms = 50

        sim_cap = WasapiLoopbackCapture(sr)
        sim_ring = sim_cap._ensure_ring()
        sim_cap._running = True
        sim_cap._thread = MagicMock(is_alive=lambda: True)
        aec = ServerAEC(sr, echo_cancellation=True, noise_suppression=False)

        # Pre-accumulate 50ms of loopback audio before streaming starts
        for t_ms in range(startup_gap_ms):
            s0 = t_ms * ms - l_loop
            pkt = np.zeros(ms, dtype=np.float32)
            if s0 >= 0:
                pkt[:] = far_src[s0 : s0 + ms]
            sim_ring.write(pkt)

        # Trim stale startup loopback backlog, keeping 20ms so mic echo remains causal (+13ms)
        sim_cap.flush_to_latest(20 * ms)

        mic_acc = []
        out_acc = []
        cb_accum = 0
        cb_indata = np.zeros((block_frame, 1), dtype=np.float32)
        r_blk = np.zeros(block_frame, dtype=np.float32)

        for t_ms in range(startup_gap_ms, sim_ms):
            lb_s = t_ms * ms - l_loop
            sim_ring.write(far_src[lb_s : lb_s + ms] if lb_s >= 0 else np.zeros(ms, dtype=np.float32))

            echo_s = t_ms * ms - l_echo
            mic_ms = far_src[echo_s : echo_s + ms] * 0.5 if echo_s >= 0 else np.zeros(ms, dtype=np.float32)
            for idx_s in range(ms):
                cb_indata[cb_accum, 0] = mic_ms[idx_s]
                cb_accum += 1
                if cb_accum == block_frame:
                    cb_accum = 0
                    m_blk = cb_indata[:, 0].copy()
                    sim_cap.read_chunk(block_frame, out_buf=r_blk)
                    mic_acc.append(m_blk)
                    proc = aec.process(m_blk, r_blk)
                    out_acc.append(proc)

        mic_all = np.concatenate(mic_acc)
        out_all = np.concatenate(out_acc)
        tail = slice(int(1.2 * sr), len(out_all))
        erle_db = 10.0 * math.log10(
            (float(np.mean(mic_all[tail] ** 2)) + 1e-12)
            / (float(np.mean(out_all[tail] ** 2)) + 1e-12)
        )
        self.assertGreater(erle_db, 25.0, f"Real-time causal loop ERLE too low: {erle_db:.2f} dB")

    def test_server_audio_post_aec_gain_and_backlog_ref_lockstep(self):
        settings = VoiceChangerSettings()
        settings.echoCancel = False
        settings.noiseSuppression = True
        settings.noiseSuppression2 = True
        settings.serverInputAudioGain = 2.0
        block_frame = 512

        sa = ServerAudio(MagicMock(), settings)
        sa._out_sr = 48000
        sa._block_frame = block_frame
        sa.in_ring = Float32RingBuffer(block_frame * 8)
        sa.out_ring = Float32RingBuffer(block_frame * 8)
        sa._worker_in_buf = np.zeros(block_frame, dtype=np.float32)
        sa._worker_skip_buf = np.zeros(block_frame, dtype=np.float32)
        sa._last_diag_log_ts = -10.0

        seen_ns_vals = []
        seen_dfn3_vals = []
        audio_peaks = []
        skip_peaks = []

        stub_ns = MagicMock()
        stub_ns.backend = "webrtc"
        stub_ns.sample_rate = 48000
        stub_ns.echo_cancellation = False
        stub_ns.noise_suppression = True

        def _fake_ns_process(mic, ref):
            seen_ns_vals.append(float(mic[0]))
            return mic.copy()

        stub_ns.process.side_effect = _fake_ns_process

        stub_dfn3 = MagicMock()
        stub_dfn3.available = True

        def _fake_dfn3_process(mic):
            seen_dfn3_vals.append(float(mic[0]))
            return mic.copy()

        stub_dfn3.process.side_effect = _fake_dfn3_process

        sa._ns_processor = stub_ns
        sa._dfn3 = stub_dfn3

        for tag in (0.1, 0.2, 0.3):
            sa._on_comm_input_frames(np.full(block_frame, tag, dtype=np.float32))

        def _on_skip(buf):
            skip_peaks.append(float(buf[0]))
            return np.zeros_like(buf), 0.0, [0.0, 0.0, 0.0], None

        def _on_audio(buf):
            audio_peaks.append(float(buf[0]))
            return buf.copy(), 0.2, [0.0, 0.01, 0.0], None

        def _emit_to(_vol, _perf, _err):
            sa._stop_event.set()

        sa.callbacks.on_skip_audio = _on_skip
        sa.callbacks.on_audio = _on_audio
        sa.callbacks.emit_to = _emit_to

        sa._stop_event.clear()
        sa._in_event.set()
        with self.assertLogs("voice_changer.Local.ServerAudio", level="WARNING"):
            sa._inference_worker_loop()

        # NS1 & DFN3 see un-gained raw mic values in chronological order; gain (2.0x) applies AFTER denoisers
        self.assertEqual([round(x, 4) for x in seen_ns_vals], [0.1, 0.2, 0.3])
        self.assertEqual([round(x, 4) for x in seen_dfn3_vals], [0.1, 0.2, 0.3])
        self.assertEqual([round(x, 4) for x in skip_peaks], [0.2, 0.4])
        self.assertEqual([round(x, 4) for x in audio_peaks], [0.6])

        # Live settings toggles: echoCancel triggers stream restart, NS1/NS2 sync in-place without restart
        sa2 = ServerAudio(MagicMock(), VoiceChangerSettings())
        sa2.running = True
        sa2._out_sr = 48000
        sa2._block_frame = 2048
        with (
            patch.object(sa2, "start") as mock_start,
            patch.object(sa2, "_sync_audio_processing_state") as mock_sync,
        ):
            sa2.settings.noiseSuppression = True
            sa2.update_settings("noiseSuppression", True, False)
            sa2.settings.noiseSuppression2 = True
            sa2.update_settings("noiseSuppression2", True, False)
            sa2.settings.noiseSuppression2Strength = "strong"
            sa2.update_settings("noiseSuppression2Strength", "strong", "medium")
            mock_start.assert_not_called()
            self.assertEqual(mock_sync.call_count, 3)

            sa2.settings.echoCancel = True
            sa2.update_settings("echoCancel", True, False)
            mock_start.assert_called_once()

    def test_server_dfn3_streaming_denoising_and_sample_rates(self):
        import time
        from voice_changer.common.ServerDFN3 import ServerDFN3

        for sr, chunk_size in ((16000, 1024), (48000, 2048), (44100, 5645)):
            dfn3 = ServerDFN3(sample_rate=sr, auto_download=False)
            self.assertTrue(
                dfn3.available,
                f"ServerDFN3 should initialize cleanly from local pretrain weights at sr={sr}",
            )

            dur_s = 2.5
            n_total = int(round(dur_s * sr))
            noise_end = int(1.0 * sr)
            t_all = np.arange(n_total, dtype=np.float32) / float(sr)

            rng = np.random.default_rng(1234 + sr)
            noise = rng.normal(0.0, 0.03, size=n_total).astype(np.float32)

            # Modulated harmonic speech-like burst from 1.0s to 2.5s
            speech = np.zeros(n_total, dtype=np.float32)
            t_sp = t_all[noise_end:] - 1.0
            f0 = 150.0 + 45.0 * np.sin(2.0 * np.pi * 1.4 * t_sp) + 20.0 * np.sin(2.0 * np.pi * 3.1 * t_sp)
            phase = 2.0 * np.pi * np.cumsum(f0) / float(sr)
            env = np.clip(0.35 + 0.65 * np.sin(2.0 * np.pi * 3.5 * t_sp), 0.1, 1.0)
            speech[noise_end:] = (
                (0.45 * np.sin(phase) + 0.30 * np.sin(2.0 * phase) + 0.20 * np.sin(3.0 * phase))
                * env
                * 0.45
            ).astype(np.float32)

            noisy = (noise + speech).astype(np.float32)
            # Warmup at least one full hop so CUDA/cuDNN lazy init does not skew RTF
            _ = dfn3.process(np.zeros(max(chunk_size, int(math.ceil(0.05 * sr))), dtype=np.float32))
            dfn3.reset()

            chunks_out = []
            t0 = time.perf_counter()
            for start_idx in range(0, n_total, chunk_size):
                blk = noisy[start_idx : min(n_total, start_idx + chunk_size)]
                out_blk = dfn3.process(blk)
                self.assertEqual(len(out_blk), len(blk))
                self.assertEqual(out_blk.dtype, np.float32)
                self.assertTrue(np.all(np.isfinite(out_blk)))
                chunks_out.append(out_blk)
            elapsed_s = time.perf_counter() - t0
            rtf = elapsed_s / dur_s

            out_all = np.concatenate(chunks_out)
            self.assertEqual(len(out_all), n_total)

            noise_win = slice(int(0.4 * sr), int(0.95 * sr))
            speech_win = slice(int(1.2 * sr), int(2.3 * sr))

            in_noise_pwr = float(np.mean(noisy[noise_win] ** 2)) + 1e-12
            out_noise_pwr = float(np.mean(out_all[noise_win] ** 2)) + 1e-12
            supp_db = 10.0 * math.log10(in_noise_pwr / out_noise_pwr)

            clean_sp_rms = float(np.sqrt(np.mean(speech[speech_win] ** 2))) + 1e-12
            out_sp_rms = float(np.sqrt(np.mean(out_all[speech_win] ** 2)))
            speech_rms_ratio = out_sp_rms / clean_sp_rms

            self.assertGreaterEqual(
                supp_db,
                15.0,
                f"DFN3 noise suppression too weak at sr={sr}, chunk={chunk_size}: {supp_db:.2f} dB",
            )
            self.assertGreater(
                speech_rms_ratio,
                0.65,
                f"DFN3 attenuated speech too aggressively at sr={sr}, chunk={chunk_size}: ratio={speech_rms_ratio:.3f}",
            )
            self.assertLess(
                rtf,
                0.35,
                f"DFN3 RTF too slow at sr={sr}, chunk={chunk_size}: {rtf:.4f}",
            )

        # Also verify initialization does not spawn git/subprocess (e.g. non-console Windows WinError 50)
        import df.logger as _df_logger

        prev_df_logger_init = _df_logger._logger_initialized
        _df_logger._logger_initialized = False
        try:
            with patch("subprocess.check_output", side_effect=OSError(50, "The request is not supported")):
                dfn3_no_subproc = ServerDFN3(sample_rate=48000, auto_download=False)
            self.assertTrue(dfn3_no_subproc.available)
        finally:
            _df_logger._logger_initialized = prev_df_logger_init

        # Also verify sub-hop 128-sample chunks at 16 kHz preserve exact length and finite float32 output
        # and strength presets map to expected attenuation limits
        dfn3_sub = ServerDFN3(sample_rate=16000, auto_download=False, strength="weak")
        self.assertEqual(dfn3_sub.strength, "weak")
        self.assertEqual(dfn3_sub._atten_lim_db, 12.0)
        dfn3_sub.set_strength("strong")
        self.assertEqual(dfn3_sub.strength, "strong")
        self.assertEqual(dfn3_sub._atten_lim_db, 30.0)
        dfn3_sub.set_strength("medium")
        self.assertEqual(dfn3_sub.strength, "medium")
        self.assertEqual(dfn3_sub._atten_lim_db, 18.0)
        for _ in range(10):
            sub_out = dfn3_sub.process(np.zeros(128, dtype=np.float32))
            self.assertEqual(len(sub_out), 128)
            self.assertEqual(sub_out.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(sub_out)))

    def test_passthrough_settings_gate_limiter_and_effects(self):
        settings = VoiceChangerSettings()
        self.assertFalse(settings.passThroughEffects)
        settings.passThroughEffects = "true"
        self.assertTrue(settings.passThroughEffects)
        self.assertIn("passThroughEffects", settings.to_dict_stateless())
        settings.passThrough = True
        self.assertTrue(settings.passThrough)
        settings.passThrough = "false"
        self.assertFalse(settings.passThrough)

        # Configure VoiceChangerV2 without any vcmodel
        settings.inputSampleRate = 48000
        settings.outputSampleRate = 48000
        settings.silentThreshold = -40  # ~0.01 linear RMS
        settings.agcEnabled = False
        settings.passThroughEffects = False
        vc = VoiceChangerV2(settings)

        mock_fx = MagicMock()
        mock_fx.process_input_chain_np.side_effect = lambda arr, sample_rate: arr * 0.5
        mock_fx.process_output_chain_np.side_effect = lambda arr, sample_rate: arr * 0.5
        mock_mixer = MagicMock()
        mock_mixer.render_numpy.side_effect = lambda n, sr: np.full(n, 0.1, dtype=np.float32)
        vc.set_audio_effects_manager(mock_fx)
        vc.set_audio_mixer(mock_mixer)

        # 1. Sub-threshold audio is gated to zero
        quiet = np.full(2048, 0.001, dtype=np.float32)
        out_q, vol_q, perf_q = vc.on_passthrough_request(quiet)
        self.assertTrue(np.allclose(out_q, 0.0))
        self.assertGreater(vol_q, 0.0)
        self.assertEqual(len(perf_q), 3)
        mock_fx.process_input_chain_np.assert_not_called()
        mock_fx.process_output_chain_np.assert_not_called()
        mock_mixer.render_numpy.assert_not_called()

        # 2. Loud audio passes through (with fade-in on first open chunk) and is limited < 1.0
        hot = np.full(2048, 1.5, dtype=np.float32)
        out_h1, vol_h1, _ = vc.on_passthrough_request(hot)
        self.assertAlmostEqual(float(out_h1[0]), 0.0, places=5)
        self.assertLess(float(np.max(np.abs(out_h1))), 1.0)
        self.assertGreater(float(np.mean(out_h1[128:])), 0.9)
        self.assertAlmostEqual(vol_h1, 1.5, places=4)

        # AGC enabled uses StatefulPeakLimiter + soft-knee
        settings.agcEnabled = True
        out_h2, _, _ = vc.on_passthrough_request(hot)
        self.assertLess(float(np.max(np.abs(out_h2))), 1.0)

        # Effects & mixer still bypassed when passThroughEffects is False
        mock_fx.process_input_chain_np.assert_not_called()
        mock_mixer.render_numpy.assert_not_called()

        # 3. Enabling passThroughEffects activates input/output effects and background mixer
        settings.passThroughEffects = True
        settings.agcEnabled = False
        vc._peak_limiter.reset()
        tone = np.full(2048, 0.4, dtype=np.float32)
        out_fx, _, _ = vc.on_passthrough_request(tone)
        mock_fx.process_input_chain_np.assert_called_once()
        mock_fx.process_output_chain_np.assert_called_once()
        mock_mixer.render_numpy.assert_called_once_with(2048, 48000)
        # 0.4 * 0.5 (in) * 0.5 (out) + 0.1 (bg) = 0.2
        self.assertTrue(np.allclose(out_fx[128:], 0.2, atol=1e-5))

        # 4. Hangover decays back to silence (while background audio keeps playing if passThroughEffects=True)
        for _ in range(10):
            out_hang_fx, _, _ = vc.on_passthrough_request(quiet)
        self.assertTrue(np.allclose(out_hang_fx, 0.1, atol=1e-5))

        settings.passThroughEffects = False
        out_hang_dry, _, _ = vc.on_passthrough_request(quiet)
        self.assertTrue(np.allclose(out_hang_dry, 0.0))

        # 5. SOLA tail flush & vcmodel.reset_state() on transition from RVC to passthrough
        dummy_model = MagicMock()
        vc.vcmodel = dummy_model
        vc._vc_dirty = True
        vc._was_voiced = True
        vc.sola_buffer = torch.ones(vc.crossfade_frame, dtype=torch.float32) * 0.5
        vc.update_settings("passThrough", True, False)
        settings.passThroughEffects = False
        out_trans, _, _ = vc.on_passthrough_request(np.zeros(2048, dtype=np.float32))
        dummy_model.reset_state.assert_called_once()
        self.assertFalse(vc._was_voiced)
        self.assertFalse(vc._vc_dirty)
        self.assertGreater(float(np.max(np.abs(out_trans))), 0.1)

        # 6. VoiceChangerManager.change_voice & skip_voice route through on_passthrough_request when passThrough=True
        from voice_changer.VoiceChangerManager import VoiceChangerManager

        mgr = VoiceChangerManager.__new__(VoiceChangerManager)
        mgr.settings = settings
        mgr.device_manager = DeviceManager.get_instance()
        mgr.vc = vc
        settings.passThrough = True
        mgr_out, mgr_vol, mgr_perf, mgr_err = mgr.change_voice(hot)
        self.assertIsNone(mgr_err)
        self.assertLess(float(np.max(np.abs(mgr_out))), 1.0)
        self.assertGreater(mgr_vol, 1.0)
        self.assertEqual(len(mgr_perf), 3)

        skip_out, skip_vol, _, skip_err = mgr.skip_voice(hot)
        self.assertIsNone(skip_err)
        self.assertEqual(len(skip_out), len(hot))
        self.assertGreater(float(np.max(np.abs(skip_out))), 0.5)
        self.assertGreater(skip_vol, 1.0)

    def test_adaptive_noise_gate_poor_mic_and_elastic_hangover(self):
        sr = 48000
        chunk = 3072  # 64 ms

        # 1. DC offset + 50 Hz hum well above -40 dB broadband RMS stays closed,
        #    while 250 Hz speech-band tone opens the gate.
        gate = AdaptiveNoiseGate()
        t0 = np.arange(chunk, dtype=np.float32) / sr
        hum_dc_0 = 0.05 + 0.025 * np.sin(2.0 * math.pi * 50.0 * t0)
        # Prime filter state past initial DC step transient, then verify steady hum+DC stays gated closed
        gate.evaluate(hum_dc_0, sr, -40.0)
        for k in range(1, 6):
            tk = (k * chunk + np.arange(chunk, dtype=np.float32)) / sr
            hum_dc = 0.05 + 0.025 * np.sin(2.0 * math.pi * 50.0 * tk)
            open_hum, vol_hum = gate.evaluate(hum_dc, sr, -40.0)
            self.assertGreater(vol_hum, 0.05)
            self.assertFalse(open_hum, f"DC + 50 Hz hum opened gate at chunk {k}")

        speech_250 = 0.02 * np.sin(2.0 * math.pi * 250.0 * t0)
        open_speech, _ = gate.evaluate(speech_250, sr, -40.0)
        self.assertTrue(open_speech)

        # 2. Sharp 2 ms transient click (keyboard/pop) when closed is rejected,
        #    while a sustained 20 ms speech-band onset opens the gate.
        gate.reset()
        click_chunk = np.zeros(chunk, dtype=np.float32)
        click_len = int(0.002 * sr)  # 2 ms click
        click_t = np.arange(click_len, dtype=np.float32) / sr
        click_chunk[1000 : 1000 + click_len] = 0.4 * np.sin(2.0 * math.pi * 1000.0 * click_t)
        open_click, _ = gate.evaluate(click_chunk, sr, -40.0)
        self.assertFalse(open_click)

        onset_chunk = np.zeros(chunk, dtype=np.float32)
        onset_len = int(0.020 * sr)  # 20 ms voiced onset
        onset_t = np.arange(onset_len, dtype=np.float32) / sr
        onset_chunk[-onset_len:] = 0.025 * np.sin(2.0 * math.pi * 300.0 * onset_t)
        open_onset, _ = gate.evaluate(onset_chunk, sr, -40.0)
        self.assertTrue(open_onset)

        # 3. Adaptive noise floor tracking: steady noise at -38 dB (slightly above -40 dB
        #    user threshold) adapts the gate threshold upward within ~1.5s, while +10 dB
        #    speech still opens cleanly; -90 dB disables adaptive elevation.
        gate.reset()
        rng = np.random.default_rng(42)
        sos_mid = scipy_signal.butter(2, [300.0, 2000.0], btype="bandpass", fs=sr, output="sos")
        zi_mid = np.zeros((sos_mid.shape[0], 2), dtype=np.float64)
        noise_target_rms = 10.0 ** (-38.0 / 20.0)

        closed_tail = []
        for k in range(30):  # ~1.92 s of stationary -38 dB mid-band noise
            raw = rng.normal(0.0, 1.0, chunk).astype(np.float32)
            filt, zi_mid = scipy_signal.sosfilt(sos_mid, raw, zi=zi_mid)
            filt = np.asarray(filt, dtype=np.float32)
            cur_rms = float(np.sqrt(np.mean(filt ** 2))) + 1e-8
            noise_chunk = filt * np.float32(noise_target_rms / cur_rms)
            is_act, _ = gate.evaluate(noise_chunk, sr, -40.0)
            if k >= 20:
                closed_tail.append(is_act)
        self.assertFalse(any(closed_tail), f"Gate failed to adapt above -38 dB stationary noise: {closed_tail}")

        # Speech +10 dB above the -38 dB noise floor still opens cleanly
        loud_speech = (noise_target_rms * 3.16 * math.sqrt(2.0)) * np.sin(2.0 * math.pi * 250.0 * t0)
        open_above_noise, _ = gate.evaluate(loud_speech, sr, -40.0)
        self.assertTrue(open_above_noise)

        # At -90 dB (gate disabled), stationary noise stays open without adaptive elevation
        gate.reset()
        for _ in range(10):
            raw = rng.normal(0.0, 1.0, chunk).astype(np.float32)
            filt, zi_mid = scipy_signal.sosfilt(sos_mid, raw, zi=zi_mid)
            filt = np.asarray(filt, dtype=np.float32)
            cur_rms = float(np.sqrt(np.mean(filt ** 2))) + 1e-8
            noise_chunk = filt * np.float32(noise_target_rms / cur_rms)
            is_act, _ = gate.evaluate(noise_chunk, sr, -90.0)
        self.assertTrue(is_act)

        # 4. Elastic hangover: brief 1-chunk trigger has short hangover (~2 chunks at 64ms),
        #    while sustained speech (~0.7s) stretches hangover noticeably longer (>= 4 chunks).
        gate.reset()
        quiet = np.zeros(chunk, dtype=np.float32)
        voiced_chunk = 0.05 * np.sin(2.0 * math.pi * 220.0 * t0)

        gate.evaluate(voiced_chunk, sr, -40.0)
        short_hang = 0
        for _ in range(10):
            act, _ = gate.evaluate(quiet, sr, -40.0)
            if act:
                short_hang += 1
            else:
                break
        self.assertEqual(short_hang, 2)

        gate.reset()
        for k in range(11):  # 11 * 64ms = 0.704s sustained speech
            tk = (k * chunk + np.arange(chunk, dtype=np.float32)) / sr
            sustained = 0.15 * np.sin(2.0 * math.pi * 220.0 * tk)
            gate.evaluate(sustained, sr, -40.0)

        long_hang = 0
        for _ in range(12):
            act, _ = gate.evaluate(quiet, sr, -40.0)
            if act:
                long_hang += 1
            else:
                break
        self.assertGreaterEqual(long_hang, 4)
        self.assertGreater(long_hang, short_hang)

    def test_analyze_voice_acoustics_pitch_distribution_stats(self):
        sr = 48000
        # 1.5 s voiced signal stepping across 110 Hz, 140 Hz, 180 Hz
        segs = []
        for f0_val in (110.0, 140.0, 180.0):
            t_seg = np.arange(sr // 2, dtype=np.float32) / float(sr)
            harm = sum(
                (1.0 / k) * np.sin(2.0 * math.pi * (k * f0_val) * t_seg)
                for k in range(1, 12)
            ).astype(np.float32)
            harm *= 0.2 / max(float(np.std(harm)), 1e-6)
            segs.append(harm)
        y = np.concatenate(segs)

        res = analyze_voice_acoustics(y, sr)
        self.assertGreater(res["f0_log2_mean"], 0.0)
        self.assertGreater(res["f0_log2_std"], 0.05)
        self.assertGreater(res["f0_p10"], 100.0)
        self.assertLess(res["f0_p10"], 125.0)
        self.assertGreater(res["f0_p90"], 165.0)
        self.assertLess(res["f0_p90"], 195.0)
        self.assertAlmostEqual(2.0 ** res["f0_log2_mean"], res["f0"], delta=res["f0"] * 0.03)

        sil_res = analyze_voice_acoustics(np.zeros(2048, dtype=np.float32), sr)
        self.assertEqual(sil_res["f0_log2_mean"], 0.0)
        self.assertEqual(sil_res["f0_log2_std"], 0.0)
        self.assertEqual(sil_res["f0_p10"], 0.0)
        self.assertEqual(sil_res["f0_p90"], 0.0)

    def test_map_f0_distribution_mapping_and_soft_clip(self):
        src_mean = math.log2(120.0)
        # Deliberately pass src_std much wider than tgt_std to ensure slope is NOT crushed
        src_std = 0.45
        tgt_mean = math.log2(220.0)
        tgt_std = 0.12
        tgt_p10 = 195.0
        tgt_p90 = 245.0

        inflection_up = 120.0 * (2.0 ** (4.0 / 12.0))
        extreme_low = 120.0 * (2.0 ** (-12.0 / 12.0))
        extreme_high = 120.0 * (2.0 ** (14.0 / 12.0))
        f0 = torch.tensor([0.0, extreme_low, 120.0, inflection_up, extreme_high], dtype=torch.float32)
        mapped = map_f0_distribution(
            f0,
            src_log2_mean=src_mean,
            src_log2_std=src_std,
            tgt_log2_mean=tgt_mean,
            tgt_log2_std=tgt_std,
            tgt_f0_p10=tgt_p10,
            tgt_f0_p90=tgt_p90,
            pitch_scale=1.0,
            pitch_offset_semitones=0.0,
            soft_margin_semitones=4.0,
        )

        # Unvoiced 0 remains 0
        self.assertEqual(float(mapped[0].item()), 0.0)
        # Source median maps directly to target median
        self.assertAlmostEqual(float(mapped[2].item()), 220.0, delta=0.5)
        # Normal expressive inflection (+4 semitones) is preserved 1:1 without variance compression
        expected_inflection = 220.0 * (2.0 ** (4.0 / 12.0))
        self.assertAlmostEqual(float(mapped[3].item()), expected_inflection, delta=0.5)

        # Soft-clipped bounds: extreme outliers stay strictly monotonic and inside [lo - lo_margin, hi + margin]
        lo_comfort = math.log2(220.0) - 6.0 / 12.0
        hi_comfort = math.log2(220.0) + 7.0 / 12.0
        lo = min(math.log2(tgt_p10) - 2.0 / 12.0, lo_comfort)
        hi = max(math.log2(tgt_p90) + 2.0 / 12.0, hi_comfort)
        margin_oct = 4.0 / 12.0
        lo_margin_oct = min(margin_oct, 2.5 / 12.0)
        self.assertGreater(float(mapped[1].item()), 2.0 ** (lo - lo_margin_oct))
        self.assertLess(float(mapped[4].item()), 2.0 ** (hi + margin_oct))
        self.assertLess(float(mapped[1].item()), float(mapped[2].item()))
        self.assertLess(float(mapped[2].item()), float(mapped[3].item()))
        self.assertLess(float(mapped[3].item()), float(mapped[4].item()))

        # Normal downward inflection (-5 semitones) is preserved 1:1 even when tgt_p10 is narrow
        down_f0 = torch.tensor([120.0 * (2.0 ** (-5.0 / 12.0))], dtype=torch.float32)
        mapped_down = map_f0_distribution(
            down_f0,
            src_log2_mean=src_mean,
            src_log2_std=src_std,
            tgt_log2_mean=tgt_mean,
            tgt_log2_std=tgt_std,
            tgt_f0_p10=tgt_p10,
            tgt_f0_p90=tgt_p90,
            pitch_scale=1.0,
            pitch_offset_semitones=0.0,
            soft_margin_semitones=4.0,
        )
        self.assertAlmostEqual(float(mapped_down[0].item()), 220.0 * (2.0 ** (-5.0 / 12.0)), delta=0.5)

        # Fine-tune offset (+2 semitones) shifts median cleanly
        mapped_up = map_f0_distribution(
            f0,
            src_log2_mean=src_mean,
            src_log2_std=src_std,
            tgt_log2_mean=tgt_mean,
            tgt_log2_std=tgt_std,
            tgt_f0_p10=tgt_p10,
            tgt_f0_p90=tgt_p90,
            pitch_scale=1.0,
            pitch_offset_semitones=2.0,
        )
        self.assertAlmostEqual(float(mapped_up[2].item()), 220.0 * (2.0 ** (2.0 / 12.0)), delta=0.5)

    def test_calibration_mode_bypasses_formant_shift_and_maps_f0(self):
        captured_exec = {}

        class DummyEmbedder:
            def extract_features(self, feats, embOutputLayer=9, useFinalProj=True):
                return torch.zeros((1, feats.shape[1] // 320, 768), dtype=feats.dtype, device=feats.device)

        class DummyPitchExtractor:
            def extract(self, audio, sr, window):
                n_frames = audio.shape[0] // window + 1
                return torch.full((n_frames,), 120.0, dtype=torch.float32, device=audio.device)

        class DummyInferencer:
            is_refinegan = False

            def infer(self, feats, p_len, pitch, pitchf, sid, skip_head, return_length, formant_length):
                captured_exec["pitchf_mean"] = float(pitchf.mean().item())
                captured_exec["formant_length"] = int(formant_length)
                captured_exec["return_length"] = int(return_length)
                return torch.zeros(formant_length * 400, dtype=torch.float32, device=feats.device)

        pipe = Pipeline(
            embedder=DummyEmbedder(),
            inferencer=DummyInferencer(),
            pitchExtractor=DummyPitchExtractor(),
            index=None,
            index_reconstruct=None,
            use_f0=True,
            model_sr=40000,
            embChannels=768,
        )

        try:
            settings = VoiceChangerSettings()
            settings.inputSampleRate = 16000
            settings.outputSampleRate = 40000
            settings.tran = 12.0
            settings.formantShift = 2.5
            settings.formantProfileActive = True
            settings.formantProfilePitchStats = json.dumps({
                "src_mean": math.log2(120.0),
                "src_std": 0.25,
                "tgt_mean": math.log2(220.0),
                "tgt_std": 0.20,
                "tgt_p10": 180.0,
                "tgt_p90": 270.0,
            })
            settings.formantProfilePitchScale = 1.0
            settings.formantProfilePitchOffset = 0.0

            slot = RVCModelSlot(modelId="0", samplingRate=40000, f0=True, embChannels=768)
            rvc = RVCr2(slot, settings)
            rvc.pipeline = pipe
            rvc.resampler_in = lambda x: x
            rvc.resampler_out = BypassResampler()
            rvc.realloc(1600, 1600, 640, 192)

            audio_chunk = np.full(1600, 0.1, dtype=np.float32)

            # Calibration mode: formantShift=2.5 is bypassed (formant_length == return_length),
            # tran=12.0 is ignored, and 120 Hz maps to 220 Hz.
            rvc.inference(audio_chunk, bypass_silence_gate=True)
            self.assertEqual(captured_exec["formant_length"], captured_exec["return_length"])
            self.assertAlmostEqual(captured_exec["pitchf_mean"], 220.0, delta=2.0)

            # Manual mode: formantShift=2.5 and tran=12.0 take effect as before.
            settings.formantProfileActive = False
            captured_exec.clear()
            rvc.inference(audio_chunk, bypass_silence_gate=True)
            expected_fl = math.ceil(rvc.return_length * (2.0 ** (2.5 / 12.0)))
            self.assertEqual(captured_exec["formant_length"], expected_fl)
            expected_pitchf = 120.0 * (2.0 ** ((12.0 - 2.5) / 12.0)) * (expected_fl / float(rvc.return_length))
            self.assertAlmostEqual(captured_exec["pitchf_mean"], expected_pitchf, delta=3.0)

            # Singing mode: snaps center shift to integer semitone (+10 st from 120 -> 220 Hz)
            # and ignores pitch_scale != 1.0.
            settings.formantProfileActive = True
            settings.formantProfilePitchMode = "singing"
            settings.formantProfilePitchScale = 0.5
            captured_exec.clear()
            rvc.inference(audio_chunk, bypass_silence_gate=True)
            expected_singing_hz = 120.0 * (2.0 ** (10.0 / 12.0))
            self.assertAlmostEqual(captured_exec["pitchf_mean"], expected_singing_hz, delta=2.0)
        finally:
            pipe._executor.shutdown(wait=True)

    def test_calibration_mode_formant_shift_compensates_f0(self):
        captured_exec = {}

        class DummyEmbedder:
            def extract_features(self, feats, embOutputLayer=9, useFinalProj=True):
                return torch.zeros((1, feats.shape[1] // 320, 768), dtype=feats.dtype, device=feats.device)

        class DummyPitchExtractor:
            def extract(self, audio, sr, window):
                n_frames = audio.shape[0] // window + 1
                return torch.full((n_frames,), 120.0, dtype=torch.float32, device=audio.device)

        class DummyInferencer:
            is_refinegan = False

            def infer(self, feats, p_len, pitch, pitchf, sid, skip_head, return_length, formant_length):
                captured_exec["pitchf_mean"] = float(pitchf.mean().item())
                captured_exec["formant_length"] = int(formant_length)
                captured_exec["return_length"] = int(return_length)
                return torch.zeros(formant_length * 400, dtype=torch.float32, device=feats.device)

        pipe = Pipeline(
            embedder=DummyEmbedder(),
            inferencer=DummyInferencer(),
            pitchExtractor=DummyPitchExtractor(),
            index=None,
            index_reconstruct=None,
            use_f0=True,
            model_sr=40000,
            embChannels=768,
        )

        try:
            settings = VoiceChangerSettings()
            settings.inputSampleRate = 16000
            settings.outputSampleRate = 40000
            settings.tran = 12.0
            settings.formantProfileActive = True
            settings.formantProfilePitchStats = json.dumps({
                "src_mean": math.log2(120.0),
                "src_std": 0.25,
                "tgt_mean": math.log2(220.0),
                "tgt_std": 0.20,
                "tgt_p10": 180.0,
                "tgt_p90": 270.0,
            })
            settings.formantProfilePitchScale = 1.0
            settings.formantProfilePitchOffset = 0.0
            settings.formantProfilePitchMode = "speech"
            settings.formantProfileFormantShift = 2.0

            slot = RVCModelSlot(modelId="0", samplingRate=40000, f0=True, embChannels=768)
            rvc = RVCr2(slot, settings)
            rvc.pipeline = pipe
            rvc.resampler_in = lambda x: x
            rvc.resampler_out = BypassResampler()
            rvc.realloc(1600, 1600, 640, 192)

            audio_chunk = np.full(1600, 0.1, dtype=np.float32)

            # Case 1 (speech): formantProfileFormantShift=+2.0 must subtract 2.0 st from F0 prior to formant_length scaling.
            rvc.inference(audio_chunk, bypass_silence_gate=True)
            expected_fl_speech = math.ceil(rvc.return_length * (2.0 ** (2.0 / 12.0)))
            self.assertEqual(captured_exec["formant_length"], expected_fl_speech)
            expected_pitchf_speech = (
                220.0 * (2.0 ** (-2.0 / 12.0)) * (expected_fl_speech / float(rvc.return_length))
            )
            self.assertAlmostEqual(captured_exec["pitchf_mean"], expected_pitchf_speech, delta=3.0)

            # Case 2 (singing): integer semitone snap (+10 st) + pitchOffset (+1.0 st) - formantShift (-1.5 st).
            rvc.reset_state()
            settings.formantProfilePitchMode = "singing"
            settings.formantProfileFormantShift = -1.5
            settings.formantProfilePitchOffset = 1.0
            settings.formantProfilePitchScale = 0.5
            captured_exec.clear()
            rvc.inference(audio_chunk, bypass_silence_gate=True)
            expected_fl_singing = math.ceil(rvc.return_length * (2.0 ** (-1.5 / 12.0)))
            self.assertEqual(captured_exec["formant_length"], expected_fl_singing)
            expected_pitchf_singing = (
                120.0
                * (2.0 ** ((10.0 + 1.0 - (-1.5)) / 12.0))
                * (expected_fl_singing / float(rvc.return_length))
            )
            self.assertAlmostEqual(captured_exec["pitchf_mean"], expected_pitchf_singing, delta=3.0)
        finally:
            pipe._executor.shutdown(wait=True)

    def test_analyze_voice_acoustics_uses_pitch_extractor_and_filters_octave_outliers(self):
        sr = 16000
        t = np.arange(sr, dtype=np.float32) / float(sr)
        y = (0.2 * np.sin(2.0 * math.pi * 150.0 * t)).astype(np.float32)

        class MockPitchExtractor:
            def __init__(self):
                self.device = torch.device("cpu")
                self._last_voiced_cent = 1234.0
                self.extract_calls = 0

            def reset(self):
                self._last_voiced_cent = 0.0

            def extract(self, audio, sr_arg, window):
                self.extract_calls += 1
                n_frames = max(10, int(audio.shape[0] // window))
                out = torch.full((n_frames,), 150.0, dtype=torch.float32, device=audio.device)
                # Inject octave-up and octave-down outliers (exceeding +/-1.2 octaves)
                out[:3] = 380.0
                out[3:6] = 60.0
                return out

        pe = MockPitchExtractor()
        res = analyze_voice_acoustics(y, sr, pitch_extractor=pe, pitch_extractor_device=torch.device("cpu"))
        self.assertGreaterEqual(pe.extract_calls, 1)
        self.assertEqual(pe._last_voiced_cent, 1234.0)
        self.assertAlmostEqual(res["f0"], 150.0, delta=1.0)
        self.assertAlmostEqual(res["f0_p10"], 150.0, delta=1.0)
        self.assertAlmostEqual(res["f0_p90"], 150.0, delta=1.0)

    def test_analyze_voice_acoustics_long_audio_avoids_loud_burst_bias(self):
        sr = 16000
        t_main = np.arange(33 * sr, dtype=np.float32) / float(sr)
        y_main = (0.08 * np.sin(2.0 * math.pi * 120.0 * t_main)).astype(np.float32)
        t_burst = np.arange(3 * sr, dtype=np.float32) / float(sr)
        y_burst = (0.65 * np.sin(2.0 * math.pi * 300.0 * t_burst)).astype(np.float32)
        y = np.concatenate([y_main, y_burst])

        res = analyze_voice_acoustics(y, sr, max_duration_sec=5.0)
        self.assertGreater(res["f0"], 105.0)
        self.assertLess(res["f0"], 135.0)

    def test_long_sample_uniform_active_selection_and_sublinear_envelope_weighting(self):
        import inspect

        sr = 16000
        # 1. <= max_duration_sec is returned untouched
        y_20 = (0.1 * np.sin(2.0 * math.pi * 150.0 * (np.arange(20 * sr, dtype=np.float32) / sr))).astype(
            np.float32
        )
        self.assertIs(_select_uniform_active_audio(y_20, sr, 30.0), y_20)

        # 2. Leading/trailing silence is trimmed so 30s active speech inside 40s file is preserved
        sil_5 = np.zeros(5 * sr, dtype=np.float32)
        act_30 = (0.2 * np.sin(2.0 * math.pi * 160.0 * (np.arange(30 * sr, dtype=np.float32) / sr))).astype(
            np.float32
        )
        y_40 = np.concatenate([sil_5, act_30, sil_5])
        trimmed = _select_uniform_active_audio(y_40, sr, 30.0)
        self.assertGreaterEqual(trimmed.shape[0], int(29.0 * sr))
        self.assertLessEqual(trimmed.shape[0], int(30.5 * sr))
        self.assertGreater(float(np.sqrt(np.mean(trimmed[:sr] ** 2))), 0.05)
        self.assertGreater(float(np.sqrt(np.mean(trimmed[-sr:] ** 2))), 0.05)

        # 3. Very long audio with end loud burst samples across full active span rather than locking on burst
        t_42 = np.arange(42 * sr, dtype=np.float32) / float(sr)
        y_42 = (0.08 * np.sin(2.0 * math.pi * 130.0 * t_42)).astype(np.float32)
        t_3 = np.arange(3 * sr, dtype=np.float32) / float(sr)
        y_burst_end = (0.65 * np.sin(2.0 * math.pi * 400.0 * t_3)).astype(np.float32)
        sampled = _select_uniform_active_audio(np.concatenate([y_42, y_burst_end]), sr, 12.0)
        self.assertAlmostEqual(sampled.shape[0] / float(sr), 12.0, delta=0.2)
        self.assertLess(float(np.sqrt(np.mean(sampled[: 4 * sr] ** 2))), 0.12)

        # 4. P75-capped sublinear RMS weighting prevents a short loud bright burst from hijacking centroid
        t_12 = np.arange(12 * sr, dtype=np.float32) / float(sr)
        y_clean = (
            0.12 * np.sin(2.0 * math.pi * 140.0 * t_12)
            + 0.06 * np.sin(2.0 * math.pi * 280.0 * t_12)
            + 0.03 * np.sin(2.0 * math.pi * 420.0 * t_12)
        ).astype(np.float32)
        t_2 = np.arange(2 * sr, dtype=np.float32) / float(sr)
        y_bright_burst = (
            0.05 * np.sin(2.0 * math.pi * 140.0 * t_2)
            + 0.65 * np.sin(2.0 * math.pi * 2800.0 * t_2)
        ).astype(np.float32)
        res_clean = analyze_voice_acoustics(y_clean, sr, max_duration_sec=30.0)
        res_with_burst = analyze_voice_acoustics(
            np.concatenate([y_clean, y_bright_burst]), sr, max_duration_sec=30.0
        )
        rel_cent_shift = abs(res_with_burst["centroid"] - res_clean["centroid"]) / max(
            res_clean["centroid"], 1.0
        )
        self.assertLess(rel_cent_shift, 0.25)

        # 5. RVCr2.convert_offline defaults to 30.0s and processes a 15s sample without 12s truncation
        default_dur = inspect.signature(RVCr2.convert_offline).parameters["max_duration_sec"].default
        self.assertEqual(default_dur, 30.0)

        settings = VoiceChangerSettings()
        settings.inputSampleRate = 16000
        settings.outputSampleRate = 48000
        slot = RVCModelSlot(samplingRate=48000, f0=True)
        rvc = RVCr2(slot, settings)
        mock_pipeline = MagicMock()
        mock_pipeline.last_f0_smoothed = None
        mock_pipeline.exec.side_effect = lambda sid, audio, pitch, pitchf, f0_up_key, index_rate, audio_feats_len, silence_front, embOutputLayer, useFinalProj, skip_head, return_length, protect, **kwargs: torch.zeros(
            return_length * 480, dtype=torch.float32, device=audio.device
        )
        rvc.pipeline = mock_pipeline
        rvc.resampler_in = CausalPolyphaseResampler(16000, 16000)
        rvc.resampler_out = BypassResampler()
        rvc.realloc(1600, 1600, 640, 192)
        y_15 = (0.1 * np.sin(2.0 * math.pi * 150.0 * (np.arange(15 * sr, dtype=np.float32) / sr))).astype(
            np.float32
        )
        out_15, out_sr = rvc.convert_offline(y_15, sr)
        self.assertEqual(out_sr, 48000)
        self.assertEqual(out_15.shape[0], 15 * 48000)

    def test_map_f0_distribution_singing_mode(self):
        src_mean = math.log2(120.0)
        tgt_mean = math.log2(220.0)  # +10.491 st -> nearest integer is +10 st
        f0 = torch.tensor(
            [
                0.0,
                120.0,
                120.0 * (2.0 ** (4.0 / 12.0)),
                120.0 * (2.0 ** (14.0 / 12.0)),
            ],
            dtype=torch.float32,
        )
        mapped = map_f0_distribution(
            f0,
            src_log2_mean=src_mean,
            src_log2_std=0.45,
            tgt_log2_mean=tgt_mean,
            tgt_log2_std=0.12,
            tgt_f0_p10=195.0,
            tgt_f0_p90=245.0,
            pitch_scale=0.5,
            pitch_offset_semitones=0.0,
            pitch_mode="singing",
        )
        self.assertEqual(float(mapped[0].item()), 0.0)
        self.assertAlmostEqual(float(mapped[1].item()), 120.0 * (2.0 ** (10.0 / 12.0)), delta=0.2)
        self.assertAlmostEqual(float(mapped[2].item()), 120.0 * (2.0 ** (14.0 / 12.0)), delta=0.2)
        # No tanh soft compression on high notes in singing mode
        self.assertAlmostEqual(float(mapped[3].item()), 120.0 * (2.0 ** (24.0 / 12.0)), delta=0.5)

    def test_calibrate_match_eq_run_rvc_false_clears_input_pitch_stats(self):
        import io
        import wave
        from webserver.restapi.MMVC_Rest_VoiceChanger import MMVC_Rest_VoiceChanger

        def _make_wav_bytes(freq_hz: float, dur_sec: float = 0.6, sr: int = 16000) -> bytes:
            t = np.arange(int(dur_sec * sr), dtype=np.float32) / float(sr)
            pcm = np.clip(0.3 * np.sin(2.0 * math.pi * freq_hz * t) * 32767.0, -32768, 32767).astype(np.int16)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())
            return buf.getvalue()

        class DummyUpload:
            def __init__(self, filename: str, payload: bytes):
                self.filename = filename
                self._payload = payload

            async def read(self):
                return self._payload

        vc_mgr = MagicMock()
        vc_mgr.settings = VoiceChangerSettings()
        vc_mgr.vc = MagicMock()
        vc_mgr.vc.vcmodel = None
        rest = MMVC_Rest_VoiceChanger(vc_mgr)

        resp = _run_coro(
            rest.post_calibrate_match_eq(
                target_file=DummyUpload("tgt.wav", _make_wav_bytes(220.0)),
                input_file=DummyUpload("conv.wav", _make_wav_bytes(210.0)),
                run_rvc=False,
            )
        )
        data = json.loads(resp.body.decode("utf-8"))
        self.assertTrue(data["success"])
        self.assertFalse(data["calibrated_with_rvc"])
        self.assertEqual(data["input_f0_log2_mean"], 0.0)
        self.assertEqual(data["input_f0_log2_std"], 0.0)
        self.assertEqual(data["input_f0_p10"], 0.0)
        self.assertEqual(data["input_f0_p90"], 0.0)
        self.assertGreater(data["target_f0_log2_mean"], 0.0)

    def test_normalize_audio_loudness(self):
        from voice_changer.common.AudioDSP import normalize_audio_loudness

        sr = 16000
        t = np.arange(int(0.5 * sr), dtype=np.float32) / float(sr)
        quiet_tone = 0.02 * np.sin(2.0 * math.pi * 220.0 * t)
        silence_pad = np.zeros(int(0.5 * sr), dtype=np.float32)
        y_quiet = np.concatenate([silence_pad, quiet_tone, silence_pad])

        out_quiet = normalize_audio_loudness(y_quiet, sr)
        active_seg = out_quiet[int(0.5 * sr) : int(1.0 * sr)]
        active_rms = float(np.sqrt(np.mean(active_seg.astype(np.float64) ** 2)))
        self.assertAlmostEqual(active_rms, 0.125, delta=0.01)
        self.assertLessEqual(float(np.max(np.abs(out_quiet))), 0.891 + 1e-4)

        y_hot = 1.5 * np.sin(2.0 * math.pi * 220.0 * t)
        out_hot = normalize_audio_loudness(y_hot, sr)
        self.assertLessEqual(float(np.max(np.abs(out_hot))), 0.891 + 1e-4)

        y_very_quiet = 1e-3 * np.sin(2.0 * math.pi * 220.0 * t)
        out_very_quiet = normalize_audio_loudness(y_very_quiet, sr)
        self.assertLessEqual(float(np.max(np.abs(out_very_quiet))), 1e-3 * 15.85 + 1e-5)
        self.assertGreater(float(np.max(np.abs(out_very_quiet))), 1e-3 * 10.0)

        y_zeros = np.zeros(sr, dtype=np.float32)
        out_zeros = normalize_audio_loudness(y_zeros, sr)
        self.assertEqual(float(np.max(np.abs(out_zeros))), 0.0)

        y_floor = np.full(sr, 1e-5, dtype=np.float32)
        y_floor[::2] *= -1.0
        out_floor = normalize_audio_loudness(y_floor, sr)
        self.assertLess(float(np.max(np.abs(out_floor))), 2e-5)

    def test_rmvpe_fcpe_hop_frames_no_history_corruption(self):
        # Historical prefix (frames 0..19) is ~150 Hz with one sustain-band frame;
        # new hop at the tail (hop_frames=5, tail_frames=2) is ~300 Hz.
        # Passing initial_prev_cent=300Hz must NOT warp the historical frame at index 10 to 300 Hz,
        # and last_voiced_cent must be taken from the committed tail (index 22), not uncommitted lookahead (23..24).
        T = 25
        f0_r = torch.full((T,), 150.0, dtype=torch.float32)
        conf_r = torch.full((T,), 0.20, dtype=torch.float32)
        f0_f = torch.full((T,), 150.0, dtype=torch.float32)
        conf_f = torch.full((T,), 0.05, dtype=torch.float32)

        # Frame 10 in history: octave ambiguity between RMVPE (300 Hz) and FCPE (150 Hz)
        f0_r[10] = 300.0
        conf_r[10] = 0.22
        f0_f[10] = 150.0
        conf_f[10] = 0.06

        # Tail committed vs lookahead pitch jump
        f0_r[20:23] = 200.0
        f0_f[20:23] = 200.0
        f0_r[23:25] = 320.0
        f0_f[23:25] = 320.0

        prev_cent_300 = 1200.0 * math.log2(300.0 / 10.0)
        f0_np, last_cent, conf_np = RMVPEFcpePitchExtractor._fuse_predictions_with_conf_np(
            f0_r,
            conf_r,
            f0_f,
            conf_f,
            initial_prev_cent=prev_cent_300,
            hop_frames=5,
            tail_frames=2,
        )
        self.assertAlmostEqual(float(f0_np[10]), 150.0, delta=5.0)
        expected_committed_cent = 1200.0 * math.log2(200.0 / 10.0)
        self.assertAlmostEqual(last_cent, expected_committed_cent, places=2)
        self.assertEqual(conf_np.shape, (T,))
        self.assertTrue(np.all((conf_np >= 0.0) & (conf_np <= 1.0)))

    def test_sola_16ms_bass_alignment_and_noise_equal_power(self):
        settings = VoiceChangerSettings()
        settings.inputSampleRate = 48000
        settings.outputSampleRate = 48000
        settings.crossFadeOverlapSize = 0.04
        settings.serverReadChunkSize = 24
        settings.extraConvertSize = 0.1

        vc = VoiceChangerV2(settings)
        self.assertEqual(vc.sola_search_frame, int(round(0.016 * 48000)))

        # 1. Deep 70 Hz bass tone (period ~685.7 samples > 12 ms, < 16 ms) with 14 ms offset
        block = vc.block_frame
        needed = block + vc.crossfade_frame + vc.sola_search_frame
        sr = 48000
        freq_bass = 70.0
        shift_14ms = int(0.014 * sr)
        cursor = {"pos": 0}

        stub_model = MagicMock()
        stub_model.voiceChangerType = "RVC"
        stub_model.formant_filter = None

        def _fake_bass(_in):
            start = cursor["pos"]
            # Introduce a 14 ms phase shift on chunk 1+ that requires >12ms search window to realign
            offset = shift_14ms if start > 0 else 0
            idx = torch.arange(start - offset, start - offset + needed, dtype=torch.float32)
            cursor["pos"] += block
            return 0.5 * torch.sin(2.0 * math.pi * freq_bass * idx / sr), 0.35

        stub_model.inference.side_effect = _fake_bass
        vc.initialize(stub_model)
        outs_bass = [vc.process_audio(np.zeros(block, dtype=np.float32))[0] for _ in range(5)]
        stitched_bass = np.concatenate(outs_bass[2:])
        # SOLA finds the 14 ms realignment so boundary sample step matches the continuous 70 Hz sine derivative
        max_step = float(np.max(np.abs(np.diff(stitched_bass))))
        self.assertLess(max_step, 0.0055)
        period_samples = int(round(sr / freq_bass))
        pos = block
        b_rms = float(np.sqrt(np.mean(stitched_bass[pos - period_samples : pos + period_samples] ** 2)))
        mid_rms = float(np.sqrt(np.mean(stitched_bass[block // 2 - period_samples : block // 2 + period_samples] ** 2)))
        self.assertLess(abs(20.0 * math.log10(b_rms / max(mid_rms, 1e-8))), 0.15)

        # 2. Uncorrelated white noise (fricatives) stays flat across SOLA boundary without -3 dB dip
        vc._was_voiced = False
        vc.sola_buffer.zero_()
        rng = np.random.default_rng(123)

        def _fake_noise(_in):
            return torch.from_numpy(rng.normal(0.0, 0.25, needed).astype(np.float32)), 0.25

        stub_model.inference.side_effect = _fake_noise
        outs_noise = [vc.process_audio(np.zeros(block, dtype=np.float32))[0] for _ in range(6)]
        stitched_noise = np.concatenate(outs_noise[2:])
        half_cf = vc.crossfade_frame // 2
        edge_rms_vals = []
        body_rms_vals = []
        for b in range(1, len(outs_noise[2:])):
            p = b * block
            edge_rms_vals.append(float(np.sqrt(np.mean(stitched_noise[p + half_cf - 256 : p + half_cf + 256] ** 2))))
            body_rms_vals.append(float(np.sqrt(np.mean(stitched_noise[p + vc.crossfade_frame : p + block] ** 2))))
        avg_diff_db = abs(20.0 * math.log10(np.mean(edge_rms_vals) / max(np.mean(body_rms_vals), 1e-8)))
        self.assertLess(avg_diff_db, 0.5)

    def test_generator_nsf_formant_shift_alias_free_and_jit(self):
        from voice_changer.RVC.inferencer.rvc_models.infer_pack.models import (
            GeneratorNSF,
            SynthesizerTrnMs768NSFsid,
        )

        # 1. Verify TorchScript compilation succeeds on SynthesizerTrnMs768NSFsid
        model = SynthesizerTrnMs768NSFsid(
            spec_channels=513,
            segment_size=32,
            inter_channels=192,
            hidden_channels=192,
            filter_channels=768,
            n_heads=2,
            n_layers=2,
            kernel_size=3,
            p_dropout=0.0,
            resblock="1",
            resblock_kernel_sizes=[3, 7],
            resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5]],
            upsample_rates=[10, 8, 2, 2],
            upsample_initial_channel=128,
            upsample_kernel_sizes=[16, 16, 4, 4],
            spk_embed_dim=10,
            gin_channels=256,
            sr=32000,
            is_half=False,
        )
        model.eval()
        model.remove_weight_norm()
        scripted = torch.jit.script(model)
        feats = torch.zeros(1, 30, 768)
        p_len = torch.tensor([30], dtype=torch.int64)
        pitch = torch.full((1, 30), 100, dtype=torch.int64)
        pitchf = torch.full((1, 30), 220.0, dtype=torch.float32)
        sid = torch.tensor([0], dtype=torch.int64)
        o, _, _ = scripted.infer(feats, p_len, pitch, pitchf, sid, skip_head=5, return_length=10, formant_length=12)
        self.assertEqual(o.shape[-1], 12 * 320)

        # 2. GeneratorNSF formant shift preserves output shape without waveform linear interpolation
        gen = GeneratorNSF(
            initial_channel=16,
            resblock="1",
            resblock_kernel_sizes=[3],
            resblock_dilation_sizes=[[1, 3, 5]],
            upsample_rates=[10, 8, 2, 2],
            upsample_initial_channel=32,
            upsample_kernel_sizes=[16, 16, 4, 4],
            gin_channels=0,
            sr=32000,
        )
        gen.eval()
        z = torch.zeros(1, 16, 10)
        f0 = torch.full((1, 10), 220.0 * (12.0 / 10.0))
        y = gen(z, f0, n_res=12)
        self.assertEqual(y.shape, (1, 1, 12 * 320))

    def test_reflect_kaiser_resampler_edge_flatness(self):
        from voice_changer.RVC.RVCr2 import ReflectKaiserResampler

        resampler = ReflectKaiserResampler(40000, 48000)
        n_in = 1600
        t = torch.arange(n_in, dtype=torch.float32) / 40000.0
        sig = 0.5 * torch.sin(2.0 * math.pi * 440.0 * t)
        out = resampler(sig)
        self.assertEqual(out.shape[0], 1920)
        out_np = out.numpy()
        # Compare edges directly against analytic 48 kHz sine (no zero-pad edge attenuation)
        t_48 = torch.arange(1920, dtype=torch.float32) / 48000.0
        ref_48 = (0.5 * torch.sin(2.0 * math.pi * 440.0 * t_48)).numpy()
        head_rms = float(np.sqrt(np.mean(out_np[:64] ** 2)))
        ref_head_rms = float(np.sqrt(np.mean(ref_48[:64] ** 2)))
        tail_rms = float(np.sqrt(np.mean(out_np[-64:] ** 2)))
        ref_tail_rms = float(np.sqrt(np.mean(ref_48[-64:] ** 2)))
        self.assertLess(abs(20.0 * math.log10(head_rms / ref_head_rms)), 0.1)
        self.assertLess(abs(20.0 * math.log10(tail_rms / ref_tail_rms)), 0.1)
        self.assertLess(float(np.max(np.abs(out_np - ref_48))), 0.01)
        self.assertLess(_compute_thd(out_np[128:-128], 440.0, 48000), 0.005)

    def test_stateful_hpf_and_split_band_deesser(self):
        from voice_changer.audio_effects.providers.simple.SimpleEffect import SimpleEffect
        from voice_changer.common.AudioDSP import StatefulHighPassFilter

        sr = 48000
        hpf = StatefulHighPassFilter(cutoff_hz=65.0)
        t = np.arange(sr, dtype=np.float32) / sr
        dc_rumble = (0.2 + 0.3 * np.sin(2.0 * math.pi * 25.0 * t)).astype(np.float32)
        out_rumble = hpf.process(dc_rumble, sr)
        tail_rms = float(np.sqrt(np.mean(out_rumble[sr // 2 :] ** 2)))
        self.assertLess(tail_rms, 0.05)

        hpf.reset()
        speech_250 = (0.3 * np.sin(2.0 * math.pi * 250.0 * t)).astype(np.float32)
        out_speech = hpf.process(speech_250, sr)
        in_rms = float(np.sqrt(np.mean(speech_250[sr // 2 :] ** 2)))
        pass_rms = float(np.sqrt(np.mean(out_speech[sr // 2 :] ** 2)))
        self.assertGreater(pass_rms / in_rms, 0.99)

        # Split-band De-Esser
        deesser = SimpleEffect("deesser", "output")
        deesser.set_parameters({"cutoff": 5000.0, "threshold": -25.0, "ratio": 6.0})
        quiet_sib = (0.01 * np.sin(2.0 * math.pi * 6500.0 * t[:2048])).astype(np.float32)
        out_quiet = deesser.process_numpy(quiet_sib, sr)
        self.assertTrue(np.allclose(out_quiet, quiet_sib, atol=1e-5))

        low_300 = (0.25 * np.sin(2.0 * math.pi * 300.0 * t[:8192])).astype(np.float32)
        sib_6500 = (0.4 * np.sin(2.0 * math.pi * 6500.0 * t[:8192])).astype(np.float32)
        mix = low_300 + sib_6500
        out_de = np.concatenate([deesser.process_numpy(mix[i : i + 1024], sr) for i in range(0, 8192, 1024)])
        # Measure 300 Hz vs 6500 Hz after attack settling
        spec_in = np.abs(np.fft.rfft(mix[4096:]))
        spec_out = np.abs(np.fft.rfft(out_de[4096:]))
        freqs = np.fft.rfftfreq(4096, d=1.0 / sr)
        idx_300 = int(np.argmin(np.abs(freqs - 300.0)))
        idx_6500 = int(np.argmin(np.abs(freqs - 6500.0)))
        self.assertGreater(spec_out[idx_300] / spec_in[idx_300], 0.98)
        self.assertLess(spec_out[idx_6500] / spec_in[idx_6500], 0.5)

    def test_deesser_dsp_quality(self):
        from voice_changer.audio_effects.providers.simple.SimpleEffect import SimpleEffect

        sr = 48000

        # 1. Split-mode phase continuity (no 180-deg bypass jump across threshold)
        de_split = SimpleEffect("deesser", "output")
        de_split.set_parameters({"mode": "split", "cutoff": 5000.0, "threshold": -25.0, "ratio": 6.0})
        t_ramp = np.arange(4096, dtype=np.float32) / sr
        amp = np.linspace(0.04, 0.14, 4096, dtype=np.float32)
        x_ramp = (amp * np.sin(2.0 * math.pi * 5000.0 * t_ramp)).astype(np.float32)
        y_ramp = np.concatenate([de_split.process_numpy(x_ramp[i : i + 1024], sr) for i in range(0, 4096, 1024)])
        for b in (1024, 2048, 3072):
            dx = abs(float(x_ramp[b] - x_ramp[b - 1]))
            dy = abs(float(y_ramp[b] - y_ramp[b - 1]))
            self.assertLessEqual(dy, 2.5 * dx + 1e-4)

        # 2. Bell-mode vocal air preservation (attenuates 6.5 kHz, preserves 300 Hz & 14 kHz)
        de_bell = SimpleEffect("deesser", "output")
        de_bell.set_parameters({
            "mode": "bell",
            "cutoff": 5000.0,
            "threshold": -25.0,
            "ratio": 6.0,
            "maxReduction": 12.0,
        })
        t8k = np.arange(8192, dtype=np.float32) / sr
        mix_air = (
            0.25 * np.sin(2.0 * math.pi * 300.0 * t8k)
            + 0.40 * np.sin(2.0 * math.pi * 6500.0 * t8k)
            + 0.15 * np.sin(2.0 * math.pi * 14000.0 * t8k)
        ).astype(np.float32)
        out_air = np.concatenate([de_bell.process_numpy(mix_air[i : i + 1024], sr) for i in range(0, 8192, 1024)])
        freqs = np.fft.rfftfreq(4096, d=1.0 / sr)
        spec_in = np.abs(np.fft.rfft(mix_air[4096:]))
        spec_out = np.abs(np.fft.rfft(out_air[4096:]))
        idx_300 = int(np.argmin(np.abs(freqs - 300.0)))
        idx_6500 = int(np.argmin(np.abs(freqs - 6500.0)))
        idx_14000 = int(np.argmin(np.abs(freqs - 14000.0)))
        self.assertGreater(spec_out[idx_300] / spec_in[idx_300], 0.98)
        self.assertLess(spec_out[idx_6500] / spec_in[idx_6500], 0.50)
        self.assertGreater(spec_out[idx_14000] / spec_in[idx_14000], 0.75)

        # 3. Relative spectral-balance gating (loud vowel immunity)
        de_rel = SimpleEffect("deesser", "output")
        de_rel.set_parameters({"mode": "bell", "cutoff": 5000.0, "threshold": -30.0, "ratio": 6.0})
        vowel = (
            0.60 * np.sin(2.0 * math.pi * 300.0 * t8k)
            + 0.05 * np.sin(2.0 * math.pi * 6500.0 * t8k)
        ).astype(np.float32)
        out_vowel = np.concatenate([de_rel.process_numpy(vowel[i : i + 1024], sr) for i in range(0, 8192, 1024)])
        spec_v_in = np.abs(np.fft.rfft(vowel[4096:]))
        spec_v_out = np.abs(np.fft.rfft(out_vowel[4096:]))
        self.assertGreater(spec_v_out[idx_6500] / spec_v_in[idx_6500], 0.90)

        # 4. Max reduction cap
        de_cap = SimpleEffect("deesser", "output")
        de_cap.set_parameters({
            "mode": "bell",
            "cutoff": 5000.0,
            "threshold": -35.0,
            "ratio": 10.0,
            "maxReduction": 6.0,
        })
        loud_sib = (0.80 * np.sin(2.0 * math.pi * 6500.0 * t8k)).astype(np.float32)
        out_cap = np.concatenate([de_cap.process_numpy(loud_sib[i : i + 1024], sr) for i in range(0, 8192, 1024)])
        cap_gain = float(np.sqrt(np.mean(out_cap[4096:] ** 2)) / np.sqrt(np.mean(loud_sib[4096:] ** 2)))
        self.assertGreaterEqual(cap_gain, 0.45)
        self.assertLessEqual(cap_gain, 0.60)

        # 5. Block-size invariance (sub-block-aligned 960 chunks vs single-shot, and 1024 tail sub-block)
        burst = (0.35 * np.sin(2.0 * math.pi * 6500.0 * t8k)).astype(np.float32)
        de_single = SimpleEffect("deesser", "output")
        de_single.set_parameters({"mode": "bell", "cutoff": 5000.0, "threshold": -25.0, "ratio": 6.0})
        out_single = de_single.process_numpy(burst, sr)

        de_chunked_960 = SimpleEffect("deesser", "output")
        de_chunked_960.set_parameters({"mode": "bell", "cutoff": 5000.0, "threshold": -25.0, "ratio": 6.0})
        out_chunked_960 = np.concatenate(
            [de_chunked_960.process_numpy(burst[i : i + 960], sr) for i in range(0, 8192, 960)]
        )
        self.assertLess(float(np.max(np.abs(out_chunked_960 - out_single))), 1e-5)

        de_chunked = SimpleEffect("deesser", "output")
        de_chunked.set_parameters({"mode": "bell", "cutoff": 5000.0, "threshold": -25.0, "ratio": 6.0})
        out_chunked = np.concatenate([de_chunked.process_numpy(burst[i : i + 1024], sr) for i in range(0, 8192, 1024)])
        self.assertLess(float(np.max(np.abs(out_chunked - out_single))), 2e-3)

    def test_dynamic_eq_dsp_quality(self):
        from voice_changer.audio_effects.providers.simple.SimpleEffect import SimpleEffect

        sr = 48000
        t8k = np.arange(8192, dtype=np.float32) / sr

        # 1. Below-threshold bypass (exact preservation)
        deq_quiet = SimpleEffect("dynamicEq", "output")
        deq_quiet.set_parameters({
            "frequency": 3500.0,
            "q": 2.0,
            "threshold": -20.0,
            "ratio": 3.0,
            "maxReduction": 6.0,
        })
        quiet_tone = (0.01 * np.sin(2.0 * math.pi * 3500.0 * t8k)).astype(np.float32)
        out_quiet = deq_quiet.process_numpy(quiet_tone, sr)
        self.assertTrue(np.allclose(out_quiet, quiet_tone, atol=1e-6))

        # 2. Above-threshold attenuation at 3500 Hz while preserving 300 Hz & 10 kHz
        deq_act = SimpleEffect("dynamicEq", "output")
        deq_act.set_parameters({
            "frequency": 3500.0,
            "q": 2.0,
            "threshold": -24.0,
            "ratio": 4.0,
            "maxReduction": 8.0,
            "attack": 2.0,
            "release": 75.0,
        })
        mix = (
            0.25 * np.sin(2.0 * math.pi * 300.0 * t8k)
            + 0.40 * np.sin(2.0 * math.pi * 3500.0 * t8k)
            + 0.15 * np.sin(2.0 * math.pi * 10000.0 * t8k)
        ).astype(np.float32)
        out_mix = np.concatenate([deq_act.process_numpy(mix[i : i + 960], sr) for i in range(0, 8192, 960)])
        freqs = np.fft.rfftfreq(4096, d=1.0 / sr)
        spec_in = np.abs(np.fft.rfft(mix[4096:]))
        spec_out = np.abs(np.fft.rfft(out_mix[4096:]))
        idx_300 = int(np.argmin(np.abs(freqs - 300.0)))
        idx_3500 = int(np.argmin(np.abs(freqs - 3500.0)))
        idx_10000 = int(np.argmin(np.abs(freqs - 10000.0)))
        self.assertGreater(spec_out[idx_300] / spec_in[idx_300], 0.95)
        self.assertLess(spec_out[idx_3500] / spec_in[idx_3500], 0.65)
        self.assertGreater(spec_out[idx_10000] / spec_in[idx_10000], 0.95)

        # 3. Max reduction cap enforcement (4 dB cap -> linear gain >= 10^(-4/20) = 0.631)
        deq_cap = SimpleEffect("dynamicEq", "output")
        deq_cap.set_parameters({
            "frequency": 3500.0,
            "q": 2.0,
            "threshold": -36.0,
            "ratio": 10.0,
            "maxReduction": 4.0,
            "attack": 1.0,
            "release": 50.0,
        })
        loud_whistle = (0.80 * np.sin(2.0 * math.pi * 3500.0 * t8k)).astype(np.float32)
        out_cap = np.concatenate([deq_cap.process_numpy(loud_whistle[i : i + 960], sr) for i in range(0, 8192, 960)])
        cap_gain = float(np.sqrt(np.mean(out_cap[4096:] ** 2)) / np.sqrt(np.mean(loud_whistle[4096:] ** 2)))
        self.assertGreaterEqual(cap_gain, 0.58)
        self.assertLessEqual(cap_gain, 0.70)

        # 4. Block-size invariance (960-sample sub-block-aligned chunks vs single-shot)
        burst = (0.35 * np.sin(2.0 * math.pi * 3500.0 * t8k)).astype(np.float32)
        deq_single = SimpleEffect("dynamicEq", "output")
        deq_single.set_parameters({"frequency": 3500.0, "q": 2.0, "threshold": -24.0, "ratio": 3.0, "maxReduction": 6.0})
        out_single = deq_single.process_numpy(burst, sr)

        deq_chunked = SimpleEffect("dynamicEq", "output")
        deq_chunked.set_parameters({"frequency": 3500.0, "q": 2.0, "threshold": -24.0, "ratio": 3.0, "maxReduction": 6.0})
        out_chunked = np.concatenate([deq_chunked.process_numpy(burst[i : i + 960], sr) for i in range(0, 8192, 960)])
        self.assertLess(float(np.max(np.abs(out_chunked - out_single))), 1e-5)

        # 5. Parameter change smoothness (no click when changing frequency)
        deq_smooth = SimpleEffect("dynamicEq", "output")
        deq_smooth.set_parameters({"frequency": 3500.0, "q": 2.0, "threshold": -24.0, "ratio": 4.0, "maxReduction": 6.0})
        y1 = deq_smooth.process_numpy(burst[:960], sr)
        deq_smooth.set_parameters({"frequency": 4200.0, "q": 2.5, "threshold": -24.0, "ratio": 4.0, "maxReduction": 6.0})
        y2 = deq_smooth.process_numpy(burst[960:1920], sr)
        dx = abs(float(burst[960] - burst[959]))
        dy = abs(float(y2[0] - y1[-1]))
        self.assertLessEqual(dy, 3.0 * dx + 1e-3)

    def test_transient_shaper_dsp_quality(self):
        from voice_changer.audio_effects.providers.simple.SimpleEffect import SimpleEffect

        sr = 48000

        # 1. Silence / low-level noise floor immunity (-70 dBFS noise must not be amplified)
        ts_noise = SimpleEffect("transientShaper", "output")
        ts_noise.set_parameters({"attack": 9.0, "sustain": 3.0, "sensitivity": 2.0, "sidechainHpf": 1200.0})
        rng = np.random.default_rng(42)
        noise = (0.0003 * rng.standard_normal(4800)).astype(np.float32)  # ~ -70 dBFS
        out_noise = ts_noise.process_numpy(noise, sr)
        in_noise_rms = float(np.sqrt(np.mean(noise ** 2)))
        out_noise_rms = float(np.sqrt(np.mean(out_noise ** 2)))
        self.assertLess(abs(out_noise_rms - in_noise_rms) / (in_noise_rms + 1e-12), 0.02)

        # 2. Transient onset boost vs steady-state tail at 3 kHz
        n_total = 9600  # 200 ms
        t = np.arange(n_total, dtype=np.float32) / sr
        env = np.ones(n_total, dtype=np.float32) * 0.15
        env[:480] = 0.0  # 10 ms initial silence
        # Sharp onset at sample 480 -> 0.55 decaying to 0.25 steady tail
        decay_len = 960
        env[480 : 480 + decay_len] = np.linspace(0.55, 0.25, decay_len, dtype=np.float32)
        env[480 + decay_len :] = 0.25
        burst_3k = (env * np.sin(2.0 * math.pi * 3000.0 * t)).astype(np.float32)

        ts_boost = SimpleEffect("transientShaper", "output")
        ts_boost.set_parameters({"attack": 6.0, "sustain": 0.0, "sensitivity": 2.0, "sidechainHpf": 1200.0})
        out_3k = ts_boost.process_numpy(burst_3k, sr)

        onset_in_rms = float(np.sqrt(np.mean(burst_3k[480:960] ** 2)))
        onset_out_rms = float(np.sqrt(np.mean(out_3k[480:960] ** 2)))
        tail_in_rms = float(np.sqrt(np.mean(burst_3k[7200:9600] ** 2)))
        tail_out_rms = float(np.sqrt(np.mean(out_3k[7200:9600] ** 2)))
        self.assertGreater(onset_out_rms / onset_in_rms, 1.25)
        self.assertLess(abs(tail_out_rms / tail_in_rms - 1.0), 0.10)

        # 3. Sidechain HPF selectivity: 100 Hz burst barely affected when sidechainHpf=1200 Hz
        env_100 = env.copy()
        ramp_len = 144  # 3 ms smooth onset ramp to avoid artificial 1-sample step click
        env_100[480 : 480 + ramp_len] = np.linspace(0.0, 0.55, ramp_len, dtype=np.float32)
        env_100[480 + ramp_len : 480 + decay_len] = np.linspace(0.55, 0.25, decay_len - ramp_len, dtype=np.float32)
        burst_100 = (env_100 * np.sin(2.0 * math.pi * 100.0 * t)).astype(np.float32)
        ts_hpf = SimpleEffect("transientShaper", "output")
        ts_hpf.set_parameters({"attack": 6.0, "sustain": 0.0, "sensitivity": 2.0, "sidechainHpf": 1200.0})
        out_100 = ts_hpf.process_numpy(burst_100, sr)
        onset_100_in = float(np.sqrt(np.mean(burst_100[480:960] ** 2)))
        onset_100_out = float(np.sqrt(np.mean(out_100[480:960] ** 2)))
        self.assertLess(onset_100_out / onset_100_in, 1.08)

        # 4. Block-size invariance (960-sample chunks vs single-shot)
        ts_single = SimpleEffect("transientShaper", "output")
        ts_single.set_parameters({"attack": 4.0, "sustain": -2.0, "sensitivity": 1.5, "sidechainHpf": 1200.0})
        out_single = ts_single.process_numpy(burst_3k, sr)

        ts_chunked = SimpleEffect("transientShaper", "output")
        ts_chunked.set_parameters({"attack": 4.0, "sustain": -2.0, "sensitivity": 1.5, "sidechainHpf": 1200.0})
        out_chunked = np.concatenate([ts_chunked.process_numpy(burst_3k[i : i + 960], sr) for i in range(0, n_total, 960)])
        self.assertLess(float(np.max(np.abs(out_chunked - out_single))), 1e-5)

    def test_dual_stage_deesser_and_whistle_band(self):
        from voice_changer.audio_effects.providers.simple.SimpleProvider import SimpleProvider

        provider = SimpleProvider()
        self.assertTrue(provider.validate_effect_parameters("deesser", {"cutoff": 10000, "threshold": -30, "ratio": 4.0}))
        self.assertTrue(provider.validate_effect_parameters("dynamicEq", {"frequency": 3500, "q": 2.0, "threshold": -24, "ratio": 3.0, "maxReduction": 4.5}))
        self.assertTrue(provider.validate_effect_parameters("transientShaper", {"attack": 2.5, "sustain": 0.0, "sensitivity": 1.5, "sidechainHpf": 1200}))
        self.assertTrue(provider.validate_effect_parameters("resonanceSuppressor", {"frequencyRange": "whistle"}))

        de_high = provider.create_effect("deesser", "output", order=4)
        de_high.set_parameters({"cutoff": 10000, "threshold": -30, "ratio": 6.0, "mode": "bell"})
        self.assertEqual(de_high.parameters["cutoff"], 10000)

        dyneq = provider.create_effect("dynamicEq", "output", order=1)
        self.assertEqual(dyneq.parameters["frequency"], 3500)

        ts = provider.create_effect("transientShaper", "output", order=2)
        self.assertEqual(ts.parameters["attack"], 2.5)

        # Verify resonanceSuppressor with frequencyRange="whistle" attenuates 3500 Hz peak while preserving 1000 Hz
        sr = 48000
        n = 16384
        t = np.arange(n, dtype=np.float32) / sr
        rng = np.random.default_rng(7)
        sig = (
            0.03 * rng.standard_normal(n).astype(np.float32)
            + 0.25 * np.sin(2.0 * math.pi * 1000.0 * t)
            + 0.35 * np.sin(2.0 * math.pi * 3500.0 * t)
        ).astype(np.float32)
        rs = provider.create_effect("resonanceSuppressor", "output", order=0)
        rs.set_parameters({"threshold": 4.0, "amount": 0.8, "frequencyRange": "whistle"})
        out_rs = np.concatenate([rs.process_numpy(sig[i : i + 1024], sr) for i in range(0, n, 1024)])
        # Account for 512-sample OLA latency by comparing steady spectral bins in tail
        freqs = np.fft.rfftfreq(4096, d=1.0 / sr)
        spec_in = np.abs(np.fft.rfft(sig[8192 : 8192 + 4096]))
        spec_out = np.abs(np.fft.rfft(out_rs[8192 : 8192 + 4096]))
        idx_1000 = int(np.argmin(np.abs(freqs - 1000.0)))
        idx_3500 = int(np.argmin(np.abs(freqs - 3500.0)))
        self.assertGreater(spec_out[idx_1000] / spec_in[idx_1000], 0.90)
        self.assertLess(spec_out[idx_3500] / spec_in[idx_3500], 0.65)

    def test_harmonic_exciter_v2(self):
        from voice_changer.audio_effects.providers.simple.SimpleEffect import SimpleEffect

        sr = 48000
        t = np.arange(sr, dtype=np.float64) / sr
        freqs = np.fft.rfftfreq(sr // 2, d=1.0 / sr)
        win = np.hanning(sr // 2)

        def spec(y):
            return np.abs(np.fft.rfft(np.asarray(y[sr // 2 :], dtype=np.float64) * win))

        def db_at(Y, f):
            return 20.0 * np.log10(Y[int(np.argmin(np.abs(freqs - f)))] + 1e-12)

        def make(params=None):
            e = SimpleEffect("exciter", "output")
            e.set_parameters(params or {})
            return e

        # 1. Fundamental linear gain leakage < 0.1 dB (4 kHz, A=0.05, default params)
        x_4k = (0.05 * np.sin(2.0 * math.pi * 4000.0 * t)).astype(np.float32)
        out_4k = make().process_numpy(x_4k, sr)
        S_in = spec(x_4k)
        S_out = spec(out_4k)
        self.assertLess(abs(db_at(S_out, 4000.0) - db_at(S_in, 4000.0)), 0.1)

        # 3. Default params H2 and H3 in [-45, -25] dB relative to fundamental
        h2_def = db_at(S_out, 8000.0) - db_at(S_out, 4000.0)
        h3_def = db_at(S_out, 12000.0) - db_at(S_out, 4000.0)
        self.assertGreaterEqual(h2_def, -45.0)
        self.assertLessEqual(h2_def, -25.0)
        self.assertGreaterEqual(h3_def, -45.0)
        self.assertLessEqual(h3_def, -25.0)

        # 2. Level independence across A in {0.01, 0.1, 0.3}: H2 and H3 spread < 1.0 dB
        h2_vals, h3_vals = [], []
        for amp in (0.01, 0.1, 0.3):
            sig = (amp * np.sin(2.0 * math.pi * 4000.0 * t)).astype(np.float32)
            Y = spec(make().process_numpy(sig, sr))
            fund = db_at(Y, 4000.0)
            h2_vals.append(db_at(Y, 8000.0) - fund)
            h3_vals.append(db_at(Y, 12000.0) - fund)
        self.assertLess(max(h2_vals) - min(h2_vals), 1.0)
        self.assertLess(max(h3_vals) - min(h3_vals), 1.0)

        # 4. Low-frequency pass-through (300 Hz, A=0.3): RMS ratio in [0.99, 1.01]
        x_300 = (0.3 * np.sin(2.0 * math.pi * 300.0 * t)).astype(np.float32)
        out_300 = make().process_numpy(x_300, sr)
        rms_in = float(np.sqrt(np.mean(x_300[sr // 2 :].astype(np.float64) ** 2)))
        rms_out = float(np.sqrt(np.mean(out_300[sr // 2 :].astype(np.float64) ** 2)))
        rms_ratio = rms_out / rms_in
        self.assertGreaterEqual(rms_ratio, 0.99)
        self.assertLessEqual(rms_ratio, 1.01)

        # 5. Streaming chunk consistency (480-sample chunks vs full-length)
        noise = (np.random.RandomState(0).randn(sr) * 0.1).astype(np.float32)
        out_full = make().process_numpy(noise, sr)
        e_chunk = make()
        out_chunked = np.concatenate([e_chunk.process_numpy(noise[i : i + 480], sr) for i in range(0, sr, 480)])
        self.assertLess(float(np.max(np.abs(out_full - out_chunked))), 1e-5)

        # 6. Aliasing suppression (7 kHz, A=0.3, drive=5.0, mix=1.0)
        x_7k = (0.3 * np.sin(2.0 * math.pi * 7000.0 * t)).astype(np.float32)
        out_7k = make({"drive": 5.0, "mix": 1.0}).process_numpy(x_7k, sr)
        Y_7k = spec(out_7k)
        fund_7k = db_at(Y_7k, 7000.0)
        self.assertLessEqual(db_at(Y_7k, 6000.0) - fund_7k, -55.0)
        self.assertLessEqual(db_at(Y_7k, 1000.0) - fund_7k, -65.0)

        # 7. Tiny signal numerical stability
        tiny = (np.random.RandomState(1).randn(4800) * 1e-5).astype(np.float32)
        out_tiny = make().process_numpy(tiny, sr)
        self.assertTrue(np.all(np.isfinite(out_tiny)))

    def test_lookahead_size_buffer_alignment_and_offline(self):
        settings = VoiceChangerSettings()
        settings.inputSampleRate = 48000
        settings.outputSampleRate = 48000
        settings.crossFadeOverlapSize = 0.04
        settings.extraConvertSize = 0.1
        settings.serverReadChunkSize = 24
        settings.lookaheadSize = 0.02  # 20 ms -> 2 frames
        settings.rmsMixRate = 1.0

        slot = RVCModelSlot(samplingRate=48000, f0=True)
        rvc = RVCr2(slot, settings)
        captured = {}

        class MockPipe:
            use_f0 = True
            last_f0_smoothed = None
            pitchExtractor = MagicMock()

            def exec(
                self,
                sid,
                audio,
                pitch,
                pitchf,
                f0_up_key,
                index_rate,
                audio_feats_len,
                silence_front,
                embOutputLayer,
                useFinalProj,
                skip_head,
                return_length,
                protect,
                **kwargs,
            ):
                captured["tail_frames"] = kwargs.get("tail_frames", 0)
                captured["feats_len"] = audio_feats_len
                captured["return_length"] = return_length
                return torch.full((return_length * 480,), 0.1, dtype=torch.float32)

        rvc.pipeline = MockPipe()
        rvc.resampler_in = CausalPolyphaseResampler(48000, 16000)
        rvc.resampler_out = BypassResampler()
        rvc.realloc(3072, int(0.1 * 48000), int(0.04 * 48000), int(0.016 * 48000))

        self.assertEqual(rvc.tail_frames, 2)
        self.assertEqual(rvc.convert_feature_size_16k, rvc.skip_head + rvc.return_length + 2)

        # Feed 2 chunks: first quiet speech, second loud spike that sits in lookahead tail for chunk 1's decoded window
        chunk_quiet = 0.05 * np.sin(2.0 * math.pi * 220.0 * np.arange(3072, dtype=np.float32) / 48000.0)
        out1, _ = rvc.inference(chunk_quiet, bypass_silence_gate=True)
        self.assertEqual(captured["tail_frames"], 2)
        self.assertEqual(out1.shape[0], rvc.return_length * 480)

        out_off, out_sr = rvc.convert_offline(chunk_quiet, 48000)
        self.assertEqual(out_sr, 48000)
        self.assertEqual(out_off.shape[0], 3072)

    def test_dfn3_ola_continuity_and_server_audio_no_double_ns(self):
        from voice_changer.common import ServerDFN3 as dfn3_mod

        inst = dfn3_mod.ServerDFN3.__new__(dfn3_mod.ServerDFN3)
        inst.sample_rate = 48000
        inst._proc_sr = 48000
        inst._hop = 480
        inst.available = True
        inst._model = object()
        inst._df_state = MagicMock()
        inst._atten_lim_db = 18.0
        inst._resampler_in = None
        inst._resampler_out = None
        inst._lookahead = 2 * 480
        inst._ctx_len = 56 * 480
        inst._ola_len = 480
        ola_lin = np.linspace(0.0, 1.0, 480, dtype=np.float32)
        inst._ola_fade_in = np.square(np.sin(0.5 * math.pi * ola_lin)).astype(np.float32)
        inst._ola_fade_out = np.square(np.cos(0.5 * math.pi * ola_lin)).astype(np.float32)
        inst._init_out_pad = 3 * 480
        inst.reset()

        call_idx = {"n": 0}

        def _fake_enhance(_model, _state, audio_t, atten_lim_db=18.0):
            call_idx["n"] += 1
            # Block 1 outputs +0.4, Block 2 outputs -0.4 so hard splice would have a 0.8 jump
            val = 0.4 if call_idx["n"] == 1 else -0.4
            return torch.full_like(audio_t, val)

        with patch.object(dfn3_mod, "_df_enhance", side_effect=_fake_enhance):
            # Prime initial output FIFO pad, then capture two consecutive blocks
            _ = inst.process(np.zeros(1440, dtype=np.float32))
            b1 = inst.process(np.zeros(960, dtype=np.float32))
            b2 = inst.process(np.zeros(960, dtype=np.float32))
            combined = np.concatenate([b1, b2])
            max_diff = float(np.max(np.abs(np.diff(combined))))
            # Smooth OLA transition over 480 samples instead of a 0.8 instantaneous step jump
            self.assertLess(max_diff, 0.02)

        # Verify ServerAudio bypasses WebRTC NS when DFN3 is active and available
        settings = VoiceChangerSettings()
        settings.noiseSuppression = True
        settings.noiseSuppression2 = True
        sa = ServerAudio(MagicMock(), settings)
        sa._out_sr = 48000

        mock_dfn = MagicMock()
        mock_dfn.available = True
        mock_dfn.sample_rate = 48000
        mock_dfn.strength = "medium"
        with patch("voice_changer.Local.ServerAudio.ServerDFN3", return_value=mock_dfn):
            sa._sync_audio_processing_state(active=True)
        self.assertIs(sa._dfn3, mock_dfn)
        self.assertIsNone(sa._ns_processor)

    def test_speech_rms_mix_rate_envelope(self):
        from voice_changer.common.AudioDSP import apply_speech_rms_envelope

        t_16k = torch.arange(3200, dtype=torch.float32) / 16000.0
        t_48k = torch.arange(9600, dtype=torch.float32) / 48000.0
        # Model output at steady 0.2 amplitude 250 Hz
        out_48k = 0.2 * torch.sin(2.0 * math.pi * 250.0 * t_48k)

        # Rate 0.0 -> pure untouched model dynamics
        in_loud = 0.8 * torch.sin(2.0 * math.pi * 250.0 * t_16k)
        res_zero, _ = apply_speech_rms_envelope(in_loud, out_48k, 48000, rms_mix_rate=0.0)
        self.assertTrue(torch.allclose(res_zero, out_48k))

        # Rate 0.5 -> smoothly scales upward toward input speech loudness
        res_half, prev_g = apply_speech_rms_envelope(in_loud, out_48k, 48000, rms_mix_rate=0.5)
        self.assertGreater(float(res_half.abs().max()), 0.28)
        self.assertLess(float(res_half.abs().max()), 0.55)
        self.assertIsNotNone(prev_g)

        # Sub-sonic 35 Hz rumble on input is suppressed by speech-band HP weighting
        rumble_in = 0.8 * torch.sin(2.0 * math.pi * 35.0 * t_16k)
        res_rumble, _ = apply_speech_rms_envelope(rumble_in, out_48k, 48000, rms_mix_rate=1.0)
        self.assertLess(float(res_rumble.abs().max()), 0.22)

    def test_continuous_protect_and_singing_vibrato_preservation(self):
        # 1. Singing mode preserves 6 Hz vibrato peaks while removing extreme >3 st single-frame spikes
        t_frames = np.arange(40, dtype=np.float32) * 0.010
        vibrato = 220.0 * np.power(2.0, (1.2 * np.sin(2.0 * math.pi * 6.0 * t_frames)) / 12.0)
        f0_vib = torch.from_numpy(vibrato.astype(np.float32))
        f0_spiked = f0_vib.clone()
        f0_spiked[20] *= 2.0  # +12 st single-frame octave error

        out_sing = Pipeline._stabilize_f0(f0_spiked, pitch_mode="singing")
        # Extreme spike at frame 20 removed
        self.assertAlmostEqual(float(out_sing[20].item()), float(f0_vib[20].item()), delta=15.0)
        # Vibrato peaks elsewhere preserved untouched
        self.assertTrue(torch.allclose(out_sing[:18], f0_vib[:18], atol=1e-3))

        # 2. Continuous voicing confidence produces intermediate protect blending
        captured = {}

        class DummyEmbedder:
            def extract_features(self, feats, embOutputLayer=9, useFinalProj=True):
                n_frames = feats.shape[1] // 320
                return torch.zeros((1, n_frames, 768), dtype=feats.dtype, device=feats.device)

        class ConfPitchExtractor:
            def extract_with_confidence(self, audio, sr, window):
                n_frames = audio.shape[0] // window + 1
                return (
                    torch.full((n_frames,), 200.0, dtype=torch.float32, device=audio.device),
                    torch.full((n_frames,), 0.5, dtype=torch.float32, device=audio.device),
                )

        class CaptureInferencer:
            is_refinegan = False

            def infer(self, feats, p_len, pitch, pitchf, sid, skip_head, return_length, formant_length):
                captured["feats"] = feats.clone()
                return torch.zeros(return_length * 400, dtype=torch.float32, device=feats.device)

        index_vecs = torch.ones((4, 768), dtype=torch.float32)
        mock_index = MagicMock()
        mock_index.search.return_value = (
            torch.full((15, 8), 0.1, dtype=torch.float32),
            torch.zeros((15, 8), dtype=torch.int64),
        )
        pipe = Pipeline(
            embedder=DummyEmbedder(),
            inferencer=CaptureInferencer(),
            pitchExtractor=ConfPitchExtractor(),
            index=mock_index,
            index_reconstruct=index_vecs,
            use_f0=True,
            model_sr=40000,
            embChannels=768,
        )
        try:
            # Mock _search_index_with_gate to return unit vector with gate=1.0 cleanly regardless of tensor length
            with patch.object(
                pipe,
                "_search_index_with_gate",
                side_effect=lambda q, top_k=8, **_kw: (
                    torch.ones_like(q),
                    torch.ones((q.shape[0], 1), dtype=torch.float32, device=q.device),
                ),
            ):
                pipe.exec(
                    sid=0,
                    audio=torch.zeros(30 * 160, dtype=torch.float32),
                    pitch=None,
                    pitchf=None,
                    f0_up_key=0.0,
                    index_rate=1.0,
                    audio_feats_len=30,
                    silence_front=0,
                    embOutputLayer=9,
                    useFinalProj=True,
                    skip_head=10,
                    return_length=20,
                    protect=0.0,
                )
            # protect=0.0 + conf=0.5 -> blended weight == 0.5 (neither 0.0 nor 1.0)
            mean_val = float(captured["feats"][0, 10:].mean().item())
            self.assertAlmostEqual(mean_val, 0.5, delta=0.05)
        finally:
            pipe._executor.shutdown(wait=True)

    def test_faiss_index_outlier_distance_gating(self):
        pipe = Pipeline.__new__(Pipeline)
        pipe.device = torch.device("cpu")
        pipe.use_gpu_index = False
        pipe.use_torch_gpu_index = True
        pipe.index_reconstruct = torch.tensor([[1.0, 0.0, 0.0], [0.9, 0.1, 0.0]], dtype=torch.float32)
        pipe._gpu_index_norms = torch.sum(pipe.index_reconstruct ** 2, dim=1)

        in_domain = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
        threshold_outlier = torch.tensor([[0.4, -math.sqrt(0.84), 0.0]], dtype=torch.float32)  # rel_dist == 1.2
        far_outlier = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32)
        _, gate_in = pipe._search_index_with_gate(in_domain, top_k=1)
        _, gate_out_default = pipe._search_index_with_gate(far_outlier, top_k=1)
        _, gate_in_full = pipe._search_index_with_gate(in_domain, top_k=1, gate_strength=1.0)
        _, gate_thresh_full = pipe._search_index_with_gate(threshold_outlier, top_k=1, gate_strength=1.0)
        _, gate_out_full = pipe._search_index_with_gate(far_outlier, top_k=1, gate_strength=1.0)
        _, gate_out_off = pipe._search_index_with_gate(far_outlier, top_k=1, gate_strength=0.0)
        self.assertAlmostEqual(float(gate_in.item()), 1.0, places=4)
        self.assertAlmostEqual(float(gate_out_default.item()), 0.0, places=4)
        self.assertAlmostEqual(float(gate_in_full.item()), 1.0, places=4)
        self.assertAlmostEqual(float(gate_thresh_full.item()), 0.0, places=4)
        self.assertAlmostEqual(float(gate_out_full.item()), 0.0, places=4)
        self.assertAlmostEqual(float(gate_out_off.item()), 1.0, places=4)

    def test_index_search_device_setting_and_dispatch(self):
        settings = VoiceChangerSettings()
        self.assertEqual(settings.indexSearchDevice, "auto")

        settings.indexSearchDevice = "CPU"
        self.assertEqual(settings.indexSearchDevice, "cpu")
        settings.indexSearchDevice = "Gpu"
        self.assertEqual(settings.indexSearchDevice, "gpu")
        settings.indexSearchDevice = "invalid_backend"
        self.assertEqual(settings.indexSearchDevice, "gpu")
        settings.indexSearchDevice = "auto"
        self.assertEqual(settings.indexSearchDevice, "auto")

        pipe = Pipeline.__new__(Pipeline)
        pipe.device = torch.device("cpu")
        pipe.use_gpu_index = False
        pipe.use_torch_gpu_index = True
        pipe.index_reconstruct = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
        pipe._gpu_index_norms = torch.sum(pipe.index_reconstruct ** 2, dim=1)

        mock_index = MagicMock()
        mock_index.ntotal = 2
        mock_index.search.return_value = (
            torch.tensor([[0.0]], dtype=torch.float32),
            torch.tensor([[0]], dtype=torch.int64),
        )
        pipe.index = mock_index

        q = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)

        # Auto and GPU modes should use the PyTorch GPU path without calling CPU FAISS
        out_auto, _ = pipe._search_index_with_gate(q, top_k=1, search_device="auto")
        out_gpu, _ = pipe._search_index_with_gate(q, top_k=1, search_device="gpu")
        self.assertEqual(mock_index.search.call_count, 0)
        self.assertTrue(torch.allclose(out_auto, pipe.index_reconstruct[0]))
        self.assertTrue(torch.allclose(out_gpu, pipe.index_reconstruct[0]))

        # CPU mode should bypass use_torch_gpu_index and call self.index.search
        out_cpu, _ = pipe._search_index_with_gate(q, top_k=1, search_device="cpu")
        self.assertEqual(mock_index.search.call_count, 1)
        self.assertTrue(torch.allclose(out_cpu, pipe.index_reconstruct[0]))

    def test_index_search_device_cpu_releases_vram_and_restores_fp32_gpu(self):
        # 1. Default settings reflect edge-preserving smoothing & right-context lookahead
        settings = VoiceChangerSettings()
        self.assertAlmostEqual(settings.indexGateStrength, 1.0, places=4)
        self.assertAlmostEqual(settings.indexSmooth, 0.35, places=4)
        self.assertEqual(settings.indexTopK, 5)
        self.assertAlmostEqual(settings.lookaheadSize, 0.02, places=4)

        # 2. Switching to CPU offloads GPU tensors, clears cached norms, and empties CUDA cache
        cpu_bank = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
        fake_gpu_bank = MagicMock()
        fake_gpu_bank.device = torch.device("cuda", 0)
        fake_gpu_bank.detach.return_value.to.return_value.contiguous.return_value = cpu_bank

        pipe = Pipeline.__new__(Pipeline)
        pipe.device = torch.device("cuda", 0)
        pipe.use_index = True
        pipe.use_gpu_index = False
        pipe.use_torch_gpu_index = True
        pipe.index_reconstruct = fake_gpu_bank
        pipe._gpu_index_norms = MagicMock()
        pipe._gpu_index_norms_match = MagicMock()
        pipe._index_search_device = "auto"

        with (
            patch("voice_changer.RVC.pipeline.Pipeline.torch.cuda.is_available", return_value=True),
            patch("voice_changer.RVC.pipeline.Pipeline.torch.cuda.empty_cache") as mock_empty_cache,
        ):
            pipe.set_index_search_device("cpu")

        fake_gpu_bank.detach.return_value.to.assert_called_once_with(device="cpu", dtype=torch.float32)
        self.assertIs(pipe.index_reconstruct, cpu_bank)
        self.assertIsNone(pipe._gpu_index_norms)
        self.assertIsNone(pipe._gpu_index_norms_match)
        self.assertFalse(pipe.use_torch_gpu_index)
        self.assertEqual(pipe._index_search_device, "cpu")
        mock_empty_cache.assert_called_once_with()

        # 3. CPU fallback works cleanly when index_reconstruct resides on CPU
        pipe.device = torch.device("cpu")
        mock_index = MagicMock()
        mock_index.ntotal = 2
        mock_index.search.return_value = (
            torch.tensor([[0.01, 2.0]], dtype=torch.float32),
            torch.tensor([[0, 1]], dtype=torch.int64),
        )
        pipe.index = mock_index
        out_cpu_k2, _ = pipe._search_index_with_gate(
            torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32),
            top_k=2,
            search_device="cpu",
        )
        self.assertEqual(out_cpu_k2.device, pipe.device)
        self.assertGreater(float(out_cpu_k2[0, 0]), 0.99)

        # 4. RVCr2.update_settings delegates indexSearchDevice changes to pipeline.set_index_search_device
        slot = RVCModelSlot(samplingRate=48000, f0=True)
        rvc = RVCr2(slot, settings)
        rvc.pipeline = MagicMock()
        rvc.update_settings("indexSearchDevice", "cpu", "auto")
        rvc.pipeline.set_index_search_device.assert_called_once_with("cpu")

        # 5. If CUDA is available on this machine, verify real FP32 GPU promotion & CPU offload
        if torch.cuda.is_available():
            real_pipe = Pipeline.__new__(Pipeline)
            real_pipe.device = torch.device("cuda", 0)
            real_pipe.use_index = True
            real_pipe.use_gpu_index = False
            real_pipe.use_torch_gpu_index = False
            real_pipe.index_reconstruct = cpu_bank.clone()
            real_pipe._gpu_index_norms = None
            real_pipe._gpu_index_norms_match = None
            real_pipe._index_search_device = "cpu"

            real_pipe.set_index_search_device("gpu")
            self.assertTrue(real_pipe.use_torch_gpu_index)
            self.assertEqual(real_pipe.index_reconstruct.device.type, "cuda")
            self.assertEqual(real_pipe.index_reconstruct.dtype, torch.float16)
            self.assertEqual(real_pipe._gpu_index_norms.dtype, torch.float32)
            self.assertIsNotNone(real_pipe._gpu_index_norms_match)
            self.assertEqual(real_pipe._gpu_index_norms_match.dtype, torch.float16)

            real_pipe.set_index_search_device("cpu")
            self.assertFalse(real_pipe.use_torch_gpu_index)
            self.assertEqual(real_pipe.index_reconstruct.device.type, "cpu")
            self.assertEqual(real_pipe.index_reconstruct.dtype, torch.float32)
            self.assertIsNone(real_pipe._gpu_index_norms)
            self.assertIsNone(real_pipe._gpu_index_norms_match)

    def test_realtime_gc_scheduler_idle_and_safety_cap(self):
        import gc
        from voice_changer.utils.RealtimeGC import RealtimeGCScheduler

        was_enabled = gc.isenabled()
        gc.enable()
        clock = {"t": 100.0}
        with patch("voice_changer.utils.RealtimeGC.time.monotonic", side_effect=lambda: clock["t"]):
            sched = RealtimeGCScheduler(
                min_voiced_for_idle_gc=3,
                min_idle_interval_sec=5.0,
                min_idle_frames=4,
                min_idle_duration_sec=1.0,
                deep_idle_duration_sec=4.0,
                full_gc_interval_sec=20.0,
                min_voiced_for_full_gc=6,
                safety_gen0_chunks=6,
                safety_gen1_chunks=12,
                safety_max_interval_sec=90.0,
            )
            try:
                sched.begin_voiced()
                self.assertFalse(gc.isenabled())

                # Before safety cap, end_voiced does not collect
                for _ in range(4):
                    self.assertEqual(sched.end_voiced(), 0)

                # 1. No GC on silence onset (< min_idle_frames or < min_idle_duration_sec),
                # even when begin_voiced() is called before each silent frame (process_audio flow)
                with patch("voice_changer.utils.RealtimeGC.gc.collect", return_value=7) as mock_collect:
                    clock["t"] = 106.0  # past min_idle_interval_sec
                    for _ in range(3):
                        sched.begin_voiced()
                        clock["t"] += 0.5  # reaches 1.5s elapsed, but only 3 idle frames (< 4)
                        self.assertEqual(sched.on_idle_frame(), 0)
                    mock_collect.assert_not_called()

                    # 2. Brief silence interrupted by end_voiced() resets the idle streak
                    sched.begin_voiced()
                    self.assertEqual(sched.end_voiced(), 0)
                    clock["t"] += 0.2
                    # Next silence onset must wait again for both min_idle_frames and min_idle_duration_sec
                    for _ in range(3):
                        sched.begin_voiced()
                        clock["t"] += 0.2  # 0.6s < 1.0s
                        self.assertEqual(sched.on_idle_frame(), 0)
                    # 4th idle frame still < min_idle_duration_sec (0.8s < 1.0s)
                    sched.begin_voiced()
                    clock["t"] += 0.2
                    self.assertEqual(sched.on_idle_frame(), 0)
                    mock_collect.assert_not_called()

                    # 3. Sustained silence (>= min_idle_frames and >= min_idle_duration_sec) triggers gen-1 GC
                    sched.begin_voiced()
                    clock["t"] += 0.5  # total idle elapsed 1.1s >= 1.0s, frame 5 >= 4
                    self.assertEqual(sched.on_idle_frame(), 7)
                    mock_collect.assert_called_once_with(1)
                    # Subsequent idle frames do not re-trigger gen-1 GC
                    clock["t"] += 0.5
                    self.assertEqual(sched.on_idle_frame(), 0)
                    mock_collect.assert_called_once_with(1)

                # 4. Deep sustained silence triggers gen-2 GC once when voiced & cooldown criteria are met
                with patch("voice_changer.utils.RealtimeGC.gc.collect", return_value=11) as mock_collect:
                    # Accumulate 1 more voiced chunk (5 + 1 = 6 == min_voiced_for_full_gc)
                    sched.begin_voiced()
                    sched.end_voiced()
                    clock["t"] = 121.0  # >= full_gc_interval_sec (20.0s from 100.0)
                    for _ in range(3):
                        clock["t"] += 1.5
                        self.assertEqual(sched.on_idle_frame(), 0)  # < 4 frames
                    clock["t"] += 1.0  # frame 4, idle_elapsed = 4.0s >= 4.0s
                    self.assertEqual(sched.on_idle_frame(), 11)
                    mock_collect.assert_called_once_with(2)
                    # Immediate subsequent deep idle frame does not re-trigger gen-2
                    clock["t"] += 5.0
                    self.assertEqual(sched.on_idle_frame(), 0)
                    mock_collect.assert_called_once_with(2)

                # 5. Safety cap triggers gen0 at 6 chunks and gen1 at 12 chunks
                with patch("voice_changer.utils.RealtimeGC.gc.collect", return_value=3) as mock_collect:
                    for _ in range(6):
                        sched.end_voiced()
                    mock_collect.assert_called_once_with(0)
                    for _ in range(6):
                        sched.end_voiced()
                    self.assertEqual(mock_collect.call_args_list[-1].args, (1,))

                # 6. VoiceChangerV2.skip_audio() does not invoke _gc_scheduler.on_idle_frame()
                settings = VoiceChangerSettings()
                settings.inputSampleRate = 48000
                settings.outputSampleRate = 48000
                settings.crossFadeOverlapSize = 0.04
                settings.serverReadChunkSize = 24
                settings.extraConvertSize = 0.1
                vc = VoiceChangerV2(settings)
                vc.vcmodel = MagicMock()
                vc._gc_scheduler = MagicMock()
                try:
                    vc.skip_audio(np.zeros(vc.block_frame, dtype=np.float32))
                    vc._gc_scheduler.on_idle_frame.assert_not_called()
                finally:
                    vc._gc_scheduler = None

                # 7. restore() re-enables GC
                sched.restore()
                self.assertTrue(gc.isenabled())
            finally:
                sched.restore()
                if was_enabled:
                    gc.enable()
                else:
                    gc.disable()

    def test_fused_addmm_gpu_index_search_matches_exact(self):
        torch.manual_seed(42)
        bank = torch.randn(32, 16, dtype=torch.float32)
        queries = bank[:5] + 0.05 * torch.randn(5, 16, dtype=torch.float32)

        pipe_ref = Pipeline.__new__(Pipeline)
        pipe_ref.device = torch.device("cpu")
        pipe_ref.use_gpu_index = False
        pipe_ref.use_torch_gpu_index = True
        pipe_ref.index_reconstruct = bank.clone()
        pipe_ref._gpu_index_norms = torch.sum(bank ** 2, dim=1)
        pipe_ref._gpu_index_norms_match = None

        pipe_fused = Pipeline.__new__(Pipeline)
        pipe_fused.device = torch.device("cpu")
        pipe_fused.use_gpu_index = False
        pipe_fused.use_torch_gpu_index = True
        pipe_fused.index_reconstruct = bank.clone()
        pipe_fused._gpu_index_norms = pipe_ref._gpu_index_norms.clone()
        pipe_fused._gpu_index_norms_match = pipe_ref._gpu_index_norms.unsqueeze(0).contiguous()

        for k in (1, 2, 8):
            out_ref, gate_ref = pipe_ref._search_index_with_gate(queries, top_k=k, gate_strength=0.35)
            out_fused, gate_fused = pipe_fused._search_index_with_gate(queries, top_k=k, gate_strength=0.35)
            self.assertTrue(torch.allclose(out_ref, out_fused, atol=1e-5))
            self.assertTrue(torch.allclose(gate_ref, gate_fused, atol=1e-5))

    def test_index_hann_smoothing_and_gate_smoothing(self):
        # Unguided 3-tap Hann filter attenuates alternating (+1/-1) frame jitter by (1 - s)
        t_len = 16
        alt = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(t_len)], dtype=torch.float32).unsqueeze(1)
        for smooth_val, expected_amp in ((0.0, 1.0), (0.6, 0.4), (1.0, 0.0)):
            smoothed = Pipeline._smooth_index_temporal(alt, smooth_val)
            interior = smoothed[1:-1, 0].abs()
            self.assertTrue(
                torch.allclose(interior, torch.full_like(interior, expected_amp), atol=1e-5),
                f"Expected amplitude {expected_amp} for smooth={smooth_val}, got {interior}",
            )

        # Verify Pipeline.exec uses single-pass edge-preserving smoothing (no double gate+delta blur)
        captured = {}

        class DummyEmbedder:
            def __init__(self):
                self.custom_feats = None

            def extract_features(self, feats, embOutputLayer=9, useFinalProj=True):
                if self.custom_feats is not None:
                    return self.custom_feats.to(dtype=feats.dtype, device=feats.device)
                return torch.zeros((1, feats.shape[1] // 320, 16), dtype=feats.dtype, device=feats.device)

        class CaptureInferencer:
            is_refinegan = False

            def infer(self, feats, p_len, pitch, pitchf, sid, skip_head, return_length, formant_length):
                captured["feats"] = feats.clone()
                return torch.zeros(return_length * 400, dtype=torch.float32, device=feats.device)

        mock_index = MagicMock()
        dummy_embedder = DummyEmbedder()
        pipe = Pipeline(
            embedder=dummy_embedder,
            inferencer=CaptureInferencer(),
            pitchExtractor=MagicMock(),
            index=mock_index,
            index_reconstruct=torch.ones((4, 16), dtype=torch.float32),
            use_f0=False,
            model_sr=40000,
            embChannels=16,
        )
        try:
            # Build 20-frame 20ms features: frames 0..9 along dim 0 (consonant), frames 10..19 along dim 1 (vowel)
            feats_seq = torch.zeros((1, 20, 16), dtype=torch.float32)
            feats_seq[0, :10, 0] = 1.0
            feats_seq[0, 10:, 1] = 1.0
            dummy_embedder.custom_feats = feats_seq

            def _step_and_jitter(q, **_kw):
                n = q.shape[0]
                gate = torch.ones((n, 1), dtype=torch.float32, device=q.device)
                idx_audio = q.clone()
                # Orthogonal step across boundary (first 10 frames vs last 10 frames) + alternating jitter in steady tail
                for i in range(n):
                    if i < 10:
                        idx_audio[i, 2] = 0.0
                    else:
                        idx_audio[i, 2] = 2.0 if (i % 2 == 0) else 0.0
                return idx_audio, gate

            with patch.object(pipe, "_search_index_with_gate", side_effect=_step_and_jitter):
                pipe.exec(
                    sid=0,
                    audio=torch.zeros(40 * 160, dtype=torch.float32),
                    pitch=None,
                    pitchf=None,
                    f0_up_key=0.0,
                    index_rate=1.0,
                    audio_feats_len=40,
                    silence_front=0,
                    embOutputLayer=9,
                    useFinalProj=True,
                    skip_head=24,
                    return_length=16,
                    protect=0.5,
                    index_smooth=1.0,
                )
            # Phoneme boundary at 20ms frame 9->10 (upscaled 10ms frames 18..19 vs 20..21):
            # cosine sim = 0 < 0.72 -> zero bleed into frame 9 (dim 2 stays 0.0), while steady frames 12..17 smooth jitter to 1.0
            out_dim2 = captured["feats"][0, :, 2]
            self.assertTrue(torch.allclose(out_dim2[:20], torch.zeros(20), atol=1e-4))
            self.assertTrue(torch.allclose(out_dim2[24:-4], torch.ones(len(out_dim2[24:-4])), atol=1e-4))
        finally:
            pipe._executor.shutdown(wait=True)

    def test_index_cross_chunk_left_padding_and_reset(self):
        torch.manual_seed(7)
        full_seq = torch.randn(20, 8, dtype=torch.float32)
        full_guide = torch.randn(20, 16, dtype=torch.float32)
        full_smoothed = Pipeline._smooth_index_temporal(full_seq, smooth=0.6)
        full_guided = Pipeline._smooth_index_temporal(full_seq, smooth=0.6, guide_seq=full_guide)

        hop = 4
        chunk1 = full_seq[:12]
        chunk2 = full_seq[hop:]
        guide1 = full_guide[:12]
        guide2 = full_guide[hop:]
        _ = Pipeline._smooth_index_temporal(chunk1, smooth=0.6)
        chunk2_smoothed = Pipeline._smooth_index_temporal(chunk2, smooth=0.6, prev_seq=chunk1, hop_20ms=hop)
        chunk2_guided = Pipeline._smooth_index_temporal(
            chunk2,
            smooth=0.6,
            prev_seq=chunk1,
            hop_20ms=hop,
            guide_seq=guide2,
            prev_guide_seq=guide1,
        )

        # Boundary frame (first frame of chunk2) must match the single-pass continuous result for 3-tap filter
        self.assertTrue(torch.allclose(chunk2_smoothed[:1], full_smoothed[hop : hop + 1], atol=1e-5))
        self.assertTrue(torch.allclose(chunk2_guided[:1], full_guided[hop : hop + 1], atol=1e-5))

        # reset_index_state clears cached tensors
        pipe = Pipeline.__new__(Pipeline)
        pipe._prev_index_delta_raw = full_seq
        pipe._prev_index_gate = full_seq[:, :1]
        pipe._prev_index_guide = full_guide
        pipe.reset_index_state()
        self.assertIsNone(pipe._prev_index_delta_raw)
        self.assertIsNone(pipe._prev_index_gate)
        self.assertIsNone(pipe._prev_index_guide)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for IndexPrep graph replay")
    def test_index_prep_graph_matches_eager_for_ten_chunks_and_dynamic_controls(self):
        dm = DeviceManager.get_instance()
        old_graph_setting = dm.use_cuda_graph()
        old_device = dm.device
        dm.device = torch.device("cuda")
        dm.set_use_cuda_graph(True)
        try:
            torch.manual_seed(17)
            device = torch.device("cuda")
            bank = torch.randn(48, 16, device=device)

            def make_pipe():
                pipe = Pipeline.__new__(Pipeline)
                pipe.device = device
                pipe.use_index = True
                pipe.use_f0 = False
                pipe.use_gpu_index = False
                pipe.use_torch_gpu_index = True
                pipe.index_reconstruct = bank
                pipe._gpu_index_norms = torch.sum(bank.float() ** 2, dim=1)
                pipe._gpu_index_norms_match = pipe._gpu_index_norms.unsqueeze(0).contiguous()
                pipe._gpu_index_unit = F.normalize(bank.float(), p=2, dim=1).to(bank.dtype).contiguous()
                pipe._index_search_device = "auto"
                pipe._prev_index_delta_raw = None
                pipe._prev_index_guide = None
                pipe._prev_index_gate = None
                pipe._index_prep_graph_runner = None
                pipe._index_scalar_tensors = {}
                return pipe

            eager_pipe = make_pipe()
            graph_pipe = make_pipe()
            eager_history = graph_history = None
            eager_guide = graph_guide = None
            max_diff = 0.0
            for i in range(10):
                feats = torch.randn(1, 8, 16, device=device) * 0.1 + i * 0.01
                audio = torch.randn(16 * 160, device=device)
                if eager_history is None:
                    eager_history = feats[0, :8].clone()
                    eager_history.copy_(eager_history[:1].expand_as(eager_history))
                    graph_history = eager_history.clone()
                    eager_guide = eager_history.clone()
                    graph_guide = graph_history.clone()
                rate = (0.45, 0.7, 0.3)[i % 3]
                protect = (0.1, 0.6, 0.25, 0.8)[i % 4]
                smooth = (0.35, 0.7)[i % 2]
                gate_strength = (0.5, 1.0)[i % 2]
                top_k_value = 1 + (i % 5)
                dynamic_search, dynamic_gate = eager_pipe._search_index_with_gate(
                    feats[0],
                    top_k=torch.tensor(float(top_k_value), device=device),
                    gate_strength=torch.tensor(gate_strength, device=device),
                )
                fixed_search, fixed_gate = eager_pipe._search_index_with_gate(
                    feats[0], top_k=top_k_value, gate_strength=gate_strength
                )
                self.assertTrue(torch.allclose(dynamic_search, fixed_search, atol=2e-5, rtol=1e-5))
                self.assertTrue(torch.allclose(dynamic_gate, fixed_gate, atol=2e-5, rtol=1e-5))

                def args(pipe, hist, guide):
                    scalars = (
                        pipe._get_index_scalar_tensor("index_rate", rate, feats),
                        pipe._get_index_scalar_tensor("protect", protect, feats),
                        pipe._get_index_scalar_tensor("index_gate_strength", gate_strength, feats),
                        pipe._get_index_scalar_tensor("index_smooth", smooth, feats),
                        pipe._get_index_scalar_tensor("top_k", top_k_value, feats),
                    )
                    return (
                        feats,
                        audio,
                        feats.new_empty((0,)),
                        feats.new_empty((0,)),
                        feats.new_empty((0,)),
                        hist,
                        guide,
                        *scalars,
                    )

                scalar_args = (0, 16, 4, False, "auto")
                eager_out = eager_pipe._index_and_blend_core(
                    *args(eager_pipe, eager_history, eager_guide), *scalar_args
                )
                runner = graph_pipe._get_index_prep_graph_runner(feats)
                self.assertIsInstance(runner, StaticCUDAGraphRunner)
                graph_out = runner.run(
                    args(graph_pipe, graph_history, graph_guide), scalar_args=scalar_args
                )
                max_diff = max(max_diff, float((eager_out[0] - graph_out[0]).abs().max().item()))
                eager_history.copy_(eager_out[4])
                graph_history.copy_(graph_out[4])
                eager_guide.copy_(eager_out[5])
                graph_guide.copy_(graph_out[5])

            torch.cuda.synchronize()
            self.assertLess(max_diff, 2e-5)
            self.assertEqual(graph_pipe._index_prep_graph_runner.stats["captures"], 1)
            self.assertEqual(graph_pipe._index_prep_graph_runner.stats["replays"], 10)

            # Exercise the chunked >131072-vector retrieval path, including its global candidate shortlist.
            large_bank = torch.randn(131073, 4, device=device)
            chunk_pipe = Pipeline.__new__(Pipeline)
            chunk_pipe.device = device
            chunk_pipe.use_index = True
            chunk_pipe.use_gpu_index = False
            chunk_pipe.use_torch_gpu_index = True
            chunk_pipe.index_reconstruct = large_bank
            chunk_pipe._gpu_index_norms = torch.sum(large_bank ** 2, dim=1)
            chunk_pipe._gpu_index_norms_match = chunk_pipe._gpu_index_norms.unsqueeze(0).contiguous()
            chunk_pipe._gpu_index_unit = F.normalize(large_bank, p=2, dim=1).contiguous()
            chunk_pipe._index_search_device = "auto"
            queries = torch.randn(2, 4, device=device)
            for k in (1, 4, 16, 17, 32):
                out_dyn, gate_dyn = chunk_pipe._search_index_with_gate(
                    queries,
                    top_k=torch.tensor(float(k), device=device),
                    gate_strength=torch.tensor(0.7, device=device),
                )
                out_ref, gate_ref = chunk_pipe._search_index_with_gate(queries, top_k=k, gate_strength=0.7)
                self.assertTrue(torch.allclose(out_dyn, out_ref, atol=2e-5, rtol=1e-5))
                self.assertTrue(torch.allclose(gate_dyn, gate_ref, atol=2e-5, rtol=1e-5))
                if k > 16:
                    out_16, gate_16 = chunk_pipe._search_index_with_gate(queries, top_k=16, gate_strength=0.7)
                    self.assertTrue(torch.allclose(out_ref, out_16, atol=2e-5, rtol=1e-5))
                    self.assertTrue(torch.allclose(gate_ref, gate_16, atol=2e-5, rtol=1e-5))
        finally:
            dm.set_use_cuda_graph(old_graph_setting)
            dm.device = old_device

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for IndexPrep graph replay")
    def test_index_prep_graph_matches_eager_when_f0_protect_crosses_threshold(self):
        dm = DeviceManager.get_instance()
        old_graph_setting = dm.use_cuda_graph()
        old_device = dm.device
        dm.device = torch.device("cuda")
        dm.set_use_cuda_graph(True)
        try:
            device = torch.device("cuda")
            torch.manual_seed(23)
            bank = torch.randn(40, 16, device=device)

            def make_pipe():
                pipe = Pipeline.__new__(Pipeline)
                pipe.device = device
                pipe.use_index = True
                pipe.use_f0 = True
                pipe.use_gpu_index = False
                pipe.use_torch_gpu_index = True
                pipe.index_reconstruct = bank
                pipe._gpu_index_norms = torch.sum(bank ** 2, dim=1)
                pipe._gpu_index_norms_match = pipe._gpu_index_norms.unsqueeze(0).contiguous()
                pipe._gpu_index_unit = F.normalize(bank, p=2, dim=1).contiguous()
                pipe._index_search_device = "auto"
                pipe._prev_index_delta_raw = None
                pipe._prev_index_guide = None
                pipe._prev_index_gate = None
                pipe._index_prep_graph_runner = None
                pipe._index_scalar_tensors = {}
                return pipe

            eager_pipe = make_pipe()
            graph_pipe = make_pipe()
            feats = torch.randn(1, 8, 16, device=device)
            audio = torch.randn(16 * 160, device=device)
            pitch = torch.arange(16, device=device, dtype=torch.long).view(1, -1)
            pitchf = torch.linspace(100, 260, 16, device=device).view(1, -1)
            conf = torch.linspace(0.05, 0.95, 16, device=device).view(1, -1)
            eager_delta = feats[0].clone()
            graph_delta = eager_delta.clone()
            eager_delta.copy_(eager_delta[:1].expand_as(eager_delta))
            graph_delta.copy_(graph_delta[:1].expand_as(graph_delta))
            eager_guide = eager_delta.clone()
            graph_guide = graph_delta.clone()

            def args(pipe, delta, guide, protect):
                return (
                    feats,
                    audio,
                    pitch,
                    pitchf,
                    conf,
                    delta,
                    guide,
                    pipe._get_index_scalar_tensor("index_rate", 0.8, feats),
                    pipe._get_index_scalar_tensor("protect", protect, feats),
                    pipe._get_index_scalar_tensor("index_gate_strength", 0.7, feats),
                    pipe._get_index_scalar_tensor("index_smooth", 0.6, feats),
                    pipe._get_index_scalar_tensor("top_k", 5, feats),
                )

            scalar_args = (0, 16, 4, True, "auto")
            for protect in (0.25, 0.75):
                eager_out = eager_pipe._index_and_blend_core(
                    *args(eager_pipe, eager_delta, eager_guide, protect), *scalar_args
                )
                runner = graph_pipe._get_index_prep_graph_runner(feats)
                self.assertIsInstance(runner, StaticCUDAGraphRunner)
                graph_out = runner.run(
                    args(graph_pipe, graph_delta, graph_guide, protect), scalar_args=scalar_args
                )
                for eager_tensor, graph_tensor in zip(eager_out, graph_out):
                    self.assertTrue(torch.allclose(eager_tensor, graph_tensor, atol=2e-5, rtol=1e-5))
                eager_delta.copy_(eager_out[4])
                graph_delta.copy_(graph_out[4])
                eager_guide.copy_(eager_out[5])
                graph_guide.copy_(graph_out[5])
            self.assertEqual(graph_pipe._index_prep_graph_runner.stats["captures"], 1)
            self.assertEqual(graph_pipe._index_prep_graph_runner.stats["replays"], 2)
        finally:
            dm.set_use_cuda_graph(old_graph_setting)
            dm.device = old_device

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for IndexPrep graph replay")
    def test_index_prep_graph_is_reset_when_search_device_changes(self):
        dm = DeviceManager.get_instance()
        old_graph_setting = dm.use_cuda_graph()
        old_device = dm.device
        dm.device = torch.device("cuda")
        dm.set_use_cuda_graph(True)
        try:
            device = torch.device("cuda")
            bank = torch.randn(32, 8, device=device)
            pipe = Pipeline.__new__(Pipeline)
            pipe.device = device
            pipe.device_manager = dm
            pipe.use_index = True
            pipe.use_gpu_index = False
            pipe.use_torch_gpu_index = True
            pipe.index = None
            pipe._index_path = None
            pipe.index_reconstruct = bank
            pipe._gpu_index_norms = torch.sum(bank ** 2, dim=1)
            pipe._gpu_index_norms_match = pipe._gpu_index_norms.unsqueeze(0).contiguous()
            pipe._gpu_index_unit = F.normalize(bank, p=2, dim=1).contiguous()
            pipe._gpu_index_fp16_disabled = True
            pipe._index_search_device = "auto"
            runner = StaticCUDAGraphRunner(lambda x: x + 1, name="IndexPrepResetTest", max_graphs=4)
            pipe._index_prep_graph_runner = runner
            sample = torch.ones(4, device=device)
            self.assertTrue(torch.equal(runner.run((sample,)), sample + 1))
            self.assertEqual(runner.stats["captures"], 1)
            self.assertEqual(len(runner._entries), 1)

            pipe.set_index_search_device("cpu")
            self.assertEqual(len(runner._entries), 0)
            pipe.set_index_search_device("auto")
            self.assertEqual(len(runner._entries), 0)
            current_runner = pipe._get_index_prep_graph_runner(sample)
            self.assertIs(current_runner, runner)
            self.assertTrue(torch.equal(current_runner.run((sample,)), sample + 1))
            self.assertEqual(runner.stats["captures"], 2)
            self.assertEqual(len(runner._entries), 1)
        finally:
            dm.set_use_cuda_graph(old_graph_setting)
            dm.device = old_device

    def test_faiss_ivf_nprobe_minimum_enforced(self):
        import faiss

        rng = np.random.default_rng(123)
        xb = rng.standard_normal((256, 8)).astype(np.float32)

        quantizer = faiss.IndexFlatL2(8)
        ivf = faiss.IndexIVFFlat(quantizer, 8, 64)
        ivf.train(xb)
        ivf.add(xb)
        ivf.nprobe = 1
        Pipeline._ensure_ivf_nprobe(ivf, min_nprobe=32)
        self.assertEqual(ivf.nprobe, 32)

        # Small nlist clamps to nlist
        quantizer_small = faiss.IndexFlatL2(8)
        ivf_small = faiss.IndexIVFFlat(quantizer_small, 8, 8)
        ivf_small.train(xb)
        ivf_small.add(xb)
        ivf_small.nprobe = 1
        Pipeline._ensure_ivf_nprobe(ivf_small, min_nprobe=32)
        self.assertEqual(ivf_small.nprobe, 8)

        # Non-IVF flat index does not raise
        flat = faiss.IndexFlatL2(8)
        Pipeline._ensure_ivf_nprobe(flat, min_nprobe=32)

    def test_calibration_formant_shift_synergy(self):
        captured_exec = {}

        class DummyEmbedder:
            def extract_features(self, feats, embOutputLayer=9, useFinalProj=True):
                return torch.zeros((1, feats.shape[1] // 320, 768), dtype=feats.dtype, device=feats.device)

        class DummyPitchExtractor:
            def extract(self, audio, sr, window):
                n_frames = audio.shape[0] // window + 1
                return torch.full((n_frames,), 150.0, dtype=torch.float32, device=audio.device)

        class DummyInferencer:
            is_refinegan = False

            def infer(self, feats, p_len, pitch, pitchf, sid, skip_head, return_length, formant_length):
                captured_exec["formant_length"] = int(formant_length)
                captured_exec["return_length"] = int(return_length)
                return torch.zeros(formant_length * 400, dtype=torch.float32, device=feats.device)

        pipe = Pipeline(
            embedder=DummyEmbedder(),
            inferencer=DummyInferencer(),
            pitchExtractor=DummyPitchExtractor(),
            index=None,
            index_reconstruct=None,
            use_f0=True,
            model_sr=40000,
            embChannels=768,
        )
        try:
            settings = VoiceChangerSettings()
            settings.inputSampleRate = 16000
            settings.outputSampleRate = 40000
            settings.formantShift = 2.5
            settings.formantProfileActive = True
            settings.formantProfileFormantShift = -1.5

            slot = RVCModelSlot(modelId="0", samplingRate=40000, f0=True, embChannels=768)
            rvc = RVCr2(slot, settings)
            rvc.pipeline = pipe
            rvc.resampler_in = CausalPolyphaseResampler(16000, 16000)
            rvc.resampler_out = BypassResampler()
            rvc.realloc(1600, 1600, 640, 256)

            rvc.inference(np.full(1600, 0.1, dtype=np.float32), bypass_silence_gate=True)
            expected_fl = math.ceil(rvc.return_length * (2.0 ** (-1.5 / 12.0)))
            self.assertEqual(captured_exec["formant_length"], expected_fl)
        finally:
            pipe._executor.shutdown(wait=True)

    def test_device_manager_bf16_selection(self):
        dm = DeviceManager()
        dm.device = torch.device("cpu")
        dm.fp16_available = False
        dm.bf16_available = dm.is_bf16_available()
        self.assertFalse(dm.bf16_available)
        self.assertEqual(dm.get_torch_dtype(), torch.float32)
        self.assertIsNone(dm.get_amp_dtype())

        dm.device = torch.device("cuda", 0)
        dm.fp16_available = True
        with (
            patch("torch.cuda.get_device_capability", return_value=(8, 6)),
            patch("torch.cuda.is_bf16_supported", return_value=True),
        ):
            dm.bf16_available = dm.is_bf16_available()
        self.assertTrue(dm.bf16_available)

        # Default mode is fp16: FP16 weights + no AMP (enables TorchScript JIT)
        self.assertEqual(dm.get_effective_precision(), "fp16")
        self.assertEqual(dm.get_torch_dtype(), torch.float16)
        self.assertIsNone(dm.get_amp_dtype())
        self.assertFalse(dm.use_amp())
        self.assertTrue(dm.use_onnx_fp16())

        dm.set_inference_precision("amp_fp16")
        self.assertEqual(dm.get_effective_precision(), "amp_fp16")
        self.assertEqual(dm.get_torch_dtype(), torch.float32)
        self.assertEqual(dm.get_amp_dtype(), torch.float16)
        self.assertTrue(dm.use_amp())
        self.assertTrue(dm.use_onnx_fp16())

        dm.set_inference_precision("bf16")
        self.assertEqual(dm.get_torch_dtype(), torch.bfloat16)
        self.assertIsNone(dm.get_amp_dtype())
        self.assertTrue(dm.use_bf16())
        self.assertFalse(dm.use_onnx_fp16())

        dm.set_inference_precision("amp_bf16")
        self.assertEqual(dm.get_torch_dtype(), torch.float32)
        self.assertEqual(dm.get_amp_dtype(), torch.bfloat16)
        self.assertFalse(dm.use_onnx_fp16())

        dm.force_fp32 = True
        self.assertEqual(dm.get_torch_dtype(), torch.float32)
        self.assertIsNone(dm.get_amp_dtype())
        self.assertFalse(dm.use_onnx_fp16())

        dm.force_fp32 = False
        with (
            patch("torch.cuda.get_device_capability", return_value=(7, 5)),
            patch("torch.cuda.is_bf16_supported", return_value=True),
        ):
            dm.bf16_available = dm.is_bf16_available()
        self.assertFalse(dm.bf16_available)
        dm.set_inference_precision("bf16")
        self.assertEqual(dm.get_torch_dtype(), torch.float16)
        dm.set_inference_precision("amp_bf16")
        self.assertEqual(dm.get_effective_precision(), "amp_fp16")
        self.assertEqual(dm.get_amp_dtype(), torch.float16)

    def test_refinegan_safetensors_and_pth_weight_norm_compat(self):
        import tempfile
        from safetensors import safe_open
        from safetensors.torch import save_file
        from voice_changer.common.SafetensorsUtils import load_state_dict_compat
        from voice_changer.RVC.inferencer.rvc_models.infer_pack.models import SynthesizerTrnMs768NSFsid

        config = [
            1025, 32, 192, 64, 128, 2, 2, 3, 0.0,
            "1", [3, 7, 11], [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
            [10, 10, 2, 2], 512, [16, 16, 4, 4], 109, 256, 40000,
        ]
        torch.manual_seed(42)
        ref_model = SynthesizerTrnMs768NSFsid(*config, is_half=False, vocoder="RefineGAN")
        ref_model.eval()
        # Capture raw state dict with .parametrizations.weight.original0/1 + .weight_g/.weight_v
        param_sd = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}

        # Build legacy .weight_g/.weight_v state dict (simulates legacy weight_norm .pth -> .safetensors)
        legacy_sd = {}
        for k, v in param_sd.items():
            if ".parametrizations.weight.original0" in k:
                legacy_sd[k.replace(".parametrizations.weight.original0", ".weight_g")] = v
            elif ".parametrizations.weight.original1" in k:
                legacy_sd[k.replace(".parametrizations.weight.original1", ".weight_v")] = v
            else:
                legacy_sd[k] = v

        # Strip weight_norm on reference model to get plain .weight state dict and reference output
        ref_model.remove_weight_norm()
        plain_sd = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}

        phone = torch.randn(1, 8, 768)
        p_len = torch.tensor([8], dtype=torch.long)
        pitch = torch.full((1, 8), 50, dtype=torch.long)
        pitchf = torch.full((1, 8), 220.0, dtype=torch.float32)
        sid = torch.tensor([0], dtype=torch.long)

        with torch.no_grad():
            torch.manual_seed(123)
            ref_out = ref_model.infer(
                phone, p_len, pitch, pitchf, sid,
                skip_head=0, return_length=6, formant_length=6, noise_scale=0.0,
            )[0]

        with tempfile.TemporaryDirectory() as tmpdir:
            for label, sd in (("parametrizations", param_sd), ("legacy_weight_norm", legacy_sd), ("plain", plain_sd)):
                sf_path = str(Path(tmpdir) / f"{label}.safetensors")
                save_file(sd, sf_path)

                loaded_model = SynthesizerTrnMs768NSFsid(*config, is_half=False, vocoder="RefineGAN")
                with safe_open(sf_path, "pt", device="cpu") as cpt:
                    raw = {k: cpt.get_tensor(k) for k in cpt.keys()}
                missing, unexpected = load_state_dict_compat(loaded_model, raw, strict=False)
                self.assertEqual(missing, [], f"{label} had missing keys: {missing}")
                self.assertEqual(unexpected, [], f"{label} had unexpected keys: {unexpected}")

                loaded_model.eval()
                with torch.no_grad():
                    torch.manual_seed(123)
                    out = loaded_model.infer(
                        phone, p_len, pitch, pitchf, sid,
                        skip_head=0, return_length=6, formant_length=6, noise_scale=0.0,
                    )[0]
                max_diff = float((out - ref_out).abs().max().item())
                self.assertLess(max_diff, 1e-5, f"{label} output diff {max_diff} too large")

    def test_spin_v2_upload_preserves_embedder_metadata(self):
        import tempfile
        from types import SimpleNamespace
        from voice_changer.RVC.RVCModelSlotGenerator import RVCModelSlotGenerator
        from voice_changer.utils.LoadModelParams import LoadModelParamFile, LoadModelParams

        config = [
            1025, 32, 192, 64, 128, 2, 2, 3, 0.0,
            "1", [3, 7, 11], [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
            [10, 10, 2, 2], 512, [16, 16, 4, 4], 109, 256, 40000,
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            slot_dir = Path(tmpdir) / "0"
            slot_dir.mkdir(parents=True, exist_ok=True)
            pth_path = slot_dir / "test_spin_v2.pth"
            torch.save(
                {
                    "config": config,
                    "f0": 1,
                    "version": "v2",
                    "vocoder": "RefineGAN",
                    "weight": {"emb_g.weight": torch.zeros(109, 256)},
                },
                str(pth_path),
            )
            props = LoadModelParams(
                voiceChangerType="RVC",
                slot=0,
                files=[LoadModelParamFile(name="test_spin_v2.pth", kind="rvcModel", dir="")],
                params={},
                embedder="spin_v2",
            )
            with patch(
                "voice_changer.RVC.RVCModelSlotGenerator.get_settings",
                return_value=SimpleNamespace(model_dir=tmpdir),
            ):
                slot_info = RVCModelSlotGenerator.load_model(props)

            self.assertIsNotNone(slot_info)
            self.assertEqual(slot_info.embedder, "spin_v2")
            self.assertEqual(slot_info.embChannels, 768)
            self.assertEqual(slot_info.embOutputLayer, 12)
            self.assertFalse(slot_info.useFinalProj)
            self.assertEqual(slot_info.vocoder, "refinegan")
            self.assertEqual(slot_info.modelFile, "model.safetensors")
            self.assertEqual(slot_info.name, "test_spin_v2")

            # Verify chinese_hubert_base in PretrainList and upload handling
            from downloader.PretrainList import embedders as pretrain_embedders
            self.assertIn("chinese_hubert_base", pretrain_embedders)
            self.assertEqual(pretrain_embedders["chinese_hubert_base"]["type"], "onnx")
            self.assertEqual(
                pretrain_embedders["chinese_hubert_base"]["saveTo"],
                "pretrain/embedder/chinese_hubert_base.onnx",
            )

            pth_zh_path = slot_dir / "test_zh_hubert.pth"
            torch.save(
                {
                    "config": config,
                    "f0": 1,
                    "version": "v2",
                    "weight": {"emb_g.weight": torch.zeros(109, 256)},
                },
                str(pth_zh_path),
            )
            props_zh = LoadModelParams(
                voiceChangerType="RVC",
                slot=0,
                files=[LoadModelParamFile(name="test_zh_hubert.pth", kind="rvcModel", dir="")],
                params={},
                embedder="chinese_hubert_base",
            )
            with patch(
                "voice_changer.RVC.RVCModelSlotGenerator.get_settings",
                return_value=SimpleNamespace(model_dir=tmpdir),
            ):
                slot_zh = RVCModelSlotGenerator.load_model(props_zh)
            self.assertIsNotNone(slot_zh)
            self.assertEqual(slot_zh.embedder, "chinese_hubert_base")
            self.assertEqual(slot_zh.embChannels, 768)
            self.assertEqual(slot_zh.embOutputLayer, 12)
            self.assertFalse(slot_zh.useFinalProj)

    def test_refinegan_voiced_unvoiced_f0_boundary_no_chirp(self):
        gen = _RefineGANGenerator(
            sample_rate=32000,
            upsample_rates=(10, 8, 2, 2),
            num_mels=16,
            gin_channels=0,
        )
        gen.eval()
        captured_f0 = []
        orig_m_source = gen.m_source

        class _SpySource(torch.nn.Module):
            def forward(self, f0_up):
                captured_f0.append(f0_up.detach().clone())
                return orig_m_source(f0_up)

        gen.m_source = _SpySource()
        mel = torch.randn(1, 16, 4, dtype=torch.float32)
        f0 = torch.tensor([[200.0, 200.0, 0.0, 0.0]], dtype=torch.float32)

        with torch.no_grad():
            out = gen(mel, f0, g=None)
        self.assertEqual(out.shape[-1], 4 * gen.upp)

        f0_wave = captured_f0[-1][0, :, 0]
        self.assertTrue(
            torch.allclose(f0_wave[: 2 * gen.upp], torch.full((2 * gen.upp,), 200.0), atol=1e-4)
        )
        self.assertTrue(
            torch.allclose(f0_wave[2 * gen.upp :], torch.zeros(2 * gen.upp), atol=1e-6)
        )

        # Verify TorchScript compilation after weight_norm removal
        gen.m_source = orig_m_source
        gen.remove_weight_norm()
        scripted = torch.jit.script(gen)
        with torch.no_grad():
            jit_out = scripted(mel, f0, None, None)
        self.assertEqual(jit_out.shape[-1], 4 * gen.upp)

    def test_refinegan_next_detection_compat_jit_and_slot_loading(self):
        import tempfile
        from types import SimpleNamespace
        from safetensors import safe_open
        from safetensors.torch import save_file
        from voice_changer.common.SafetensorsUtils import load_state_dict_compat
        from voice_changer.RVC.RVCModelSlotGenerator import RVCModelSlotGenerator
        from voice_changer.RVC.inferencer.rvc_models.infer_pack.models import SynthesizerTrnMs768NSFsid
        from voice_changer.utils.LoadModelParams import LoadModelParamFile, LoadModelParams
        from voice_changer.vocoder.RefineGANVocoder import (
            _RefineGANNextGenerator,
            is_refinegan_next_state_dict,
            resolve_vocoder_type,
        )

        config = [
            1025, 32, 192, 64, 128, 2, 2, 3, 0.0,
            "1", [3, 7, 11], [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
            [8, 8, 2, 2], 256, [16, 16, 4, 4], 109, 256, 40000,
        ]
        torch.manual_seed(42)
        ref_model = SynthesizerTrnMs768NSFsid(*config, is_half=False, vocoder="RefineGAN Next")
        self.assertTrue(ref_model.is_refinegan)
        self.assertTrue(ref_model.is_refinegan_next)
        self.assertIsInstance(ref_model.dec, _RefineGANNextGenerator)
        ref_model.eval()
        # Zero AdaIN noise scales so eager/loaded/JIT outputs are deterministic regardless of RNG calls
        for m in ref_model.modules():
            if hasattr(m, "weight") and m.__class__.__name__ == "_NextAdaIN":
                m.weight.data.zero_()

        param_sd = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}
        legacy_sd = {}
        for k, v in param_sd.items():
            if ".parametrizations.weight.original0" in k:
                legacy_sd[k.replace(".parametrizations.weight.original0", ".weight_g")] = v
            elif ".parametrizations.weight.original1" in k:
                legacy_sd[k.replace(".parametrizations.weight.original1", ".weight_v")] = v
            else:
                legacy_sd[k] = v

        # 1. Verify RefineGAN Next detection helpers (via filters.*, pre_conv shape, and explicit/legacy alias names)
        self.assertTrue(is_refinegan_next_state_dict(param_sd))
        self.assertTrue(is_refinegan_next_state_dict(legacy_sd))
        self.assertTrue(is_refinegan_next_state_dict({"dec.pre_conv.weight": torch.zeros(128, 1, 7)}))
        self.assertFalse(is_refinegan_next_state_dict({"dec.pre_conv.weight": torch.zeros(16, 1, 7)}))
        self.assertEqual(resolve_vocoder_type("RefineGAN", param_sd), "refinegan_next")
        self.assertEqual(resolve_vocoder_type("RefineGAN Next"), "refinegan_next")
        self.assertEqual(resolve_vocoder_type("RefineGAN (Legacy)"), "refinegan_next")
        self.assertEqual(resolve_vocoder_type("RefineGAN", {"dec.pre_conv.weight": torch.zeros(16, 1, 7)}), "refinegan")
        self.assertEqual(resolve_vocoder_type("HiFi-GAN"), "embedded")

        ref_model.remove_weight_norm()
        plain_sd = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}
        self.assertTrue(is_refinegan_next_state_dict(plain_sd))

        phone = torch.randn(1, 8, 768)
        p_len = torch.tensor([8], dtype=torch.long)
        pitch = torch.full((1, 8), 50, dtype=torch.long)
        pitchf = torch.full((1, 8), 220.0, dtype=torch.float32)
        sid = torch.tensor([0], dtype=torch.long)

        with torch.no_grad():
            torch.manual_seed(123)
            ref_out = ref_model.infer(
                phone, p_len, pitch, pitchf, sid,
                skip_head=0, return_length=6, formant_length=6, noise_scale=0.0,
            )[0]

        # 2. Verify load_state_dict_compat across parametrizations, legacy weight_norm, and plain weights
        with tempfile.TemporaryDirectory() as tmpdir:
            for label, sd in (("parametrizations", param_sd), ("legacy_weight_norm", legacy_sd), ("plain", plain_sd)):
                sf_path = str(Path(tmpdir) / f"{label}.safetensors")
                save_file(sd, sf_path)

                detected_vocoder = resolve_vocoder_type("RefineGAN", sd)
                self.assertEqual(detected_vocoder, "refinegan_next")
                loaded_model = SynthesizerTrnMs768NSFsid(*config, is_half=False, vocoder=detected_vocoder)
                with safe_open(sf_path, "pt", device="cpu") as cpt:
                    raw = {k: cpt.get_tensor(k) for k in cpt.keys()}
                missing, unexpected = load_state_dict_compat(loaded_model, raw, strict=False)
                self.assertEqual(missing, [], f"{label} had missing keys: {missing}")
                self.assertEqual(unexpected, [], f"{label} had unexpected keys: {unexpected}")

                loaded_model.eval()
                with torch.no_grad():
                    torch.manual_seed(123)
                    out = loaded_model.infer(
                        phone, p_len, pitch, pitchf, sid,
                        skip_head=0, return_length=6, formant_length=6, noise_scale=0.0,
                    )[0]
                max_diff = float((out - ref_out).abs().max().item())
                self.assertLess(max_diff, 1e-5, f"{label} output diff {max_diff} too large")

            # 3. Verify TorchScript + optimize_for_inference matches eager output
            scripted = torch.jit.optimize_for_inference(
                torch.jit.script(loaded_model),
                other_methods=["infer"],
            )
            with torch.no_grad():
                torch.manual_seed(123)
                jit_out = scripted.infer(
                    phone, p_len, pitch, pitchf, sid,
                    skip_head=0, return_length=6, formant_length=6, noise_scale=0.0,
                )[0]
            jit_diff = float((jit_out - ref_out).abs().max().item())
            self.assertLess(jit_diff, 1e-4, f"JIT output diff {jit_diff} too large")

            # 4. Verify RVCModelSlotGenerator detects refinegan_next for .pth and .safetensors
            slot_dir = Path(tmpdir) / "0"
            slot_dir.mkdir(parents=True, exist_ok=True)
            pth_legacy_tagged = slot_dir / "legacy_tagged.pth"
            torch.save(
                {
                    "config": config,
                    "f0": 1,
                    "version": "v2",
                    "vocoder": "RefineGAN",
                    "weight": legacy_sd,
                },
                str(pth_legacy_tagged),
            )
            props_pth = LoadModelParams(
                voiceChangerType="RVC",
                slot=0,
                files=[LoadModelParamFile(name="legacy_tagged.pth", kind="rvcModel", dir="")],
                params={},
            )
            with patch(
                "voice_changer.RVC.RVCModelSlotGenerator.get_settings",
                return_value=SimpleNamespace(model_dir=tmpdir),
            ):
                slot_pth = RVCModelSlotGenerator.load_model(props_pth)
            self.assertIsNotNone(slot_pth)
            self.assertEqual(slot_pth.vocoder, "refinegan_next")
            self.assertEqual(slot_pth.modelFile, "model.safetensors")

            # Also verify .safetensors directly with vocoder="RefineGAN" metadata
            props_sf = LoadModelParams(
                voiceChangerType="RVC",
                slot=0,
                files=[LoadModelParamFile(name="model.safetensors", kind="rvcModel", dir="")],
                params={},
            )
            with patch(
                "voice_changer.RVC.RVCModelSlotGenerator.get_settings",
                return_value=SimpleNamespace(model_dir=tmpdir),
            ):
                slot_sf = RVCModelSlotGenerator.load_model(props_sf)
            self.assertIsNotNone(slot_sf)
            self.assertEqual(slot_sf.vocoder, "refinegan_next")

            # Verify explicit "RefineGAN Next" and legacy "RefineGAN (Legacy)" tags
            pth_explicit = slot_dir / "explicit_next.pth"
            torch.save(
                {
                    "config": config,
                    "f0": 1,
                    "version": "v2",
                    "vocoder": "RefineGAN Next",
                    "weight": {"emb_g.weight": torch.zeros(109, 256)},
                },
                str(pth_explicit),
            )
            props_explicit = LoadModelParams(
                voiceChangerType="RVC",
                slot=0,
                files=[LoadModelParamFile(name="explicit_next.pth", kind="rvcModel", dir="")],
                params={},
            )
            with patch(
                "voice_changer.RVC.RVCModelSlotGenerator.get_settings",
                return_value=SimpleNamespace(model_dir=tmpdir),
            ):
                slot_explicit = RVCModelSlotGenerator.load_model(props_explicit)
            self.assertIsNotNone(slot_explicit)
            self.assertEqual(slot_explicit.vocoder, "refinegan_next")

            pth_legacy_alias = slot_dir / "explicit_legacy.pth"
            torch.save(
                {
                    "config": config,
                    "f0": 1,
                    "version": "v2",
                    "vocoder": "RefineGAN (Legacy)",
                    "weight": {"emb_g.weight": torch.zeros(109, 256)},
                },
                str(pth_legacy_alias),
            )
            props_legacy_alias = LoadModelParams(
                voiceChangerType="RVC",
                slot=0,
                files=[LoadModelParamFile(name="explicit_legacy.pth", kind="rvcModel", dir="")],
                params={},
            )
            with patch(
                "voice_changer.RVC.RVCModelSlotGenerator.get_settings",
                return_value=SimpleNamespace(model_dir=tmpdir),
            ):
                slot_legacy_alias = RVCModelSlotGenerator.load_model(props_legacy_alias)
            self.assertIsNotNone(slot_legacy_alias)
            self.assertEqual(slot_legacy_alias.vocoder, "refinegan_next")

        # 5. Verify formant shift (n_res) and voiced/unvoiced F0 boundary on _RefineGANNextGenerator
        gen = _RefineGANNextGenerator(
            sample_rate=44100,
            upsample_rates=(8, 8, 2, 2),
            num_mels=16,
            gin_channels=0,
            upsample_initial_channel=64,
        )
        gen.eval()
        captured_f0 = []
        orig_m_source = gen.m_source

        class _SpySource(torch.nn.Module):
            def forward(self, f0_up):
                captured_f0.append(f0_up.detach().clone())
                return orig_m_source(f0_up)

        gen.m_source = _SpySource()
        mel = torch.randn(1, 16, 4, dtype=torch.float32)
        f0 = torch.tensor([[200.0, 200.0, 0.0, 0.0]], dtype=torch.float32)
        with torch.no_grad():
            out_uv = gen(mel, f0, g=None)
            out_formant = gen(mel, f0, g=None, n_res=6)
        self.assertEqual(out_uv.shape[-1], 4 * gen.upp)
        self.assertEqual(out_formant.shape[-1], 6 * gen.upp)
        f0_wave = captured_f0[0][0, :, 0]
        self.assertTrue(
            torch.allclose(f0_wave[: 2 * gen.upp], torch.full((2 * gen.upp,), 200.0), atol=1e-4)
        )
        self.assertTrue(
            torch.allclose(f0_wave[2 * gen.upp :], torch.zeros(2 * gen.upp), atol=1e-6)
        )

    def test_speech_rms_envelope_suppresses_silent_tail_hallucination(self):
        from voice_changer.common.AudioDSP import apply_speech_rms_envelope

        # 1. Speech (first 100 ms) followed by silent tail (next 160 ms), while model hallucinates 0.15 throughout
        t_16k = torch.arange(4160, dtype=torch.float32) / 16000.0  # 260 ms
        t_48k = torch.arange(12480, dtype=torch.float32) / 48000.0  # 260 ms
        in_16k = 0.2 * torch.sin(2.0 * math.pi * 250.0 * t_16k)
        in_16k[1600:] = 0.0  # silent after 100 ms
        out_48k = 0.15 * torch.sin(2.0 * math.pi * 250.0 * t_48k)

        for rate in (0.0, 0.4):
            suppressed, prev_g = apply_speech_rms_envelope(in_16k, out_48k, 48000, rms_mix_rate=rate)
            speech_rms = float(torch.sqrt(torch.mean(suppressed[:4000] ** 2)))
            tail_rms = float(torch.sqrt(torch.mean(suppressed[-1920:] ** 2)))  # last 40 ms
            self.assertGreater(speech_rms, 0.08, f"rate={rate} suppressed speech too much")
            self.assertLess(tail_rms, 0.015, f"rate={rate} did not suppress silent tail enough ({tail_rms})")

        # 2. Fast recovery on subsequent speech chunk (no onset clipping)
        t_rec_16k = torch.arange(1600, dtype=torch.float32) / 16000.0
        t_rec_48k = torch.arange(4800, dtype=torch.float32) / 48000.0
        in_speech = 0.2 * torch.sin(2.0 * math.pi * 250.0 * t_rec_16k)
        out_speech = 0.15 * torch.sin(2.0 * math.pi * 250.0 * t_rec_48k)
        recovered, _ = apply_speech_rms_envelope(
            in_speech, out_speech, 48000, rms_mix_rate=0.4, prev_gain=torch.tensor(0.01)
        )
        onset_rms = float(torch.sqrt(torch.mean(recovered[:960] ** 2)))  # first 20 ms
        self.assertGreater(onset_rms, 0.05)

        # 3. RVCr2.inference with vol <= 1e-3 (bypass_silence_gate=True) must NOT skip hallucination suppression
        settings = VoiceChangerSettings()
        settings.inputSampleRate = 48000
        settings.outputSampleRate = 48000
        settings.crossFadeOverlapSize = 0.04
        settings.extraConvertSize = 0.1
        settings.serverReadChunkSize = 24
        settings.rmsMixRate = 0.40

        slot = RVCModelSlot(samplingRate=48000, f0=True)
        rvc = RVCr2(slot, settings)
        pipe = MagicMock()
        pipe.use_f0 = True
        t_model = torch.arange(rvc.return_length * 480, dtype=torch.float32) / 48000.0
        hallucinated = 0.2 * torch.sin(2.0 * math.pi * 250.0 * t_model)
        pipe.exec.side_effect = lambda *args, **kwargs: hallucinated.clone()
        rvc.pipeline = pipe
        rvc.resampler_in = CausalPolyphaseResampler(48000, 16000)
        rvc.resampler_out = BypassResampler()
        rvc.realloc(3072, int(0.1 * 48000), int(0.04 * 48000), int(0.012 * 48000))
        rvc.convert_buffer.zero_()

        quiet_chunk = np.full(3072, 1e-5, dtype=np.float32)  # vol <= 1e-3
        out_audio, vol = rvc.inference(quiet_chunk, bypass_silence_gate=True)
        self.assertLessEqual(vol, 1e-3)
        self.assertLess(float(torch.sqrt(torch.mean(out_audio ** 2))), 0.02)

    def test_onnx_embedder_output_layer_and_extra_inputs(self):
        import tempfile
        import onnx
        from onnx import TensorProto, helper
        from voice_changer.embedder.OnnxEmbedder import OnnxEmbedder

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # 1. Model with scalar int64 `output_layer` fed into Unsqueeze + `audio` input
            scalar_model_path = tmp / "scalar_ol.onnx"
            audio_vi = helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, "seq"])
            ol_vi = helper.make_tensor_value_info("output_layer", TensorProto.INT64, [])
            out_vi = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, "seq"])
            axes_t = helper.make_tensor("axes", TensorProto.INT64, [1], [0])
            unsq = helper.make_node("Unsqueeze", ["output_layer", "axes"], ["ol_1d"], name="/Unsqueeze_13")
            cast = helper.make_node("Cast", ["ol_1d"], ["ol_f"], to=TensorProto.FLOAT)
            add = helper.make_node("Add", ["audio", "ol_f"], ["out"])
            graph1 = helper.make_graph([unsq, cast, add], "scalar_ol", [audio_vi, ol_vi], [out_vi], [axes_t])
            onnx.save(helper.make_model(graph1, opset_imports=[helper.make_opsetid("", 14)]), str(scalar_model_path))

            cpu_dm = DeviceManager()
            cpu_dm.initialize(-1, True, True, False)
            with patch("voice_changer.embedder.OnnxEmbedder.DeviceManager.get_instance", return_value=cpu_dm):
                emb_cpu = OnnxEmbedder().load_model(str(scalar_model_path), "chinese_hubert_base")

            feats_cpu = torch.zeros((1, 8), dtype=torch.float32)
            res9 = emb_cpu.extract_features(feats_cpu, embOutputLayer=9, useFinalProj=True)
            res12 = emb_cpu.extract_features(feats_cpu, embOutputLayer=12, useFinalProj=False)
            self.assertEqual(res9.shape, (1, 8))
            self.assertTrue(torch.allclose(res9, torch.full((1, 8), 9.0)))
            self.assertTrue(torch.allclose(res12, torch.full((1, 8), 12.0)))

            if torch.cuda.is_available():
                cuda_dm = DeviceManager()
                cuda_dm.initialize(0, False, True, False)
                if cuda_dm.device.type == "cuda":
                    with patch("voice_changer.embedder.OnnxEmbedder.DeviceManager.get_instance", return_value=cuda_dm):
                        emb_cuda = OnnxEmbedder().load_model(str(scalar_model_path), "chinese_hubert_base")
                    feats_cuda = torch.zeros((1, 8), device=cuda_dm.device, dtype=torch.float32)
                    res9_c = emb_cuda.extract_features(feats_cuda, embOutputLayer=9, useFinalProj=True)
                    res12_c = emb_cuda.extract_features(feats_cuda, embOutputLayer=12, useFinalProj=False)
                    self.assertTrue(torch.allclose(res9_c.float().cpu(), torch.full((1, 8), 9.0), atol=1e-2))
                    self.assertTrue(torch.allclose(res12_c.float().cpu(), torch.full((1, 8), 12.0), atol=1e-2))

            # 2. Model with 1D [1] int64 `output_layer` + bool `padding_mask` and 2 outputs (`embed`, `padding_mask`)
            masked_model_path = tmp / "masked_ol.onnx"
            audio_vi2 = helper.make_tensor_value_info("source", TensorProto.FLOAT, [1, "seq"])
            pm_vi2 = helper.make_tensor_value_info("padding_mask", TensorProto.BOOL, [1, "seq"])
            ol_vi2 = helper.make_tensor_value_info("output_layer", TensorProto.INT64, [1])
            out_emb_vi2 = helper.make_tensor_value_info("embed", TensorProto.FLOAT, [1, "seq"])
            out_pm_vi2 = helper.make_tensor_value_info("out_padding_mask", TensorProto.BOOL, [1, "seq"])
            cast2 = helper.make_node("Cast", ["output_layer"], ["ol_f2"], to=TensorProto.FLOAT)
            add2 = helper.make_node("Add", ["source", "ol_f2"], ["embed"])
            id_pm = helper.make_node("Identity", ["padding_mask"], ["out_padding_mask"])
            graph2 = helper.make_graph(
                [cast2, add2, id_pm],
                "masked_ol",
                [audio_vi2, pm_vi2, ol_vi2],
                [out_emb_vi2, out_pm_vi2],
            )
            onnx.save(helper.make_model(graph2, opset_imports=[helper.make_opsetid("", 14)]), str(masked_model_path))

            with patch("voice_changer.embedder.OnnxEmbedder.DeviceManager.get_instance", return_value=cpu_dm):
                emb_masked = OnnxEmbedder().load_model(str(masked_model_path), "chinese_hubert_base")
            self.assertEqual(emb_masked._select_output_name(12), "embed")
            res_masked = emb_masked.extract_features(feats_cpu, embOutputLayer=12, useFinalProj=False)
            self.assertTrue(torch.allclose(res_masked, torch.full((1, 8), 12.0)))

            # 3. Legacy 3-output model without `output_layer` input (`units9`, `unit12`, `unit12s`)
            legacy_model_path = tmp / "legacy.onnx"
            audio_vi3 = helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, "seq"])
            u9_vi = helper.make_tensor_value_info("units9", TensorProto.FLOAT, [1, "seq"])
            u12_vi = helper.make_tensor_value_info("unit12", TensorProto.FLOAT, [1, "seq"])
            u12s_vi = helper.make_tensor_value_info("unit12s", TensorProto.FLOAT, [1, "seq"])
            c9 = helper.make_tensor("c9", TensorProto.FLOAT, [1], [9.0])
            c12 = helper.make_tensor("c12", TensorProto.FLOAT, [1], [12.0])
            c12s = helper.make_tensor("c12s", TensorProto.FLOAT, [1], [13.0])
            n9 = helper.make_node("Add", ["audio", "c9"], ["units9"])
            n12 = helper.make_node("Add", ["audio", "c12"], ["unit12"])
            n12s = helper.make_node("Add", ["audio", "c12s"], ["unit12s"])
            graph3 = helper.make_graph(
                [n9, n12, n12s],
                "legacy",
                [audio_vi3],
                [u9_vi, u12_vi, u12s_vi],
                [c9, c12, c12s],
            )
            onnx.save(helper.make_model(graph3, opset_imports=[helper.make_opsetid("", 14)]), str(legacy_model_path))

            with patch("voice_changer.embedder.OnnxEmbedder.DeviceManager.get_instance", return_value=cpu_dm):
                emb_legacy = OnnxEmbedder().load_model(str(legacy_model_path), "hubert_base")
            self.assertEqual(emb_legacy._select_output_name(9), "units9")
            self.assertEqual(emb_legacy._select_output_name(12), "unit12")
            res_l9 = emb_legacy.extract_features(feats_cpu, embOutputLayer=9, useFinalProj=True)
            res_l12 = emb_legacy.extract_features(feats_cpu, embOutputLayer=12, useFinalProj=False)
            self.assertTrue(torch.allclose(res_l9, torch.full((1, 8), 9.0)))
            self.assertTrue(torch.allclose(res_l12, torch.full((1, 8), 12.0)))

    def test_causal_polyphase_resampler_antialiasing_and_passband(self):
        resampler = CausalPolyphaseResampler(48000, 16000)
        t = torch.arange(48000, dtype=torch.float32) / 48000.0
        # 6 kHz passband tone should remain flat (< 0.2 dB attenuation)
        pass_in = torch.sin(2.0 * math.pi * 6000.0 * t)
        pass_out = resampler(pass_in)
        pass_mid = pass_out[len(pass_out) // 4 : 3 * len(pass_out) // 4]
        pass_db = 20.0 * math.log10(float(torch.sqrt(torch.mean(pass_mid ** 2))) / math.sqrt(0.5) + 1e-12)
        self.assertGreater(pass_db, -0.2)

        # 8 kHz Nyquist stopband tone should be attenuated by >= 55 dB
        resampler.reset()
        stop_in = torch.sin(2.0 * math.pi * 8000.0 * t)
        stop_out = resampler(stop_in)
        stop_mid = stop_out[len(stop_out) // 4 : 3 * len(stop_out) // 4]
        stop_db = 20.0 * math.log10(float(torch.sqrt(torch.mean(stop_mid ** 2))) / math.sqrt(0.5) + 1e-12)
        self.assertLessEqual(stop_db, -55.0)

    def test_reflect_kaiser_resampler_hf_and_44100_phase(self):
        from voice_changer.common.AudioDSP import ReflectKaiserResampler

        # 40k -> 48k: 18 kHz passband within 0.5 dB, 21 kHz image (from 19 kHz) <= -60 dB
        r_48 = ReflectKaiserResampler(40000, 48000)
        t40 = torch.arange(40000, dtype=torch.float32) / 40000.0
        y18 = r_48(torch.sin(2.0 * math.pi * 18000.0 * t40))[8000:40000].numpy()
        rms18_db = 20.0 * math.log10(float(np.sqrt(np.mean(y18 ** 2))) / math.sqrt(0.5) + 1e-12)
        self.assertGreater(rms18_db, -0.5)

        y19 = r_48(torch.sin(2.0 * math.pi * 19000.0 * t40))[8000:40000].numpy()
        spec = np.abs(np.fft.rfft(y19 * np.hanning(len(y19))))
        freqs = np.fft.rfftfreq(len(y19), d=1.0 / 48000.0)
        sig_db = 20.0 * math.log10(float(spec[np.argmin(np.abs(freqs - 19000.0))]) / (len(y19) / 4.0) + 1e-12)
        img_db = 20.0 * math.log10(float(spec[np.argmin(np.abs(freqs - 21000.0))]) / (len(y19) / 4.0) + 1e-12)
        self.assertLessEqual(img_db - sig_db, -60.0)

        # 40k -> 44.1k (q=400, p=441): zero fractional phase offset & flat chunk edges
        r_44 = ReflectKaiserResampler(40000, 44100)
        n_in = 1600
        t_in = torch.arange(n_in, dtype=torch.float32) / 40000.0
        sig_40 = 0.5 * torch.sin(2.0 * math.pi * 440.0 * t_in)
        out_44 = r_44(sig_40).numpy()
        self.assertEqual(len(out_44), 1764)
        t_ref = np.arange(1764, dtype=np.float32) / 44100.0
        ref_44 = 0.5 * np.sin(2.0 * math.pi * 440.0 * t_ref)
        self.assertLess(float(np.max(np.abs(out_44 - ref_44))), 0.01)

    def test_pipeline_exec_merged_formant_and_output_resampling(self):
        class DummyEmbedder:
            def extract_features(self, feats, embOutputLayer=9, useFinalProj=True):
                n_frames = feats.shape[1] // 320
                return torch.zeros((1, n_frames, 768), dtype=feats.dtype, device=feats.device)

        class DummyPitchExtractor:
            def extract(self, audio, sr, window):
                n_frames = audio.shape[0] // window + 1
                return torch.full((n_frames,), 200.0, dtype=torch.float32, device=audio.device)

        class DummyInferencer:
            is_refinegan = False

            def infer(self, feats, p_len, pitch, pitchf, sid, skip_head, return_length, formant_length):
                return torch.full((formant_length * 400,), 0.4, dtype=torch.float32, device=feats.device)

        pipe = Pipeline(
            embedder=DummyEmbedder(),
            inferencer=DummyInferencer(),
            pitchExtractor=DummyPitchExtractor(),
            index=None,
            index_reconstruct=None,
            use_f0=True,
            model_sr=40000,
            embChannels=768,
        )
        audio_16k = torch.zeros(30 * 160, dtype=torch.float32)
        try:
            out = pipe.exec(
                sid=0,
                audio=audio_16k,
                pitch=None,
                pitchf=None,
                f0_up_key=0.0,
                index_rate=0.0,
                audio_feats_len=30,
                silence_front=0,
                embOutputLayer=9,
                useFinalProj=True,
                skip_head=10,
                return_length=20,
                protect=0.33,
                formant_shift=3.0,
                output_sr=48000,
            )
            self.assertEqual(out.shape[0], 20 * 480)
            self.assertEqual(len(pipe._formant_resamplers), 1)
            # Edges should be flat around 0.4 without zero-padding droop
            self.assertAlmostEqual(float(out[:8].mean().item()), 0.4, delta=0.01)
            self.assertAlmostEqual(float(out[-8:].mean().item()), 0.4, delta=0.01)
        finally:
            pipe._executor.shutdown(wait=True)

    def test_numpy_causal_polyphase_resampler_44100_48000_stopband(self):
        from voice_changer.common.ServerAEC import NumpyCausalPolyphaseResampler

        r_dn = NumpyCausalPolyphaseResampler(48000, 44100)
        t48 = np.arange(48000, dtype=np.float32) / 48000.0
        # 22.05 kHz Nyquist stopband attenuation >= 50 dB
        stop_in = np.sin(2.0 * np.pi * 22050.0 * t48).astype(np.float32)
        stop_out = r_dn.process(stop_in)
        stop_mid = stop_out[len(stop_out) // 4 : 3 * len(stop_out) // 4]
        stop_db = 20.0 * math.log10(float(np.sqrt(np.mean(stop_mid ** 2))) / math.sqrt(0.5) + 1e-12)
        self.assertLessEqual(stop_db, -50.0)

    def test_voice_changer_v2_cross_sample_rate_sola_length(self):
        settings = VoiceChangerSettings()
        settings.inputSampleRate = 44100
        settings.outputSampleRate = 48000
        settings.serverReadChunkSize = 96
        settings.extraConvertSize = 0.25
        settings.crossFadeOverlapSize = 0.04

        vc = VoiceChangerV2(settings)
        expected_out_block = int(round(vc.block_frame * 48000 / 44100.0))
        expected_crossfade = int(0.04 * 48000)
        self.assertEqual(vc.crossfade_frame, expected_crossfade)

        class StubModel:
            voiceChangerType = "RVC"
            def inference(self, audio_in):
                total_len = expected_out_block + vc.crossfade_frame + vc.sola_search_frame
                t = torch.arange(total_len, dtype=torch.float32) / 48000.0
                return 0.25 * torch.sin(2.0 * math.pi * 220.0 * t), 0.1
            def realloc(self, *args, **kwargs):
                pass
            def set_sampling_rate(self, *args, **kwargs):
                pass
            def update_settings(self, *args, **kwargs):
                pass
            def get_processing_sampling_rate(self):
                return 40000

        vc.vcmodel = StubModel()
        in_chunk = np.zeros(vc.block_frame, dtype=np.float32)
        out1, _ = vc.process_audio(in_chunk)
        out2, _ = vc.process_audio(in_chunk)
        self.assertEqual(len(out1), expected_out_block)
        self.assertEqual(len(out2), expected_out_block)
        self.assertGreater(float(np.max(np.abs(out2))), 0.1)

    def test_model_author_metadata_extraction_and_persistence(self):
        import json
        import tempfile
        from types import SimpleNamespace
        from data.ModelSlot import loadSlotInfo, saveSlotInfo
        from voice_changer.RVC.RVCModelSlotGenerator import RVCModelSlotGenerator
        from voice_changer.utils.LoadModelParams import LoadModelParamFile, LoadModelParams

        config = [
            1025, 32, 192, 64, 128, 2, 2, 3, 0.0,
            "1", [3, 7, 11], [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
            [10, 10, 2, 2], 512, [16, 16, 4, 4], 109, 256, 40000,
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            slot_dir = Path(tmpdir) / "0"
            slot_dir.mkdir(parents=True, exist_ok=True)

            # 1. .pth with author -> converted to .safetensors and preserved
            pth_with_author = slot_dir / "with_author.pth"
            torch.save(
                {
                    "config": config,
                    "f0": 1,
                    "version": "v2",
                    "author": "  Alice  ",
                    "weight": {"emb_g.weight": torch.zeros(109, 256)},
                },
                str(pth_with_author),
            )
            props = LoadModelParams(
                voiceChangerType="RVC",
                modelId="0",
                files=[LoadModelParamFile(name="with_author.pth", kind="rvcModel", dir="")],
                params={},
            )
            with patch(
                "voice_changer.RVC.RVCModelSlotGenerator.get_settings",
                return_value=SimpleNamespace(model_dir=tmpdir),
            ):
                slot_pth = RVCModelSlotGenerator.load_model(props)
                self.assertEqual(slot_pth.author, "Alice")
                self.assertEqual(slot_pth.modelFile, "model.safetensors")

                # Reload converted .safetensors directly
                props_sf = LoadModelParams(
                    voiceChangerType="RVC",
                    modelId="0",
                    files=[LoadModelParamFile(name="model.safetensors", kind="rvcModel", dir="")],
                    params={},
                )
                slot_sf = RVCModelSlotGenerator.load_model(props_sf)
                self.assertEqual(slot_sf.author, "Alice")

            # 2. .pth without author -> ""
            pth_no_author = slot_dir / "no_author.pth"
            torch.save(
                {
                    "config": config,
                    "f0": 1,
                    "version": "v2",
                    "weight": {"emb_g.weight": torch.zeros(109, 256)},
                },
                str(pth_no_author),
            )
            props_no_author = LoadModelParams(
                voiceChangerType="RVC",
                modelId="0",
                files=[LoadModelParamFile(name="no_author.pth", kind="rvcModel", dir="")],
                params={},
            )
            with patch(
                "voice_changer.RVC.RVCModelSlotGenerator.get_settings",
                return_value=SimpleNamespace(model_dir=tmpdir),
            ):
                slot_empty = RVCModelSlotGenerator.load_model(props_no_author)
                self.assertEqual(slot_empty.author, "")

            # 3. ONNX metadata cases
            base_onnx_meta = {
                "embChannels": 768,
                "embOutputLayer": 12,
                "useFinalProj": False,
                "f0": True,
                "samplingRate": 40000,
                "version": "2",
            }
            onnx_cases = [
                (
                    {
                        "metadata": json.dumps(base_onnx_meta),
                        "model_info": json.dumps({"author": "Bob"}),
                    },
                    "Bob",
                ),
                (
                    {
                        "metadata": json.dumps({**base_onnx_meta, "author": "Carol"}),
                    },
                    "Carol",
                ),
                (
                    {
                        "metadata": json.dumps(base_onnx_meta),
                    },
                    "",
                ),
            ]
            dummy_onnx = slot_dir / "dummy.onnx"
            dummy_onnx.write_bytes(b"")
            for custom_map, expected_author in onnx_cases:
                fake_session = SimpleNamespace(
                    get_modelmeta=lambda m=custom_map: SimpleNamespace(custom_metadata_map=m)
                )
                with patch(
                    "voice_changer.RVC.RVCModelSlotGenerator.onnxruntime.InferenceSession",
                    return_value=fake_session,
                ):
                    slot_onnx = RVCModelSlotGenerator._setInfoByONNX(str(dummy_onnx), RVCModelSlot(samplingRate=40000))
                self.assertEqual(slot_onnx.author, expected_author)

            # 4. saveSlotInfo / loadSlotInfo round-trip & legacy params.json fallback
            saveSlotInfo(tmpdir, "0", slot_pth)
            loaded = loadSlotInfo(tmpdir, "0")
            self.assertEqual(loaded.author, "Alice")

            params_path = slot_dir / "params.json"
            legacy_data = json.loads(params_path.read_text(encoding="utf-8"))
            legacy_data.pop("author", None)
            params_path.write_text(json.dumps(legacy_data), encoding="utf-8")
            loaded_legacy = loadSlotInfo(tmpdir, "0")
            self.assertEqual(loaded_legacy.author, "")

    def test_model_custom_name_and_standardized_filenames(self):
        import tempfile
        from types import SimpleNamespace
        from data.ModelSlot import saveSlotInfo
        from voice_changer.ModelSlotManager import ModelSlotManager
        from voice_changer.RVC.RVCModelSlotGenerator import RVCModelSlotGenerator
        from voice_changer.utils.LoadModelParams import LoadModelParamFile, LoadModelParams

        config = [
            1025, 32, 192, 64, 128, 2, 2, 3, 0.0,
            "1", [3, 7, 11], [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
            [10, 10, 2, 2], 512, [16, 16, 4, 4], 109, 256, 40000,
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir) / "models"
            upload_dir = Path(tmpdir) / "uploads"
            model_dir.mkdir(parents=True, exist_ok=True)
            upload_dir.mkdir(parents=True, exist_ok=True)

            # 1. Custom non-ASCII name preserved while model & index files are standardized
            slot1_dir = model_dir / "slot_custom"
            slot1_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "config": config,
                    "f0": 1,
                    "version": "v2",
                    "weight": {"emb_g.weight": torch.zeros(109, 256)},
                },
                str(slot1_dir / "orig_weights.pth"),
            )
            (slot1_dir / "added_orig.index").write_bytes(b"idx")

            props_custom = LoadModelParams(
                voiceChangerType="RVC",
                modelId="slot_custom",
                files=[
                    LoadModelParamFile(name="orig_weights.pth", kind="rvcModel", dir=""),
                    LoadModelParamFile(name="added_orig.index", kind="rvcIndex", dir=""),
                ],
                params={"name": "初音未来 (V2)"},
            )
            with patch(
                "voice_changer.RVC.RVCModelSlotGenerator.get_settings",
                return_value=SimpleNamespace(model_dir=str(model_dir)),
            ):
                slot_custom = RVCModelSlotGenerator.load_model(props_custom)

            self.assertIsNotNone(slot_custom)
            self.assertEqual(slot_custom.name, "初音未来 (V2)")
            self.assertEqual(slot_custom.modelFile, "model.safetensors")
            self.assertEqual(slot_custom.indexFile, "model.index")
            self.assertTrue((slot1_dir / "model.safetensors").exists())
            self.assertTrue((slot1_dir / "model.index").exists())
            self.assertFalse((slot1_dir / "orig_weights.pth").exists())
            self.assertFalse((slot1_dir / "added_orig.index").exists())

            # 2. Without params["name"], falls back to uploaded filename stem while standardizing files
            slot2_dir = model_dir / "slot_fallback"
            slot2_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "config": config,
                    "f0": 1,
                    "version": "v2",
                    "weight": {"emb_g.weight": torch.zeros(109, 256)},
                },
                str(slot2_dir / "my_singer_v2.pth"),
            )
            (slot2_dir / "my_singer.index").write_bytes(b"idx2")

            props_fallback = LoadModelParams(
                voiceChangerType="RVC",
                modelId="slot_fallback",
                files=[
                    LoadModelParamFile(name="my_singer_v2.pth", kind="rvcModel", dir=""),
                    LoadModelParamFile(name="my_singer.index", kind="rvcIndex", dir=""),
                ],
                params={},
            )
            with patch(
                "voice_changer.RVC.RVCModelSlotGenerator.get_settings",
                return_value=SimpleNamespace(model_dir=str(model_dir)),
            ):
                slot_fallback = RVCModelSlotGenerator.load_model(props_fallback)

            self.assertIsNotNone(slot_fallback)
            self.assertEqual(slot_fallback.name, "my_singer_v2")
            self.assertEqual(slot_fallback.modelFile, "model.safetensors")
            self.assertEqual(slot_fallback.indexFile, "model.index")
            self.assertTrue((slot2_dir / "model.safetensors").exists())
            self.assertTrue((slot2_dir / "model.index").exists())

            # 3. Thumbnail standardization and old thumbnail cleanup in ModelSlotManager.store_model_assets
            saveSlotInfo(str(model_dir), "slot_custom", slot_custom)
            manager = ModelSlotManager(str(model_dir))
            (upload_dir / "custom_avatar.PNG").write_bytes(b"pngdata")

            with patch("voice_changer.ModelSlotManager.UPLOAD_DIR", str(upload_dir)):
                updated = manager.store_model_assets({
                    "modelId": "slot_custom",
                    "name": "iconFile",
                    "file": "custom_avatar.PNG",
                })
                self.assertEqual(updated.iconFile, "thumbnail.png")
                self.assertTrue((slot1_dir / "thumbnail.png").exists())

                (upload_dir / "new_avatar.JPG").write_bytes(b"jpgdata")
                updated2 = manager.store_model_assets({
                    "modelId": "slot_custom",
                    "name": "iconFile",
                    "file": "new_avatar.JPG",
                })
                self.assertEqual(updated2.iconFile, "thumbnail.jpg")
                self.assertTrue((slot1_dir / "thumbnail.jpg").exists())
                self.assertFalse((slot1_dir / "thumbnail.png").exists())

    def test_rms_envelope_hop_continuity_and_sibilant_bandwidth_matching(self):
        from voice_changer.common.AudioDSP import apply_speech_rms_envelope

        # 1. Hop-boundary state continuity: voiced first 160 ms, silent last 60 ms overlap tail.
        # Returned prev_gain with hop_samples=160ms must stay voiced (~1.0), not drop to tail silence (~0.05).
        t_16k = torch.arange(3520, dtype=torch.float32) / 16000.0  # 220 ms
        t_48k = torch.arange(10560, dtype=torch.float32) / 48000.0  # 220 ms
        in_16k = 0.25 * torch.sin(2.0 * math.pi * 250.0 * t_16k)
        in_16k[2560:] = 0.0  # silent after 160 ms
        out_48k = 0.25 * torch.sin(2.0 * math.pi * 250.0 * t_48k)

        _, gain_no_hop = apply_speech_rms_envelope(
            in_16k, out_48k, 48000, rms_mix_rate=0.4, prev_gain=torch.tensor(1.0)
        )
        _, gain_with_hop = apply_speech_rms_envelope(
            in_16k, out_48k, 48000, rms_mix_rate=0.4, prev_gain=torch.tensor(1.0), hop_samples=7680
        )
        self.assertLess(float(gain_no_hop), 0.35)
        self.assertGreater(float(gain_with_hop), 0.75)

        # 2. Bandwidth matching: 12 kHz sibilant energy in 48 kHz model output must not bias out_rms > in_rms
        t_sib_16k = torch.arange(3200, dtype=torch.float32) / 16000.0
        t_sib_48k = torch.arange(9600, dtype=torch.float32) / 48000.0
        in_sib = 0.2 * torch.sin(2.0 * math.pi * 3000.0 * t_sib_16k)
        out_sib_base = 0.2 * torch.sin(2.0 * math.pi * 3000.0 * t_sib_48k)
        out_sib_hf = out_sib_base + 0.35 * torch.sin(2.0 * math.pi * 12000.0 * t_sib_48k)

        res_hf, _ = apply_speech_rms_envelope(
            in_sib, out_sib_hf, 48000, rms_mix_rate=1.0, prev_gain=torch.tensor(1.0)
        )
        rms_in_band = float(torch.sqrt(torch.mean(out_sib_hf ** 2)))
        rms_after = float(torch.sqrt(torch.mean(res_hf ** 2)))
        self.assertGreater(rms_after / max(rms_in_band, 1e-8), 0.75)

    def test_rvcr2_rms_reference_alignment_without_lookahead(self):
        settings = VoiceChangerSettings()
        settings.inputSampleRate = 48000
        settings.outputSampleRate = 48000
        settings.crossFadeOverlapSize = 0.04
        settings.extraConvertSize = 0.1
        settings.serverReadChunkSize = 24
        settings.lookaheadSize = 0.0
        settings.rmsMixRate = 0.4

        slot = RVCModelSlot(samplingRate=40000, f0=True)
        rvc = RVCr2(slot, settings)
        rvc.resampler_in = CausalPolyphaseResampler(48000, 16000)
        rvc.resampler_out = BypassResampler()
        rvc.realloc(3072, int(0.1 * 48000), int(0.04 * 48000), int(0.016 * 48000))

        # Populate convert_buffer tail with speech while audio_buffer stays smaller than return_length*160
        expected_ref_len = rvc.return_length * 160
        self.assertGreater(expected_ref_len, rvc.audio_buffer.shape[0])

        captured = {}
        pipe = MagicMock(spec=Pipeline)
        pipe.use_f0 = True
        pipe.exec.side_effect = lambda *args, **kwargs: torch.ones(
            int(round(rvc.return_length * 480)), dtype=torch.float32
        ) * 0.2
        rvc.pipeline = pipe

        def _capture_rms(rms_ref, audio_model, **kwargs):
            captured["ref_len"] = int(rms_ref.shape[0])
            captured["hop_samples"] = kwargs.get("hop_samples")
            return audio_model, torch.tensor(1.0)

        with patch("voice_changer.RVC.RVCr2.apply_speech_rms_envelope", side_effect=_capture_rms):
            rvc.inference(np.ones(3072, dtype=np.float32) * 0.1, bypass_silence_gate=True)

        self.assertEqual(captured["ref_len"], expected_ref_len)
        self.assertEqual(captured["hop_samples"], 3072)

    def test_peak_limiter_active_without_agc_and_server_output_gain_clipping_guard(self):
        # 1. StatefulPeakLimiter active even when agcEnabled=False -> low THD on sustained hot signal
        sr = 48000
        settings = VoiceChangerSettings()
        settings.outputSampleRate = sr
        settings.agcEnabled = False
        vc = VoiceChangerV2(settings)

        t = np.arange(16384, dtype=np.float32) / sr
        loud = 1.25 * np.sin(2.0 * math.pi * 440.0 * t)
        chunks = [vc._apply_post_cpu_chain(loud[i : i + 1024], 1024) for i in range(0, len(loud), 1024)]
        out_cat = np.concatenate(chunks)
        self.assertLess(float(np.max(np.abs(out_cat))), 1.0)
        self.assertLess(_compute_thd(out_cat[8192:], 440.0, sr), 0.02)

        # 2. ServerAudio._fill_output_buffer protects output against >1.0 gain clipping
        sa = ServerAudio(MagicMock(), settings)
        settings.serverOutputAudioGain = 2.0
        sa.out_ring = Float32RingBuffer(4096)
        sa.out_ring.write(np.full(1024, 0.8, dtype=np.float32))
        sa._out_underrun = False
        sa._out_has_started = True
        outdata = np.zeros((1024, 1), dtype=np.float32)
        sa._fill_output_buffer(outdata, 1024)
        self.assertLess(float(np.max(np.abs(outdata))), 1.0)
        self.assertAlmostEqual(sa._out_last_sample, 0.8, places=5)

    def test_dfn3_stateful_streaming_matches_offline_and_fast_rtf(self):
        import time
        from df.enhance import enhance
        from voice_changer.common.ServerDFN3 import ServerDFN3

        sr = 48000
        chunk_size = 2048
        dfn3 = ServerDFN3(sample_rate=sr, auto_download=False)
        self.assertTrue(dfn3.available)
        self.assertTrue(dfn3._streaming_ready)

        dur_s = 2.0
        n_total = int(round(dur_s * sr))
        t = np.arange(n_total, dtype=np.float32) / float(sr)
        rng = np.random.default_rng(777)
        noisy = (rng.normal(0.0, 0.03, size=n_total) + 0.25 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32)

        dfn3._df_state.reset()
        ref = enhance(
            dfn3._model,
            dfn3._df_state,
            torch.from_numpy(noisy).unsqueeze(0),
            pad=True,
            atten_lim_db=dfn3._atten_lim_db,
        ).squeeze(0).numpy()
        dfn3.reset()

        # Warmup
        _ = dfn3.process(np.zeros(2400, dtype=np.float32))
        dfn3.reset()

        t0 = time.perf_counter()
        out_all = np.concatenate(
            [dfn3.process(noisy[i : min(n_total, i + chunk_size)]) for i in range(0, n_total, chunk_size)]
        )
        elapsed = time.perf_counter() - t0
        rtf = elapsed / dur_s

        delay = 4 * dfn3._hop
        valid = min(len(out_all) - delay, len(ref))
        max_abs_diff = float(np.max(np.abs(out_all[delay : delay + valid] - ref[:valid])))
        self.assertLess(max_abs_diff, 1e-3, f"Streaming DFN3 drifted from offline: {max_abs_diff}")
        self.assertLess(rtf, 0.15, f"Stateful DFN3 RTF too slow: {rtf:.4f}")

    def test_sinegen_fp16_phase_precision_and_jit(self):
        from voice_changer.RVC.inferencer.rvc_models.infer_pack.models import SineGen

        dev = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
        sg = SineGen(samp_rate=48000, harmonic_num=0, sine_amp=0.1, noise_std=0.0).to(dev)
        f0_f32 = torch.full((1, 40, 1), 220.0, dtype=torch.float32, device=dev)
        torch.manual_seed(0)
        ref = sg._f02sine(f0_f32, 480)

        if dev.type == "cuda":
            sg_jit = torch.jit.script(sg)
            f0_f16 = f0_f32.half()
            torch.manual_seed(0)
            out_f16 = sg_jit._f02sine(f0_f16, 480).float()
            max_err = float((ref - out_f16).abs().max().item())
            self.assertLess(max_err, 1e-2, f"SineGen FP16 phase drift too high: {max_err}")

    def test_device_manager_use_onnx_fp16_semantics(self):
        dm = DeviceManager()
        dm.device = torch.device("cuda", 0)
        dm.fp16_available = True
        dm.bf16_available = True
        for prec, expected in (
            ("fp16", True),
            ("amp_fp16", True),
            ("bf16", False),
            ("amp_bf16", False),
            ("fp32", False),
        ):
            dm.set_inference_precision(prec)
            self.assertEqual(dm.use_onnx_fp16(), expected, f"Failed for precision={prec}")

    def test_gpu_index_fp16_coarse_oversampled_rerank_matches_fp32(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        torch.manual_seed(123)
        dev = torch.device("cuda", 0)
        bank = torch.randn(512, 64, dtype=torch.float32)
        queries = bank[:12].to(dev) + 0.05 * torch.randn(12, 64, device=dev, dtype=torch.float32)

        pipe_fp32 = Pipeline.__new__(Pipeline)
        pipe_fp32.device = dev
        pipe_fp32.use_index = True
        pipe_fp32.use_gpu_index = False
        pipe_fp32.use_torch_gpu_index = True
        pipe_fp32.index_reconstruct = bank.to(dev)
        pipe_fp32._gpu_index_norms = torch.sum(pipe_fp32.index_reconstruct ** 2, dim=1)
        pipe_fp32._gpu_index_norms_match = pipe_fp32._gpu_index_norms.unsqueeze(0).contiguous()
        pipe_fp32._index_search_device = "gpu"

        pipe_fp16 = Pipeline.__new__(Pipeline)
        pipe_fp16.device = dev
        pipe_fp16.use_index = True
        pipe_fp16.use_gpu_index = False
        pipe_fp16.use_torch_gpu_index = False
        pipe_fp16.index_reconstruct = bank.clone()
        pipe_fp16._gpu_index_norms = None
        pipe_fp16._gpu_index_norms_match = None
        pipe_fp16._gpu_index_fp16_disabled = False
        pipe_fp16._index_search_device = "cpu"
        pipe_fp16.set_index_search_device("gpu")
        self.assertEqual(pipe_fp16.index_reconstruct.dtype, torch.float16)

        for k in (1, 8):
            out_ref, gate_ref = pipe_fp32._search_index_with_gate(queries, top_k=k, gate_strength=1.0)
            out_fp16, gate_fp16 = pipe_fp16._search_index_with_gate(queries, top_k=k, gate_strength=1.0)
            cos = torch.nn.functional.cosine_similarity(out_ref.float(), out_fp16.float(), dim=-1)
            self.assertGreater(float(cos.min().item()), 0.999)
            self.assertTrue(torch.allclose(gate_ref, gate_fp16, atol=2e-2))

    def test_autotune_tail_resets_across_unvoiced_frames_without_sync(self):
        pipe = Pipeline.__new__(Pipeline)
        pipe.last_f0_smoothed = 220.0
        at_eff = MagicMock()
        at_eff.parameters = {"pitchCeiling": "Off", "retuneSpeed": 35.0}

        f0 = torch.tensor([220.0, 220.0, 0.0, 440.0], dtype=torch.float32)
        out = pipe._apply_autotune_tail(f0, at_eff, new_frames=4)
        self.assertEqual(float(out[2].item()), 0.0)
        # Voiced onset after unvoiced frame must snap directly to 440 Hz (no glide from 220 Hz)
        self.assertAlmostEqual(float(out[3].item()), 440.0, places=2)

        # Unvoiced trailing frame leaves last_f0_smoothed == 0 so next chunk onset starts clean
        f0_end_uv = torch.tensor([220.0, 0.0], dtype=torch.float32)
        _ = pipe._apply_autotune_tail(f0_end_uv, at_eff, new_frames=2)
        f0_next = torch.tensor([220.0], dtype=torch.float32)
        out_next = pipe._apply_autotune_tail(f0_next, at_eff, new_frames=1)
        self.assertAlmostEqual(float(out_next[0].item()), 220.0, places=2)

    def test_silero_vad_causal_resampler_continuity(self):
        from voice_changer.common.AudioDSP import SileroVAD

        vad = SileroVAD()
        vad._load_attempted = True
        vad._available = True
        captured_inputs = []

        class _MockSession:
            def run(self, _out, feeds):
                captured_inputs.append(feeds["input"][0, SileroVAD.CONTEXT_SAMPLES :].copy())
                return np.array([[0.8]], dtype=np.float32), feeds["state"]

        vad._session = _MockSession()
        sr = 48000
        t = np.arange(9600, dtype=np.float32) / float(sr)
        sig = 0.25 * np.sin(2.0 * np.pi * 300.0 * t)
        for i in range(0, len(sig), 1200):
            prob = vad.process_chunk(sig[i : i + 1200], sr)
            if i >= 1200:
                self.assertAlmostEqual(prob, 0.8, places=5)

        self.assertIsNotNone(vad._resampler)
        concat_16k = np.concatenate(captured_inputs)
        # Steady-state 300 Hz sine after resampler warmup should have low discontinuity across 512-sample VAD frames
        diffs = np.abs(np.diff(concat_16k[1024:]))
        self.assertLess(float(np.max(diffs)), 0.04)

    def test_post_sola_rms_envelope_alignment_and_silence_tail_attenuation(self):
        settings = VoiceChangerSettings()
        settings.inputSampleRate = 48000
        settings.outputSampleRate = 48000
        settings.crossFadeOverlapSize = 0.04
        settings.extraConvertSize = 0.1
        settings.serverReadChunkSize = 24
        settings.rmsMixRate = 1.0

        vc = VoiceChangerV2(settings)
        block = vc.block_frame  # 3072
        slot = RVCModelSlot(samplingRate=48000, f0=True)
        rvc = RVCr2(slot, settings)
        rvc.resampler_in = CausalPolyphaseResampler(48000, 16000)
        rvc.resampler_out = BypassResampler()
        rvc.realloc(block, vc.extra_frame, vc.crossfade_frame, vc.sola_search_frame)

        t_in = np.arange(block, dtype=np.float32) / 48000.0
        in_chunk = (0.05 * np.sin(2.0 * np.pi * 200.0 * t_in)).astype(np.float32)

        pipe = MagicMock(spec=Pipeline)
        pipe.use_f0 = True
        total_out_len = int(round(rvc.return_length * 480))
        t_out = torch.arange(total_out_len, dtype=torch.float32) / 48000.0
        pipe.exec.side_effect = lambda *a, **kw: 0.4 * torch.sin(2.0 * np.pi * 200.0 * t_out)
        rvc.pipeline = pipe

        vc.vcmodel = rvc
        # Warmup once so CausalPolyphaseResampler settles, then test voiced->silence tail attenuation
        out1, _ = vc.process_audio(in_chunk)
        out2, _ = vc.process_audio(in_chunk)
        self.assertEqual(len(out1), block)
        self.assertEqual(len(out2), block)
        self.assertIsNotNone(rvc._rms_gain_ema_t)
        gain_val = float(rvc._rms_gain_ema_t.item())
        self.assertLess(gain_val, 0.6)

        # Silence flush should attenuate residual sola_buffer by last EMA gain
        vc.sola_buffer.fill_(1.0)
        vc._was_voiced = True
        flushed = vc._flush_silence_sola_np(block)
        self.assertLess(float(flushed[0]), gain_val + 1e-4)

    def test_index_temporal_smoothing_odd_hop_10ms_half_frame_interp(self):
        prev_seq = torch.tensor([[0.0], [2.0], [4.0], [6.0], [8.0]], dtype=torch.float32)
        seq = torch.tensor([[5.0], [7.0], [9.0], [11.0]], dtype=torch.float32)

        # hop_10ms = 5 -> h = 2 -> left_pad = 0.5 * (prev[1:2] + prev[2:3]) = [[3.0]]
        # Frame 0 smoothed with 3-tap s=1.0: 0.25*(3.0 + 7.0) + 0.5*5.0 = 5.0
        sm5 = Pipeline._smooth_index_temporal(seq, smooth=1.0, prev_seq=prev_seq, hop_10ms=5)
        self.assertAlmostEqual(float(sm5[0, 0].item()), 5.0, places=5)

        # hop_10ms = 3 -> h = 1 -> left_pad = 0.5 * (prev[0:1] + prev[1:2]) = [[1.0]]
        # Frame 0 smoothed with 3-tap s=1.0: 0.25*(1.0 + 7.0) + 0.5*5.0 = 4.5
        sm3 = Pipeline._smooth_index_temporal(seq, smooth=1.0, prev_seq=prev_seq, hop_10ms=3)
        expected_0 = 0.25 * (1.0 + 7.0) + 0.5 * 5.0
        self.assertAlmostEqual(float(sm3[0, 0].item()), expected_0, places=5)

    def test_rmvpe_fcpe_primary_backup_prefix_skip_exact(self):
        # Frames 0..3 agree (both_high), 4..5 silent (unvoiced_run == 2), frame 6 triggers backup arbitration,
        # with hop_frames=4 -> hist_end = 12 - 4 = 8 (> start_t=6, so hist_end - start_t == 2).
        f1 = torch.tensor([220.0, 221.0, 222.0, 223.0, 0.0, 0.0, 0.0, 224.0, 225.0, 226.0, 227.0, 228.0], dtype=torch.float32)
        c1 = torch.tensor([0.25, 0.25, 0.25, 0.25, 0.0, 0.0, 0.0, 0.25, 0.25, 0.25, 0.25, 0.25], dtype=torch.float32)
        f2 = torch.tensor([220.0, 221.0, 222.0, 223.0, 0.0, 0.0, 223.5, 224.0, 225.0, 226.0, 227.0, 228.0], dtype=torch.float32)
        c2 = torch.tensor([0.08, 0.08, 0.08, 0.08, 0.0, 0.0, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08], dtype=torch.float32)

        f0_fused, _, _ = RMVPEFcpePitchExtractor._fuse_predictions_with_conf_np(
            f1, c1, f2, c2, initial_prev_cent=1200.0 * math.log2(440.0 / 10.0), hop_frames=4, primary_backup=True
        )

        # Compare against direct full-sequence _arbitrate_primary_backup
        s1 = RMVPEFcpePitchExtractor._calibrate_confidence_np(c1.numpy(), 0.020, 0.08)
        s2 = RMVPEFcpePitchExtractor._calibrate_confidence_np(c2.numpy(), 0.004, 0.035)
        v1_high = (f1.numpy() > 0.0) & (c1.numpy() >= 0.032)
        v2_high = (f2.numpy() > 0.0) & (c2.numpy() >= 0.006)
        v1_low = (f1.numpy() > 0.0) & (c1.numpy() >= 0.020)
        v2_low = (f2.numpy() > 0.0) & (c2.numpy() >= 0.004)
        cent1 = np.where(v1_low, np.float32(1200.0) * np.log2(np.maximum(f1.numpy(), np.float32(10.0)) / np.float32(10.0)), np.float32(0.0))
        cent2 = np.where(v2_low, np.float32(1200.0) * np.log2(np.maximum(f2.numpy(), np.float32(10.0)) / np.float32(10.0)), np.float32(0.0))
        cent_tail_blend = (np.float32(0.75) * s1 * cent1 + np.float32(0.25) * s2 * cent2) / np.maximum(np.float32(0.75) * s1 + np.float32(0.25) * s2, np.float32(1e-6))

        cent_ref, voiced_ref, _ = RMVPEFcpePitchExtractor._arbitrate_primary_backup(
            T=12,
            hist_end=8,
            initial_prev_cent=1200.0 * math.log2(440.0 / 10.0),
            v1_high_l=v1_high.tolist(),
            v2_high_l=v2_high.tolist(),
            v1_low_l=v1_low.tolist(),
            v2_low_l=v2_low.tolist(),
            cent1_l=cent1.tolist(),
            cent2_l=cent2.tolist(),
            diff_l=np.abs(cent1 - cent2).tolist(),
            s1_l=s1.tolist(),
            s2_l=s2.tolist(),
            cent_tail_blend_l=cent_tail_blend.tolist(),
        )
        f0_ref = np.where(
            np.asarray(voiced_ref, dtype=bool),
            np.float32(10.0) * np.power(np.float32(2.0), np.asarray(cent_ref, dtype=np.float32) / np.float32(1200.0)),
            np.float32(0.0),
        )
        self.assertTrue(np.allclose(f0_fused, f0_ref, atol=1e-6), f"Mismatch: {f0_fused} vs {f0_ref}")

    def test_ema_and_autotune_helpers_multi_pass_cuda_no_hang(self):
        from voice_changer.common.AudioDSP import _smooth_rms_gains, _smooth_voicing_mix
        from voice_changer.RVC.pipeline.Pipeline import _causal_autotune_smooth

        dev = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
        tg = torch.tensor([0.8, 0.9, 0.2, 0.1, 0.7] * 3, dtype=torch.float32, device=dev)
        sf = torch.tensor([1.0, 1.0, 0.2, 0.1, 1.0] * 3, dtype=torch.float32, device=dev)
        init = torch.tensor(1.0, dtype=torch.float32, device=dev)
        hz = torch.tensor([220.0, 220.0, 0.0, 440.0, 440.0], dtype=torch.float32, device=dev)
        vm = hz > 0.0

        for _ in range(5):
            k1 = _smooth_rms_gains(tg, sf, init)
            k2 = _smooth_voicing_mix(tg, init)
            at_out, at_last = _causal_autotune_smooth(hz, vm, init * 220.0, 0.5)
            self.assertEqual(k1.shape[0], tg.shape[0] + 1)
            self.assertEqual(k2.shape[0], tg.shape[0] + 1)
            self.assertEqual(at_out.shape[0], hz.shape[0])
            self.assertTrue(torch.all(torch.isfinite(k1)))
            self.assertTrue(torch.all(torch.isfinite(k2)))
            self.assertTrue(torch.all(torch.isfinite(at_out)))
            self.assertTrue(torch.isfinite(at_last))


    def test_voice_changer_manager_restores_bound_formant_profile_on_init(self):
        from types import SimpleNamespace
        from voice_changer.FormantProfileManager import FormantProfileManager
        from voice_changer.VoiceChangerManager import VoiceChangerManager
        from voice_changer.VoiceChangerSettings import VoiceChangerSettings

        mgr = VoiceChangerManager.__new__(VoiceChangerManager)
        mgr.settings = VoiceChangerSettings()

        slot_info = SimpleNamespace(
            modelId="m_test",
            formantInputProfileId="p_in_test",
            formantTargetProfileId="p_tgt_test",
            formantProfileActive=True,
            formantProfileStrength=0.45,
            formantProfilePitchScale=1.05,
            formantProfilePitchOffset=0.5,
            formantProfilePitchMode="speech",
            formantProfileFormantShift=1.0,
        )

        in_profile = {
            "id": "p_in_test",
            "sr": 48000,
            "envelope": [1.0, 1.2, 0.8],
            "f0Log2Mean": math.log2(140.0),
            "f0Log2Std": 0.16,
            "f0P10": 122.0,
            "f0P90": 165.0,
        }
        tgt_profile = {
            "id": "p_tgt_test",
            "sr": 48000,
            "envelope": [0.9, 1.1, 1.3],
            "f0Log2Mean": math.log2(240.0),
            "f0Log2Std": 0.18,
            "f0P10": 205.0,
            "f0P90": 280.0,
        }

        class FakeFPM:
            def __init__(self, mapping):
                self.mapping = mapping

            def get_profile(self, pid):
                return self.mapping.get(pid)

        fake_fpm = FakeFPM({"p_in_test": in_profile, "p_tgt_test": tgt_profile})
        with patch.object(FormantProfileManager, "get_instance", return_value=fake_fpm):
            mgr._restore_bound_formant_profile(slot_info)

        self.assertTrue(mgr.settings.formantProfileActive)
        self.assertEqual(mgr.settings.formantProfileTargetSr, 48000)
        self.assertEqual(mgr.settings.formantProfileInputSr, 48000)
        self.assertAlmostEqual(mgr.settings.formantProfileStrength, 0.45, places=4)
        self.assertAlmostEqual(mgr.settings.formantProfilePitchScale, 1.05, places=4)
        self.assertAlmostEqual(mgr.settings.formantProfilePitchOffset, 0.5, places=4)
        self.assertEqual(mgr.settings.formantProfilePitchMode, "speech")
        self.assertAlmostEqual(mgr.settings.formantProfileFormantShift, 1.0, places=4)
        stats = json.loads(mgr.settings.formantProfilePitchStats)
        self.assertAlmostEqual(stats["src_mean"], math.log2(140.0), places=5)
        self.assertAlmostEqual(stats["tgt_mean"], math.log2(240.0), places=5)
        self.assertAlmostEqual(stats["tgt_p10"], 205.0, places=3)

        # Missing profile on disk must disable calibration and clear stale stats/envelopes
        fake_empty = FakeFPM({})
        with patch.object(FormantProfileManager, "get_instance", return_value=fake_empty):
            mgr._restore_bound_formant_profile(slot_info)
        self.assertFalse(mgr.settings.formantProfileActive)
        self.assertEqual(mgr.settings.formantProfilePitchStats, "{}")
        self.assertEqual(mgr.settings.formantProfileTargetEnvelope, "[]")
        self.assertEqual(mgr.settings.formantProfileInputEnvelope, "[]")
        self.assertEqual(mgr.settings.formantProfileFormantShift, 0.0)

    def test_match_eq_low_boost_guard_and_broadband_smoothing(self):
        sr = 48000
        n_bins = 1025
        freqs = np.linspace(0.0, sr / 2.0, n_bins)
        base_env = np.ones_like(freqs)

        # 1. Strong +12 dB sub-250 Hz target boom must be capped at <= 1.05 dB (default low_boost_max_db=1.0)
        boomy_tgt = np.where(freqs <= 230.0, 4.0, 1.0)
        delta_boom, _, _, _ = compute_residual_match_eq_curve(
            boomy_tgt.tolist(), sr, base_env.tolist(), sr, post_sr=sr, max_db=3.5
        )
        f_grid = np.linspace(0.0, sr / 2.0, delta_boom.shape[0])
        ln_to_db = 20.0 / math.log(10.0)
        low_band = (f_grid >= 80.0) & (f_grid <= 240.0)
        self.assertLessEqual(float(np.max(delta_boom[low_band]) * ln_to_db), 1.05)

        # 2. Low-frequency cut (-12 dB) is still allowed down to -max_db
        thin_tgt = np.where(freqs <= 230.0, 0.25, 1.0)
        delta_cut, _, _, _ = compute_residual_match_eq_curve(
            thin_tgt.tolist(), sr, base_env.tolist(), sr, post_sr=sr, max_db=3.5
        )
        self.assertLess(float(np.min(delta_cut[low_band]) * ln_to_db), -1.5)

        # 3. Narrow vowel-formant ripple is smoothed significantly more cleanly at default 0.75 oct than 0.25 oct
        ripple_tgt = 1.0 + 1.5 * np.exp(-0.5 * ((freqs - 1200.0) / 140.0) ** 2)
        d_narrow, _, _, _ = compute_residual_match_eq_curve(
            ripple_tgt.tolist(), sr, base_env.tolist(), sr, post_sr=sr, smooth_octaves=0.25
        )
        d_broad, _, _, _ = compute_residual_match_eq_curve(
            ripple_tgt.tolist(), sr, base_env.tolist(), sr, post_sr=sr
        )
        self.assertLess(float(np.max(np.abs(d_broad))), float(np.max(np.abs(d_narrow))) * 0.7)

    def test_online_src_f0_adaptation_bounded_and_speech_only(self):
        class DummyPE:
            def __init__(self, hz_val: float):
                self.hz_val = hz_val

            def extract(self, audio, sr, window):
                n = audio.shape[0] // window + 1
                return torch.full((n,), self.hz_val, dtype=torch.float32, device=audio.device)

        pe = DummyPE(140.0)
        pipe = Pipeline(
            embedder=MagicMock(),
            inferencer=MagicMock(),
            pitchExtractor=pe,
            index=None,
            index_reconstruct=None,
            use_f0=True,
            model_sr=40000,
            embChannels=768,
        )
        try:
            src_hz = 140.0
            tgt_hz = 240.0
            base_cfg = {
                "src_mean": math.log2(src_hz),
                "src_std": 0.15,
                "tgt_mean": math.log2(tgt_hz),
                "tgt_std": 0.15,
                "tgt_p10": 210.0,
                "tgt_p90": 270.0,
                "pitch_scale": 1.0,
                "pitch_offset": 0.0,
                "pitch_mode": "speech",
            }
            audio = torch.zeros(16000, dtype=torch.float32)

            # 1. Offline mode (pitch_hop_frames=None) must NOT adapt EMA state
            pe.hz_val = 110.0  # -4.18 st below src_mean
            _, f0_off, _ = pipe.extract_pitch(
                audio, None, None, 0.0, pitch_hop_frames=None, pitch_dist_cfg=base_cfg
            )
            self.assertIsNone(pipe._online_src_log2_ema)
            self.assertEqual(pipe._online_src_voiced_frames, 0)

            # 2. Realtime speech mode adapts toward input pitch, clamped to <= 2.0 st drift
            pe.hz_val = 100.0  # ~ -5.8 st below src_mean (beyond +/-2 st clamp)
            for _ in range(400):
                _, f0_rt, _ = pipe.extract_pitch(
                    audio, None, None, 0.0, pitch_hop_frames=10, pitch_dist_cfg=base_cfg
                )
            self.assertGreaterEqual(pipe._online_src_voiced_frames, 4000)
            static_mapped = float(
                map_f0_distribution(
                    torch.tensor([100.0]),
                    src_log2_mean=base_cfg["src_mean"],
                    src_log2_std=0.15,
                    tgt_log2_mean=base_cfg["tgt_mean"],
                    tgt_log2_std=0.15,
                    tgt_f0_p10=210.0,
                    tgt_f0_p90=270.0,
                ).item()
            )
            rt_val = float(f0_rt[0, -1].item())
            self.assertGreater(rt_val, static_mapped * 1.05)

            pe.hz_val = src_hz
            _, f0_at_src, _ = pipe.extract_pitch(
                audio, None, None, 0.0, pitch_hop_frames=1, pitch_dist_cfg=base_cfg
            )
            max_expected = tgt_hz * (2.0 ** (2.05 / 12.0))
            self.assertLessEqual(float(f0_at_src[0, -1].item()), max_expected)

            # 3. Singing mode must never use online drift compensation
            pipe.reset_online_pitch_state()
            sing_cfg = dict(base_cfg, pitch_mode="singing")
            pe.hz_val = 120.0
            for _ in range(50):
                pipe.extract_pitch(audio, None, None, 0.0, pitch_hop_frames=10, pitch_dist_cfg=sing_cfg)
            self.assertIsNone(pipe._online_src_log2_ema)
            self.assertEqual(pipe._online_src_voiced_frames, 0)
        finally:
            pipe._executor.shutdown(wait=True)

    def test_calibrate_match_eq_auto_formant_shift_selects_best_candidate(self):
        import io
        import threading
        import wave
        from webserver.restapi.MMVC_Rest_VoiceChanger import MMVC_Rest_VoiceChanger

        def _make_formant_wav_bytes(f0_hz: float, peak_hz: float, dur_sec: float = 0.8, sr: int = 16000) -> bytes:
            t = np.arange(int(sr * dur_sec), dtype=np.float32) / float(sr)
            sig = np.zeros_like(t)
            for k in range(1, 25):
                fk = k * f0_hz
                if fk >= sr * 0.45:
                    break
                amp = math.exp(-0.5 * ((fk - peak_hz) / 300.0) ** 2) + 0.1 / k
                sig += amp * np.sin(2.0 * math.pi * fk * t)
            sig *= 0.25 / max(float(np.max(np.abs(sig))), 1e-6)
            pcm = (np.clip(sig, -1.0, 1.0) * 32767.0).astype(np.int16)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())
            return buf.getvalue()

        class DummyUpload:
            def __init__(self, filename: str, data: bytes):
                self.filename = filename
                self._data = data

            async def read(self) -> bytes:
                return self._data

        class FakeVCModel:
            def __init__(self):
                self.pipeline = MagicMock()
                self.pipeline.pitchExtractor = None
                self.device_manager = MagicMock()
                self.device_manager.device = torch.device("cpu")
                self.calls = []

            def convert_offline(self, audio_in, sample_rate, pitch_dist_cfg=None, formant_shift_override=None):
                fs = float(formant_shift_override or 0.0)
                self.calls.append((len(audio_in), fs))
                sr = 16000
                dur = max(0.4, len(audio_in) / float(sample_rate))
                t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)
                peak = 2200.0 if abs(fs - 1.0) < 1e-3 else (900.0 + 400.0 * fs)
                sig = np.zeros_like(t)
                for k in range(1, 25):
                    fk = k * 240.0
                    if fk >= sr * 0.45:
                        break
                    amp = math.exp(-0.5 * ((fk - peak) / 300.0) ** 2) + 0.1 / k
                    sig += amp * np.sin(2.0 * math.pi * fk * t)
                sig *= 0.25 / max(float(np.max(np.abs(sig))), 1e-6)
                return sig.astype(np.float32), sr

        vc_mgr = MagicMock()
        vc_mgr.settings = VoiceChangerSettings()
        vc_mgr.settings.outputSampleRate = 48000
        vc_mgr.settings.activeModelId = "m_auto"
        vc_mgr.device_manager = MagicMock()
        vc_mgr.device_manager.lock = threading.Lock()
        vc_mgr.vc = MagicMock()
        fake_model = FakeVCModel()
        vc_mgr.vc.vcmodel = fake_model

        rest = MMVC_Rest_VoiceChanger(vc_mgr)
        resp = _run_coro(
            rest.post_calibrate_match_eq(
                target_file=DummyUpload("tgt.wav", _make_formant_wav_bytes(240.0, 2200.0)),
                input_file=DummyUpload("in.wav", _make_formant_wav_bytes(130.0, 900.0)),
                run_rvc=True,
                formant_shift=0.0,
                auto_formant_shift=True,
            )
        )
        payload = json.loads(resp.body.decode("utf-8"))
        self.assertTrue(payload["success"], payload)
        self.assertAlmostEqual(payload["calibrated_formant_shift"], 1.0, places=3)
        self.assertEqual(fake_model.calls[-1][1], 1.0)

    def test_calibrate_match_eq_auto_formant_shift_selects_negative_when_model_too_bright(self):
        import io
        import threading
        import wave
        from webserver.restapi.MMVC_Rest_VoiceChanger import MMVC_Rest_VoiceChanger

        def _make_formant_wav_bytes(f0_hz: float, peak_hz: float, dur_sec: float = 0.8, sr: int = 16000) -> bytes:
            t = np.arange(int(sr * dur_sec), dtype=np.float32) / float(sr)
            sig = np.zeros_like(t)
            for k in range(1, 25):
                fk = k * f0_hz
                if fk >= sr * 0.45:
                    break
                amp = math.exp(-0.5 * ((fk - peak_hz) / 300.0) ** 2) + 0.1 / k
                sig += amp * np.sin(2.0 * math.pi * fk * t)
            sig *= 0.25 / max(float(np.max(np.abs(sig))), 1e-6)
            pcm = (np.clip(sig, -1.0, 1.0) * 32767.0).astype(np.int16)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())
            return buf.getvalue()

        class DummyUpload:
            def __init__(self, filename: str, data: bytes):
                self.filename = filename
                self._data = data

            async def read(self) -> bytes:
                return self._data

        class FakeBrightVCModel:
            def __init__(self):
                self.pipeline = MagicMock()
                self.pipeline.pitchExtractor = None
                self.device_manager = MagicMock()
                self.device_manager.device = torch.device("cpu")
                self.calls = []

            def convert_offline(self, audio_in, sample_rate, pitch_dist_cfg=None, formant_shift_override=None):
                fs = float(formant_shift_override or 0.0)
                self.calls.append((len(audio_in), fs))
                sr = 16000
                dur = max(0.4, len(audio_in) / float(sample_rate))
                t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)
                peak = 1200.0 if abs(fs + 1.0) < 1e-3 else (1800.0 + 400.0 * fs)
                sig = np.zeros_like(t)
                for k in range(1, 25):
                    fk = k * 240.0
                    if fk >= sr * 0.45:
                        break
                    amp = math.exp(-0.5 * ((fk - peak) / 300.0) ** 2) + 0.1 / k
                    sig += amp * np.sin(2.0 * math.pi * fk * t)
                sig *= 0.25 / max(float(np.max(np.abs(sig))), 1e-6)
                return sig.astype(np.float32), sr

        vc_mgr = MagicMock()
        vc_mgr.settings = VoiceChangerSettings()
        vc_mgr.settings.outputSampleRate = 48000
        vc_mgr.settings.activeModelId = "m_auto_neg"
        vc_mgr.device_manager = MagicMock()
        vc_mgr.device_manager.lock = threading.Lock()
        vc_mgr.vc = MagicMock()
        fake_model = FakeBrightVCModel()
        vc_mgr.vc.vcmodel = fake_model

        rest = MMVC_Rest_VoiceChanger(vc_mgr)
        resp = _run_coro(
            rest.post_calibrate_match_eq(
                target_file=DummyUpload("tgt.wav", _make_formant_wav_bytes(240.0, 1200.0)),
                input_file=DummyUpload("in.wav", _make_formant_wav_bytes(130.0, 900.0)),
                run_rvc=True,
                formant_shift=0.0,
                auto_formant_shift=True,
            )
        )
        payload = json.loads(resp.body.decode("utf-8"))
        self.assertTrue(payload["success"], payload)
        self.assertAlmostEqual(payload["calibrated_formant_shift"], -1.0, places=3)
        self.assertEqual(fake_model.calls[-1][1], -1.0)

    def test_calibrate_match_eq_auto_formant_shift_fine_search_and_progress(self):
        import io
        import threading
        import wave
        from webserver.restapi.MMVC_Rest_VoiceChanger import MMVC_Rest_VoiceChanger

        def _make_formant_wav_bytes(f0_hz: float, peak_hz: float, dur_sec: float = 0.8, sr: int = 16000) -> bytes:
            t = np.arange(int(sr * dur_sec), dtype=np.float32) / float(sr)
            sig = np.zeros_like(t)
            for k in range(1, 25):
                fk = k * f0_hz
                if fk >= sr * 0.45:
                    break
                amp = math.exp(-0.5 * ((fk - peak_hz) / 300.0) ** 2) + 0.1 / k
                sig += amp * np.sin(2.0 * math.pi * fk * t)
            sig *= 0.25 / max(float(np.max(np.abs(sig))), 1e-6)
            pcm = (np.clip(sig, -1.0, 1.0) * 32767.0).astype(np.int16)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())
            return buf.getvalue()

        class DummyUpload:
            def __init__(self, filename: str, data: bytes):
                self.filename = filename
                self._data = data

            async def read(self) -> bytes:
                return self._data

        class FakeFineVCModel:
            def __init__(self):
                self.pipeline = MagicMock()
                self.pipeline.pitchExtractor = None
                self.device_manager = MagicMock()
                self.device_manager.device = torch.device("cpu")
                self.calls = []

            def convert_offline(self, audio_in, sample_rate, pitch_dist_cfg=None, formant_shift_override=None):
                fs = float(formant_shift_override or 0.0)
                self.calls.append((len(audio_in), fs))
                sr = 16000
                dur = max(0.4, len(audio_in) / float(sample_rate))
                t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)
                peak = 1200.0 + 600.0 * (fs + 0.75)
                sig = np.zeros_like(t)
                for k in range(1, 25):
                    fk = k * 240.0
                    if fk >= sr * 0.45:
                        break
                    amp = math.exp(-0.5 * ((fk - peak) / 300.0) ** 2) + 0.1 / k
                    sig += amp * np.sin(2.0 * math.pi * fk * t)
                sig *= 0.25 / max(float(np.max(np.abs(sig))), 1e-6)
                return sig.astype(np.float32), sr

        vc_mgr = MagicMock()
        vc_mgr.settings = VoiceChangerSettings()
        vc_mgr.settings.outputSampleRate = 48000
        vc_mgr.settings.activeModelId = "m_auto_fine"
        vc_mgr.device_manager = MagicMock()
        vc_mgr.device_manager.lock = threading.Lock()
        vc_mgr.vc = MagicMock()
        fake_model = FakeFineVCModel()
        vc_mgr.vc.vcmodel = fake_model

        rest = MMVC_Rest_VoiceChanger(vc_mgr)
        resp = _run_coro(
            rest.post_calibrate_match_eq(
                target_file=DummyUpload("tgt.wav", _make_formant_wav_bytes(240.0, 1200.0)),
                input_file=DummyUpload("in.wav", _make_formant_wav_bytes(130.0, 900.0)),
                run_rvc=True,
                formant_shift=0.0,
                auto_formant_shift=True,
                job_id="job-fine-test",
            )
        )
        payload = json.loads(resp.body.decode("utf-8"))
        self.assertTrue(payload["success"], payload)
        self.assertAlmostEqual(payload["calibrated_formant_shift"], -0.75, places=3)
        self.assertEqual(fake_model.calls[-1][1], -0.75)
        prog = json.loads(rest.get_calibrate_match_eq_progress("job-fine-test").body.decode("utf-8"))
        self.assertEqual(prog["stage"], "done")
        self.assertEqual(prog["progress"], 100)

    def test_calibrate_match_eq_auto_formant_shift_wide_range_and_005_step(self):
        import io
        import threading
        import wave
        from webserver.restapi.MMVC_Rest_VoiceChanger import MMVC_Rest_VoiceChanger

        def _make_formant_wav_bytes(f0_hz: float, peak_hz: float, dur_sec: float = 0.8, sr: int = 16000) -> bytes:
            t = np.arange(int(sr * dur_sec), dtype=np.float32) / float(sr)
            sig = np.zeros_like(t)
            for k in range(1, 25):
                fk = k * f0_hz
                if fk >= sr * 0.45:
                    break
                amp = math.exp(-0.5 * ((fk - peak_hz) / 300.0) ** 2) + 0.1 / k
                sig += amp * np.sin(2.0 * math.pi * fk * t)
            sig *= 0.25 / max(float(np.max(np.abs(sig))), 1e-6)
            pcm = (np.clip(sig, -1.0, 1.0) * 32767.0).astype(np.int16)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())
            return buf.getvalue()

        class DummyUpload:
            def __init__(self, filename: str, data: bytes):
                self.filename = filename
                self._data = data

            async def read(self) -> bytes:
                return self._data

        class FakeWideFineVCModel:
            def __init__(self):
                self.pipeline = MagicMock()
                self.pipeline.pitchExtractor = None
                self.device_manager = MagicMock()
                self.device_manager.device = torch.device("cpu")
                self.calls = []

            def convert_offline(self, audio_in, sample_rate, pitch_dist_cfg=None, formant_shift_override=None):
                fs = float(formant_shift_override or 0.0)
                self.calls.append((len(audio_in), fs))
                sr = 16000
                dur = max(0.4, len(audio_in) / float(sample_rate))
                t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)
                peak = 1200.0 + 400.0 * (fs + 2.15)
                sig = np.zeros_like(t)
                for k in range(1, 25):
                    fk = k * 240.0
                    if fk >= sr * 0.45:
                        break
                    amp = math.exp(-0.5 * ((fk - peak) / 300.0) ** 2) + 0.1 / k
                    sig += amp * np.sin(2.0 * math.pi * fk * t)
                sig *= 0.25 / max(float(np.max(np.abs(sig))), 1e-6)
                return sig.astype(np.float32), sr

        vc_mgr = MagicMock()
        vc_mgr.settings = VoiceChangerSettings()
        vc_mgr.settings.outputSampleRate = 48000
        vc_mgr.settings.activeModelId = "m_auto_wide_005"
        vc_mgr.device_manager = MagicMock()
        vc_mgr.device_manager.lock = threading.Lock()
        vc_mgr.vc = MagicMock()
        fake_model = FakeWideFineVCModel()
        vc_mgr.vc.vcmodel = fake_model

        rest = MMVC_Rest_VoiceChanger(vc_mgr)
        resp = _run_coro(
            rest.post_calibrate_match_eq(
                target_file=DummyUpload("tgt.wav", _make_formant_wav_bytes(240.0, 1200.0)),
                input_file=DummyUpload("in.wav", _make_formant_wav_bytes(130.0, 900.0)),
                run_rvc=True,
                formant_shift=0.0,
                auto_formant_shift=True,
                job_id="job-wide-005",
            )
        )
        payload = json.loads(resp.body.decode("utf-8"))
        self.assertTrue(payload["success"], payload)
        self.assertAlmostEqual(payload["calibrated_formant_shift"], -2.15, places=3)
        self.assertEqual(fake_model.calls[-1][1], -2.15)

    def test_edge_preserving_temporal_smoothing_blocks_consonant_vowel_bleed(self):
        # Sharp orthogonal jump between frames 0..3 (consonant) and 4..7 (vowel)
        guide = torch.zeros((8, 4), dtype=torch.float32)
        guide[:4, 0] = 1.0
        guide[4:, 1] = 1.0
        seq = torch.tensor(
            [[0.0], [0.0], [0.0], [0.0], [10.0], [12.0], [10.0], [12.0]],
            dtype=torch.float32,
        )
        out = Pipeline._smooth_index_temporal(seq, smooth=1.0, guide_seq=guide)
        # Boundary frames 3 and 4 have orthogonal guides -> zero cross-boundary bleed
        self.assertAlmostEqual(float(out[3, 0].item()), 0.0, places=5)
        self.assertAlmostEqual(float(out[4, 0].item()), 10.5, places=5)  # 0.75*10 + 0.25*12 (only right neighbor)
        # Interior steady vowel frames 5, 6 have identical guides -> full 3-tap smoothing to 11.0
        self.assertAlmostEqual(float(out[5, 0].item()), 11.0, places=5)
        self.assertAlmostEqual(float(out[6, 0].item()), 11.0, places=5)

    def test_extract_pitch_bridged_frame_keeps_low_voicing_conf(self):
        class FakePitchExtractor:
            type = "hpa_rmvpe"

            def extract_with_confidence(self, audio, sr, window):
                f0 = torch.tensor([220.0, 220.0, 0.0, 220.0, 220.0], dtype=torch.float32)
                conf = torch.tensor([0.90, 0.85, 0.05, 0.85, 0.90], dtype=torch.float32)
                return f0, conf

        pipe = Pipeline.__new__(Pipeline)
        pipe.pitchExtractor = FakePitchExtractor()
        pipe._online_src_log2_ema = None
        pipe._online_src_voiced_frames = 0
        pipe._online_src_cfg_key = None
        pipe.audio_effects_manager = None
        pipe.last_f0_smoothed = None

        _, pitchf, voicing_conf = pipe.extract_pitch(
            audio=torch.zeros(800, dtype=torch.float32),
            pitch=None,
            pitchf=None,
            f0_up_key=0.0,
        )
        self.assertGreater(float(pitchf[0, 2].item()), 0.0)
        self.assertLessEqual(float(voicing_conf[0, 2].item()), 0.20)
        self.assertGreaterEqual(float(voicing_conf[0, 1].item()), 0.35)
        self.assertGreaterEqual(float(voicing_conf[0, 3].item()), 0.35)

    def test_onnx_loader_fp16_protects_norm_and_softmax_and_invalidates_old_cache(self):
        import os
        import tempfile
        import onnx
        from onnx import TensorProto, helper
        from voice_changer.common.OnnxLoader import _FP16_OP_BLOCK_LIST, convert_fp16, load_cached_fp16_model
        self.assertIn("GRU", _FP16_OP_BLOCK_LIST)

        x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8])
        y_info = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8])
        scale = helper.make_tensor("scale", TensorProto.FLOAT, [8], [1.0] * 8)
        bias = helper.make_tensor("bias", TensorProto.FLOAT, [8], [0.0] * 8)
        w = helper.make_tensor("w", TensorProto.FLOAT, [8, 8], [0.1] * 64)

        n_mm = helper.make_node("MatMul", ["x", "w"], ["h1"])
        n_ln = helper.make_node("LayerNormalization", ["h1", "scale", "bias"], ["h2"], axis=-1)
        n_sm = helper.make_node("Softmax", ["h2"], ["y"], axis=-1)
        graph = helper.make_graph([n_mm, n_ln, n_sm], "norm_sm_test", [x_info], [y_info], initializer=[scale, bias, w])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

        model_fp16 = convert_fp16(model)
        self.assertEqual(model_fp16.graph.input[0].type.tensor_type.elem_type, TensorProto.FLOAT16)
        self.assertEqual(model_fp16.graph.output[0].type.tensor_type.elem_type, TensorProto.FLOAT16)
        cast_targets = [
            node.attribute[0].i
            for node in model_fp16.graph.node
            if node.op_type == "Cast" and node.attribute
        ]
        self.assertIn(TensorProto.FLOAT, cast_targets)

        with tempfile.TemporaryDirectory() as tmpdir:
            src_path = os.path.join(tmpdir, "dummy.onnx")
            fp16_path = os.path.join(tmpdir, "dummy.fp16.onnx")
            hash_path = f"{src_path}.xxh128.txt"
            onnx.save(model, src_path)
            with open(fp16_path, "wb") as f:
                f.write(b"stale")
            with open(hash_path, "w", encoding="utf-8") as f:
                f.write("legacy_hash_without_fp16_v2_prefix")

            reloaded = load_cached_fp16_model(src_path)
            self.assertEqual(reloaded.graph.input[0].type.tensor_type.elem_type, TensorProto.FLOAT16)
            with open(hash_path, "r", encoding="utf-8") as f:
                new_hash = f.read()
            self.assertTrue(new_hash.startswith("fp16_v3:"))

    def test_sola_low_coherence_uses_short_crossfade_without_40ms_smear(self):
        from types import SimpleNamespace
        sr = 48000
        settings = VoiceChangerSettings()
        settings.inputSampleRate = sr
        settings.outputSampleRate = sr
        settings.crossFadeOverlapSize = 0.04
        settings.serverReadChunkSize = 24  # 3072 samples = 64 ms > 40 ms crossfade
        settings.agcEnabled = False

        vc = VoiceChangerV2(settings)
        vc.device_manager = SimpleNamespace(device=torch.device("cpu"))
        vc.crossfade_frame = int(0.04 * sr)
        vc.sola_search_frame = int(round(0.016 * sr))
        vc._generate_strength()
        self.assertEqual(vc.short_crossfade_frame, int(round(0.015 * sr)))

        cf = vc.crossfade_frame
        sf = vc.short_crossfade_frame
        block = vc.block_frame

        # Previous SOLA tail is a clean 300 Hz vowel; next chunk is uncorrelated transient noise
        t_cf = torch.arange(cf, dtype=torch.float32) / float(sr)
        vc.sola_buffer = 0.20 * torch.sin(2.0 * math.pi * 300.0 * t_cf)
        vc._was_voiced = True

        torch.manual_seed(123)
        raw_out = 0.15 * torch.randn(block + cf + vc.sola_search_frame, dtype=torch.float32)

        class DummyVCModel:
            voiceChangerType = "RVC"

            def inference(self, audio_in):
                return raw_out.clone(), 0.2

        vc.vcmodel = DummyVCModel()
        mixed_np, _ = vc.process_audio(np.zeros(block, dtype=np.float32))

        # After short_crossfade_frame (10 ms), samples up to 40 ms must match raw_out[offset + sf : offset + cf]
        # with zero 40 ms vowel smear from sola_buffer.
        tail_seg = torch.from_numpy(mixed_np[sf:cf])
        matches_some_offset = any(
            torch.allclose(tail_seg, raw_out[off + sf : off + cf], atol=1e-5)
            for off in range(vc.sola_search_frame + 1)
        )
        self.assertTrue(matches_some_offset, "Low-coherence SOLA smeared beyond short_crossfade_frame")

    def test_rms_envelope_fast_attack_preserves_mid_speech_plosive_onset(self):
        from voice_changer.common.AudioDSP import _smooth_rms_gains

        # Mid-speech onset from 0.35 (above old 0.25 gate) jumping to 1.0 should use fast attack (0.72)
        tg_up = torch.tensor([1.0, 1.0], dtype=torch.float32)
        sf_speech = torch.tensor([1.0, 1.0], dtype=torch.float32)
        knots_up = _smooth_rms_gains(tg_up, sf_speech, torch.tensor(0.35, dtype=torch.float32))
        self.assertGreaterEqual(float(knots_up[1].item()), 0.80)

        # Falling non-silent gain should release smoothly (~0.28)
        tg_dn = torch.tensor([0.2, 0.2], dtype=torch.float32)
        knots_dn = _smooth_rms_gains(tg_dn, sf_speech, torch.tensor(1.0, dtype=torch.float32))
        self.assertAlmostEqual(float(knots_dn[1].item()), 1.0 + 0.28 * (0.2 - 1.0), places=5)

    def test_stabilize_f0_speech_preserves_sharp_tone_inflection_while_removing_spike(self):
        # Rapid 1.5 st tone inflection in speech mode must NOT be flattened by unconditional median
        f0_turn = torch.tensor([220.0, 220.0, 200.0, 220.0, 220.0], dtype=torch.float32)
        out_turn = Pipeline._stabilize_f0(f0_turn, pitch_mode="speech")
        self.assertTrue(torch.allclose(out_turn, f0_turn, atol=1e-5))

        # Single-frame octave spike (+12 st > 2.5 st) is still stripped
        f0_spike = torch.tensor([220.0, 220.0, 440.0, 220.0, 220.0], dtype=torch.float32)
        out_spike = Pipeline._stabilize_f0(f0_spike, pitch_mode="speech")
        self.assertTrue(torch.allclose(out_spike, torch.full((5,), 220.0), atol=1e-5))

    def test_synthesizer_infer_dec_lead_left_context_and_noise_scale_default(self):
        import inspect
        from voice_changer.RVC.inferencer.rvc_models.infer_pack.models import (
            SynthesizerTrnMs256NSFsid,
            SynthesizerTrnMs256NSFsid_nono,
            SynthesizerTrnMs768NSFsid,
        )

        self.assertAlmostEqual(
            inspect.signature(SynthesizerTrnMs256NSFsid.infer).parameters["noise_scale"].default,
            0.45,
            places=5,
        )
        self.assertAlmostEqual(
            inspect.signature(SynthesizerTrnMs256NSFsid_nono.infer).parameters["noise_scale"].default,
            0.45,
            places=5,
        )

        model = SynthesizerTrnMs768NSFsid(
            spec_channels=513,
            segment_size=32,
            inter_channels=192,
            hidden_channels=192,
            filter_channels=768,
            n_heads=2,
            n_layers=2,
            kernel_size=3,
            p_dropout=0.0,
            resblock="1",
            resblock_kernel_sizes=[3, 7],
            resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5]],
            upsample_rates=[10, 8, 2, 2],
            upsample_initial_channel=128,
            upsample_kernel_sizes=[16, 16, 4, 4],
            spk_embed_dim=10,
            gin_channels=256,
            sr=32000,
            is_half=False,
        )
        model.eval()
        model.remove_weight_norm()
        scripted = torch.jit.script(model)

        # Total 14 frames: skip_head=6 -> dec_lead=2, return_length=6, dec_tail=2 -> dec_len=10
        feats = torch.zeros(1, 14, 768)
        p_len = torch.tensor([14], dtype=torch.int64)
        pitch = torch.full((1, 14), 100, dtype=torch.int64)
        pitchf = torch.full((1, 14), 220.0, dtype=torch.float32)
        sid = torch.tensor([0], dtype=torch.int64)
        o, _, stats = scripted.infer(
            feats, p_len, pitch, pitchf, sid, skip_head=6, return_length=6, formant_length=6, noise_scale=0.0
        )
        self.assertEqual(o.shape[-1], 6 * 320)
        self.assertEqual(stats[0].shape[-1], 2 + 6 + 2)

    def test_gpu_index_search_cosine_norm_invariance(self):
        pipe = Pipeline.__new__(Pipeline)
        pipe.device = torch.device("cpu")
        pipe.use_gpu_index = False
        pipe.use_torch_gpu_index = True
        # v_same_dir=[2.0, 0, 0] has larger norm -> larger L2 distance to quiet query q=[0.25, 0, 0]
        # than v_wrong_dir=[0.2, 0.3, 0], but exact cosine similarity 1.0.
        bank = torch.tensor([[2.0, 0.0, 0.0], [0.2, 0.3, 0.0]], dtype=torch.float32)
        pipe.index_reconstruct = bank
        norms = torch.sum(bank ** 2, dim=1)
        pipe._gpu_index_norms = norms
        pipe._gpu_index_norms_match = norms.unsqueeze(0).contiguous()
        pipe._gpu_index_unit = bank / torch.sqrt(norms).unsqueeze(1)

        q = torch.tensor([[0.25, 0.0, 0.0]], dtype=torch.float32)
        out, gate = pipe._search_index_with_gate(q, top_k=1)
        # Direction matches bank[0] ([+x, 0, 0]), while norm is softly clamped to <= 1.15 * ||q||
        self.assertGreater(float(out[0, 0].item()), 0.0)
        self.assertLess(float(abs(out[0, 1].item())), 1e-5)
        self.assertLess(float(abs(out[0, 2].item())), 1e-5)
        out_norm = float(torch.linalg.vector_norm(out[0]).item())
        self.assertGreaterEqual(out_norm, 0.85 * 0.25 - 1e-5)
        self.assertLessEqual(out_norm, 1.15 * 0.25 + 1e-5)

        # Moderate 2x loudness shift keeps high gate (> 0.9) and clamps norm to 1.15 * ||q2||
        q2 = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
        out2, gate2 = pipe._search_index_with_gate(q2, top_k=1)
        self.assertGreater(float(gate2.item()), 0.9)
        self.assertAlmostEqual(float(torch.linalg.vector_norm(out2[0]).item()), 1.15, places=4)

    def test_default_protect_is_tightened_for_voiceless_consonants(self):
        self.assertAlmostEqual(VoiceChangerSettings().protect, 0.20, places=4)

    def test_adaptive_noise_gate_detects_chinese_high_freq_sibilant(self):
        gate = AdaptiveNoiseGate()
        self.assertAlmostEqual(gate.bandpass_high_hz, 7500.0, places=1)

        sr = 48000
        t = np.arange(1920, dtype=np.float32) / float(sr)  # 40 ms
        # 5.5 kHz sibilant burst at ~-26 dBFS (well above -45 dB threshold, completely above old 3.8 kHz cutoff)
        sibilant = (0.07 * np.sin(2.0 * np.pi * 5500.0 * t)).astype(np.float32)
        gate_active, _ = gate.evaluate(sibilant, sample_rate=sr, silent_threshold_db=-45.0)
        self.assertTrue(gate_active)

    def test_rms_envelope_hf_sibilant_compensation_boosts_dulled_fricative_not_vowels(self):
        from voice_changer.common.AudioDSP import apply_speech_rms_envelope

        t_16k = torch.arange(1600, dtype=torch.float32) / 16000.0  # 100 ms
        t_48k = torch.arange(4800, dtype=torch.float32) / 48000.0
        in_sib = 0.20 * torch.sin(2.0 * math.pi * 5500.0 * t_16k)
        out_dulled = 0.02 * torch.sin(2.0 * math.pi * 5500.0 * t_48k)

        # Case A: Unvoiced 5.5 kHz sibilant (voicing_conf=0.0) -> dry HF micro-mix restores crisp HF energy
        res_sib, _ = apply_speech_rms_envelope(
            in_sib,
            out_dulled,
            48000,
            rms_mix_rate=0.0,
            prev_gain=torch.tensor(1.0),
            voicing_conf=torch.zeros(10, dtype=torch.float32),
        )
        rms_before = float(torch.sqrt(torch.mean(out_dulled ** 2)))
        rms_after = float(torch.sqrt(torch.mean(res_sib ** 2)))
        self.assertGreater(rms_after / max(rms_before, 1e-8), 1.15)

        # Case B: High voicing_conf (0.9, voiced frame) -> unvoiced_gate=0.0, zero dry HF mix-back
        res_voiced_hf, _ = apply_speech_rms_envelope(
            in_sib,
            out_dulled,
            48000,
            rms_mix_rate=0.0,
            prev_gain=torch.tensor(1.0),
            voicing_conf=torch.full((10,), 0.9, dtype=torch.float32),
        )
        self.assertTrue(torch.allclose(res_voiced_hf, out_dulled, atol=1e-5))

        # Case C: 250 Hz vowel (even with voicing_conf=None) -> fricative_gate=0.0, zero dry HF mix-back
        in_vowel = 0.20 * torch.sin(2.0 * math.pi * 250.0 * t_16k)
        out_vowel = 0.20 * torch.sin(2.0 * math.pi * 250.0 * t_48k)
        res_vowel, _ = apply_speech_rms_envelope(
            in_vowel, out_vowel, 48000, rms_mix_rate=0.0, prev_gain=torch.tensor(1.0)
        )
        self.assertTrue(torch.allclose(res_vowel, out_vowel, atol=1e-4))

        # Case D: Silence input -> no hiss boost (tail suppressed)
        res_sil, _ = apply_speech_rms_envelope(
            torch.zeros_like(in_sib), out_dulled, 48000, rms_mix_rate=0.0, prev_gain=torch.tensor(1.0)
        )
        self.assertLess(float(torch.sqrt(torch.mean(res_sil[-960:] ** 2))), 0.015)

    def test_pipeline_fricative_index_scale_protects_sibilant_keeps_vowel(self):
        # 20 frames @ 10ms (160 samples/frame): first 10 frames 250 Hz vowel, next 10 frames 5.5 kHz sibilant
        t_seg = torch.arange(1600, dtype=torch.float32) / 16000.0
        vowel_16k = 0.20 * torch.sin(2.0 * math.pi * 250.0 * t_seg)
        sib_16k = 0.20 * torch.sin(2.0 * math.pi * 5500.0 * t_seg)
        audio_16k = torch.cat([vowel_16k, sib_16k], dim=0)

        scale = Pipeline._compute_fricative_index_scale(audio_16k, up_start=0, audio_feats_len=20)
        self.assertIsNotNone(scale)
        self.assertEqual(tuple(scale.shape), (1, 20, 1))
        self.assertTrue(torch.allclose(scale[0, :10, 0], torch.ones(10), atol=1e-4))
        self.assertTrue(torch.all(scale[0, 10:, 0] <= 0.25))

    def test_sinegen_linear_f0_and_cross_chunk_phase_continuity(self):
        from voice_changer.RVC.inferencer.rvc_models.infer_pack.models import (
            SineGen,
            SynthesizerTrnMs768NSFsid,
        )

        sg = SineGen(samp_rate=32000, harmonic_num=0, sine_amp=0.1, noise_std=0.0, voiced_threshold=0)
        f0_const = torch.full((1, 8), 220.0, dtype=torch.float32)
        s1, _, _ = sg(f0_const, upp=320)
        init_p = torch.tensor([(220.0 * 4 * 0.01) % 1.0], dtype=torch.float32)
        s2, _, _ = sg(f0_const[:, 4:], upp=320, init_phase=init_p)
        self.assertTrue(torch.allclose(s2[:, :320, 0], s1[:, 4 * 320 : 5 * 320, 0], atol=1e-4))

        # V/UV boundary chirp-free: [0, 0, 220, 220] voiced segment matches pure 220 Hz segment cleanly
        f0_vuv = torch.tensor([[0.0, 0.0, 220.0, 220.0]], dtype=torch.float32)
        s_vuv, _, _ = sg(f0_vuv, upp=320)
        s_pure, _, _ = sg(torch.full((1, 2), 220.0, dtype=torch.float32), upp=320)
        self.assertTrue(torch.allclose(s_vuv[:, 2 * 320 :, 0], s_pure[:, :, 0], atol=1e-5))

        # TorchScript compile & infer with init_phase
        model = SynthesizerTrnMs768NSFsid(
            spec_channels=513,
            segment_size=32,
            inter_channels=192,
            hidden_channels=192,
            filter_channels=768,
            n_heads=2,
            n_layers=2,
            kernel_size=3,
            p_dropout=0.0,
            resblock="1",
            resblock_kernel_sizes=[3, 7],
            resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5]],
            upsample_rates=[10, 8, 2, 2],
            upsample_initial_channel=128,
            upsample_kernel_sizes=[16, 16, 4, 4],
            spk_embed_dim=10,
            gin_channels=256,
            sr=32000,
            is_half=False,
        )
        model.eval()
        model.remove_weight_norm()
        scripted = torch.jit.script(model)
        feats = torch.zeros(1, 14, 768)
        p_len = torch.tensor([14], dtype=torch.int64)
        pitch = torch.full((1, 14), 100, dtype=torch.int64)
        pitchf = torch.full((1, 14), 220.0, dtype=torch.float32)
        sid = torch.tensor([0], dtype=torch.int64)
        o, _, _ = scripted.infer(
            feats,
            p_len,
            pitch,
            pitchf,
            sid,
            skip_head=6,
            return_length=6,
            formant_length=6,
            noise_scale=0.0,
            init_phase=torch.tensor([0.25], dtype=torch.float32),
        )
        self.assertEqual(o.shape[-1], 6 * 320)

    def test_extract_pitch_left_guard_band_preserves_history(self):
        class CorruptedLeftExtractor:
            type = "hpa_rmvpe"

            def extract_with_confidence(self, audio, sr, window):
                f0 = torch.tensor([999.0] * 6 + [220.0] * 4, dtype=torch.float32)
                conf = torch.full((10,), 0.90, dtype=torch.float32)
                return f0, conf

        pipe = Pipeline.__new__(Pipeline)
        pipe.pitchExtractor = CorruptedLeftExtractor()
        pipe._online_src_log2_ema = None
        pipe._online_src_voiced_frames = 0
        pipe._online_src_cfg_key = None
        pipe.audio_effects_manager = None
        pipe.last_f0_smoothed = None

        pitch_buf = torch.full((10,), 100, dtype=torch.int64)
        pitchf_buf = torch.full((10,), 150.0, dtype=torch.float32)
        vc_buf = torch.full((10,), 0.8, dtype=torch.float32)

        _, out_f0, _ = pipe.extract_pitch(
            audio=torch.zeros(1600, dtype=torch.float32),
            pitch=pitch_buf,
            pitchf=pitchf_buf,
            f0_up_key=0.0,
            pitch_hop_frames=2,
            voicing_conf=vc_buf,
            left_trim_frames=6,
        )
        self.assertTrue(torch.allclose(out_f0[0, :6], torch.full((6,), 150.0), atol=1e-4))
        self.assertTrue(torch.allclose(out_f0[0, 6:], torch.full((4,), 220.0), atol=1e-4))

    def test_sola_continuity_prior_prevents_cycle_slip(self):
        from types import SimpleNamespace

        sr = 48000
        settings = VoiceChangerSettings()
        settings.inputSampleRate = sr
        settings.outputSampleRate = sr
        settings.crossFadeOverlapSize = 0.04
        settings.serverReadChunkSize = 24
        settings.agcEnabled = False

        vc = VoiceChangerV2(settings)
        vc.device_manager = SimpleNamespace(device=torch.device("cpu"))
        vc.crossfade_frame = int(0.04 * sr)
        vc.sola_search_frame = int(round(0.016 * sr))  # 768 samples = 4 periods of 250 Hz (192 samples/period)
        vc._generate_strength()

        cf = vc.crossfade_frame
        block = vc.block_frame
        f_hz = 250.0  # Exact integer period 192 samples @ 48 kHz -> equal peaks at 0, 192, 384, 576, 768
        t_cf = torch.arange(cf, dtype=torch.float32) / float(sr)
        t_out = torch.arange(block + cf + vc.sola_search_frame, dtype=torch.float32) / float(sr)

        vc.sola_buffer = 0.20 * torch.sin(2.0 * math.pi * f_hz * (t_cf + 384.0 / float(sr)))
        vc._was_voiced = True
        vc._last_sola_offset = 384
        raw_out = 0.20 * torch.sin(2.0 * math.pi * f_hz * t_out)

        class DummyVCModel:
            voiceChangerType = "RVC"

            def inference(self, audio_in):
                return raw_out.clone(), 0.2

        vc.vcmodel = DummyVCModel()
        vc.process_audio(np.zeros(block, dtype=np.float32))
        self.assertEqual(vc._last_sola_offset, 384)

    def test_nsf_phase_on_device_tensor_no_item_sync_and_offline_preserve(self):
        from types import SimpleNamespace
        from voice_changer.RVC.pipeline.Pipeline import Pipeline

        pipe = Pipeline.__new__(Pipeline)
        pipe.device = torch.device("cpu")
        pipe.dtype = torch.float32
        pipe.use_f0 = True
        pipe.use_index = False
        pipe.model_sr = 32000
        pipe.model_window = 320
        pipe._executor = None
        pipe._pitch_stream = None
        pipe._embedder_stream = None
        pipe._infer_stream = None
        pipe._cached_plen_val = None
        pipe._cached_plen_tensor = None
        pipe._cached_sid_val = None
        pipe._cached_sid_tensor = None
        pipe._formant_resamplers = {}
        pipe._online_src_log2_ema = None
        pipe._online_src_voiced_frames = 0
        pipe._online_src_cfg_key = None
        pipe.audio_effects_manager = None
        pipe.last_f0_smoothed = None
        pipe._nsf_phase = torch.zeros(1, device=pipe.device, dtype=torch.float32)

        embedder = MagicMock()
        embedder.extract_features.side_effect = lambda audio_emb, *a, **kw: torch.zeros(1, 5, 768, dtype=torch.float32)
        pitch_extractor = MagicMock()
        pitch_extractor.extract_with_confidence.side_effect = lambda audio, *a, **kw: (
            torch.full((10,), 220.0, dtype=torch.float32),
            torch.full((10,), 0.9, dtype=torch.float32),
        )
        captured_phases = []

        class StubInferencer:
            supports_init_phase = True

            def infer(self, feats, p_len, pitch, pitchf, sid, skip_head, return_length, formant_length, init_phase=None):
                captured_phases.append(init_phase.clone())
                return torch.zeros(return_length * 320, dtype=torch.float32)

        pipe.embedder = embedder
        pipe.pitchExtractor = pitch_extractor
        pipe.inferencer = StubInferencer()

        with patch.object(Pipeline, "_get_cached_plen", side_effect=lambda n: torch.tensor([n], dtype=torch.int64)), patch.object(
            Pipeline, "_get_cached_sid", side_effect=lambda s: torch.tensor([s], dtype=torch.int64)
        ):
            pipe._executor = __import__("concurrent.futures").futures.ThreadPoolExecutor(max_workers=1)
            try:
                audio = torch.zeros(10 * 160, dtype=torch.float32)
                pitch = torch.zeros(11, dtype=torch.int64)
                pitchf = torch.zeros(11, dtype=torch.float32)
                vc_buf = torch.zeros(11, dtype=torch.float32)
                pipe.exec(
                    0, audio, pitch, pitchf, 0.0, 0.0, 10, 0, 12, False, 6, 4, 0.3,
                    pitch_hop_frames=2, hop_frames_exact=2.0, voicing_conf=vc_buf,
                )
                self.assertIsInstance(pipe._nsf_phase, torch.Tensor)
                # 220 Hz * 2 frames * 0.01s = 4.4 -> 0.4 mod 1
                self.assertAlmostEqual(float(pipe._nsf_phase.item()), 0.4, places=5)
                self.assertAlmostEqual(float(captured_phases[0].item()), 0.0, places=5)

                pipe.exec(
                    0, audio, pitch, pitchf, 0.0, 0.0, 10, 0, 12, False, 6, 4, 0.3,
                    pitch_hop_frames=2, hop_frames_exact=2.0, voicing_conf=vc_buf,
                )
                self.assertAlmostEqual(float(captured_phases[1].item()), 0.4, places=5)
                self.assertAlmostEqual(float(pipe._nsf_phase.item()), 0.8, places=5)
            finally:
                pipe._executor.shutdown(wait=True)

        # Verify convert_offline preserves live _nsf_phase tensor
        settings = VoiceChangerSettings()
        slot = RVCModelSlot(samplingRate=32000, f0=True)
        rvc = RVCr2(slot, settings)
        rvc.pipeline = pipe
        rvc.convert_feature_size_16k = 10
        rvc.skip_head = 6
        rvc.return_length = 4
        rvc.silence_front = 0
        rvc.output_sample_rate = 32000
        live_phase_val = float(pipe._nsf_phase.item())
        pipe.exec = MagicMock(return_value=torch.zeros(4 * 320, dtype=torch.float32))
        rvc.convert_offline(np.zeros(1600, dtype=np.float32), 16000)
        self.assertIsInstance(pipe._nsf_phase, torch.Tensor)
        self.assertAlmostEqual(float(pipe._nsf_phase.item()), live_phase_val, places=5)

        pipe.reset_phase_state()
        self.assertIsInstance(pipe._nsf_phase, torch.Tensor)
        self.assertAlmostEqual(float(pipe._nsf_phase.item()), 0.0, places=6)

    def test_index_ratio_skips_warmup_and_warmup_defers_rms_for_post_sola(self):
        settings = VoiceChangerSettings()
        settings.inputSampleRate = 48000
        settings.outputSampleRate = 48000
        settings.serverReadChunkSize = 24
        settings.extraConvertSize = 0.1
        settings.crossFadeOverlapSize = 0.04

        slot = RVCModelSlot(samplingRate=48000, f0=True)
        rvc = RVCr2(slot, settings)
        stub_pipeline = self._make_stub_pipeline(48000)

        vc = VoiceChangerV2(settings)
        with patch("voice_changer.RVC.RVCr2.createPipeline", return_value=stub_pipeline):
            vc.initialize(rvc)

        # indexRatio change must NOT trigger lock-holding warmup
        with patch.object(vc, "warmup") as mock_warmup:
            settings.indexRatio = 0.72
            vc.update_settings("indexRatio", 0.72, 0.3)
            mock_warmup.assert_not_called()

        # RVCr2.warmup with on_audio_out passes defer_rms_envelope=True so _last_rms_ref_16k is available
        observed_refs = []
        orig_apply = rvc.apply_post_sola_rms

        def _spy_apply(mixed, sola_offset, out_block_size, pre_sola_len, voicing_conf=None):
            observed_refs.append(rvc._last_rms_ref_16k is not None)
            return orig_apply(mixed, sola_offset, out_block_size, pre_sola_len, voicing_conf=voicing_conf)

        with patch.object(rvc, "apply_post_sola_rms", side_effect=_spy_apply):
            vc.warmup(step=1, total=1)

        self.assertEqual(observed_refs, [True])

    def test_peak_limiter_fast_path_and_exciter_cached_sos_consistency(self):
        from voice_changer.audio_effects.providers.simple.SimpleEffect import SimpleEffect

        sr = 48000
        limiter = StatefulPeakLimiter(threshold=0.85, ceiling=0.98)
        quiet = 0.4 * np.sin(2.0 * math.pi * 440.0 * np.arange(1024, dtype=np.float32) / sr)
        out_q = limiter.process(quiet, sr)
        self.assertIs(out_q, quiet)
        self.assertLessEqual(limiter._env, 0.45)

        exc = SimpleEffect("exciter", "output")
        exc.set_parameters({"frequency": 3000.0, "drive": 2.0, "mix": 0.3, "character": 0.4})
        t = np.arange(sr // 2, dtype=np.float32) / sr
        sig = (0.15 * np.sin(2.0 * math.pi * 3500.0 * t)).astype(np.float32)
        _ = exc.process_numpy(sig[:4800], sr)
        self.assertTrue(any(isinstance(k, tuple) and k[0] == "exc_pre" for k in exc._sos_cache.keys()))

        silent = np.zeros(480, dtype=np.float32)
        out_s = exc.process_numpy(silent, sr)
        self.assertEqual(out_s.shape, silent.shape)
        self.assertTrue(np.all(np.isfinite(out_s)))

    def test_server_audio_output_only_wasapi_exclusive_fallback_feeder_and_stale_skip(self):
        from voice_changer.Local.AudioDeviceList import ServerAudioDevice
        from voice_changer.Local.ServerAudio import ServerAudio, TestAudioFeeder

        # 1. VoiceChangerSettings.exclusiveMode accepts bool/str/int
        settings = VoiceChangerSettings()
        for raw, exp in ((True, 1), ("true", 1), ("1", 1), (0, 0), ("false", 0)):
            settings.exclusiveMode = raw
            self.assertEqual(settings.exclusiveMode, exp)

        # 2. ServerAudio.start sets exclusive ONLY on output, keeping input & monitor shared and Win AEC allowed
        settings.exclusiveMode = 1
        settings.echoCancel = True
        settings.serverAudioSampleRate = 48000
        settings.serverReadChunkSize = 24
        settings.serverInputDeviceId = 1
        settings.serverOutputDeviceId = 2
        settings.serverMonitorDeviceId = 3

        in_dev = ServerAudioDevice(index=1, name="Mic", hostAPI="Windows WASAPI", maxInputChannels=2, maxOutputChannels=0, default_samplerate=48000.0)
        out_dev = ServerAudioDevice(index=2, name="LiteAudio VAC", hostAPI="Windows WASAPI", maxInputChannels=0, maxOutputChannels=2, default_samplerate=48000.0)
        mon_dev = ServerAudioDevice(index=3, name="Speaker", hostAPI="Windows WASAPI", maxInputChannels=0, maxOutputChannels=2, default_samplerate=48000.0)

        sa = ServerAudio(MagicMock(), settings)
        captured_kw = {}

        def _fake_run_with_monitor(*args, **kwargs):
            captured_kw["args"] = args
            captured_kw["kwargs"] = kwargs

        with (
            patch("voice_changer.Local.ServerAudio.reinitialize_portaudio"),
            patch.object(sa, "getServerInputAudioDevice", return_value=in_dev),
            patch.object(sa, "getServerOutputAudioDevice", side_effect=lambda idx: out_dev if idx == 2 else mon_dev),
            patch("voice_changer.Local.ServerAudio.sd.WasapiSettings", side_effect=lambda exclusive=False, auto_convert=True: {"exclusive": exclusive, "auto_convert": auto_convert}),
            patch.object(sa, "run_with_monitor", side_effect=_fake_run_with_monitor),
        ):
            sa.start()

        args = captured_kw["args"]
        kw = captured_kw["kwargs"]
        self.assertEqual(args[4], {"exclusive": False, "auto_convert": True})   # inputExtraSetting
        self.assertEqual(args[5], {"exclusive": True, "auto_convert": False})   # outputExtraSetting
        self.assertEqual(args[6], {"exclusive": False, "auto_convert": True})   # monitorExtraSetting
        self.assertTrue(kw["useWinCommAec"])
        self.assertTrue(kw["outputExclusive"])

        # 3. Split exclusive stream opening succeeds -> 1-block cushion floor; fails -> falls back to shared duplex
        mock_out = MagicMock()
        mock_in = MagicMock()
        mock_duplex = MagicMock()
        with (
            patch("voice_changer.Local.ServerAudio.sd.OutputStream", return_value=mock_out) as out_cls,
            patch("voice_changer.Local.ServerAudio.sd.InputStream", return_value=mock_in) as in_cls,
        ):
            sa._open_and_start_primary_streams(
                2048, 2, 2, {"exclusive": False}, {"exclusive": True}, 1, 2, 48000, False, output_exclusive=True
            )
            out_cls.assert_called_once()
            in_cls.assert_called_once()
            mock_out.start.assert_called_once()
            mock_in.start.assert_called_once()
            self.assertEqual(sa._out_min_cushion, 2048)
            self.assertEqual(sa._out_target_cushion, 2048)
            self.assertIs(sa.stream, mock_out)
            self.assertIs(sa.input_stream, mock_in)

        with (
            patch("voice_changer.Local.ServerAudio.sd.OutputStream", side_effect=RuntimeError("AUDCLNT_E_UNSUPPORTED_FORMAT")),
            patch("voice_changer.Local.ServerAudio.sd.WasapiSettings", side_effect=lambda exclusive=False, auto_convert=True: {"exclusive": exclusive, "auto_convert": auto_convert}),
            patch("voice_changer.Local.ServerAudio.sd.Stream", return_value=mock_duplex) as duplex_cls,
        ):
            sa._open_and_start_primary_streams(
                2048, 2, 2, {"exclusive": False}, {"exclusive": True}, 1, 2, 48000, False, output_exclusive=True
            )
            duplex_cls.assert_called_once()
            mock_duplex.start.assert_called_once()
            self.assertEqual(sa._out_min_cushion, 0)
            self.assertEqual(sa._out_target_cushion, 0)
            self.assertIsNone(sa.input_stream)

        # 4. Lock-free TestAudioFeeder.get_status does not touch _lock
        feeder = TestAudioFeeder()
        feeder.load(np.ones(4800, dtype=np.float32), 48000, "test.wav", 48000)
        feeder.play()
        feeder.seek(0.05)
        with patch.object(feeder, "_lock") as mock_lock:
            st = feeder.get_status()
            mock_lock.__enter__.assert_not_called()
        self.assertTrue(st["loaded"])
        self.assertTrue(st["is_playing"])
        self.assertAlmostEqual(st["position"], 0.05, places=3)

        # 5. Softer stale skip via RVCr2.feed_context(..., preserve_speech_state=True) holds pitch & advances _nsf_phase
        slot = RVCModelSlot(samplingRate=32000, f0=True)
        rvc = RVCr2(slot, settings)
        rvc.input_sample_rate = 16000
        rvc.resampler_in = torch.nn.Identity()
        rvc.audio_buffer = torch.zeros(3200, dtype=torch.float32)
        rvc.convert_buffer = torch.zeros(3200, dtype=torch.float32)
        rvc._audio_scratch = torch.empty_like(rvc.audio_buffer)
        rvc._convert_scratch = torch.empty_like(rvc.convert_buffer)
        rvc.pitch_buffer = torch.full((10,), 100, dtype=torch.int64)
        rvc.pitchf_buffer = torch.full((10,), 220.0, dtype=torch.float32)
        rvc.voicing_conf_buffer = torch.full((10,), 0.8, dtype=torch.float32)
        rvc._pitch_scratch = torch.empty_like(rvc.pitch_buffer)
        rvc._pitchf_scratch = torch.empty_like(rvc.pitchf_buffer)
        rvc._voicing_conf_scratch = torch.empty_like(rvc.voicing_conf_buffer)
        rvc._pitch_sample_acc = 0
        rvc.pipeline = MagicMock()
        rvc.pipeline.model_sr = 32000
        rvc.pipeline.model_window = 320
        rvc.pipeline._nsf_phase = torch.tensor([0.1], dtype=torch.float32)
        rvc.pipeline._get_nsf_phase_tensor = lambda dev=None: rvc.pipeline._nsf_phase

        rvc.feed_context(np.zeros(320, dtype=np.float32), preserve_speech_state=True)
        self.assertTrue(torch.allclose(rvc.pitchf_buffer[-2:], torch.full((2,), 220.0)))
        self.assertTrue(torch.allclose(rvc.voicing_conf_buffer[-2:], torch.full((2,), 0.4)))
        # 0.1 + (220 * 2 * 0.01) = 4.5 -> 0.5 mod 1.0
        self.assertAlmostEqual(float(rvc.pipeline._nsf_phase.item()), 0.5, places=5)

    def test_hpa_rmvpe_onnx_fp32_mel_extractor_and_ort_stream_copy(self):
        from types import SimpleNamespace
        from voice_changer.common.MelExtractor import MelSpectrogram as OnnxMel
        from voice_changer.common.deviceManager.DeviceManager import DeviceManager
        from voice_changer.pitch_extractor.HPARMVPEOnnxPitchExtractor import HPARMVPEOnnxPitchExtractor

        # 1. MelSpectrogram(is_half=True) computes log(clamp) in FP32 before casting to FP16
        quiet = torch.full((1, 4096), 1e-4, dtype=torch.float32)
        mel_f32 = OnnxMel(False, 128, 16000, 1024, 160, mel_fmin=30, mel_fmax=8000)(quiet)
        mel_f16 = OnnxMel(True, 128, 16000, 1024, 160, mel_fmin=30, mel_fmax=8000)(quiet)
        self.assertEqual(mel_f16.dtype, torch.float16)
        self.assertTrue(torch.equal(mel_f16, mel_f32.half()))

        # 2. HPARMVPEOnnxPitchExtractor loads ONNX model in FP32 even when use_onnx_fp16 is True
        mock_dm = SimpleNamespace(
            pitch_stream=None,
            device=torch.device("cpu"),
            use_onnx_fp16=lambda: True,
        )
        fake_sess = MagicMock()
        fake_sess.get_inputs.return_value = [SimpleNamespace(name="mel", type="tensor(float)")]
        fake_sess.get_outputs.return_value = [SimpleNamespace(name="f0")]
        with (
            patch("voice_changer.pitch_extractor.HPARMVPEOnnxPitchExtractor.DeviceManager.get_instance", return_value=mock_dm),
            patch("voice_changer.pitch_extractor.HPARMVPEOnnxPitchExtractor.load_onnx_model_safe", return_value=(MagicMock(), False)) as mock_load,
            patch("voice_changer.pitch_extractor.HPARMVPEOnnxPitchExtractor.create_ort_session_with_stream", return_value=(fake_sess, False)),
        ):
            ext = HPARMVPEOnnxPitchExtractor("dummy_hpa.onnx")
        mock_load.assert_called_once_with("dummy_hpa.onnx", False)
        self.assertFalse(ext.is_half)

        # 3. DeviceManager.get_onnx_execution_provider sets do_copy_in_default_stream based on custom stream
        dm = DeviceManager.__new__(DeviceManager)
        dm.device = torch.device("cuda", 0)
        dm.use_tensorrt = False
        dm.fp16_available = True
        dm.force_fp32 = False
        dm.inference_precision = "fp16"
        with patch("onnxruntime.get_available_providers", return_value=["CUDAExecutionProvider", "CPUExecutionProvider"]):
            provs_default, opts_default = dm.get_onnx_execution_provider(cuda_stream=None)
            provs_stream, opts_stream = dm.get_onnx_execution_provider(cuda_stream=SimpleNamespace(cuda_stream=12345))
        self.assertEqual(provs_default[0], "CUDAExecutionProvider")
        self.assertTrue(opts_default[0]["do_copy_in_default_stream"])
        self.assertEqual(provs_stream[0], "CUDAExecutionProvider")
        self.assertFalse(opts_stream[0]["do_copy_in_default_stream"])
        self.assertEqual(opts_stream[0]["user_compute_stream"], "12345")


if __name__ == "__main__":
    unittest.main(verbosity=2)
