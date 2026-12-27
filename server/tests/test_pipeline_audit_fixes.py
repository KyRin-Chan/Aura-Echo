import math
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import torch
import soundfile as sf

SERVER_DIR = Path(__file__).resolve().parents[1]
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from data.ModelSlot import RVCModelSlot
from voice_changer.RVC.RVCr2 import BypassResampler, RVCr2
from voice_changer.VoiceChangerSettings import VoiceChangerSettings
from voice_changer.VoiceChangerV2 import VoiceChangerV2
from voice_changer.RVC.inferencer.rvc_models.infer_pack.models import SineGen
from voice_changer.common.AudioDSP import StatefulHighPassFilter, StatefulTorchHighPassFilter
from voice_changer.audio_effects.providers.simple.SimpleEffect import SimpleEffect
import voice_changer.audio_effects.providers.pedalboard.PedalboardEffect as pedal_module
from voice_changer.utils.PacketLossConcealment import PacketLossConcealment
from voice_changer.Local.ServerAudio import _MicroClockDriftASRC
import offline_convert


class TestPipelineAuditFixes(unittest.TestCase):
    def test_plc_pitch_period_continues_and_resume_is_crossfaded(self):
        plc = PacketLossConcealment()
        sr = 48000
        t = np.arange(2048, dtype=np.float32)
        source = (0.4 * np.sin(2 * np.pi * 220 * t / sr)).astype(np.float32)
        plc.process_normal(source.copy())
        concealed = plc.conceal(512)
        self.assertGreater(float(np.max(np.abs(concealed))), 0.05)
        expected = np.sin(2 * np.pi * 220 * (2048 + np.arange(512)) / sr)
        corr = np.corrcoef(concealed[:256], expected[:256])[0, 1]
        self.assertGreater(float(corr), 0.75)
        resumed = plc.process_normal(source.copy())
        self.assertLess(float(abs(resumed[0] - concealed[-1])), 0.08)

    def test_offline_antiphase_downmix_and_exact_stream_length(self):
        path = Path(__file__).parent / "_antiphase_audit.wav"
        signal = (0.35 * np.sin(2 * np.pi * 220 * np.arange(2048) / 48000)).astype(np.float32)
        try:
            sf.write(str(path), np.column_stack((signal, -signal)), 48000)
            mono, _ = offline_convert.load_mono_audio(str(path), 48000)
            self.assertGreater(float(np.sqrt(np.mean(mono * mono))), 0.2)
        finally:
            if path.exists():
                path.unlink()

        class MemoryWriter:
            def __init__(self): self.parts = []
            def write(self, x): self.parts.append(np.asarray(x).copy())
        writer = MemoryWriter()
        exact = offline_convert._ExactLengthStreamWriter(writer, 5, 19)
        exact.write_chunk(np.arange(8, dtype=np.float32))
        exact.write_chunk(np.arange(8, dtype=np.float32))
        self.assertEqual(exact.finish(), 19)
        self.assertEqual(sum(len(part) for part in writer.parts), 19)

    def test_micro_clock_drift_asrc_tracks_output_water_level(self):
        asrc = _MicroClockDriftASRC(target_level=4800)
        source = np.sin(2 * np.pi * 440 * np.arange(480, dtype=np.float32) / 48000)
        lengths = []
        level = 5200
        for _ in range(1000):
            output = asrc.process(source, level, 4800)
            lengths.append(len(output))
            level = int(0.999 * level + 0.001 * 5200)
        self.assertGreater(asrc.delta, 0.0)
        self.assertLessEqual(abs(asrc.delta), 0.0015)
        self.assertLess(abs(float(np.mean(lengths[-100:])) - 480.0), 1.0)

    def test_stateful_torch_hpf_matches_numpy_across_chunks(self):
        rng = np.random.default_rng(41)
        source = rng.standard_normal(4096).astype(np.float32)
        numpy_filter = StatefulHighPassFilter(65.0, 2)
        torch_filter = StatefulTorchHighPassFilter(65.0, 2)
        parts_np, parts_t = [], []
        for part in np.array_split(source, 7):
            parts_np.append(numpy_filter.process(part, 48000))
            parts_t.append(torch_filter.process(torch.from_numpy(part), 48000).numpy())
        self.assertLess(float(np.max(np.abs(np.concatenate(parts_np) - np.concatenate(parts_t)))), 1e-4)

    def test_simple_filter_cutoff_change_crossfades(self):
        effect = SimpleEffect("lowpass", "input")
        effect.set_parameters({"cutoff": 300.0})
        signal = np.ones(512, dtype=np.float32) * 0.2
        effect.process_numpy(signal, 48000)
        effect.set_parameters({"cutoff": 9000.0})
        changed = effect.process_numpy(signal, 48000)
        self.assertLess(float(np.max(np.abs(np.diff(changed[:65])))), 0.08)

    def test_pedalboard_convolution_uses_actual_rate_and_reverb_updates_in_place(self):
        class FakePlugin:
            def __init__(self, *args, **kwargs):
                self.args = args
                self.__dict__.update(kwargs)

        class FakeConvolution(FakePlugin):
            pass

        with patch.object(pedal_module, "PEDALBOARD_AVAILABLE", True), patch.object(
            pedal_module, "Convolution", FakeConvolution
        ), patch.object(pedal_module, "Reverb", FakePlugin):
            conv = pedal_module.PedalboardEffect("convolution", "input")
            with patch.object(pedal_module, "_generate_synthetic_ir", return_value=np.zeros(100, np.float32)) as ir:
                conv.process_numpy(np.ones(16, np.float32), 40000)
                self.assertEqual(ir.call_args.kwargs["sample_rate"], 40000)
                self.assertEqual(conv._effect.sample_rate, 40000.0)

            reverb = pedal_module.PedalboardEffect("reverb", "input")
            instance = reverb._effect
            reverb.set_parameters({"roomSize": 0.8, "wetDryMix": 0.6})
            self.assertIs(reverb._effect, instance)
            self.assertEqual(instance.room_size, 0.8)
            self.assertEqual(instance.wet_level, 0.6)

    def test_sinegen_init_phase_harmonics_are_continuous_and_scriptable(self):
        gen = SineGen(16000, harmonic_num=8)
        f0 = torch.full((1, 32), 220.0)
        phase = torch.tensor([0.17])
        full = gen._f02sine(f0.unsqueeze(-1), 4, phase)
        left = gen._f02sine(f0[:, :16].unsqueeze(-1), 4, phase)
        phase2 = phase + 16 * 4 * 220.0 / 16000
        right = gen._f02sine(f0[:, 16:].unsqueeze(-1), 4, phase2)
        self.assertTrue(torch.allclose(torch.cat([left, right], dim=1), full, atol=1e-5))
        self.assertTrue(torch.jit.script(gen)._f02sine(f0.unsqueeze(-1), 4, phase).shape == full.shape)
        vector_phase = torch.linspace(0.0, 0.2, 9)
        vector_result = gen._f02sine(f0.unsqueeze(-1), 4, vector_phase)
        self.assertEqual(vector_result.shape, full.shape)

    def test_sola_correlation_aware_window_is_power_normalized(self):
        settings = VoiceChangerSettings()
        settings.inputSampleRate = settings.outputSampleRate = 48000
        settings.crossFadeOverlapSize = 0.04
        settings.serverReadChunkSize = 24
        vc = VoiceChangerV2(settings)
        for rho in (0.0, 0.5, 1.0):
            peak = torch.tensor(rho)
            denom = torch.rsqrt(torch.clamp(
                vc._fade_u_sq + vc._fade_v_sq + peak * vc._fade_two_uv, min=1e-6
            ))
            u, v = vc.fade_in_window * denom, vc.fade_out_window * denom
            power = u.square() + v.square() + rho * 2.0 * u * v
            self.assertLess(float((power - 1.0).abs().max()), 1e-4)

    def test_low_coherence_offset_is_anchored_and_short_audio_is_padded(self):
        settings = VoiceChangerSettings()
        settings.inputSampleRate = settings.outputSampleRate = 48000
        settings.crossFadeOverlapSize = 0.04
        settings.serverReadChunkSize = 24
        vc = VoiceChangerV2(settings)
        model = MagicMock()
        model.voiceChangerType = "RVC"
        model.formant_filter = None
        model.inference.return_value = (torch.zeros(8), 0.0)
        vc.initialize(model)
        vc._was_voiced = True
        vc._last_sola_offset = min(3, vc.sola_search_frame)
        vc.sola_buffer.fill_(0.1)
        captured = []
        with patch.object(vc, "_extract_voicing_gate", side_effect=lambda offset, *a: captured.append(offset)):
            vc._process_audio_impl(np.zeros(vc.block_frame, dtype=np.float32))
        self.assertEqual(captured[0], min(3, vc.sola_search_frame))

    def test_silence_flush_drains_and_resets_formant_filter(self):
        vc = VoiceChangerV2.__new__(VoiceChangerV2)
        vc._was_voiced = True
        vc.crossfade_frame = 8
        vc.sola_buffer = torch.ones(8)
        vc.fade_out_window = torch.ones(8)
        vc.vcmodel = MagicMock()
        calls = []
        ff = MagicMock()
        ff.apply_post.side_effect = lambda x: calls.append(x.clone()) or (x * 0.5)
        vc.vcmodel.formant_filter = ff
        result = vc._flush_silence_sola_np(8)
        self.assertEqual(len(calls), 1)
        self.assertTrue(np.allclose(result, 0.5))
        ff.reset.assert_called_once()

    def test_silence_context_keeps_raw_rms_reference(self):
        settings = VoiceChangerSettings()
        settings.inputSampleRate = settings.outputSampleRate = 48000
        slot = RVCModelSlot(samplingRate=48000, f0=True)
        rvc = RVCr2(slot, settings)
        rvc.pipeline = MagicMock()
        rvc.pipeline.exec.return_value = torch.zeros(4800)
        rvc.resampler_in = BypassResampler()
        rvc.resampler_out = BypassResampler()
        rvc.realloc(3072, 4800, 1920, 576)
        source = np.sin(2.0 * math.pi * 220.0 * np.arange(3072, dtype=np.float32) / 48000.0)
        with patch.object(rvc._noise_gate, "evaluate", return_value=(False, 0.0)):
            rvc.inference(source)
        self.assertAlmostEqual(float(torch.sqrt(torch.mean(rvc.convert_buffer[-3072:].square()))), 0.25 / math.sqrt(2), places=2)
        with patch.object(rvc._noise_gate, "evaluate", return_value=(True, 1.0)):
            rvc.inference(source, defer_rms_envelope=True)
        self.assertIsNotNone(rvc._last_rms_ref_16k)
        raw_rms = float(torch.sqrt(torch.mean(rvc._last_rms_ref_16k.square())))
        self.assertGreater(raw_rms, 0.65)
        self.assertLess(raw_rms, 0.75)


if __name__ == "__main__":
    unittest.main()
