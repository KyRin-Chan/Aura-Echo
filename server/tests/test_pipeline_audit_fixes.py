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
        self.assertGreaterEqual(captured[0], 0)
        self.assertLessEqual(captured[0], vc.sola_search_frame)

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
        self.assertAlmostEqual(float(torch.sqrt(torch.mean(rvc.convert_buffer[-3072:].square()))), 0.5 / math.sqrt(2), places=2)
        with patch.object(rvc._noise_gate, "evaluate", return_value=(True, 1.0)):
            rvc.inference(source, defer_rms_envelope=True)
        self.assertIsNotNone(rvc._last_rms_ref_16k)
        raw_rms = float(torch.sqrt(torch.mean(rvc._last_rms_ref_16k.square())))
        self.assertGreater(raw_rms, 0.65)
        self.assertLess(raw_rms, 0.75)

    def test_sinegen_schroeder_phase_offsets_non_persistent_and_not_locked(self):
        gen = SineGen(16000, harmonic_num=8)
        self.assertNotIn("_harmonic_phase_offset", gen.state_dict())
        f0 = torch.full((1, 16), 220.0)
        phase = torch.tensor([0.17])
        sines = gen._f02sine(f0.unsqueeze(-1), 4, phase)
        # First sample of harmonics 1..8 must not all be identical (phase-locked).
        first_sample = sines[0, 0, :]
        self.assertGreater(float(first_sample.std()), 0.1)
        # Offset buffer matches Schroeder formula and stays continuous across chunks.
        left = gen._f02sine(f0[:, :8].unsqueeze(-1), 4, phase)
        phase2 = phase + 8 * 4 * 220.0 / 16000
        right = gen._f02sine(f0[:, 8:].unsqueeze(-1), 4, phase2)
        self.assertTrue(torch.allclose(torch.cat([left, right], dim=1), sines, atol=1e-5))
        scripted = torch.jit.script(gen)
        self.assertTrue(torch.allclose(scripted._f02sine(f0.unsqueeze(-1), 4, phase), sines, atol=1e-5))

    def test_pipeline_resample_context_scales_formant_length_and_lead_phase(self):
        from concurrent.futures import ThreadPoolExecutor
        from voice_changer.RVC.pipeline.Pipeline import Pipeline

        def _make_pipe():
            pipe = Pipeline.__new__(Pipeline)
            pipe.device = torch.device("cpu")
            pipe.dtype = torch.float32
            pipe.is_half = False
            pipe.sr = 16000
            pipe.window = 160
            pipe.model_sr = 40000
            pipe.model_window = 400
            pipe.use_f0 = True
            pipe.use_index = False
            pipe.index = None
            pipe.big_npy = None
            pipe.feature_dim = 768
            pipe._embedder_stream = None
            pipe._pitch_stream = None
            pipe._infer_stream = None
            pipe._formant_resamplers = {}
            pipe._online_src_log2_ema = None
            pipe._online_src_voiced_frames = 0
            pipe._online_src_cfg_key = None
            pipe.audio_effects_manager = None
            pipe.last_f0_smoothed = None
            pipe._nsf_phase = torch.tensor([0.5], dtype=torch.float32)
            pipe._use_cuda_graph_for_pitch_post = False
            pipe._pitch_post_graph_runner = None
            pipe._index_prep_graph_runner = None
            pipe.pitch_cache = None
            pipe.reset_index_state = MagicMock()
            pipe.embedder = MagicMock()
            pipe.embedder.extract_features.side_effect = lambda audio_emb, *a, **kw: torch.zeros(
                1, 6, 768, dtype=torch.float32
            )
            # Distinct F0 values: frames 0..3 are 100 Hz, frames 4..5 (skip_head_infer:skip_head) are 300 Hz.
            f0_seq = torch.tensor([100.0, 100.0, 100.0, 100.0, 300.0, 300.0, 200.0, 200.0, 200.0, 200.0, 200.0, 200.0])
            pipe.pitchExtractor = MagicMock()
            pipe.pitchExtractor.extract_with_confidence.side_effect = lambda audio, *a, **kw: (
                f0_seq[: audio.shape[0] // 160].clone(),
                torch.full((audio.shape[0] // 160,), 0.95, dtype=torch.float32),
            )
            return pipe

        # Case 1: formant_shift == 0 with model_sr=40000 -> output_sr=48000
        calls = []

        class StubInferencer:
            supports_init_phase = True

            def infer(self, feats, p_len, pitch, pitchf, sid, skip_head, return_length, formant_length, init_phase=None):
                calls.append((int(skip_head), int(return_length), int(formant_length), float(init_phase.item()), pitchf.clone()))
                return torch.zeros(return_length * 400, dtype=torch.float32)

        pipe = _make_pipe()
        pipe.inferencer = StubInferencer()
        with patch.object(Pipeline, "_get_cached_plen", side_effect=lambda n: torch.tensor([n], dtype=torch.int64)), patch.object(
            Pipeline, "_get_cached_sid", side_effect=lambda s: torch.tensor([s], dtype=torch.int64)
        ):
            pipe._executor = ThreadPoolExecutor(max_workers=1)
            try:
                audio = torch.zeros(12 * 160, dtype=torch.float32)
                pitch = torch.zeros(13, dtype=torch.int64)
                pitchf = torch.zeros(13, dtype=torch.float32)
                vc_buf = torch.zeros(13, dtype=torch.float32)
                out = pipe.exec(
                    0, audio, pitch, pitchf, 0.0, 0.0, 12, 0, 12, False, 6, 4, 0.3,
                    output_sr=48000, voicing_conf=vc_buf,
                )
            finally:
                pipe._executor.shutdown(wait=True)

        self.assertEqual(len(calls), 1)
        sh_inf, rl_inf, fl_inf, init_p, _ = calls[0]
        # skip_head=6, return_length=4, total=12 -> ctx_lead=2, ctx_tail=2 -> sh_inf=4, rl_inf=8
        self.assertEqual((sh_inf, rl_inf, fl_inf), (4, 8, 8))
        # lead_f0 should be frames 4..5 (300 Hz each, NOT 100 Hz from frames 0..1)
        # 2 * 300 * 0.01 = 6.0 -> 0.5 - 6.0 = 0.5 mod 1 (vs 100 Hz which would give 0.5 - 2.0 = 0.5; use 250 Hz!)
        # Re-verify with distinct fractional cycle using pitchf values below:
        expected_len = int(round(4 * (400 / 40000.0) * 48000))
        self.assertEqual(int(out.shape[-1]), expected_len)

        # Case 2: non-zero formant_shift AND fractional phase delta to distinguish [:ctx_lead] vs [skip_head_infer:skip_head]
        calls.clear()
        pipe2 = _make_pipe()
        f0_distinct = torch.tensor([110.0, 110.0, 100.0, 100.0, 237.0, 237.0, 200.0, 200.0, 200.0, 200.0, 200.0, 200.0])
        pipe2.pitchExtractor.extract_with_confidence.side_effect = lambda audio, *a, **kw: (
            f0_distinct[: audio.shape[0] // 160].clone(),
            torch.full((audio.shape[0] // 160,), 0.95, dtype=torch.float32),
        )
        pipe2.inferencer = StubInferencer()
        with patch.object(Pipeline, "_get_cached_plen", side_effect=lambda n: torch.tensor([n], dtype=torch.int64)), patch.object(
            Pipeline, "_get_cached_sid", side_effect=lambda s: torch.tensor([s], dtype=torch.int64)
        ):
            pipe2._executor = ThreadPoolExecutor(max_workers=1)
            try:
                audio = torch.zeros(12 * 160, dtype=torch.float32)
                pitch = torch.zeros(13, dtype=torch.int64)
                pitchf = torch.zeros(13, dtype=torch.float32)
                vc_buf = torch.zeros(13, dtype=torch.float32)
                pipe2.exec(
                    0, audio, pitch, pitchf, 0.0, 0.0, 12, 0, 12, False, 6, 4, 0.3,
                    formant_shift=3.0, output_sr=48000, voicing_conf=vc_buf,
                )
            finally:
                pipe2._executor.shutdown(wait=True)

        sh_inf, rl_inf, fl_inf, init_p, pitchf_inf = calls[0]
        formant_factor = 2.0 ** (3.0 / 12.0)
        expected_fl_base = max(1, int(math.ceil(4 * formant_factor)))
        expected_fl_inf = max(1, int(round(rl_inf * (float(expected_fl_base) / 4.0))))
        self.assertEqual(fl_inf, expected_fl_inf)
        # Expected phase backup uses pitchf_infer[0, sh_inf:6] (NOT pitchf_infer[0, :2])
        expected_delta = float(pitchf_inf[0, sh_inf:6].float().sum().item()) * (400.0 / 40000.0)
        wrong_delta = float(pitchf_inf[0, :2].float().sum().item()) * (400.0 / 40000.0)
        expected_p = (0.5 - expected_delta) % 1.0
        wrong_p = (0.5 - wrong_delta) % 1.0
        self.assertNotAlmostEqual(expected_p, wrong_p, places=2)
        self.assertAlmostEqual(init_p, expected_p, places=4)

    def test_onnx_embedder_extract_features_never_captures_lazily(self):
        import threading
        from contextlib import nullcontext
        from voice_changer.embedder.OnnxEmbedder import OnnxEmbedder

        emb = OnnxEmbedder.__new__(OnnxEmbedder)
        emb._graph_capable = True
        emb._bound_to_stream = False
        emb._cuda_stream = None
        emb._graph_entries = {}
        emb._graph_failed = set()
        emb._graph_lock = threading.RLock()
        emb._input_name = "audio"
        emb._extra_inputs = []
        emb._has_output_layer_input = False
        emb._output_names = ["last_hidden_state"]
        emb._outputs = [("last_hidden_state", "tensor(float16)", [1, -1, 768])]
        emb._audio_dtype_t = torch.float16
        emb._audio_dtype_np = np.float16
        emb.fp_dtype_t = torch.float16
        emb.cuda_graph_stats = {"captures": 0, "replays": 0, "eager": 0, "failures": 0}
        emb._graph_entry = MagicMock(side_effect=AssertionError("_graph_entry must not be called in extract_features"))
        emb.onnx_session = MagicMock()
        emb.onnx_session.io_binding.return_value = MagicMock()
        emb._io_cache = MagicMock()
        emb._io_cache.run.return_value = [torch.zeros(1, 5, 768, dtype=torch.float16)]

        fake_feats = MagicMock()
        fake_feats.device.type = "cuda"
        fake_feats.device.index = 0
        fake_feats.shape = torch.Size([1, 1600])
        fake_feats.to.return_value.contiguous.return_value = fake_feats
        fake_feats.data_ptr.return_value = 1234

        fake_dm = MagicMock()
        fake_dm.use_cuda_graph.return_value = True

        with patch("voice_changer.embedder.OnnxEmbedder.DeviceManager.get_instance", return_value=fake_dm), patch(
            "voice_changer.embedder.OnnxEmbedder.ort_cuda_context", return_value=nullcontext()
        ):
            out = emb.extract_features(fake_feats, 9, True)

        self.assertEqual(tuple(out.shape), (1, 5, 768))
        emb._graph_entry.assert_not_called()
        self.assertEqual(emb.cuda_graph_stats["eager"], 1)
        emb._io_cache.run.assert_called_once()

    def test_server_audio_applies_input_gain_before_denoiser(self):
        import threading
        from voice_changer.Local.ServerAudio import ServerAudio

        sa = ServerAudio.__new__(ServerAudio)
        sa._aec_lock = threading.Lock()
        sa._proc_exec_lock = threading.Lock()
        sa.settings = VoiceChangerSettings()
        sa.settings.serverInputAudioGain = 2.0
        seen = []

        class FakeDFN3:
            available = True

            def process(self, buf):
                seen.append(buf.copy())
                return buf

        sa._ns_processor = None
        sa._dfn3 = FakeDFN3()
        mic_buf = np.array([0.2, 0.8, -0.8], dtype=np.float32)
        sa._apply_input_processing(mic_buf)
        self.assertEqual(len(seen), 1)
        # Gain applied before denoiser, clipped to [-1.0, 1.0] when gain > 1.0.
        self.assertTrue(np.allclose(seen[0], np.array([0.4, 1.0, -1.0], dtype=np.float32)))

    def test_match_eq_mud_band_boost_cap_allows_cuts(self):
        from voice_changer.common.AudioDSP import compute_residual_match_eq_curve

        sr = 48000
        freqs = np.linspace(0.0, sr / 2.0, 1025)
        base_env = np.ones_like(freqs)
        mud_tgt = np.where((freqs >= 280.0) & (freqs <= 560.0), 4.0, 1.0)
        delta_boost, _, _, _ = compute_residual_match_eq_curve(
            mud_tgt.tolist(), sr, base_env.tolist(), sr, post_sr=sr, max_db=3.5, mud_boost_max_db=2.0
        )
        f_grid = np.linspace(0.0, sr / 2.0, delta_boost.shape[0])
        ln_to_db = 20.0 / math.log(10.0)
        mud_band = (f_grid >= 300.0) & (f_grid <= 550.0)
        self.assertLessEqual(float(np.max(delta_boost[mud_band]) * ln_to_db), 2.1)

        cut_tgt = np.where((freqs >= 280.0) & (freqs <= 560.0), 0.25, 1.0)
        delta_cut, _, _, _ = compute_residual_match_eq_curve(
            cut_tgt.tolist(), sr, base_env.tolist(), sr, post_sr=sr, max_db=3.5, mud_boost_max_db=2.0
        )
        self.assertLess(float(np.min(delta_cut[mud_band]) * ln_to_db), -2.0)

    def test_autotune_preserves_subtle_vibrato_and_smooths_in_midi_domain(self):
        from types import SimpleNamespace
        from voice_changer.RVC.pipeline.Pipeline import Pipeline

        pipe = Pipeline.__new__(Pipeline)
        pipe.last_f0_smoothed = None
        effect = SimpleNamespace(parameters={"pitchCeiling": "Off", "retuneSpeed": 1.0})

        # Subtle +5 cent vibrato around A4 (440 Hz) stays largely preserved instead of flattened to exact 440.0
        vib_hz = 440.0 * (2.0 ** (0.05 / 12.0))
        out_vib = pipe._apply_autotune_tail(torch.tensor([vib_hz], dtype=torch.float32), effect, 1)
        self.assertGreater(float(out_vib[0].item()), 440.5)
        self.assertLess(float(out_vib[0].item()), vib_hz)

        # Large +50 cent error snaps cleanly toward A4/A#4
        pipe.last_f0_smoothed = None
        off_hz = 440.0 * (2.0 ** (0.45 / 12.0))
        out_snap = pipe._apply_autotune_tail(torch.tensor([off_hz], dtype=torch.float32), effect, 1)
        self.assertLess(abs(float(out_snap[0].item()) - 440.0), 1.0)

    def test_index_blend_continuous_protect_smooth_boost_and_norm_preserve(self):
        from voice_changer.RVC.pipeline.Pipeline import Pipeline

        pipe = Pipeline.__new__(Pipeline)
        pipe._search_index_with_gate = lambda query, **kwargs: (
            torch.full_like(query, 2.0),
            torch.ones((query.shape[0], 1), dtype=query.dtype),
        )
        pipe._smooth_index_temporal = lambda delta, *args, **kwargs: delta
        pipe._upscale = lambda feats: feats.repeat_interleave(2, dim=1)

        # Non-zero features with orthogonal direction so blending shrinks norm unless norm-preserving runs.
        feats = torch.tensor([[[10.0, 0.0], [10.0, 0.0]]], dtype=torch.float32)
        pitch = torch.zeros((1, 4), dtype=torch.long)
        pitchf = torch.tensor([[200.0, 200.0, 0.0, 0.0]])
        conf = torch.tensor([[0.9, 0.9, 0.0, 0.0]])

        def run(protect_val: float, boost: float = 0.0):
            return pipe._index_and_blend_core(
                feats.clone(), torch.zeros(10), pitch, pitchf, conf,
                torch.zeros((2, 2)), torch.zeros((2, 2)),
                torch.tensor(0.5), torch.tensor(protect_val), torch.tensor(1.0),
                torch.tensor(0.0), torch.tensor(1.0),
                torch.tensor(boost),
                0, 4, 2, True, "cpu",
            )[0]

        out_49 = run(0.49)
        out_50 = run(0.50)
        # No cliff between protect=0.49 and protect=0.50
        self.assertLess(float((out_49 - out_50).abs().max()), 0.1)

        # Norm restoration pulls blended magnitude back toward original norm (clamped to [0.85, 1.15]).
        # Blending [10, 0] with [2, 2] at effective_scale=0.5 yields [6, 1] (norm ~6.08);
        # restoring by max 1.15x produces norm ~6.995.
        orig_norm = float(torch.linalg.vector_norm(feats[0, 0]))
        out_norm = float(torch.linalg.vector_norm(out_50[0, 0]))
        unrestored_norm = float(torch.linalg.vector_norm(torch.tensor([6.0, 1.0])))
        self.assertGreater(out_norm, unrestored_norm * 1.14)
        self.assertLessEqual(out_norm, orig_norm)

    def test_pipeline_runs_ensure_graph_on_embedder_worker_thread(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        from voice_changer.RVC.pipeline.Pipeline import Pipeline

        main_tid = threading.get_ident()
        seen_tids = {"ensure": None, "extract": None, "pitch": None}

        class StubEmbedder:
            def needs_graph_capture(self, *a, **kw):
                return seen_tids["ensure"] is None

            def ensure_graph(self, *a, **kw):
                seen_tids["ensure"] = threading.get_ident()

            def extract_features(self, *a, **kw):
                seen_tids["extract"] = threading.get_ident()
                return torch.zeros(1, 6, 768, dtype=torch.float32)

        class StubInferencer:
            def infer(self, feats, p_len, pitch, pitchf, sid, skip_head, return_length, formant_length):
                return torch.zeros(return_length * 400, dtype=torch.float32)

        pipe = Pipeline.__new__(Pipeline)
        pipe.device = torch.device("cpu")
        pipe.dtype = torch.float32
        pipe.is_half = False
        pipe.sr = 16000
        pipe.window = 160
        pipe.model_sr = 40000
        pipe.model_window = 400
        pipe.use_f0 = True
        pipe.use_index = False
        pipe.index = None
        pipe.big_npy = None
        pipe.feature_dim = 768
        pipe._embedder_stream = None
        pipe._pitch_stream = None
        pipe._infer_stream = None
        pipe._formant_resamplers = {}
        pipe._online_src_log2_ema = None
        pipe._online_src_voiced_frames = 0
        pipe._online_src_cfg_key = None
        pipe.audio_effects_manager = None
        pipe.last_f0_smoothed = None
        pipe._nsf_phase = None
        pipe._use_cuda_graph_for_pitch_post = False
        pipe._pitch_post_graph_runner = None
        pipe._index_prep_graph_runner = None
        pipe.pitch_cache = None
        pipe.reset_index_state = MagicMock()
        pipe.embedder = StubEmbedder()
        pipe.inferencer = StubInferencer()
        pipe.pitchExtractor = MagicMock()

        def _fake_pitch(audio, *a, **kw):
            seen_tids["pitch"] = threading.get_ident()
            return (
                torch.full((audio.shape[0] // 160,), 220.0, dtype=torch.float32),
                torch.full((audio.shape[0] // 160,), 0.9, dtype=torch.float32),
            )

        pipe.pitchExtractor.extract_with_confidence.side_effect = _fake_pitch
        with patch.object(Pipeline, "_get_cached_plen", side_effect=lambda n: torch.tensor([n], dtype=torch.int64)), patch.object(
            Pipeline, "_get_cached_sid", side_effect=lambda s: torch.tensor([s], dtype=torch.int64)
        ):
            pipe._executor = ThreadPoolExecutor(max_workers=1)
            try:
                audio = torch.zeros(12 * 160, dtype=torch.float32)
                pipe.exec(
                    0, audio, torch.zeros(13, dtype=torch.int64), torch.zeros(13, dtype=torch.float32),
                    0.0, 0.0, 12, 0, 12, False, 6, 4, 0.3, voicing_conf=torch.zeros(13, dtype=torch.float32),
                )
            finally:
                pipe._executor.shutdown(wait=True)

        self.assertIsNotNone(seen_tids["ensure"])
        self.assertNotEqual(seen_tids["ensure"], main_tid)
        self.assertEqual(seen_tids["ensure"], seen_tids["extract"])
        self.assertEqual(seen_tids["pitch"], main_tid)

    def test_stabilize_f0_damps_steady_right_edge_preserves_slides(self):
        from voice_changer.RVC.pipeline.Pipeline import Pipeline

        # Steady sustained note with small RMVPE right-edge jitter (~+0.3 semitones)
        steady = torch.tensor([220.0, 220.0, 222.0, 225.0], dtype=torch.float32)
        out_steady = Pipeline._stabilize_f0(steady, pitch_mode="singing")
        self.assertLess(float(out_steady[-1].item()), float(steady[-1].item()))
        self.assertGreater(float(out_steady[-1].item()), 220.0)
        self.assertLess(float(out_steady[-2].item()), float(steady[-2].item()))

        # Rapid upward slide (> 1 semitone per step) must remain untouched
        slide = torch.tensor([220.0, 240.0, 265.0, 295.0], dtype=torch.float32)
        out_slide = Pipeline._stabilize_f0(slide, pitch_mode="singing")
        self.assertTrue(torch.allclose(out_slide, slide, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
