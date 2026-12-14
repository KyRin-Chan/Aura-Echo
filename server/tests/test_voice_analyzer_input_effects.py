import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from tests.async_test_utils import run_coro
from voice_changer.audio_effects.AudioEffect import AudioEffect
from voice_changer.audio_effects.AudioEffectsManager import AudioEffectsManager
from webserver.restapi.MMVC_Rest_VoiceChanger import MMVC_Rest_VoiceChanger


class _ScaleEffect(AudioEffect):
    def __init__(self, effect_type, channel, order=0):
        super().__init__(effect_type, channel, order)
        self.process_calls = 0

    def process(self, audio, sample_rate):
        self.process_calls += 1
        return audio

    def process_numpy(self, audio, sample_rate):
        self.process_calls += 1
        return audio * float(self.parameters.get("scale", 1.0))


class _Registry:
    def __init__(self):
        self.created = []

    def create_effect(self, effect_type, channel, order):
        effect = _ScaleEffect(effect_type, channel, order)
        self.created.append(effect)
        return effect


def _run(coro):
    return run_coro(coro)


class DummyUpload:
    def __init__(self, filename, data=b"audio"):
        self.filename = filename
        self.data = data

    async def read(self):
        return self.data


def test_offline_input_chain_uses_isolated_enabled_input_effects_only():
    manager = AudioEffectsManager()
    registry = _Registry()
    manager.provider_registry = registry
    active = _ScaleEffect("scale", "input", 1)
    active.set_parameters({"scale": 2.0})
    disabled = _ScaleEffect("scale", "input", 2)
    disabled.set_enabled(False)
    autotune = _ScaleEffect("autoTune", "input", 3)
    output = _ScaleEffect("scale", "output", 4)
    manager.input_effects = [active, disabled, autotune]
    manager.output_effects = [output]
    real_compiled = [("effect", active)]
    manager._compiled_input_chain = real_compiled

    source = np.array([0.25, -0.5], dtype=np.float32)
    result = manager.process_input_chain_offline_np(source, 48000)

    np.testing.assert_allclose(result, source * 2.0)
    assert manager.has_active_input_effects()
    assert len(registry.created) == 1
    assert registry.created[0] is not active
    assert registry.created[0].channel == "input"
    assert active.process_calls == disabled.process_calls == autotune.process_calls == output.process_calls == 0
    assert manager.input_effects == [active, disabled, autotune]
    assert manager.output_effects == [output]
    assert manager._compiled_input_chain is real_compiled


def test_offline_input_chain_returns_original_when_no_eligible_effect():
    manager = AudioEffectsManager()
    manager.provider_registry = _Registry()
    disabled = _ScaleEffect("scale", "input")
    disabled.set_enabled(False)
    autotune = _ScaleEffect("autoTune", "input")
    manager.input_effects = [disabled, autotune]
    sample = np.ones(8, dtype=np.float32)
    assert not manager.has_active_input_effects()
    assert manager.process_input_chain_offline_np(sample, 16000) is sample


def test_apply_offline_input_effects_checks_enabled_and_manager():
    rest = MMVC_Rest_VoiceChanger(SimpleNamespace(audio_effects_manager=None))
    audio = np.ones(4, dtype=np.float64)
    unchanged, applied = rest._apply_offline_input_effects(audio, 16000, False)
    assert unchanged is audio and not applied
    assert rest._apply_offline_input_effects(audio, 16000, True) == (audio, False)

    manager = MagicMock()
    manager.has_active_input_effects.return_value = True
    manager.process_input_chain_offline_np.return_value = np.zeros(4, dtype=np.float32)
    rest.voiceChangerManager.audio_effects_manager = manager
    processed, applied = rest._apply_offline_input_effects(audio, 22050, True)
    assert applied
    np.testing.assert_array_equal(processed, 0)
    called_audio = manager.process_input_chain_offline_np.call_args.args[0]
    assert called_audio.dtype == np.float32
    manager.process_input_chain_offline_np.assert_called_once()


def test_analyze_voice_applies_effects_only_to_input_and_preserves_response_fields():
    rest = MMVC_Rest_VoiceChanger(SimpleNamespace(audio_effects_manager=MagicMock()))
    calls = []

    def analyze(path, apply=False):
        calls.append((path, apply))
        base = 200.0 if "target_" in path else 100.0
        return np.zeros(32), 16000, {
            "f0": base, "centroid": base, "envelope": np.ones(3), "voiced_ratio": 0.8,
        }

    rest._load_and_analyze_file = analyze
    rest.voiceChangerManager.audio_effects_manager.has_active_input_effects.return_value = True
    response = _run(rest.post_analyze_voice(
        DummyUpload("target.wav"), DummyUpload("input.wav"), apply_input_effects="true"
    ))
    payload = json.loads(response.body)
    assert calls[0][1] is False
    assert calls[1][1] is True
    assert payload["input_effects_applied"] is True
    for key in ("success", "target_f0", "input_f0", "recommended_pitch", "input_envelope"):
        assert key in payload


def test_analyze_voice_disabled_effects_stays_off():
    rest = MMVC_Rest_VoiceChanger(SimpleNamespace(audio_effects_manager=MagicMock()))
    calls = []

    def analyze(path, apply=False):
        calls.append(apply)
        return np.zeros(8), 16000, {"f0": 1, "centroid": 1, "envelope": np.ones(2), "voiced_ratio": 1}

    rest._load_and_analyze_file = analyze
    response = _run(rest.post_analyze_voice(
        DummyUpload("target.wav"), DummyUpload("input.wav"), apply_input_effects=False
    ))
    assert calls == [False, False]
    assert json.loads(response.body)["input_effects_applied"] is False


def test_calibrate_match_eq_applies_effects_only_to_input_and_reports_flag():
    rest = MMVC_Rest_VoiceChanger(SimpleNamespace(
        audio_effects_manager=MagicMock(),
        settings=SimpleNamespace(outputSampleRate=48000, activeModelId="model", tran=0.0),
        vc=SimpleNamespace(vcmodel=None),
    ))
    effects = rest.voiceChangerManager.audio_effects_manager
    effects.has_active_input_effects.return_value = True
    effects.process_input_chain_offline_np.side_effect = lambda y, sr: y * 2
    samples = {"cal_tgt_": np.ones(32, dtype=np.float32), "cal_in_": np.full(32, 0.25, dtype=np.float32)}

    def load(path, sr=None, mono=True):
        return next(v.copy() for key, v in samples.items() if key in path), 16000

    fake_librosa = SimpleNamespace(load=load)
    analysis_calls = []

    def analyze(y, sr, **kwargs):
        analysis_calls.append(np.array(y, copy=True))
        return {
            "f0": 100.0, "centroid": 1000.0, "envelope": np.ones(4), "sr": int(sr),
            "f0_log2_mean": 6.0, "f0_log2_std": 0.1, "f0_p10": 90.0, "f0_p90": 110.0,
        }

    with patch.dict("sys.modules", {"librosa": fake_librosa}), \
         patch("webserver.restapi.MMVC_Rest_VoiceChanger.normalize_audio_loudness", side_effect=lambda y, sr: y), \
         patch("webserver.restapi.MMVC_Rest_VoiceChanger.analyze_voice_acoustics", side_effect=analyze), \
         patch("webserver.restapi.MMVC_Rest_VoiceChanger.compute_residual_match_eq_curve", return_value=(None, None, 0.0, 0.0)):
        response = _run(rest.post_calibrate_match_eq(
            DummyUpload("target.wav"), DummyUpload("input.wav"), run_rvc=False,
            apply_input_effects="true",
        ))
    payload = json.loads(response.body)
    assert payload["success"] and payload["input_effects_applied"] is True
    effects.process_input_chain_offline_np.assert_called_once()
    # Target first goes to analysis unchanged; input analysis sees the isolated effect output.
    np.testing.assert_array_equal(analysis_calls[0], np.ones(32))
    np.testing.assert_array_equal(analysis_calls[1], np.full(32, 0.5))


def test_calibrate_match_eq_disabled_does_not_process_input_effects():
    rest = MMVC_Rest_VoiceChanger(SimpleNamespace(
        audio_effects_manager=MagicMock(),
        settings=SimpleNamespace(outputSampleRate=48000, activeModelId="model", tran=0.0),
        vc=SimpleNamespace(vcmodel=None),
    ))
    samples = {"cal_tgt_": np.ones(8, dtype=np.float32), "cal_in_": np.ones(8, dtype=np.float32)}
    fake_librosa = SimpleNamespace(load=lambda path, **kwargs: (next(v.copy() for k, v in samples.items() if k in path), 16000))
    res = {"f0": 100.0, "centroid": 1000.0, "envelope": np.ones(2), "sr": 16000,
           "f0_log2_mean": 6.0, "f0_log2_std": 0.1, "f0_p10": 90.0, "f0_p90": 110.0}
    with patch.dict("sys.modules", {"librosa": fake_librosa}), \
         patch("webserver.restapi.MMVC_Rest_VoiceChanger.normalize_audio_loudness", side_effect=lambda y, sr: y), \
         patch("webserver.restapi.MMVC_Rest_VoiceChanger.analyze_voice_acoustics", return_value=res), \
         patch("webserver.restapi.MMVC_Rest_VoiceChanger.compute_residual_match_eq_curve", return_value=(None, None, 0.0, 0.0)):
        response = _run(rest.post_calibrate_match_eq(
            DummyUpload("target.wav"), DummyUpload("input.wav"), run_rvc=False,
            apply_input_effects=False,
        ))
    payload = json.loads(response.body)
    assert payload["success"] and payload["input_effects_applied"] is False
    rest.voiceChangerManager.audio_effects_manager.process_input_chain_offline_np.assert_not_called()

