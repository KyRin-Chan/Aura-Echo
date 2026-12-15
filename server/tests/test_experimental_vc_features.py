import torch

from voice_changer.VoiceChangerSettings import VoiceChangerSettings
from voice_changer.common.AudioDSP import apply_stft_vtln, map_f0_distribution
from voice_changer.RVC.pipeline.Pipeline import Pipeline


def test_experimental_settings_defaults_parsing_clamping_and_serialization():
    settings = VoiceChangerSettings()
    assert settings.expFeatAlignEnabled is False
    assert settings.expFeatAlignStrength == 0.35
    assert settings.expF0VarMatchEnabled is False
    assert settings.expF0VarMatchDamping == 0.5
    assert settings.expIndexVoicedBoost is False
    assert settings.expPreVtlnEnabled is False
    assert settings.expPreVtlnWarp == 1.0

    settings.expFeatAlignEnabled = "yes"
    settings.expF0VarMatchEnabled = 0
    settings.expFeatAlignStrength = 1.4
    settings.expF0VarMatchDamping = -0.2
    settings.expIndexVoicedBoost = "true"
    settings.expPreVtlnEnabled = 0
    settings.expPreVtlnWarp = 2.0
    assert settings.expFeatAlignEnabled is True
    assert settings.expF0VarMatchEnabled is False
    assert settings.expFeatAlignStrength == 1.0
    assert settings.expF0VarMatchDamping == 0.0
    assert settings.expIndexVoicedBoost is True
    assert settings.expPreVtlnEnabled is False
    assert settings.expPreVtlnWarp == 1.25

    settings.expFeatAlignStrength = "-2"
    settings.expF0VarMatchDamping = "0.7"
    settings.expPreVtlnEnabled = "yes"
    settings.expPreVtlnWarp = "0.6"
    stateless = settings.to_dict_stateless()
    assert stateless["expFeatAlignEnabled"] is True
    assert stateless["expFeatAlignStrength"] == 0.0
    assert stateless["expF0VarMatchEnabled"] is False
    assert stateless["expF0VarMatchDamping"] == 0.7
    assert stateless["expIndexVoicedBoost"] is True
    assert stateless["expPreVtlnEnabled"] is True
    assert stateless["expPreVtlnWarp"] == 0.8


def test_map_f0_distribution_variance_matching_modes_and_silence():
    f0 = torch.tensor([0.0, 180.0, 195.0, 220.0, 245.0, 270.0])
    common = dict(
        src_log2_mean=math_log2(220.0),
        src_log2_std=0.35,
        tgt_log2_mean=math_log2(220.0),
        tgt_log2_std=0.12,
    )
    baseline = map_f0_distribution(f0, **common)
    disabled = map_f0_distribution(f0, **common, var_match_enabled=False)
    assert torch.equal(disabled, baseline)

    tightened = map_f0_distribution(f0, **common, var_match_enabled=True, var_match_damping=0.8)
    assert torch.std(torch.log2(tightened[1:])) < torch.std(torch.log2(baseline[1:]))
    assert tightened[0].item() == 0.0

    broad_cfg = {**common, "src_log2_std": 0.12, "tgt_log2_std": 0.35}
    broad_base = map_f0_distribution(f0, **broad_cfg)
    broadened = map_f0_distribution(f0, **broad_cfg, var_match_enabled=True, var_match_damping=0.8)
    assert torch.std(torch.log2(broadened[1:])) > torch.std(torch.log2(broad_base[1:]))

    singing_base = map_f0_distribution(f0, **common, pitch_mode="singing")
    singing_matched = map_f0_distribution(
        f0, **common, pitch_mode="singing", var_match_enabled=True, var_match_damping=1.0
    )
    assert torch.equal(singing_matched, singing_base)


def math_log2(value: float) -> float:
    return torch.log2(torch.tensor(value)).item()


def _alignment_pipeline(index_reconstruct=None):
    pipeline = Pipeline.__new__(Pipeline)
    pipeline.index_reconstruct = index_reconstruct
    pipeline._feat_align_tgt_mean = None
    pipeline._feat_align_tgt_std = None
    pipeline._feat_align_src_mean = None
    pipeline._feat_align_src_var = None
    return pipeline


def test_feature_alignment_moves_voiced_frames_and_preserves_silence_and_shape():
    bank = torch.tensor([[8.0, 18.0], [12.0, 22.0], [10.0, 20.0]])
    pipeline = _alignment_pipeline(bank)
    feats = torch.tensor([[[0.0, 0.0], [1.0, 2.0], [0.0, 0.0], [3.0, 4.0], [0.0, 0.0], [5.0, 6.0]]], dtype=torch.float16)
    pitchf = torch.tensor([[0.0, 0.0, 100.0, 100.0, 0.0, 0.0, 120.0, 120.0, 0.0, 0.0, 130.0, 130.0]])

    initialized = pipeline._apply_feature_alignment(feats, pitchf, 1.0)
    aligned = pipeline._apply_feature_alignment(feats, pitchf, 1.0)
    assert torch.equal(initialized, feats)
    assert aligned.shape == feats.shape
    assert aligned.dtype == feats.dtype
    assert torch.equal(aligned[:, 2:3], feats[:, 2:3])
    assert torch.equal(aligned[:, 4:5], feats[:, 4:5])
    assert aligned[0, 1].float().mean() > feats[0, 1].float().mean()


def test_feature_alignment_passthrough_without_index_or_channel_match():
    feats = torch.randn(1, 4, 3, dtype=torch.float16)
    pitchf = torch.ones(1, 8)
    no_index = _alignment_pipeline()
    mismatch = _alignment_pipeline(torch.randn(5, 2))
    assert no_index._apply_feature_alignment(feats, pitchf, 0.5) is feats
    assert mismatch._apply_feature_alignment(feats, pitchf, 0.5) is feats


def _spectral_centroid(audio: torch.Tensor, n_fft: int = 1024) -> torch.Tensor:
    spectrum = torch.stft(
        audio.float(), n_fft=n_fft, hop_length=256,
        window=torch.hann_window(n_fft), return_complex=True,
    ).abs()
    freqs = torch.linspace(0.0, 1.0, n_fft // 2 + 1)
    weights = spectrum.mean(dim=1)
    return (freqs * weights).sum() / weights.sum().clamp_min(1e-8)


def test_apply_stft_vtln_identity_shape_dtype_finiteness_and_centroid_direction():
    identity = torch.randn(2048, dtype=torch.float64)
    assert apply_stft_vtln(identity, 1.0) is identity

    length = 8192
    t = torch.arange(length, dtype=torch.float32) / 16000.0
    broadband = sum(
        torch.sin(2.0 * torch.pi * frequency * t) / ordinal
        for ordinal, frequency in enumerate(range(200, 5000, 250), start=1)
    )
    harmonic = sum(torch.sin(2.0 * torch.pi * 180.0 * k * t) / k for k in range(1, 18))
    for signal in (broadband, harmonic):
        for warp in (1.15, 0.88):
            result = apply_stft_vtln(signal.to(torch.float64), warp)
            assert result.shape == signal.shape
            assert result.dtype == torch.float64
            assert torch.isfinite(result).all()
    stereo_mono = broadband.reshape(1, -1)
    assert apply_stft_vtln(stereo_mono, 1.15).shape == stereo_mono.shape

    broad_up = apply_stft_vtln(broadband, 1.15)
    broad_down = apply_stft_vtln(broadband, 0.88)
    harmonic_up = apply_stft_vtln(harmonic, 1.15)
    harmonic_down = apply_stft_vtln(harmonic, 0.88)
    assert _spectral_centroid(broad_up) > _spectral_centroid(broadband)
    assert _spectral_centroid(broad_down) < _spectral_centroid(broadband)
    assert _spectral_centroid(harmonic_up) > _spectral_centroid(harmonic)
    assert _spectral_centroid(harmonic_down) < _spectral_centroid(harmonic)


def test_index_voiced_boost_moves_voiced_frames_more_and_preserves_protection():
    bank_target = torch.full((1, 2), 10.0)
    pipe = _alignment_pipeline(bank_target)
    pipe._search_index_with_gate = lambda query, **kwargs: (
        torch.full_like(query, 10.0), torch.ones((query.shape[0], 1), dtype=query.dtype)
    )
    pipe._smooth_index_temporal = lambda delta, *args, **kwargs: delta
    pipe._upscale = lambda feats: feats.repeat_interleave(2, dim=1)

    feats = torch.zeros((1, 4, 2), dtype=torch.float32)
    pitch = torch.zeros((1, 8), dtype=torch.long)
    pitchf = torch.tensor([[120.0, 120.0, 0.0, 0.0, 140.0, 140.0, 0.0, 0.0]])
    conf = torch.tensor([[0.4, 0.4, 0.0, 0.0, 0.4, 0.4, 0.0, 0.0]])
    def run(enabled: bool):
        return pipe._index_and_blend_core(
            feats, torch.zeros(10), pitch, pitchf, conf,
            torch.zeros((4, 2)), torch.zeros((4, 2)),
            torch.tensor(0.4), torch.tensor(0.2), torch.tensor(1.0),
            torch.tensor(0.0), torch.tensor(1.0),
            torch.tensor(1.0 if enabled else 0.0),
            0, 8, 4, True, "cpu",
        )[0]

    baseline = run(False)
    boosted = run(True)
    target = torch.full_like(baseline, 10.0)
    assert torch.linalg.vector_norm(target[0, 0] - boosted[0, 0]) < torch.linalg.vector_norm(
        target[0, 0] - baseline[0, 0]
    )
    assert torch.equal(boosted[:, 2:4], baseline[:, 2:4])
    assert torch.all(baseline[:, 2:4] < 10.0)  # protect still limits unvoiced retrieval
