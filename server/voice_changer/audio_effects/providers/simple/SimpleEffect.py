import math
import logging
from typing import Dict, Any, Optional, Tuple

import numpy as np
import scipy.signal
import torch

from ...AudioEffect import AudioEffect, AudioChannel

logger = logging.getLogger(__name__)
_LOG2 = math.log(2.0)
_EXC_ENV_FLOOR = 10.0 ** (-50.0 / 20.0)


class SimpleEffect(AudioEffect):
    """Simple audio effect implementation using stateful NumPy/SciPy DSP operations."""

    def __init__(self, effect_type: str, channel: AudioChannel, order: int = 0):
        super().__init__(effect_type, channel, order)
        self._sos_cache: Dict[Tuple[Any, ...], np.ndarray] = {}
        self._freqs_cache: Dict[Tuple[int, int], np.ndarray] = {}
        self._init_effect()

    def _init_effect(self):
        """Initialize internal state for the effect."""
        if self.effect_type == "lowpass":
            self._lowpass_zi = None
            self._lowpass_key = None
            self._lowpass_sos = None
        elif self.effect_type == "highpass":
            self._highpass_zi = None
            self._highpass_key = None
            self._highpass_sos = None
        elif self.effect_type == "delay":
            self._delay_buffer_np: Optional[np.ndarray] = None
            self._delay_index = 0
        elif self.effect_type == "exciter":
            self._exc_pre_zi = None
            self._exc_post_zi = None
            self._exc_env = 0.0
            self._exc_u_prev = 0.0
            self._exc_G_prev = None
            self._exc_shaper_key = None
            self._exc_bias, self._exc_tb, self._exc_k = 0.0, 0.0, 1.0
        elif self.effect_type == "deesser":
            self._deesser_bp_zi = None
            self._deesser_lp_zi = None
            self._deesser_hp_zi = None
            self._deesser_gr_db = 0.0
            self._deesser_ref_env = 0.0
            self._deesser_config = None
            self._deesser_prev_sos = None
        elif self.effect_type == "resonanceSuppressor":
            self._res_n_fft = 1024
            self._res_hop = 512
            win_hann = 0.5 * (
                1.0 - np.cos(2.0 * np.pi * np.arange(self._res_n_fft, dtype=np.float32) / self._res_n_fft)
            )
            self._res_win = np.sqrt(win_hann).astype(np.float32)
            self._res_in_buf = np.zeros(self._res_hop, dtype=np.float32)
            self._res_ola_tail = np.zeros(self._res_hop, dtype=np.float32)
            self._res_out_buf = np.zeros(self._res_hop, dtype=np.float32)
            self._res_prev_gains = None
        elif self.effect_type == "noiseExpander":
            self._expander_env = 0.0
        elif self.effect_type == "dynamicEq":
            self._dyneq_bp_zi = None
            self._dyneq_gr_db = 0.0
            self._dyneq_config = None
            self._dyneq_prev_sos = None
        elif self.effect_type == "transientShaper":
            self._ts_sc_zi = None
            self._ts_sc_cfg = None
            self._ts_fast_env = 0.0
            self._ts_slow_env = 0.0
            self._ts_full_env = 0.0
            self._ts_gain_db = 0.0
        elif self.effect_type == "autoTune":
            pass

    def set_parameters(self, parameters: Dict[str, Any]) -> None:
        super().set_parameters(parameters)
        # Preserve runtime DSP state across parameter updates; clear coefficient cache
        self._sos_cache.clear()

    def _get_butter_sos(self, tag: str, cutoff: float, btype: str, sample_rate: int, order: int = 2) -> np.ndarray:
        key = (tag, round(float(cutoff), 2), btype, int(sample_rate), int(order))
        sos = self._sos_cache.get(key)
        if sos is None:
            sos = scipy.signal.butter(order, cutoff, btype, fs=sample_rate, output="sos")
            self._sos_cache[key] = sos
        return sos

    def _get_rbj_bandpass_sos(self, f0: float, q: float, sample_rate: int) -> np.ndarray:
        """Compute RBJ constant-0dB-peak-gain 2nd-order bandpass SOS coefficients."""
        key = ("deess_bp", round(float(f0), 2), round(float(q), 3), int(sample_rate))
        sos = self._sos_cache.get(key)
        if sos is None:
            w0 = 2.0 * math.pi * float(f0) / float(sample_rate)
            alpha = math.sin(w0) / (2.0 * float(q))
            a0 = 1.0 + alpha
            sos = np.array(
                [[alpha / a0, 0.0, -alpha / a0, 1.0, -2.0 * math.cos(w0) / a0, (1.0 - alpha) / a0]],
                dtype=np.float64,
            )
            self._sos_cache[key] = sos
        return sos

    def process_numpy(self, audio_np: np.ndarray, sample_rate: int) -> np.ndarray:
        if not self.enabled or audio_np.size == 0:
            return audio_np

        arr = np.ascontiguousarray(audio_np, dtype=np.float32)
        try:
            if self.effect_type == "gain":
                return self._apply_gain_np(arr)
            elif self.effect_type == "lowpass":
                return self._apply_lowpass_np(arr, sample_rate)
            elif self.effect_type == "highpass":
                return self._apply_highpass_np(arr, sample_rate)
            elif self.effect_type == "delay":
                return self._apply_delay_np(arr, sample_rate)
            elif self.effect_type == "exciter":
                return self._apply_exciter_np(arr, sample_rate)
            elif self.effect_type == "deesser":
                return self._apply_deesser_np(arr, sample_rate)
            elif self.effect_type == "resonanceSuppressor":
                return self._apply_resonance_suppressor_np(arr, sample_rate)
            elif self.effect_type == "noiseExpander":
                return self._apply_noise_expander_np(arr, sample_rate)
            elif self.effect_type == "dynamicEq":
                return self._apply_dynamic_eq_np(arr, sample_rate)
            elif self.effect_type == "transientShaper":
                return self._apply_transient_shaper_np(arr, sample_rate)
            elif self.effect_type == "autoTune":
                return arr
            else:
                return arr
        except Exception as e:
            logger.error(f"Error in {self.effect_type} effect: {e}")
            return audio_np

    def process(self, audio: torch.Tensor, sample_rate: int) -> torch.Tensor:
        if not self.enabled:
            return audio
        if self.effect_type == "gain":
            gain_db = self.parameters.get("gain", 0.0)
            return audio * (10.0 ** (gain_db / 20.0))
        if self.effect_type == "autoTune":
            return audio

        audio_np = audio.detach().cpu().numpy()
        processed = self.process_numpy(audio_np, sample_rate)
        return torch.as_tensor(processed, dtype=audio.dtype, device=audio.device)

    def _apply_gain_np(self, audio_np: np.ndarray) -> np.ndarray:
        gain_db = self.parameters.get("gain", 0.0)
        gain_linear = np.float32(10.0 ** (gain_db / 20.0))
        return audio_np * gain_linear

    def _apply_lowpass_np(self, audio_np: np.ndarray, sample_rate: int) -> np.ndarray:
        cutoff = min(max(float(self.parameters.get("cutoff", 1000.0)), 20.0), sample_rate * 0.48)
        sos = self._get_butter_sos("lp", cutoff, "lowpass", sample_rate)
        key = (round(cutoff, 6), int(sample_rate))
        changed = self._lowpass_zi is not None and self._lowpass_key != key
        old_out = None
        if changed:
            old_out, _ = scipy.signal.sosfilt(self._lowpass_sos, audio_np, zi=self._lowpass_zi.copy())
        if self._lowpass_zi is None or self._lowpass_zi.shape[0] != sos.shape[0] or changed:
            self._lowpass_zi = scipy.signal.sosfilt_zi(sos) * float(audio_np[0])
        if changed:
            new_out, self._lowpass_zi = scipy.signal.sosfilt(sos, audio_np, zi=self._lowpass_zi)
            fade_n = min(64, len(audio_np))
            if fade_n:
                phase = np.linspace(0.0, np.pi / 2.0, fade_n, endpoint=True, dtype=np.float64)
                old_w, new_w = np.cos(phase) ** 2, np.sin(phase) ** 2
                new_out[:fade_n] = old_out[:fade_n] * old_w + new_out[:fade_n] * new_w
            self._lowpass_key, self._lowpass_sos = key, sos
            return np.nan_to_num(new_out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
        if self._lowpass_zi is None or self._lowpass_zi.shape[0] != sos.shape[0]:
            self._lowpass_zi = scipy.signal.sosfilt_zi(sos) * 0.0

        processed, self._lowpass_zi = scipy.signal.sosfilt(sos, audio_np, zi=self._lowpass_zi)
        self._lowpass_key, self._lowpass_sos = key, sos
        processed = np.nan_to_num(processed, nan=0.0, posinf=0.0, neginf=0.0)
        return processed.astype(np.float32, copy=False)

    def _apply_highpass_np(self, audio_np: np.ndarray, sample_rate: int) -> np.ndarray:
        cutoff = min(max(float(self.parameters.get("cutoff", 1000.0)), 20.0), sample_rate * 0.48)
        sos = self._get_butter_sos("hp", cutoff, "highpass", sample_rate)
        key = (round(cutoff, 6), int(sample_rate))
        changed = self._highpass_zi is not None and self._highpass_key != key
        old_out = None
        if changed:
            old_out, _ = scipy.signal.sosfilt(self._highpass_sos, audio_np, zi=self._highpass_zi.copy())
        if self._highpass_zi is None or self._highpass_zi.shape[0] != sos.shape[0] or changed:
            self._highpass_zi = scipy.signal.sosfilt_zi(sos) * float(audio_np[0])
        if changed:
            new_out, self._highpass_zi = scipy.signal.sosfilt(sos, audio_np, zi=self._highpass_zi)
            fade_n = min(64, len(audio_np))
            if fade_n:
                phase = np.linspace(0.0, np.pi / 2.0, fade_n, endpoint=True, dtype=np.float64)
                new_out[:fade_n] = old_out[:fade_n] * (np.cos(phase) ** 2) + new_out[:fade_n] * (np.sin(phase) ** 2)
            self._highpass_key, self._highpass_sos = key, sos
            return np.nan_to_num(new_out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
        if self._highpass_zi is None or self._highpass_zi.shape[0] != sos.shape[0]:
            self._highpass_zi = scipy.signal.sosfilt_zi(sos) * 0.0

        processed, self._highpass_zi = scipy.signal.sosfilt(sos, audio_np, zi=self._highpass_zi)
        self._highpass_key, self._highpass_sos = key, sos
        processed = np.nan_to_num(processed, nan=0.0, posinf=0.0, neginf=0.0)
        return processed.astype(np.float32, copy=False)

    def _apply_delay_np(self, audio_np: np.ndarray, sample_rate: int) -> np.ndarray:
        delay_time = float(self.parameters.get("delayTime", 300.0)) / 1000.0
        feedback = float(self.parameters.get("feedback", 0.3))
        wet_level = float(self.parameters.get("wetLevel", 0.3))

        delay_samples = max(1, int(delay_time * sample_rate))
        if self._delay_buffer_np is None or len(self._delay_buffer_np) != delay_samples:
            self._delay_buffer_np = np.zeros(delay_samples, dtype=np.float32)
            self._delay_index = 0

        buf = self._delay_buffer_np
        n = len(audio_np)
        output = np.empty(n, dtype=np.float32)
        pos = 0

        # Vectorized chunked ring-buffer read/write (supports any delay_samples >= 1)
        while pos < n:
            step = min(n - pos, delay_samples)
            idx = self._delay_index
            first = min(step, delay_samples - idx)

            delayed = np.empty(step, dtype=np.float32)
            delayed[:first] = buf[idx : idx + first]
            if first < step:
                delayed[first:] = buf[: step - first]

            seg = audio_np[pos : pos + step]
            output[pos : pos + step] = seg + wet_level * delayed
            fb_write = seg + feedback * delayed

            buf[idx : idx + first] = fb_write[:first]
            if first < step:
                buf[: step - first] = fb_write[first:]

            self._delay_index = (idx + step) % delay_samples
            pos += step

        return output

    @staticmethod
    def _logcosh(z):
        a = np.abs(z)
        return a + np.log1p(np.exp(-2.0 * a)) - _LOG2

    def _exc_g(self, u):
        return np.tanh(u + self._exc_bias) - self._exc_tb - self._exc_k * u

    def _exc_G(self, u):
        return self._logcosh(u + self._exc_bias) - self._exc_tb * u - 0.5 * self._exc_k * u * u

    def _update_exciter_shaper(self, drive, bias):
        key = (round(drive, 4), round(bias, 4))
        if key == self._exc_shaper_key:
            return
        tb = math.tanh(bias)
        k0 = 1.0 - tb * tb
        theta = np.linspace(0.0, 2.0 * np.pi, 4096, endpoint=False)
        s = np.sin(theta)
        uu = drive * s
        c1 = 2.0 * float(np.mean((np.tanh(uu + bias) - tb - k0 * uu) * s)) / drive
        self._exc_bias, self._exc_tb, self._exc_k = bias, tb, k0 + c1
        self._exc_shaper_key = key
        self._exc_G_prev = None

    def _apply_exciter_np(self, audio_np: np.ndarray, sample_rate: int) -> np.ndarray:
        sr = int(sample_rate)
        frequency = min(max(float(self.parameters.get("frequency", 3000.0)), 20.0), sr * 0.4)
        drive = min(max(float(self.parameters.get("drive", 2.0)), 0.5), 8.0)
        mix = min(max(float(self.parameters.get("mix", 0.3)), 0.0), 2.0)
        if mix <= 1e-6:
            return audio_np
        character = min(max(float(self.parameters.get("character", 0.4)), 0.0), 1.0)
        self._update_exciter_shaper(drive, 0.8 * character)

        upper = min(max(0.25 * sr, 1.5 * frequency), 0.45 * sr)
        pre_key = ("exc_pre", round(frequency, 2), round(upper, 2), sr)
        sos_pre = self._sos_cache.get(pre_key)
        if sos_pre is None:
            sos_pre = np.vstack([
                self._get_butter_sos("exc_hp", frequency, "highpass", sr, order=4),
                self._get_butter_sos("exc_lp", upper, "lowpass", sr, order=2),
            ])
            self._sos_cache[pre_key] = sos_pre
        if self._exc_pre_zi is None or self._exc_pre_zi.shape[0] != sos_pre.shape[0]:
            self._exc_pre_zi = np.zeros((sos_pre.shape[0], 2))
        band, self._exc_pre_zi = scipy.signal.sosfilt(
            sos_pre, audio_np.astype(np.float64), zi=self._exc_pre_zi)

        n = band.shape[0]
        sub_len = max(1, int(round(sr * 0.001)))
        n_subs = -(-n // sub_len)
        abs_b = np.abs(band)
        dt = sub_len / sr
        g_att, g_rel = math.exp(-dt / 0.001), math.exp(-dt / 0.050)
        if float(np.max(abs_b)) < _EXC_ENV_FLOOR * 0.25 and self._exc_env <= _EXC_ENV_FLOOR:
            self._exc_env *= g_rel ** n_subs
            envelope = np.full(n, _EXC_ENV_FLOOR, dtype=np.float64)
        else:
            pad = n_subs * sub_len - n
            if pad:
                abs_b = np.concatenate([abs_b, np.zeros(pad)])
            peaks = abs_b.reshape(n_subs, sub_len).max(axis=1)
            one_m_att = 1.0 - g_att
            one_m_rel = 1.0 - g_rel
            env = self._exc_env
            knots_list = [env]
            for pk in peaks.tolist():
                if pk > env:
                    env = g_att * env + one_m_att * pk
                else:
                    env = g_rel * env + one_m_rel * pk
                knots_list.append(env)
            self._exc_env = env
            knots = np.asarray(knots_list, dtype=np.float64)
            knot_x = np.minimum(np.arange(n_subs + 1, dtype=np.float64) * sub_len, float(n))
            envelope = np.maximum(np.interp(np.arange(n, dtype=np.float64), knot_x, knots), _EXC_ENV_FLOOR)

        u = band * (drive / envelope)
        G = self._exc_G(u)
        G_prev = (self._exc_G(np.array([self._exc_u_prev]))[0]
                  if self._exc_G_prev is None else self._exc_G_prev)
        du = np.empty_like(u)
        du[0] = u[0] - self._exc_u_prev
        du[1:] = u[1:] - u[:-1]
        mid = np.empty_like(u)
        mid[0] = 0.5 * (u[0] + self._exc_u_prev)
        mid[1:] = 0.5 * (u[1:] + u[:-1])
        y = self._exc_g(mid)
        safe = np.abs(du) > 1e-5
        dG = np.empty_like(G)
        dG[0] = G[0] - G_prev
        dG[1:] = G[1:] - G[:-1]
        y[safe] = dG[safe] / du[safe]
        self._exc_u_prev, self._exc_G_prev = float(u[-1]), float(G[-1])

        harmonics = y * (envelope / drive)
        sos_post = self._get_butter_sos("exc_post", frequency, "highpass", sr, order=2)
        if self._exc_post_zi is None or self._exc_post_zi.shape[0] != sos_post.shape[0]:
            self._exc_post_zi = np.zeros((sos_post.shape[0], 2))
        harmonics, self._exc_post_zi = scipy.signal.sosfilt(sos_post, harmonics, zi=self._exc_post_zi)

        out = audio_np + mix * harmonics
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

    @staticmethod
    def _subblock_rms(signal: np.ndarray, sub_len: int) -> Tuple[np.ndarray, np.ndarray]:
        """Compute per-sub-block RMS values and exact sample counts (including trailing partial block)."""
        n = len(signal)
        full_subs = n // sub_len
        if full_subs > 0 and full_subs * sub_len == n:
            rms = np.sqrt(np.mean(signal.reshape(full_subs, sub_len) ** 2, axis=1))
            seg_lens = np.full(full_subs, sub_len, dtype=np.int64)
            return rms, seg_lens
        if full_subs > 0:
            head_rms = np.sqrt(np.mean(signal[: full_subs * sub_len].reshape(full_subs, sub_len) ** 2, axis=1))
            tail_seg = signal[full_subs * sub_len :]
            tail_rms = np.array([math.sqrt(float(np.mean(tail_seg ** 2)))], dtype=np.float64)
            rms = np.concatenate([head_rms, tail_rms])
            seg_lens = np.empty(full_subs + 1, dtype=np.int64)
            seg_lens[:full_subs] = sub_len
            seg_lens[full_subs] = len(tail_seg)
            return rms, seg_lens
        rms = np.array([math.sqrt(float(np.mean(signal ** 2)))], dtype=np.float64)
        seg_lens = np.array([n], dtype=np.int64)
        return rms, seg_lens

    def _apply_deesser_np(self, audio_np: np.ndarray, sample_rate: int) -> np.ndarray:
        """Dynamic Bell / phase-continuous LR4 Split-band De-Esser with spectral-balance gating."""
        sr = max(1, int(sample_rate))
        cutoff = min(max(float(self.parameters.get("cutoff", 5000.0)), 20.0), sr * 0.44)
        threshold_db = float(self.parameters.get("threshold", -30.0))
        ratio = max(1.0, float(self.parameters.get("ratio", 4.0)))
        max_reduction_db = min(max(float(self.parameters.get("maxReduction", 12.0)), 0.0), 24.0)
        mode = str(self.parameters.get("mode", "bell")).lower()
        if mode not in ("bell", "split"):
            mode = "bell"
        q = min(max(float(self.parameters.get("q", 1.0)), 0.5), 4.0)

        x64 = audio_np.astype(np.float64)
        n = len(x64)

        cfg = (mode, round(cutoff, 2), round(q, 3), sr)
        prev_cfg = self._deesser_config
        xfade_len = 0
        if prev_cfg is None or prev_cfg[0] != mode or prev_cfg[3] != sr:
            self._deesser_bp_zi = None
            self._deesser_lp_zi = None
            self._deesser_hp_zi = None
            self._deesser_prev_sos = None
        elif prev_cfg[1] != cfg[1] or prev_cfg[2] != cfg[2]:
            xfade_len = min(n, max(1, int(round(sr * 0.005))))

        if mode == "bell":
            f_lo = cutoff
            f_hi = min(cutoff * 2.0, sr * 0.46)
            f0 = min(math.sqrt(f_lo * f_hi), sr * 0.46)
            sos_bp = self._get_rbj_bandpass_sos(f0, q, sr)
            if xfade_len > 0 and self._deesser_prev_sos is not None and self._deesser_bp_zi is not None:
                old_bp_zi = self._deesser_bp_zi
                self._deesser_bp_zi = np.zeros((sos_bp.shape[0], 2), dtype=np.float64)
                sib_band, self._deesser_bp_zi = scipy.signal.sosfilt(sos_bp, x64, zi=self._deesser_bp_zi)
                old_sib, _ = scipy.signal.sosfilt(self._deesser_prev_sos, x64[:xfade_len], zi=old_bp_zi)
                fade = np.linspace(0.0, 1.0, xfade_len, endpoint=False, dtype=np.float64)
                sib_band[:xfade_len] = (1.0 - fade) * old_sib + fade * sib_band[:xfade_len]
            else:
                if self._deesser_bp_zi is None or self._deesser_bp_zi.shape[0] != sos_bp.shape[0]:
                    self._deesser_bp_zi = np.zeros((sos_bp.shape[0], 2), dtype=np.float64)
                sib_band, self._deesser_bp_zi = scipy.signal.sosfilt(sos_bp, x64, zi=self._deesser_bp_zi)
            ref_band = x64 - sib_band
            self._deesser_prev_sos = sos_bp
        else:
            sos_lp2 = self._get_butter_sos("deess_lp", cutoff, "lowpass", sr)
            sos_hp2 = self._get_butter_sos("deess_hp", cutoff, "highpass", sr)
            sos_lr4_lp = np.vstack([sos_lp2, sos_lp2]).astype(np.float64)
            sos_lr4_hp = np.vstack([sos_hp2, sos_hp2]).astype(np.float64)
            if (
                xfade_len > 0
                and isinstance(self._deesser_prev_sos, tuple)
                and self._deesser_lp_zi is not None
                and self._deesser_hp_zi is not None
            ):
                old_lp_zi = self._deesser_lp_zi
                old_hp_zi = self._deesser_hp_zi
                self._deesser_lp_zi = np.zeros((sos_lr4_lp.shape[0], 2), dtype=np.float64)
                self._deesser_hp_zi = np.zeros((sos_lr4_hp.shape[0], 2), dtype=np.float64)
                low_band, self._deesser_lp_zi = scipy.signal.sosfilt(sos_lr4_lp, x64, zi=self._deesser_lp_zi)
                high_band, self._deesser_hp_zi = scipy.signal.sosfilt(sos_lr4_hp, x64, zi=self._deesser_hp_zi)
                old_sos_lp, old_sos_hp = self._deesser_prev_sos
                old_low, _ = scipy.signal.sosfilt(old_sos_lp, x64[:xfade_len], zi=old_lp_zi)
                old_high, _ = scipy.signal.sosfilt(old_sos_hp, x64[:xfade_len], zi=old_hp_zi)
                fade = np.linspace(0.0, 1.0, xfade_len, endpoint=False, dtype=np.float64)
                low_band[:xfade_len] = (1.0 - fade) * old_low + fade * low_band[:xfade_len]
                high_band[:xfade_len] = (1.0 - fade) * old_high + fade * high_band[:xfade_len]
            else:
                if self._deesser_lp_zi is None or self._deesser_lp_zi.shape[0] != sos_lr4_lp.shape[0]:
                    self._deesser_lp_zi = np.zeros((sos_lr4_lp.shape[0], 2), dtype=np.float64)
                if self._deesser_hp_zi is None or self._deesser_hp_zi.shape[0] != sos_lr4_hp.shape[0]:
                    self._deesser_hp_zi = np.zeros((sos_lr4_hp.shape[0], 2), dtype=np.float64)
                low_band, self._deesser_lp_zi = scipy.signal.sosfilt(sos_lr4_lp, x64, zi=self._deesser_lp_zi)
                high_band, self._deesser_hp_zi = scipy.signal.sosfilt(sos_lr4_hp, x64, zi=self._deesser_hp_zi)
            sib_band = high_band
            ref_band = low_band
            self._deesser_prev_sos = (sos_lr4_lp, sos_lr4_hp)

        self._deesser_config = cfg

        sub_len = max(1, int(round(sr * 0.0005)))
        sib_rms, seg_lens = self._subblock_rms(sib_band, sub_len)
        ref_rms, _ = self._subblock_rms(ref_band, sub_len)

        gr_db = float(self._deesser_gr_db)
        ref_env = float(self._deesser_ref_env)

        n_subs = len(sib_rms)
        gain_knots = np.empty(n_subs + 1, dtype=np.float64)
        gain_knots[0] = gr_db

        knee_db = 6.0
        half_knee = 3.0
        slope = 1.0 - 1.0 / ratio

        sib_db_values = 20.0 * np.log10(sib_rms + 1e-12)
        dt_values = seg_lens.astype(np.float64) / float(sr)
        ref_attack = np.exp(-dt_values / 0.005)
        ref_release = np.exp(-dt_values / 0.040)
        gr_attack = np.exp(-dt_values / 0.0008)
        gr_release = np.exp(-dt_values / 0.035)
        for i, (dt_i, ref_r, sib_db) in enumerate(zip(dt_values.tolist(), ref_rms.tolist(), sib_db_values.tolist())):
            c_ref = float(ref_attack[i] if ref_r > ref_env else ref_release[i])
            ref_env = c_ref * ref_env + (1.0 - c_ref) * ref_r
            ref_db = 20.0 * math.log10(ref_env + 1e-12)
            eff_sib_db = sib_db - max(0.0, ref_db - sib_db - 10.0)
            over = eff_sib_db - threshold_db
            if over <= -half_knee:
                target_gr_db = 0.0
            elif over < half_knee:
                target_gr_db = -slope * ((over + half_knee) ** 2) / (2.0 * knee_db)
            else:
                target_gr_db = -slope * over
            target_gr_db = max(target_gr_db, -max_reduction_db)
            c = float(gr_attack[i] if target_gr_db < gr_db else gr_release[i])
            gr_db = c * gr_db + (1.0 - c) * target_gr_db
            gain_knots[i + 1] = gr_db

        gain_knots[:] = 10.0 ** (gain_knots / 20.0)

        self._deesser_gr_db = gr_db
        self._deesser_ref_env = ref_env

        if mode == "bell":
            if np.all(gain_knots >= 1.0 - 1e-7):
                return audio_np
            knot_x = np.arange(n_subs + 1, dtype=np.float64) * sub_len if np.all(seg_lens == sub_len) else np.concatenate(([0.0], np.cumsum(seg_lens, dtype=np.float64)))
            gain_curve = np.interp(np.arange(n, dtype=np.float64), knot_x, gain_knots)
            processed = x64 + (gain_curve - 1.0) * sib_band
        else:
            if np.all(gain_knots >= 1.0 - 1e-7):
                processed = low_band + high_band
            else:
                knot_x = np.arange(n_subs + 1, dtype=np.float64) * sub_len if np.all(seg_lens == sub_len) else np.concatenate(([0.0], np.cumsum(seg_lens, dtype=np.float64)))
                gain_curve = np.interp(np.arange(n, dtype=np.float64), knot_x, gain_knots)
                processed = low_band + high_band * gain_curve

        processed = np.nan_to_num(processed, nan=0.0, posinf=0.0, neginf=0.0)
        return processed.astype(np.float32, copy=False)

    def _apply_resonance_suppressor_np(self, audio_np: np.ndarray, sample_rate: int) -> np.ndarray:
        """Apply Dynamic Resonance Suppressor using stateful 50%-overlap Hann-windowed OLA."""
        threshold = float(self.parameters.get("threshold", 6.0))
        amount = float(self.parameters.get("amount", 0.6))
        freq_range = self.parameters.get("frequencyRange", "mid-high")

        n_in = len(audio_np)
        n_fft = self._res_n_fft
        hop = self._res_hop
        win = self._res_win

        freq_key = (n_fft, int(sample_rate))
        freqs = self._freqs_cache.get(freq_key)
        if freqs is None:
            freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
            self._freqs_cache[freq_key] = freqs

        n_freqs = len(freqs)
        mask_key = (freq_key, str(freq_range))
        mask = self._freqs_cache.get(mask_key)
        if mask is None:
            if freq_range == "mid-high":
                mask = (freqs >= 1000.0) & (freqs <= 8000.0)
            elif freq_range == "whistle":
                mask = (freqs >= 2500.0) & (freqs <= 5000.0)
            elif freq_range == "high":
                mask = freqs >= 4000.0
            else:
                mask = np.ones(n_freqs, dtype=bool)
            self._freqs_cache[mask_key] = mask
        combined = np.concatenate((self._res_in_buf, audio_np))
        n_frames = max(0, (len(combined) - n_fft) // hop + 1)
        if n_frames:
            frames = np.lib.stride_tricks.sliding_window_view(combined, n_fft)[::hop][:n_frames]
            coeffs = np.fft.rfft(frames * win, axis=1)
            mag = np.abs(coeffs)
            # Edge replication plus cumulative sums reproduces the centered 25-bin mean.
            padded = np.pad(mag, ((0, 0), (12, 12)), mode="edge")
            cs = np.pad(np.cumsum(padded, axis=1), ((0, 0), (1, 0)))
            smoothed = np.maximum((cs[:, 25:] - cs[:, :-25]) / 25.0, 1e-5)
            ratio = mag / smoothed
            gains = np.ones((n_frames, n_freqs), dtype=np.float32)
            exceeded = (ratio > threshold) & mask[None, :]
            gains[exceeded] = 1.0 - amount * (1.0 - threshold / ratio[exceeded])
            if self._res_prev_gains is not None and len(self._res_prev_gains) == n_freqs:
                gains, _ = scipy.signal.lfilter(
                    [0.6], [1.0, -0.4], gains, axis=0,
                    zi=(0.4 * self._res_prev_gains)[None, :],
                )
            elif n_frames > 1:
                gains[1:], _ = scipy.signal.lfilter(
                    [0.6], [1.0, -0.4], gains[1:], axis=0,
                    zi=(0.4 * gains[0])[None, :],
                )
            self._res_prev_gains = gains[-1].copy()
            coeffs *= gains
            synth = np.fft.irfft(coeffs, n=n_fft, axis=1).astype(np.float32) * win
            hop_out = synth[:, :hop].copy()
            hop_out[0] += self._res_ola_tail
            if n_frames > 1:
                hop_out[1:] += synth[:-1, hop:]
            self._res_ola_tail = synth[-1, hop:].copy()
            self._res_out_buf = np.concatenate((self._res_out_buf, hop_out.reshape(-1)))
        self._res_in_buf = combined[n_frames * hop:].copy()

        out = self._res_out_buf[:n_in].copy()
        self._res_out_buf = self._res_out_buf[n_in:]
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

    def _apply_noise_expander_np(self, audio_np: np.ndarray, sample_rate: int) -> np.ndarray:
        """Apply smooth downward expander using 1ms sub-block envelope tracking + linear interpolation."""
        threshold_db = float(self.parameters.get("threshold", -35.0))
        ratio = float(self.parameters.get("ratio", 2.0))
        attack_ms = max(float(self.parameters.get("attack", 5.0)), 0.1)
        release_ms = max(float(self.parameters.get("release", 150.0)), 1.0)

        n = len(audio_np)
        sub_len = max(1, int(round(sample_rate * 0.001)))
        abs_x = np.abs(audio_np)

        full_subs = n // sub_len
        sub_peaks = []
        if full_subs > 0:
            sub_peaks.append(abs_x[: full_subs * sub_len].reshape(full_subs, sub_len).max(axis=1))
        if full_subs * sub_len < n:
            sub_peaks.append(np.array([abs_x[full_subs * sub_len :].max()], dtype=np.float32))
        peaks = np.concatenate(sub_peaks) if len(sub_peaks) > 1 else sub_peaks[0]

        dt_sub = sub_len / float(sample_rate)
        g_attack = math.exp(-dt_sub / (attack_ms / 1000.0))
        g_release = math.exp(-dt_sub / (release_ms / 1000.0))

        curr_env = float(getattr(self, "_expander_env", 0.0))
        n_subs = len(peaks)
        one_m_att = 1.0 - g_attack
        one_m_rel = 1.0 - g_release
        env_list = [curr_env]
        for val in peaks.tolist():
            if val > curr_env:
                curr_env = g_attack * curr_env + one_m_att * val
            else:
                curr_env = g_release * curr_env + one_m_rel * val
            env_list.append(curr_env)
        env_knots = np.asarray(env_list, dtype=np.float32)
        self._expander_env = curr_env

        # Build sample positions for knot interpolation so sample 0 starts from previous block's tail
        knot_x = np.arange(n_subs + 1, dtype=np.float32) * sub_len
        if full_subs * sub_len < n:
            knot_x[-1] = float(n)

        sample_x = np.arange(n, dtype=np.float32)
        envelope = np.interp(sample_x, knot_x, env_knots).astype(np.float32)

        envelope_db = 20.0 * np.log10(envelope + 1e-6)
        gain_db = np.zeros_like(envelope_db)
        below = envelope_db < threshold_db
        if np.any(below):
            gain_db[below] = (envelope_db[below] - threshold_db) * (ratio - 1.0)
        gain_db = np.maximum(gain_db, -60.0)

        gain_linear = (10.0 ** (gain_db / 20.0)).astype(np.float32)
        processed = audio_np * gain_linear
        processed = np.nan_to_num(processed, nan=0.0, posinf=0.0, neginf=0.0)
        return processed.astype(np.float32, copy=False)

    def _apply_dynamic_eq_np(self, audio_np: np.ndarray, sample_rate: int) -> np.ndarray:
        """Zero-latency single-band dynamic bell EQ targeting synthetic resonances."""
        sr = max(1, int(sample_rate))
        frequency = min(max(float(self.parameters.get("frequency", 3500.0)), 20.0), sr * 0.46)
        q = min(max(float(self.parameters.get("q", 2.0)), 0.5), 8.0)
        threshold_db = float(self.parameters.get("threshold", -24.0))
        ratio = max(1.0, float(self.parameters.get("ratio", 3.0)))
        max_reduction_db = min(max(float(self.parameters.get("maxReduction", 4.5)), 0.0), 24.0)
        attack_s = max(0.0002, float(self.parameters.get("attack", 2.0)) / 1000.0)
        release_s = max(0.005, float(self.parameters.get("release", 75.0)) / 1000.0)

        if max_reduction_db <= 1e-6 or ratio <= 1.0 + 1e-6:
            return audio_np

        x64 = audio_np.astype(np.float64)
        n = len(x64)

        cfg = (round(frequency, 2), round(q, 3), sr)
        prev_cfg = self._dyneq_config
        xfade_len = 0
        if prev_cfg is None or prev_cfg[2] != sr:
            self._dyneq_bp_zi = None
            self._dyneq_prev_sos = None
        elif prev_cfg[0] != cfg[0] or prev_cfg[1] != cfg[1]:
            xfade_len = min(n, max(1, int(round(sr * 0.005))))

        sos_bp = self._get_rbj_bandpass_sos(frequency, q, sr)
        if xfade_len > 0 and self._dyneq_prev_sos is not None and self._dyneq_bp_zi is not None:
            old_bp_zi = self._dyneq_bp_zi
            self._dyneq_bp_zi = np.zeros((sos_bp.shape[0], 2), dtype=np.float64)
            band, self._dyneq_bp_zi = scipy.signal.sosfilt(sos_bp, x64, zi=self._dyneq_bp_zi)
            old_band, _ = scipy.signal.sosfilt(self._dyneq_prev_sos, x64[:xfade_len], zi=old_bp_zi)
            fade = np.linspace(0.0, 1.0, xfade_len, endpoint=False, dtype=np.float64)
            band[:xfade_len] = (1.0 - fade) * old_band + fade * band[:xfade_len]
        else:
            if self._dyneq_bp_zi is None or self._dyneq_bp_zi.shape[0] != sos_bp.shape[0]:
                self._dyneq_bp_zi = np.zeros((sos_bp.shape[0], 2), dtype=np.float64)
            band, self._dyneq_bp_zi = scipy.signal.sosfilt(sos_bp, x64, zi=self._dyneq_bp_zi)
        self._dyneq_prev_sos = sos_bp
        self._dyneq_config = cfg

        sub_len = max(1, int(round(sr * 0.0005)))
        band_rms, seg_lens = self._subblock_rms(band, sub_len)

        gr_db = float(self._dyneq_gr_db)
        n_subs = len(band_rms)
        gain_knots = np.empty(n_subs + 1, dtype=np.float64)
        gain_knots[0] = gr_db

        knee_db = 6.0
        half_knee = 3.0
        slope = 1.0 - 1.0 / ratio

        band_db = 20.0 * np.log10(band_rms + 1e-12)
        over_values = band_db - threshold_db
        target_values = np.where(over_values <= -half_knee, 0.0,
                                 np.where(over_values < half_knee,
                                          -slope * ((over_values + half_knee) ** 2) / (2.0 * knee_db),
                                          -slope * over_values))
        target_values = np.maximum(target_values, -max_reduction_db)
        dt_values = seg_lens.astype(np.float64) / float(sr)
        attack_coeff = np.exp(-dt_values / attack_s)
        release_coeff = np.exp(-dt_values / release_s)
        for i, (dt_i, target_gr_db) in enumerate(zip(dt_values.tolist(), target_values.tolist())):
            c = float(attack_coeff[i] if target_gr_db < gr_db else release_coeff[i])
            gr_db = c * gr_db + (1.0 - c) * target_gr_db
            gain_knots[i + 1] = gr_db

        gain_knots[:] = 10.0 ** (gain_knots / 20.0)

        self._dyneq_gr_db = gr_db

        if np.all(gain_knots >= 1.0 - 1e-7):
            return audio_np

        knot_x = np.arange(n_subs + 1, dtype=np.float64) * sub_len if np.all(seg_lens == sub_len) else np.concatenate(([0.0], np.cumsum(seg_lens, dtype=np.float64)))
        gain_curve = np.interp(np.arange(n, dtype=np.float64), knot_x, gain_knots)
        processed = x64 + (gain_curve - 1.0) * band
        processed = np.nan_to_num(processed, nan=0.0, posinf=0.0, neginf=0.0)
        return processed.astype(np.float32, copy=False)

    def _apply_transient_shaper_np(self, audio_np: np.ndarray, sample_rate: int) -> np.ndarray:
        """Zero-latency dual-envelope transient shaper to restore vocoder-smoothed consonants."""
        sr = max(1, int(sample_rate))
        attack_db = min(max(float(self.parameters.get("attack", 2.5)), -12.0), 12.0)
        sustain_db = min(max(float(self.parameters.get("sustain", 0.0)), -12.0), 6.0)
        sensitivity = min(max(float(self.parameters.get("sensitivity", 1.5)), 0.5), 3.0)
        sidechain_hpf = min(max(float(self.parameters.get("sidechainHpf", 1200.0)), 20.0), sr * 0.44)

        if abs(attack_db) < 1e-4 and abs(sustain_db) < 1e-4:
            return audio_np

        x64 = audio_np.astype(np.float64)
        n = len(x64)

        sc_cfg = (round(sidechain_hpf, 1), sr)
        if self._ts_sc_cfg != sc_cfg:
            self._ts_sc_zi = None
            self._ts_sc_cfg = sc_cfg

        use_sc_hpf = sidechain_hpf > 25.0
        if use_sc_hpf:
            sos_sc = self._get_butter_sos("ts_sc_hp", sidechain_hpf, "highpass", sr, order=4)
            if self._ts_sc_zi is None or self._ts_sc_zi.shape[0] != sos_sc.shape[0]:
                self._ts_sc_zi = np.zeros((sos_sc.shape[0], 2), dtype=np.float64)
            sc, self._ts_sc_zi = scipy.signal.sosfilt(sos_sc, x64, zi=self._ts_sc_zi)
        else:
            sc = x64

        sub_len = max(1, int(round(sr * 0.0005)))
        sc_rms, seg_lens = self._subblock_rms(sc, sub_len)
        full_rms, _ = self._subblock_rms(x64, sub_len) if use_sc_hpf else (sc_rms, seg_lens)

        fast_env = float(self._ts_fast_env)
        slow_env = float(self._ts_slow_env)
        full_env = float(self._ts_full_env)
        gain_db = float(self._ts_gain_db)

        n_subs = len(sc_rms)
        gain_knots = np.empty(n_subs + 1, dtype=np.float64)
        gain_knots[0] = gain_db

        floor_val = 1e-3
        dt_values = seg_lens.astype(np.float64) / float(sr)
        c_fast_att = np.exp(-dt_values / 0.001)
        c_fast_rel = np.exp(-dt_values / 0.015)
        c_slow_att = np.exp(-dt_values / 0.025)
        c_slow_rel = np.exp(-dt_values / 0.080)
        c_gain_att = np.exp(-dt_values / 0.001)
        c_gain_rel = np.exp(-dt_values / 0.020)
        for i, (r, full_r) in enumerate(zip(sc_rms.tolist(), full_rms.tolist())):
            c_fast = float(c_fast_att[i] if r > fast_env else c_fast_rel[i])
            fast_env = c_fast * fast_env + (1.0 - c_fast) * r

            c_full = float(c_fast_att[i] if full_r > full_env else c_fast_rel[i])
            full_env = c_full * full_env + (1.0 - c_full) * full_r

            c_slow = float(c_slow_att[i] if r > slow_env else c_slow_rel[i])
            slow_env = c_slow * slow_env + (1.0 - c_slow) * r

            fast_db = 20.0 * math.log10(max(fast_env, floor_val))
            slow_db = 20.0 * math.log10(max(slow_env, floor_val))
            diff_db = fast_db - slow_db

            if fast_env <= floor_val * 1.5:
                att_amt = 0.0
                sus_amt = 0.0
            else:
                att_amt = math.tanh((max(0.0, diff_db) * sensitivity) / 12.0)
                if use_sc_hpf:
                    sc_ratio = fast_env / (full_env + 1e-12)
                    hf_weight = min(1.0, max(0.0, (sc_ratio - 0.05) / 0.20))
                    att_amt *= hf_weight
                level_gate = min(1.0, max(0.0, (slow_db + 55.0) / 15.0))
                sus_amt = max(0.0, 1.0 - att_amt) * level_gate

            target_gain_db = attack_db * att_amt + sustain_db * sus_amt
            c_gain = float(c_gain_att[i] if abs(target_gain_db) > abs(gain_db) else c_gain_rel[i])
            gain_db = c_gain * gain_db + (1.0 - c_gain) * target_gain_db
            gain_knots[i + 1] = gain_db

        self._ts_fast_env = fast_env
        self._ts_slow_env = slow_env
        self._ts_full_env = full_env
        self._ts_gain_db = gain_db

        gain_knots[:] = 10.0 ** (gain_knots / 20.0)

        knot_x = np.arange(n_subs + 1, dtype=np.float64) * sub_len if np.all(seg_lens == sub_len) else np.concatenate(([0.0], np.cumsum(seg_lens, dtype=np.float64)))
        gain_curve = np.interp(np.arange(n, dtype=np.float64), knot_x, gain_knots)
        processed = x64 * gain_curve
        processed = np.nan_to_num(processed, nan=0.0, posinf=0.0, neginf=0.0)
        return processed.astype(np.float32, copy=False)
