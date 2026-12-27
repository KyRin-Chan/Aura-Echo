import math
from typing import Optional
import numpy as np
import torch
import torch.nn.functional as F

from const import PitchExtractorType
from voice_changer.common.FCPE import spawn_infer_model_from_pt
from voice_changer.common.MelExtractorFcpe import Wav2MelModule
from voice_changer.common.deviceManager.DeviceManager import DeviceManager
from voice_changer.common.rmvpe.rmvpe import RMVPE
from voice_changer.pitch_extractor.PitchExtractor import PitchExtractor

_TAIL_RAMP_NP = np.array([1.05, 1.12, 1.20, 1.30], dtype=np.float32)


class RMVPEFcpePitchExtractor(PitchExtractor):
    """Hybrid pitch extractor combining RMVPE/HPA-RMVPE and FCPE via calibrated confidence fusion and causal continuity arbitration."""

    def __init__(self, rmvpe_file: str, fcpe_file: str, use_hpa: bool = False):
        super().__init__()
        self.use_hpa = use_hpa
        self.primary_backup = use_hpa
        self.type: PitchExtractorType = "hpa_rmvpe_fcpe" if use_hpa else "rmvpe_fcpe"

        device_manager = DeviceManager.get_instance()
        self.device = device_manager.device
        self.rmvpe_threshold = 0.032
        self.fcpe_threshold = 0.006
        self.rmvpe_sustain_threshold = 0.024
        self.fcpe_sustain_threshold = 0.005
        self._last_voiced_cent: float = 0.0

        self.rmvpe = RMVPE(
            model_path=rmvpe_file,
            is_half=device_manager.use_fp16(),
            use_jit_compile=False if use_hpa else device_manager.use_jit_compile(),
            device=self.device,
            dtype=device_manager.get_torch_dtype(),
            hpa=use_hpa,
            amp_dtype=device_manager.get_amp_dtype(),
        )

        # NOTE: FCPE doesn't behave correctly in FP16 mode.
        self.fcpe = spawn_infer_model_from_pt(
            fcpe_file, False, self.device, bundled_model=True
        )
        self.fcpe_mel_extractor = Wav2MelModule(
            sr=16000,
            n_mels=128,
            n_fft=1024,
            win_size=1024,
            hop_length=160,
            fmin=0,
            fmax=8000,
            clip_val=1e-05,
            is_half=False,
        ).to(self.device)

        if self.device.type == "cuda":
            _, greatest_p = torch.cuda.Stream.priority_range()
            self._fcpe_stream: Optional[torch.cuda.Stream] = torch.cuda.Stream(
                device=self.device, priority=greatest_p
            )
        else:
            self._fcpe_stream = None

    def reset(self) -> None:
        """Reset cross-chunk F0 continuity state."""
        self._last_voiced_cent = 0.0

    @staticmethod
    def _calibrate_confidence(
        conf: torch.Tensor, threshold: float, scale_k: float
    ) -> torch.Tensor:
        """Map raw model confidence above threshold onto a calibrated [0, 1] scale."""
        above = torch.clamp(conf - threshold, min=0.0)
        return above / (above + scale_k + 1e-6)

    @staticmethod
    def _calibrate_confidence_np(
        conf: np.ndarray, threshold: float, scale_k: float
    ) -> np.ndarray:
        """NumPy equivalent of _calibrate_confidence operating on CPU buffers."""
        above = np.maximum(conf - np.float32(threshold), np.float32(0.0))
        return above / (above + np.float32(scale_k + 1e-6))

    @staticmethod
    def _arbitrate_primary_backup(
        T: int,
        hist_end: int,
        initial_prev_cent: float,
        v1_high_l: list[bool],
        v2_high_l: list[bool],
        v1_low_l: list[bool],
        v2_low_l: list[bool],
        cent1_l: list[float],
        cent2_l: list[float],
        diff_l: list[float],
        s1_l: list[float],
        s2_l: list[float],
        cent_tail_blend_l: list[float],
        start_prev_cent: Optional[float] = None,
        start_unvoiced_run: Optional[int] = None,
        allow_hist_seed: bool = True,
    ) -> tuple[list[float], list[bool], list[bool]]:
        """HPA-RMVPE primary / FCPE backup causal arbitration."""
        cent_out_l = [0.0] * T
        voiced_out_l = [False] * T
        used_backup_l = [False] * T

        if start_prev_cent is not None:
            prev_cent = float(start_prev_cent)
            unvoiced_run = (
                int(start_unvoiced_run)
                if start_unvoiced_run is not None
                else (0 if prev_cent > 0.0 else 4)
            )
        else:
            prev_cent = float(initial_prev_cent) if (hist_end == 0 and initial_prev_cent > 0.0) else 0.0
            unvoiced_run = 0 if prev_cent > 0.0 else 4
        tail_start = max(0, T - 4)

        for t in range(T):
            if allow_hist_seed and t == hist_end and hist_end > 0 and hist_end <= 2 and prev_cent == 0.0 and initial_prev_cent > 0.0:
                prev_cent = float(initial_prev_cent)
                unvoiced_run = 0

            is_tail = t >= tail_start

            if v1_high_l[t] and v2_high_l[t]:
                if diff_l[t] <= 50.0:
                    c_val = cent_tail_blend_l[t] if is_tail else cent1_l[t]
                    used_backup = False
                elif (
                    prev_cent > 0.0
                    and abs(cent1_l[t] - prev_cent) > 250.0
                    and abs(cent2_l[t] - prev_cent) <= 180.0
                    and s2_l[t] >= 0.35
                ):
                    c_val = cent2_l[t]
                    used_backup = True
                else:
                    c_val = cent1_l[t]
                    used_backup = False
                cent_out_l[t] = c_val
                voiced_out_l[t] = True
                used_backup_l[t] = used_backup
                prev_cent = c_val
                unvoiced_run = 0
                continue

            if v1_high_l[t]:
                c_val = cent1_l[t]
                cent_out_l[t] = c_val
                voiced_out_l[t] = True
                prev_cent = c_val
                unvoiced_run = 0
                continue

            if v2_high_l[t]:
                if v1_low_l[t] and diff_l[t] <= 50.0:
                    c_val = cent1_l[t]
                    cent_out_l[t] = c_val
                    voiced_out_l[t] = True
                    prev_cent = c_val
                    unvoiced_run = 0
                elif prev_cent > 0.0 and unvoiced_run <= 2:
                    max_diff = 220.0 if is_tail else 160.0
                    min_s2 = 0.25 if is_tail else 0.45
                    if abs(cent2_l[t] - prev_cent) <= max_diff and s2_l[t] >= min_s2:
                        c_val = cent2_l[t]
                        cent_out_l[t] = c_val
                        voiced_out_l[t] = True
                        used_backup_l[t] = True
                        prev_cent = c_val
                        unvoiced_run = 0
                    else:
                        unvoiced_run += 1
                        if unvoiced_run > 3:
                            prev_cent = 0.0
                else:
                    unvoiced_run += 1
                    if unvoiced_run > 3:
                        prev_cent = 0.0
                continue

            if v1_low_l[t] or v2_low_l[t]:
                accepted = False
                c_cand = 0.0
                used_backup = False
                if prev_cent > 0.0 and unvoiced_run <= 2:
                    if v1_low_l[t] and abs(cent1_l[t] - prev_cent) <= 180.0 and s1_l[t] >= 0.035:
                        c_cand = cent1_l[t]
                        accepted = True
                    elif is_tail and v2_low_l[t] and abs(cent2_l[t] - prev_cent) <= 160.0 and s2_l[t] >= 0.10:
                        c_cand = cent2_l[t]
                        accepted = True
                        used_backup = True
                if accepted:
                    cent_out_l[t] = c_cand
                    voiced_out_l[t] = True
                    used_backup_l[t] = used_backup
                    prev_cent = c_cand
                    unvoiced_run = 0
                else:
                    unvoiced_run += 1
                    if unvoiced_run > 3:
                        prev_cent = 0.0
                continue

            unvoiced_run += 1
            if unvoiced_run > 3:
                prev_cent = 0.0

        return cent_out_l, voiced_out_l, used_backup_l

    @classmethod
    def _fuse_predictions_with_conf_np(
        cls,
        f0_rmvpe: torch.Tensor,
        conf_rmvpe: torch.Tensor,
        f0_fcpe: torch.Tensor,
        conf_fcpe: torch.Tensor,
        rmvpe_threshold: float = 0.032,
        fcpe_threshold: float = 0.006,
        rmvpe_sustain_threshold: float = 0.020,
        fcpe_sustain_threshold: float = 0.004,
        initial_prev_cent: float = 0.0,
        hop_frames: Optional[int] = None,
        tail_frames: int = 0,
        primary_backup: bool = False,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """Fuse RMVPE and FCPE F0/confidence predictions using a single batched D2H copy."""
        f1 = f0_rmvpe.reshape(-1).float()
        c1 = conf_rmvpe.reshape(-1).float()
        f2 = f0_fcpe.reshape(-1).float()
        c2 = conf_fcpe.reshape(-1).float()

        T = f1.shape[0]
        if T == 0:
            empty = np.empty(0, dtype=np.float32)
            return empty, 0.0, empty

        if f2.shape[0] > T:
            f2 = f2[:T]
            c2 = c2[:T]
        elif f2.shape[0] < T:
            pad_len = T - f2.shape[0]
            if f2.numel() > 0:
                f2 = F.pad(f2.unsqueeze(0), (0, pad_len), mode="replicate").squeeze(0)
                c2 = F.pad(c2.unsqueeze(0), (0, pad_len), mode="replicate").squeeze(0)
            else:
                f2 = torch.zeros_like(f1)
                c2 = torch.zeros_like(c1)

        # Pack all 4 aligned 1D tensors into a single D2H transfer (eliminates per-tensor syncs)
        packed = torch.stack((f1, c1, f2, c2), dim=0).detach().cpu().numpy()
        f1_np, c1_np, f2_np, c2_np = packed[0], packed[1], packed[2], packed[3]

        # Calibrate relative to sustain thresholds so sustain-band frames retain positive weights
        s1 = cls._calibrate_confidence_np(c1_np, rmvpe_sustain_threshold, 0.08)
        s2 = cls._calibrate_confidence_np(c2_np, fcpe_sustain_threshold, 0.035)

        tail_len = min(4, T)
        if not primary_backup and tail_len > 0:
            # Gently boost FCPE on the rightmost 4 frames (40ms) where RMVPE's backward BiGRU lacks future context
            s2 = s2.copy()
            s2[-tail_len:] = np.minimum(s2[-tail_len:] * _TAIL_RAMP_NP[-tail_len:], np.float32(1.0))

        v1_high = (f1_np > 0.0) & (c1_np >= rmvpe_threshold)
        v2_high = (f2_np > 0.0) & (c2_np >= fcpe_threshold)
        v1_low = (f1_np > 0.0) & (c1_np >= rmvpe_sustain_threshold)
        v2_low = (f2_np > 0.0) & (c2_np >= fcpe_sustain_threshold)
        both_high = v1_high & v2_high

        cent1 = np.where(
            v1_low,
            np.float32(1200.0) * np.log2(np.maximum(f1_np, np.float32(10.0)) / np.float32(10.0)),
            np.float32(0.0),
        )
        cent2 = np.where(
            v2_low,
            np.float32(1200.0) * np.log2(np.maximum(f2_np, np.float32(10.0)) / np.float32(10.0)),
            np.float32(0.0),
        )
        diff_cents = np.abs(cent1 - cent2)

        w_sum = np.maximum(s1 + s2, np.float32(1e-6))
        cent_fused = (s1 * cent1 + s2 * cent2) / w_sum
        cent_tail_blend = (
            (np.float32(0.75) * s1 * cent1 + np.float32(0.25) * s2 * cent2)
            / np.maximum(np.float32(0.75) * s1 + np.float32(0.25) * s2, np.float32(1e-6))
        )

        # Only apply previous-chunk tail cent at t=0 when the entire input is contiguous new frames.
        # When hop_frames < T, t=0 lies ~200-300ms in the past; let the prefix propagate real past pitch forward.
        hist_end = (T - hop_frames) if (hop_frames is not None and 0 < hop_frames < T) else 0
        seed_at_start = float(initial_prev_cent) if (hist_end == 0 and initial_prev_cent > 0.0) else 0.0

        need_arb = (both_high & (diff_cents > 50.0)) | (v1_low ^ v2_low) | ((v1_low | v2_low) & ~both_high)
        if not bool(np.any(need_arb)):
            if primary_backup:
                cent_fast = cent1.copy()
                conf_fast = s1.copy()
                if tail_len > 0:
                    cent_fast[-tail_len:] = cent_tail_blend[-tail_len:]
                    conf_fast[-tail_len:] = np.maximum(
                        s1[-tail_len:], np.float32(0.5) * s2[-tail_len:]
                    )
                f0_np = np.where(
                    both_high,
                    np.float32(10.0) * np.power(np.float32(2.0), cent_fast / np.float32(1200.0)),
                    np.float32(0.0),
                ).astype(np.float32, copy=False)
                conf_np = np.where(
                    f0_np > np.float32(0.0),
                    np.clip(conf_fast, np.float32(0.0), np.float32(1.0)),
                    np.float32(0.0),
                ).astype(np.float32, copy=False)
            else:
                f0_np = np.where(
                    both_high,
                    np.float32(10.0) * np.power(np.float32(2.0), cent_fused / np.float32(1200.0)),
                    np.float32(0.0),
                ).astype(np.float32, copy=False)
                conf_np = np.where(
                    f0_np > np.float32(0.0),
                    np.clip(np.maximum(s1, s2), np.float32(0.0), np.float32(1.0)),
                    np.float32(0.0),
                ).astype(np.float32, copy=False)
        else:
            first_arb = int(np.argmax(need_arb))
            can_skip_prefix = first_arb > 0 and not (0 < hist_end <= 2 and first_arb > hist_end)
            start_t = first_arb if can_skip_prefix else 0
            tail_start = max(0, T - 4)

            if primary_backup:
                if start_t > 0:
                    cent_pre = np.where(both_high[:start_t], cent1[:start_t], np.float32(0.0))
                    if start_t > tail_start:
                        ts = max(0, tail_start)
                        cent_pre[ts:start_t] = np.where(
                            both_high[ts:start_t], cent_tail_blend[ts:start_t], np.float32(0.0)
                        )
                    voiced_pre = both_high[:start_t]
                    v_idx = np.flatnonzero(voiced_pre)
                    if v_idx.size > 0:
                        last_v = int(v_idx[-1])
                        prefix_unvoiced = (start_t - 1) - last_v
                        prefix_prev_cent = 0.0 if prefix_unvoiced > 3 else float(cent_pre[last_v])
                    else:
                        prefix_unvoiced = (0 if seed_at_start > 0.0 else 4) + start_t
                        prefix_prev_cent = seed_at_start if prefix_unvoiced <= 3 else 0.0

                    cent_rem, voiced_rem, used_rem = cls._arbitrate_primary_backup(
                        T=T - start_t,
                        hist_end=hist_end - start_t if hist_end > start_t else 0,
                        initial_prev_cent=initial_prev_cent,
                        v1_high_l=v1_high[start_t:].tolist(),
                        v2_high_l=v2_high[start_t:].tolist(),
                        v1_low_l=v1_low[start_t:].tolist(),
                        v2_low_l=v2_low[start_t:].tolist(),
                        cent1_l=cent1[start_t:].tolist(),
                        cent2_l=cent2[start_t:].tolist(),
                        diff_l=diff_cents[start_t:].tolist(),
                        s1_l=s1[start_t:].tolist(),
                        s2_l=s2[start_t:].tolist(),
                        cent_tail_blend_l=cent_tail_blend[start_t:].tolist(),
                        start_prev_cent=prefix_prev_cent,
                        start_unvoiced_run=prefix_unvoiced,
                        allow_hist_seed=(0 < hist_end <= 2),
                    )
                    cent_final = np.concatenate((cent_pre.astype(np.float32), np.asarray(cent_rem, dtype=np.float32)))
                    voiced_final = np.concatenate((voiced_pre, np.asarray(voiced_rem, dtype=bool)))
                    used_backup_np = np.concatenate((np.zeros(start_t, dtype=bool), np.asarray(used_rem, dtype=bool)))
                else:
                    cent_out_l, voiced_out_l, used_backup_l = cls._arbitrate_primary_backup(
                        T=T,
                        hist_end=hist_end,
                        initial_prev_cent=initial_prev_cent,
                        v1_high_l=v1_high.tolist(),
                        v2_high_l=v2_high.tolist(),
                        v1_low_l=v1_low.tolist(),
                        v2_low_l=v2_low.tolist(),
                        cent1_l=cent1.tolist(),
                        cent2_l=cent2.tolist(),
                        diff_l=diff_cents.tolist(),
                        s1_l=s1.tolist(),
                        s2_l=s2.tolist(),
                        cent_tail_blend_l=cent_tail_blend.tolist(),
                    )
                    cent_final = np.asarray(cent_out_l, dtype=np.float32)
                    voiced_final = np.asarray(voiced_out_l, dtype=bool)
                    used_backup_np = np.asarray(used_backup_l, dtype=bool)

                f0_np = np.where(
                    voiced_final,
                    np.float32(10.0) * np.power(np.float32(2.0), cent_final / np.float32(1200.0)),
                    np.float32(0.0),
                ).astype(np.float32, copy=False)
                raw_out_conf = np.where(used_backup_np, s2, s1)
                conf_np = np.where(
                    f0_np > np.float32(0.0),
                    np.clip(raw_out_conf, np.float32(0.0), np.float32(1.0)),
                    np.float32(0.0),
                ).astype(np.float32, copy=False)
            else:
                cent_out = np.where(v1_low & v2_low, cent_fused, np.where(v1_low, cent1, cent2))
                voiced_final = np.zeros(T, dtype=bool)
                if start_t > 0:
                    voiced_final[:start_t] = both_high[:start_t]
                    v_idx = np.flatnonzero(voiced_final[:start_t])
                    if v_idx.size > 0:
                        last_v = int(v_idx[-1])
                        unvoiced_run = (start_t - 1) - last_v
                        prev_cent = 0.0 if unvoiced_run > 3 else float(cent_out[last_v])
                    else:
                        unvoiced_run = (0 if seed_at_start > 0.0 else 4) + start_t
                        prev_cent = seed_at_start if unvoiced_run <= 3 else 0.0
                else:
                    prev_cent = seed_at_start
                    unvoiced_run = 0 if prev_cent > 0.0 else 4

                v1_high_l = v1_high[start_t:].tolist()
                v2_high_l = v2_high[start_t:].tolist()
                v1_low_l = v1_low[start_t:].tolist()
                v2_low_l = v2_low[start_t:].tolist()
                cent1_l = cent1[start_t:].tolist()
                cent2_l = cent2[start_t:].tolist()
                diff_l = diff_cents[start_t:].tolist()
                s1_l = s1[start_t:].tolist()
                s2_l = s2[start_t:].tolist()
                cent_fused_l = cent_fused[start_t:].tolist()
                cent_out_l = cent_out[start_t:].tolist()
                rem_len = T - start_t
                voiced_out_l = [False] * rem_len

                for idx in range(rem_len):
                    t = start_t + idx
                    if t == hist_end and hist_end > 0 and hist_end <= 2 and prev_cent == 0.0 and initial_prev_cent > 0.0:
                        prev_cent = float(initial_prev_cent)
                        unvoiced_run = 0

                    if v1_high_l[idx] and v2_high_l[idx]:
                        if diff_l[idx] <= 50.0:
                            c_val = cent_fused_l[idx]
                        else:
                            # Large divergence (e.g. octave error): never average; hard-switch using causal continuity
                            if prev_cent > 0.0:
                                p1 = math.exp(-abs(cent1_l[idx] - prev_cent) / 250.0)
                                p2 = math.exp(-abs(cent2_l[idx] - prev_cent) / 250.0)
                                score1 = s1_l[idx] * (0.35 + 0.65 * p1)
                                score2 = s2_l[idx] * (0.35 + 0.65 * p2)
                            else:
                                score1 = s1_l[idx]
                                score2 = s2_l[idx]
                            c_val = cent1_l[idx] if score1 >= score2 else cent2_l[idx]
                        cent_out_l[idx] = c_val
                        voiced_out_l[idx] = True
                        prev_cent = c_val
                        unvoiced_run = 0
                        continue

                    if v1_high_l[idx] or v2_high_l[idx]:
                        if v1_low_l[idx] and v2_low_l[idx] and diff_l[idx] <= 50.0:
                            c_val = cent_fused_l[idx]
                            cent_out_l[idx] = c_val
                            voiced_out_l[idx] = True
                            prev_cent = c_val
                            unvoiced_run = 0
                        else:
                            c_act = cent1_l[idx] if v1_high_l[idx] else cent2_l[idx]
                            s_act = s1_l[idx] if v1_high_l[idx] else s2_l[idx]
                            is_tail = t >= T - 4
                            max_cont_cents = 260.0 if (is_tail and v2_high_l[idx]) else 220.0
                            if prev_cent > 0.0 and unvoiced_run <= 2:
                                if abs(c_act - prev_cent) <= max_cont_cents:
                                    accept = True
                                else:
                                    accept = s_act >= 0.45
                            else:
                                accept = s_act >= 0.30

                            if accept:
                                cent_out_l[idx] = c_act
                                voiced_out_l[idx] = True
                                prev_cent = c_act
                                unvoiced_run = 0
                            else:
                                voiced_out_l[idx] = False
                                unvoiced_run += 1
                                if unvoiced_run > 3:
                                    prev_cent = 0.0
                        continue

                    if v1_low_l[idx] or v2_low_l[idx]:
                        # Hysteresis sustain band: allow keeping voice alive when continuous with active pitch
                        accepted = False
                        c_cand = 0.0
                        if prev_cent > 0.0 and unvoiced_run <= 2:
                            if v1_low_l[idx] and v2_low_l[idx] and diff_l[idx] <= 80.0:
                                c_cand = cent_fused_l[idx]
                                accepted = abs(c_cand - prev_cent) <= 200.0
                            else:
                                if v1_low_l[idx] and v2_low_l[idx]:
                                    if abs(cent1_l[idx] - prev_cent) <= abs(cent2_l[idx] - prev_cent):
                                        c_cand, s_cand = cent1_l[idx], s1_l[idx]
                                    else:
                                        c_cand, s_cand = cent2_l[idx], s2_l[idx]
                                elif v1_low_l[idx]:
                                    c_cand, s_cand = cent1_l[idx], s1_l[idx]
                                else:
                                    c_cand, s_cand = cent2_l[idx], s2_l[idx]
                                accepted = abs(c_cand - prev_cent) <= 180.0 and s_cand >= 0.035

                        if accepted:
                            cent_out_l[idx] = c_cand
                            voiced_out_l[idx] = True
                            prev_cent = c_cand
                            unvoiced_run = 0
                        else:
                            voiced_out_l[idx] = False
                            unvoiced_run += 1
                            if unvoiced_run > 3:
                                prev_cent = 0.0
                        continue

                    voiced_out_l[idx] = False
                    unvoiced_run += 1
                    if unvoiced_run > 3:
                        prev_cent = 0.0

                cent_final = np.concatenate((cent_out[:start_t], np.asarray(cent_out_l, dtype=np.float32))) if start_t > 0 else np.asarray(cent_out_l, dtype=np.float32)
                voiced_final[start_t:] = np.asarray(voiced_out_l, dtype=bool)
                f0_np = np.where(
                    voiced_final,
                    np.float32(10.0) * np.power(np.float32(2.0), cent_final / np.float32(1200.0)),
                    np.float32(0.0),
                ).astype(np.float32, copy=False)
                conf_np = np.where(
                    f0_np > np.float32(0.0),
                    np.clip(np.maximum(s1, s2), np.float32(0.0), np.float32(1.0)),
                    np.float32(0.0),
                ).astype(np.float32, copy=False)

        commit_end = T - max(0, int(tail_frames))
        if commit_end <= 0:
            commit_end = T
        commit_slice = f0_np[max(0, commit_end - 4) : commit_end]
        last_hz = 0.0
        for val in reversed(commit_slice.tolist()):
            if val > 0.0:
                last_hz = float(val)
                break
        last_voiced_cent = (
            1200.0 * math.log2(max(last_hz, 10.0) / 10.0) if last_hz > 0.0 else 0.0
        )
        return f0_np, last_voiced_cent, conf_np

    @classmethod
    def _fuse_predictions_np(
        cls,
        f0_rmvpe: torch.Tensor,
        conf_rmvpe: torch.Tensor,
        f0_fcpe: torch.Tensor,
        conf_fcpe: torch.Tensor,
        rmvpe_threshold: float = 0.032,
        fcpe_threshold: float = 0.006,
        rmvpe_sustain_threshold: float = 0.020,
        fcpe_sustain_threshold: float = 0.004,
        initial_prev_cent: float = 0.0,
        hop_frames: Optional[int] = None,
        tail_frames: int = 0,
        primary_backup: bool = False,
    ) -> tuple[np.ndarray, float]:
        f0_np, last_voiced_cent, _ = cls._fuse_predictions_with_conf_np(
            f0_rmvpe,
            conf_rmvpe,
            f0_fcpe,
            conf_fcpe,
            rmvpe_threshold=rmvpe_threshold,
            fcpe_threshold=fcpe_threshold,
            rmvpe_sustain_threshold=rmvpe_sustain_threshold,
            fcpe_sustain_threshold=fcpe_sustain_threshold,
            initial_prev_cent=initial_prev_cent,
            hop_frames=hop_frames,
            tail_frames=tail_frames,
            primary_backup=primary_backup,
        )
        return f0_np, last_voiced_cent

    @classmethod
    def fuse_predictions(
        cls,
        f0_rmvpe: torch.Tensor,
        conf_rmvpe: torch.Tensor,
        f0_fcpe: torch.Tensor,
        conf_fcpe: torch.Tensor,
        rmvpe_threshold: float = 0.032,
        fcpe_threshold: float = 0.006,
        rmvpe_sustain_threshold: float = 0.020,
        fcpe_sustain_threshold: float = 0.004,
        initial_prev_cent: float = 0.0,
        hop_frames: Optional[int] = None,
        tail_frames: int = 0,
        primary_backup: bool = False,
    ) -> torch.Tensor:
        """Fuse RMVPE and FCPE F0/confidence predictions with hysteresis and causal continuity."""
        f0_np, _, _ = cls._fuse_predictions_with_conf_np(
            f0_rmvpe,
            conf_rmvpe,
            f0_fcpe,
            conf_fcpe,
            rmvpe_threshold=rmvpe_threshold,
            fcpe_threshold=fcpe_threshold,
            rmvpe_sustain_threshold=rmvpe_sustain_threshold,
            fcpe_sustain_threshold=fcpe_sustain_threshold,
            initial_prev_cent=initial_prev_cent,
            hop_frames=hop_frames,
            tail_frames=tail_frames,
            primary_backup=primary_backup,
        )
        if f0_np.size == 0:
            return torch.empty(0, dtype=torch.float32, device=f0_rmvpe.device)
        return torch.from_numpy(f0_np).to(device=f0_rmvpe.device)

    def extract_with_confidence(
        self,
        audio: torch.Tensor,
        sr: int,
        window: int,
        hop_frames: Optional[int] = None,
        tail_frames: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if audio.device.type == "cuda" and self._fcpe_stream is not None:
            cur_stream = torch.cuda.current_stream(audio.device)
            self._fcpe_stream.wait_stream(cur_stream)
            audio.record_stream(self._fcpe_stream)

            with torch.cuda.stream(self._fcpe_stream):
                mel_fcpe = self.fcpe_mel_extractor(audio.unsqueeze(0).float())
                f0_fcpe, conf_fcpe = self.fcpe.infer_with_confidence(
                    mel_fcpe, threshold=self.fcpe_sustain_threshold
                )
                f0_fcpe.record_stream(cur_stream)
                conf_fcpe.record_stream(cur_stream)

            f0_rmvpe, conf_rmvpe = self.rmvpe.infer_from_audio_t_with_confidence(
                audio, threshold=self.rmvpe_sustain_threshold
            )
            cur_stream.wait_stream(self._fcpe_stream)
        else:
            f0_rmvpe, conf_rmvpe = self.rmvpe.infer_from_audio_t_with_confidence(
                audio, threshold=self.rmvpe_sustain_threshold
            )
            mel_fcpe = self.fcpe_mel_extractor(audio.unsqueeze(0).float())
            f0_fcpe, conf_fcpe = self.fcpe.infer_with_confidence(
                mel_fcpe, threshold=self.fcpe_sustain_threshold
            )

        # Common high-confidence frames need no temporal arbitration; fuse them entirely
        # on-device and reserve the compatible NumPy path for chunks requiring fallback.
        if audio.device.type == "cuda" and self.primary_backup:
            f1, c1 = f0_rmvpe.reshape(-1).float(), conf_rmvpe.reshape(-1).float()
            f2, c2 = f0_fcpe.reshape(-1).float(), conf_fcpe.reshape(-1).float()
            t = f1.numel()
            if f2.numel() > t:
                f2, c2 = f2[:t], c2[:t]
            elif f2.numel() < t:
                pad = t - f2.numel()
                if f2.numel():
                    f2, c2 = F.pad(f2[None], (0, pad), mode="replicate")[0], F.pad(c2[None], (0, pad), mode="replicate")[0]
                else:
                    f2, c2 = torch.zeros_like(f1), torch.zeros_like(c1)
            s1 = self._calibrate_confidence(c1, self.rmvpe_sustain_threshold, 0.08)
            s2 = self._calibrate_confidence(c2, self.fcpe_sustain_threshold, 0.035)
            tail = min(4, t)
            if tail:
                cache = getattr(self, "_tail_ramp_cache", None)
                if cache is None:
                    cache = {}
                    self._tail_ramp_cache = cache
                cache_key = (audio.device, tail)
                ramp = cache.get(cache_key)
                if ramp is None:
                    ramp = torch.as_tensor(_TAIL_RAMP_NP[-tail:].copy(), device=audio.device, dtype=s2.dtype)
                    cache[cache_key] = ramp
                s2 = torch.cat((s2[:-tail], torch.minimum(s2[-tail:] * ramp, torch.ones_like(s2[-tail:]))))
            v1h, v2h = (f1 > 0) & (c1 >= self.rmvpe_threshold), (f2 > 0) & (c2 >= self.fcpe_threshold)
            v1l, v2l = (f1 > 0) & (c1 >= self.rmvpe_sustain_threshold), (f2 > 0) & (c2 >= self.fcpe_sustain_threshold)
            cent1 = torch.where(v1l, 1200.0 * torch.log2(f1.clamp_min(10.0) / 10.0), torch.zeros_like(f1))
            cent2 = torch.where(v2l, 1200.0 * torch.log2(f2.clamp_min(10.0) / 10.0), torch.zeros_like(f2))
            needs_arb = ((v1h & v2h & ((cent1 - cent2).abs() > 50.0)) | (v1l ^ v2l) | ((v1l | v2l) & ~(v1h & v2h))).any()
            both_h = v1h & v2h
            if t > 0:
                idx_seq = torch.arange(t, device=audio.device, dtype=torch.int64)
                last_idx = torch.where(both_h, idx_seq, torch.full_like(idx_seq, -1)).max()
                needs_arb_i, last_idx_i = torch.stack((needs_arb.to(torch.int64), last_idx)).tolist()
            else:
                needs_arb_i, last_idx_i = int(needs_arb.item()), -1
            if not needs_arb_i:
                cent = cent1
                conf = s1
                if tail:
                    w_rmvpe = s1[-tail:].clamp_min(1e-6)
                    w_fcpe = 0.25 * (1.0 - s1[-tail:]).clamp(0.0, 1.0) * s2[-tail:]
                    denom = (w_rmvpe + w_fcpe).clamp_min(1e-6)
                    cent = torch.cat((cent[:-tail], (w_rmvpe * cent1[-tail:] + w_fcpe * cent2[-tail:]) / denom))
                    conf = torch.cat((conf[:-tail], torch.maximum(s1[-tail:], 0.5 * s2[-tail:])))
                fused_f0 = torch.where(both_h, 10.0 * torch.pow(2.0, cent / 1200.0), torch.zeros_like(cent))
                fused_conf = torch.where(fused_f0 > 0, conf.clamp(0.0, 1.0), torch.zeros_like(conf))
                self._last_voiced_cent = float(cent[last_idx_i].item()) if last_idx_i >= 0 else 0.0
                return fused_f0.to(dtype=audio.dtype), fused_conf

        f0_np, last_voiced_cent, conf_np = self._fuse_predictions_with_conf_np(
            f0_rmvpe,
            conf_rmvpe,
            f0_fcpe,
            conf_fcpe,
            rmvpe_threshold=self.rmvpe_threshold,
            fcpe_threshold=self.fcpe_threshold,
            rmvpe_sustain_threshold=self.rmvpe_sustain_threshold,
            fcpe_sustain_threshold=self.fcpe_sustain_threshold,
            initial_prev_cent=self._last_voiced_cent,
            hop_frames=hop_frames,
            tail_frames=tail_frames,
            primary_backup=self.primary_backup,
        )
        self._last_voiced_cent = last_voiced_cent

        if f0_np.size == 0:
            empty = torch.empty(0, dtype=audio.dtype, device=audio.device)
            return empty, empty
        if audio.device.type == "cuda":
            packed_host = torch.from_numpy(np.ascontiguousarray(np.stack((f0_np, conf_np), axis=0), dtype=np.float32))
            packed_dev = packed_host.pin_memory().to(device=audio.device, non_blocking=True)
            return packed_dev[0].to(dtype=audio.dtype), packed_dev[1]
        return (
            torch.from_numpy(f0_np).to(device=audio.device, dtype=audio.dtype),
            torch.from_numpy(conf_np).to(device=audio.device, dtype=torch.float32),
        )

    def extract(
        self,
        audio: torch.Tensor,
        sr: int,
        window: int,
        hop_frames: Optional[int] = None,
        tail_frames: int = 0,
    ) -> torch.Tensor:
        f0, _ = self.extract_with_confidence(
            audio, sr, window, hop_frames=hop_frames, tail_frames=tail_frames
        )
        return f0
