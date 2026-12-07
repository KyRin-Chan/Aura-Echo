import logging
import math
import os
import urllib.request
import warnings
import zipfile
from typing import Optional

import numpy as np
import torch

from const import ROOT_PATH
from voice_changer.common.ServerAEC import NumpyCausalPolyphaseResampler

logger = logging.getLogger(__name__)

DFN3_URL = "https://github.com/Rikorose/DeepFilterNet/raw/main/models/DeepFilterNet3.zip"
DEFAULT_DFN3_STRENGTH = "medium"
DFN3_STRENGTH_ATTEN_LIM_DB = {
    "weak": 12.0,
    "medium": 18.0,
    "strong": 30.0,
}


def normalize_dfn3_strength(strength: Optional[str]) -> str:
    val = str(strength or DEFAULT_DFN3_STRENGTH).strip().lower()
    return val if val in DFN3_STRENGTH_ATTEN_LIM_DB else DEFAULT_DFN3_STRENGTH

try:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*AudioMetaData.*", category=UserWarning)
        from df.enhance import enhance as _df_enhance, init_df as _df_init_df

    _HAS_DF = True
except Exception as _df_err:  # pragma: no cover
    _df_enhance = None
    _df_init_df = None
    _HAS_DF = False
    logger.warning(f"[ServerDFN3] deepfilternet unavailable: {_df_err}")


def _resolve_dfn3_model_dir(explicit_dir: Optional[str] = None) -> str:
    if explicit_dir:
        return explicit_dir
    root_candidate = os.path.join(ROOT_PATH, "pretrain", "denoiser", "DeepFilterNet3")
    if os.path.isfile(os.path.join(root_candidate, "config.ini")):
        return root_candidate
    repo_candidate = os.path.normpath(
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..",
            "..",
            "pretrain",
            "denoiser",
            "DeepFilterNet3",
        )
    )
    if os.path.isfile(os.path.join(repo_candidate, "config.ini")):
        return repo_candidate
    return root_candidate


def _is_dfn3_dir_ready(model_dir: str) -> bool:
    return os.path.isfile(os.path.join(model_dir, "config.ini")) and os.path.isdir(
        os.path.join(model_dir, "checkpoints")
    )


def _ensure_dfn3_model_dir(model_dir: str, auto_download: bool = True) -> bool:
    if _is_dfn3_dir_ready(model_dir):
        return True
    if not auto_download:
        return False

    parent_dir = os.path.dirname(os.path.abspath(model_dir))
    tmp_zip = os.path.join(parent_dir, "DeepFilterNet3.zip.tmp")
    try:
        os.makedirs(parent_dir, exist_ok=True)
        logger.info(f"[ServerDFN3] Downloading DeepFilterNet3 weights from {DFN3_URL}...")
        req = urllib.request.Request(DFN3_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp, open(tmp_zip, "wb") as out_f:
            while chunk := resp.read(65536):
                out_f.write(chunk)
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            zf.extractall(parent_dir)
        os.remove(tmp_zip)
        if not _is_dfn3_dir_ready(model_dir):
            raise RuntimeError(f"Extracted archive did not produce valid model at {model_dir}")
        logger.info(f"[ServerDFN3] Downloaded DeepFilterNet3 to {model_dir}")
        return True
    except Exception as e:
        logger.warning(f"[ServerDFN3] Failed to download DeepFilterNet3: {e}")
        try:
            if os.path.exists(tmp_zip):
                os.remove(tmp_zip)
        except Exception:
            pass
        return False


class ServerDFN3:
    """
    Real-time streaming neural noise suppressor for Server Audio mode
    powered by official DeepFilterNet3 (`df.enhance.init_df` / `enhance`).

    Runs at 48 kHz internally in memory on float32 PyTorch tensors with
    hop-aligned causal context + lookahead framing, and causal polyphase
    resampling for non-48 kHz host sample rates (e.g. 44.1 kHz / 16 kHz).
    """

    def __init__(
        self,
        sample_rate: int = 48000,
        model_dir: Optional[str] = None,
        auto_download: bool = True,
        strength: str = DEFAULT_DFN3_STRENGTH,
    ):
        self.sample_rate = max(8000, int(sample_rate))
        self._proc_sr = 48000
        self._hop = 480
        self.model_dir = _resolve_dfn3_model_dir(model_dir)
        self.available = False
        self._model = None
        self._df_state = None
        self._streaming_ready = False
        self.strength = DEFAULT_DFN3_STRENGTH
        self._atten_lim_db = DFN3_STRENGTH_ATTEN_LIM_DB[DEFAULT_DFN3_STRENGTH]
        self.set_strength(strength)

        if self.sample_rate != self._proc_sr:
            self._resampler_in: Optional[NumpyCausalPolyphaseResampler] = NumpyCausalPolyphaseResampler(
                self.sample_rate, self._proc_sr
            )
            self._resampler_out: Optional[NumpyCausalPolyphaseResampler] = NumpyCausalPolyphaseResampler(
                self._proc_sr, self.sample_rate
            )
        else:
            self._resampler_in = None
            self._resampler_out = None

        if _HAS_DF and _ensure_dfn3_model_dir(self.model_dir, auto_download=auto_download):
            try:
                self._model, self._df_state, _ = _df_init_df(
                    model_base_dir=self.model_dir,
                    post_filter=False,
                    log_level="none",
                    log_file=None,
                    config_allow_defaults=True,
                )
                self._model.eval()
                self._hop = max(1, int(self._df_state.hop_size()))
                self.available = True
                self._init_streaming_state()
                dev = next(self._model.parameters()).device
                logger.info(
                    f"[ServerDFN3] Initialized streaming denoiser (sr={self.sample_rate}, device={dev}, stateful={self._streaming_ready}, model={self.model_dir})"
                )
            except Exception as e:
                logger.warning(f"[ServerDFN3] Failed to initialize DeepFilterNet3: {e}", exc_info=True)
                self._model = None
                self._df_state = None
                self.available = False
                self._streaming_ready = False

        self._lookahead = 2 * self._hop
        self._ctx_len = 56 * self._hop
        self._ola_len = self._hop
        ola_lin = np.linspace(0.0, 1.0, self._ola_len, dtype=np.float32)
        self._ola_fade_in = np.square(np.sin(0.5 * math.pi * ola_lin)).astype(np.float32)
        self._ola_fade_out = np.square(np.cos(0.5 * math.pi * ola_lin)).astype(np.float32)
        self._init_out_pad = int(
            math.ceil((self._hop + self._lookahead) * self.sample_rate / float(self._proc_sr))
        ) + (64 if self.sample_rate != self._proc_sr else 0)

        self.reset()

    def _init_streaming_state(self) -> None:
        self._streaming_ready = False
        model = self._model
        df_state = self._df_state
        if model is None or df_state is None:
            return
        try:
            import libdf
            from df.utils import get_norm_alpha

            if not isinstance(df_state, libdf.DF) or int(df_state.fft_size()) != 2 * self._hop:
                return
            if getattr(model, "df_lookahead", 0) != 2 or getattr(model, "df_order", 0) != 5:
                return
            if getattr(model, "lsnr_droput", False) or getattr(model, "post_filter", False):
                return

            pad_feat = getattr(model, "pad_feat", None)
            if not isinstance(pad_feat, torch.nn.ConstantPad2d) or tuple(pad_feat.padding) != (0, 0, -2, 2):
                return

            enc = model.enc
            erb_dec = model.erb_dec
            df_dec = model.df_dec
            if not isinstance(enc.erb_conv0[0], torch.nn.ConstantPad2d) or tuple(enc.erb_conv0[0].padding) != (0, 0, 2, 0):
                return
            if not isinstance(enc.df_conv0[0], torch.nn.ConstantPad2d) or tuple(enc.df_conv0[0].padding) != (0, 0, 2, 0):
                return
            if not isinstance(df_dec.df_convp[0], torch.nn.ConstantPad2d) or tuple(df_dec.df_convp[0].padding) != (0, 0, 4, 0):
                return

            for conv in (enc.erb_conv1, enc.erb_conv2, enc.erb_conv3, enc.df_conv1):
                if conv[0].kernel_size[0] != 1:
                    return
            for k in ("conv3p", "convt3", "conv2p", "convt2", "conv1p", "convt1", "conv0p", "conv0_out"):
                layer = getattr(erb_dec, k)
                if layer[0].kernel_size[0] != 1:
                    return

            self._libdf = libdf
            self._stream_device = next(model.parameters()).device
            self._nb_df = int(model.nb_df)
            self._nb_erb = int(model.erb_bins)
            self._n_freqs = int(df_state.fft_size()) // 2 + 1
            self._erb_widths = df_state.erb_widths()
            self._norm_alpha = float(get_norm_alpha(False))
            self._erb_conv0_tail = torch.nn.Sequential(*list(enc.erb_conv0.children())[1:])
            self._df_conv0_tail = torch.nn.Sequential(*list(enc.df_conv0.children())[1:])
            self._df_convp_tail = torch.nn.Sequential(*list(df_dec.df_convp.children())[1:])
            self._c0_channels = int(enc.df_conv0[1].out_channels)
            self._streaming_ready = True
        except Exception as exc:
            logger.debug(f"[ServerDFN3] Stateful streaming unavailable, falling back to OLA window: {exc}")
            self._streaming_ready = False

    def set_strength(self, strength: Optional[str]) -> None:
        self.strength = normalize_dfn3_strength(strength)
        self._atten_lim_db = DFN3_STRENGTH_ATTEN_LIM_DB[self.strength]

    def reset(self) -> None:
        if self._resampler_in is not None:
            self._resampler_in.reset()
        if self._resampler_out is not None:
            self._resampler_out.reset()
        if self._df_state is not None:
            self._df_state.reset()
        if getattr(self, "_streaming_ready", False):
            self._in_fifo = np.empty(0, dtype=np.float32)
            self._out_fifo = np.zeros(self._init_out_pad, dtype=np.float32)
            self._lookahead_filled = 0
            self._erb_norm_state = np.linspace(-60.0, -90.0, self._nb_erb, dtype=np.float32)
            self._unit_norm_state = self._libdf.unit_norm_init(self._nb_df)[0].astype(np.float32).copy()
            dev = self._stream_device
            self._spec_hist = torch.zeros((1, 1, 4, self._n_freqs, 2), dtype=torch.float32, device=dev)
            self._erb_conv_hist = torch.zeros((1, 1, 2, self._nb_erb), dtype=torch.float32, device=dev)
            self._df_conv_hist = torch.zeros((1, 2, 2, self._nb_df), dtype=torch.float32, device=dev)
            self._c0_hist = torch.zeros((1, self._c0_channels, 4, self._nb_df), dtype=torch.float32, device=dev)
            self._h_enc = None
            self._h_erb = None
            self._h_df = None
        else:
            self._in_fifo = np.zeros(self._lookahead, dtype=np.float32)
            self._hist = np.zeros(self._ctx_len, dtype=np.float32)
            self._out_fifo = np.zeros(self._init_out_pad, dtype=np.float32)
            self._prev_tail_48k = np.zeros(self._ola_len, dtype=np.float32)
            self._has_prev_tail = False

    def _process_hops_streaming(self, x_step_48k: np.ndarray) -> np.ndarray:
        x_2d = np.ascontiguousarray(x_step_48k, dtype=np.float32).reshape(1, -1)
        spec_c = self._df_state.analysis(x_2d, reset=False)  # (1, n_hops, F) complex64
        n_hops = int(spec_c.shape[1])
        if n_hops == 0:
            return np.empty(0, dtype=np.float32)

        a = np.float32(self._norm_alpha)
        one_minus_a = np.float32(1.0 - self._norm_alpha)
        inv_40 = np.float32(1.0 / 40.0)
        eps_u = np.float32(1e-12)

        erb_raw = self._libdf.erb(spec_c, self._erb_widths)[0]  # (n_hops, nb_erb)
        erb_feat = np.empty_like(erb_raw, dtype=np.float32)
        st_e = self._erb_norm_state
        for t in range(n_hops):
            st_e = erb_raw[t] * one_minus_a + st_e * a
            erb_feat[t] = (erb_raw[t] - st_e) * inv_40
        self._erb_norm_state = st_e

        spec_df = spec_c[0, :, : self._nb_df]
        unit_feat = np.empty((n_hops, self._nb_df), dtype=np.complex64)
        st_u = self._unit_norm_state
        for t in range(n_hops):
            st_u = np.abs(spec_df[t]) * one_minus_a + st_u * a
            unit_feat[t] = spec_df[t] / np.sqrt(np.maximum(st_u, eps_u))
        self._unit_norm_state = st_u

        spec_ri = np.stack((spec_c[0].real, spec_c[0].imag), axis=-1).astype(np.float32, copy=False)

        if self._lookahead_filled < 2:
            take = min(n_hops, 2 - self._lookahead_filled)
            start_slot = 2 + self._lookahead_filled
            take_t = torch.from_numpy(np.ascontiguousarray(spec_ri[:take])).to(device=self._stream_device)
            self._spec_hist[0, 0, start_slot : start_slot + take].copy_(take_t)
            self._lookahead_filled += take
            if take >= n_hops:
                return np.empty(0, dtype=np.float32)
            spec_ri = spec_ri[take:]
            erb_feat = erb_feat[take:]
            unit_feat = unit_feat[take:]

        m = int(spec_ri.shape[0])
        model = self._model
        enc = model.enc
        erb_dec = model.erb_dec
        df_dec = model.df_dec
        dev = self._stream_device

        with torch.no_grad():
            spec_new_t = torch.from_numpy(np.ascontiguousarray(spec_ri)).to(device=dev).view(1, 1, m, self._n_freqs, 2)
            fe_t = torch.from_numpy(np.ascontiguousarray(erb_feat)).to(device=dev).view(1, 1, m, self._nb_erb)
            fs_ri = np.stack((unit_feat.real, unit_feat.imag), axis=0).astype(np.float32, copy=False)
            fs_t = torch.from_numpy(np.ascontiguousarray(fs_ri)).to(device=dev).view(1, 2, m, self._nb_df)

            spec_all = torch.cat((self._spec_hist, spec_new_t), dim=2)
            spec_cur = spec_all[:, :, 2 : 2 + m, :, :]

            erb_in = torch.cat((self._erb_conv_hist, fe_t), dim=2)
            e0 = self._erb_conv0_tail(erb_in)
            self._erb_conv_hist = erb_in[:, :, -2:, :].detach()
            e1 = enc.erb_conv1(e0)
            e2 = enc.erb_conv2(e1)
            e3 = enc.erb_conv3(e2)

            df_in = torch.cat((self._df_conv_hist, fs_t), dim=2)
            c0 = self._df_conv0_tail(df_in)
            self._df_conv_hist = df_in[:, :, -2:, :].detach()
            c1 = enc.df_conv1(c0)

            cemb = enc.df_fc_emb(c1.permute(0, 2, 3, 1).flatten(2))
            emb = enc.combine(e3.permute(0, 2, 3, 1).flatten(2), cemb)
            emb, self._h_enc = enc.emb_gru(emb, self._h_enc)
            self._h_enc = self._h_enc.detach()

            if model.run_erb:
                emb_e, self._h_erb = erb_dec.emb_gru(emb, self._h_erb)
                self._h_erb = self._h_erb.detach()
                emb_e = emb_e.view(1, m, e3.shape[3], -1).permute(0, 3, 1, 2)
                d3 = erb_dec.convt3(erb_dec.conv3p(e3) + emb_e)
                d2 = erb_dec.convt2(erb_dec.conv2p(e2) + d3)
                d1 = erb_dec.convt1(erb_dec.conv1p(e1) + d2)
                m_mask = erb_dec.conv0_out(erb_dec.conv0p(e0) + d1)
                spec_m = model.mask(spec_cur, m_mask)
            else:
                spec_m = torch.zeros_like(spec_cur)

            if model.run_df:
                c, self._h_df = df_dec.df_gru(emb, self._h_df)
                self._h_df = self._h_df.detach()
                if df_dec.df_skip is not None:
                    c = c + df_dec.df_skip(emb)
                c0_in = torch.cat((self._c0_hist, c0), dim=2)
                c0_p = self._df_convp_tail(c0_in).permute(0, 2, 3, 1)
                self._c0_hist = c0_in[:, :, -4:, :].detach()
                coefs = df_dec.df_out(c).view(1, m, df_dec.df_bins, df_dec.df_out_ch) + c0_p
                coefs = model.df_out_transform(coefs)

                spec_all_c = torch.view_as_complex(spec_all[:, :, :, : self._nb_df, :].contiguous())
                spec_u = spec_all_c.unfold(2, model.df_op.frame_size, 1)
                coefs_c = torch.view_as_complex(coefs.contiguous())
                coefs_c = coefs_c.view(coefs_c.shape[0], -1, model.df_op.frame_size, *coefs_c.shape[2:])
                if model.df_op.conj:
                    coefs_c = coefs_c.conj()
                spec_f = torch.einsum("...tfn,...ntf->...tf", spec_u, coefs_c)
                spec_e = spec_m.clone()
                spec_e[..., : self._nb_df, :] = torch.view_as_real(spec_f)
            else:
                spec_e = spec_m

            self._spec_hist = spec_all[:, :, -4:, :, :].detach()

            if self._atten_lim_db is not None and abs(self._atten_lim_db) > 0:
                lim = 10.0 ** (-abs(self._atten_lim_db) / 20.0)
                spec_e = spec_cur * lim + spec_e * (1.0 - lim)

            spec_e_ri = np.ascontiguousarray(spec_e.squeeze(1).detach().cpu().numpy(), dtype=np.float32)

        spec_e_c = spec_e_ri.view(np.complex64).reshape(1, m, self._n_freqs)
        y = self._df_state.synthesis(spec_e_c, reset=False)
        return y.reshape(-1).astype(np.float32, copy=False)

    def process(self, mic_chunk: np.ndarray) -> np.ndarray:
        mic = np.ascontiguousarray(mic_chunk, dtype=np.float32).reshape(-1)
        total = int(mic.shape[0])
        if total == 0 or not self.available or self._model is None or self._df_state is None:
            return mic

        sig_48k = self._resampler_in.process(mic) if self._resampler_in is not None else mic
        if sig_48k.size > 0:
            self._in_fifo = np.concatenate((self._in_fifo, sig_48k))

        hop = self._hop
        if getattr(self, "_streaming_ready", False):
            n_hops = int(self._in_fifo.shape[0]) // hop
            if n_hops > 0:
                step = n_hops * hop
                block_48k = self._process_hops_streaming(self._in_fifo[:step])
                self._in_fifo = self._in_fifo[step:]
                if block_48k.size > 0:
                    block_out = (
                        self._resampler_out.process(block_48k)
                        if self._resampler_out is not None
                        else block_48k
                    )
                    if block_out.size > 0:
                        self._out_fifo = np.concatenate((self._out_fifo, block_out))
        else:
            avail_new = int(self._in_fifo.shape[0]) - self._lookahead
            n_hops = avail_new // hop
            if n_hops > 0:
                step = n_hops * hop
                win = np.ascontiguousarray(
                    np.concatenate((self._hist, self._in_fifo[: step + self._lookahead])),
                    dtype=np.float32,
                )
                audio_t = torch.from_numpy(win).unsqueeze(0)
                self._df_state.reset()
                with torch.no_grad():
                    enhanced_t = _df_enhance(
                        self._model, self._df_state, audio_t, atten_lim_db=self._atten_lim_db
                    )
                enhanced_np = enhanced_t.squeeze(0).detach().cpu().numpy().astype(np.float32, copy=False)
                block_48k = np.array(
                    enhanced_np[self._ctx_len : self._ctx_len + step],
                    dtype=np.float32,
                    copy=True,
                )
                ola_len = self._ola_len
                if self._has_prev_tail and ola_len > 0 and block_48k.shape[0] >= ola_len:
                    block_48k[:ola_len] = (
                        block_48k[:ola_len] * self._ola_fade_in
                        + self._prev_tail_48k * self._ola_fade_out
                    )
                if ola_len > 0 and enhanced_np.shape[0] >= self._ctx_len + step + ola_len:
                    self._prev_tail_48k = enhanced_np[
                        self._ctx_len + step : self._ctx_len + step + ola_len
                    ].copy()
                    self._has_prev_tail = True

                self._hist = np.concatenate((self._hist, self._in_fifo[:step]))[-self._ctx_len :]
                self._in_fifo = self._in_fifo[step:]

                block_out = (
                    self._resampler_out.process(block_48k)
                    if self._resampler_out is not None
                    else block_48k
                )
                if block_out.size > 0:
                    self._out_fifo = np.concatenate((self._out_fifo, block_out))

        if self._out_fifo.shape[0] >= total:
            out = self._out_fifo[:total]
            self._out_fifo = self._out_fifo[total:]
            return out

        out = np.zeros(total, dtype=np.float32)
        have = int(self._out_fifo.shape[0])
        if have > 0:
            out[:have] = self._out_fifo
            self._out_fifo = np.empty(0, dtype=np.float32)
        return out
