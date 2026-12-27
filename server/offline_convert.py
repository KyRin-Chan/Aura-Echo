import argparse
import logging
import math
import os
import sys
import time
import warnings

# Filter out weight_norm FutureWarning deprecation warnings before torch imports
warnings.filterwarnings("ignore", category=FutureWarning, message=".*weight_norm.*")

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def _configure_runtime_env() -> None:
    """Configure runtime environment variables before heavy ML/C-extension imports."""
    if sys.platform == "darwin":
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    os.environ["CUDA_PATH"] = ""
    os.environ["CUDNN_PATH"] = ""
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"


_configure_runtime_env()

from const import ROOT_PATH  # noqa: E402

os.chdir(ROOT_PATH)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

from voice_changer.VoiceChangerManager import VoiceChangerManager  # noqa: E402


logger = logging.getLogger("offline_convert")


class _ExactLengthStreamWriter:
    def __init__(self, writer, delay_samples: int, target_samples: int):
        self.writer = writer
        self.delay_remaining = max(0, int(delay_samples))
        self.target_samples = max(0, int(target_samples))
        self.written = 0

    def write_chunk(self, chunk: np.ndarray) -> None:
        audio = np.asarray(chunk, dtype=np.float32).reshape(-1)
        skip = min(self.delay_remaining, len(audio))
        self.delay_remaining -= skip
        remaining = self.target_samples - self.written
        audio = audio[skip:skip + remaining]
        if audio.size:
            self.writer.write(np.clip(audio, -1.0, 1.0).astype(np.float32, copy=False))
            self.written += len(audio)

    def finish(self) -> int:
        if self.written < self.target_samples:
            padding = self.target_samples - self.written
            self.writer.write(np.zeros(padding, dtype=np.float32))
            self.written += padding
        return self.written


def setup_logging(log_level: str) -> None:
    """Configure console logging for offline conversion."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)-15s %(levelname)-8s [%(module)s] %(message)s",
        handlers=[logging.StreamHandler()],
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Create and return the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Offline audio file voice conversion using AuraEcho RVC pipeline."
    )
    parser.add_argument(
        "-i",
        "--input",
        required=True,
        help="Input audio file path (e.g. .mp3, .wav, .flac).",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output audio file path. Defaults to <input_dir>/<input_stem>_converted<input_ext>.",
    )
    parser.add_argument(
        "--model-id",
        default=None,
        help="Override activeModelId from stored_setting.json (in-memory only).",
    )
    parser.add_argument(
        "--pitch",
        "--tran",
        dest="pitch",
        type=float,
        default=None,
        help="Override pitch shift in semitones (settings.tran).",
    )
    parser.add_argument(
        "--formant-shift",
        type=float,
        default=None,
        help="Override formant shift (settings.formantShift).",
    )
    parser.add_argument(
        "--index-ratio",
        type=float,
        default=None,
        help="Override index blend ratio (settings.indexRatio).",
    )
    parser.add_argument(
        "--protect",
        type=float,
        default=None,
        help="Override voiceless consonant protection (settings.protect).",
    )
    parser.add_argument(
        "--f0-detector",
        default=None,
        help="Override F0 pitch extractor (settings.f0Detector).",
    )
    parser.add_argument(
        "--chunk-sec",
        type=float,
        default=0.5,
        help="Block duration in seconds per streaming-aligned chunk (default: 0.5).",
    )
    parser.add_argument(
        "--no-effects",
        action="store_true",
        help="Disable audio effects manager (input/output effects) for this run.",
    )
    parser.add_argument(
        "--log-level",
        default="info",
        choices=["debug", "info", "warning", "error", "critical"],
        help="Set the logging level (default: info).",
    )
    return parser


def resolve_default_output(input_path: str) -> str:
    """Build default output path <input_dir>/<input_stem>_converted<input_ext>."""
    parent = os.path.dirname(input_path)
    stem, ext = os.path.splitext(os.path.basename(input_path))
    ext = ext or ".wav"
    return os.path.join(parent, f"{stem}_converted{ext}")


def load_mono_audio(input_path: str, target_sr: int) -> tuple[np.ndarray, int]:
    """Read input audio as mono float32 and resample to target_sr if needed."""
    data, file_sr = sf.read(input_path, dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        audio_mono = data[:, 0].astype(np.float32, copy=False)
    else:
        mean = data.mean(axis=1)
        mono_rms = float(np.sqrt(np.mean(mean * mean))) if mean.size else 0.0
        channel_rms = np.sqrt(np.mean(data * data, axis=0)) if data.shape[0] else np.zeros(data.shape[1])
        max_rms = float(channel_rms.max(initial=0.0))
        if data.shape[1] == 2 and np.std(data[:, 0]) > 1e-8 and np.std(data[:, 1]) > 1e-8:
            corr = float(np.corrcoef(data[:, 0], data[:, 1])[0, 1])
        else:
            corr = 0.0
        loss_db = 20.0 * math.log10(max(mono_rms, 1e-12) / max(max_rms, 1e-12))
        if corr < -0.35 and loss_db < -6.0:
            ref_idx = int(np.argmax(channel_rms))
            ref = data[:, ref_idx]
            aligned = data.copy()
            signs = np.sign(np.sum(data * ref[:, None], axis=0))
            signs[signs == 0] = 1.0
            aligned *= signs.astype(np.float32)[None, :]
            audio_mono = aligned.mean(axis=1)
            rms = float(np.sqrt(np.mean(audio_mono * audio_mono))) if audio_mono.size else 0.0
            if rms > 1e-12:
                audio_mono *= np.float32(max_rms / rms)
        else:
            audio_mono = mean
        audio_mono = audio_mono.astype(np.float32, copy=False)
    orig_len = len(audio_mono)
    if file_sr != target_sr and orig_len > 0:
        g = math.gcd(target_sr, file_sr)
        up = target_sr // g
        down = file_sr // g
        logger.info(
            f"Resampling input audio from {file_sr} Hz -> {target_sr} Hz (ratio {up}/{down})..."
        )
        audio_mono = resample_poly(audio_mono, up, down).astype(np.float32, copy=False)
    return audio_mono, file_sr


def write_audio(output_path: str, audio: np.ndarray, sample_rate: int) -> None:
    """Write float32 mono audio to disk, handling MP3 encoding explicitly."""
    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    ext = os.path.splitext(output_path)[1].lower()
    if ext == ".mp3":
        sf.write(output_path, audio, sample_rate, format="MP3", subtype="MPEG_LAYER_III")
    else:
        sf.write(output_path, audio, sample_rate)


def format_duration(seconds: float) -> str:
    """Format seconds as HH:MM:SS.ss or MM:SS.ss."""
    seconds = max(0.0, float(seconds))
    mins, secs = divmod(seconds, 60.0)
    hours, mins = divmod(int(mins), 60)
    if hours > 0:
        return f"{hours:02d}:{mins:02d}:{secs:05.2f}"
    return f"{mins:02d}:{secs:05.2f}"


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    setup_logging(args.log_level)

    input_path = os.path.abspath(args.input)
    if not os.path.isfile(input_path):
        logger.error(f"Input file not found: {input_path}")
        return 1

    if args.chunk_sec <= 0:
        logger.error(f"--chunk-sec must be positive, got {args.chunk_sec}")
        return 1

    output_path = os.path.abspath(args.output) if args.output else resolve_default_output(input_path)

    logger.info("Initializing VoiceChangerManager (in-memory overrides only)...")
    vcm = VoiceChangerManager(defer_model_init=True)
    vcm.settings.recordIO = 0

    stored_tran = vcm.settings.tran
    stored_formant_shift = vcm.settings.formantShift
    stored_index_ratio = vcm.settings.indexRatio

    if args.f0_detector is not None:
        vcm.settings.f0Detector = args.f0_detector

    target_model_id = args.model_id if args.model_id is not None else vcm.settings.activeModelId
    if not target_model_id:
        logger.error("No activeModelId configured and --model-id was not provided.")
        return 1

    logger.info(f"Loading model slot '{target_model_id}'...")
    vcm.initialize(target_model_id)

    if vcm.vc.vcmodel is None or getattr(vcm.vc.vcmodel, "pipeline", None) is None:
        logger.error(f"Failed to initialize RVC pipeline for model '{target_model_id}'.")
        return 1

    # Preserve stored_setting.json values when using the stored activeModelId,
    # and apply any explicit CLI overrides after initialize() (which resets to slot defaults).
    post_init_overrides: dict[str, object] = {}
    if args.model_id is None:
        post_init_overrides["tran"] = stored_tran
        post_init_overrides["formantShift"] = stored_formant_shift
        post_init_overrides["indexRatio"] = stored_index_ratio

    if args.pitch is not None:
        post_init_overrides["tran"] = float(args.pitch)
    if args.formant_shift is not None:
        post_init_overrides["formantShift"] = float(args.formant_shift)
    if args.index_ratio is not None:
        post_init_overrides["indexRatio"] = float(args.index_ratio)
    if args.protect is not None:
        post_init_overrides["protect"] = float(args.protect)

    for key, val in post_init_overrides.items():
        vcm.update_settings(key, val)

    if args.no_effects:
        vcm.vc.set_audio_effects_manager(None)
        logger.info("Audio effects disabled for this run (--no-effects).")

    slot_info = vcm.modelSlotManager.get_slot_info(target_model_id)
    model_name = getattr(slot_info, "name", target_model_id) if slot_info is not None else target_model_id

    in_sr = int(vcm.settings.inputSampleRate or 48000)
    out_sr = int(vcm.settings.outputSampleRate or 48000)
    logger.info(
        f"Active config | model={model_name} ({target_model_id}) | device={vcm.device_manager.device} "
        f"| precision={vcm.settings.inferencePrecision} | f0={vcm.settings.f0Detector} "
        f"| tran={vcm.settings.tran} | formantShift={vcm.settings.formantShift} "
        f"| indexRatio={vcm.settings.indexRatio} | protect={vcm.settings.protect} "
        f"| rmsMixRate={vcm.settings.rmsMixRate} | in_sr={in_sr} | out_sr={out_sr}"
    )

    audio_mono, orig_sr = load_mono_audio(input_path, in_sr)
    if audio_mono.size == 0:
        logger.error("Input audio is empty.")
        return 1

    in_duration_sec = len(audio_mono) / float(in_sr)
    target_out_len = max(1, int(round(len(audio_mono) * (out_sr / float(in_sr)))))

    block_size = max(1, int(round(args.chunk_sec * in_sr)))
    delay_sec = float(getattr(vcm.settings, "crossFadeOverlapSize", 0.04)) + float(
        getattr(vcm.settings, "lookaheadSize", 0.03)
    )
    delay_samples = max(0, int(round(delay_sec * out_sr)))

    remainder = len(audio_mono) % block_size
    tail_pad = (block_size - remainder) if remainder != 0 else 0
    # Append one extra silent flush block so trailing SOLA/lookahead samples are emitted
    padded_audio = np.pad(audio_mono, (0, tail_pad + block_size), mode="constant")
    total_blocks = len(padded_audio) // block_size

    logger.info(
        f"Converting '{os.path.basename(input_path)}' ({format_duration(in_duration_sec)}, {orig_sr} Hz) "
        f"in {total_blocks} blocks (chunk={args.chunk_sec:.2f}s / {block_size} samples, delay={delay_samples} samples)..."
    )

    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    ext = os.path.splitext(output_path)[1].lower()
    # libsndfile streams WAV/FLAC/OGG directly; keep MP3 on the existing encoder path.
    stream_path = output_path if ext != ".mp3" else output_path + ".wav"
    writer = sf.SoundFile(stream_path, mode="w", samplerate=out_sr, channels=1, format="WAV" if ext == ".mp3" else None)
    stream_writer = _ExactLengthStreamWriter(writer, delay_samples, target_out_len)
    progress_interval = max(1, min(50, total_blocks // 20 or 1))
    t_start = time.perf_counter()

    with torch.no_grad():
        for idx in range(total_blocks):
            start_sample = idx * block_size
            block = padded_audio[start_sample : start_sample + block_size]
            out_block, _vol, _perf = vcm.vc.on_request(block)
            chunk = np.asarray(out_block, dtype=np.float32).reshape(-1)
            stream_writer.write_chunk(chunk)

            done = idx + 1
            if done % progress_interval == 0 or done == total_blocks:
                elapsed = time.perf_counter() - t_start
                processed_audio_sec = min(in_duration_sec, done * (block_size / float(in_sr)))
                rtf = elapsed / max(1e-6, processed_audio_sec)
                pct = 100.0 * done / float(total_blocks)
                eta = (elapsed / float(done)) * (total_blocks - done)
                logger.info(
                    f"Progress: {done}/{total_blocks} ({pct:5.1f}%) | "
                    f"elapsed={elapsed:6.1f}s | RTF={rtf:.3f} | ETA={eta:5.1f}s"
                )

    written = stream_writer.finish()
    writer.close()
    if ext == ".mp3":
        temp_audio, _ = sf.read(stream_path, dtype="float32")
        write_audio(output_path, np.asarray(temp_audio, dtype=np.float32), out_sr)
        os.remove(stream_path)

    total_wall = time.perf_counter() - t_start
    out_duration_sec = target_out_len / float(out_sr)
    overall_rtf = total_wall / max(1e-6, in_duration_sec)
    logger.info(
        f"Done! Input: {input_path} ({format_duration(in_duration_sec)}) -> "
        f"Output: {output_path} ({format_duration(out_duration_sec)} @ {out_sr} Hz) | "
        f"Model: {model_name} | Time: {total_wall:.2f}s | RTF: {overall_rtf:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
