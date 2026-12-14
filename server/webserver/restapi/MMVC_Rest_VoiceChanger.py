import math
import numpy as np
from time import time
from typing import Union
from msgspec import msgpack
import asyncio

from fastapi import APIRouter, Request, Form, UploadFile
from fastapi.responses import Response, PlainTextResponse, JSONResponse
from fastapi.encoders import jsonable_encoder
from const import get_edition, get_version
from voice_changer.VoiceChangerManager import VoiceChangerManager
from voice_changer.FormantProfileManager import FormantProfileManager
from voice_changer.common.AudioDSP import (
    _select_uniform_active_audio,
    analyze_voice_acoustics,
    compute_formant_envelope_distance,
    compute_residual_match_eq_curve,
    normalize_audio_loudness,
)
from webserver.restapi.mods.FileUploader import upload_file

from const import UPLOAD_DIR

import logging
logger = logging.getLogger(__name__)


class MMVC_Rest_VoiceChanger:
    def __init__(self, voiceChangerManager: VoiceChangerManager):
        self.voiceChangerManager = voiceChangerManager
        self._calibration_progress: dict[str, dict] = {}
        self.router = APIRouter()
        self.router.add_api_route("/test", self.test, methods=["POST"])
        self.router.add_api_route("/edition", self.edition, methods=["GET"])
        self.router.add_api_route("/version", self.version, methods=["GET"])
        self.router.add_api_route("/info", self.get_info, methods=["GET"])
        self.router.add_api_route("/update_settings", self.post_update_settings, methods=["POST"])
        self.router.add_api_route("/upload_file", self.post_upload_file, methods=["POST"])
        self.router.add_api_route("/analyze_voice", self.post_analyze_voice, methods=["POST"])
        self.router.add_api_route("/calibrate_match_eq", self.post_calibrate_match_eq, methods=["POST"])
        self.router.add_api_route("/calibrate_match_eq_progress", self.get_calibrate_match_eq_progress, methods=["GET"])
        self.router.add_api_route("/test_audio/upload", self.post_test_audio_upload, methods=["POST"])
        self.router.add_api_route("/test_audio/control", self.post_test_audio_control, methods=["POST"])
        self.router.add_api_route("/test_audio/status", self.get_test_audio_status, methods=["GET"])

        # Formant Profile & Binding API routes
        self.router.add_api_route("/formant_profiles", self.get_formant_profiles, methods=["GET"])
        self.router.add_api_route("/formant_profiles", self.post_formant_profile, methods=["POST"])
        self.router.add_api_route("/formant_profiles/{profile_id}", self.delete_formant_profile, methods=["DELETE"])
        self.router.add_api_route("/formant_bindings", self.get_formant_bindings, methods=["GET"])
        self.router.add_api_route("/formant_bindings", self.post_formant_binding, methods=["POST"])
        self.router.add_api_route("/formant_bindings/{model_id}", self.delete_formant_binding, methods=["DELETE"])

    def edition(self):
        return PlainTextResponse(get_edition())

    def version(self):
        return PlainTextResponse(get_version())

    async def test(self, req: Request):
        recv_timestamp = round(time() * 1000)
        try:
            data = await req.body()
            ts, voice = msgpack.decode(data)

            unpackedData = np.frombuffer(voice, dtype=np.int16).astype(np.float32) / 32768

            out_audio, vol, perf, err = await asyncio.to_thread(self.voiceChangerManager.change_voice, unpackedData)
            out_audio = np.nan_to_num(out_audio)
            out_audio = np.clip(out_audio, -1.0, 1.0)
            out_audio = np.round(out_audio * 32767.0).astype(np.int16).tobytes()

            if err is not None:
                error_code, error_message = err
                return Response(
                    content=msgpack.encode({
                        "error": True,
                        "details": {
                            "code": error_code,
                            "message": error_message,
                        },
                    }),
                    headers={'Content-Type': 'application/octet-stream'},
                )

            ping = recv_timestamp - ts
            send_timestamp = round(time() * 1000)
            return Response(
                content=msgpack.encode({
                    "error": False,
                    "audio": out_audio,
                    "perf": perf,
                    "vol": vol,
                    "ping": ping,
                    "sendTimestamp": send_timestamp,
                }),
                headers={'Content-Type': 'application/octet-stream'},
            )

        except Exception as e:
            logger.exception(e)
            return Response(
                content=msgpack.encode({
                    "error": True,
                    "timestamp": 0,
                    "details": {
                        "code": "GENERIC_REST_SERVER_ERROR",
                        "message": "Check command line for more details.",
                    },
                }),
                headers={'Content-Type': 'application/octet-stream'},
            )

    def get_info(self):
        try:
            info = self.voiceChangerManager.get_info()
            json_compatible_item_data = jsonable_encoder(info)
            return JSONResponse(content=json_compatible_item_data)
        except Exception as e:
            logger.exception(e)

    def post_update_settings(self, key: str = Form(...), val: Union[int, str, float] = Form(...)):
        try:
            info = self.voiceChangerManager.update_settings(key, val)
            json_compatible_item_data = jsonable_encoder(info)
            return JSONResponse(content=json_compatible_item_data)
        except Exception as e:
            logger.exception(e)

    # Uploads a file to the upload_dir
    def post_upload_file(self, file: UploadFile, filename: str = Form(...)):
        try:
            res = upload_file(UPLOAD_DIR, file, filename)
            json_compatible_item_data = jsonable_encoder(res)
            return JSONResponse(content=json_compatible_item_data)
        except Exception as e:
            logger.exception(e)

    @staticmethod
    def _parse_bool_form(val, default: bool = False) -> bool:
        val = getattr(val, "default", val)
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)):
            return bool(val)
        if isinstance(val, str):
            normalized = val.strip().lower()
            if normalized in ("0", "false", "no", "off", ""):
                return False
            if normalized in ("1", "true", "yes", "on"):
                return True
        return default

    def _apply_offline_input_effects(self, y: np.ndarray, sr: int, enabled: bool) -> tuple[np.ndarray, bool]:
        if not enabled:
            return y, False
        mgr = getattr(self.voiceChangerManager, "audio_effects_manager", None)
        if mgr is None or not mgr.has_active_input_effects():
            return y, False
        y_out = mgr.process_input_chain_offline_np(np.asarray(y, dtype=np.float32), int(sr))
        return y_out, True

    def _load_and_analyze_file(self, path: str, apply_input_effects: bool = False):
        import librosa

        y, sr = librosa.load(path, sr=None, mono=True)
        if apply_input_effects:
            y, _ = self._apply_offline_input_effects(y, int(sr), True)
        y = normalize_audio_loudness(y, int(sr))
        res = analyze_voice_acoustics(y, sr)
        return y, int(sr), res

    async def post_analyze_voice(
        self,
        target_file: UploadFile,
        input_file: UploadFile = None,
        apply_input_effects: bool = Form(False),
    ):
        import uuid
        import os
        from const import TMP_DIR

        os.makedirs(TMP_DIR, exist_ok=True)
        target_ext = os.path.splitext(target_file.filename or "")[1] or ".wav"
        target_path = os.path.join(TMP_DIR, f"target_{uuid.uuid4().hex}{target_ext}")
        input_path = None

        try:
            with open(target_path, "wb") as f:
                f.write(await target_file.read())

            _, sr_tgt, tgt_res = await asyncio.to_thread(self._load_and_analyze_file, target_path)
            f0_tgt = tgt_res["f0"]
            cent_tgt = tgt_res["centroid"]
            env_tgt = tgt_res["envelope"]

            input_effects_applied = False
            apply_in_fx = self._parse_bool_form(apply_input_effects)
            if input_file is not None:
                input_ext = os.path.splitext(input_file.filename or "")[1] or ".wav"
                input_path = os.path.join(TMP_DIR, f"input_{uuid.uuid4().hex}{input_ext}")
                with open(input_path, "wb") as f:
                    f.write(await input_file.read())

                _, sr_in, in_res = await asyncio.to_thread(
                    self._load_and_analyze_file, input_path, apply_in_fx
                )
                if apply_in_fx:
                    mgr = getattr(self.voiceChangerManager, "audio_effects_manager", None)
                    input_effects_applied = bool(mgr is not None and mgr.has_active_input_effects())
                f0_in = in_res["f0"]
                cent_in = in_res["centroid"]
                env_in = in_res["envelope"]

                recommended_pitch = 0.0
                if f0_tgt > 0 and f0_in > 0:
                    recommended_pitch = 12.0 * float(np.log2(f0_tgt / f0_in))
                    recommended_pitch = round(recommended_pitch * 2.0) / 2.0

                recommended_formant = 0.0
                if cent_tgt > 0 and cent_in > 0:
                    leakage_coefficient = 0.35
                    raw_shift = leakage_coefficient * 12.0 * float(np.log2(cent_tgt / cent_in))
                    recommended_formant = round(round(float(np.clip(raw_shift, -3.0, 3.0)) * 20.0) / 20.0, 2)

                return JSONResponse({
                    "success": True,
                    "target_f0": round(float(f0_tgt), 1),
                    "input_f0": round(float(f0_in), 1),
                    "target_centroid": round(float(cent_tgt), 1),
                    "input_centroid": round(float(cent_in), 1),
                    "recommended_pitch": recommended_pitch,
                    "recommended_formant_shift": recommended_formant,
                    "target_envelope": env_tgt.tolist(),
                    "target_sr": int(sr_tgt),
                    "target_voiced_ratio": round(float(tgt_res["voiced_ratio"]), 3),
                    "input_envelope": env_in.tolist(),
                    "input_sr": int(sr_in),
                    "input_voiced_ratio": round(float(in_res["voiced_ratio"]), 3),
                    "input_effects_applied": input_effects_applied,
                })
            else:
                return JSONResponse({
                    "success": True,
                    "target_f0": round(float(f0_tgt), 1),
                    "target_centroid": round(float(cent_tgt), 1),
                    "target_envelope": env_tgt.tolist(),
                    "target_sr": int(sr_tgt),
                    "target_voiced_ratio": round(float(tgt_res["voiced_ratio"]), 3),
                })

        except Exception as e:
            logger.exception(e)
            error_msg = str(e)
            if "NoBackendError" in type(e).__name__ or "NoBackendError" in error_msg:
                error_msg = "No audio decoding backend found (FFmpeg is required to load compressed formats like .m4a on Windows). Please install FFmpeg and add it to your system PATH, or convert your audio file to .wav format before uploading."
            return JSONResponse({
                "success": False,
                "error": error_msg,
            }, status_code=500)

        finally:
            if os.path.exists(target_path):
                try:
                    os.remove(target_path)
                except Exception as ex:
                    logger.warning(f"Failed to remove temp file {target_path}: {ex}")
            if input_path and os.path.exists(input_path):
                try:
                    os.remove(input_path)
                except Exception as ex:
                    logger.warning(f"Failed to remove temp file {input_path}: {ex}")

    def get_calibrate_match_eq_progress(self, job_id: str = ""):
        return JSONResponse(
            self._calibration_progress.get(
                str(job_id or "").strip(),
                {"stage": "idle", "progress": 0, "step": 0, "total_steps": 0, "detail": ""},
            )
        )

    async def post_calibrate_match_eq(
        self,
        target_file: UploadFile,
        input_file: UploadFile,
        run_rvc: bool = Form(True),
        formant_shift: float = Form(0.0),
        auto_formant_shift: bool = Form(True),
        job_id: str = Form(""),
        apply_input_effects: bool = Form(False),
    ):
        import uuid
        import os
        from const import TMP_DIR
        import librosa

        _job_id = str(getattr(job_id, "default", job_id) or "").strip()
        apply_in_fx = self._parse_bool_form(apply_input_effects)

        def _set_progress(stage: str, progress: int, step: int = 0, total_steps: int = 0, detail: str = "") -> None:
            if not _job_id:
                return
            if len(self._calibration_progress) >= 32 and _job_id not in self._calibration_progress:
                oldest_key = next(iter(self._calibration_progress))
                self._calibration_progress.pop(oldest_key, None)
            self._calibration_progress[_job_id] = {
                "stage": stage,
                "progress": int(progress),
                "step": int(step),
                "total_steps": int(total_steps),
                "detail": str(detail),
            }

        os.makedirs(TMP_DIR, exist_ok=True)
        target_ext = os.path.splitext(target_file.filename or "")[1] or ".wav"
        input_ext = os.path.splitext(input_file.filename or "")[1] or ".wav"
        target_path = os.path.join(TMP_DIR, f"cal_tgt_{uuid.uuid4().hex}{target_ext}")
        input_path = os.path.join(TMP_DIR, f"cal_in_{uuid.uuid4().hex}{input_ext}")

        try:
            with open(target_path, "wb") as f:
                f.write(await target_file.read())
            with open(input_path, "wb") as f:
                f.write(await input_file.read())
            _set_progress("analyzing", 8)

            vcmodel = getattr(self.voiceChangerManager.vc, "vcmodel", None)
            pe = getattr(getattr(vcmodel, "pipeline", None), "pitchExtractor", None)
            pe_device = getattr(getattr(vcmodel, "device_manager", None), "device", None)

            def _analyze_with_active_pe(y_arr, sr_val):
                if pe is not None:
                    with self.voiceChangerManager.device_manager.lock:
                        return analyze_voice_acoustics(
                            y_arr,
                            int(sr_val),
                            pitch_extractor=pe,
                            pitch_extractor_device=pe_device,
                        )
                return analyze_voice_acoustics(y_arr, int(sr_val))

            y_tgt, sr_tgt = await asyncio.to_thread(lambda p: librosa.load(p, sr=None, mono=True), target_path)
            y_tgt = normalize_audio_loudness(y_tgt, int(sr_tgt))
            tgt_res = await asyncio.to_thread(_analyze_with_active_pe, y_tgt, sr_tgt)
            y_in, sr_in = await asyncio.to_thread(lambda p: librosa.load(p, sr=None, mono=True), input_path)
            y_in, in_fx_applied = await asyncio.to_thread(
                self._apply_offline_input_effects, y_in, int(sr_in), apply_in_fx
            )
            y_in = normalize_audio_loudness(y_in, int(sr_in))
            _set_progress("analyzing", 15)

            dry_in_res = None
            pitch_dist_cfg = None
            settings = self.voiceChangerManager.settings
            post_sr = int(getattr(settings, "outputSampleRate", 48000) or 48000)
            _fs_raw = getattr(formant_shift, "default", formant_shift)
            eff_formant_shift = max(-3.0, min(3.0, float(_fs_raw if _fs_raw is not None else 0.0)))
            _auto_fs_raw = getattr(auto_formant_shift, "default", auto_formant_shift)
            if isinstance(_auto_fs_raw, str):
                auto_fs_enabled = _auto_fs_raw.strip().lower() not in ("0", "false", "no", "off")
            else:
                auto_fs_enabled = bool(_auto_fs_raw)

            if run_rvc:
                if (
                    vcmodel is None
                    or not hasattr(vcmodel, "convert_offline")
                    or getattr(vcmodel, "pipeline", None) is None
                ):
                    return JSONResponse({
                        "success": False,
                        "error": "No active RVC model loaded. Please select an RVC model first, or disable RVC conversion to supply an already-converted sample.",
                    }, status_code=400)

                dry_in_res = await asyncio.to_thread(_analyze_with_active_pe, y_in, sr_in)
                if dry_in_res.get("f0_log2_mean", 0.0) > 0.0 and tgt_res.get("f0_log2_mean", 0.0) > 0.0:
                    pitch_dist_cfg = {
                        "src_mean": float(dry_in_res["f0_log2_mean"]),
                        "src_std": float(dry_in_res.get("f0_log2_std", 0.0)),
                        "tgt_mean": float(tgt_res["f0_log2_mean"]),
                        "tgt_std": float(tgt_res.get("f0_log2_std", 0.0)),
                        "tgt_p10": float(tgt_res.get("f0_p10", 0.0)),
                        "tgt_p90": float(tgt_res.get("f0_p90", 0.0)),
                        "pitch_scale": 1.0,
                        "pitch_offset": 0.0,
                        "pitch_mode": "speech",
                    }

                if auto_fs_enabled and abs(eff_formant_shift) < 1e-4:
                    y_probe = _select_uniform_active_audio(y_in, int(sr_in), 5.0, n_segments=3)
                    coarse_candidates = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
                    refine_deltas = (0.5, 0.25, 0.10, 0.05)

                    def _fmt_fs(val: float) -> str:
                        return f"{val:+.3f}" if abs(val * 100.0 - round(val * 100.0)) > 1e-3 else f"{val:+.2f}"

                    def _evaluate_candidate(cand_fs: float, step_idx: int, cur_total: int) -> float:
                        _set_progress(
                            "searching_formant",
                            15 + int(round(60.0 * float(step_idx - 1) / float(max(1, cur_total)))),
                            step=step_idx,
                            total_steps=cur_total,
                            detail=_fmt_fs(cand_fs),
                        )
                        with self.voiceChangerManager.device_manager.lock:
                            y_cand, sr_cand = vcmodel.convert_offline(
                                y_probe,
                                int(sr_in),
                                pitch_dist_cfg=pitch_dist_cfg,
                                formant_shift_override=cand_fs,
                            )
                        if y_cand is None or y_cand.size == 0:
                            return float("inf")
                        cand_res = (
                            analyze_voice_acoustics(
                                y_cand,
                                int(sr_cand),
                                pitch_extractor=pe,
                                pitch_extractor_device=pe_device,
                            )
                            if pe is not None
                            else analyze_voice_acoustics(y_cand, int(sr_cand))
                        )
                        cand_dist_db = compute_formant_envelope_distance(
                            tgt_res["envelope"],
                            int(tgt_res["sr"]),
                            cand_res["envelope"],
                            int(cand_res["sr"]),
                        )
                        return float(cand_dist_db) + 0.04 * abs(float(cand_fs))

                    def _search_best_formant_shift() -> tuple[float, int]:
                        best_fs = 0.0
                        best_score = float("inf")
                        evaluated: set[float] = set()
                        step_idx = 0
                        cur_total = len(coarse_candidates) + 2 * len(refine_deltas)
                        model_window = getattr(getattr(vcmodel, "pipeline", None), "model_window", None)
                        has_model_window = (
                            isinstance(model_window, int)
                            and not isinstance(model_window, bool)
                            and model_window > 0
                        )

                        for cand_fs in coarse_candidates:
                            cand_r = round(float(cand_fs), 2)
                            evaluated.add(cand_r)
                            step_idx += 1
                            score = _evaluate_candidate(cand_r, step_idx, cur_total)
                            if score < best_score:
                                best_score = score
                                best_fs = cand_r

                        for idx, delta in enumerate(refine_deltas):
                            stage_cands = []
                            for d in (-delta, delta):
                                cand_r = round(best_fs + d, 2)
                                if -3.0 <= cand_r <= 3.0 and cand_r not in evaluated:
                                    if (
                                        has_model_window
                                        and cand_r != 0.0
                                        and max(1, int(math.floor((2.0 ** (cand_r / 12.0)) * model_window)))
                                        == model_window
                                    ):
                                        continue
                                    stage_cands.append(cand_r)
                            remaining_stages = len(refine_deltas) - idx - 1
                            cur_total = step_idx + len(stage_cands) + 2 * remaining_stages
                            for cand_r in stage_cands:
                                evaluated.add(cand_r)
                                step_idx += 1
                                score = _evaluate_candidate(cand_r, step_idx, cur_total)
                                if score < best_score:
                                    best_score = score
                                    best_fs = cand_r

                        return best_fs, step_idx

                    eff_formant_shift, total_steps = await asyncio.to_thread(_search_best_formant_shift)
                    _set_progress(
                        "converting",
                        75,
                        step=total_steps,
                        total_steps=total_steps,
                        detail=_fmt_fs(eff_formant_shift),
                    )
                else:
                    _set_progress("converting", 40)

                def _run_offline():
                    with self.voiceChangerManager.device_manager.lock:
                        return vcmodel.convert_offline(
                            y_in,
                            int(sr_in),
                            pitch_dist_cfg=pitch_dist_cfg,
                            formant_shift_override=eff_formant_shift,
                        )

                y_base, sr_base = await asyncio.to_thread(_run_offline)
                if y_base is None or y_base.size == 0:
                    _set_progress("error", 0)
                    return JSONResponse({
                        "success": False,
                        "error": "Offline RVC conversion returned empty audio.",
                    }, status_code=400)
            else:
                y_base, sr_base = y_in, int(sr_in)

            _set_progress("computing_eq", 92)
            base_res = await asyncio.to_thread(_analyze_with_active_pe, y_base, sr_base)

            _, _, rms_residual_db, max_correction_db = compute_residual_match_eq_curve(
                tgt_res["envelope"],
                int(tgt_res["sr"]),
                base_res["envelope"],
                int(base_res["sr"]),
                post_sr=post_sr,
                max_db=3.5,
                hf_max_db=2.0,
                smooth_octaves=0.75,
                low_boost_max_db=1.0,
            )

            _fs_resp = float(eff_formant_shift)
            _set_progress("done", 100)

            return JSONResponse({
                "success": True,
                "input_effects_applied": bool(in_fx_applied),
                "calibrated_with_rvc": bool(run_rvc),
                "active_model_id": str(getattr(settings, "activeModelId", "")),
                "calibrated_tran": float(getattr(settings, "tran", 0.0)),
                "calibrated_formant_shift": _fs_resp,
                "target_f0": round(float(tgt_res["f0"]), 1),
                "target_f0_log2_mean": float(tgt_res.get("f0_log2_mean", 0.0)),
                "target_f0_log2_std": float(tgt_res.get("f0_log2_std", 0.0)),
                "target_f0_p10": round(float(tgt_res.get("f0_p10", 0.0)), 1),
                "target_f0_p90": round(float(tgt_res.get("f0_p90", 0.0)), 1),
                "target_centroid": round(float(tgt_res["centroid"]), 1),
                "target_envelope": tgt_res["envelope"].tolist(),
                "target_sr": int(tgt_res["sr"]),
                "input_f0_log2_mean": float(dry_in_res.get("f0_log2_mean", 0.0)) if dry_in_res else 0.0,
                "input_f0_log2_std": float(dry_in_res.get("f0_log2_std", 0.0)) if dry_in_res else 0.0,
                "input_f0_p10": round(float(dry_in_res.get("f0_p10", 0.0)), 1) if dry_in_res else 0.0,
                "input_f0_p90": round(float(dry_in_res.get("f0_p90", 0.0)), 1) if dry_in_res else 0.0,
                "baseline_f0": round(float(base_res["f0"]), 1),
                "baseline_centroid": round(float(base_res["centroid"]), 1),
                "baseline_envelope": base_res["envelope"].tolist(),
                "baseline_sr": int(base_res["sr"]),
                "rms_residual_db": round(float(rms_residual_db), 2),
                "max_correction_db": round(float(max_correction_db), 2),
            })

        except Exception as e:
            _set_progress("error", 0)
            logger.exception(e)
            error_msg = str(e)
            if "NoBackendError" in type(e).__name__ or "NoBackendError" in error_msg:
                error_msg = "No audio decoding backend found (FFmpeg is required to load compressed formats like .m4a on Windows). Please install FFmpeg and add it to your system PATH, or convert your audio file to .wav format before uploading."
            return JSONResponse({
                "success": False,
                "error": error_msg,
            }, status_code=500)

        finally:
            for p in (target_path, input_path):
                if p and os.path.exists(p):
                    try:
                        os.remove(p)
                    except Exception as ex:
                        logger.warning(f"Failed to remove temp file {p}: {ex}")

    def _analyze_audio(self, y, sr):
        res = analyze_voice_acoustics(y, sr)
        return res["f0"], res["centroid"], res["envelope"]

    # Formant Profile & Binding API handlers
    async def get_formant_profiles(self):
        profiles = FormantProfileManager.get_instance().get_all_profiles()
        return JSONResponse(profiles)

    async def post_formant_profile(self, req: Request):
        try:
            data = await req.json()
            saved = FormantProfileManager.get_instance().save_profile(data)
            return JSONResponse(saved)
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    async def delete_formant_profile(self, profile_id: str):
        success = FormantProfileManager.get_instance().delete_profile(profile_id)
        return JSONResponse({"success": success})

    async def get_formant_bindings(self):
        bindings = FormantProfileManager.get_instance().get_all_bindings()
        return JSONResponse(bindings)

    async def post_formant_binding(self, req: Request):
        try:
            data = await req.json()
            model_id = data.get("modelId")
            if not model_id:
                return JSONResponse({"error": "modelId required"}, status_code=400)
            saved = FormantProfileManager.get_instance().save_binding(model_id, data)
            return JSONResponse(saved)
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    async def delete_formant_binding(self, model_id: str):
        success = FormantProfileManager.get_instance().delete_binding(model_id)
        return JSONResponse({"success": success})

    async def post_test_audio_upload(self, file: UploadFile):
        import os
        import uuid
        import librosa
        from const import TMP_DIR

        os.makedirs(TMP_DIR, exist_ok=True)
        ext = os.path.splitext(file.filename or "")[1] or ".wav"
        tmp_path = os.path.join(TMP_DIR, f"audition_{uuid.uuid4().hex}{ext}")

        try:
            with open(tmp_path, "wb") as f:
                f.write(await file.read())

            y, sr = await asyncio.to_thread(lambda p: librosa.load(p, sr=None, mono=True), tmp_path)
            if y is None or y.size == 0:
                return JSONResponse({"success": False, "error": "Audio file is empty."}, status_code=400)

            status = self.voiceChangerManager.server_audio.load_test_audio(
                y, int(sr), file.filename or "audio.wav"
            )
            return JSONResponse({"success": True, **status})
        except Exception as e:
            logger.exception(e)
            error_msg = str(e)
            if "NoBackendError" in type(e).__name__ or "NoBackendError" in error_msg:
                error_msg = "No audio decoding backend found (FFmpeg is required to load compressed formats like .m4a on Windows). Please install FFmpeg and add it to your system PATH, or convert your audio file to .wav format before uploading."
            return JSONResponse({"success": False, "error": error_msg}, status_code=500)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception as ex:
                    logger.warning(f"Failed to remove temp file {tmp_path}: {ex}")

    async def post_test_audio_control(self, req: Request):
        try:
            data = await req.json()
            action = str(data.get("action", ""))
            position = data.get("position")
            loop = data.get("loop")
            status = self.voiceChangerManager.server_audio.control_test_audio(
                action, position=position, loop=loop
            )
            return JSONResponse({"success": True, **status})
        except Exception as e:
            logger.exception(e)
            return JSONResponse({"success": False, "error": str(e)}, status_code=400)

    def get_test_audio_status(self):
        return JSONResponse({
            "success": True,
            **self.voiceChangerManager.server_audio.get_test_audio_status(),
        })
