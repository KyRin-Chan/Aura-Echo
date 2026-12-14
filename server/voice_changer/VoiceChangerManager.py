import json
import os
import sys
import shutil
import threading
import uuid
import numpy as np
import logging
import gc
from data.ModelSlot import _validate_model_id
from voice_changer.Local.ServerAudio import ServerAudio, ServerAudioCallbacks
from voice_changer.ModelSlotManager import ModelSlotManager
from const import STORED_SETTING_FILE, UPLOAD_DIR
from voice_changer.VoiceChangerSettings import STATEFUL_KEYS, VoiceChangerSettings
from voice_changer.VoiceChangerV2 import VoiceChangerV2
from voice_changer.utils.LoadModelParams import LoadModelParams
from voice_changer.utils.LoadSoundParams import LoadSoundParams
from utils.cli_ui import format_kv_summary, format_log_value
from voice_changer.utils.ModelMerger import MergeElement, ModelMergerRequest
from voice_changer.utils.VoiceChangerModel import AudioInOutFloat
from settings import get_settings
from voice_changer.utils.ZipUtils import sanitize_filename
from voice_changer.common.deviceManager.DeviceManager import DeviceManager
from voice_changer.utils.SystemPriority import register_current_thread_mmcss
from Exceptions import (
    PipelineNotInitializedException,
    VoiceChangerIsNotSelectedException,
)
from traceback import format_exc
from time import time
from typing import Callable, Any
from dataclasses import asdict

from voice_changer.RVC.RVCr2 import RVCr2
from webserver.restapi.mods.FileUploader import upload_file
from fastapi import UploadFile
from data.SoundSlotManager import SoundSlotManager

logger = logging.getLogger(__name__)


class VoiceChangerManager(ServerAudioCallbacks):
    _instance = None

    ############################
    # ServerDeviceCallbacks
    ############################
    def on_audio(self, unpackedData: AudioInOutFloat):
        return self.change_voice(unpackedData)

    def on_skip_audio(self, unpackedData: AudioInOutFloat):
        return self.skip_voice(unpackedData)

    def emit_to(self, volume: float, performance: list[float], err):
        for func in self.emitToFuncs:
            try:
                func(volume, performance, err)
            except Exception as e:
                logger.exception(f"Error in emitTo callback: {e}")

    def emit_progress(self, step: int, total: int, label: str):
        self._last_progress = (step, total, label)
        for func in self.progressEmitFuncs:
            try:
                func(step, total, label)
            except Exception as e:
                logger.exception(f"Error in progressEmit callback: {e}")

    ############################
    # VoiceChangerManager
    ############################
    def __init__(self, defer_model_init: bool = False):
        logger.info("Initializing...")
        VoiceChangerManager._instance = self
        self.emitToFuncs = []
        self.progressEmitFuncs = []
        self._last_progress: tuple[int, int, str] | None = None
        self._init_thread: threading.Thread | None = None
        self._init_lock = threading.Lock()
        self._store_lock = threading.Lock()
        self._model_switch_count = 0
        self._model_switch_flag_lock = threading.Lock()
        self.params = get_settings()

        self.modelSlotManager = ModelSlotManager.get_instance(self.params.model_dir)
        # スタティックな情報を収集

        self.settings = VoiceChangerSettings()
        try:
            with open(STORED_SETTING_FILE, "r", encoding="utf-8") as f:
                settings = json.load(f)
            self.settings.set_properties(settings)
        except FileNotFoundError:
            pass
        except Exception as e:
            logger.warning(f"Failed to load stored settings from {STORED_SETTING_FILE}: {e}")

        if self.settings.enableServerAudio:
            self.settings.inputSampleRate = self.settings.serverAudioSampleRate
            self.settings.outputSampleRate = self.settings.serverAudioSampleRate
            
        # Set the VoiceChangerSettings instance in ModelManager
        from downloader.ModelManager import set_voice_changer_settings
        set_voice_changer_settings(self.settings)

        self.device_manager = DeviceManager.get_instance()
        self.devices = self.device_manager.list_devices()
        # Ensure selected device exists; default to CPU when not available
        try:
            device_ids = [d.get("id") for d in self.devices]
            if self.settings.gpu == -1 and 0 in device_ids:
                logger.info("First run or GPU not configured. Automatically defaulting to CUDA GPU 0.")
                self.settings.gpu = 0

            if self.settings.gpu not in device_ids:
                logger.warning(f"Configured GPU id {self.settings.gpu} not available. Defaulting to CPU.")
                self.settings.gpu = -1
        except Exception:
            # In case of any unexpected structure, still default to CPU
            self.settings.gpu = -1

        if self.settings.useTensorRT == 1 and not self.device_manager.is_tensorrt_available():
            logger.warning("Stored setting had useTensorRT=1, but TensorRT runtime libraries are not available. Resetting useTensorRT to 0.")
            self.settings._useTensorRT = 0

        self.device_manager.initialize(
            self.settings.gpu,
            self.settings.forceFp32,
            self.settings.disableJit,
            self.settings.useTensorRT,
            self.settings.inferencePrecision,
            use_cuda_graph=bool(self.settings.useCudaGraph),
        )

        self.vc = VoiceChangerV2(self.settings)
        self.server_audio = ServerAudio(self, self.settings)

        # Initialize audio effects manager once and share with VoiceChangerV2/RVCr2/Pipeline
        self.audio_effects_manager = None
        try:
            from voice_changer.audio_effects.AudioEffectsManager import AudioEffectsManager
            self.audio_effects_manager = AudioEffectsManager()
            logger.info("Audio Effects Manager Initialized.")
        except Exception as e:
            logger.warning(f"Failed to initialize audio effects manager: {e}")

        if self.audio_effects_manager is not None:
            self.vc.set_audio_effects_manager(self.audio_effects_manager)

        # Initialize background audio mixer
        self.audio_mixer = None
        try:
            from voice_changer.audio_mixer.AudioMixer import AudioMixer
            self.audio_mixer = AudioMixer(device=self.device_manager.device)
            logger.info("Background Tracks Manager Initialized.")
        except Exception as e:
            logger.warning(f"Failed to initialize audio mixer: {e}")

        if self.audio_mixer is not None:
            self.vc.set_audio_mixer(self.audio_mixer)

        logger.info("Initialized.")

        if not defer_model_init:
            # Initialize the voice changer
            self.initialize(self.settings.activeModelId)
            # Initialize mixer tracks from existing sound slots
            try:
                self._refresh_audio_mixer()
            except Exception as e:
                logger.warning(f"Failed to initialize audio mixer tracks: {e}")

    def start_deferred_init(self) -> None:
        """Start initial model loading and warmup in a background daemon thread."""
        with self._init_lock:
            if self._init_thread is not None:
                return

            def _run_init():
                try:
                    self.initialize(self.settings.activeModelId)
                except Exception as e:
                    logger.exception(f"Deferred model initialization failed: {e}")
                try:
                    self._refresh_audio_mixer()
                except Exception as e:
                    logger.warning(f"Failed to initialize audio mixer tracks: {e}")

            self._init_thread = threading.Thread(
                target=_run_init,
                name="InitialModelLoader",
                daemon=True,
            )
            self._init_thread.start()

    def store_setting(self):
        lock = getattr(self, "_store_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._store_lock = lock
        payload = json.dumps(self.settings.to_dict_stateless(), indent=4, ensure_ascii=False)
        target_dir = os.path.dirname(os.path.abspath(STORED_SETTING_FILE)) or "."
        tmp_path = f"{STORED_SETTING_FILE}.tmp.{os.getpid()}.{threading.get_ident()}"
        with lock:
            os.makedirs(target_dir, exist_ok=True)
            try:
                with open(tmp_path, "w", encoding="utf-8") as f:
                    f.write(payload)
                os.replace(tmp_path, STORED_SETTING_FILE)
            except Exception:
                try:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)
                except OSError:
                    pass
                raise

    @classmethod
    def get_instance(cls, defer_model_init: bool = False):
        if cls._instance is None:
            cls._instance = cls(defer_model_init=defer_model_init)
        return cls._instance

    async def load_model(self, params: LoadModelParams) -> str | None:
        model_id = _validate_model_id(params.modelId) if params.modelId else uuid.uuid4().hex[:12]
        params.modelId = model_id
        slotDir = os.path.join(
            self.params.model_dir,
            model_id,
        )
        if os.path.isdir(slotDir):
            shutil.rmtree(slotDir)

        real_upload = os.path.realpath(UPLOAD_DIR)
        real_slot = os.path.realpath(slotDir)
        for file in params.files:
            logger.info(f"FILE: {file}")
            sanitized_name = sanitize_filename(file.name)
            srcPath = os.path.join(UPLOAD_DIR, file.dir, file.name)
            dstDir = os.path.join(
                self.params.model_dir,
                model_id,
                file.dir,
            )
            dstPath = os.path.join(dstDir, sanitized_name)
            real_src = os.path.realpath(srcPath)
            real_dst = os.path.realpath(dstPath)
            try:
                src_inside = os.path.commonpath([real_upload, real_src]) == real_upload and real_src != real_upload
                dst_inside = os.path.commonpath([real_slot, real_dst]) == real_slot and real_dst != real_slot
            except ValueError:
                src_inside = dst_inside = False
            if not src_inside:
                raise ValueError(f"Uploaded model path escapes upload directory: {file.dir!r}/{file.name!r}")
            if not dst_inside:
                raise ValueError(f"Model destination escapes slot directory: {file.dir!r}/{sanitized_name!r}")
            os.makedirs(dstDir, exist_ok=True)
            logger.info(f"Moving {srcPath} -> {dstPath}")
            shutil.move(srcPath, dstPath)
            file.name = sanitized_name

        # メタデータ作成(各VCで定義)
        if params.voiceChangerType == "RVC":
            from voice_changer.RVC.RVCModelSlotGenerator import RVCModelSlotGenerator
            slotInfo = RVCModelSlotGenerator.load_model(params)
            if slotInfo is None:
                logger.info("Failed to load model, skipping save")
                return None
            self.modelSlotManager.save_model_slot(model_id, slotInfo)
            self.modelSlotManager.append_to_order(model_id)

        logger.info("Loaded model: %s", format_kv_summary({
            "model_id": model_id,
            "voiceChangerType": params.voiceChangerType,
            "files": [file.name for file in params.files],
        }))
        logger.debug("Loaded model params (full): %s", params)
        return model_id

    def get_info(self):
        data = self.settings.to_dict()
        data["gpus"] = self.devices
        data["modelSlots"] = self.modelSlotManager.getAllSlotInfo(reload=True)
        data["modelLayout"] = self.modelSlotManager.get_model_layout()
        data["python"] = sys.version
        data["voiceChangerParams"] = self.params
        data["status"] = "OK"

        info = self.server_audio.get_info()
        data.update(info)

        info = self.vc.get_info()
        data.update(info)

        # Add audio effects schema and providers info
        if self.audio_effects_manager:
            try:
                data["audioEffectsSchema"] = self.audio_effects_manager.get_supported_effects()
                data["audioEffectsProviders"] = {
                    "providers": self.audio_effects_manager.get_providers_info(),
                    "total_effects": len(self.audio_effects_manager.get_supported_effects())
                }
            except Exception as e:
                logger.warning(f"Failed to load audio effects info: {e}")
                data["audioEffectsSchema"] = {}
                data["audioEffectsProviders"] = {"providers": [], "total_effects": 0}
        else:
            data["audioEffectsSchema"] = {}
            data["audioEffectsProviders"] = {"providers": [], "total_effects": 0}

        # Add audio backgrounds info
        try:
            sound_mgr = SoundSlotManager.get_instance(self.params.sound_dir)
            data["audioBackgrounds"] = [asdict(s) for s in sound_mgr.list()]
        except Exception as e:
            logger.warning(f"Failed to load audio backgrounds info: {e}")
            data["audioBackgrounds"] = []

        return data

    def _restore_bound_formant_profile(self, slotInfo: Any) -> None:
        """Restore calibration envelopes, pitch stats, and formant shift from disk-persisted slot bindings."""
        def _clear_calibration_state() -> None:
            self.settings.set_properties({
                'formantProfileActive': False,
                'formantProfileTargetEnvelope': '[]',
                'formantProfileTargetSr': 0,
                'formantProfileInputEnvelope': '[]',
                'formantProfileInputSr': 0,
                'formantProfilePitchStats': '{}',
                'formantProfileFormantShift': 0.0,
            })

        def _serialize_profile_envelope(profile: dict) -> str:
            env = profile.get("envelope")
            if isinstance(env, list) and len(env) > 0:
                return json.dumps(env)
            envs = profile.get("envelopes")
            return json.dumps(envs if envs is not None else [])

        input_id = str(getattr(slotInfo, "formantInputProfileId", "") or "").strip()
        target_id = str(getattr(slotInfo, "formantTargetProfileId", "") or "").strip()
        binding_active = bool(getattr(slotInfo, "formantProfileActive", False))

        if not input_id or not target_id:
            if binding_active:
                logger.warning(
                    f"Model {getattr(slotInfo, 'modelId', '')} has formantProfileActive=True without both bound profile IDs; disabling calibration."
                )
            _clear_calibration_state()
            return

        try:
            from voice_changer.FormantProfileManager import FormantProfileManager
            fpm = FormantProfileManager.get_instance()
            input_profile = fpm.get_profile(input_id)
            target_profile = fpm.get_profile(target_id)
        except Exception as e:
            logger.warning(f"Failed to load bound formant profiles ({input_id}, {target_id}): {e}")
            _clear_calibration_state()
            return

        if not isinstance(input_profile, dict) or not isinstance(target_profile, dict):
            if binding_active:
                logger.warning(
                    f"Bound formant profiles missing on disk (input={input_id}, target={target_id}); disabling calibration."
                )
            _clear_calibration_state()
            return

        src_mean = float(input_profile.get("f0Log2Mean") or 0.0)
        tgt_mean = float(target_profile.get("f0Log2Mean") or 0.0)
        if src_mean > 0.0 and tgt_mean > 0.0:
            pitch_stats_json = json.dumps({
                "src_mean": src_mean,
                "src_std": float(input_profile.get("f0Log2Std") or 0.0),
                "tgt_mean": tgt_mean,
                "tgt_std": float(target_profile.get("f0Log2Std") or 0.0),
                "tgt_p10": float(target_profile.get("f0P10") or 0.0),
                "tgt_p90": float(target_profile.get("f0P90") or 0.0),
            })
        else:
            pitch_stats_json = "{}"

        pitch_mode_raw = str(getattr(slotInfo, "formantProfilePitchMode", "speech") or "speech").strip().lower()
        pitch_mode = "singing" if pitch_mode_raw == "singing" else "speech"

        self.settings.set_properties({
            'formantProfileActive': binding_active,
            'formantProfileTargetEnvelope': _serialize_profile_envelope(target_profile),
            'formantProfileTargetSr': int(target_profile.get("sr") or 0),
            'formantProfileInputEnvelope': _serialize_profile_envelope(input_profile),
            'formantProfileInputSr': int(input_profile.get("sr") or 0),
            'formantProfileStrength': float(getattr(slotInfo, "formantProfileStrength", 0.35)),
            'formantProfilePitchStats': pitch_stats_json,
            'formantProfilePitchScale': float(getattr(slotInfo, "formantProfilePitchScale", 1.0)),
            'formantProfilePitchOffset': float(getattr(slotInfo, "formantProfilePitchOffset", 0.0)),
            'formantProfilePitchMode': pitch_mode,
            'formantProfileFormantShift': float(getattr(slotInfo, "formantProfileFormantShift", 0.0)),
        })
        logger.info(
            f"Restored bound calibration profile for model {getattr(slotInfo, 'modelId', '')}: "
            f"active={binding_active}, formantShift={getattr(slotInfo, 'formantProfileFormantShift', 0.0)}, "
            f"pitchStats={'present' if pitch_stats_json != '{}' else 'empty'}"
        )

    def initialize(self, model_id: str):
        if not model_id:
            return
        with self._model_switch_flag_lock:
            self._model_switch_count += 1
        try:
            try:
                with self.device_manager.lock:
                    slotInfo = self.modelSlotManager.get_slot_info(model_id)
                    if slotInfo is None or slotInfo.voiceChangerType is None:
                        logger.warning(f"Model is not found {model_id}")
                        return

                    self.settings.set_properties({
                        'tran': slotInfo.defaultTune,
                        'formantShift': slotInfo.defaultFormantShift,
                        'indexRatio': slotInfo.defaultIndexRatio,
                    })
                    self._restore_bound_formant_profile(slotInfo)

                    # Build a progress callback that fans out to all registered emitters
                    def _progress_callback(step: int, total: int, label: str):
                        self.emit_progress(step, total, label)

                    def _progress_complete_callback():
                        self.emit_progress(0, 0, "")

                    if slotInfo.voiceChangerType == self.vc.get_type():
                        if self.vc.vcmodel is not None and hasattr(self.vc.vcmodel, "set_progress_callback"):
                            self.vc.vcmodel.set_progress_callback(_progress_callback)
                        if self.vc.vcmodel is not None and hasattr(self.vc.vcmodel, "set_progress_complete_callback"):
                            self.vc.vcmodel.set_progress_complete_callback(_progress_complete_callback)
                        self.vc.set_slot_info(slotInfo)
                    elif slotInfo.voiceChangerType == "RVC":
                        logger.info("Loading RVC...")
                        rvc = RVCr2(slotInfo, self.settings)
                        if self.audio_effects_manager is not None:
                            rvc.set_audio_effects_manager(self.audio_effects_manager)
                        rvc.set_progress_callback(_progress_callback)
                        rvc.set_progress_complete_callback(_progress_complete_callback)
                        self.vc.initialize(rvc)
                    else:
                        logger.error(f"Unknown voice changer model: {slotInfo.voiceChangerType}")

                # Attach audio mixer to the voice processor
                try:
                    if self.audio_mixer is not None and hasattr(self.vc, 'set_audio_mixer'):
                        self.vc.set_audio_mixer(self.audio_mixer)
                        # Apply initial configuration if present
                        if hasattr(self.settings, 'audioBackgrounds') and self.settings.audioBackgrounds is not None:
                            self.audio_mixer.set_tracks(self.settings.audioBackgrounds, output_sr=self.settings.outputSampleRate)
                except Exception as e:
                    logger.warning(f"Failed to attach audio mixer: {e}")
            finally:
                if self._last_progress is not None and self._last_progress[1] > 0:
                    self.emit_progress(0, 0, "")
                self._last_progress = None
        finally:
            with self._model_switch_flag_lock:
                self._model_switch_count = max(0, self._model_switch_count - 1)

    def update_settings(self, key: str, val: Any):
        error, old_value = self.settings.set_property(key, val)
        if error:
            return self.get_info()
        # TODO: This is required to get type-casted setting. But maybe this should be done prior to setting.
        val = self.settings.get_property(key)
        if old_value == val:
            logger.debug("Setting %s unchanged: %s", key, format_log_value(val, max_len=80))
            return self.get_info()
        if key in ['audioEffects', 'formantProfileInputEnvelope', 'formantProfileTargetEnvelope', 'formantProfilePitchStats']:
            logger.debug("Setting %s: %s -> %s", key, format_log_value(old_value, max_len=80), format_log_value(val, max_len=80))
        else:
            logger.info("Setting %s: %s -> %s", key, format_log_value(old_value, max_len=80), format_log_value(val, max_len=80))
        if key == 'useTensorRT' and bool(val) and not self.device_manager.refresh_tensorrt_libs():
            logger.warning("Cannot enable TensorRT: TensorRT runtime libraries are not installed.")
            self.settings._useTensorRT = 0
            self.store_setting()
            return self.get_info()
        # Persist non-stateful settings atomically without redundant writes for runtime-only flags.
        if key not in STATEFUL_KEYS:
            self.store_setting()

        # Prebuild incremental audio effects outside device_manager.lock to avoid stalling live audio
        prebuilt_effects = None
        if key == 'audioEffects' and self.audio_effects_manager is not None:
            try:
                from voice_changer.audio_effects.AudioEffectsConfig import AudioEffectsConfig
                prebuilt_effects = AudioEffectsConfig.build_updated_chains(
                    self.audio_effects_manager, self.settings.to_dict()
                )
            except Exception as e:
                logger.warning(f"Failed to prebuild audioEffects: {e}")

        with self.device_manager.lock:
            if key == "activeModelId":
                logger.info(f"Active model is changed {old_value} -> {val}")
                self.initialize(val)
            elif key == 'gpu':
                self.device_manager.set_device(val)
            elif key == 'forceFp32':
                self.device_manager.set_force_fp32(val)
            elif key == 'inferencePrecision':
                self.device_manager.set_inference_precision(val)
            elif key == 'disableJit':
                self.device_manager.set_disable_jit(val)
            elif key == 'useTensorRT':
                self.device_manager.set_use_tensorrt(bool(val))
            elif key == 'useCudaGraph':
                self.device_manager.set_use_cuda_graph(bool(val))
            # FIXME: This is a very counter-intuitive handling of audio modes...
            # Map "serverAudioSampleRate" to "inputSampleRate" and "outputSampleRate"
            # since server audio can have its sample rate configured.
            # Revert change in case we switched back to client audio mode.
            elif key == 'enableServerAudio':
                prev_in_sr = self.settings.inputSampleRate
                prev_out_sr = self.settings.outputSampleRate
                self.vc.begin_batch_update()
                try:
                    if val:
                        self.update_settings('inputSampleRate', self.settings.serverAudioSampleRate)
                        self.update_settings('outputSampleRate', self.settings.serverAudioSampleRate)
                    else:
                        self.update_settings('inputSampleRate', 48000)
                        self.update_settings('outputSampleRate', 48000)
                finally:
                    self.vc.end_batch_update()
                if self.settings.inputSampleRate != prev_in_sr or self.settings.outputSampleRate != prev_out_sr:
                    self.vc.warmup(step=1, total=1)
            elif key == 'serverAudioSampleRate':
                prev_in_sr = self.settings.inputSampleRate
                prev_out_sr = self.settings.outputSampleRate
                self.vc.begin_batch_update()
                try:
                    self.update_settings('inputSampleRate', self.settings.serverAudioSampleRate)
                    self.update_settings('outputSampleRate', self.settings.serverAudioSampleRate)
                finally:
                    self.vc.end_batch_update()
                if self.settings.inputSampleRate != prev_in_sr or self.settings.outputSampleRate != prev_out_sr:
                    self.vc.warmup(step=1, total=1)
            elif key == 'audioEffects':
                # Atomically swap prebuilt audio effects chains
                if self.audio_effects_manager is not None and prebuilt_effects is not None:
                    new_in, new_out, _, _ = prebuilt_effects
                    self.audio_effects_manager.swap_chains(new_in, new_out)
                    logger.debug("Audio effects configuration updated")
            elif key == 'audioBackgrounds':
                # Configure background audio mixer
                try:
                    if self.audio_mixer is not None:
                        self.audio_mixer.set_tracks(self.settings.audioBackgrounds, output_sr=self.settings.outputSampleRate)
                        logger.info("Audio background tracks updated")
                except Exception as e:
                    logger.warning(f"Failed to update audioBackgrounds: {e}")
     
            self.vc.update_settings(key, val, old_value)

        self.server_audio.update_settings(key, val, old_value)
        if (key == "serverAudioStated" and not bool(val)) or (key == "enableServerAudio" and not bool(val)):
            on_stream_stop = getattr(self.vc, "on_stream_stop", None)
            if callable(on_stream_stop):
                on_stream_stop()

        return self.get_info()

    def change_voice(self, receivedData: AudioInOutFloat) -> tuple[AudioInOutFloat, tuple, tuple | None]:
        # Ensure worker thread is registered to Windows MMCSS "Pro Audio" class for real-time priority
        try:
            register_current_thread_mmcss("high")
        except Exception as mmcss_err:
            logger.debug(f"Failed to register current thread to MMCSS: {mmcss_err}")

        if self.settings.passThrough:  # パススルー
            try:
                with self.device_manager.lock:
                    audio, vol, perf = self.vc.on_passthrough_request(receivedData)
                return audio, vol, perf, None
            except Exception as e:
                logger.exception(e)
                return np.zeros(1, dtype=np.float32), 0, [0, 0, 0], ('Exception', format_exc())

        with self._model_switch_flag_lock:
            is_switching = self._model_switch_count > 0
        if is_switching:
            in_sr = max(1, int(getattr(self.settings, "inputSampleRate", 48000) or 48000))
            out_sr = max(1, int(getattr(self.settings, "outputSampleRate", in_sr) or in_sr))
            out_len = max(1, int(round(receivedData.shape[0] * out_sr / in_sr)))
            return np.zeros(out_len, dtype=np.float32), 0.0, [0, 0, 0], None

        try:
            with self.device_manager.lock:
                audio, vol, perf = self.vc.on_request(receivedData)
            return audio, vol, perf, None
        except VoiceChangerIsNotSelectedException as e:
            now = time()
            if not hasattr(self, '_last_vc_warn_time') or now - self._last_vc_warn_time > 5:
                self._last_vc_warn_time = now
                logger.warning("Voice changer is not selected. Please select a model in the GUI.")
            return np.zeros(1, dtype=np.float32), 0, [0, 0, 0], ('VoiceChangerIsNotSelectedException', str(e) or "Voice changer is not selected. Please select a model.")
        except PipelineNotInitializedException as e:
            now = time()
            if not hasattr(self, '_last_pipeline_warn_time') or now - self._last_pipeline_warn_time > 5:
                self._last_pipeline_warn_time = now
                logger.warning("Pipeline is not initialized. Please upload/select a model in the GUI.")
            return np.zeros(1, dtype=np.float32), 0, [0, 0, 0], ('PipelineNotInitializedException', str(e) or "Pipeline is not initialized. Please select a model.")
        except Exception as e:
            logger.exception(e)
            err_str = str(e).lower()
            if "cuda" in err_str or "device-side assert" in err_str:
                try:
                    logger.warning("CUDA context error/corruption detected. Attempting auto-recovery...")
                    import torch
                    try:
                        torch.cuda.synchronize()
                    except Exception as sync_err:
                        logger.debug(f"CUDA synchronize during recovery failed: {sync_err}")
                    try:
                        torch.cuda.empty_cache()
                    except Exception as cache_err:
                        logger.debug(f"CUDA empty_cache during recovery failed: {cache_err}")
                    # Force re-initialize of the active model to rebuild pipeline
                    self.initialize(self.settings.activeModelId)
                except Exception as reinit_err:
                    logger.error(f"Failed to auto-recover CUDA context: {reinit_err}")
            return np.zeros(1, dtype=np.float32), 0, [0, 0, 0], ('Exception', format_exc())

    def skip_voice(self, receivedData: AudioInOutFloat) -> tuple[AudioInOutFloat, float, list, tuple | None]:
        if self.settings.passThrough:
            try:
                with self.device_manager.lock:
                    audio, vol, perf = self.vc.on_passthrough_request(receivedData)
                return audio, vol, perf, None
            except Exception as e:
                logger.debug(f"skip_voice passthrough error: {e}")
                return np.zeros(len(receivedData), dtype=np.float32), 0.0, [0.0, 0.0, 0.0], None
        try:
            with self.device_manager.lock:
                audio, vol, perf = self.vc.on_skip_request(receivedData)
            return audio, vol, perf, None
        except (VoiceChangerIsNotSelectedException, PipelineNotInitializedException):
            return np.zeros(len(receivedData), dtype=np.float32), 0.0, [0.0, 0.0, 0.0], None
        except Exception as e:
            logger.debug(f"skip_voice error: {e}")
            return np.zeros(len(receivedData), dtype=np.float32), 0.0, [0.0, 0.0, 0.0], None


    # ---------------- Models ----------------

    def export2onnx(self):
        return self.vc.export2onnx()

    async def merge_models(self, request: str) -> str | None:
        # self.vc.merge_models(request)
        req = json.loads(request)
        req = ModelMergerRequest(**req)
        req.files = [MergeElement(**f) for f in req.files]
        if req.voiceChangerType == "RVC":
            from voice_changer.RVC.RVCModelMerger import RVCModelMerger
            RVCModelMerger.merge_models(self.params, req)
        return self.get_info()

    def setEmitTo(self, emitTo: Callable[[Any], None]):
        if emitTo not in self.emitToFuncs:
            self.emitToFuncs.append(emitTo)

    def setProgressEmitTo(self, fn: Callable[[int, int, str], None]):
        if fn not in self.progressEmitFuncs:
            self.progressEmitFuncs.append(fn)

    def update_model_default(self):
        if not self.settings.activeModelId:
            return self.get_info()
        current_settings = self.vc.get_current_model_settings()
        for setting in current_settings:
            self.modelSlotManager.update_model_info(self.settings.activeModelId, **setting)
        return self.get_info()

    def update_model_info(self, newData: str):
        # Accept JSON string with keys: modelId, key, val
        try:
            data = json.loads(newData) if isinstance(newData, str) else newData
        except Exception:
            data = newData

        if isinstance(data, list):
            for setting in data:
                self.modelSlotManager.update_model_info(self.settings.activeModelId, setting.get("key"), setting.get("val"))
        elif isinstance(data, dict):
            model_id = str(data.get("modelId", self.settings.activeModelId))
            key = data.get("key")
            val = data.get("val")
            self.modelSlotManager.update_model_info(model_id, key, val)
        else:
            logger.warning(f"update_model_info received unsupported payload: {type(data)}")

        return self.get_info()

    def upload_model_assets(self, params: str):
        params_dict = json.loads(params)
        self.modelSlotManager.store_model_assets(params_dict)
        return self.get_info()

    def delete_model(self, model_id: str) -> dict:
        try:
            clean_id = _validate_model_id(model_id)
            slot_dir = os.path.join(self.params.model_dir, clean_id)

            def is_active_model() -> bool:
                if getattr(self.settings, "activeModelId", None) == clean_id:
                    return True
                vcmodel = getattr(self.vc, "vcmodel", None)
                return vcmodel is not None and any(
                    getattr(vcmodel, attr, None) == clean_id
                    for attr in ("modelId", "model_id", "current_model_id")
                )

            stopped_server_audio = False
            server_audio = getattr(self, "server_audio", None)
            if (
                is_active_model()
                and server_audio is not None
                and (
                    getattr(server_audio, "running", False)
                    or bool(getattr(self.settings, "serverAudioStated", 0))
                )
            ):
                server_audio.stop()
                stopped_server_audio = True

            with self.device_manager.lock:
                vcmodel = getattr(self.vc, "vcmodel", None)
                if is_active_model():
                    if stopped_server_audio:
                        on_stream_stop = getattr(self.vc, "on_stream_stop", None)
                        if callable(on_stream_stop):
                            on_stream_stop()
                    if vcmodel is not None:
                        dispose = getattr(vcmodel, "dispose", None)
                        if callable(dispose):
                            dispose()
                        self.vc.vcmodel = None
                    self.settings.activeModelId = ""
                    gc.collect()
                    self.store_setting()
                if os.path.exists(slot_dir):
                    logger.info(f"Deleting model {clean_id} from {slot_dir}")
                    shutil.rmtree(slot_dir)
                    logger.info(f"Successfully deleted model {clean_id}")
                else:
                    logger.warning(f"Attempted to delete non-existent model {clean_id}")
                self.modelSlotManager.remove_from_order(clean_id)
            return self.get_info()
        except Exception as e:
            error_msg = f"Error deleting model {model_id}: {str(e)}"
            logger.error(error_msg)
            info = self.get_info()
            info["error"] = error_msg
            return info

    def reorder_models(self, order: list[str]) -> dict:
        self.modelSlotManager.reorder_models(order)
        return self.get_info()

    def update_model_layout(self, layout: list[dict]) -> dict:
        self.modelSlotManager.update_model_layout(layout)
        return self.get_info()

    # ---------------- Sounds (Background Assets) ----------------

    async def load_sound(self, params: LoadSoundParams):
        # Delegate creation/move to the SoundSlotManager
        try:
            mgr = SoundSlotManager.get_instance(self.params.sound_dir)
            mgr.create_from_upload(params)
            # Update mixer with latest tracks
            self._refresh_audio_mixer()
        except Exception as e:
            logger.warning(f"Failed to load sound: {e}")
        return self.get_info()

    def update_sound_info(self, soundId: str, key: str, val: str):
        try:
            # Try to parse the value to its correct type (bool, float, or string)
            val_parsed = None
            if key == 'random':
                try:
                    val_parsed = json.loads(val)
                except json.JSONDecodeError:
                    val_parsed = val  # Fallback if parsing fails
            elif val.lower() == 'true':
                val_parsed = True
            elif val.lower() == 'false':
                val_parsed = False
            else:
                try:
                    val_parsed = float(val)
                except ValueError:
                    val_parsed = val

            config = {key: val_parsed}
            mgr = SoundSlotManager.get_instance(self.params.sound_dir)
            mgr.update(soundId, config)
            self.sound_slot_manager = mgr
            # Update mixer with latest tracks
            self._refresh_audio_mixer()
        except Exception as e:
            logger.exception(e)
        return self.get_info()

    def delete_sound(self, soundId: str):
        try:
            mgr = SoundSlotManager.get_instance(self.params.sound_dir)
            mgr.delete(soundId)
            # Update mixer with latest tracks
            self._refresh_audio_mixer()
        except Exception as e:
            logger.warning(f"Failed to delete sound {soundId}: {e}")
        return self.get_info()

    # ---------------- Internal: update background mixer ----------------
    def _refresh_audio_mixer(self):
        """Sync AudioMixer tracks from SoundSlotManager."""
        if self.audio_mixer is None:
            return
        try:
            mgr = SoundSlotManager.get_instance(self.params.sound_dir)
            slots = mgr.list()
            # Map SoundSlot -> AudioMixer config
            cfg = []
            for s in slots:
                try:
                    # Files are stored at sound_dir/<id>/(optional dir)/<filename>.
                    # In our upload flow, dir is "", so path = "<id>/<filename>".
                    # The mixer resolves this relative to sound_dir.
                    path = f"{s.id}/{s.filename}" if getattr(s, 'filename', '') else ''
                    item = {
                        'id': s.id,
                        'path': path,
                        'enabled': bool(getattr(s, 'enabled', False)),
                        'gainDb': float(getattr(s, 'gainDb', 0.0)),
                        'mode': getattr(s, 'mode', 'loop') or 'loop',
                        'loopPauseSec': float(getattr(s, 'loopPauseSec', 0) or 0),
                    }
                    rnd = getattr(s, 'random', None)
                    if rnd is not None:
                        # random is a dataclass RandomConfig(minPauseSec, maxPauseSec)
                        item['random'] = {
                            'minPauseSec': int(getattr(rnd, 'minPauseSec', 3)),
                            'maxPauseSec': int(getattr(rnd, 'maxPauseSec', 5)),
                        }
                    cfg.append(item)
                except Exception:
                    # Skip faulty slot
                    continue
            out_sr = int(self.settings.outputSampleRate)
            self.audio_mixer.set_tracks(cfg, output_sr=out_sr)
        except Exception as e:
            logger.warning(f"Failed to refresh audio mixer: {e}")
