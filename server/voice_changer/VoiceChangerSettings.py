# from const import PitchExtractorType
import os
from typing import NamedTuple, Dict, Any
import logging
logger = logging.getLogger(__name__)

IGNORED_KEYS = { 'version', 'powerSavingMode' }
STATEFUL_KEYS = [
    'serverAudioStated',
    'passThrough',
    'recordIO',
    'formantProfileTargetEnvelope',
    'formantProfileInputEnvelope',
    'formantProfilePitchStats'
]

def _js_bool_to_bool(value: str) -> bool:
    return value == 'true'


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return bool(val)
    return str(val).lower() in ("true", "1", "yes")

class SetPropertyResult(NamedTuple):
    error: bool
    old_value: str | int | float | bool | None

class VoiceChangerSettings:

    def to_dict(self) -> dict:
        return self.get_properties()

    # TODO: This is a temporary kostyl.
    # Stateful keys must not be part of the settings. Need to rework audio handling logic
    def to_dict_stateless(self) -> dict:
        data = self.to_dict()
        for key in STATEFUL_KEYS:
            if key in data:
                del data[key]
        return data

    def get_properties(self) -> dict:
        return {
            key: value.fget(self)
            for key, value in self.__class__.__dict__.items()
            if isinstance(value, property)
        }

    def set_properties(self, data: dict) -> list[SetPropertyResult]:
        return [
            self.set_property(key, value)
            for key, value in data.items()
        ]

    def set_property(self, key, value) -> SetPropertyResult:
        cls = self.__class__
        if key in IGNORED_KEYS:
            return SetPropertyResult(error=False, old_value=None)
        if key not in cls.__dict__:
            logger.error(f'Failed to set setting: {key} does not exist')
            return SetPropertyResult(error=True, old_value=None)
        p = cls.__dict__[key]
        if not isinstance(p, property):
            return SetPropertyResult(error=True, old_value=None)
        if p.fset is None:
            logger.error(f'Failed to set setting: {key} is immutable.')
            return SetPropertyResult(error=True, old_value=None)
        old_value = p.fget(self)
        p.fset(self, value)
        return SetPropertyResult(error=False, old_value=old_value)

    def get_property(self, key):
        return getattr(self, key)

    # Immutable
    _version: str = 'v1'

    @property
    def version(self):
        return self._version

    # General settings
    _activeModelId: str = ""

    _outputSampleRate: int = 48000
    _inputSampleRate: int = 48000

    _crossFadeOverlapSize: float = 0.04
    _serverReadChunkSize: int = 180
    _extraConvertSize: float = 0.5
    _lookaheadSize: float = 0.02
    _rmsMixRate: float = 0.40
    _gpu: int = -1
    _forceFp32: int = 0
    _inferencePrecision: str = "fp16"
    _disableJit: int = 0
    _useTensorRT: int = 0
    _useCudaGraph: int = 0

    _expFeatAlignEnabled: bool = False
    _expFeatAlignStrength: float = 0.35
    _expF0VarMatchEnabled: bool = False
    _expF0VarMatchDamping: float = 0.5
    _expIndexVoicedBoost: bool = False
    _expPreVtlnEnabled: bool = False
    _expPreVtlnWarp: float = 1.0

    _passThrough: bool = False
    _recordIO: int = 0

    @property
    def activeModelId(self):
        return self._activeModelId

    @activeModelId.setter
    def activeModelId(self, val: Any):
        self._activeModelId = str(val).strip() if val is not None else ""

    @property
    def inputSampleRate(self):
        return self._inputSampleRate

    @inputSampleRate.setter
    def inputSampleRate(self, sample_rate: str):
        self._inputSampleRate = int(sample_rate)

    @property
    def outputSampleRate(self):
        return self._outputSampleRate

    @outputSampleRate.setter
    def outputSampleRate(self, sample_rate: str):
        self._outputSampleRate = int(sample_rate)

    @property
    def passThrough(self):
        return self._passThrough

    @passThrough.setter
    def passThrough(self, enable: Any):
        self._passThrough = _parse_bool(enable)

    @property
    def recordIO(self):
        return self._recordIO

    @recordIO.setter
    def recordIO(self, enable: str):
        self._recordIO = int(enable)

    @property
    def gpu(self):
        return self._gpu

    @gpu.setter
    def gpu(self, gpu: str):
        self._gpu = int(gpu)

    @property
    def extraConvertSize(self):
        return self._extraConvertSize

    @extraConvertSize.setter
    def extraConvertSize(self, size: str):
        self._extraConvertSize = float(size)

    @property
    def serverReadChunkSize(self):
        return self._serverReadChunkSize

    @serverReadChunkSize.setter
    def serverReadChunkSize(self, size: str):
        self._serverReadChunkSize = int(size)

    @property
    def crossFadeOverlapSize(self):
        return self._crossFadeOverlapSize

    @crossFadeOverlapSize.setter
    def crossFadeOverlapSize(self, size: str):
        self._crossFadeOverlapSize = float(size)

    @property
    def lookaheadSize(self):
        return self._lookaheadSize

    @lookaheadSize.setter
    def lookaheadSize(self, size: Any):
        try:
            self._lookaheadSize = max(0.0, min(0.04, float(size)))
        except (ValueError, TypeError):
            pass

    @property
    def rmsMixRate(self):
        return self._rmsMixRate

    @rmsMixRate.setter
    def rmsMixRate(self, rate: Any):
        try:
            self._rmsMixRate = max(0.0, min(1.0, float(rate)))
        except (ValueError, TypeError):
            pass

    @property
    def forceFp32(self):
        return self._forceFp32

    @forceFp32.setter
    def forceFp32(self, enable: str):
        v = int(enable)
        self._forceFp32 = v
        if v == 1:
            self._inferencePrecision = "fp32"
        elif self._inferencePrecision == "fp32":
            self._inferencePrecision = "fp16"

    @property
    def inferencePrecision(self) -> str:
        return self._inferencePrecision

    @inferencePrecision.setter
    def inferencePrecision(self, val: Any):
        normalized = str(val or "fp16").strip().lower()
        if normalized in ("amp_fp16", "amp_bf16", "fp32", "fp16", "bf16"):
            self._inferencePrecision = normalized
            self._forceFp32 = 1 if normalized == "fp32" else 0

    @property
    def disableJit(self):
        return self._disableJit

    @disableJit.setter
    def disableJit(self, enable: str):
        self._disableJit = int(enable)

    @property
    def useTensorRT(self):
        return self._useTensorRT

    @useTensorRT.setter
    def useTensorRT(self, enable: str):
        self._useTensorRT = int(enable)

    @property
    def useCudaGraph(self):
        return self._useCudaGraph

    @useCudaGraph.setter
    def useCudaGraph(self, enable: str):
        self._useCudaGraph = int(enable)

    @property
    def expFeatAlignEnabled(self) -> bool:
        return self._expFeatAlignEnabled

    @expFeatAlignEnabled.setter
    def expFeatAlignEnabled(self, val: Any):
        self._expFeatAlignEnabled = _parse_bool(val)

    @property
    def expFeatAlignStrength(self) -> float:
        return self._expFeatAlignStrength

    @expFeatAlignStrength.setter
    def expFeatAlignStrength(self, val: Any):
        try:
            self._expFeatAlignStrength = max(0.0, min(1.0, float(val)))
        except (ValueError, TypeError):
            pass

    @property
    def expF0VarMatchEnabled(self) -> bool:
        return self._expF0VarMatchEnabled

    @expF0VarMatchEnabled.setter
    def expF0VarMatchEnabled(self, val: Any):
        self._expF0VarMatchEnabled = _parse_bool(val)

    @property
    def expF0VarMatchDamping(self) -> float:
        return self._expF0VarMatchDamping

    @expF0VarMatchDamping.setter
    def expF0VarMatchDamping(self, val: Any):
        try:
            self._expF0VarMatchDamping = max(0.0, min(1.0, float(val)))
        except (ValueError, TypeError):
            pass

    @property
    def expIndexVoicedBoost(self) -> bool:
        return self._expIndexVoicedBoost

    @expIndexVoicedBoost.setter
    def expIndexVoicedBoost(self, val: Any):
        self._expIndexVoicedBoost = _parse_bool(val)

    @property
    def expPreVtlnEnabled(self) -> bool:
        return self._expPreVtlnEnabled

    @expPreVtlnEnabled.setter
    def expPreVtlnEnabled(self, val: Any):
        self._expPreVtlnEnabled = _parse_bool(val)

    @property
    def expPreVtlnWarp(self) -> float:
        return self._expPreVtlnWarp

    @expPreVtlnWarp.setter
    def expPreVtlnWarp(self, val: Any):
        try:
            self._expPreVtlnWarp = max(0.80, min(1.25, float(val)))
        except (ValueError, TypeError):
            pass

    # Server Audio settings
    _serverAudioStated: int = 0
    _enableServerAudio: int = 0
    _serverInputAudioSampleRate: int = 48000
    _serverOutputAudioSampleRate: int = 48000
    _serverMonitorAudioSampleRate: int = 48000

    _serverAudioSampleRate: int = 48000

    _serverInputDeviceId: int = -1
    _serverOutputDeviceId: int = -1
    _serverMonitorDeviceId: int = -1  # -1 でモニター無効
    _serverInputAudioGain: float = 1.0
    _serverOutputAudioGain: float = 1.0
    _serverMonitorAudioGain: float = 1.0

    _exclusiveMode: int = 0
    _asioInputChannel: int = -1
    _asioOutputChannel: int = -1

    @property
    def serverAudioStated(self):
        return self._serverAudioStated

    @serverAudioStated.setter
    def serverAudioStated(self, enabled: str):
        self._serverAudioStated = int(enabled)

    @property
    def enableServerAudio(self):
        return self._enableServerAudio

    @enableServerAudio.setter
    def enableServerAudio(self, enabled: str):
        self._enableServerAudio = int(enabled)

    @property
    def serverInputAudioSampleRate(self):
        return self._serverInputAudioSampleRate

    @serverInputAudioSampleRate.setter
    def serverInputAudioSampleRate(self, rate: str):
        self._serverInputAudioSampleRate = int(rate)

    @property
    def serverOutputAudioSampleRate(self):
        return self._serverOutputAudioSampleRate

    @serverOutputAudioSampleRate.setter
    def serverOutputAudioSampleRate(self, rate: str):
        self._serverOutputAudioSampleRate = int(rate)

    @property
    def serverMonitorAudioSampleRate(self):
        return self._serverMonitorAudioSampleRate

    @serverMonitorAudioSampleRate.setter
    def serverMonitorAudioSampleRate(self, rate: str):
        self._serverMonitorAudioSampleRate = int(rate)

    @property
    def serverAudioSampleRate(self):
        return self._serverAudioSampleRate

    @serverAudioSampleRate.setter
    def serverAudioSampleRate(self, rate: str):
        self._serverAudioSampleRate = int(rate)

    @property
    def serverInputDeviceId(self):
        return self._serverInputDeviceId

    @serverInputDeviceId.setter
    def serverInputDeviceId(self, id: str):
        self._serverInputDeviceId = int(id)

    @property
    def serverOutputDeviceId(self):
        return self._serverOutputDeviceId

    @serverOutputDeviceId.setter
    def serverOutputDeviceId(self, id: str):
        self._serverOutputDeviceId = int(id)

    @property
    def serverMonitorDeviceId(self):
        return self._serverMonitorDeviceId

    @serverMonitorDeviceId.setter
    def serverMonitorDeviceId(self, id: str):
        self._serverMonitorDeviceId = int(id)

    @property
    def serverInputAudioGain(self):
        return self._serverInputAudioGain

    @serverInputAudioGain.setter
    def serverInputAudioGain(self, gain: str):
        self._serverInputAudioGain = float(gain)

    @property
    def serverOutputAudioGain(self):
        return self._serverOutputAudioGain

    @serverOutputAudioGain.setter
    def serverOutputAudioGain(self, gain: str):
        self._serverOutputAudioGain = float(gain)

    @property
    def serverMonitorAudioGain(self):
        return self._serverMonitorAudioGain

    @serverMonitorAudioGain.setter
    def serverMonitorAudioGain(self, gain: str):
        self._serverMonitorAudioGain = float(gain)

    @property
    def exclusiveMode(self):
        return self._exclusiveMode

    @exclusiveMode.setter
    def exclusiveMode(self, enabled: Any):
        self._exclusiveMode = int(_parse_bool(enabled))

    @property
    def asioInputChannel(self):
        return self._asioInputChannel

    @asioInputChannel.setter
    def asioInputChannel(self, id: str):
        self._asioInputChannel = int(id)

    @property
    def asioOutputChannel(self):
        return self._asioOutputChannel

    @asioOutputChannel.setter
    def asioOutputChannel(self, id: str):
        self._asioOutputChannel = int(id)

    # RVCv2 settings
    _dstId: int = 0

    _f0Detector: str = "rmvpe_onnx"
    _tran: float = 0.0
    _formantShift: float = 0
    _useONNX: int = 0

    _silentThreshold: int = -90

    _indexRatio: float = 0
    _indexTopK: int = 5
    _indexGateStrength: float = 1.0
    _indexSmooth: float = 0.35
    _indexSearchDevice: str = "auto"
    _protect: float = 0.20
    _silenceFront: int = 1

    @property
    def dstId(self):
        return self._dstId

    @dstId.setter
    def dstId(self, id: str):
        self._dstId = int(id)

    @property
    def f0Detector(self):
        return self._f0Detector

    @f0Detector.setter
    def f0Detector(self, pitch_extractor_type: str):
        self._f0Detector = pitch_extractor_type

    @property
    def tran(self):
        return self._tran

    @tran.setter
    def tran(self, tone: str):
        self._tran = float(tone)

    @property
    def formantShift(self):
        return self._formantShift

    @formantShift.setter
    def formantShift(self, shift_size: str):
        self._formantShift = float(shift_size)


    @property
    def useONNX(self):
        return self._useONNX

    @useONNX.setter
    def useONNX(self, enabled: str):
        self._useONNX = int(enabled)

    @property
    def silentThreshold(self):
        return self._silentThreshold

    @silentThreshold.setter
    def silentThreshold(self, threshold: str):
        self._silentThreshold = int(threshold)

    @property
    def indexRatio(self):
        return self._indexRatio

    @indexRatio.setter
    def indexRatio(self, ratio: str):
        self._indexRatio = float(ratio)

    @property
    def indexTopK(self) -> int:
        return self._indexTopK

    @indexTopK.setter
    def indexTopK(self, val: Any):
        try:
            self._indexTopK = max(1, min(16, int(float(val))))
        except (ValueError, TypeError):
            pass

    @property
    def indexGateStrength(self) -> float:
        return self._indexGateStrength

    @indexGateStrength.setter
    def indexGateStrength(self, val: Any):
        try:
            self._indexGateStrength = max(0.0, min(1.0, float(val)))
        except (ValueError, TypeError):
            pass

    @property
    def indexSmooth(self) -> float:
        return self._indexSmooth

    @indexSmooth.setter
    def indexSmooth(self, val: Any):
        try:
            self._indexSmooth = max(0.0, min(1.0, float(val)))
        except (ValueError, TypeError):
            pass

    @property
    def indexSearchDevice(self) -> str:
        return self._indexSearchDevice

    @indexSearchDevice.setter
    def indexSearchDevice(self, val: Any):
        normalized = str(val).strip().lower()
        if normalized in ("auto", "gpu", "cpu"):
            self._indexSearchDevice = normalized

    @property
    def protect(self):
        return self._protect

    @protect.setter
    def protect(self, protect: str):
        self._protect = float(protect)

    @property
    def silenceFront(self):
        return self._silenceFront

    @silenceFront.setter
    def silenceFront(self, enable: str):
        self._silenceFront = int(enable)

    # Audio Effects settings
    _audioEffects: list = []

    @property
    def audioEffects(self):
        return self._audioEffects

    @audioEffects.setter
    def audioEffects(self, effects: str | dict | list):
        if isinstance(effects, str):
            import json
            effects = json.loads(effects)
        self._audioEffects = effects if effects else []

    @property
    def pitchExtractors(self) -> Dict[str, Dict[str, Any]]:
        """Return pitch extractors with their information and download status."""
        from downloader.ModelManager import ModelManager
        return ModelManager.get_pitch_extractors()
    
    @pitchExtractors.setter
    def pitchExtractors(self, value):
        # This is a no-op setter to prevent errors when client tries to set this read-only property
        pass
    
    @property
    def embedders(self) -> Dict[str, Dict[str, Any]]:
        """Return embedders with their information and download status."""
        from downloader.ModelManager import ModelManager
        return ModelManager.get_embedders()
    
    @embedders.setter
    def embedders(self, value):
        # This is a no-op setter to prevent errors when client tries to set this read-only property
        pass

    # Formant Profile Settings
    _formantProfileActive: bool = False
    _formantProfileTargetEnvelope: str = "[]"
    _formantProfileTargetSr: int = 0
    _formantProfileInputEnvelope: str = "[]"
    _formantProfileInputSr: int = 0
    _formantProfileStrength: float = 0.35
    _formantProfilePitchStats: str = "{}"
    _formantProfilePitchScale: float = 1.0
    _formantProfilePitchOffset: float = 0.0
    _formantProfilePitchMode: str = "speech"
    _formantProfileFormantShift: float = 0.0

    @property
    def formantProfileActive(self):
        return self._formantProfileActive

    @formantProfileActive.setter
    def formantProfileActive(self, val: Any):
        if isinstance(val, bool):
            self._formantProfileActive = val
        elif isinstance(val, int):
            self._formantProfileActive = bool(val)
        else:
            self._formantProfileActive = str(val).lower() == "true" or str(val) == "1"

    @property
    def formantProfileTargetEnvelope(self):
        return self._formantProfileTargetEnvelope

    @formantProfileTargetEnvelope.setter
    def formantProfileTargetEnvelope(self, val: Any):
        self._formantProfileTargetEnvelope = str(val)

    @property
    def formantProfileTargetSr(self):
        return self._formantProfileTargetSr

    @formantProfileTargetSr.setter
    def formantProfileTargetSr(self, val: Any):
        self._formantProfileTargetSr = int(val)

    @property
    def formantProfileInputEnvelope(self):
        return self._formantProfileInputEnvelope

    @formantProfileInputEnvelope.setter
    def formantProfileInputEnvelope(self, val: Any):
        self._formantProfileInputEnvelope = str(val)

    @property
    def formantProfileInputSr(self):
        return self._formantProfileInputSr

    @formantProfileInputSr.setter
    def formantProfileInputSr(self, val: Any):
        self._formantProfileInputSr = int(val)

    @property
    def formantProfileStrength(self):
        return self._formantProfileStrength

    @formantProfileStrength.setter
    def formantProfileStrength(self, val: Any):
        try:
            self._formantProfileStrength = float(val)
        except (ValueError, TypeError):
            pass

    @property
    def formantProfilePitchStats(self):
        return self._formantProfilePitchStats

    @formantProfilePitchStats.setter
    def formantProfilePitchStats(self, val: Any):
        self._formantProfilePitchStats = str(val) if val is not None else "{}"

    @property
    def formantProfilePitchScale(self):
        return self._formantProfilePitchScale

    @formantProfilePitchScale.setter
    def formantProfilePitchScale(self, val: Any):
        try:
            self._formantProfilePitchScale = max(0.30, min(1.50, float(val)))
        except (ValueError, TypeError):
            pass

    @property
    def formantProfilePitchOffset(self):
        return self._formantProfilePitchOffset

    @formantProfilePitchOffset.setter
    def formantProfilePitchOffset(self, val: Any):
        try:
            self._formantProfilePitchOffset = max(-6.0, min(6.0, float(val)))
        except (ValueError, TypeError):
            pass

    @property
    def formantProfilePitchMode(self):
        return self._formantProfilePitchMode

    @formantProfilePitchMode.setter
    def formantProfilePitchMode(self, val: Any):
        self._formantProfilePitchMode = "singing" if str(val).strip().lower() == "singing" else "speech"

    @property
    def formantProfileFormantShift(self):
        return self._formantProfileFormantShift

    @formantProfileFormantShift.setter
    def formantProfileFormantShift(self, val: Any):
        try:
            self._formantProfileFormantShift = max(-3.0, min(3.0, float(val)))
        except (ValueError, TypeError):
            pass

    _agcEnabled: bool = False
    _passThroughEffects: bool = False
    _echoCancel: bool = False
    _noiseSuppression: bool = False
    _noiseSuppression2: bool = False
    _noiseSuppression2Strength: str = "medium"
    _vadEnabled: bool = False
    _vadThreshold: float = 0.45

    @property
    def agcEnabled(self) -> bool:
        return self._agcEnabled

    @agcEnabled.setter
    def agcEnabled(self, val: Any):
        self._agcEnabled = _parse_bool(val)

    @property
    def passThroughEffects(self) -> bool:
        return self._passThroughEffects

    @passThroughEffects.setter
    def passThroughEffects(self, val: Any):
        self._passThroughEffects = _parse_bool(val)

    @property
    def echoCancel(self) -> bool:
        return self._echoCancel

    @echoCancel.setter
    def echoCancel(self, val: Any):
        self._echoCancel = _parse_bool(val)

    @property
    def noiseSuppression(self) -> bool:
        return self._noiseSuppression

    @noiseSuppression.setter
    def noiseSuppression(self, val: Any):
        self._noiseSuppression = _parse_bool(val)

    @property
    def noiseSuppression2(self) -> bool:
        return self._noiseSuppression2

    @noiseSuppression2.setter
    def noiseSuppression2(self, val: Any):
        self._noiseSuppression2 = _parse_bool(val)

    @property
    def noiseSuppression2Strength(self) -> str:
        return self._noiseSuppression2Strength

    @noiseSuppression2Strength.setter
    def noiseSuppression2Strength(self, val: Any):
        s = str(val or "medium").strip().lower()
        self._noiseSuppression2Strength = s if s in ("weak", "medium", "strong") else "medium"

    @property
    def vadEnabled(self) -> bool:
        return self._vadEnabled

    @vadEnabled.setter
    def vadEnabled(self, val: Any):
        self._vadEnabled = _parse_bool(val)

    @property
    def vadThreshold(self) -> float:
        return self._vadThreshold

    @vadThreshold.setter
    def vadThreshold(self, val: Any):
        try:
            self._vadThreshold = max(0.05, min(0.95, float(val)))
        except (ValueError, TypeError):
            pass
