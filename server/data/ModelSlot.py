from typing import TypeAlias, Union
from const import EnumInferenceTypes, EmbedderType, VoiceChangerType

from dataclasses import dataclass, asdict, field

import os
import json
import logging
logger = logging.getLogger(__name__)

from voice_changer.utils.ZipUtils import sanitize_filename

MODEL_ORDER_FILENAME = "model_order.json"


def _validate_model_id(model_id: str) -> str:
    if not isinstance(model_id, str):
        raise ValueError("modelId must be a string")
    cleaned = model_id.strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned or cleaned in (".", ".."):
        raise ValueError(f"Invalid modelId: {model_id!r}")
    return cleaned


@dataclass
class ModelSlot:
    modelId: str = ""
    voiceChangerType: VoiceChangerType | None = None
    name: str = ""
    description: str = ""
    credit: str = ""
    author: str = ""
    termsOfUseUrl: str = ""
    iconFile: str = ""
    speakers: dict = field(default_factory=lambda: {})


@dataclass
class RVCModelSlot(ModelSlot):
    voiceChangerType: VoiceChangerType = "RVC"
    modelFile: str = ""
    modelFileOnnx: str = ""
    indexFile: str = ""
    defaultTune: float = 0.0
    defaultFormantShift: float = 0
    defaultIndexRatio: float = 0
    defaultProtect: float = 0.5
    isONNX: bool = False
    modelType: str = EnumInferenceTypes.pyTorchRVC.value
    modelTypeOnnx: str = EnumInferenceTypes.onnxRVC.value
    samplingRate: int = -1
    f0: bool = True
    embChannels: int = 256
    embOutputLayer: int = 9
    useFinalProj: bool = True
    deprecated: bool = False
    embedder: EmbedderType = "hubert_base"
    speakers: dict = field(default_factory=lambda: {0: "target"})
    version: str = "v2"
    vocoder: str = "embedded"
    formantInputProfileId: str = ""
    formantTargetProfileId: str = ""
    formantProfileActive: bool = False
    formantProfileStrength: float = 0.35
    formantProfilePitchScale: float = 1.0
    formantProfilePitchOffset: float = 0.0
    formantProfilePitchMode: str = "speech"
    formantProfileFormantShift: float = 0.0

ModelSlots: TypeAlias = Union[
    ModelSlot,
    RVCModelSlot,
]


def loadSlotInfo(model_dir: str, model_id: str) -> ModelSlots:
    model_id = _validate_model_id(model_id)
    slotDir = os.path.join(model_dir, model_id)
    jsonFile = os.path.join(slotDir, "params.json")
    if not os.path.exists(jsonFile):
        return ModelSlot()
    with open(jsonFile, encoding="utf-8") as f:
        jsonDict = json.load(f)
    slotInfoKey = list(ModelSlot.__annotations__.keys())
    slotInfo = ModelSlot(**{k: v for k, v in jsonDict.items() if k in slotInfoKey})
    if slotInfo.voiceChangerType == "RVC":
        slotInfoKey.extend(list(RVCModelSlot.__annotations__.keys()))
        loaded = RVCModelSlot(**{k: v for k, v in jsonDict.items() if k in slotInfoKey})
        loaded.modelId = model_id
        return loaded
    else:
        return ModelSlot()


def sanitize_and_rename_slot_files(model_dir: str, slotInfo: ModelSlots):
    if not isinstance(slotInfo, RVCModelSlot):
        return

    model_id = _validate_model_id(slotInfo.modelId)
    slotDir = os.path.join(model_dir, model_id)
    if not os.path.exists(slotDir):
        return

    changed = False

    # Check modelFile
    if slotInfo.modelFile:
        sanitized = sanitize_filename(slotInfo.modelFile)
        if sanitized != slotInfo.modelFile:
            src_path = os.path.join(slotDir, slotInfo.modelFile)
            dst_path = os.path.join(slotDir, sanitized)
            if os.path.exists(src_path):
                try:
                    logger.info(f"Renaming unsafe model file: {src_path} -> {dst_path}")
                    if os.path.exists(dst_path):
                        os.remove(dst_path)
                    os.rename(src_path, dst_path)
                    slotInfo.modelFile = sanitized
                    changed = True
                except Exception as e:
                    logger.warning(f"Failed to rename model file: {e}")
            else:
                if os.path.exists(dst_path):
                    slotInfo.modelFile = sanitized
                    changed = True

    # Check modelFileOnnx
    if slotInfo.modelFileOnnx:
        sanitized = sanitize_filename(slotInfo.modelFileOnnx)
        if sanitized != slotInfo.modelFileOnnx:
            src_path = os.path.join(slotDir, slotInfo.modelFileOnnx)
            dst_path = os.path.join(slotDir, sanitized)
            if os.path.exists(src_path):
                try:
                    logger.info(f"Renaming unsafe ONNX file: {src_path} -> {dst_path}")
                    if os.path.exists(dst_path):
                        os.remove(dst_path)
                    os.rename(src_path, dst_path)
                    slotInfo.modelFileOnnx = sanitized
                    changed = True
                except Exception as e:
                    logger.warning(f"Failed to rename ONNX file: {e}")
            else:
                if os.path.exists(dst_path):
                    slotInfo.modelFileOnnx = sanitized
                    changed = True

    # Check indexFile
    if slotInfo.indexFile:
        sanitized = sanitize_filename(slotInfo.indexFile)
        if sanitized != slotInfo.indexFile:
            src_path = os.path.join(slotDir, slotInfo.indexFile)
            dst_path = os.path.join(slotDir, sanitized)
            if os.path.exists(src_path):
                try:
                    logger.info(f"Renaming unsafe index file: {src_path} -> {dst_path}")
                    if os.path.exists(dst_path):
                        os.remove(dst_path)
                    os.rename(src_path, dst_path)
                    slotInfo.indexFile = sanitized
                    changed = True
                except Exception as e:
                    logger.warning(f"Failed to rename index file: {e}")
            else:
                if os.path.exists(dst_path):
                    slotInfo.indexFile = sanitized
                    changed = True

    # Check iconFile
    if slotInfo.iconFile:
        sanitized = sanitize_filename(slotInfo.iconFile)
        if sanitized != slotInfo.iconFile:
            src_path = os.path.join(slotDir, slotInfo.iconFile)
            dst_path = os.path.join(slotDir, sanitized)
            if os.path.exists(src_path):
                try:
                    logger.info(f"Renaming unsafe icon file: {src_path} -> {dst_path}")
                    if os.path.exists(dst_path):
                        os.remove(dst_path)
                    os.rename(src_path, dst_path)
                    slotInfo.iconFile = sanitized
                    changed = True
                except Exception as e:
                    logger.warning(f"Failed to rename icon file: {e}")
            else:
                if os.path.exists(dst_path):
                    slotInfo.iconFile = sanitized
                    changed = True

    if changed:
        saveSlotInfo(model_dir, model_id, slotInfo)


def loadModelOrder(model_dir: str) -> list[str]:
    order_file = os.path.join(model_dir, MODEL_ORDER_FILENAME)
    if not os.path.exists(order_file):
        return []
    try:
        with open(order_file, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            return []
        result: list[str] = []
        seen: set[str] = set()
        for item in data:
            if isinstance(item, str):
                cleaned = item.strip()
                if cleaned and cleaned not in seen:
                    seen.add(cleaned)
                    result.append(cleaned)
        return result
    except Exception as e:
        logger.warning(f"Failed to load {MODEL_ORDER_FILENAME}: {e}")
        return []


def saveModelOrder(model_dir: str, order: list[str]) -> None:
    os.makedirs(model_dir, exist_ok=True)
    order_file = os.path.join(model_dir, MODEL_ORDER_FILENAME)
    seen: set[str] = set()
    cleaned_order: list[str] = []
    for item in order:
        if isinstance(item, str):
            cleaned = item.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                cleaned_order.append(cleaned)
    with open(order_file, "w", encoding="utf-8") as f:
        json.dump(cleaned_order, f, indent=4, ensure_ascii=False)


def _natural_model_id_key(model_id: str) -> tuple[int, int | str]:
    if model_id.isdigit():
        return (0, int(model_id))
    return (1, model_id)


def loadAllSlotInfo(model_dir: str) -> list[ModelSlots]:
    if not os.path.exists(model_dir):
        return []

    slots_by_id: dict[str, ModelSlots] = {}
    for entry in os.listdir(model_dir):
        slotDir = os.path.join(model_dir, entry)
        if not os.path.isdir(slotDir):
            continue
        params_path = os.path.join(slotDir, "params.json")
        if not os.path.isfile(params_path):
            continue
        try:
            slotInfo = loadSlotInfo(model_dir, entry)
        except Exception as e:
            logger.warning(f"Failed to load model slot {entry}: {e}")
            continue
        if slotInfo.voiceChangerType is None:
            continue
        slotInfo.modelId = entry
        sanitize_and_rename_slot_files(model_dir, slotInfo)
        slots_by_id[entry] = slotInfo

    saved_order = loadModelOrder(model_dir)
    ordered: list[ModelSlots] = []
    seen: set[str] = set()

    for model_id in saved_order:
        if model_id in slots_by_id and model_id not in seen:
            ordered.append(slots_by_id[model_id])
            seen.add(model_id)

    remaining_ids = sorted(
        (mid for mid in slots_by_id.keys() if mid not in seen),
        key=_natural_model_id_key,
    )
    for model_id in remaining_ids:
        ordered.append(slots_by_id[model_id])

    return ordered


def saveSlotInfo(model_dir: str, model_id: str, slotInfo: ModelSlots):
    model_id = _validate_model_id(model_id)
    slotInfo.modelId = model_id
    slotDir = os.path.join(model_dir, model_id)
    os.makedirs(slotDir, exist_ok=True)
    logger.info(f"SlotInfo::: {slotInfo}")
    slotInfoDict = asdict(slotInfo)
    with open(os.path.join(slotDir, "params.json"), "w", encoding="utf-8") as f:
        json.dump(slotInfoDict, f, indent=4, ensure_ascii=False)
