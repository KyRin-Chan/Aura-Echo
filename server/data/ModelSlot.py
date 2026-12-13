from typing import Any, TypeAlias, Union
from const import EnumInferenceTypes, EmbedderType, VoiceChangerType

from dataclasses import dataclass, asdict, field

import os
import json
import logging
import uuid
import tempfile
logger = logging.getLogger(__name__)

from voice_changer.utils.ZipUtils import sanitize_filename

MODEL_ORDER_FILENAME = "model_order.json"


def _atomic_write_json(path: str, payload: Any) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=parent, delete=False, suffix=".tmp"
        ) as f:
            tmp_path = f.name
            json.dump(payload, f, indent=4, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                logger.warning("Failed to remove temporary JSON file %s", tmp_path)
        raise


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

    def summary(self) -> str:
        label = f"{self.modelId} ({self.name})" if self.name else self.modelId
        if self.voiceChangerType:
            label += f" [{self.voiceChangerType}]"
        return label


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

    def summary(self) -> str:
        label = f"{self.modelId} ({self.name})" if self.name else self.modelId
        details = [f"RVC {self.version}" if self.version else "RVC"]
        details.extend(value for value in (self.modelType,) if value)
        if self.samplingRate > 0:
            details.append(f"{self.samplingRate}Hz")
        if self.embedder:
            details.append(str(self.embedder))
        return f"{label} [{', '.join(details)}]"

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


def _clean_layout_items(raw_items: list) -> list[dict]:
    cleaned: list[dict] = []
    seen_models: set[str] = set()
    seen_groups: set[str] = set()

    for item in raw_items:
        if isinstance(item, str):
            mid = item.strip()
            if mid and mid not in seen_models:
                seen_models.add(mid)
                cleaned.append({"type": "model", "id": mid})
            continue

        if not isinstance(item, dict):
            continue

        item_type = item.get("type")
        if item_type == "model":
            raw_id = item.get("id")
            if isinstance(raw_id, str):
                mid = raw_id.strip()
                if mid and mid not in seen_models:
                    seen_models.add(mid)
                    cleaned.append({"type": "model", "id": mid})
        elif item_type == "group":
            raw_id = item.get("id")
            gid = raw_id.strip() if isinstance(raw_id, str) else ""
            if not gid or gid in seen_groups:
                continue
            seen_groups.add(gid)
            raw_name = item.get("name", "")
            name = str(raw_name).strip() if raw_name is not None else ""
            if not name:
                name = "Group"
            collapsed = bool(item.get("collapsed", False))
            cleaned.append({
                "type": "group",
                "id": gid,
                "name": name,
                "collapsed": collapsed,
            })

    return cleaned


def loadModelLayout(model_dir: str) -> list[dict]:
    order_file = os.path.join(model_dir, MODEL_ORDER_FILENAME)
    if not os.path.exists(order_file):
        return []
    try:
        with open(order_file, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return _clean_layout_items(data)
        if isinstance(data, dict) and isinstance(data.get("items"), list):
            return _clean_layout_items(data["items"])
        return []
    except Exception as e:
        logger.warning(f"Failed to load {MODEL_ORDER_FILENAME}: {e}")
        return []


def normalizeModelLayout(raw_items: list[dict], existing_model_ids: list[str]) -> list[dict]:
    existing_set = set(existing_model_ids)
    normalized: list[dict] = []
    seen_models: set[str] = set()
    seen_groups: set[str] = set()

    if isinstance(raw_items, list):
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "model":
                raw_id = item.get("id")
                if isinstance(raw_id, str):
                    mid = raw_id.strip()
                    if mid in existing_set and mid not in seen_models:
                        seen_models.add(mid)
                        normalized.append({"type": "model", "id": mid})
            elif item_type == "group":
                raw_id = item.get("id")
                gid = raw_id.strip() if isinstance(raw_id, str) else ""
                if not gid:
                    gid = f"grp_{uuid.uuid4().hex[:8]}"
                    while gid in seen_groups:
                        gid = f"grp_{uuid.uuid4().hex[:8]}"
                elif gid in seen_groups:
                    continue
                seen_groups.add(gid)
                raw_name = item.get("name", "")
                name = str(raw_name).strip() if raw_name is not None else ""
                if not name:
                    name = "Group"
                collapsed = bool(item.get("collapsed", False))
                normalized.append({
                    "type": "group",
                    "id": gid,
                    "name": name,
                    "collapsed": collapsed,
                })

    remaining_ids = sorted(
        (mid for mid in existing_model_ids if mid not in seen_models),
        key=_natural_model_id_key,
    )
    for mid in remaining_ids:
        seen_models.add(mid)
        normalized.append({"type": "model", "id": mid})

    return normalized


def saveModelLayout(model_dir: str, items: list[dict]) -> None:
    os.makedirs(model_dir, exist_ok=True)
    order_file = os.path.join(model_dir, MODEL_ORDER_FILENAME)
    cleaned_items = _clean_layout_items(items if isinstance(items, list) else [])
    payload = {
        "version": 2,
        "items": cleaned_items,
    }
    _atomic_write_json(order_file, payload)


def loadModelOrder(model_dir: str) -> list[str]:
    return [
        item["id"]
        for item in loadModelLayout(model_dir)
        if item.get("type") == "model" and isinstance(item.get("id"), str)
    ]


def saveModelOrder(model_dir: str, order: list[str]) -> None:
    model_items: list[dict] = []
    seen: set[str] = set()
    for item in order:
        if isinstance(item, str):
            cleaned = item.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                model_items.append({"type": "model", "id": cleaned})
    saveModelLayout(model_dir, model_items)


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
    logger.debug("Saved slot %s: %s", slotInfo.summary(), slotInfo)
    slotInfoDict = asdict(slotInfo)
    _atomic_write_json(os.path.join(slotDir, "params.json"), slotInfoDict)
