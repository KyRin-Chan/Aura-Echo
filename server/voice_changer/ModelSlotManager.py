from const import UPLOAD_DIR
from data.ModelSlot import (
    ModelSlots,
    _validate_model_id,
    loadAllSlotInfo,
    loadModelLayout,
    loadModelOrder,
    normalizeModelLayout,
    saveModelLayout,
    saveModelOrder,
    saveSlotInfo,
)
from voice_changer.utils.ZipUtils import FileUtils, sanitize_filename
from typing import Optional, Union
import json
import os
import shutil
import logging
import threading
import time
from utils.cli_ui import format_log_value

logger = logging.getLogger(__name__)


class ModelSlotManager:
    _instance = None

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.modelSlots = loadAllSlotInfo(self.model_dir)
        self.file_utils = FileUtils()
        self._lock = threading.RLock()

    @classmethod
    def get_instance(cls, model_dir: str):
        if cls._instance is None:
            cls._instance = cls(model_dir)
        return cls._instance

    def _save_model_slot(self, model_id: str, slotInfo: ModelSlots):
        with self._lock:
            saveSlotInfo(self.model_dir, model_id, slotInfo)
            self.modelSlots = loadAllSlotInfo(self.model_dir)

    def _load_model_slot(self, model_id: str) -> Optional[ModelSlots]:
        for slot in self.modelSlots:
            if slot.modelId == model_id:
                return slot
        return None

    def getAllSlotInfo(self, reload: bool = False):
        if reload:
            self.modelSlots = loadAllSlotInfo(self.model_dir)
        return self.modelSlots

    def get_slot_info(self, model_id: str) -> Optional[ModelSlots]:
        if not model_id:
            return None
        return self._load_model_slot(str(model_id).strip())

    def save_model_slot(self, model_id: str, slotInfo: ModelSlots):
        self._save_model_slot(model_id, slotInfo)

    def update_model_info(self, model_id: str, key: str, val):
        with self._lock:
            slotInfo = self.get_slot_info(model_id)
            if slotInfo is None:
                logger.warning(f"Cannot update model info; modelId not found: {model_id!r}")
                return
            new_val = json.loads(val) if key == "speakers" else val
            old_val = getattr(slotInfo, key, None)
            setattr(slotInfo, key, new_val)
            self._save_model_slot(model_id, slotInfo)
            label = f"{model_id} ({slotInfo.name})" if slotInfo.name else model_id
            if old_val == new_val:
                logger.debug("Slot %s unchanged: %s=%s", label, key, format_log_value(new_val))
            else:
                logger.info(
                    "Updated slot %s: %s %s -> %s",
                    label,
                    key,
                    format_log_value(old_val),
                    format_log_value(new_val),
                )

    def get_model_layout(self) -> list[dict]:
        existing_ids = [s.modelId for s in self.modelSlots]
        return normalizeModelLayout(loadModelLayout(self.model_dir), existing_ids)

    def update_model_layout(self, items: list[dict]) -> list[dict]:
        with self._lock:
            current_slots = loadAllSlotInfo(self.model_dir)
            existing_ids = [s.modelId for s in current_slots]
            normalized = normalizeModelLayout(items, existing_ids)
            saveModelLayout(self.model_dir, normalized)
            self.modelSlots = loadAllSlotInfo(self.model_dir)
            return normalized

    def append_to_order(self, model_id: str):
        with self._lock:
            model_id = _validate_model_id(model_id)
            self.modelSlots = loadAllSlotInfo(self.model_dir)
            existing_ids = [s.modelId for s in self.modelSlots]
            layout = loadModelLayout(self.model_dir)
            if not layout:
                layout = [{"type": "model", "id": mid} for mid in existing_ids]
            normalized = normalizeModelLayout(layout, existing_ids)
            if not any(item.get("type") == "model" and item.get("id") == model_id for item in normalized):
                normalized.append({"type": "model", "id": model_id})
            saveModelLayout(self.model_dir, normalized)
            self.modelSlots = loadAllSlotInfo(self.model_dir)

    def remove_from_order(self, model_id: str):
        with self._lock:
            model_id = _validate_model_id(model_id)
            layout = loadModelLayout(self.model_dir)
            filtered = [
                item
                for item in layout
                if not (item.get("type") == "model" and item.get("id") == model_id)
            ]
            saveModelLayout(self.model_dir, filtered)
            self.modelSlots = loadAllSlotInfo(self.model_dir)

    def reorder_models(self, order: list[str]) -> list[ModelSlots]:
        with self._lock:
            return self._reorder_models_locked(order)

    def _reorder_models_locked(self, order: list[str]) -> list[ModelSlots]:
        current_slots = loadAllSlotInfo(self.model_dir)
        existing_ids = [s.modelId for s in current_slots]
        existing_set = set(existing_ids)

        normalized_order: list[str] = []
        seen: set[str] = set()
        for raw_id in order:
            if not isinstance(raw_id, str):
                continue
            mid = raw_id.strip()
            if mid in existing_set and mid not in seen:
                normalized_order.append(mid)
                seen.add(mid)

        for mid in existing_ids:
            if mid not in seen:
                normalized_order.append(mid)
                seen.add(mid)

        current_layout = loadModelLayout(self.model_dir)
        if any(item.get("type") == "group" for item in current_layout):
            order_iter = iter(normalized_order)
            merged_layout: list[dict] = []
            for item in current_layout:
                if item.get("type") == "group":
                    merged_layout.append(item)
                elif item.get("type") == "model":
                    next_mid = next(order_iter, None)
                    if next_mid is not None:
                        merged_layout.append({"type": "model", "id": next_mid})
            for remaining_mid in order_iter:
                merged_layout.append({"type": "model", "id": remaining_mid})
            final_layout = normalizeModelLayout(merged_layout, existing_ids)
            saveModelLayout(self.model_dir, final_layout)
        else:
            saveModelOrder(self.model_dir, normalized_order)

        self.modelSlots = loadAllSlotInfo(self.model_dir)
        return self.modelSlots

    def _extract_zip_file(self, zip_path: str, extract_to: str) -> tuple[Optional[str], Optional[str]]:
        """Extract zip file and return paths to model and index files if found."""
        result = self.file_utils.extract_zip(
            zip_path=zip_path,
            extract_to=extract_to,
            allowed_model_extensions={'.pth', '.safetensors', '.onnx'},
            allowed_index_extensions={'.index'}
        )
        
        if not result['success']:
            logger.warning(f"Failed to extract ZIP file: {result.get('error')}")
            return None, None
            
        return result['model_file'], result['index_file']

    @staticmethod
    def _resolve_safe_path(base_dir: str, rel_or_name: str) -> str:
        if not isinstance(rel_or_name, str) or not rel_or_name.strip():
            raise ValueError("Path must be a non-empty relative path")
        normalized = rel_or_name.strip()
        if os.path.isabs(normalized) or os.path.splitdrive(normalized)[0]:
            raise ValueError(f"Absolute paths are not allowed: {rel_or_name!r}")
        parts = normalized.replace("\\", "/").split("/")
        if any(part == ".." for part in parts):
            raise ValueError(f"Path traversal is not allowed: {rel_or_name!r}")
        real_base = os.path.realpath(base_dir)
        real_target = os.path.realpath(os.path.join(real_base, normalized))
        try:
            inside = os.path.commonpath([real_base, real_target]) == real_base
        except ValueError:
            inside = False
        if not inside:
            raise ValueError(f"Path escapes base directory: {rel_or_name!r}")
        return real_target

    @staticmethod
    def _move_to_standard_path(src_path: str, dest_path: str):
        """Move or replace a file at dest_path safely across filesystems and on Windows."""
        if os.path.normcase(os.path.abspath(src_path)) == os.path.normcase(os.path.abspath(dest_path)):
            if os.path.basename(src_path) != os.path.basename(dest_path):
                os.replace(src_path, dest_path)
            return
        if os.path.exists(dest_path):
            os.remove(dest_path)
        shutil.move(src_path, dest_path)

    def cleanup_orphan_slot_files(self, model_id: str) -> list[str]:
        with self._lock:
            clean_id = _validate_model_id(model_id)
            slot_dir = self._resolve_safe_path(self.model_dir, clean_id)
            slot_info = self.get_slot_info(clean_id)
            if slot_info is None or not os.path.isdir(slot_dir):
                return []

            def normalized_relative(path: str) -> str:
                return os.path.normcase(path.replace("\\", "/"))

            retained = {normalized_relative("params.json")}
            for field in ("modelFile", "modelFileOnnx", "indexFile", "iconFile"):
                value = getattr(slot_info, field, None)
                if isinstance(value, str) and value.strip():
                    retained.add(normalized_relative(value.strip()))

            asset_extensions = {
                ".pth", ".pt", ".safetensors", ".onnx", ".index",
                ".png", ".jpg", ".jpeg", ".webp", ".gif",
            }
            slot_real = os.path.realpath(slot_dir)
            removed: list[str] = []
            for root, _, files in os.walk(slot_dir):
                for filename in files:
                    path = os.path.join(root, filename)
                    relative_path = os.path.relpath(path, slot_dir).replace("\\", "/")
                    extension = os.path.splitext(filename)[1].lower()
                    if extension not in {".tmp", ".part"} and not (
                        extension in asset_extensions
                        and normalized_relative(relative_path) not in retained
                    ):
                        continue
                    real_path = os.path.realpath(path)
                    try:
                        if os.path.commonpath([slot_real, real_path]) != slot_real:
                            continue
                    except ValueError:
                        continue
                    try:
                        os.remove(path)
                        removed.append(relative_path)
                    except Exception as e:
                        logger.warning("Failed to remove orphan slot file %s: %s", path, e)
            return sorted(removed)

    def cleanup_stale_temp_files(self, max_age_sec: float = 3600.0) -> int:
        with self._lock:
            now = time.time()
            removed_count = 0
            if not os.path.isdir(self.model_dir):
                return 0
            roots = [self.model_dir]
            try:
                roots.extend(
                    os.path.join(self.model_dir, entry)
                    for entry in os.listdir(self.model_dir)
                    if os.path.isdir(os.path.join(self.model_dir, entry))
                    and not os.path.islink(os.path.join(self.model_dir, entry))
                )
            except OSError as e:
                logger.warning("Failed to scan model directory %s: %s", self.model_dir, e)
                return 0
            for root in roots:
                try:
                    entries = os.listdir(root)
                except OSError as e:
                    logger.warning("Failed to scan model directory %s: %s", root, e)
                    continue
                for filename in entries:
                    path = os.path.join(root, filename)
                    if os.path.splitext(filename)[1].lower() not in {".tmp", ".part"}:
                        continue
                    try:
                        if not os.path.isfile(path) or os.path.islink(path):
                            continue
                        if now - os.stat(path).st_mtime <= max_age_sec:
                            continue
                        os.remove(path)
                        removed_count += 1
                    except Exception as e:
                        logger.warning("Failed to remove stale temporary file %s: %s", path, e)
            return removed_count

    def store_model_assets(self, params: Union[str, dict]):
        with self._lock:
            return self._store_model_assets_locked(params)

    def _store_model_assets_locked(self, params: Union[str, dict]):
        if isinstance(params, str):
            params_dict = json.loads(params)
        else:
            params_dict = params
        upload_path = self._resolve_safe_path(UPLOAD_DIR, params_dict["file"])
        model_id = _validate_model_id(str(params_dict["modelId"]))
        store_dir = self._resolve_safe_path(self.model_dir, model_id)
        
        # Ensure directory exists
        self.file_utils.ensure_directory(store_dir)
        
        slot_info = self.get_slot_info(model_id)
        if slot_info is None:
            raise ValueError(f"Model not found: {model_id}")
        
        # Handle zip files
        if params_dict["file"].lower().endswith('.zip'):
            # Extract zip file
            model_file, index_file = self._extract_zip_file(upload_path, store_dir)
            
            # Update slot info with standardized filenames
            if model_file:
                model_ext = os.path.splitext(model_file)[1].lower()
                std_model_name = f"model{model_ext}" if model_ext else "model"
                self._move_to_standard_path(self._resolve_safe_path(store_dir, model_file), self._resolve_safe_path(store_dir, std_model_name))
                if model_ext == '.onnx':
                    slot_info.modelFileOnnx = std_model_name
                    slot_info.isONNX = True
                else:
                    slot_info.modelFile = std_model_name
                    slot_info.isONNX = False
            
            if index_file:
                std_index_name = "model.index"
                self._move_to_standard_path(
                    self._resolve_safe_path(store_dir, index_file),
                    self._resolve_safe_path(store_dir, std_index_name),
                )
                slot_info.indexFile = std_index_name
            
            # Clean up the uploaded zip file after successful extraction
            try:
                os.remove(upload_path)
            except Exception as e:
                logger.warning(f"Failed to remove uploaded zip file {upload_path}: {e}")
        else:
            # Handle single file uploads with standardized filenames
            sanitized_name = sanitize_filename(params_dict["file"])
            file_extension = os.path.splitext(sanitized_name)[1].lower()

            if params_dict.get("name") == "iconFile":
                std_name = f"thumbnail{file_extension}" if file_extension else "thumbnail"
                if slot_info.iconFile and slot_info.iconFile != std_name:
                    old_icon_path = self._resolve_safe_path(store_dir, slot_info.iconFile)
                    if os.path.exists(old_icon_path):
                        try:
                            os.remove(old_icon_path)
                        except Exception as e:
                            logger.warning(f"Failed to remove old icon file {old_icon_path}: {e}")
                self._move_to_standard_path(upload_path, self._resolve_safe_path(store_dir, std_name))
                slot_info.iconFile = std_name
            elif file_extension == '.onnx':
                std_name = "model.onnx"
                self._move_to_standard_path(upload_path, self._resolve_safe_path(store_dir, std_name))
                slot_info.modelFileOnnx = std_name
                slot_info.isONNX = True
            elif file_extension == '.index':
                std_name = "model.index"
                self._move_to_standard_path(upload_path, self._resolve_safe_path(store_dir, std_name))
                slot_info.indexFile = std_name
            else:  # Assume it's a model file if not index or onnx
                std_name = f"model{file_extension}" if file_extension else "model"
                self._move_to_standard_path(upload_path, self._resolve_safe_path(store_dir, std_name))
                slot_info.modelFile = std_name
                slot_info.isONNX = False
        
        # Save the updated slot info
        self._save_model_slot(model_id, slot_info)
        try:
            self.cleanup_orphan_slot_files(model_id)
        except Exception as e:
            logger.warning("Failed to clean orphan files for model %s: %s", model_id, e)
        return slot_info
