from const import UPLOAD_DIR
from data.ModelSlot import (
    ModelSlots,
    _validate_model_id,
    loadAllSlotInfo,
    loadModelOrder,
    saveModelOrder,
    saveSlotInfo,
)
from voice_changer.utils.ZipUtils import FileUtils, sanitize_filename
from typing import Optional, Union
import json
import os
import shutil
import logging

logger = logging.getLogger(__name__)


class ModelSlotManager:
    _instance = None

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.modelSlots = loadAllSlotInfo(self.model_dir)
        self.file_utils = FileUtils()

    @classmethod
    def get_instance(cls, model_dir: str):
        if cls._instance is None:
            cls._instance = cls(model_dir)
        return cls._instance

    def _save_model_slot(self, model_id: str, slotInfo: ModelSlots):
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
        logger.info(f"UPDATE MODEL INFO: {model_id} {key}={val}")
        slotInfo = self.get_slot_info(model_id)
        if slotInfo is None:
            logger.warning(f"Cannot update model info; modelId not found: {model_id!r}")
            return
        if key == "speakers":
            setattr(slotInfo, key, json.loads(val))
        else:
            setattr(slotInfo, key, val)
        self._save_model_slot(model_id, slotInfo)

    def append_to_order(self, model_id: str):
        model_id = _validate_model_id(model_id)
        self.modelSlots = loadAllSlotInfo(self.model_dir)
        existing_ids = [s.modelId for s in self.modelSlots]
        order = loadModelOrder(self.model_dir)
        if not order:
            order = list(existing_ids)
        if model_id not in order:
            order.append(model_id)
        saveModelOrder(self.model_dir, order)
        self.modelSlots = loadAllSlotInfo(self.model_dir)

    def remove_from_order(self, model_id: str):
        model_id = _validate_model_id(model_id)
        order = [mid for mid in loadModelOrder(self.model_dir) if mid != model_id]
        saveModelOrder(self.model_dir, order)
        self.modelSlots = loadAllSlotInfo(self.model_dir)

    def reorder_models(self, order: list[str]) -> list[ModelSlots]:
        current_slots = loadAllSlotInfo(self.model_dir)
        existing_ids = [s.modelId for s in current_slots]
        existing_set = set(existing_ids)

        normalized: list[str] = []
        seen: set[str] = set()
        for raw_id in order:
            if not isinstance(raw_id, str):
                continue
            mid = raw_id.strip()
            if mid in existing_set and mid not in seen:
                normalized.append(mid)
                seen.add(mid)

        for mid in existing_ids:
            if mid not in seen:
                normalized.append(mid)
                seen.add(mid)

        saveModelOrder(self.model_dir, normalized)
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

    def store_model_assets(self, params: Union[str, dict]):
        if isinstance(params, str):
            params_dict = json.loads(params)
        else:
            params_dict = params
        upload_path = os.path.join(UPLOAD_DIR, params_dict["file"])
        model_id = _validate_model_id(str(params_dict["modelId"]))
        store_dir = os.path.join(self.model_dir, model_id)
        
        # Ensure directory exists
        self.file_utils.ensure_directory(store_dir)
        
        slot_info = self.get_slot_info(model_id)
        if slot_info is None:
            raise ValueError(f"Model not found: {model_id}")
        
        # Handle zip files
        if params_dict["file"].lower().endswith('.zip'):
            # Extract zip file
            model_file, index_file = self._extract_zip_file(upload_path, store_dir)
            
            # Update slot info with found files
            if model_file:
                if model_file.endswith('.onnx'):
                    slot_info.modelFileOnnx = model_file
                    slot_info.isONNX = True
                else:
                    slot_info.modelFile = model_file
                    slot_info.isONNX = False
            
            if index_file:
                slot_info.indexFile = index_file
            
            # Clean up the uploaded zip file after successful extraction
            try:
                os.remove(upload_path)
            except Exception as e:
                logger.warning(f"Failed to remove uploaded zip file {upload_path}: {e}")
        else:
            # Handle single file uploads
            sanitized_name = sanitize_filename(params_dict["file"])
            file_extension = os.path.splitext(sanitized_name)[1].lower()
            dest_path = os.path.join(store_dir, sanitized_name)
            
            # Move the uploaded file to the model directory
            shutil.move(upload_path, dest_path)
            
            # Update slot info based on file type / asset name
            if params_dict.get("name") == "iconFile":
                slot_info.iconFile = sanitized_name
            elif file_extension == '.onnx':
                slot_info.modelFileOnnx = sanitized_name
                slot_info.isONNX = True
            elif file_extension == '.index':
                slot_info.indexFile = sanitized_name
            else:  # Assume it's a model file if not index or onnx
                slot_info.modelFile = sanitized_name
                slot_info.isONNX = False
        
        # Save the updated slot info
        self._save_model_slot(model_id, slot_info)
        return slot_info
