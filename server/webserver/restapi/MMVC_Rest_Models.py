import json
from fastapi import APIRouter
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from fastapi import Form
from voice_changer.VoiceChangerManager import VoiceChangerManager
from voice_changer.utils.LoadModelParams import LoadModelParamFile, LoadModelParams
import logging
from utils.cli_ui import format_kv_summary, format_log_value

logger = logging.getLogger(__name__)

class MMVC_Rest_Models:
    def __init__(self, voiceChangerManager: VoiceChangerManager):
        self.voiceChangerManager = voiceChangerManager
        self.router = APIRouter()
        self.router.add_api_route("/load_model", self.post_load_model, methods=["POST"]) # Get Model after upload
        self.router.add_api_route("/onnx", self.get_onnx, methods=["GET"])
        self.router.add_api_route("/merge_model", self.post_merge_models, methods=["POST"])
        self.router.add_api_route("/update_model_default", self.post_update_model_default, methods=["POST"]) # Save Settings Button
        self.router.add_api_route("/update_model_info", self.post_update_model_info, methods=["POST"])
        self.router.add_api_route("/upload_model_assets", self.post_upload_model_assets, methods=["POST"])
        self.router.add_api_route("/delete_model", self.delete_model, methods=["POST"])
        self.router.add_api_route("/reorder_models", self.post_reorder_models, methods=["POST"])
        self.router.add_api_route("/update_model_layout", self.post_update_model_layout, methods=["POST"])

    async def post_load_model(
        self,
        isHalf: bool = Form(...),
        params: str = Form(...),
    ):
        try:
            paramDict = json.loads(params)
            logger.info("Load model request: %s", format_kv_summary({
                "voiceChangerType": paramDict.get("voiceChangerType"),
                "slot": paramDict.get("modelId"),
                "files": [file.get("name") for file in paramDict.get("files", [])],
            }))
            logger.debug("Load model paramDict (full): %s", paramDict)
            loadModelparams = LoadModelParams(**paramDict)
            loadModelparams.files = [LoadModelParamFile(**x) for x in paramDict["files"]]

            model_id = await self.voiceChangerManager.load_model(loadModelparams)
            if not model_id:
                return JSONResponse(
                    status_code=400,
                    content={"status": "error", "message": "Failed to load model."}
                )
            info = self.voiceChangerManager.get_info()
            info["uploadedModelId"] = model_id
            json_compatible_item_data = jsonable_encoder(info)
            return JSONResponse(content=json_compatible_item_data)
        except Exception as e:
            logger.exception(e)

    def get_onnx(self):
        try:
            info = self.voiceChangerManager.export2onnx()
            json_compatible_item_data = jsonable_encoder(info)
            return JSONResponse(content=json_compatible_item_data)
        except Exception as e:
            logger.exception(e)

    async def post_merge_models(self, request: str = Form(...)):
        try:
            logger.info("Merge models request: %s", format_log_value(request, max_len=120))
            logger.debug("Merge models request (full): %s", request)
            info = await self.voiceChangerManager.merge_models(request)
            json_compatible_item_data = jsonable_encoder(info)
            return JSONResponse(content=json_compatible_item_data)
        except Exception as e:
            logger.exception(e)

    def post_update_model_default(self):
        try:
            info = self.voiceChangerManager.update_model_default()
            json_compatible_item_data = jsonable_encoder(info)
            return JSONResponse(content=json_compatible_item_data)
        except Exception as e:
            logger.exception(e)

    def post_update_model_info(self, newData: str = Form(...)):
        try:
            info = self.voiceChangerManager.update_model_info(newData)
            json_compatible_item_data = jsonable_encoder(info)
            return JSONResponse(content=json_compatible_item_data)
        except Exception as e:
            logger.exception(e)

    def post_upload_model_assets(self, params: str = Form(...)):
        try:
            info = self.voiceChangerManager.upload_model_assets(params)
            json_compatible_item_data = jsonable_encoder(info)
            return JSONResponse(content=json_compatible_item_data)
        except Exception as e:
            logger.exception(e)

    def delete_model(self, modelId: str = Form(...)):
        try:
            info = self.voiceChangerManager.delete_model(modelId)
            json_compatible_item_data = jsonable_encoder(info)
            return JSONResponse(content=json_compatible_item_data)
        except Exception as e:
            logger.exception(e)

    def post_reorder_models(self, order: str = Form(...)):
        try:
            order_list = json.loads(order)
            if not isinstance(order_list, list):
                return JSONResponse(
                    status_code=400,
                    content={"status": "error", "message": "order must be a JSON array"},
                )
            info = self.voiceChangerManager.reorder_models(order_list)
            json_compatible_item_data = jsonable_encoder(info)
            return JSONResponse(content=json_compatible_item_data)
        except Exception as e:
            logger.exception(e)
            return JSONResponse(
                status_code=400,
                content={"status": "error", "message": str(e)},
            )

    def post_update_model_layout(self, layout: str = Form(...)):
        try:
            layout_list = json.loads(layout)
            if not isinstance(layout_list, list):
                return JSONResponse(
                    status_code=400,
                    content={"status": "error", "message": "layout must be a JSON array"},
                )
            info = self.voiceChangerManager.update_model_layout(layout_list)
            json_compatible_item_data = jsonable_encoder(info)
            return JSONResponse(content=json_compatible_item_data)
        except Exception as e:
            logger.exception(e)
            return JSONResponse(
                status_code=400,
                content={"status": "error", "message": str(e)},
            )
