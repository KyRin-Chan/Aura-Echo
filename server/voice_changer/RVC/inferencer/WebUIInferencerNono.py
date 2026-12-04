import contextlib
import torch
from const import EnumInferenceTypes

from voice_changer.common.deviceManager.DeviceManager import DeviceManager
from voice_changer.RVC.inferencer.Inferencer import Inferencer
from voice_changer.RVC.inferencer.rvc_models.infer_pack.models_onnx import SynthesizerTrnMsNSFsidM_nono


class WebUIInferencerNono(Inferencer):
    def load_model(self, file: str):
        self.set_props(EnumInferenceTypes.pyTorchWebUINono, file)

        device_manager = DeviceManager.get_instance()
        dev = device_manager.device
        target_dtype = device_manager.get_torch_dtype()
        is_half = target_dtype != torch.float32
        self.amp_dtype = device_manager.get_amp_dtype()

        cpt = torch.load(file, map_location="cpu")
        model = SynthesizerTrnMsNSFsidM_nono(**cpt["params"], is_half=is_half)

        model.eval()
        model.load_state_dict(cpt["weight"], strict=False)

        model = model.to(dev)
        if target_dtype != torch.float32:
            model = model.to(dtype=target_dtype)
        self.model_dtype = target_dtype

        self.model = model
        return self

    def infer(
        self,
        feats: torch.Tensor,
        pitch_length: torch.Tensor,
        pitch: torch.Tensor | None,
        pitchf: torch.Tensor | None,
        sid: torch.Tensor,
        skip_head: int,
        return_length: int,
        formant_length: int,
    ) -> torch.Tensor:
        model_dtype = getattr(self, "model_dtype", feats.dtype)
        feats_t = feats.to(dtype=model_dtype)
        amp_dtype = getattr(self, "amp_dtype", None)
        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
            if (amp_dtype is not None and feats_t.device.type == "cuda")
            else contextlib.nullcontext()
        )
        with amp_ctx:
            res = self.model.infer(
                feats_t,
                pitch_length,
                sid,
                skip_head=skip_head,
                return_length=return_length,
                formant_length=formant_length
            )
        return res[0][0, 0]