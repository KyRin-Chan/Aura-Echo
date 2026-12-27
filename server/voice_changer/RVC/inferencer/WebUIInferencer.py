import contextlib
import inspect
import torch
from const import EnumInferenceTypes
from voice_changer.common.deviceManager.DeviceManager import DeviceManager

from voice_changer.RVC.inferencer.Inferencer import Inferencer
from voice_changer.RVC.inferencer.rvc_models.infer_pack.models_onnx import SynthesizerTrnMsNSFsidM


class WebUIInferencer(Inferencer):
    supports_init_phase: bool = True
    def load_model(self, file: str):
        self.set_props(EnumInferenceTypes.pyTorchWebUI, file)

        device_manager = DeviceManager.get_instance()
        dev = device_manager.device
        target_dtype = device_manager.get_torch_dtype()
        is_half = target_dtype != torch.float32
        self.amp_dtype = device_manager.get_amp_dtype()

        cpt = torch.load(file, map_location="cpu")
        model = SynthesizerTrnMsNSFsidM(**cpt["params"], is_half=is_half)

        model.eval()
        model.load_state_dict(cpt["weight"], strict=False)

        model = model.to(dev)
        if target_dtype != torch.float32:
            model = model.to(dtype=target_dtype)
        self.model_dtype = target_dtype

        self.model = model
        self._model_accepts_init_phase = "init_phase" in inspect.signature(self.model.infer).parameters
        return self

    def infer(
        self,
        feats: torch.Tensor,
        pitch_length: torch.Tensor,
        pitch: torch.Tensor,
        pitchf: torch.Tensor,
        sid: torch.Tensor,
        skip_head: int,
        return_length: int,
        formant_length: int,
        init_phase: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert pitch is not None or pitchf is not None, "Pitch or Pitchf is not found."

        model_dtype = getattr(self, "model_dtype", feats.dtype)
        feats_t = feats.to(dtype=model_dtype)
        pitchf_t = pitchf.to(dtype=model_dtype)
        amp_dtype = getattr(self, "amp_dtype", None)
        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
            if (amp_dtype is not None and feats_t.device.type == "cuda")
            else contextlib.nullcontext()
        )
        with amp_ctx:
            infer_kwargs = dict(
                skip_head=skip_head,
                return_length=return_length,
                formant_length=formant_length,
            )
            if getattr(self, "_model_accepts_init_phase", False):
                infer_kwargs["init_phase"] = init_phase
            res = self.model.infer(
                feats_t,
                pitch_length,
                pitch,
                pitchf_t,
                sid,
                **infer_kwargs
            )
        return res[0][0, 0]
