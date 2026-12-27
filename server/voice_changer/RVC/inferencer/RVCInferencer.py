import contextlib
import inspect
import torch
import json
from const import EnumInferenceTypes
from safetensors import safe_open
from voice_changer.common.deviceManager.DeviceManager import DeviceManager
from voice_changer.RVC.inferencer.Inferencer import Inferencer
from voice_changer.RVC.inferencer.rvc_models.infer_pack.models import SynthesizerTrnMs256NSFsid
import logging
from voice_changer.common.SafetensorsUtils import load_state_dict_compat
from voice_changer.vocoder.RefineGANVocoder import resolve_vocoder_type

logger = logging.getLogger(__name__)


class RVCInferencer(Inferencer):
    supports_init_phase: bool = True
    def load_model(self, file: str):
        device_manager = DeviceManager.get_instance()
        dev = device_manager.device
        target_dtype = device_manager.get_torch_dtype()
        is_half = target_dtype != torch.float32
        self.amp_dtype = device_manager.get_amp_dtype()
        self.set_props(EnumInferenceTypes.pyTorchRVC, file)

        # Keep torch.load for backward compatibility, but discourage the use of this loading method
        if file.endswith('.safetensors'):
            with safe_open(file, 'pt', device=str(dev) if dev.type == 'cuda' else 'cpu') as cpt:
                metadata = cpt.metadata() or {}
                config = json.loads(metadata['config'])
                raw = {k: cpt.get_tensor(k) for k in cpt.keys()}
                vocoder = resolve_vocoder_type(metadata.get('vocoder', 'embedded'), raw)
                model = SynthesizerTrnMs256NSFsid(*config, is_half=is_half, vocoder=vocoder).to(dev)
                load_state_dict_compat(model, raw, strict=False)
        else:
            cpt = torch.load(file, map_location=dev if dev.type == 'cuda' else 'cpu')
            raw = cpt["weight"]
            vocoder = resolve_vocoder_type(
                cpt.get('vocoder', 'embedded') if isinstance(cpt, dict) else 'embedded',
                raw,
            )
            model = SynthesizerTrnMs256NSFsid(*cpt["config"], is_half=is_half, vocoder=vocoder).to(dev)
            load_state_dict_compat(model, raw, strict=False)

        model.eval()
        self.is_refinegan = getattr(model, "is_refinegan", False)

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
        pitchf_t = pitchf.to(dtype=model_dtype) if pitchf is not None else pitchf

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
