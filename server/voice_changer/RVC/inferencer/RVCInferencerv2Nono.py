import contextlib
import torch
import json
import logging
from safetensors import safe_open
from const import EnumInferenceTypes
from voice_changer.common.deviceManager.DeviceManager import DeviceManager
from voice_changer.RVC.inferencer.Inferencer import Inferencer
from .rvc_models.infer_pack.models import SynthesizerTrnMs768NSFsid_nono
from voice_changer.common.SafetensorsUtils import load_state_dict_compat as _load_state_dict_compat

logger = logging.getLogger(__name__)

class RVCInferencerv2Nono(Inferencer):
    def load_model(self, file: str):
        device_manager = DeviceManager.get_instance()
        dev = device_manager.device
        target_dtype = device_manager.get_torch_dtype()
        is_half = target_dtype != torch.float32
        use_jit_compile = device_manager.use_jit_compile()
        self.amp_dtype = device_manager.get_amp_dtype()
        self.set_props(EnumInferenceTypes.pyTorchRVCv2Nono, file)

        # Keep torch.load for backward compatibility, but discourage the use of this loading method
        if file.endswith('.safetensors'):
            with safe_open(file, 'pt', device=str(dev) if dev.type == 'cuda' else 'cpu') as cpt:
                config = json.loads(cpt.metadata()['config'])
                model = SynthesizerTrnMs768NSFsid_nono(*config, is_half=is_half).to(dev)
                raw = {k: cpt.get_tensor(k) for k in cpt.keys()}
                _load_state_dict_compat(model, raw, strict=False)
        else:
            cpt = torch.load(file, map_location=dev if dev.type == 'cuda' else 'cpu')
            model = SynthesizerTrnMs768NSFsid_nono(*cpt["config"], is_half=is_half).to(dev)
            _load_state_dict_compat(model, cpt["weight"], strict=False)

        model.eval()

        if target_dtype != torch.float32:
            model = model.to(dtype=target_dtype)
        self.model_dtype = target_dtype

        self.use_jit = use_jit_compile
        if use_jit_compile:
            logger.info('Compiling JIT model...')
            try:
                model = torch.jit.optimize_for_inference(torch.jit.script(model), other_methods=['infer'])
            except Exception as e:
                logger.warning(f"JIT compilation failed: {e}. Falling back to eager mode.")
                self.use_jit = False

        self.model = model
        return self

    @torch.no_grad()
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
        with torch.jit.optimized_execution(self.use_jit), amp_ctx:
            out = self.model.infer(
                feats_t,
                pitch_length,
                sid,
                skip_head=skip_head,
                return_length=return_length,
                formant_length=formant_length,
            )
            res = out[0][0, 0]
        return res
