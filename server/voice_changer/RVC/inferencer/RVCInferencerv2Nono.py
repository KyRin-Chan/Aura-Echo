import contextlib
import torch
import json
import logging
from safetensors import safe_open
from const import EnumInferenceTypes
from voice_changer.common.TorchUtils import StaticCUDAGraphRunner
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

    def _get_graph_runner(self, device: torch.device) -> StaticCUDAGraphRunner | None:
        if device.type != "cuda" or not DeviceManager.get_instance().use_cuda_graph():
            return None
        runner = getattr(self, "_cuda_graph_runner", None)
        if runner is None:
            runner = StaticCUDAGraphRunner(
                self._graph_fn,
                warmup_steps=5 if getattr(self, "use_jit", False) else 3,
                name="RVCv2Nono",
                max_graphs=4,
            )
            self._cuda_graph_runner = runner
        return runner

    def reset_cuda_graph(self) -> None:
        runner = getattr(self, "_cuda_graph_runner", None)
        if runner is not None:
            runner.reset()

    def close(self) -> None:
        self.reset_cuda_graph()
        self._cuda_graph_runner = None
        self.model = None

    def _run_model(
        self,
        feats_t: torch.Tensor,
        pitch_length: torch.Tensor,
        sid: torch.Tensor,
        skip_head: int,
        return_length: int,
        formant_length: int,
        autocast_cache: bool = True,
    ) -> torch.Tensor:
        amp_dtype = getattr(self, "amp_dtype", None)
        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=amp_dtype, cache_enabled=autocast_cache)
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
            return out[0][0, 0]

    def _graph_fn(self, feats_t, pitch_length, sid, skip_head, return_length, formant_length) -> torch.Tensor:
        return self._run_model(
            feats_t, pitch_length, sid, skip_head, return_length, formant_length, autocast_cache=False
        )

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

        runner = self._get_graph_runner(feats_t.device)
        if runner is not None:
            return runner.run(
                (feats_t, pitch_length, sid),
                (int(skip_head), int(return_length), int(formant_length)),
            )
        return self._run_model(feats_t, pitch_length, sid, skip_head, return_length, formant_length)
