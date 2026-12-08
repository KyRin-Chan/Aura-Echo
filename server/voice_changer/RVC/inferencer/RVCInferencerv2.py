import contextlib
import torch
import json
import logging
from safetensors import safe_open
from const import EnumInferenceTypes
from voice_changer.common.JitCache import get_jit_cache_path, load_jit_cache, save_jit_cache
from voice_changer.common.deviceManager.DeviceManager import DeviceManager
from voice_changer.RVC.inferencer.Inferencer import Inferencer
from .rvc_models.infer_pack.models import SynthesizerTrnMs768NSFsid
from voice_changer.common.SafetensorsUtils import load_state_dict_compat as _load_state_dict_compat
from voice_changer.vocoder.RefineGANVocoder import resolve_vocoder_type

logger = logging.getLogger(__name__)


class RVCInferencerv2(Inferencer):
    supports_init_phase: bool = True

    def load_model(self, file: str):
        device_manager = DeviceManager.get_instance()
        dev = device_manager.device
        target_dtype = device_manager.get_torch_dtype()
        is_half = target_dtype != torch.float32
        use_jit_compile = device_manager.use_jit_compile()
        self.amp_dtype = device_manager.get_amp_dtype()
        self.set_props(EnumInferenceTypes.pyTorchRVCv2, file)

        cache_path = get_jit_cache_path("rvc_v2_jit_v1", file, dev, target_dtype) if use_jit_compile else None
        cached = (
            load_jit_cache(cache_path, dev, extra_files={"meta.json": ""}, required_attr="infer")
            if cache_path
            else None
        )
        if cached is not None:
            model, extra_files, elapsed_ms = cached
            meta_raw = extra_files.get("meta.json", b"")
            if isinstance(meta_raw, bytes):
                meta_raw = meta_raw.decode("utf-8", errors="ignore")
            meta = json.loads(meta_raw) if meta_raw else {}
            self.is_refinegan = bool(meta.get("is_refinegan", False))
            self.model_dtype = target_dtype
            self.use_jit = True
            self.model = model
            logger.info(f"Loaded cached JIT model from {cache_path} in {elapsed_ms:.1f} ms.")
            return self

        # Keep torch.load for backward compatibility, but discourage the use of this loading method
        if file.endswith('.safetensors'):
            with safe_open(file, 'pt', device=str(dev) if dev.type == 'cuda' else 'cpu') as cpt:
                metadata = cpt.metadata() or {}
                config = json.loads(metadata['config'])
                raw = {k: cpt.get_tensor(k) for k in cpt.keys()}
                vocoder = resolve_vocoder_type(metadata.get('vocoder', 'embedded'), raw)
                model = SynthesizerTrnMs768NSFsid(*config, is_half=is_half, vocoder=vocoder).to(dev)
                _load_state_dict_compat(model, raw, strict=False)
        else:
            cpt = torch.load(file, map_location=dev if dev.type == 'cuda' else 'cpu')
            raw = cpt["weight"]
            vocoder = resolve_vocoder_type(
                cpt.get('vocoder', 'embedded') if isinstance(cpt, dict) else 'embedded',
                raw,
            )
            model = SynthesizerTrnMs768NSFsid(*cpt["config"], is_half=is_half, vocoder=vocoder).to(dev)
            _load_state_dict_compat(model, raw, strict=False)

        model.eval()
        self.is_refinegan = getattr(model, "is_refinegan", False)

        if target_dtype != torch.float32:
            model = model.to(dtype=target_dtype)
        self.model_dtype = target_dtype

        self.use_jit = use_jit_compile
        if use_jit_compile:
            logger.info('Compiling JIT model...')
            try:
                model = torch.jit.optimize_for_inference(
                    torch.jit.script(model),
                    other_methods=['infer'],
                )
                if cache_path:
                    extra_files = {"meta.json": json.dumps({"is_refinegan": self.is_refinegan})}
                    if save_jit_cache(model, cache_path, extra_files=extra_files):
                        logger.info(f"Saved compiled JIT model cache to {cache_path}")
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
        with torch.jit.optimized_execution(self.use_jit), amp_ctx:
            out = self.model.infer(
                feats_t,
                pitch_length,
                pitch,
                pitchf_t,
                sid,
                skip_head=skip_head,
                return_length=return_length,
                formant_length=formant_length,
                init_phase=init_phase,
            )
            res = out[0][0, 0]
        return res
