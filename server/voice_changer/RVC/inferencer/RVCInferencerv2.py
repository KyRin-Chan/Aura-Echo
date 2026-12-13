import contextlib
import torch
import json
import logging
from safetensors import safe_open
from const import EnumInferenceTypes
from voice_changer.common.JitCache import get_jit_cache_path, load_jit_cache, save_jit_cache
from voice_changer.common.TorchUtils import StaticCUDAGraphRunner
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

    def _get_graph_runner(self, device: torch.device) -> StaticCUDAGraphRunner | None:
        """Lazily create the CUDA Graph runner when enabled (opt-in) and on a CUDA device."""
        if device.type != "cuda" or not DeviceManager.get_instance().use_cuda_graph():
            return None
        runner = getattr(self, "_cuda_graph_runner", None)
        if runner is None:
            # TorchScript's profiling executor needs several runs before kernels are stable.
            runner = StaticCUDAGraphRunner(
                self._graph_fn,
                warmup_steps=5 if getattr(self, "use_jit", False) else 3,
                name="RVCv2",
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
        pitch: torch.Tensor,
        pitchf_t: torch.Tensor,
        sid: torch.Tensor,
        skip_head: int,
        return_length: int,
        formant_length: int,
        init_phase: torch.Tensor | None,
        autocast_cache: bool = True,
    ) -> torch.Tensor:
        amp_dtype = getattr(self, "amp_dtype", None)
        amp_ctx = (
            # The autocast weight-cast cache must be off inside CUDA Graph capture (cached casts would
            # live in the graph's private pool and be freed/overwritten afterwards).
            torch.amp.autocast(device_type="cuda", dtype=amp_dtype, cache_enabled=autocast_cache)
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
            return out[0][0, 0]

    def _graph_fn(self, *args) -> torch.Tensor:
        # args = (feats, pitch_length, pitch, pitchf, sid[, init_phase], skip_head, return_length, formant_length)
        *tensors, skip_head, return_length, formant_length = args
        init_phase = tensors[5] if len(tensors) > 5 else None
        return self._run_model(
            tensors[0], tensors[1], tensors[2], tensors[3], tensors[4],
            skip_head, return_length, formant_length, init_phase,
            autocast_cache=False,
        )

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

        # Graph-safe core: TextEncoder -> flow -> NSF decoder (static shapes, device-only ops).
        # Pitch extraction / index search / smoothing stay eager in Pipeline (host syncs, dynamic flow).
        runner = (
            self._get_graph_runner(feats_t.device)
            if (pitch is not None and pitchf_t is not None)
            else None
        )
        if runner is not None:
            tensors = (feats_t, pitch_length, pitch, pitchf_t, sid)
            if init_phase is not None:
                tensors = tensors + (init_phase,)
            return runner.run(tensors, (int(skip_head), int(return_length), int(formant_length)))

        return self._run_model(
            feats_t, pitch_length, pitch, pitchf_t, sid,
            skip_head, return_length, formant_length, init_phase,
        )
