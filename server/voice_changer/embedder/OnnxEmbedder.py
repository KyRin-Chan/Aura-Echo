import logging
import threading
import numpy as np
import onnxruntime
import torch
from const import EmbedderType
from voice_changer.common.OnnxLoader import load_onnx_model
from voice_changer.common.OnnxIOHelper import (
    OnnxCudaIOBufferCache,
    ort_value_to_torch,
    create_ort_session_with_stream,
    ort_cuda_context,
)
from voice_changer.common.deviceManager.DeviceManager import DeviceManager
from voice_changer.embedder.Embedder import Embedder

logger = logging.getLogger(__name__)

_ORT_TYPE_TO_NP = {
    "tensor(float16)": np.float16,
    "tensor(float)": np.float32,
    "tensor(double)": np.float64,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
    "tensor(int16)": np.int16,
    "tensor(uint8)": np.uint8,
    "tensor(bool)": np.bool_,
}

_ORT_TYPE_TO_TORCH = {
    "tensor(float16)": torch.float16,
    "tensor(float)": torch.float32,
    "tensor(double)": torch.float64,
    "tensor(int64)": torch.int64,
    "tensor(int32)": torch.int32,
    "tensor(int16)": torch.int16,
    "tensor(uint8)": torch.uint8,
    "tensor(bool)": torch.bool,
}

_AUXILIARY_INPUT_NAMES = {"output_layer", "layer", "padding_mask", "attention_mask"}


class OnnxEmbedder(Embedder):

    def load_model(self, file: str, embedder_type: EmbedderType = "hubert_base") -> Embedder:
        device_manager = DeviceManager.get_instance()
        self.is_half = device_manager.use_onnx_fp16()
        self._cuda_stream = device_manager.embedder_stream

        model = load_onnx_model(file, self.is_half, device_manager.is_int8_avalable())

        so = onnxruntime.SessionOptions()
        so.log_severity_level = 3
        self.fp_dtype_t = torch.float16 if self.is_half else torch.float32
        self.fp_dtype_np = np.float16 if self.is_half else np.float32
        want_graph = (
            device_manager.device.type == "cuda"
            and device_manager.use_cuda_graph()
            and "CUDAExecutionProvider" in onnxruntime.get_available_providers()
        )
        self._graph_capable = False
        try:
            self.onnx_session, self._bound_to_stream = create_ort_session_with_stream(
                model, so, device_manager, cuda_stream=self._cuda_stream, cuda_graph=want_graph
            )
        except Exception as e:
            if not want_graph:
                raise
            logger.warning(
                "[Embedder] ORT session with enable_cuda_graph failed (%s); retrying without CUDA Graph.", e
            )
            want_graph = False
            self.onnx_session, self._bound_to_stream = create_ort_session_with_stream(
                model, so, device_manager, cuda_stream=self._cuda_stream, cuda_graph=False
            )
        # ORT native CUDA Graph needs fully static GPU-resident I/O: only enabled for models with a
        # single audio input (no CPU-side auxiliary inputs) that actually run on CUDAExecutionProvider.
        if want_graph:
            only_audio = len(self.onnx_session.get_inputs()) == 1
            on_cuda = self.onnx_session.get_providers()[:1] == ["CUDAExecutionProvider"]
            if only_audio and on_cuda:
                self._graph_capable = True
            else:
                self.onnx_session, self._bound_to_stream = create_ort_session_with_stream(
                    model, so, device_manager, cuda_stream=self._cuda_stream, cuda_graph=False
                )
        self._graph_entries = {}
        self._graph_failed = set()
        self._graph_lock = threading.RLock()
        self._load_args = (file, embedder_type)
        self.cuda_graph_stats = {"captures": 0, "replays": 0, "eager": 0, "failures": 0}

        inputs = self.onnx_session.get_inputs()
        outputs = self.onnx_session.get_outputs()
        logger.info(
            "ONNX embedder '%s' inputs=%s outputs=%s",
            embedder_type,
            [(i.name, i.type, i.shape) for i in inputs],
            [(o.name, o.type, o.shape) for o in outputs],
        )

        primary_input = next(
            (inp for inp in inputs if inp.name not in _AUXILIARY_INPUT_NAMES),
            inputs[0] if inputs else None,
        )
        self._input_name = primary_input.name if primary_input is not None else "audio"
        primary_type = primary_input.type if primary_input is not None else ""
        self._audio_dtype_t = _ORT_TYPE_TO_TORCH.get(primary_type, self.fp_dtype_t)
        self._audio_dtype_np = _ORT_TYPE_TO_NP.get(primary_type, self.fp_dtype_np)

        self._extra_inputs = [
            (inp.name, inp.type, inp.shape)
            for inp in inputs
            if inp.name != self._input_name
        ]
        self._has_output_layer_input = any(
            name in ("output_layer", "layer") for name, _, _ in self._extra_inputs
        )
        self._outputs = [(o.name, o.type, o.shape) for o in outputs]
        self._output_names = [o.name for o in outputs]
        self._io_cache = OnnxCudaIOBufferCache()
        super().set_props(embedder_type, file)
        return self

    def _select_output_name(self, embOutputLayer: int, useFinalProj: bool = True) -> str:
        if not self._has_output_layer_input:
            if len(self._output_names) <= 1 or embOutputLayer == 9:
                return self._output_names[0]
            return self._output_names[1]

        if len(self._output_names) == 1:
            return self._output_names[0]

        if useFinalProj:
            for name in self._output_names:
                if "final_proj" in name.lower():
                    return name

        for name, ort_type, _ in self._outputs:
            if name != "padding_mask" and ort_type != "tensor(bool)":
                return name
        return self._output_names[0]

    def _build_extra_inputs(
        self, feats_shape: tuple[int, ...], embOutputLayer: int
    ) -> list[tuple[str, np.ndarray]]:
        feeds: list[tuple[str, np.ndarray]] = []
        for name, ort_type, shape in self._extra_inputs:
            if name in ("output_layer", "layer"):
                np_dtype = _ORT_TYPE_TO_NP.get(ort_type, np.int64)
                if not shape:
                    arr = np.array(embOutputLayer, dtype=np_dtype)
                else:
                    resolved_shape = tuple(
                        d if isinstance(d, int) and d > 0 else 1 for d in shape
                    )
                    arr = np.full(resolved_shape, embOutputLayer, dtype=np_dtype)
                feeds.append((name, arr))
            elif name == "padding_mask":
                np_dtype = _ORT_TYPE_TO_NP.get(ort_type, np.bool_)
                feeds.append((name, np.zeros(feats_shape, dtype=np_dtype)))
            elif name == "attention_mask":
                np_dtype = _ORT_TYPE_TO_NP.get(ort_type, np.int64)
                feeds.append((name, np.ones(feats_shape, dtype=np_dtype)))
            else:
                logger.warning(
                    "Unsupported extra ONNX embedder input '%s' (type=%s, shape=%s)",
                    name,
                    ort_type,
                    shape,
                )
        return feeds

    # One graph only: ORT captures in global mode and a second capture on a live session proved fragile.
    MAX_GRAPHS = 1

    def sync_cuda_graph(self) -> None:
        """Rebuild the ORT session if the CUDA Graph request changed since it was loaded."""
        want = DeviceManager.get_instance().use_cuda_graph()
        if want != self._graph_capable and getattr(self, "_load_args", None) is not None:
            file, embedder_type = self._load_args
            self.load_model(file, embedder_type)

    @staticmethod
    def _graph_run_options(graph_id: int) -> onnxruntime.RunOptions:
        ro = onnxruntime.RunOptions()
        ro.add_run_config_entry("gpu_graph_id", str(graph_id))
        return ro

    def _graph_entry(self, feats_t: torch.Tensor, target_output: str):
        """Return (entry|None). Captures lazily; keyed by (shape, output, thread_id) since ORT stores CUDA graphs per-thread."""
        shape_key = (tuple(feats_t.shape), target_output)
        key = (shape_key[0], shape_key[1], threading.get_ident())
        if shape_key in self._graph_failed:
            return None
        entry = self._graph_entries.get(key)
        if entry is not None:
            return entry
        if len(self._graph_entries) >= self.MAX_GRAPHS:
            return None
        graph_id = len(self._graph_entries)
        try:
            in_buf = feats_t.clone()
            # Probe the output shape/dtype with a non-graph run (id -1) and dynamic output binding.
            probe = self.onnx_session.io_binding()
            probe.bind_input(
                self._input_name, device_type="cuda", device_id=feats_t.device.index,
                element_type=self._audio_dtype_np, shape=tuple(in_buf.shape), buffer_ptr=in_buf.data_ptr(),
            )
            probe.bind_output(target_output, device_type="cuda", device_id=feats_t.device.index)
            self.onnx_session.run_with_iobinding(probe, self._graph_run_options(-1))
            probe_out = ort_value_to_torch(probe.get_outputs()[0], feats_t.device)
            out_buf = torch.empty_like(probe_out.contiguous())
            np_dtype = {torch.float16: np.float16, torch.float32: np.float32}[out_buf.dtype]
            binding = self.onnx_session.io_binding()
            binding.bind_input(
                self._input_name, device_type="cuda", device_id=feats_t.device.index,
                element_type=self._audio_dtype_np, shape=tuple(in_buf.shape), buffer_ptr=in_buf.data_ptr(),
            )
            binding.bind_output(
                target_output, device_type="cuda", device_id=feats_t.device.index,
                element_type=np_dtype, shape=tuple(out_buf.shape), buffer_ptr=out_buf.data_ptr(),
            )
            ro = self._graph_run_options(graph_id)
            # ORT 1.20 runs several eager passes before capturing (global capture mode).
            # Synchronize the device before and after so no async PyTorch work collides with capture.
            torch.cuda.synchronize(feats_t.device)
            for _ in range(12):
                self.onnx_session.run_with_iobinding(binding, ro)
            torch.cuda.synchronize(feats_t.device)
            entry = (in_buf, out_buf, binding, ro)
            self._graph_entries[key] = entry
            self.cuda_graph_stats["captures"] += 1
            logger.info(
                "[Embedder] ORT CUDA Graph captured: input=%s graph_id=%d thread=%d",
                shape_key[0],
                graph_id,
                key[2],
            )
            return entry
        except Exception as e:
            logger.warning("[Embedder] ORT CUDA Graph capture failed (%s); falling back to eager.", e)
            self._graph_failed.add(shape_key)
            self.cuda_graph_stats["failures"] += 1
            return None

    def needs_graph_capture(self, feats: torch.Tensor, embOutputLayer=9, useFinalProj=True) -> bool:
        """Fast check whether this (shape, output) still needs single-threaded ORT graph capture."""
        if not (self._graph_capable and feats.device.type == "cuda" and DeviceManager.get_instance().use_cuda_graph()):
            return False
        shape_key = (tuple(feats.shape), self._select_output_name(embOutputLayer, useFinalProj))
        if shape_key in self._graph_failed or len(self._graph_entries) >= self.MAX_GRAPHS:
            return False
        return not any(k[:2] == shape_key for k in self._graph_entries)

    def ensure_graph(self, feats: torch.Tensor, embOutputLayer=9, useFinalProj=True) -> None:
        """Capture the ORT graph (if needed) on the calling thread from a quiet, single-threaded point.

        ORT 1.20 stores CUDA graphs inside CUDAEP's thread_local PerThreadContext and captures with
        cudaStreamCaptureModeGlobal, so callers must invoke this on the same thread that executes
        extract_features() while no other thread runs CUDA work.
        """
        if not (self._graph_capable and feats.device.type == "cuda" and DeviceManager.get_instance().use_cuda_graph()):
            return
        target_output = self._select_output_name(embOutputLayer, useFinalProj)
        feats_t = feats.to(dtype=self._audio_dtype_t).contiguous()
        shape_key = (tuple(feats_t.shape), target_output)
        key = (shape_key[0], shape_key[1], threading.get_ident())
        if key in self._graph_entries or shape_key in self._graph_failed:
            return
        with ort_cuda_context(feats_t.device, self._bound_to_stream, self._cuda_stream):
            with self._graph_lock:
                self._graph_entry(feats_t, target_output)

    def extract_features(
        self, feats: torch.Tensor, embOutputLayer=9, useFinalProj=True
    ) -> torch.Tensor:
        target_output = self._select_output_name(embOutputLayer, useFinalProj)
        extra_feeds = self._build_extra_inputs(tuple(feats.shape), embOutputLayer)
        if feats.device.type == 'cuda':
            feats_t = feats.to(dtype=self._audio_dtype_t).contiguous()
            with ort_cuda_context(feats_t.device, self._bound_to_stream, self._cuda_stream):
                graph_ok = self._graph_capable and DeviceManager.get_instance().use_cuda_graph()
                if graph_ok:
                    with self._graph_lock:
                        # Never capture lazily here: extract_features runs concurrently with extract_pitch,
                        # and ORT captures in cudaStreamCaptureModeGlobal on its thread-local context.
                        shape_key = (tuple(feats_t.shape), target_output)
                        key = (shape_key[0], shape_key[1], threading.get_ident())
                        entry = self._graph_entries.get(key)
                        if entry is not None:
                            in_buf, out_buf, g_binding, g_ro = entry
                            try:
                                in_buf.copy_(feats_t)
                                self.onnx_session.run_with_iobinding(g_binding, g_ro)
                                self.cuda_graph_stats["replays"] += 1
                                return out_buf.clone().to(dtype=self.fp_dtype_t)
                            except Exception as e:
                                logger.warning("[Embedder] ORT CUDA Graph replay failed (%s); falling back to eager.", e)
                                self._graph_entries.pop(key, None)
                                self._graph_failed.add(shape_key)
                                self.cuda_graph_stats["failures"] += 1
                if self._graph_capable:
                    self.cuda_graph_stats["eager"] += 1
                binding = self.onnx_session.io_binding()
                binding.bind_input(
                    self._input_name,
                    device_type='cuda',
                    device_id=feats_t.device.index,
                    element_type=self._audio_dtype_np,
                    shape=tuple(feats_t.shape),
                    buffer_ptr=feats_t.data_ptr(),
                )
                for name, arr in extra_feeds:
                    binding.bind_cpu_input(name, arr)
                input_sig = (
                    (tuple(feats_t.shape), target_output, embOutputLayer)
                    if self._has_output_layer_input
                    else (tuple(feats_t.shape), target_output)
                )
                res = self._io_cache.run(
                    self.onnx_session,
                    binding,
                    [target_output],
                    input_sig,
                    feats_t.device,
                    run_options=self._graph_run_options(-1) if self._graph_capable else None,
                )[0]
        else:
            feed = {
                self._input_name: feats.to(dtype=self._audio_dtype_t).detach().cpu().numpy()
            }
            for name, arr in extra_feeds:
                feed[name] = arr
            output_np = self.onnx_session.run([target_output], feed)
            res = torch.as_tensor(output_np[0], dtype=self.fp_dtype_t, device=feats.device)

        return res.to(dtype=self.fp_dtype_t)
