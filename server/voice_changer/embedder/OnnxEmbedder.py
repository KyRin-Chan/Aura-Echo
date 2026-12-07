import logging
import numpy as np
import onnxruntime
import torch
from const import EmbedderType
from voice_changer.common.OnnxLoader import load_onnx_model
from voice_changer.common.OnnxIOHelper import (
    OnnxCudaIOBufferCache,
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
        self.onnx_session, self._bound_to_stream = create_ort_session_with_stream(
            model, so, device_manager, cuda_stream=self._cuda_stream
        )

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

    def extract_features(
        self, feats: torch.Tensor, embOutputLayer=9, useFinalProj=True
    ) -> torch.Tensor:
        target_output = self._select_output_name(embOutputLayer, useFinalProj)
        extra_feeds = self._build_extra_inputs(tuple(feats.shape), embOutputLayer)
        if feats.device.type == 'cuda':
            feats_t = feats.to(dtype=self._audio_dtype_t).contiguous()
            with ort_cuda_context(feats_t.device, self._bound_to_stream, self._cuda_stream):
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
