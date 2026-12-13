import os
import site
import sys
import torch
import onnxruntime
import re
import threading
from typing import TypedDict, Literal, Optional
from enum import IntFlag
from const import TMP_DIR, TENSORRT_LIBS_DIR
from downloader.TensorRTManager import prune_trt_cache

try:
    import torch_directml
except ImportError:
    import voice_changer.common.deviceManager.DummyDML as torch_directml

import logging
logger = logging.getLogger(__name__)

VALID_INFERENCE_PRECISIONS = ("amp_fp16", "amp_bf16", "fp32", "fp16", "bf16")

class CoreMLFlag(IntFlag):
    USE_CPU_ONLY = 0x001
    ENABLE_ON_SUBGRAPH = 0x002
    ONLY_ENABLE_DEVICE_WITH_ANE = 0x004
    ONLY_ALLOW_STATIC_INPUT_SHAPES = 0x008
    CREATE_MLPROGRAM = 0x010

class DevicePresentation(TypedDict):
    id: int
    name: str
    memory: int
    backend: Literal['cpu', 'cuda', 'directml', 'mps']


class DeviceManager(object):
    _instance = None

    @classmethod
    def get_instance(cls):
        # TODO: Dictionary of device manager and client sessions (?)
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self.device = torch.device('cpu')
        self.cuda_enabled = torch.cuda.is_available()
        self.mps_enabled: bool = (
            getattr(torch.backends, "mps", None) is not None
            and torch.backends.mps.is_available()
        )
        self.dml_enabled: bool = torch_directml.is_available()
        self.fp16_available = False
        self.bf16_available = False
        self.inference_precision: str = "fp16"
        self.force_fp32 = False
        self.disable_jit = False
        self.use_tensorrt = False
        self.cuda_graph_requested = False
        self.lock = threading.RLock()
        self.pitch_stream: Optional[torch.cuda.Stream] = None
        self.embedder_stream: Optional[torch.cuda.Stream] = None
        self.infer_stream: Optional[torch.cuda.Stream] = None
        self._trt_dll_handles = []
        self._registered_dll_dirs = set()
        logger.info('Initialized DeviceManager. Backend statuses:')
        logger.info(f'* DirectML: {self.dml_enabled}, device count: {torch_directml.device_count()}')
        logger.info(f'* CUDA: {self.cuda_enabled}, device count: {torch.cuda.device_count()}')
        logger.info(f'* MPS: {self.mps_enabled}')

    def initialize(
        self,
        device_id: int,
        force_fp32: bool,
        disable_jit: bool,
        use_tensorrt: bool = False,
        inference_precision: Optional[str] = None,
        use_cuda_graph: Optional[bool] = None,
    ):
        if use_cuda_graph is not None:
            self.cuda_graph_requested = bool(use_cuda_graph)
        if inference_precision is not None and str(inference_precision).strip().lower() in VALID_INFERENCE_PRECISIONS:
            self.inference_precision = str(inference_precision).strip().lower()
        else:
            self.inference_precision = "fp32" if bool(force_fp32) else "fp16"
        self.force_fp32 = self.inference_precision == "fp32"
        self.disable_jit = disable_jit
        self.use_tensorrt = bool(use_tensorrt)
        self.set_device(device_id)

    def set_device(self, id: int):
        if self.mps_enabled:
            torch.mps.empty_cache()
        elif self.cuda_enabled:
            torch.cuda.empty_cache()
        # Try to resolve requested device; fall back to CPU when none available
        try:
            device, metadata = self._get_device(id)
        except Exception:
            logger.warning(f"Requested device id {id} not available. Falling back to CPU.")
            device, metadata = (torch.device("cpu"), {"id": -1, "name": "CPU", 'backend': 'cpu'})
        self.device = device
        self.device_metadata = metadata
        self.fp16_available = self.is_fp16_available()
        self.bf16_available = self.is_bf16_available()
        logger.info(
            f'Switched to {metadata["name"]} ({device}). FP16 support: {self.fp16_available}, BF16 support: {self.bf16_available}, '
            f'Precision: {self.inference_precision} (effective: {self.get_effective_precision()})'
        )

        # Enable TF32 and create high-priority persistent CUDA streams on CUDA devices
        self.pitch_stream = None
        self.embedder_stream = None
        self.infer_stream = None
        try:
            if self.device.type == 'cuda':
                if hasattr(torch.backends, 'cudnn'):
                    torch.backends.cudnn.benchmark = True
                major, _ = torch.cuda.get_device_capability(self.device)
                if major >= 8:
                    # Allow TensorFloat-32 for float32 matmul and cuDNN conv
                    torch.backends.cuda.matmul.allow_tf32 = True
                    if hasattr(torch.backends, 'cudnn'):
                        torch.backends.cudnn.allow_tf32 = True
                    # Use highest matmul precision (lets PyTorch pick TF32 where applicable)
                    if hasattr(torch, 'set_float32_matmul_precision'):
                        torch.set_float32_matmul_precision('high')
                    logger.info('Enabled TF32 (TensorFloat-32) and cuDNN benchmark for CUDA matmul/conv on this GPU.')
                else:
                    logger.info('Enabled cuDNN benchmark for CUDA conv on this GPU.')

                _, greatest_p = torch.cuda.Stream.priority_range()
                self.pitch_stream = torch.cuda.Stream(device=self.device, priority=greatest_p)
                self.embedder_stream = torch.cuda.Stream(device=self.device, priority=greatest_p)
                self.infer_stream = torch.cuda.Stream(device=self.device, priority=greatest_p)
                logger.info(f'Initialized persistent high-priority CUDA streams (priority={greatest_p}).')

                onnx_providers, _ = self.get_onnx_execution_provider()
                logger.info(f'Selected ONNX Runtime execution providers: {onnx_providers}')
        except Exception as e:
            logger.debug(f'Unable to configure CUDA TF32/streams: {e}')

    def get_effective_precision(self) -> str:
        if self.force_fp32 or self.inference_precision == "fp32" or self.device.type == "cpu":
            return "fp32"
        if self.inference_precision == "amp_fp16":
            if self.device.type == "cuda" and self.fp16_available:
                return "amp_fp16"
            return "fp32"
        if self.inference_precision == "amp_bf16":
            if self.device.type == "cuda" and self.bf16_available:
                return "amp_bf16"
            if self.device.type == "cuda" and self.fp16_available:
                return "amp_fp16"
            return "fp32"
        if self.inference_precision == "bf16":
            if self.bf16_available:
                return "bf16"
            if self.fp16_available:
                return "fp16"
            return "fp32"
        if self.inference_precision == "fp16":
            if self.fp16_available:
                return "fp16"
            return "fp32"
        return "fp32"

    def get_amp_dtype(self) -> Optional[torch.dtype]:
        eff = self.get_effective_precision()
        if eff == "amp_fp16":
            return torch.float16
        if eff == "amp_bf16":
            return torch.bfloat16
        return None

    def use_amp(self) -> bool:
        return self.get_amp_dtype() is not None

    def use_fp16(self):
        return self.fp16_available and self.get_effective_precision() != "fp32"

    def use_onnx_fp16(self) -> bool:
        return self.fp16_available and self.get_effective_precision() in ("fp16", "amp_fp16")

    def use_bf16(self) -> bool:
        return self.get_effective_precision() == "bf16"

    def get_torch_dtype(self) -> torch.dtype:
        eff = self.get_effective_precision()
        if eff == "bf16":
            return torch.bfloat16
        if eff == "fp16":
            return torch.float16
        return torch.float32

    def use_cuda_graph(self) -> bool:
        """Whether static-shape CUDA Graph replay is enabled for graph-safe inference modules.

        Opt-in (default off). Enabled via ``initialize(use_cuda_graph=True)`` or the environment
        variable ``RVC_CUDA_GRAPH=1`` (``RVC_CUDA_GRAPH=0`` force-disables). CUDA devices only.
        """
        env = os.environ.get("RVC_CUDA_GRAPH", "").strip()
        requested = self.cuda_graph_requested if env not in ("0", "1") else env == "1"
        return bool(
            requested
            and self.device.type == 'cuda'
            and torch.cuda.is_available()
            and hasattr(torch.cuda, 'CUDAGraph')
        )

    def use_jit_compile(self):
        # FIXME: DirectML backend seems to have issues with JIT. Disable it for now.
        # TorchScript freezes ops and ignores dynamic torch.amp.autocast, so AMP runs in eager mode.
        return self.device_metadata['backend'] != 'directml' and not self.disable_jit and not self.use_amp()

    # TODO: This function should also accept backend type
    def _get_device(self, dev_id: int) -> tuple[torch.device, DevicePresentation]:
        if dev_id == -1:
            if self.mps_enabled:
                return (torch.device('mps'), { "id": -1, "name": "MPS", 'backend': 'mps' })
            else:
                return (torch.device("cpu"), { "id": -1, "name": "CPU", 'backend': 'cpu' })

        if self.cuda_enabled:
            name = torch.cuda.get_device_name(dev_id)
            memory = torch.cuda.get_device_properties(dev_id).total_memory
            return (torch.device("cuda", index=dev_id), {"id": dev_id, "name": f"{dev_id}: {name} (CUDA)", "memory": memory, 'backend': 'cuda'})
        elif self.dml_enabled:
            name = torch_directml.device_name(dev_id)
            return (torch.device(torch_directml.device(dev_id)), {"id": dev_id, "name": f"{dev_id}: {name} (DirectML)", "memory": 0, 'backend': 'directml'})
        # If no GPU/accelerator backend is available, default to CPU
        return (torch.device("cpu"), {"id": -1, "name": "CPU", 'backend': 'cpu'})

    @staticmethod
    def list_devices() -> list[DevicePresentation]:
        devCount = torch.cuda.device_count()
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            devices = [{ "id": -1, "name": "MPS", 'backend': 'mps' }]
        else:
            devices = [{ "id": -1, "name": "CPU", 'backend': 'cpu' }]
        for id in range(devCount):
            name = torch.cuda.get_device_name(id)
            memory = torch.cuda.get_device_properties(id).total_memory
            device = {"id": id, "name": f"{id}: {name} (CUDA)", "memory": memory, 'backend': 'cuda'}
            devices.append(device)
        devCount = torch_directml.device_count()
        for id in range(devCount):
            name = torch_directml.device_name(id)
            device = {"id": id, "name": f"{id}: {name} (DirectML)", "memory": 0, 'backend': 'directml'}
            devices.append(device)
        return devices

    def _find_tensorrt_lib_dirs(self) -> list[str]:
        candidates = [TENSORRT_LIBS_DIR]
        try:
            candidates.extend(site.getsitepackages())
        except Exception:
            pass
        try:
            user_site = site.getusersitepackages()
            if user_site:
                candidates.append(user_site)
        except Exception:
            pass
        candidates.extend([
            os.path.join(sys.prefix, "Lib", "site-packages"),
            getattr(sys, "_MEIPASS", None),
            os.path.join(os.path.dirname(sys.executable), "_internal"),
            os.path.dirname(sys.executable),
        ])

        trt_dirs = []
        seen = set()
        managed_norm = os.path.normcase(os.path.abspath(TENSORRT_LIBS_DIR))
        for base in candidates:
            if not base:
                continue
            base_norm = os.path.normcase(os.path.abspath(base))
            paths = (base,) if base_norm == managed_norm else (os.path.join(base, "tensorrt_libs"), base)
            for path in paths:
                norm = os.path.normcase(os.path.abspath(path))
                if norm in seen or not os.path.isdir(path):
                    continue
                if os.path.exists(os.path.join(path, ".pending_delete")):
                    continue
                seen.add(norm)
                trt_dirs.append(path)
        return trt_dirs

    @staticmethod
    def _dir_has_nvinfer_dll(directory: str) -> bool:
        try:
            if os.path.exists(os.path.join(directory, ".pending_delete")):
                return False
            entries = {
                file.lower()
                for file in os.listdir(directory)
                if os.path.isfile(os.path.join(directory, file))
            }
            managed_norm = os.path.normcase(os.path.abspath(TENSORRT_LIBS_DIR))
            dir_norm = os.path.normcase(os.path.abspath(directory))
            if dir_norm == managed_norm:
                required = ("nvinfer_10.dll", "nvinfer_plugin_10.dll", "nvonnxparser_10.dll")
                return all(dll in entries for dll in required)
            return any(name.startswith("nvinfer") and name.endswith(".dll") for name in entries)
        except Exception:
            return False

    def is_tensorrt_available(self) -> bool:
        return self._is_tensorrt_available()

    def refresh_tensorrt_libs(self) -> bool:
        self._register_tensorrt_libs()
        return self._is_tensorrt_available()

    def is_tensorrt_supported(self) -> bool:
        return (
            sys.platform == "win32"
            and self.cuda_enabled
            and ("TensorrtExecutionProvider" in onnxruntime.get_available_providers())
        )

    def _register_tensorrt_libs(self) -> None:
        current_path = os.environ.get("PATH", "")
        path_entries = {
            os.path.normcase(os.path.abspath(p))
            for p in current_path.split(os.pathsep)
            if p
        }
        for directory in self._find_tensorrt_lib_dirs():
            if not self._dir_has_nvinfer_dll(directory):
                continue
            norm = os.path.normcase(os.path.abspath(directory))
            if norm not in path_entries:
                os.environ["PATH"] = directory + os.pathsep + os.environ.get("PATH", "")
                path_entries.add(norm)
            if hasattr(os, "add_dll_directory") and norm not in self._registered_dll_dirs:
                try:
                    self._trt_dll_handles.append(os.add_dll_directory(directory))
                    self._registered_dll_dirs.add(norm)
                except Exception as e:
                    logger.debug(f"Failed to register TensorRT DLL directory {directory}: {e}")

    def _is_tensorrt_available(self):
        self._register_tensorrt_libs()
        search_dirs = os.environ.get("PATH", "").split(os.pathsep)
        search_dirs.extend(self._find_tensorrt_lib_dirs())
        search_dirs.extend([
            os.path.join(os.environ.get("SystemRoot", "C:\\Windows"), "System32"),
            os.path.join(os.environ.get("SystemRoot", "C:\\Windows"), "SysWOW64")
        ])
        for directory in search_dirs:
            if not directory or not os.path.isdir(directory):
                continue
            if self._dir_has_nvinfer_dll(directory):
                return True
        return False

    def get_onnx_execution_provider(self, cuda_stream: Optional[torch.cuda.Stream] = None, cuda_graph: bool = False):
        cpu_settings = {
            "intra_op_num_threads": 8,
            "execution_mode": onnxruntime.ExecutionMode.ORT_PARALLEL,
            "inter_op_num_threads": 8,
        }
        availableProviders = onnxruntime.get_available_providers()
        if "TensorrtExecutionProvider" in availableProviders and not self._is_tensorrt_available():
            availableProviders = [p for p in availableProviders if p != "TensorrtExecutionProvider"]

        if self.device.type == 'cuda' and "ROCMExecutionProvider" in availableProviders:
            return ["ROCMExecutionProvider", "CPUExecutionProvider"], [{"device_id": self.device.index}, cpu_settings]
        elif self.device.type == 'cuda':
            providers = []
            options = []
            if self.use_tensorrt and "TensorrtExecutionProvider" in availableProviders:
                trt_cache_dir = os.path.join(TMP_DIR, "trt_cache")
                os.makedirs(trt_cache_dir, exist_ok=True)
                try:
                    prune_trt_cache(trt_cache_dir)
                except Exception:
                    logger.exception("Failed to prune TensorRT cache")
                providers.append("TensorrtExecutionProvider")
                options.append({
                    "device_id": self.device.index,
                    "trt_fp16_enable": self.use_onnx_fp16(),
                    "trt_engine_cache_enable": True,
                    "trt_engine_cache_path": trt_cache_dir,
                    "trt_timing_cache_enable": True,
                    "trt_timing_cache_path": trt_cache_dir,
                    "trt_builder_optimization_level": 1,
                })
            if "CUDAExecutionProvider" in availableProviders:
                providers.append("CUDAExecutionProvider")
                cuda_opts = {
                    "device_id": self.device.index,
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "do_copy_in_default_stream": cuda_stream is None,
                }
                if cuda_graph:
                    cuda_opts["enable_cuda_graph"] = "1"
                if cuda_stream is not None:
                    cuda_opts["user_compute_stream"] = str(cuda_stream.cuda_stream)
                options.append(cuda_opts)
            if len(providers) > 0:
                providers.append("CPUExecutionProvider")
                options.append(cpu_settings)
                return providers, options
        elif self.device.type == 'privateuseone' and "DmlExecutionProvider" in availableProviders:
            return ["DmlExecutionProvider", "CPUExecutionProvider"], [{"device_id": self.device.index}, cpu_settings]
        elif 'CoreMLExecutionProvider' in availableProviders:
            coreml_flags = CoreMLFlag.ONLY_ENABLE_DEVICE_WITH_ANE
            return ["CoreMLExecutionProvider", "CPUExecutionProvider"], [{'coreml_flags': coreml_flags}, cpu_settings]
        else:
            return ["CPUExecutionProvider"], [cpu_settings]

    def set_disable_jit(self, disable_jit: bool):
        if self.mps_enabled:
            torch.mps.empty_cache()
        elif self.cuda_enabled:
            torch.cuda.empty_cache()
        self.disable_jit = disable_jit

    def set_inference_precision(self, precision: str):
        if self.mps_enabled:
            torch.mps.empty_cache()
        elif self.cuda_enabled:
            torch.cuda.empty_cache()
        p = str(precision or "fp16").strip().lower()
        if p not in VALID_INFERENCE_PRECISIONS:
            p = "fp16"
        self.inference_precision = p
        self.force_fp32 = p == "fp32"
        logger.info(
            f"Inference precision set to '{self.inference_precision}' (effective: '{self.get_effective_precision()}')"
        )

    def set_force_fp32(self, force_fp32: bool):
        if force_fp32:
            self.set_inference_precision("fp32")
        else:
            target = "fp16" if self.inference_precision == "fp32" else self.inference_precision
            self.set_inference_precision(target)

    def set_use_tensorrt(self, use_tensorrt: bool):
        if self.mps_enabled:
            torch.mps.empty_cache()
        elif self.cuda_enabled:
            torch.cuda.empty_cache()
        self.use_tensorrt = bool(use_tensorrt)
        if self.device.type == 'cuda':
            onnx_providers, _ = self.get_onnx_execution_provider()
            logger.info(f'Selected ONNX Runtime execution providers: {onnx_providers}')

    def set_use_cuda_graph(self, use_cuda_graph: bool):
        if self.mps_enabled:
            torch.mps.empty_cache()
        elif self.cuda_enabled:
            torch.cuda.empty_cache()
        self.cuda_graph_requested = bool(use_cuda_graph)
        logger.info(
            f"CUDA Graph requested: {self.cuda_graph_requested} (effective: {self.use_cuda_graph()})"
        )

    def is_int8_avalable(self):
        if self.device.type == 'cpu':
            return True
        # TODO: Need information on INT8 support on GPUs.
        return False

    def is_bf16_available(self) -> bool:
        if self.device.type != 'cuda':
            return False
        try:
            major, _ = torch.cuda.get_device_capability(self.device)
            return major >= 8 and bool(torch.cuda.is_bf16_supported())
        except Exception:
            return False

    def is_fp16_available(self):
        # TODO: Maybe need to add bfloat16 support?
        # FP16 is not supported on CPU
        if self.device.type == 'cpu':
            return False

        device_name_uppercase = self.device_metadata['name'].upper()
        # TODO: Need information and filtering for Radeon and Intel GPUs
        # All Radeon GPUs starting from GCN 1 (Radeon HD 7000 series and later) reportedly have 2:1 FP16 performance
        # Intel UHD Graphics 600 and later reportedly have 2:1 FP16 performance
        # All Intel Arc GPUs reportedly have 2:1 FP16 performance or better
        ignored_nvidia_gpu = re.search(r'((GTX|RTX|TESLA|QUADRO) (V100|[789]\d{2}|1[06]\d{2}|P40|TITAN)|MX\d{3}|\d{3}MX)', device_name_uppercase)
        if ignored_nvidia_gpu is not None:
            return False

        # FIXME: Apparently FP16 does not work well for Intel iGPUs in DirectML backend.
        # Causes problems with Intel UHD on 10th Gen Intel CPU.
        ignored_intel_gpu = 'INTEL' in device_name_uppercase and 'ARC' not in device_name_uppercase
        if ignored_intel_gpu:
            return False

        if self.device.type == 'cuda':
            major, _ = torch.cuda.get_device_capability(self.device)
            if major < 7:  # コンピューティング機能が7以上の場合half precisionが使えるとされている（が例外がある？T500とか）
                return False

        return True
