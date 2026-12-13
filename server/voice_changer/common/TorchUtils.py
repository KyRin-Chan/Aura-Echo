import logging
import inspect
import threading
import weakref
from typing import Any, Callable, Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


_DTYPE_SHORT = {
    torch.float32: "f32",
    torch.float16: "f16",
    torch.bfloat16: "bf16",
    torch.float64: "f64",
    torch.int64: "i64",
    torch.int32: "i32",
    torch.int16: "i16",
    torch.int8: "i8",
    torch.uint8: "u8",
    torch.bool: "bool",
}


def _is_c_contiguous(shape: Tuple[int, ...], stride: Tuple[int, ...]) -> bool:
    if len(shape) != len(stride):
        return False
    if not shape or 0 in shape:
        return True

    expected = 1
    for dim, st in zip(reversed(shape), reversed(stride)):
        if dim > 1:
            if st != expected:
                return False
            expected *= dim
    return True


def circular_write(
    new_data: torch.Tensor,
    target: torch.Tensor,
    scratch: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    # Ensure 1-D tensor with matching device/dtype without unnecessary copies when already aligned
    new_data = torch.as_tensor(new_data, device=target.device, dtype=target.dtype).reshape(-1)
    if target.dim() != 1:
        target = target.reshape(-1)

    # Determine the amount we can actually write
    write_size = min(new_data.shape[0], target.shape[0])
    if write_size == 0:
        return target

    # Use the last part of new_data if it's longer than the buffer
    src = new_data[-write_size:]

    # Shift existing buffer content left by write_size and append new data at the end
    keep_len = target.shape[0] - write_size
    if keep_len > 0:
        if (
            scratch is not None
            and scratch.shape == target.shape
            and scratch.device == target.device
            and scratch.dtype == target.dtype
        ):
            scratch[:keep_len].copy_(target[write_size:])
            target[:keep_len].copy_(scratch[:keep_len])
        else:
            target[:keep_len] = target[write_size:].detach().clone()
    # Write the new samples into the tail
    target[-write_size:] = src
    return target




def _clone_tensor_tree(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.clone()
    if isinstance(obj, tuple):
        return tuple(_clone_tensor_tree(x) for x in obj)
    if isinstance(obj, list):
        return [_clone_tensor_tree(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _clone_tensor_tree(v) for k, v in obj.items()}
    return obj


class _GraphEntry:
    """One captured graph for one exact (shapes, strides, dtypes, scalars) signature."""

    __slots__ = ("graph", "static_inputs", "static_output")

    def __init__(self, graph: torch.cuda.CUDAGraph, static_inputs: Tuple[torch.Tensor, ...], static_output: Any):
        self.graph = graph
        self.static_inputs = static_inputs
        self.static_output = static_output


class StaticCUDAGraphRunner:
    """
    Static-shape CUDA Graph runner for graph-safe (pure tensor, no host sync, no data-dependent
    control flow) callables.

    Contract
    --------
    * ``fn(*tensor_args, *scalar_args)`` must only launch CUDA kernels. Python scalars in
      ``scalar_args`` are baked into the graph and are part of the signature key.
    * Every distinct signature (tensor shape/stride/dtype/device + scalars) gets its own graph
      with **static input buffers** that are reused on each replay (inputs are copied in-place
      with ``copy_``; no per-call input allocation).
    * At most ``max_graphs`` signatures are captured. Any further signature runs eagerly instead of
      evicting/recapturing, so a drifting shape can never cause capture storms in the realtime path.
    * Graphs of one runner share a single private memory pool; replays are serialized with a lock
      and outputs are cloned out of the pool before the lock is released.
    * Any capture/replay error disables that signature permanently and falls back to eager.
    * Capture uses ``thread_local`` error mode so other threads (embedder/pitch workers) may keep
      issuing CUDA work on their own streams while this thread captures.
    """

    # Capture is process-wide serialized: only one thread captures at a time.
    _capture_lock = threading.RLock()
    _capture_streams: Dict[int, Any] = {}

    def __init__(
        self,
        fn: Callable[..., Any],
        warmup_steps: int = 3,
        name: str = "CUDAGraph",
        max_graphs: int = 4,
    ):
        if inspect.ismethod(fn):
            self._fn_weak = weakref.WeakMethod(fn)
            self._fn_strong = None
        else:
            self._fn_weak = None
            self._fn_strong = fn
        self.warmup_steps = max(1, int(warmup_steps))
        self.name = name
        self.max_graphs = max(1, int(max_graphs))
        self._entries: Dict[Tuple[Any, ...], _GraphEntry] = {}
        self._failed: set = set()
        self._pool: Any = None
        self._lock = threading.RLock()
        self._warned_full = False
        self.stats = {"captures": 0, "replays": 0, "eager": 0, "failures": 0, "capture_ms": 0.0}

    @property
    def fn(self) -> Callable[..., Any]:
        return self._resolve_fn()

    def _resolve_fn(self) -> Callable[..., Any]:
        if self._fn_weak is not None:
            target = self._fn_weak()
            if target is None:
                raise RuntimeError(f"[{self.name}] Bound target method was garbage-collected")
            return target
        return self._fn_strong

    # ------------------------------------------------------------------ utils
    @staticmethod
    def is_supported(device: Optional[torch.device] = None) -> bool:
        if not torch.cuda.is_available() or not hasattr(torch.cuda, "CUDAGraph"):
            return False
        return device is None or device.type == "cuda"

    @staticmethod
    def _signature(tensor_args: Tuple[torch.Tensor, ...], scalar_args: Tuple[Any, ...]) -> Tuple[Any, ...]:
        return (
            tuple((tuple(t.shape), tuple(t.stride()), t.dtype, t.device.index) for t in tensor_args),
            tuple(scalar_args),
        )

    @staticmethod
    def _format_signature(key: Tuple[Any, ...]) -> Tuple[str, str]:
        tensor_sig, scalar_args = key
        unique_devs = []
        seen_devs = set()
        for _, _, _, dev_idx in tensor_sig:
            if dev_idx not in seen_devs:
                seen_devs.add(dev_idx)
                unique_devs.append(dev_idx)

        if not unique_devs:
            dev_summary = ""
            multi_dev = False
        elif len(unique_devs) == 1:
            dev = unique_devs[0]
            dev_summary = f"cuda:{dev}" if dev is not None else "cuda"
            multi_dev = False
        else:
            dev_summary = "cuda:" + "/".join("?" if dev is None else str(dev) for dev in unique_devs)
            multi_dev = True

        items = []
        for shape, stride, dtype, dev_idx in tensor_sig:
            dt = _DTYPE_SHORT.get(dtype, str(dtype).removeprefix("torch."))
            shape_str = "x".join(str(dim) for dim in shape)
            stride_str = "" if _is_c_contiguous(shape, stride) else f"@s({','.join(str(st) for st in stride)})"
            dev_suffix = f"@cuda:{dev_idx}" if multi_dev else ""
            items.append(f"{dt}[{shape_str}{stride_str}]{dev_suffix}")

        compact = []
        index = 0
        while index < len(items):
            end = index + 1
            while end < len(items) and items[end] == items[index]:
                end += 1
            count = end - index
            compact.append(f"{items[index]}×{count}" if count > 1 else items[index])
            index = end

        sig_str = ", ".join(compact)
        if scalar_args:
            sig_str += f" | scalars={scalar_args}"
        return sig_str, dev_summary

    @classmethod
    def _get_capture_stream(cls, dev: torch.device) -> torch.cuda.Stream:
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        if dev_idx not in cls._capture_streams:
            cls._capture_streams[dev_idx] = torch.cuda.Stream(device=dev)
        return cls._capture_streams[dev_idx]

    def reset(self) -> None:
        """Drop all captured graphs and their memory pool."""
        with self._lock:
            had = bool(self._entries)
            self._entries.clear()
            self._failed.clear()
            self._pool = None
            self._warned_full = False
        if had and torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass

    # ---------------------------------------------------------------- capture
    def _capture(self, tensor_args: Tuple[torch.Tensor, ...], scalar_args: Tuple[Any, ...]) -> _GraphEntry:
        fn = self._resolve_fn()
        dev = tensor_args[0].device
        static_inputs = tuple(
            torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device=t.device) for t in tensor_args
        )
        for s, t in zip(static_inputs, tensor_args):
            s.copy_(t)

        with StaticCUDAGraphRunner._capture_lock, torch.cuda.device(dev), torch.no_grad():
            cur = torch.cuda.current_stream(dev)
            side = self._get_capture_stream(dev)
            side.wait_stream(cur)
            with torch.cuda.stream(side):
                # Warm-up on a side stream: lazy init, cuDNN autotune, TorchScript profiling executor.
                for _ in range(self.warmup_steps):
                    fn(*static_inputs, *scalar_args)
            cur.wait_stream(side)
            torch.cuda.synchronize(dev)

            if self._pool is None:
                self._pool = torch.cuda.graph_pool_handle()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._pool, stream=side, capture_error_mode="thread_local"):
                static_output = fn(*static_inputs, *scalar_args)
            torch.cuda.synchronize(dev)
        return _GraphEntry(graph, static_inputs, static_output)

    # -------------------------------------------------------------------- run
    @torch.no_grad()
    def run(
        self,
        tensor_args: Tuple[torch.Tensor, ...],
        scalar_args: Tuple[Any, ...] = (),
    ) -> Any:
        fn = self._resolve_fn()
        if (
            len(tensor_args) == 0
            or any((not isinstance(t, torch.Tensor)) or t.device.type != "cuda" for t in tensor_args)
            or torch.cuda.is_current_stream_capturing()
        ):
            self.stats["eager"] += 1
            return fn(*tensor_args, *scalar_args)

        key = self._signature(tensor_args, scalar_args)
        with self._lock:
            if key in self._failed:
                self.stats["eager"] += 1
                return fn(*tensor_args, *scalar_args)

            entry = self._entries.get(key)
            if entry is None:
                if len(self._entries) >= self.max_graphs:
                    if not self._warned_full:
                        self._warned_full = True
                        sig_str, dev_str = self._format_signature(key)
                        dev_part = f" ({dev_str})" if dev_str else ""
                        logger.warning(
                            f"[{self.name}] {self.max_graphs} CUDA graphs already captured; "
                            f"unseen signature{dev_part} {sig_str} runs eagerly (shape is not static)."
                        )
                    self.stats["eager"] += 1
                    return fn(*tensor_args, *scalar_args)
                try:
                    import time

                    t0 = time.perf_counter()
                    entry = self._capture(tensor_args, scalar_args)
                    ms = (time.perf_counter() - t0) * 1000.0
                    self._entries[key] = entry
                    self.stats["captures"] += 1
                    self.stats["capture_ms"] += ms
                    sig_str, dev_str = self._format_signature(key)
                    dev_part = f" ({dev_str})" if dev_str else ""
                    logger.info(
                        f"[{self.name}] Captured CUDA Graph #{self.stats['captures']} in {ms:.0f} ms{dev_part} | {sig_str}"
                    )
                except Exception as e:
                    logger.warning(f"[{self.name}] CUDA graph capture failed ({e}); using eager for this signature.")
                    self._failed.add(key)
                    self.stats["failures"] += 1
                    try:
                        torch.cuda.synchronize()
                    except Exception:
                        pass
                    return fn(*tensor_args, *scalar_args)

            try:
                for s, t in zip(entry.static_inputs, tensor_args):
                    s.copy_(t, non_blocking=True)
                entry.graph.replay()
                out = _clone_tensor_tree(entry.static_output)
                self.stats["replays"] += 1
                return out
            except Exception as e:
                logger.warning(f"[{self.name}] CUDA graph replay failed ({e}); disabling this signature.")
                self._entries.pop(key, None)
                self._failed.add(key)
                self.stats["failures"] += 1
                return fn(*tensor_args, *scalar_args)
