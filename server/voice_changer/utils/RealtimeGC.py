import gc
import sys
import threading
import time


class RealtimeGCScheduler:
    """Defer cyclic Python GC from voiced audio chunks to sustained silent/idle frames."""

    def __init__(
        self,
        min_voiced_for_idle_gc: int = 60,
        min_idle_interval_sec: float = 15.0,
        min_idle_frames: int = 8,
        min_idle_duration_sec: float = 1.2,
        deep_idle_duration_sec: float = 5.0,
        full_gc_interval_sec: float = 60.0,
        min_voiced_for_full_gc: int = 150,
        safety_gen0_chunks: int = 1200,
        safety_gen1_chunks: int = 3600,
        safety_max_interval_sec: float = 300.0,
    ):
        self._min_voiced_for_idle_gc = max(1, int(min_voiced_for_idle_gc))
        self._min_idle_interval_sec = max(0.0, float(min_idle_interval_sec))
        self._min_idle_frames = max(1, int(min_idle_frames))
        self._min_idle_duration_sec = max(0.0, float(min_idle_duration_sec))
        self._deep_idle_duration_sec = max(self._min_idle_duration_sec, float(deep_idle_duration_sec))
        self._full_gc_interval_sec = max(self._min_idle_interval_sec, float(full_gc_interval_sec))
        self._min_voiced_for_full_gc = max(self._min_voiced_for_idle_gc, int(min_voiced_for_full_gc))
        self._safety_gen0_chunks = max(1, int(safety_gen0_chunks))
        self._safety_gen1_chunks = max(self._safety_gen0_chunks, int(safety_gen1_chunks))
        self._safety_max_interval_sec = max(1.0, float(safety_max_interval_sec))

        self._lock = threading.Lock()
        self._gc_disabled_by_us = False
        self._voiced_chunks_since_gc = 0
        self._voiced_chunks_since_full_gc = 0
        self._consecutive_idle_frames = 0
        self._idle_since: float | None = None
        now = time.monotonic()
        self._last_gc_time = now
        self._last_full_gc_time = now
        self.stats = {"gen0": 0, "gen1": 0, "gen2": 0, "maintenance": 0, "last_collected": 0}

    @staticmethod
    def _clear_cuda_cache() -> None:
        if "torch" not in sys.modules:
            return
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def begin_voiced(self) -> None:
        with self._lock:
            if gc.isenabled():
                gc.disable()
                self._gc_disabled_by_us = True

    def end_voiced(self) -> int:
        with self._lock:
            self._consecutive_idle_frames = 0
            self._idle_since = None
            self._voiced_chunks_since_gc += 1
            self._voiced_chunks_since_full_gc += 1
            now = time.monotonic()
            if self._voiced_chunks_since_gc >= self._safety_gen1_chunks or (
                self._voiced_chunks_since_gc >= self._min_voiced_for_idle_gc
                and (now - self._last_gc_time) >= self._safety_max_interval_sec
            ):
                collected = gc.collect(1)
                self.stats["gen1"] += 1
                self.stats["last_collected"] = collected
                self._voiced_chunks_since_gc = 0
                self._last_gc_time = now
                return collected
            if (
                self._voiced_chunks_since_gc >= self._safety_gen0_chunks
                and self._voiced_chunks_since_gc % self._safety_gen0_chunks == 0
            ):
                collected = gc.collect(0)
                self.stats["gen0"] += 1
                self.stats["last_collected"] = collected
                return collected
            return 0

    def on_idle_frame(self) -> int:
        with self._lock:
            now = time.monotonic()
            if self._consecutive_idle_frames == 0:
                self._idle_since = now
            self._consecutive_idle_frames += 1

            if self._consecutive_idle_frames < self._min_idle_frames:
                return 0

            idle_elapsed = now - (self._idle_since if self._idle_since is not None else now)

            if (
                idle_elapsed >= self._deep_idle_duration_sec
                and self._voiced_chunks_since_full_gc >= self._min_voiced_for_full_gc
                and (now - self._last_full_gc_time) >= self._full_gc_interval_sec
            ):
                collected = gc.collect(2)
                self.stats["gen2"] += 1
                self.stats["last_collected"] = collected
                self._voiced_chunks_since_gc = 0
                self._voiced_chunks_since_full_gc = 0
                self._last_gc_time = now
                self._last_full_gc_time = now
                return collected

            if (
                idle_elapsed >= self._min_idle_duration_sec
                and self._voiced_chunks_since_gc >= self._min_voiced_for_idle_gc
                and (now - self._last_gc_time) >= self._min_idle_interval_sec
            ):
                collected = gc.collect(1)
                self.stats["gen1"] += 1
                self.stats["last_collected"] = collected
                self._voiced_chunks_since_gc = 0
                self._last_gc_time = now
                return collected

            return 0

    def restore(self) -> None:
        with self._lock:
            if self._gc_disabled_by_us:
                gc.enable()
                self._gc_disabled_by_us = False

    def collect_maintenance(self, *, generation: int = 2, clear_cuda_cache: bool = True) -> int:
        now = time.monotonic()
        with self._lock:
            collected = gc.collect(generation)
            self._voiced_chunks_since_gc = 0
            self._last_gc_time = now
            if generation >= 2:
                self._voiced_chunks_since_full_gc = 0
                self._last_full_gc_time = now
            self.stats["maintenance"] += 1
            self.stats["last_collected"] = collected
        if clear_cuda_cache:
            self._clear_cuda_cache()
        return collected

    def on_stream_stop(self, *, clear_cuda_cache: bool = True) -> int:
        self.restore()
        with self._lock:
            self._consecutive_idle_frames = 0
            self._idle_since = None
        return self.collect_maintenance(generation=2, clear_cuda_cache=clear_cuda_cache)
