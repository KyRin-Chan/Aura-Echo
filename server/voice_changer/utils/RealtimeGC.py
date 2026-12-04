import gc
import threading
import time


class RealtimeGCScheduler:
    """Defer cyclic Python GC from voiced audio chunks to silent/idle frames."""

    def __init__(
        self,
        min_voiced_for_idle_gc: int = 15,
        min_idle_interval_sec: float = 2.0,
        safety_gen0_chunks: int = 400,
        safety_gen1_chunks: int = 800,
        safety_max_interval_sec: float = 90.0,
    ):
        self._min_voiced_for_idle_gc = max(1, int(min_voiced_for_idle_gc))
        self._min_idle_interval_sec = max(0.0, float(min_idle_interval_sec))
        self._safety_gen0_chunks = max(1, int(safety_gen0_chunks))
        self._safety_gen1_chunks = max(self._safety_gen0_chunks, int(safety_gen1_chunks))
        self._safety_max_interval_sec = max(1.0, float(safety_max_interval_sec))

        self._lock = threading.Lock()
        self._gc_disabled_by_us = False
        self._voiced_chunks_since_gc = 0
        self._last_gc_time = time.monotonic()

    def begin_voiced(self) -> None:
        with self._lock:
            if gc.isenabled():
                gc.disable()
                self._gc_disabled_by_us = True

    def end_voiced(self) -> int:
        with self._lock:
            self._voiced_chunks_since_gc += 1
            now = time.monotonic()
            if (
                self._voiced_chunks_since_gc >= self._safety_gen1_chunks
                or (now - self._last_gc_time) >= self._safety_max_interval_sec
            ):
                collected = gc.collect(1)
                self._voiced_chunks_since_gc = 0
                self._last_gc_time = now
                return collected
            if (
                self._voiced_chunks_since_gc >= self._safety_gen0_chunks
                and self._voiced_chunks_since_gc % self._safety_gen0_chunks == 0
            ):
                return gc.collect(0)
            return 0

    def on_idle_frame(self) -> int:
        with self._lock:
            now = time.monotonic()
            if (
                self._voiced_chunks_since_gc >= self._min_voiced_for_idle_gc
                and (now - self._last_gc_time) >= self._min_idle_interval_sec
            ):
                collected = gc.collect()
                self._voiced_chunks_since_gc = 0
                self._last_gc_time = now
                return collected
            return 0

    def restore(self) -> None:
        with self._lock:
            if self._gc_disabled_by_us:
                gc.enable()
                self._gc_disabled_by_us = False
