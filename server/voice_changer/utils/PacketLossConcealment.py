from collections import deque
from time import monotonic
import numpy as np


class ClockDriftTracker:
    """
    O(1) sliding-window minimum tracker for `diff = recv_ms - client_ts_ms`.
    Prevents long-term clock drift or NTP jumps from locking `relative_age` above threshold.
    """

    def __init__(self, window_sec: float = 60.0):
        self.window_sec = float(window_sec)
        self._min_deque: deque[tuple[float, int]] = deque()

    def update(self, diff: int, now_sec: float | None = None) -> int:
        if now_sec is None:
            now_sec = monotonic()
        cutoff = now_sec - self.window_sec
        while self._min_deque and self._min_deque[0][0] < cutoff:
            self._min_deque.popleft()
        while self._min_deque and self._min_deque[-1][1] >= diff:
            self._min_deque.pop()
        self._min_deque.append((now_sec, diff))
        return diff - self._min_deque[0][1]


class PacketLossConcealment:
    """
    Packet Loss Concealment (PLC) helper to mitigate audio dropouts (哑音/吞音)
    during real-time streaming when inference chunks are skipped or late.

    Instead of repeating long blocks (which causes robotic stutter and pitch shifts),
    this implementation applies a quick 10ms fade-out to silence when a frame is skipped,
    and a quick 10ms fade-in when normal stream resumes, ensuring click-free transitions.
    """

    def __init__(self):
        self._history = np.zeros(2048, dtype=np.float32)
        self._history_len = 0
        self._history_write = 0
        self._resume_tail = np.empty(0, dtype=np.float32)
        self.consecutive_skips = 0

    def conceal(self, length: int) -> np.ndarray:
        """Generates a click-free fade-out to silence for the skipped frame."""
        length = max(0, int(length))
        out = np.zeros(length, dtype=np.float32)
        hist = self._history_view()
        period = self._detect_period(hist) if self.consecutive_skips < 3 else None
        if period is not None and length:
            start = len(hist) - period
            wave = hist[start:]
            out[:] = wave[np.arange(length, dtype=np.int64) % period]
            out *= np.exp(-np.arange(length, dtype=np.float32) / max(1.0, length * 1.8))
        elif length and hist.size:
            fade_len = min(length, max(1, min(512, hist.size)))
            out[:fade_len] = hist[-fade_len:] * np.square(
                np.cos(np.linspace(0.0, np.pi / 2.0, fade_len, dtype=np.float32))
            )
        self._resume_tail = out[-min(256, len(out)):].copy() if len(out) else np.empty(0, np.float32)
        self.consecutive_skips += 1
        return out

    def _history_view(self) -> np.ndarray:
        if self._history_len == 0:
            return self._history[:0]
        start = (self._history_write - self._history_len) % len(self._history)
        if start + self._history_len <= len(self._history):
            return self._history[start:start + self._history_len]
        return np.concatenate((self._history[start:], self._history[:(start + self._history_len) % len(self._history)]))

    @staticmethod
    def _detect_period(hist: np.ndarray) -> int | None:
        if len(hist) < 848:
            return None
        x = hist[-min(1800, len(hist)):].astype(np.float64, copy=False)
        x = x - x.mean()
        best_period, best_corr = None, 0.0
        for period in range(48, min(800, len(x) // 2) + 1):
            a, b = x[:-period], x[period:]
            denom = np.sqrt(np.dot(a, a) * np.dot(b, b)) + 1e-12
            corr = float(np.dot(a, b) / denom)
            if corr > best_corr:
                best_period, best_corr = period, corr
        return best_period if best_corr >= 0.45 else None

    def process_normal(self, out_audio: np.ndarray) -> np.ndarray:
        """Processes a normal output block, applying a fade-in if returning from a skip."""
        if out_audio is None or len(out_audio) == 0:
            return out_audio

        n = len(out_audio)
        if n >= len(self._history):
            self._history[:] = out_audio[-len(self._history):]
            self._history_len = len(self._history)
            self._history_write = 0
        else:
            first = min(n, len(self._history) - self._history_write)
            self._history[self._history_write:self._history_write + first] = out_audio[:first]
            if first < n:
                self._history[:n - first] = out_audio[first:]
            self._history_write = (self._history_write + n) % len(self._history)
            self._history_len = min(len(self._history), self._history_len + n)

        if self.consecutive_skips > 0:
            fade_len = min(256, len(out_audio), len(self._resume_tail))
            if fade_len > 0:
                fade = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
                out_audio = out_audio.copy()
                out_audio[:fade_len] = self._resume_tail[-1] * (1.0 - fade) + out_audio[:fade_len] * fade
            self._resume_tail = np.empty(0, dtype=np.float32)
            self.consecutive_skips = 0

        return out_audio
