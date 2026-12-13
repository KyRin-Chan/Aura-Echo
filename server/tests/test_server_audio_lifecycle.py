import threading
import time
from types import SimpleNamespace

import numpy as np

from voice_changer.Local.ServerAudio import ServerAudio


class _Callbacks:
    def __init__(self):
        self.calls = 0
        self.entered = threading.Event()
        self.outputs = []

    def on_audio(self, audio):
        self.calls += 1
        if self.calls == 1:
            self.entered.set()
            time.sleep(0.3)
        value = float(self.calls)
        self.outputs.append(value)
        return np.full(audio.shape, value, dtype=np.float32), 0.5, [0, 0, 0], None

    def on_skip_audio(self, audio):
        return None

    def emit_to(self, volume, performance, err):
        pass


def _make_audio(callbacks=None):
    settings = SimpleNamespace(
        serverAudioStated=0,
        serverInputAudioGain=1.0,
        serverOutputAudioGain=1.0,
        serverMonitorAudioGain=1.0,
        serverOutputAudioSampleRate=48000,
        serverMonitorAudioSampleRate=48000,
        noiseSuppression=False,
        noiseSuppression2=False,
        noiseSuppression2Strength="medium",
    )
    return ServerAudio(callbacks or _Callbacks(), settings)


def _start(audio, block=64):
    audio._start_worker_and_rings(block, has_monitor=False, sample_rate=48000)


def _feed(audio, value=0.25):
    audio.in_ring.write(np.full(audio._block_frame, value, dtype=np.float32))
    audio._in_event.set()


def test_old_worker_cannot_write_into_restarted_session():
    callbacks = _Callbacks()
    audio = _make_audio(callbacks)
    _start(audio)
    old_thread = audio._worker_thread
    old_stop_event = audio._stop_event
    old_out_ring = audio.out_ring
    _feed(audio)
    assert callbacks.entered.wait(1.0)

    stopper = threading.Thread(target=audio.stop, daemon=True)
    stopper.start()
    deadline = time.monotonic() + 1.0
    while not old_stop_event.is_set() and time.monotonic() < deadline:
        time.sleep(0.001)
    assert old_stop_event.is_set()

    _start(audio)
    new_stop_event = audio._stop_event
    new_out_ring = audio.out_ring
    assert new_stop_event is not old_stop_event
    assert not new_stop_event.is_set()

    stopper.join(timeout=1.0)
    assert not stopper.is_alive()
    _feed(audio)
    deadline = time.monotonic() + 1.0
    while new_out_ring.available() == 0 and time.monotonic() < deadline:
        time.sleep(0.005)

    assert old_out_ring.available() == 0
    assert new_out_ring.available() == audio._block_frame
    assert callbacks.outputs == [1.0, 2.0]
    assert not new_stop_event.is_set()
    assert old_thread is not None
    deadline = time.monotonic() + 1.0
    while old_thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert not old_thread.is_alive()
    audio.stop()


def test_processing_does_not_hold_aec_lock_during_slow_processor():
    audio = _make_audio()
    entered = threading.Event()
    release = threading.Event()

    class SlowDFN:
        available = True

        def process(self, samples):
            entered.set()
            release.wait(1.0)
            return samples

    audio._dfn3 = SlowDFN()
    processing = threading.Thread(
        target=audio._apply_input_processing,
        args=(np.zeros(64, dtype=np.float32),),
    )
    processing.start()
    assert entered.wait(1.0)

    lock_acquired = threading.Event()

    def update_capture():
        with audio._aec_lock:
            audio._comm_capture = object()
        lock_acquired.set()

    updater = threading.Thread(target=update_capture)
    updater.start()
    assert lock_acquired.wait(0.2)
    release.set()
    processing.join(timeout=1.0)
    updater.join(timeout=1.0)
    assert not processing.is_alive()
    assert not updater.is_alive()


def test_three_start_stop_cycles_leave_no_worker_threads():
    audio = _make_audio()
    for _ in range(3):
        _start(audio)
        thread = audio._worker_thread
        _feed(audio)
        audio.stop()
        assert thread is not None
        assert not thread.is_alive()
    assert not [t for t in threading.enumerate() if t.name == "ServerAudioWorker" and t.is_alive()]
