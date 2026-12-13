import os
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

SERVER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SERVER_DIR not in sys.path:
    sys.path.insert(0, SERVER_DIR)

from voice_changer.VoiceChangerManager import VoiceChangerManager


def _manager(lock=None):
    manager = VoiceChangerManager.__new__(VoiceChangerManager)
    manager._model_switch_count = 0
    manager._model_switch_flag_lock = threading.Lock()
    manager._last_progress = None
    manager.emitToFuncs = []
    manager.progressEmitFuncs = []
    manager.device_manager = SimpleNamespace(lock=lock or threading.RLock())
    manager.settings = SimpleNamespace(
        passThrough=False,
        inputSampleRate=48000,
        outputSampleRate=24000,
        activeModelId="slot0",
    )
    manager.modelSlotManager = SimpleNamespace(get_slot_info=Mock(return_value=None))
    manager.audio_effects_manager = None
    manager.audio_mixer = None
    manager.vc = SimpleNamespace(on_request=Mock(return_value=(np.ones(4, dtype=np.float32), 1.0, [1, 2, 3])))
    return manager


def test_change_voice_returns_resampled_silence_during_model_switch():
    manager = _manager(lock=threading.Lock())
    entered_slot_lookup = threading.Event()

    def slow_slot_lookup(model_id):
        entered_slot_lookup.set()
        time.sleep(0.3)
        return None

    manager.modelSlotManager.get_slot_info.side_effect = slow_slot_lookup
    initializer = threading.Thread(target=manager.initialize, args=("slot0",))
    initializer.start()
    assert entered_slot_lookup.wait(timeout=1)

    started = time.perf_counter()
    audio, _, _, err = manager.change_voice(np.ones(480, dtype=np.float32))
    elapsed = time.perf_counter() - started

    initializer.join(timeout=1)
    assert not initializer.is_alive()
    assert elapsed < 0.05
    assert audio.dtype == np.float32
    assert len(audio) == 240
    assert np.count_nonzero(audio) == 0
    assert err is None


def test_initialize_exception_resets_switch_count_and_allows_inference():
    manager = _manager()
    manager.modelSlotManager.get_slot_info.side_effect = RuntimeError("model lookup failed")

    try:
        manager.initialize("slot0")
    except RuntimeError:
        pass
    else:
        raise AssertionError("initialize should propagate the model lookup error")

    assert manager._model_switch_count == 0
    audio, volume, performance, err = manager.change_voice(np.ones(480, dtype=np.float32))
    manager.vc.on_request.assert_called_once()
    assert len(audio) == 4
    assert volume == 1.0
    assert performance == [1, 2, 3]
    assert err is None


def test_nested_initialize_keeps_outer_switch_marked_until_outer_exit():
    manager = _manager()
    observed_counts = []

    def nested_slot_lookup(model_id):
        if model_id == "outer":
            manager.initialize("inner")
            observed_counts.append(manager._model_switch_count)
        return None

    manager.modelSlotManager.get_slot_info.side_effect = nested_slot_lookup
    manager.initialize("outer")

    assert observed_counts == [1]
    assert manager._model_switch_count == 0
