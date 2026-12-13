import json
import os
import sys
import threading
import zipfile
import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

SERVER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SERVER_DIR not in sys.path:
    sys.path.insert(0, SERVER_DIR)


@pytest.fixture
def tmp_path():
    path = Path(SERVER_DIR) / f".model-storage-test-{uuid.uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)

from data import ModelSlot as model_slot_module
from data.ModelSlot import RVCModelSlot, _atomic_write_json, saveSlotInfo
from Exceptions import PipelineNotInitializedException, VoiceChangerIsNotSelectedException
from voice_changer import VoiceChangerManager as voice_manager_module
from voice_changer.ModelSlotManager import ModelSlotManager
from voice_changer.VoiceChangerManager import VoiceChangerManager
from voice_changer.utils import ZipUtils
from voice_changer.utils.ZipUtils import FileUtils


def test_atomic_json_write_and_failure_preserves_existing_file(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    _atomic_write_json(str(path), {"ok": "初期"})
    assert json.loads(path.read_text(encoding="utf-8")) == {"ok": "初期"}

    def fail_dump(payload, file, **kwargs):
        file.write('{"partial":')
        raise RuntimeError("dump failed")

    monkeypatch.setattr(model_slot_module.json, "dump", fail_dump)
    with pytest.raises(RuntimeError):
        _atomic_write_json(str(path), {"new": True})
    assert json.loads(path.read_text(encoding="utf-8")) == {"ok": "初期"}
    assert list(tmp_path.glob("*.tmp")) == []


def test_slot_manager_serializes_concurrent_updates_and_rejects_upload_traversal(tmp_path, monkeypatch):
    model_dir = tmp_path / "models"
    saveSlotInfo(str(model_dir), "m1", RVCModelSlot(modelId="m1", name="initial"))
    manager = ModelSlotManager(str(model_dir))

    def update(index):
        manager.update_model_info("m1", "name", f"name-{index}")
        manager.append_to_order("m1")

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(update, range(50)))
    params_path = model_dir / "m1" / "params.json"
    assert json.loads(params_path.read_text(encoding="utf-8"))["modelId"] == "m1"
    assert manager.get_model_layout() == [{"type": "model", "id": "m1"}]

    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    monkeypatch.setattr("voice_changer.ModelSlotManager.UPLOAD_DIR", str(upload_dir))
    with pytest.raises(ValueError):
        manager.store_model_assets({"file": "../../secret.pth", "modelId": "m1"})


def _make_zip(path, entries):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in entries:
            archive.writestr(name, content)


def test_zip_extraction_rejects_traversal_and_bombs_and_accepts_model(tmp_path, monkeypatch):
    extract_to = tmp_path / "extract"
    malicious = tmp_path / "malicious.zip"
    _make_zip(malicious, [("../evil.pth", b"evil")])
    result = FileUtils.extract_zip(str(malicious), str(extract_to))
    assert not result["success"]
    assert result["error"]
    assert not (tmp_path / "evil.pth").exists()

    bomb = tmp_path / "ratio.zip"
    _make_zip(bomb, [("model.pth", b"0" * (ZipUtils.RATIO_CHECK_THRESHOLD + 20))])
    result = FileUtils.extract_zip(str(bomb), str(extract_to))
    assert not result["success"]
    assert "compression ratio" in result["error"]

    monkeypatch.setattr(ZipUtils, "MAX_TOTAL_UNCOMPRESSED_BYTES", 16)
    oversized = tmp_path / "size.zip"
    _make_zip(oversized, [("model.pth", b"0123456789abcdefg")])
    result = FileUtils.extract_zip(str(oversized), str(extract_to))
    assert not result["success"]
    assert "uncompressed size" in result["error"]

    monkeypatch.setattr(ZipUtils, "MAX_TOTAL_UNCOMPRESSED_BYTES", 4 * 1024 * 1024 * 1024)
    normal = tmp_path / "normal.zip"
    _make_zip(normal, [("folder/model.pth", b"model-data"), ("folder/model.index", b"index-data")])
    result = FileUtils.extract_zip(str(normal), str(extract_to))
    assert result["success"]
    assert result["model_file"] == "model.pth"
    assert result["index_file"] == "folder/model.index"
    assert (extract_to / "model.pth").read_bytes() == b"model-data"
    assert (extract_to / "folder" / "model.index").read_bytes() == b"index-data"


def _delete_manager(tmp_path):
    manager = VoiceChangerManager.__new__(VoiceChangerManager)
    manager.params = SimpleNamespace(model_dir=str(tmp_path / "models"))
    os.makedirs(manager.params.model_dir, exist_ok=True)
    manager.device_manager = SimpleNamespace(lock=threading.RLock())
    manager.settings = SimpleNamespace(activeModelId="m1")
    manager.vc = SimpleNamespace(vcmodel=SimpleNamespace(dispose=Mock()))
    manager.modelSlotManager = SimpleNamespace(remove_from_order=Mock())
    manager.store_setting = Mock()
    manager.get_info = Mock(return_value={"status": "OK"})
    return manager


def test_delete_active_model_disposes_before_removing_and_reports_failure(tmp_path, monkeypatch):
    manager = _delete_manager(tmp_path)
    slot_dir = os.path.join(manager.params.model_dir, "m1")
    os.makedirs(slot_dir)
    order = []
    manager.vc.vcmodel.dispose.side_effect = lambda: order.append(("dispose", manager.settings.activeModelId))
    original_rmtree = voice_manager_module.shutil.rmtree

    def record_rmtree(path, *args, **kwargs):
        order.append(("rmtree", manager.settings.activeModelId))
        return original_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(voice_manager_module.shutil, "rmtree", record_rmtree)
    manager.get_info.side_effect = lambda: {"active": manager.settings.activeModelId}
    result = manager.delete_model("m1")
    assert order[:2] == [("dispose", "m1"), ("rmtree", "")]
    assert manager.vc.vcmodel is None
    assert manager.settings.activeModelId == ""
    assert not os.path.exists(slot_dir)
    assert "error" not in result

    failed = _delete_manager(tmp_path)
    os.makedirs(os.path.join(failed.params.model_dir, "m1"), exist_ok=True)
    monkeypatch.setattr(voice_manager_module.shutil, "rmtree", Mock(side_effect=OSError("busy")))
    failure_result = failed.delete_model("m1")
    assert "error" in failure_result and "busy" in failure_result["error"]


def test_delete_active_model_stops_server_audio_before_lock_and_stream_cleanup(tmp_path, monkeypatch):
    manager = _delete_manager(tmp_path)
    slot_dir = os.path.join(manager.params.model_dir, "m1")
    os.makedirs(slot_dir)
    order = []

    class RecordingLock:
        def __enter__(self):
            order.append("lock")

        def __exit__(self, exc_type, exc, tb):
            return False

    manager.device_manager.lock = RecordingLock()
    manager.server_audio = SimpleNamespace(running=True, stop=Mock(side_effect=lambda: order.append("stop")))
    manager.vc.on_stream_stop = Mock(side_effect=lambda: order.append("stream_stop"))
    manager.vc.vcmodel.dispose.side_effect = lambda: order.append("dispose")
    original_rmtree = voice_manager_module.shutil.rmtree

    def record_rmtree(path, *args, **kwargs):
        order.append("rmtree")
        return original_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(voice_manager_module.shutil, "rmtree", record_rmtree)
    manager.delete_model("m1")

    assert order.index("stop") < order.index("lock")
    assert order.index("stream_stop") < order.index("dispose") < order.index("rmtree")
    manager.server_audio.stop.assert_called_once_with()
    manager.vc.on_stream_stop.assert_called_once_with()
    assert not os.path.exists(slot_dir)


def test_delete_inactive_model_does_not_stop_server_audio(tmp_path):
    manager = _delete_manager(tmp_path)
    manager.settings.activeModelId = "other"
    manager.server_audio = SimpleNamespace(running=True, stop=Mock())
    os.makedirs(os.path.join(manager.params.model_dir, "m1"), exist_ok=True)

    manager.delete_model("m1")

    manager.server_audio.stop.assert_not_called()


@pytest.mark.parametrize(
    ("exception", "expected_type"),
    [
        (VoiceChangerIsNotSelectedException(), "VoiceChangerIsNotSelectedException"),
        (PipelineNotInitializedException(), "PipelineNotInitializedException"),
    ],
)
def test_change_voice_returns_concise_model_state_errors(monkeypatch, exception, expected_type):
    manager = VoiceChangerManager.__new__(VoiceChangerManager)
    manager.settings = SimpleNamespace(passThrough=False)
    manager._model_switch_flag_lock = threading.Lock()
    manager._model_switch_count = 0
    manager.device_manager = SimpleNamespace(lock=threading.RLock())
    manager.vc = SimpleNamespace(on_request=Mock(side_effect=exception))
    monkeypatch.setattr(voice_manager_module, "register_current_thread_mmcss", Mock())

    result = manager.change_voice(__import__("numpy").zeros(1, dtype="float32"))

    assert result[3][0] == expected_type
    assert "Traceback (most recent call last)" not in result[3][1]
    assert result[3][1]


def test_cleanup_orphan_slot_files_keeps_referenced_and_custom_notes(tmp_path):
    model_dir = tmp_path / "models"
    slot = RVCModelSlot(
        modelId="m1",
        modelFile="model.pth",
        indexFile="active.index",
        iconFile="avatar.png",
    )
    saveSlotInfo(str(model_dir), "m1", slot)
    slot_dir = model_dir / "m1"
    for filename in (
        "model.pth", "active.index", "avatar.png", "notes.txt",
        "old.index", "old.png", "leftover.tmp",
    ):
        (slot_dir / filename).write_text("asset", encoding="utf-8")

    manager = ModelSlotManager(str(model_dir))
    removed = manager.cleanup_orphan_slot_files("m1")

    assert removed == ["leftover.tmp", "old.index", "old.png"]
    assert (slot_dir / "params.json").exists()
    for filename in ("model.pth", "active.index", "avatar.png", "notes.txt"):
        assert (slot_dir / filename).exists()
    for filename in ("leftover.tmp", "old.index", "old.png"):
        assert not (slot_dir / filename).exists()


def test_cleanup_stale_temp_files_respects_age(tmp_path):
    model_dir = tmp_path / "models"
    slot_dir = model_dir / "m1"
    slot_dir.mkdir(parents=True)
    manager = ModelSlotManager(str(model_dir))
    stale_tmp = model_dir / "old.tmp"
    stale_part = slot_dir / "old.part"
    fresh_tmp = slot_dir / "fresh.tmp"
    normal_json = slot_dir / "params.json"
    normal_model = slot_dir / "model.pth"
    for path in (stale_tmp, stale_part, fresh_tmp, normal_json, normal_model):
        path.write_text("data", encoding="utf-8")
    old_time = time.time() - 120
    os.utime(stale_tmp, (old_time, old_time))
    os.utime(stale_part, (old_time, old_time))

    assert manager.cleanup_stale_temp_files(max_age_sec=60) == 2
    assert not stale_tmp.exists()
    assert not stale_part.exists()
    assert fresh_tmp.exists()
    assert normal_json.exists()
    assert normal_model.exists()
