import asyncio
import os
import shutil
import sys
import uuid
from pathlib import Path

import pytest
from xxhash import xxh128

SERVER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SERVER_DIR not in sys.path:
    sys.path.insert(0, SERVER_DIR)

from downloader import Downloader as downloader
from downloader.TensorRTManager import prune_trt_cache
from voice_changer.RVC.onnx_exporter import export2onnx
from Exceptions import DownloadVerificationException
from tests.async_test_utils import run_coro


@pytest.fixture
def tmp_path():
    path = Path(SERVER_DIR) / f".downloader-cache-test-{uuid.uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _hash(data: bytes) -> str:
    hasher = xxh128()
    hasher.update(data)
    return hasher.hexdigest()


class _Content:
    def __init__(self, body: bytes):
        self.body = body

    async def iter_chunked(self, size):
        for start in range(0, len(self.body), max(1, min(size, 3))):
            await asyncio.sleep(0)
            yield self.body[start:start + max(1, min(size, 3))]


class _Response:
    def __init__(self, status=200, headers=None, body=b""):
        self.status = status
        self.headers = headers or {}
        self.content = _Content(body)
        self.content_length = len(body) if body is not None else None

    def raise_for_status(self):
        if self.status >= 400:
            raise RuntimeError(f"HTTP {self.status}")


class _Session:
    def __init__(self, body: bytes, ranged_response=None):
        self.body = body
        self.ranged_response = ranged_response
        self.get_calls = []

    async def head(self, url, **kwargs):
        return _Response(headers={"content-length": str(len(self.body)), "Accept-Ranges": "Bytes"})

    async def get(self, url, headers=None, **kwargs):
        self.get_calls.append(headers)
        if headers and self.ranged_response is not None:
            return self.ranged_response
        if headers:
            # Deliberately ignore Range and send the whole object.
            return _Response(200, {"content-length": str(len(self.body))}, self.body)
        return _Response(200, {"content-length": str(len(self.body))}, self.body)


def _install_session(monkeypatch, session, assets_path):
    async def get_client():
        return session

    monkeypatch.setattr(downloader.HttpClient, "get_client", get_client)
    monkeypatch.setattr(downloader, "ASSETS_FILE", str(assets_path))
    monkeypatch.setattr(downloader, "files", {})


def test_download_ignored_range_restarts_from_zero(tmp_path, monkeypatch):
    body = b"the complete model payload"
    target = tmp_path / "model.bin"
    part = Path(f"{target}.part")
    part.write_bytes(b"stale bytes")
    session = _Session(body)
    _install_session(monkeypatch, session, tmp_path / "assets.json")

    run_coro(downloader.download({"url": "https://test/model", "saveTo": str(target), "hash": _hash(body)}))

    assert target.read_bytes() == body
    assert not part.exists()
    assert len(session.get_calls) == 2


def test_download_valid_206_resumes_and_replaces_target(tmp_path, monkeypatch):
    body = b"abcdef-model"
    offset = 6
    target = tmp_path / "model.bin"
    part = Path(f"{target}.part")
    part.write_bytes(body[:offset])
    ranged = _Response(206, {"Content-Range": f"bytes {offset}-{len(body)-1}/{len(body)}"}, body[offset:])
    session = _Session(body, ranged)
    _install_session(monkeypatch, session, tmp_path / "assets.json")

    run_coro(downloader.download({"url": "https://test/model", "saveTo": str(target), "hash": _hash(body)}))

    assert target.read_bytes() == body
    assert not part.exists()
    assert session.get_calls == [{"Range": f"bytes={offset}-"}]


def test_hash_mismatch_removes_part_and_preserves_existing_target(tmp_path, monkeypatch):
    target = tmp_path / "model.bin"
    target.write_bytes(b"previous verified model")
    part = Path(f"{target}.part")
    part.write_bytes(b"damaged partial")
    body = b"new model content"
    _install_session(monkeypatch, _Session(body), tmp_path / "assets.json")

    with pytest.raises(DownloadVerificationException):
        run_coro(downloader.download({"url": "https://test/model", "saveTo": str(target), "hash": "incorrect"}))

    assert target.read_bytes() == b"previous verified model"
    assert not part.exists()


def test_concurrent_downloads_to_same_path_are_serialized(tmp_path, monkeypatch):
    body = b"serialized payload"
    target = tmp_path / "model.bin"
    session = _Session(body)
    _install_session(monkeypatch, session, tmp_path / "assets.json")

    async def run_both():
        await asyncio.gather(*[
            downloader.download({"url": "https://test/model", "saveTo": str(target), "hash": _hash(body)})
            for _ in range(2)
        ])

    run_coro(run_both())
    assert target.read_bytes() == body
    assert not Path(f"{target}.part").exists()
    assert len(session.get_calls) == 1


def test_prune_trt_cache_enforces_file_and_byte_quotas(tmp_path):
    cache = tmp_path / "trt_cache"
    cache.mkdir()
    paths = []
    for index, size in enumerate((3, 3, 3, 3)):
        path = cache / f"cache-{index}"
        path.write_bytes(bytes([index]) * size)
        os.utime(path, (100 + index, 100 + index))
        paths.append(path)

    removed = prune_trt_cache(str(cache), max_bytes=7, max_files=3)

    assert removed == 2
    assert sorted(p.name for p in cache.iterdir()) == ["cache-2", "cache-3"]
    assert prune_trt_cache(str(cache), max_bytes=100, max_files=1) == 1
    assert [p.name for p in cache.iterdir()] == ["cache-3"]
    assert prune_trt_cache(str(tmp_path / "missing")) == 0


def test_atomic_onnx_save_failure_preserves_target_and_cleans_temp(tmp_path, monkeypatch):
    target = tmp_path / "model.onnx"
    target.write_bytes(b"old valid model")

    def interrupted_save(model, path):
        Path(path).write_bytes(b"partial")
        raise OSError("simulated interrupted write")

    monkeypatch.setattr(export2onnx.onnx, "save", interrupted_save)
    with pytest.raises(OSError):
        export2onnx._save_onnx_atomically(object(), str(target))

    assert target.read_bytes() == b"old valid model"
    assert not Path(f"{target}.tmp").exists()
