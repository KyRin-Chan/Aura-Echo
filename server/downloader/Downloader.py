import asyncio
import json
import logging
import os
import threading

import aiohttp
from downloader.HttpClient import HttpClient
from tqdm import tqdm
from threading import Lock
from xxhash import xxh128
from const import ASSETS_FILE
from Exceptions import DownloadVerificationException

logger = logging.getLogger(__name__)

lock = Lock()
_path_locks: dict[str, asyncio.Lock] = {}
_path_locks_guard = threading.Lock()
DOWNLOAD_TIMEOUT = aiohttp.ClientTimeout(total=600, sock_connect=30, sock_read=60)
MAX_DOWNLOAD_ATTEMPTS = 3

if os.path.exists(ASSETS_FILE):
    with open(ASSETS_FILE, encoding='utf-8') as f:
        files = json.load(f)
else:
    files = {}


async def _get_path_lock(path: str) -> asyncio.Lock:
    normalized_path = os.path.realpath(path)
    with _path_locks_guard:
        path_lock = _path_locks.get(normalized_path)
        if path_lock is None:
            path_lock = asyncio.Lock()
            _path_locks[normalized_path] = path_lock
        return path_lock


async def _request_with_retry(request):
    for attempt in range(MAX_DOWNLOAD_ATTEMPTS):
        try:
            response = await request()
            if response.status >= 500:
                if attempt + 1 >= MAX_DOWNLOAD_ATTEMPTS:
                    response.raise_for_status()
                await asyncio.sleep(0.5 * (2 ** attempt))
                continue
            response.raise_for_status()
            return response
        except aiohttp.ClientResponseError as exc:
            if exc.status < 500 or attempt + 1 >= MAX_DOWNLOAD_ATTEMPTS:
                raise
            await asyncio.sleep(0.5 * (2 ** attempt))
        except (aiohttp.ClientError, asyncio.TimeoutError):
            if attempt + 1 >= MAX_DOWNLOAD_ATTEMPTS:
                raise
            await asyncio.sleep(0.5 * (2 ** attempt))
    raise RuntimeError("Download request exhausted retries")


async def download(params: dict):
    url = params["url"]
    saveTo = params["saveTo"]
    async with (await _get_path_lock(saveTo)):
        s = await HttpClient.get_client()
        dirname = os.path.dirname(saveTo)
        if dirname:
            os.makedirs(dirname, exist_ok=True)

        part_path = f"{saveTo}.part"
        expected_hash = params.get('hash')

        if os.path.exists(saveTo):
            hasher = xxh128()
            with open(saveTo, 'rb') as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    hasher.update(chunk)
            existing_hash = hasher.hexdigest()
            known_hash = expected_hash if expected_hash is not None else files.get(saveTo)
            if known_hash is not None and existing_hash == known_hash:
                try:
                    os.remove(part_path)
                except OSError:
                    pass
                logger.info(f'Verified {saveTo}')
                return

        hasher = xxh128()
        part_offset = None
        if os.path.exists(part_path):
            part_offset = os.path.getsize(part_path)
            with open(part_path, 'rb') as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    hasher.update(chunk)

        head = await _request_with_retry(lambda: s.head(url, allow_redirects=True, timeout=DOWNLOAD_TIMEOUT))
        raw_length = head.headers.get("content-length")
        content_length = int(raw_length) if raw_length is not None else None
        accept_ranges = 'bytes' in (head.headers.get("Accept-Ranges") or '').lower()
        resume_download = (
            part_offset is not None and part_offset > 0
            and (content_length is None or part_offset < content_length)
            and accept_ranges
        )

        async def fetch_and_write(resume: bool) -> None:
            nonlocal hasher
            request_headers = {'Range': f'bytes={part_offset}-'} if resume else None
            response = await _request_with_retry(
                lambda: s.get(url, headers=request_headers, allow_redirects=True, timeout=DOWNLOAD_TIMEOUT)
            )
            append = resume and response.status == 206 and (response.headers.get("Content-Range") or "").lower().startswith(f"bytes {part_offset}-")
            if resume and not append:
                release = getattr(response, "release", None)
                if release is not None:
                    release()
                hasher.reset()
                response = await _request_with_retry(
                    lambda: s.get(url, allow_redirects=True, timeout=DOWNLOAD_TIMEOUT)
                )
            body_length = response.content_length
            progress_bar = tqdm(
                total=body_length,
                leave=False,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=os.path.basename(saveTo),
            )
            with progress_bar, open(part_path, "ab" if append else "wb") as f:
                async for chunk in response.content.iter_chunked(1024 * 1024):
                    progress_bar.update(len(chunk))
                    f.write(chunk)
                    hasher.update(chunk)

        # A stream can fail after some bytes have arrived. Retry from byte zero so
        # both the partial file and digest start from a known state.
        for attempt in range(MAX_DOWNLOAD_ATTEMPTS):
            try:
                await fetch_and_write(resume_download if attempt == 0 else False)
                break
            except (aiohttp.ClientError, asyncio.TimeoutError):
                if attempt + 1 >= MAX_DOWNLOAD_ATTEMPTS:
                    raise
                try:
                    os.remove(part_path)
                except OSError:
                    pass
                hasher.reset()
                await asyncio.sleep(0.5 * (2 ** attempt))

        final_hash = hasher.hexdigest()
        if expected_hash is not None and final_hash != expected_hash:
            try:
                os.remove(part_path)
            except OSError:
                pass
            raise DownloadVerificationException(saveTo, final_hash, expected_hash)

        os.replace(part_path, saveTo)
        write_file_entry(saveTo, final_hash)


def write_file_entry(saveTo: str, hash: str):
    global lock, files
    assets_dir = os.path.dirname(os.path.abspath(ASSETS_FILE))
    os.makedirs(assets_dir, exist_ok=True)
    temp_path = f"{ASSETS_FILE}.tmp"
    with lock:
        files[saveTo] = hash
        try:
            with open(temp_path, 'w', encoding='utf-8') as f:
                json.dump(files, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp_path, ASSETS_FILE)
        except Exception:
            try:
                os.remove(temp_path)
            except OSError:
                pass
            raise
