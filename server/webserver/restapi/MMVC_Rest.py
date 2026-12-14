import logging
import os
import asyncio
from collections import deque

from webserver.restapi.mods.TrustedOrigin import TrustedOriginMiddleware
from fastapi import FastAPI, Request, Response, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.routing import APIRoute
from fastapi.staticfiles import StaticFiles
from fastapi.exceptions import RequestValidationError
from typing import Callable
from voice_changer.VoiceChangerManager import VoiceChangerManager
from voice_changer.utils.PacketLossConcealment import ClockDriftTracker

from webserver.restapi.MMVC_Rest_Sounds import MMVC_Rest_Sounds
from webserver.restapi.MMVC_Rest_VoiceChanger import MMVC_Rest_VoiceChanger
from webserver.restapi.MMVC_Rest_Models import MMVC_Rest_Models
from webserver.restapi.MMVC_Rest_PretrainDownloader import MMVC_Rest_PretrainDownloader
from settings import get_settings
from const import TMP_DIR

logger = logging.getLogger(__name__)

class ValidationErrorLoggingRoute(APIRoute):
    def get_route_handler(self) -> Callable:
        original_route_handler = super().get_route_handler()

        async def custom_route_handler(request: Request) -> Response:
            try:
                return await original_route_handler(request)
            except RequestValidationError as e:  # type: ignore
                logger.exception(e)
                body = await request.body()
                detail = {"errors": e.errors(), "body": body.decode()}
                raise HTTPException(status_code=422, detail=detail)

        return custom_route_handler

class MMVC_Rest:
    _instance = None

    @classmethod
    def get_instance(cls, voiceChangerManager: VoiceChangerManager):
        if cls._instance is None:
            logger.info("Initializing...")
            settings = get_settings()
            app_fastapi = FastAPI()
            app_fastapi.router.route_class = ValidationErrorLoggingRoute
            app_fastapi.add_middleware(
                TrustedOriginMiddleware,
                allowed_origins=settings.allowed_origins,
                port=settings.port
            )

            app_fastapi.mount("/tmp", StaticFiles(directory=TMP_DIR), name="static")

            app_fastapi.mount(
                "/model_dir",
                StaticFiles(directory=settings.model_dir),
                name="static",
            )
            app_fastapi.mount(
                "/sound_dir",
                StaticFiles(directory=settings.sound_dir),
                name="static",
            )

            restVoiceChanger = MMVC_Rest_VoiceChanger(voiceChangerManager)
            app_fastapi.include_router(restVoiceChanger.router)
            
            modelsApi = MMVC_Rest_Models(voiceChangerManager)
            app_fastapi.include_router(modelsApi.router)

            soundsApi = MMVC_Rest_Sounds(voiceChangerManager)
            app_fastapi.include_router(soundsApi.router)

            pretrainDownloader = MMVC_Rest_PretrainDownloader(voiceChangerManager)
            app_fastapi.include_router(pretrainDownloader.router)

            # Raw high-performance WebSocket route for binary audio streaming
            import struct
            import asyncio
            from time import time
            import numpy as np

            loop = None
            active_websockets = set()
            active_progress_websockets = set()

            def emit_ws_stats(vol, perf, err):
                nonlocal loop
                if not active_websockets or not loop:
                    return
                
                if err is not None:
                    error_code, error_message = err
                    error_msg = f"{error_code}: {error_message}".encode("utf-8")
                    header = struct.pack("<qiffffBB", 0, 0, 0.0, 0.0, 0.0, 0.0, 1, 0)
                    payload = header + error_msg
                else:
                    header = struct.pack("<qiffffBB", 0, 0, vol, float(perf[0]), float(perf[1]), float(perf[2]), 0, 1)
                    payload = header
                
                async def send_all():
                    for ws in list(active_websockets):
                        try:
                            await ws.send_bytes(payload)
                        except Exception:
                            pass
                
                try:
                    asyncio.run_coroutine_threadsafe(send_all(), loop)
                except Exception as e:
                    logger.debug(f"Failed to schedule ws send: {e}")

            def emit_ws_progress(step: int, total: int, label: str):
                nonlocal loop
                if not active_progress_websockets or not loop:
                    return
                import json as _json
                payload = _json.dumps({"step": step, "total": total, "label": label})

                async def send_progress_all():
                    for ws in list(active_progress_websockets):
                        try:
                            await ws.send_text(payload)
                        except Exception:
                            pass

                try:
                    asyncio.run_coroutine_threadsafe(send_progress_all(), loop)
                except Exception as e:
                    logger.debug(f"Failed to schedule ws progress send: {e}")

            voiceChangerManager.setEmitTo(emit_ws_stats)
            voiceChangerManager.setProgressEmitTo(emit_ws_progress)

            @app_fastapi.websocket("/ws/voice")
            async def websocket_voice(websocket: WebSocket):
                nonlocal loop
                if loop is None:
                    try:
                        loop = asyncio.get_running_loop()
                    except Exception:
                        pass
                await websocket.accept()
                active_websockets.add(websocket)

                tracker = ClockDriftTracker(window_sec=60.0)
                stale_count = 0
                stale_ages = []
                last_stale_log_time = 0.0

                packet_queue: asyncio.Queue = asyncio.Queue(maxsize=2)
                dropped_packets: deque[tuple[int, int, bytes]] = deque(maxlen=16)
                _sentinel = object()

                async def _receiver():
                    try:
                        while True:
                            data = await websocket.receive_bytes()
                            recv_ts = round(time() * 1000)
                            if len(data) < 8:
                                continue
                            ts = struct.unpack("<q", data[:8])[0]
                            raw_audio = data[8:]
                            if packet_queue.full():
                                try:
                                    old_item = packet_queue.get_nowait()
                                    if old_item is not _sentinel:
                                        dropped_packets.append(old_item)
                                except asyncio.QueueEmpty:
                                    pass
                            await packet_queue.put((recv_ts, ts, raw_audio))
                    except WebSocketDisconnect:
                        pass
                    except Exception as recv_err:
                        logger.debug(f"WebSocket receiver ended: {recv_err}")
                    finally:
                        while True:
                            try:
                                packet_queue.put_nowait(_sentinel)
                                break
                            except asyncio.QueueFull:
                                try:
                                    dropped = packet_queue.get_nowait()
                                    if dropped is not _sentinel:
                                        dropped_packets.append(dropped)
                                except asyncio.QueueEmpty:
                                    break

                async def _send_frame(recv_ts: int, ts: int, out_audio: np.ndarray, vol: float, perf: list, err):
                    if err is not None:
                        error_code, error_message = err
                        logger.error(f"[WS] change_voice error: {error_code}: {error_message}")
                        error_msg = f"{error_code}: {error_message}".encode("utf-8")
                        header = struct.pack("<qiffffBB", 0, 0, 0.0, 0.0, 0.0, 0.0, 1, 0)
                        await websocket.send_bytes(header + error_msg)
                    else:
                        ping = recv_ts - ts
                        out_audio = np.array(out_audio, copy=True)
                        np.nan_to_num(out_audio, copy=False)
                        np.clip(out_audio, -1.0, 1.0, out=out_audio)
                        np.multiply(out_audio, 32767.0, out=out_audio)
                        np.rint(out_audio, out=out_audio)
                        out_bytes = out_audio.astype(np.int16).tobytes()
                        send_timestamp = round(time() * 1000)
                        header = struct.pack(
                            "<qiffffBB",
                            send_timestamp,
                            ping,
                            float(vol),
                            float(perf[0]),
                            float(perf[1]),
                            float(perf[2]),
                            0,
                            0,
                        )
                        logger.debug(f"[WS] Sending out_audio len: {len(out_bytes)}")
                        await websocket.send_bytes(header + out_bytes)

                recv_task = asyncio.create_task(_receiver())
                try:
                    while True:
                        item = await packet_queue.get()

                        # Drain any dropped intermediate packets to keep context continuous and client synced
                        while dropped_packets:
                            d_recv_ts, d_ts, d_raw = dropped_packets.popleft()
                            d_input = np.frombuffer(d_raw, dtype=np.int16).astype(np.float32) / 32768.0
                            stale_count += 1
                            stale_ages.append(tracker.update(d_recv_ts - d_ts))
                            if last_stale_log_time == 0.0:
                                last_stale_log_time = time()
                            out_audio, vol, perf, err = await asyncio.to_thread(
                                voiceChangerManager.skip_voice, d_input
                            )
                            await _send_frame(d_recv_ts, d_ts, out_audio, vol, perf, err)

                        if item is _sentinel:
                            break

                        recv_timestamp, ts, raw_audio = item
                        input_audio = np.frombuffer(raw_audio, dtype=np.int16).astype(np.float32) / 32768.0
                        logger.debug(f"[WS] Received raw_audio len: {len(raw_audio)}, input_audio len: {len(input_audio)}")

                        diff = recv_timestamp - ts
                        relative_age = tracker.update(diff)

                        if relative_age > 150:
                            stale_count += 1
                            stale_ages.append(relative_age)
                            current_time = time()
                            if last_stale_log_time == 0.0:
                                last_stale_log_time = current_time
                            elif current_time - last_stale_log_time >= 3.0:
                                avg_age = sum(stale_ages) // len(stale_ages) if stale_ages else 0
                                logger.warning(f"[WS] Stale packets detected: {stale_count} packet(s) skipped in the last {current_time - last_stale_log_time:.1f}s (avg relative age: {avg_age}ms). Skipping inference.")
                                stale_count = 0
                                stale_ages = []
                                last_stale_log_time = current_time

                            out_audio, vol, perf, err = await asyncio.to_thread(
                                voiceChangerManager.skip_voice, input_audio
                            )
                        else:
                            if stale_count > 0:
                                current_time = time()
                                duration = (current_time - last_stale_log_time) if last_stale_log_time > 0.0 else 0.0
                                avg_age = sum(stale_ages) // len(stale_ages) if stale_ages else 0
                                logger.warning(f"[WS] Stale packets detected: {stale_count} packet(s) skipped over {duration:.1f}s (avg relative age: {avg_age}ms). Skipping inference.")
                                stale_count = 0
                                stale_ages = []
                                last_stale_log_time = 0.0

                            out_audio, vol, perf, err = await asyncio.to_thread(
                                voiceChangerManager.change_voice, input_audio
                            )

                        await _send_frame(recv_timestamp, ts, out_audio, vol, perf, err)
                except WebSocketDisconnect:
                    logger.debug("WebSocket client disconnected from /ws/voice")
                except Exception as e:
                    logger.exception(f"Error in websocket_voice: {e}")
                finally:
                    if not recv_task.done():
                        recv_task.cancel()
                        try:
                            await recv_task
                        except asyncio.CancelledError:
                            pass
                    active_websockets.discard(websocket)
                    if stale_count > 0:
                        current_time = time()
                        duration = (current_time - last_stale_log_time) if last_stale_log_time > 0.0 else 0.0
                        avg_age = sum(stale_ages) // len(stale_ages) if stale_ages else 0
                        logger.warning(f"[WS] Stale packets detected: {stale_count} packet(s) skipped over {duration:.1f}s (avg relative age: {avg_age}ms). Skipping inference.")

            @app_fastapi.websocket("/ws/progress")
            async def websocket_progress(websocket: WebSocket):
                """Dedicated channel for model loading progress (JSON text frames)."""
                nonlocal loop
                if loop is None:
                    try:
                        loop = asyncio.get_running_loop()
                    except Exception:
                        pass
                await websocket.accept()
                active_progress_websockets.add(websocket)
                last_progress = getattr(voiceChangerManager, "_last_progress", None)
                if last_progress is not None:
                    try:
                        import json as _json
                        step, total, label = last_progress
                        await websocket.send_text(_json.dumps({"step": step, "total": total, "label": label}))
                    except Exception:
                        pass
                else:
                    try:
                        import json as _json
                        await websocket.send_text(_json.dumps({"step": 0, "total": 0, "label": ""}))
                    except Exception:
                        pass
                logger.debug("WebSocket client connected to /ws/progress")
                try:
                    # Keep the connection alive; this endpoint is receive-only from server side
                    while True:
                        # Wait for client close or any message (we don't process client messages)
                        await websocket.receive_text()
                except WebSocketDisconnect:
                    logger.debug("WebSocket client disconnected from /ws/progress")
                except Exception:
                    pass
                finally:
                    active_progress_websockets.discard(websocket)

            cls._instance = app_fastapi
            logger.info("Initialized.")
            return cls._instance

        return cls._instance
