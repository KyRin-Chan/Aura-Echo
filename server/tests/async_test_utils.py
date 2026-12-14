"""Socket-free asyncio helpers for tests."""

import asyncio
import collections
import heapq
import time


class _LocalLoop(asyncio.AbstractEventLoop):
    """Socket-free minimal asyncio loop for deterministic coroutine testing."""

    def __init__(self):
        self._ready = collections.deque()
        self._scheduled = []
        self._closed = False

    def is_running(self):
        return not self._closed

    def is_closed(self):
        return self._closed

    def close(self):
        self._closed = True

    def time(self):
        return time.monotonic()

    def get_debug(self):
        return False

    def create_future(self):
        return asyncio.Future(loop=self)

    def create_task(self, c, *, name=None, context=None):
        return asyncio.Task(c, loop=self, name=name, context=context)

    def call_soon(self, cb, *args, context=None):
        handle = asyncio.Handle(cb, args, self, context)
        self._ready.append(handle)
        return handle

    def call_soon_threadsafe(self, cb, *args, context=None):
        return self.call_soon(cb, *args, context=context)

    def call_later(self, delay, cb, *args, context=None):
        return self.call_at(self.time() + delay, cb, *args, context=context)

    def call_at(self, when, cb, *args, context=None):
        handle = asyncio.TimerHandle(when, cb, args, self, context)
        heapq.heappush(self._scheduled, handle)
        return handle

    def _timer_handle_cancelled(self, handle):
        pass

    def run_in_executor(self, executor, func, *args):
        future = self.create_future()
        try:
            future.set_result(func(*args))
        except BaseException as exc:
            future.set_exception(exc)
        return future

    def shutdown_asyncgens(self):
        future = self.create_future()
        future.set_result(None)
        return future

    def shutdown_default_executor(self):
        future = self.create_future()
        future.set_result(None)
        return future

    def call_exception_handler(self, ctx):
        if "exception" in ctx:
            raise ctx["exception"]

    def run_until_complete(self, fut):
        asyncio._set_running_loop(self)
        try:
            task = asyncio.ensure_future(fut, loop=self)
            while not task.done():
                now = self.time()
                while self._scheduled and self._scheduled[0]._when <= now:
                    handle = heapq.heappop(self._scheduled)
                    if not handle._cancelled:
                        self._ready.append(handle)
                if not self._ready and self._scheduled:
                    delay = max(0.0, self._scheduled[0]._when - self.time())
                    if delay > 0:
                        time.sleep(delay)
                    now = self.time()
                    while self._scheduled and self._scheduled[0]._when <= now:
                        handle = heapq.heappop(self._scheduled)
                        if not handle._cancelled:
                            self._ready.append(handle)
                for _ in range(len(self._ready)):
                    handle = self._ready.popleft()
                    if not handle._cancelled:
                        handle._run()
            return task.result()
        finally:
            asyncio._set_running_loop(None)


def run_coro(coro):
    """Run a coroutine using a socket-free minimal asyncio event loop."""
    loop = _LocalLoop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()
