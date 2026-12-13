"""Rich based command line presentation for AuraEcho."""

from __future__ import annotations

import logging
import json
import sys
import threading
import time
from collections.abc import Iterable, Mapping
from dataclasses import fields as dataclass_fields, is_dataclass
from datetime import datetime
from typing import Any, Sequence, Self

from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.logging import RichHandler
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)
from rich.table import Table
from rich.text import Text
from rich.theme import Theme


AURAECHO_THEME = Theme(
    {
        "accent": "#5E5457",
        "accent.bright": "#F2C6CE",
        "text": "#F3EFF0",
        "success": "#A8D5BA",
        "ready": "#A8D5BA",
        "warning": "#F0C987",
        "error": "#F28B92",
        "muted": "#8E8689",
        "log.time": "#7E787A",
        "log.module": "#C8C2C4",
        "logging.level.debug": "#7E787A",
        "logging.level.info": "#E8BCC4",
        "logging.level.warning": "#F0C987",
        "logging.level.error": "#F28B92",
        "logging.level.critical": "bold #1E1719 on #F28B92",
        "logging.keyword": "bold #F3EFF0",
        "repr.number": "#EBD0B3",
        "repr.number_complex": "#EBD0B3",
        "repr.str": "#F3EFF0",
        "repr.attrib_name": "#B5AEB0",
        "repr.attrib_equal": "#7E787A",
        "repr.attrib_value": "#F3EFF0",
        "repr.bool_true": "#A8D5BA",
        "repr.bool_false": "#F28B92",
        "repr.none": "#8E8689",
        "repr.call": "#E8BCC4",
        "repr.tag_start": "#7E787A",
        "repr.tag_name": "#E8BCC4",
        "repr.tag_contents": "#F3EFF0",
        "repr.tag_end": "#7E787A",
        "repr.url": "underline #F2C6CE",
        "repr.path": "#C8C2C4",
        "repr.filename": "#F3EFF0",
        "repr.uuid": "#EBD0B3",
        "repr.ipv4": "#F3EFF0",
        "repr.ipv6": "#F3EFF0",
        "repr.brace": "#7E787A",
        "repr.comma": "#7E787A",
        "repr.ellipsis": "#7E787A",
        "repr.eui48": "#EBD0B3",
        "repr.eui64": "#EBD0B3",
        "bar.back": "#3A3537",
        "bar.complete": "#F2C6CE",
        "bar.finished": "#A8D5BA",
        "bar.pulse": "#F2C6CE",
        "progress.description": "#F3EFF0",
        "progress.percentage": "#F2C6CE",
        "progress.download": "#C8C2C4",
        "progress.data.speed": "#EBD0B3",
        "progress.remaining": "#8E8689",
    }
)

_console: Console | None = None


def _truncate_log_text(value: str, max_len: int) -> str:
    value = value.replace("\r", " ").replace("\n", " ")
    if len(value) > max_len:
        return value[: max_len - 3] + "..."
    return value


def _compact_json_value(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        default=lambda item: list(item) if isinstance(item, set) else str(item),
    )


def format_log_value(val: Any, max_len: int = 80) -> str:
    """Format a value as a compact, single-line log field."""
    if val is None or isinstance(val, (bool, int, float)):
        return str(val)
    if isinstance(val, str):
        if val == "":
            return "''"
        return _truncate_log_text(val, max_len)
    if isinstance(val, dict):
        compact = _compact_json_value(val)
        if len(compact) > max_len:
            keys = list(val.keys())
            displayed = ", ".join(repr(key) for key in keys[:3])
            if len(keys) > 3:
                displayed += (", " if displayed else "") + "..."
            return f"dict(len={len(val)}, keys=[{displayed}])"
        return compact
    if isinstance(val, (list, tuple, set)):
        compact = _compact_json_value(val)
        if len(compact) > max_len:
            return f"{type(val).__name__}(len={len(val)})"
        return compact
    return _truncate_log_text(str(val), max_len)


def format_kv_summary(
    items: Mapping[str, Any] | Iterable[tuple[str, Any]],
    *,
    omit_empty: bool = True,
    max_value_len: int = 60,
    max_items: int = 10,
) -> str:
    """Format key/value pairs as a bounded, single-line summary."""
    pairs = items.items() if isinstance(items, Mapping) else items
    included = []
    for key, value in pairs:
        is_empty = (
            value is None
            or (isinstance(value, str) and value == "")
            or (isinstance(value, (list, dict, tuple)) and len(value) == 0)
        )
        if omit_empty and is_empty:
            continue
        included.append((key, value))
    visible = included[:max_items]
    summary = ", ".join(
        f"{key}={format_log_value(value, max_len=max_value_len)}"
        for key, value in visible
    )
    remaining = len(included) - len(visible)
    if remaining > 0:
        suffix = f" (+{remaining} more)"
        summary += suffix if summary else suffix.strip()
    return summary


def summarize_object(
    obj: Any,
    fields: Sequence[str] | None = None,
    *,
    omit_empty: bool = True,
    max_value_len: int = 60,
    max_items: int = 10,
) -> str:
    """Summarize selected fields from mappings, dataclasses, or objects."""
    if isinstance(obj, Mapping):
        items = ((name, obj[name]) for name in fields if name in obj) if fields is not None else obj
    elif is_dataclass(obj) and not isinstance(obj, type):
        names = fields if fields is not None else [field.name for field in dataclass_fields(obj)]
        items = ((name, getattr(obj, name)) for name in names if hasattr(obj, name))
    elif fields is not None:
        items = ((name, getattr(obj, name)) for name in fields if hasattr(obj, name))
    else:
        items = vars(obj).items()
    return format_kv_summary(
        items,
        omit_empty=omit_empty,
        max_value_len=max_value_len,
        max_items=max_items,
    )


class MorandiRichHandler(RichHandler):
    """Render logs in fixed, aligned columns with the AuraEcho palette."""

    _COMPACT_LEVELS = {
        logging.DEBUG: "DEBUG",
        logging.INFO: "INFO ",
        logging.WARNING: "WARN ",
        logging.ERROR: "ERROR",
        logging.CRITICAL: "CRIT ",
    }

    def render_message(self, record: logging.LogRecord, message: str):
        redundant_prefix = f"[{record.module}] "
        if message.startswith(redundant_prefix):
            message = message[len(redundant_prefix) :]
        return super().render_message(record, message)

    def render(self, *, record, traceback, message_renderable):
        compact_level = self._COMPACT_LEVELS.get(
            record.levelno, record.levelname[:5].ljust(5)
        )
        table = Table.grid(padding=(0, 1), expand=True)
        table.add_column(width=8, no_wrap=True, style="log.time")
        table.add_column(width=5, no_wrap=True)
        table.add_column(width=16, no_wrap=True, overflow="ellipsis", style="log.module")
        table.add_column(ratio=1)
        message = message_renderable
        if traceback is not None:
            message = Group(message_renderable, traceback)
        table.add_row(
            datetime.fromtimestamp(record.created).strftime("%H:%M:%S"),
            Text(compact_level, style=f"logging.level.{record.levelname.lower()}"),
            Text(record.module),
            message,
        )
        return table


def ensure_utf8_stdio() -> None:
    """Use UTF-8 for redirected and interactive output where supported."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def get_console() -> Console:
    """Return the shared AuraEcho Rich console."""
    global _console
    if _console is None:
        _console = Console(theme=AURAECHO_THEME)
    return _console


def configure_logging(log_level: str, log_file: str) -> logging.Logger:
    """Configure application logging with Rich terminal and plain file output."""
    numeric_level = getattr(logging, str(log_level).upper(), logging.INFO)
    if not isinstance(numeric_level, int):
        numeric_level = logging.INFO

    rich_handler = MorandiRichHandler(
        console=get_console(),
        level=numeric_level,
        show_time=True,
        show_level=True,
        show_path=False,
        markup=False,
        rich_tracebacks=True,
        tracebacks_show_locals=False,
    )
    rich_handler.setFormatter(logging.Formatter("%(message)s"))

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(min(logging.INFO, numeric_level))
    file_handler.setFormatter(
        logging.Formatter("%(asctime)-15s %(levelname)-8s [%(module)s] %(message)s")
    )
    root = logging.getLogger()
    for handler in root.handlers[:]:
        root.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass
    logging.basicConfig(
        level=min(logging.INFO, numeric_level),
        handlers=[file_handler, rich_handler],
        force=True,
    )
    logging.getLogger("faiss").setLevel(logging.WARNING)
    logging.getLogger("faiss.loader").setLevel(logging.WARNING)
    return logging.getLogger(__name__)


def _menu_panel(
    title: str,
    rows: list[tuple[str, str]],
    subtitle: str,
    note: str | None = None,
) -> Panel:
    table = Table.grid(padding=(0, 2))
    table.add_column(style="accent.bright", no_wrap=True)
    table.add_column(style="text")
    for label, description in rows:
        table.add_row(label, description)
    content = Group(table, Text.from_markup(f"\n[muted]{note}[/muted]")) if note else table
    return Panel(
        content,
        title=f"[accent.bright]AuraEcho[/accent.bright] [muted]{title}[/muted]",
        subtitle=f"[muted]{subtitle}[/muted]",
        box=box.ROUNDED,
        border_style="accent",
        width=66,
        padding=(1, 2),
    )


def render_pre_boot_step1(version: str, edition: str) -> None:
    get_console().print(
        _menu_panel(
            "Pre-Boot · Step 1 of 2",
            [("[1] HTTP", "Standard, unencrypted"), ("[2] HTTPS", "Encrypted, self-signed TLS")],
            f"{version} · {edition}",
            "Auto-boot: HTTP + localhost",
        )
    )


def render_pre_boot_step2(protocol: str, lan_ip: str | None) -> None:
    rows = [("[1] 127.0.0.1", "This machine only")]
    if lan_ip:
        rows.append((f"[2] {lan_ip}", "LAN / local network"))
    all_interfaces_key = "[3]" if lan_ip else "[2]"
    rows.append((f"{all_interfaces_key} 0.0.0.0", "All network interfaces"))
    note = "HTTPS is recommended for browser microphone access over LAN." if protocol == "https" else "HTTP on a non-localhost address will be upgraded to HTTPS."
    get_console().print(
        _menu_panel(
            "Pre-Boot · Step 2 of 2",
            rows,
            f"Protocol: {protocol.upper()}",
            f"Auto-select: 127.0.0.1 · {note}",
        )
    )


def render_boot_summary(protocol: str, host: str, port: int, upgraded_https: bool = False) -> None:
    table = Table.grid(padding=(0, 2))
    table.add_column(style="muted")
    table.add_column(style="text")
    table.add_row("Protocol", protocol.upper())
    table.add_row("Listen address", f"{host}:{port}")
    if upgraded_https:
        table.add_row("Security", "Automatically upgraded to HTTPS for browser microphone access")
    get_console().print(Panel(table, title="[accent.bright]Boot configuration[/accent.bright]", box=box.ROUNDED, border_style="accent", expand=False))


def run_live_countdown(
    prompt: str,
    valid: set,
    timeout: int,
    read_key_fn,
) -> str | None:
    """Poll for a valid key while updating a transient Rich countdown."""
    if not sys.stdin.isatty() or not get_console().is_terminal:
        return None

    started = time.monotonic()
    choice = None
    with Live("", console=get_console(), transient=True, refresh_per_second=20) as live:
        while True:
            remaining = max(0.0, timeout - (time.monotonic() - started))
            live.update(f"[accent.bright]{prompt}[/accent.bright] [muted]({int(remaining + 0.999)}s)[/muted]")
            if remaining <= 0:
                break
            poll_started = time.monotonic()
            key = read_key_fn(min(remaining, 0.05))
            if key and key in valid:
                choice = key
                break
            time.sleep(max(0.0, 0.05 - (time.monotonic() - poll_started)))
    if choice is not None:
        get_console().print(f"[success]Selected: [{choice}][/success]")
    return choice


def render_startup_banner(
    version: str,
    edition: str,
    python_version: str,
    protocol: str,
    host: str,
    port: int,
) -> None:
    table = Table.grid(padding=(0, 2))
    table.add_column(style="muted")
    table.add_column(style="text")
    table.add_row("Version", version)
    table.add_row("Edition", edition)
    table.add_row("Python", python_version)
    table.add_row("Listening", f"{protocol.upper()} · {host}:{port}")
    get_console().print(Panel(table, title="[accent.bright]AuraEcho[/accent.bright]", subtitle="[muted]Voice Changer Server[/muted]", box=box.ROUNDED, border_style="accent", expand=False))


def render_server_ready(
    proto: str,
    host: str,
    port: int,
    lan_ip: str | None = None,
    ssl_certfile: str | None = None,
    ssl_enabled: bool = False,
) -> None:
    table = Table.grid(padding=(0, 2))
    table.add_column(style="muted")
    table.add_column()
    display_host = "127.0.0.1" if host == "0.0.0.0" else host
    table.add_row("Local", f"[accent.bright]{proto}://{display_host}:{port}/[/accent.bright]")
    if host == "0.0.0.0" and lan_ip:
        table.add_row("LAN", f"[accent.bright]{proto}://{lan_ip}:{port}/[/accent.bright]")
    if ssl_enabled:
        ssl_status = f"Custom certificate · {ssl_certfile}" if ssl_certfile else "Self-signed certificate"
    else:
        ssl_status = "Not enabled"
    table.add_row("SSL", ssl_status)
    table.add_row("Stop", "Press Ctrl+C to stop")
    get_console().print(Panel(table, title="[ready]AuraEcho server is ready[/ready]", box=box.ROUNDED, border_style="ready", expand=False))


class _DownloadProgressHandle:
    def __init__(self, manager: "_DownloadProgressManager", task_id: int):
        self._manager = manager
        self.task_id = task_id

    def update(self, advance: int) -> None:
        self._manager.update(self.task_id, advance)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self._manager.remove(self.task_id)


class _DownloadProgressManager:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            DownloadColumn(),
            TransferSpeedColumn(),
            TimeRemainingColumn(),
            console=get_console(),
            transient=True,
            disable=not get_console().is_terminal,
        )
        self.active: set[int] = set()

    def add(self, filename: str, total: int | None) -> _DownloadProgressHandle:
        with self.lock:
            if not self.active:
                self.progress.start()
            task_id = self.progress.add_task(filename, total=total)
            self.active.add(task_id)
            return _DownloadProgressHandle(self, task_id)

    def update(self, task_id: int, advance: int) -> None:
        with self.lock:
            if task_id in self.active:
                self.progress.update(task_id, advance=advance)

    def remove(self, task_id: int) -> None:
        with self.lock:
            if task_id not in self.active:
                return
            self.progress.remove_task(task_id)
            self.active.remove(task_id)
            if not self.active:
                self.progress.stop()


_download_progress_manager = _DownloadProgressManager()


def download_progress(filename: str, total: int | None) -> _DownloadProgressHandle:
    """Create a context-managed progress handle for one download task."""
    return _download_progress_manager.add(filename, total)
