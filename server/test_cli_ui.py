import logging
import io
import os
import re
import sys
import shutil
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pytest

from rich.console import Console
from rich.logging import RichHandler

from utils import cli_ui


@pytest.fixture
def tmp_path():
    path = Path(__file__).parent / f".cli-ui-model-test-{uuid.uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def test_format_log_value_compacts_and_truncates_values():
    assert cli_ui.format_log_value(None) == "None"
    assert cli_ui.format_log_value(True) == "True"
    assert cli_ui.format_log_value(12) == "12"
    assert cli_ui.format_log_value("") == "''"
    assert cli_ui.format_log_value("a\nb\rc", max_len=20) == "a b c"
    assert cli_ui.format_log_value("abcdefgh", max_len=6) == "abc..."
    assert cli_ui.format_log_value({"a": 1}, max_len=20) == '{"a":1}'
    assert cli_ui.format_log_value({"a": 1, "b": 2, "c": 3, "d": 4}, max_len=5) == "dict(len=4, keys=['a', 'b', 'c', ...])"
    assert cli_ui.format_log_value([1, 2, 3], max_len=4) == "list(len=3)"


def test_format_kv_summary_omits_empty_values_and_limits_items():
    assert cli_ui.format_kv_summary({"empty": None, "name": "", "values": [], "ok": True}) == "ok=True"
    assert cli_ui.format_kv_summary({"a": 1, "b": 2, "c": 3}, max_items=2) == "a=1, b=2 (+1 more)"
    assert cli_ui.format_kv_summary([("a", "long value")], max_value_len=6) == "a=lon..."


def test_summarize_object_supports_dataclass_and_mapping():
    @dataclass
    class Sample:
        name: str
        count: int

    assert cli_ui.summarize_object(Sample("demo", 3)) == "name=demo, count=3"
    assert cli_ui.summarize_object({"host": "localhost", "secret": "hidden"}, ["host"]) == "host=localhost"


def test_model_slot_summaries_and_update_logging(tmp_path, caplog):
    from data.ModelSlot import ModelSlot, RVCModelSlot, saveSlotInfo
    from voice_changer.ModelSlotManager import ModelSlotManager

    assert ModelSlot(modelId="base").summary() == "base"
    assert ModelSlot(modelId="base", name="Voice", voiceChangerType="MMVC").summary() == "base (Voice) [MMVC]"
    rvc_slot = RVCModelSlot(modelId="rvc1", name="Singer", version="v2", modelType="pyTorchRVC", samplingRate=40000, embedder="hubert_base")
    assert rvc_slot.summary() == "rvc1 (Singer) [RVC v2, pyTorchRVC, 40000Hz, hubert_base]"

    saveSlotInfo(str(tmp_path), "rvc1", rvc_slot)
    manager = ModelSlotManager(str(tmp_path))
    caplog.set_level(logging.DEBUG)
    manager.update_model_info("rvc1", "name", "New Singer")
    assert "Updated slot rvc1 (New Singer): name Singer -> New Singer" in caplog.text
    assert all("RVCModelSlot(" not in record.message for record in caplog.records if record.levelno == logging.INFO)
    assert any("RVCModelSlot(" in record.message for record in caplog.records if record.levelno == logging.DEBUG)
    caplog.clear()
    manager.update_model_info("rvc1", "name", "New Singer")
    assert "unchanged: name=New Singer" in caplog.text
    assert "Saved slot" in caplog.text
    assert "RVCModelSlot(" in caplog.text
    with open(tmp_path / "rvc1" / "params.json", encoding="utf-8") as params_file:
        saved = __import__("json").load(params_file)
    assert saved["name"] == "New Singer"


def test_configure_logging_reconfigures_levels_and_writes_plain_utf8():
    log_path = os.path.join(os.path.dirname(__file__), f".cli-ui-test-{uuid.uuid4().hex}.log")

    cli_ui.configure_logging("info", str(log_path))
    assert logging.getLogger("faiss").level == logging.WARNING
    assert logging.getLogger("faiss.loader").level == logging.WARNING
    logger = logging.getLogger("cli_ui_test")
    logger.debug("hidden debug")
    logger.info("info [with brackets] café")
    root = logging.getLogger()
    assert any(isinstance(handler, RichHandler) for handler in root.handlers)
    file_handler = next(handler for handler in root.handlers if isinstance(handler, logging.FileHandler))
    assert file_handler.encoding.lower().replace("-", "") == "utf8"

    cli_ui.configure_logging("debug", str(log_path))
    logger.debug("visible debug")
    for handler in logging.getLogger().handlers:
        handler.flush()

    try:
        with open(log_path, encoding="utf-8") as log_file:
            contents = log_file.read()
        assert "info [with brackets] café" in contents
        assert "visible debug" in contents
        assert "hidden debug" not in contents
        assert re.search(r"\x1b\[[0-9;]*m", contents) is None
    finally:
        root = logging.getLogger()
        for handler in root.handlers[:]:
            root.removeHandler(handler)
            handler.close()
        try:
            os.remove(log_path)
        except FileNotFoundError:
            pass


def test_warm_high_contrast_theme_styles_and_fixed_log_columns():
    expected_styles = {
        "accent": "#5e5457",
        "accent.bright": "#f2c6ce",
        "text": "#f3eff0",
        "success": "#a8d5ba",
        "ready": "#a8d5ba",
        "warning": "#f0c987",
        "error": "#f28b92",
        "muted": "#8e8689",
        "log.time": "#7e787a",
        "log.module": "#c8c2c4",
        "logging.level.debug": "#7e787a",
        "logging.level.info": "#e8bcc4",
        "logging.level.warning": "#f0c987",
        "logging.level.error": "#f28b92",
        "logging.level.critical": "bold #1e1719 on #f28b92",
        "logging.keyword": "bold #f3eff0",
        "repr.number": "#ebd0b3",
        "repr.number_complex": "#ebd0b3",
        "repr.str": "#f3eff0",
        "repr.attrib_name": "#b5aeb0",
        "repr.attrib_equal": "#7e787a",
        "repr.attrib_value": "#f3eff0",
        "repr.bool_true": "#a8d5ba",
        "repr.bool_false": "#f28b92",
        "repr.none": "#8e8689",
        "repr.call": "#e8bcc4",
        "repr.tag_start": "#7e787a",
        "repr.tag_name": "#e8bcc4",
        "repr.tag_contents": "#f3eff0",
        "repr.tag_end": "#7e787a",
        "repr.url": "underline #f2c6ce",
        "repr.path": "#c8c2c4",
        "repr.filename": "#f3eff0",
        "repr.uuid": "#ebd0b3",
        "repr.ipv4": "#f3eff0",
        "repr.ipv6": "#f3eff0",
        "repr.brace": "#7e787a",
        "repr.comma": "#7e787a",
        "repr.ellipsis": "#7e787a",
        "repr.eui48": "#ebd0b3",
        "repr.eui64": "#ebd0b3",
        "bar.back": "#3a3537",
        "bar.complete": "#f2c6ce",
        "bar.finished": "#a8d5ba",
        "bar.pulse": "#f2c6ce",
        "progress.description": "#f3eff0",
        "progress.percentage": "#f2c6ce",
        "progress.download": "#c8c2c4",
        "progress.data.speed": "#ebd0b3",
        "progress.remaining": "#8e8689",
    }
    for style_name, expected in expected_styles.items():
        assert str(cli_ui.AURAECHO_THEME.styles[style_name]).lower() == expected

    output = io.StringIO()
    console = Console(file=output, theme=cli_ui.AURAECHO_THEME, width=120, color_system=None)
    handler = cli_ui.MorandiRichHandler(
        console=console,
        markup=False,
        rich_tracebacks=True,
        tracebacks_show_locals=False,
        show_time=False,
        show_level=False,
        show_path=False,
    )
    handler.setFormatter(logging.Formatter("%(message)s"))
    timestamp = 1_700_000_000.0
    records = [
        logging.LogRecord(
            "test", logging.WARNING, __file__, 1, "[ServerAudio] warning details", (), None
        ),
        logging.LogRecord("test", logging.INFO, __file__, 2, "info details", (), None),
    ]
    records[0].created = timestamp
    records[0].module = "ServerAudio"
    records[1].created = timestamp + 1
    records[1].module = "OtherModule"
    for record in records:
        handler.handle(record)

    lines = output.getvalue().splitlines()
    expected_time = datetime.fromtimestamp(timestamp).strftime("%H:%M:%S")
    assert any(expected_time in line and "WARN " in line for line in lines)
    assert any("INFO " in line for line in lines)
    warning_line = next(line for line in lines if "warning details" in line)
    info_line = next(line for line in lines if "info details" in line)
    assert warning_line.count("ServerAudio") == 1
    assert "OtherModule" in info_line
    assert warning_line.index("warning details") == info_line.index("info details")


def test_download_progress_sequential_and_unknown_total():
    with cli_ui.download_progress("first.bin", 3) as progress:
        progress.update(1)
    with cli_ui.download_progress("unknown.bin", None) as progress:
        progress.update(2)
    assert not cli_ui._download_progress_manager.active


def test_download_progress_supports_overlapping_tasks():
    barrier = threading.Barrier(2)
    errors = []

    def worker(name):
        try:
            with cli_ui.download_progress(name, 10) as progress:
                progress.update(1)
                barrier.wait(timeout=3)
                progress.update(1)
        except Exception as exc:  # surfaced in the main test thread
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(f"file-{index}",)) for index in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)

    assert not any(thread.is_alive() for thread in threads)
    assert errors == []
    assert not cli_ui._download_progress_manager.active


def test_rich_cli_renderers_do_not_raise():
    cli_ui.render_pre_boot_step1("v1.2.3", "Community")
    cli_ui.render_pre_boot_step2("https", "192.168.1.10")
    cli_ui.render_pre_boot_step2("http", None)
    cli_ui.render_boot_summary("https", "0.0.0.0", 8000, upgraded_https=True)
    cli_ui.render_startup_banner("v1.2.3", "Community", "3.12.0", "http", "127.0.0.1", 8000)
    cli_ui.render_server_ready("https", "0.0.0.0", 8000, "192.168.1.10", ssl_enabled=True)
    cli_ui.render_server_ready("http", "127.0.0.1", 8000)


def test_pre_boot_step1_keeps_metadata_and_auto_boot_note_visible(monkeypatch):
    output = io.StringIO()
    console = Console(file=output, theme=cli_ui.AURAECHO_THEME, width=100, color_system=None)
    monkeypatch.setattr(cli_ui, "_console", console)

    cli_ui.render_pre_boot_step1("v1.2.0-b2585-96c3b89", "Nvidia-CUDA")

    rendered = output.getvalue()
    assert "v1.2.0-b2585-96c3b89" in rendered
    assert "Nvidia-CUDA" in rendered
    assert "Auto-boot: HTTP + localhost" in rendered


def test_countdown_returns_immediately_without_tty(monkeypatch):
    class NonTty:
        def isatty(self):
            return False

    monkeypatch.setattr(sys, "stdin", NonTty())
    assert cli_ui.run_live_countdown("Choose", {"1"}, 5, lambda remaining: None) is None
