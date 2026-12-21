import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

from PIL import Image
import pytest

from utils import observe


@pytest.fixture
def local_ocr(monkeypatch):
    def recognize(image):
        print("OCR initialization message")
        return [{"txt": "普通的战利品", "score": .98,
                 "box": [[10, 20], [80, 20], [80, 40], [10, 40]]}]

    ocr = SimpleNamespace(run=Mock(side_effect=recognize), exit_ocr=Mock())
    monkeypatch.setitem(sys.modules, "module.config", SimpleNamespace(cfg=SimpleNamespace(
        game_title_name="崩坏：星穹铁道", cloud_game_enable=False)))
    monkeypatch.setitem(sys.modules, "module.ocr", SimpleNamespace(ocr=ocr))
    monkeypatch.setenv("MARCH7TH_CONFIG_READONLY", "1")
    from utils import runs
    monkeypatch.setattr(runs, "read_active_run", lambda: None)
    return ocr


def test_offline_observation_is_text_json_and_saves_only_when_requested(tmp_path, local_ocr, capsys):
    image_path = tmp_path / "existing.png"
    Image.new("RGB", (160, 90)).save(image_path)
    out = io.StringIO()
    assert observe.print_observation(image_path, out=out) == 0
    data = json.loads(out.getvalue())
    assert data["text"] == "普通的战利品"
    assert data["texts"][0]["box"][0] == [10, 20]
    assert data["image_size"] == [160, 90]
    assert data["coordinate_space"] == "image_pixels"
    assert data["screen_position"] is None
    assert data["screenshot"] is None
    assert list(tmp_path.iterdir()) == [image_path]
    assert "data:image" not in out.getvalue()
    assert "OCR initialization message" in capsys.readouterr().err
    local_ocr.exit_ocr.assert_called_once()

    saved = tmp_path / "explicit.png"
    data = observe.observe(image_path, saved)
    assert data["screenshot"] == str(saved)
    with Image.open(saved) as image:
        assert image.size == (160, 90)


def test_live_observation_only_captures_once(tmp_path, monkeypatch, local_ocr):
    screenshot = ModuleType("module.automation.screenshot")
    capture = Mock(return_value=(Image.new("RGB", (160, 90)), (20, 30, 160, 90), .5))
    screenshot.Screenshot = SimpleNamespace(take_screenshot=capture)
    monkeypatch.setitem(sys.modules, "module.automation", ModuleType("module.automation"))
    monkeypatch.setitem(sys.modules, "module.automation.screenshot", screenshot)
    data = observe.observe()
    capture.assert_called_once_with(
        "崩坏：星穹铁道", use_background_screenshot=True, require_background=True,
    )
    assert data["source"] == "game"
    assert data["screen_position"] == [20, 30, 160, 90]
    assert data["scale_factor"] == .5
    assert data["screenshot"] is None


def test_covered_game_never_falls_back_to_desktop(monkeypatch, local_ocr):
    capture = Mock(return_value=False)
    screenshot = SimpleNamespace(Screenshot=SimpleNamespace(
        take_screenshot=capture, get_window=Mock(return_value=SimpleNamespace(_hWnd=42)),
    ))
    monkeypatch.setitem(sys.modules, "module.automation", ModuleType("module.automation"))
    monkeypatch.setitem(sys.modules, "module.automation.screenshot", screenshot)
    monkeypatch.setitem(sys.modules, "win32gui", SimpleNamespace(
        IsIconic=Mock(return_value=False), GetForegroundWindow=Mock(return_value=9),
    ))
    out = io.StringIO()
    assert observe.print_observation(out=out) == 1
    assert "前台" in json.loads(out.getvalue())["error"]
    assert capture.call_count == 1
    local_ocr.run.assert_not_called()


def test_foreground_game_can_use_screen_capture(monkeypatch, local_ocr):
    captured = (Image.new("RGB", (160, 90)), (20, 30, 160, 90), 1)
    capture = Mock(side_effect=[False, captured])
    screenshot = SimpleNamespace(Screenshot=SimpleNamespace(
        take_screenshot=capture, get_window=Mock(return_value=SimpleNamespace(_hWnd=42)),
    ))
    monkeypatch.setitem(sys.modules, "module.automation", ModuleType("module.automation"))
    monkeypatch.setitem(sys.modules, "module.automation.screenshot", screenshot)
    foreground = Mock(side_effect=[42, 42])
    monkeypatch.setitem(sys.modules, "win32gui", SimpleNamespace(
        IsIconic=Mock(return_value=False), GetForegroundWindow=foreground,
    ))
    data = observe.observe()
    assert data["status"] == "ok"
    assert data["source"] == "game"
    assert foreground.call_count == 2
    assert capture.call_args.kwargs == {
        "use_background_screenshot": False, "require_background": False,
    }


def test_ocr_failure_is_json_error(tmp_path, local_ocr):
    image_path = tmp_path / "existing.png"
    Image.new("RGB", (160, 90)).save(image_path)
    local_ocr.run.return_value = "{}"
    local_ocr.run.side_effect = None
    out = io.StringIO()
    assert observe.print_observation(image_path, out=out) == 1
    assert json.loads(out.getvalue())["status"] == "error"
    local_ocr.exit_ocr.assert_called_once()


def test_cli_missing_image_exits_before_task_initialization(tmp_path):
    repo = Path(__file__).resolve().parents[2]
    config_path = repo / "config.yaml"
    before = config_path.read_bytes() if config_path.exists() else None
    result = subprocess.run(
        [sys.executable, str(repo / "main.py"), "--observe-image", str(tmp_path / "missing.png")],
        cwd=repo, env=dict(os.environ), capture_output=True, timeout=30,
    )
    assert result.returncode == 1, result.stderr.decode("utf-8", "replace")
    assert json.loads(result.stdout)["status"] == "error"
    assert b"data:image" not in result.stdout
    assert before == (config_path.read_bytes() if config_path.exists() else None)
