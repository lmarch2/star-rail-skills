"""一次性本地截图/OCR 观察：只输出文字 JSON，不启动任务或发送图片。"""
import json
import os
import sys
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path


def observe(image_path=None, save_path=None):
    from PIL import Image

    # Config 必须在首次导入前标记只读，OCR 自动选择引擎也不能写回配置。
    os.environ["MARCH7TH_CONFIG_READONLY"] = "1"
    position = None
    scale = 1.0
    if image_path:
        source = str(Path(image_path).resolve())
        with Image.open(source) as opened:
            image = opened.convert("RGB")
    else:
        from module.config import cfg
        from module.automation.screenshot import Screenshot

        # 不切换前台窗口，也不把遮挡游戏的桌面窗口误当作游戏画面。
        captured = Screenshot.take_screenshot(
            cfg.game_title_name, use_background_screenshot=True, require_background=True,
        )
        if not captured and not cfg.cloud_game_enable:
            import win32gui

            # 游戏以管理员身份运行时，普通权限进程的 PrintWindow 会被拒绝。
            # 只有游戏保持前台时才读取屏幕，捕获后再次核对，期间不切换窗口。
            window = Screenshot.get_window(cfg.game_title_name)
            if (window and not win32gui.IsIconic(window._hWnd)
                    and win32gui.GetForegroundWindow() == window._hWnd):
                captured = Screenshot.take_screenshot(
                    cfg.game_title_name, use_background_screenshot=False, require_background=False,
                )
                if win32gui.GetForegroundWindow() != window._hWnd:
                    captured = False
        if not captured:
            raise RuntimeError(
                "未能读取游戏画面；请将游戏保持前台后重试，或使用与游戏同权限的终端。"
                "已有截图可用 --observe-image；观察命令不会启动游戏或切换窗口"
            )
        image, position, scale = captured
        source = "game"

    from module.config import cfg
    from module.ocr import ocr
    from utils.runs import read_active_run

    try:
        results = ocr.run(image)
        if isinstance(results, str):
            raise RuntimeError("本地 OCR 识别失败，请查看标准错误输出")
        texts = [
            {"text": item["txt"], "score": float(item["score"]),
             "box": [[float(x), float(y)] for x, y in item["box"]]}
            for item in (results or [])
        ]
        screenshot_path = None
        if save_path:
            screenshot_path = str(Path(save_path).resolve())
            image.save(screenshot_path)
        active_run = read_active_run()
        return {
            "schema": 1,
            "status": "ok",
            "observed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "source": source,
            "image_size": list(image.size),
            "coordinate_space": "image_pixels",
            "screen_position": list(position) if position is not None else None,
            "scale_factor": float(scale),
            "text": "\n".join(item["text"] for item in texts),
            "texts": texts,
            "local_state": {
                "cloud_game_enable": bool(cfg.cloud_game_enable),
                "active_run": ({key: active_run.get(key) for key in ("run_id", "task", "workflow")}
                               if active_run else None),
            },
            "screenshot": screenshot_path,
        }
    finally:
        ocr.exit_ocr()
        image.close()


def print_observation(image_path=None, save_path=None, out=None):
    """初始化提示和 OCR 日志走 stderr，stdout 始终只有一份可解析 JSON。"""
    out = out or sys.stdout
    try:
        with redirect_stdout(sys.stderr):
            result = observe(image_path, save_path)
        code = 0
    except Exception as exc:
        result = {"schema": 1, "status": "error", "error": str(exc)}
        code = 1
    out.write(json.dumps(result, ensure_ascii=True) + "\n")
    return code
