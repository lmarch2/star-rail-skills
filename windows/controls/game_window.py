"""Only operate on a foreground StarRail.exe covering the primary screen."""
import ctypes as c
from ctypes import wintypes as t
from pathlib import Path
import psutil

u, g = c.windll.user32, c.windll.gdi32
u.SetProcessDPIAware()
u.OpenInputDesktop.restype = t.HANDLE
u.SwitchDesktop.argtypes = u.CloseDesktop.argtypes = [t.HANDLE]
h = u.GetForegroundWindow()
pid = t.DWORD()
u.GetWindowThreadProcessId(h, c.byref(pid))
if not pid.value or psutil.Process(pid.value).name().lower() != "starrail.exe":
    raise SystemExit("Focus StarRail.exe first")

p = t.POINT()
w, y = u.GetSystemMetrics(0), u.GetSystemMetrics(1)

def check():
    desktop = u.OpenInputDesktop(0, False, 256)
    if not desktop:
        raise SystemExit("Desktop unavailable")
    try:
        if not u.SwitchDesktop(desktop) or u.GetForegroundWindow() != h:
            raise SystemExit("Desktop locked or focus changed")
    finally:
        u.CloseDesktop(desktop)
    rect = t.RECT()
    origin = t.POINT()
    if not u.GetClientRect(h, c.byref(rect)) or not u.ClientToScreen(h, c.byref(origin)):
        raise SystemExit("Window unavailable")
    if (origin.x, origin.y, rect.right, rect.bottom) != (0, 0, w, y) or w*9 != y*16:
        raise SystemExit("Use a full-screen 16:9 primary display")

check()
output = Path(__file__).resolve().parent / "outputs"
output.mkdir(exist_ok=True)
