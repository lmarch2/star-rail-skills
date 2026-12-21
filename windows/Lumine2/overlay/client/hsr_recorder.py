"""Record foreground HSR demonstrations with WGC and Windows Raw Input."""
import argparse
from collections import Counter, deque
import ctypes as ct
from datetime import datetime
import json
from pathlib import Path
import queue
import struct
import threading
import time

import cv2
from lumine2_client.hsr_visual_prompt import classify

ROOT = Path(__file__).resolve().parent / "recordings"
TAGS = ("main_story", "divergent_universe", "overworld_chest", "currency_war", "chess", "other")
SCANS = {1:"Esc", 14:"Backspace", 15:"Tab", 28:"Enter", 29:"Ctrl", 42:"Shift",
         54:"Shift", 56:"Alt", 57:"Space", 58:"Caps", 26:"[",27:"]",39:";",40:"'",
         41:"`",43:"\\",51:",",52:".",53:"/",12:"-",13:"="}
for first, names in [(2,"One Two Three Four Five Six Seven Eight Nine Zero".split()),
                     (16,"QWERTYUIOP"),(30,"ASDFGHJKL"),(44,"ZXCVBNM"),
                     (59,[f"F{i}" for i in range(1,11)]),(87,["F11","F12"])]:
    SCANS.update(enumerate(names, first))
EXTENDED = {72:"Up",80:"Down",75:"Left",77:"Right",71:"Home",79:"End",73:"PageUp",
            81:"PageDown",82:"Insert",83:"Delete",29:"RCtrl",56:"RAlt",28:"Enter"}


def calibration(raw, target, note):
    if not raw or target <= 0:
        raise ValueError("Rotate one complete turn and use a positive target.")
    return dict(raw_360_dx=raw, dx_scale_k=target/abs(raw), dpi_note=note,
                calibrated_at=datetime.now().astimezone().isoformat())


def scale(root):
    path = root/"calibration.json"
    return json.loads(path.read_text())["dx_scale_k"] if path.exists() else 1.


def aggregate(events, held, start, k):
    slices = []
    dx = dy = wheel = 0
    index = 0
    highlight = False
    for slot in range(6):
        keys = set(held)
        while index < len(events) and events[index][0] < start+(slot+1)/30:
            _, name, value = events[index]
            index += 1
            if name == "motion":
                dx += value[0]
                dy += value[1]
                wheel += value[2]
            elif name == "F8":
                highlight |= value
            elif value:
                held.add(name)
                keys.add(name)
            else:
                held.discard(name)
        slices.append(sorted(keys))
    return dict(raw_dx=dx, raw_dy=dy, dx=round(dx*k), dy=round(dy*k),
                raw_wheel=wheel, wheel=round(wheel/120), slices=slices, highlight=highlight)


def input_thread(hwnd, output, ready):
    import win32gui as gui
    user = ct.windll.user32
    header = struct.calcsize("II PP")

    class Device(ct.Structure):
        _fields_ = [("page",ct.c_ushort),("usage",ct.c_ushort),("flags",ct.c_uint32),("target",ct.c_void_p)]

    def receive(window, msg, wparam, handle):
        try:
            if gui.GetForegroundWindow() == hwnd:
                stamp = time.perf_counter()
                size = ct.c_uint()
                args = ct.c_void_p(handle), 0x10000003
                user.GetRawInputData(*args, None, ct.byref(size), header)
                buf = ct.create_string_buffer(size.value)
                if user.GetRawInputData(*args, buf, ct.byref(size), header) != size.value:
                    raise ct.WinError()
                kind, = struct.unpack_from("I",buf)
                if kind == 1:
                    scan, flags = struct.unpack_from("HH", buf, header)
                    key = (EXTENDED if flags & 2 else SCANS).get(scan)
                    if key:
                        output.put((stamp,key,not bool(flags & 1)))
                elif kind == 0:
                    flags, buttons, wheel, dx, dy = struct.unpack_from("<H2xHh4xii",buf,header)
                    output.put((stamp,"motion",(0 if flags&1 else dx,0 if flags&1 else dy,
                                                wheel if buttons&0x400 else 0)))
                    for bit,key in enumerate(("LB","RB","MB")):
                        for offset in (0,1):
                            if buttons & (1 << (2*bit+offset)):
                                output.put((stamp,key,not offset))
        except Exception as exc:
            output.put((time.perf_counter(),"error",exc))
        return gui.DefWindowProc(window,msg,wparam,handle)

    try:
        wc = gui.WNDCLASS()
        wc.lpszClassName = "LumineRecorderInput"
        wc.lpfnWndProc = {0xff:receive, 2:lambda *args:gui.PostQuitMessage(0) or 0}
        atom = gui.RegisterClass(wc)
        window = gui.CreateWindow(atom,"",0,0,0,0,0,-3,0,0,None)
        devices = (Device*2)(Device(1,2,256,window), Device(1,6,256,window))
        if not user.RegisterRawInputDevices(devices,2,ct.sizeof(Device)):
            raise ct.WinError()
        ready.put(window)
        gui.PumpMessages()
    except Exception as exc:
        ready.put(exc)


def game_window():
    import psutil
    import win32gui
    import win32process
    matches = []
    def check(hwnd, _):
        if win32gui.IsWindowVisible(hwnd) and win32gui.GetWindowText(hwnd):
            try:
                pid = win32process.GetWindowThreadProcessId(hwnd)[1]
                if psutil.Process(pid).name().lower() == "starrail.exe":
                    matches.append(hwnd)
            except (psutil.NoSuchProcess,psutil.AccessDenied):
                pass
    win32gui.EnumWindows(check,None)
    if len(matches)!=1:
        raise RuntimeError("Open one Star Rail window before recording.")
    return matches[0]


def run(args):
    import win32gui
    from windows_capture import WindowsCapture
    hwnd = game_window()
    events, ready = queue.Queue(), queue.Queue()
    thread = threading.Thread(target=input_thread,args=(hwnd,events,ready),daemon=True)
    thread.start()
    window = ready.get()
    if isinstance(window, Exception):
        raise window
    ROOT.mkdir(exist_ok=True)
    capture = log = session = None
    images = deque(maxlen=8)
    image_lock = threading.Lock()
    closed = threading.Event()
    counts = Counter()
    frames = segment = idle = raw = 0
    active = False
    pressed = set()
    physical = set()
    held = set()
    batch = []
    start = image = None
    try:
        if not args.calibrate:
            k = scale(ROOT)
            base = ROOT / datetime.now().strftime(f"session_%Y%m%d_%H%M%S_{args.tag}")
            session = base
            suffix = 0
            while True:
                try:
                    session.mkdir()
                    break
                except FileExistsError:
                    suffix += 1
                    session = base.with_name(f"{base.name}_{suffix}")
            (session/"frames").mkdir()
            log = (session/"raw_windows.jsonl").open("w",encoding="utf8")
            backend = WindowsCapture(cursor_capture=True,window_hwnd=hwnd,minimum_update_interval=200)
            @backend.event
            def on_frame_arrived(frame, capture_control):
                stamp = time.perf_counter()
                resized = cv2.resize(frame.convert_to_bgr().frame_buffer,(1280,720))
                with image_lock:
                    images.append((stamp,resized))
            @backend.event
            def on_closed():
                closed.set()
            capture = backend.start_free_threaded()
        def observation(boundary):
            with image_lock:
                return next((item for item in reversed(images) if item[0] <= boundary), None)

        print("F9 start/pause (calibration: rotate 360 degrees between presses), F8 highlight, F10 finish", flush=True)
        while not closed.is_set():
            if win32gui.GetForegroundWindow()!=hwnd:
                if active:
                    print("Paused on focus loss",flush=True)
                active = False
                physical.clear()
                pressed.clear()
                held.clear()
                batch.clear()
                start = None
            try:
                stamp,key,value = events.get(timeout=.005)
            except queue.Empty:
                stamp,key,value = time.perf_counter(),None,None
            if key == "error":
                raise value
            if key not in (None, "motion", "F8", "F9", "F10"):
                if value:
                    physical.add(key)
                else:
                    physical.discard(key)
            if key in ("F9","F10"):
                if not value:
                    pressed.discard(key)
                elif key not in pressed:
                    pressed.add(key)
                    if key=="F10":
                        break
                    if args.calibrate and active:
                        result = calibration(raw,args.target_360_dx,args.dpi_note)
                        (ROOT/"calibration.json").write_text(json.dumps(result,indent=2))
                        print(result)
                        break
                    active = not active
                    print("Recording" if active else "Paused",flush=True)
                    if args.beep:
                        import winsound
                        winsound.MessageBeep()
                    segment += 1
                    raw = idle = 0
                    start = None
                    held.clear()
                    held.update(physical)
                    batch.clear()
                continue
            if not active:
                continue
            if args.calibrate:
                if key=="motion":
                    raw += value[0]
                continue
            if start is None:
                image = observation(stamp)
                if image is None:
                    continue
                start = stamp
            if stamp >= start+.2:
                row = aggregate(batch,held,start,k)
                batch.clear()
                zero = not(any(row["slices"]) or row["raw_dx"] or row["raw_dy"] or row["raw_wheel"])
                idle = idle+1 if zero else 0
                frame = image[1]
                scene = "LOADING" if frame[::16,::16].mean()<6 else classify(frame)
                filename = f"frames/{frames:07}.jpg"
                if not cv2.imwrite(str(session/filename),frame,[cv2.IMWRITE_JPEG_QUALITY,70]):
                    raise OSError(filename)
                row.update(frame=filename,t_ms=start*1000,capture_ms=image[0]*1000,
                           scene=scene,is_idle=idle>10,segment=segment)
                log.write(json.dumps(row)+"\n")
                counts["idle" if row["is_idle"] else scene] += 1
                frames += 1
                start += .2
                if stamp >= start+.2:
                    segment += 1
                    start = stamp
                    idle = 0
                image = observation(start)
                if image is None:
                    start = None
            if key:
                batch.append((stamp,key,value))
    finally:
        if capture:
            capture.stop()
        win32gui.PostMessage(window,0x10,0,0)
        thread.join(2)
        if log:
            log.close()
            meta = dict(tag=args.tag, duration_s=frames/5, frames=frames,counts=dict(counts),dx_scale_k=k)
            (session/"session_meta.json").write_text(json.dumps(meta,indent=2))
            print(session,meta)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag",choices=TAGS,default="other")
    p.add_argument("--calibrate",action="store_true")
    p.add_argument("--target-360-dx",type=int,default=3600)
    p.add_argument("--beep",action="store_true")
    p.add_argument("--dpi-note",default="")
    run(p.parse_args())
