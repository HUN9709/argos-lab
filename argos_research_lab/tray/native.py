"""Win32 notification icon for one Lab workspace. The callback only queues actions."""
import ctypes as C
from ctypes import wintypes as W
import os
import re
import struct
import threading
import time


CMD_OPEN, CMD_PAUSE, CMD_RESUME, CMD_EXIT = 1001, 1002, 1003, 1004
_ACTIONS = {CMD_OPEN: "open", CMD_PAUSE: "pause", CMD_RESUME: "resume", CMD_EXIT: "exit"}
_WM_ICON, _WM_STATUS = 0x8001, 0x8002
_WM_CLOSE, _WM_DESTROY, _WM_COMMAND, _WM_CANCELMODE = 0x10, 2, 0x111, 0x1F
_ADD, _MODIFY, _DELETE = 0, 1, 2
_TITLE = "ARGOS Lab"


class _IconData(C.Structure):
    _fields_ = [
        ("cbSize", W.DWORD), ("hWnd", W.HWND), ("uID", W.UINT),
        ("uFlags", W.UINT), ("uCallbackMessage", W.UINT), ("hIcon", W.HICON),
        ("szTip", W.WCHAR * 128), ("dwState", W.DWORD), ("dwStateMask", W.DWORD),
        ("szInfo", W.WCHAR * 256), ("uTimeout", W.UINT), ("szInfoTitle", W.WCHAR * 64),
        ("dwInfoFlags", W.DWORD), ("guidItem", C.c_ubyte * 16), ("hBalloonIcon", W.HICON),
    ]


def _pixels():
    """A mint lambda and gold point on navy, as an RT_ICON DIB with transparency."""
    data = bytearray(struct.pack("<IiiHHIIiiII", 40, 32, 64, 1, 32, 0, 0, 0, 0, 0, 0))
    mask = bytearray()
    for y in reversed(range(32)):
        row = 0
        for x in range(32):
            dx, dy = max(0, abs(x - 15.5) - 8), max(0, abs(y - 15.5) - 8)
            if dx * dx + dy * dy > 56.25:
                color = (0, 0, 0, 0)
                row |= 1 << (31 - x)
            elif (x - 15.5) ** 2 + (y - 22) ** 2 <= 7:
                color = (53, 189, 255, 255)
            elif 5 <= y < 26 and abs(abs(x - 15.5) - (y - 5) * 0.45) < 2.9:
                color = (196, 236, 73, 255)
            else:
                color = (54, 35, 14, 255)
            data.extend(color)
        mask.extend(row.to_bytes(4, "big"))
    return bytes(data + mask)


def _bind(dll, name, result, *args):
    fn = getattr(dll, name)
    fn.restype, fn.argtypes = result, args
    return fn


def _tooltip(text):
    # szTip is measured in UTF-16 units including the trailing NUL.
    line = " ".join(text.replace("\0", "").split())
    return (_TITLE + " · " + line).encode("utf-16-le", "replace")[:254].decode("utf-16-le", "ignore")


class Tray:
    def __init__(self, key, on_action):
        if not re.fullmatch("[a-fA-F0-9]{1,128}", key):
            raise ValueError("작업 공간 식별자를 확인하세요.")
        self.class_name = "ARGOS.Lab.Tray." + key.lower()
        self._on_action = on_action
        self._state = (_tooltip("준비 중"), None, False)
        self._ready = threading.Event()
        self._closing = threading.Event()
        self._error = None
        self._owner = False
        self.hwnd = 0
        self._thread = threading.Thread(target=self._run, name="ARGOS Lab tray", daemon=True)

    def start(self):
        """False means another instance received an Open request for this workspace."""
        if os.name != "nt":
            raise OSError("Windows에서만 알림 영역을 사용할 수 있습니다.")
        self._thread.start()
        if not self._ready.wait(6):
            self.close()
            raise OSError("Windows 알림 영역 시작 시간이 초과됐습니다.")
        if self._error:
            raise OSError("Windows 알림 영역을 시작하지 못했습니다.") from self._error
        return self._owner

    def update(self, text, control, busy):
        if control not in (None, "pause", "resume"):
            raise ValueError("지원하지 않는 학습 제어입니다.")
        state = (_tooltip(text), control, bool(busy))
        if state != self._state:
            self._state = state
            hwnd = self.hwnd
            if hwnd and not self._closing.is_set():
                self._post(hwnd, _WM_STATUS, 0, 0)

    def close(self):
        self._closing.set()
        hwnd = self.hwnd
        if hwnd:
            self._post(hwnd, _WM_CANCELMODE, 0, 0)
            self._post(hwnd, _WM_CLOSE, 0, 0)
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(3)

    def _run(self):
        try:
            self._claim()
        except Exception as exc:
            self._error = exc
        finally:
            if self._owner and not self._closing.is_set():
                self._on_action("exit")
            self._ready.set()

    def _claim(self):
        """Own the mutex until the icon, window and registered class are gone."""
        kernel = C.WinDLL("kernel32", use_last_error=True)
        user = C.WinDLL("user32", use_last_error=True)
        mutex = _bind(kernel, "CreateMutexW", W.HANDLE, W.LPVOID, W.BOOL, W.LPCWSTR)
        wait = _bind(kernel, "WaitForSingleObject", W.DWORD, W.HANDLE, W.DWORD)
        release = _bind(kernel, "ReleaseMutex", W.BOOL, W.HANDLE)
        close = _bind(kernel, "CloseHandle", W.BOOL, W.HANDLE)
        find = _bind(user, "FindWindowW", W.HWND, W.LPCWSTR, W.LPCWSTR)
        self._post = _bind(user, "PostMessageW", W.BOOL, W.HWND, W.UINT, W.WPARAM, W.LPARAM)
        handle = mutex(None, False, "Local\\" + self.class_name)
        if not handle:
            raise C.WinError(C.get_last_error())
        try:
            deadline = time.monotonic() + 4
            while not self._closing.is_set():
                result = wait(handle, 40)
                if result in (0, 0x80):  # WAIT_OBJECT_0 or WAIT_ABANDONED
                    try:
                        self._pump(kernel, user)
                    finally:
                        release(handle)
                    return
                if result != 0x102:  # WAIT_TIMEOUT
                    raise C.WinError(C.get_last_error())
                existing = find(self.class_name, _TITLE)
                if existing and self._post(existing, _WM_COMMAND, CMD_OPEN, 0):
                    return
                if time.monotonic() >= deadline:
                    raise OSError("기존 연구실에 연결할 수 없습니다.")
        finally:
            close(handle)

    def _pump(self, kernel, user):
        shell = C.WinDLL("shell32", use_last_error=True)
        args = (W.HWND, W.UINT, W.WPARAM, W.LPARAM)
        wnd_proc = C.WINFUNCTYPE(C.c_ssize_t, *args)

        class WindowClass(C.Structure):
            _fields_ = [
                ("style", W.UINT), ("proc", wnd_proc), ("clsExtra", C.c_int),
                ("wndExtra", C.c_int), ("instance", W.HINSTANCE), ("icon", W.HICON),
                ("cursor", W.HANDLE), ("brush", W.HBRUSH), ("menu", W.LPCWSTR),
                ("name", W.LPCWSTR),
            ]

        instance = _bind(kernel, "GetModuleHandleW", W.HINSTANCE, W.LPCWSTR)(None)
        register = _bind(user, "RegisterClassW", W.ATOM, C.POINTER(WindowClass))
        unregister = _bind(user, "UnregisterClassW", W.BOOL, W.LPCWSTR, W.HINSTANCE)
        create = _bind(user, "CreateWindowExW", W.HWND, W.DWORD, W.LPCWSTR, W.LPCWSTR,
                       W.DWORD, C.c_int, C.c_int, C.c_int, C.c_int, W.HWND, W.HMENU,
                       W.HINSTANCE, W.LPVOID)
        title = _bind(user, "SetWindowTextW", W.BOOL, W.HWND, W.LPCWSTR)
        destroy = _bind(user, "DestroyWindow", W.BOOL, W.HWND)
        default = _bind(user, "DefWindowProcW", C.c_ssize_t, *args)
        quit_loop = _bind(user, "PostQuitMessage", None, C.c_int)
        read = _bind(user, "GetMessageW", C.c_int, C.POINTER(W.MSG), W.HWND, W.UINT, W.UINT)
        dispatch = _bind(user, "DispatchMessageW", C.c_ssize_t, C.POINTER(W.MSG))
        new_icon = _bind(user, "CreateIconFromResourceEx", W.HICON, W.LPVOID, W.DWORD, W.BOOL,
                         W.DWORD, C.c_int, C.c_int, W.UINT)
        free_icon = _bind(user, "DestroyIcon", W.BOOL, W.HICON)
        notify = _bind(shell, "Shell_NotifyIconW", W.BOOL, W.DWORD, C.POINTER(_IconData))
        taskbar_created = _bind(user, "RegisterWindowMessageW", W.UINT, W.LPCWSTR)("TaskbarCreated")
        menu_create = _bind(user, "CreatePopupMenu", W.HMENU)
        append = _bind(user, "AppendMenuW", W.BOOL, W.HMENU, W.UINT, C.c_size_t, W.LPCWSTR)
        track = _bind(user, "TrackPopupMenu", W.BOOL, W.HMENU, W.UINT, C.c_int,
                      C.c_int, C.c_int, W.HWND, W.LPVOID)
        free_menu = _bind(user, "DestroyMenu", W.BOOL, W.HMENU)
        cursor = _bind(user, "GetCursorPos", W.BOOL, C.POINTER(W.POINT))
        foreground = _bind(user, "SetForegroundWindow", W.BOOL, W.HWND)

        def popup(hwnd):
            point = W.POINT()
            if not cursor(C.byref(point)):
                return
            menu = menu_create()
            if not menu:
                return
            try:
                text, control, busy = self._state
                append(menu, 1, 0, text.replace("&", "&&"))  # MF_GRAYED
                append(menu, 0x800, 0, None)
                append(menu, 0, CMD_OPEN, "연구실 열기")
                if control == "pause":
                    append(menu, 0, CMD_PAUSE, "학습 일시정지")
                elif control == "resume":
                    append(menu, 0, CMD_RESUME, "학습 재개")
                append(menu, 0x800, 0, None)
                append(menu, 0, CMD_EXIT, "작업 완료 후 종료" if busy else "ARGOS Lab 종료")
                foreground(hwnd)
                track(menu, 2, point.x, point.y, 0, hwnd, None)  # TPM_RIGHTBUTTON
                self._post(hwnd, 0, 0, 0)
            finally:
                free_menu(menu)

        icon = _IconData(cbSize=C.sizeof(_IconData), uID=1, uFlags=7, uCallbackMessage=_WM_ICON)
        last_click = 0.0

        def update(operation):
            icon.szTip = self._state[0]
            return notify(operation, C.byref(icon))

        @wnd_proc
        def handle(hwnd, msg, wp, lp):
            nonlocal last_click
            if msg == _WM_COMMAND:
                action = _ACTIONS.get(wp & 0xffff)
                if action and action in ("open", "exit", self._state[1]) and not self._closing.is_set():
                    self._on_action(action)
            elif msg == _WM_ICON:
                event = lp & 0xffff
                if event in (0x205, 0x7b):
                    popup(hwnd)
                elif event in (0x202, 0x203, 0x400, 0x401):
                    now = time.monotonic()
                    if now - last_click > 0.5:
                        self._post(hwnd, _WM_COMMAND, CMD_OPEN, 0)
                    last_click = now
            elif msg == taskbar_created and icon.hWnd:
                update(_ADD)
            elif msg == _WM_STATUS:
                if not update(_MODIFY):
                    update(_ADD)
            elif msg == _WM_CLOSE:
                destroy(hwnd)
            elif msg == _WM_DESTROY:
                self.hwnd = 0
                update(_DELETE)
                quit_loop(0)
            else:
                return default(hwnd, msg, wp, lp)
            return 0

        klass = WindowClass(proc=handle, instance=instance, name=self.class_name)
        if not instance or not taskbar_created or not register(C.byref(klass)):
            raise C.WinError(C.get_last_error())
        try:
            pixels = _pixels()
            icon.hIcon = new_icon(pixels, len(pixels), True, 0x30000, 32, 32, 0)
            if not icon.hIcon:
                raise C.WinError(C.get_last_error())
            # Top-level but invisible, so Explorer's TaskbarCreated broadcast arrives here.
            hwnd = create(0, self.class_name, "", 0, 0, 0, 0, 0, None, None, instance, None)
            if not hwnd:
                raise C.WinError(C.get_last_error())
            self.hwnd = icon.hWnd = hwnd
            if not update(_ADD) or not title(hwnd, _TITLE):
                raise OSError("Windows가 연구실 아이콘을 등록하지 못했습니다.")
            self._owner = True
            self._ready.set()
            message = W.MSG()
            while not self._closing.is_set():
                result = read(C.byref(message), None, 0, 0)
                if result == -1:
                    raise C.WinError(C.get_last_error())
                if not result:
                    break
                dispatch(C.byref(message))
        finally:
            if self.hwnd:
                destroy(self.hwnd)
            if icon.hIcon:
                free_icon(icon.hIcon)
            unregister(self.class_name, instance)
