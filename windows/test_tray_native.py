"""Run on the logged-in Windows desktop. Use a new, disposable workspace key per test."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
from ctypes import wintypes as W
import os
from pathlib import Path
from queue import Queue
import sys
from threading import Barrier
import unittest
from unittest.mock import patch
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from argos_research_lab.tray import native as n


@unittest.skipUnless(os.name == "nt", "Needs a Windows shell")
class NativeTray(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        user = C.WinDLL("user32", use_last_error=True)
        shell = C.WinDLL("shell32", use_last_error=True)
        cls.post = n._bind(user, "PostMessageW", W.BOOL, W.HWND, W.UINT, W.WPARAM, W.LPARAM)
        cls.find = n._bind(user, "FindWindowW", W.HWND, W.LPCWSTR, W.LPCWSTR)
        cls.notify = n._bind(shell, "Shell_NotifyIconW", W.BOOL, W.DWORD, C.POINTER(n._IconData))
        cls.taskbar = n._bind(user, "RegisterWindowMessageW", W.UINT, W.LPCWSTR)("TaskbarCreated")
        cls.count = n._bind(user, "GetGuiResources", W.DWORD, W.HANDLE, W.DWORD)

    def setUp(self):
        self.key = uuid4().hex
        self.events = Queue()
        self.icon = self.tray()

    def tray(self):
        tray = n.Tray(self.key, self.events.put)
        self.addCleanup(tray.close)
        return tray

    def message(self, msg, wp, lp=0):
        self.assertTrue(self.post(self.icon.hwnd, msg, wp, lp))

    def test_click_control_states_restart_and_release(self):
        self.assertTrue(self.icon.start())
        hwnd = self.icon.hwnd
        self.assertEqual(self.find(self.icon.class_name, None), hwnd)
        entry = n._IconData(cbSize=C.sizeof(n._IconData), hWnd=hwnd, uID=1)
        self.assertTrue(self.notify(n._MODIFY, C.byref(entry)))
        self.message(n._WM_ICON, 1, 0x202)
        self.message(n._WM_ICON, 1, 0x203)
        self.assertEqual(self.events.get(timeout=3), "open")
        self.icon.update("훈련 중 💻" * 100, "pause", True)
        self.message(n._WM_COMMAND, n.CMD_RESUME)  # Hidden operation must be ignored.
        self.message(n._WM_COMMAND, n.CMD_PAUSE)
        self.assertEqual(self.events.get(timeout=3), "pause")
        self.icon.update("중지", "resume", False)
        self.message(n._WM_COMMAND, n.CMD_RESUME)
        self.assertEqual(self.events.get(timeout=3), "resume")
        # Simulate an Explorer restart without touching Explorer or other windows.
        self.assertTrue(self.notify(n._DELETE, C.byref(entry)))
        self.message(self.taskbar, 0)
        self.message(n._WM_COMMAND, n.CMD_EXIT)
        self.assertEqual(self.events.get(timeout=3), "exit")
        self.assertTrue(self.notify(n._MODIFY, C.byref(entry)))
        self.icon.close()
        self.icon.close()
        self.assertFalse(self.icon.hwnd)
        self.assertFalse(self.icon._thread.is_alive())
        self.assertFalse(self.find(self.icon.class_name, None))
        self.assertFalse(self.notify(n._MODIFY, C.byref(entry)))
        self.assertTrue(self.events.empty())

    def test_racing_starts_only_one_icon_and_reopens_first(self):
        arrivals = Barrier(2)
        def start(tray):
            arrivals.wait(timeout=4)
            return tray.start()

        pair = [self.icon, self.tray()]
        with ThreadPoolExecutor(2) as pool:
            started = list(pool.map(start, pair))
        self.assertEqual(sorted(started), [False, True])
        self.assertEqual(self.events.get(timeout=3), "open")
        owner = pair[started.index(True)]
        pair[started.index(False)].close()
        self.assertEqual(self.find(owner.class_name, None), owner.hwnd)
        owner.close()
        self.assertTrue(self.tray().start())

    def test_repeated_start_close_no_user_handle_leak(self):
        self.assertTrue(self.icon.start())
        self.icon.close()
        # GetCurrentProcess() pseudo-handle, GR_USEROBJECTS (icons, menus, windows).
        before = self.count(-1, 1)
        for _ in range(4):
            tray = self.tray()
            self.assertTrue(tray.start())
            tray.close()
            self.assertFalse(tray.hwnd)
            self.assertFalse(tray._thread.is_alive())
        self.assertEqual(self.count(-1, 1), before)

    def test_real_menu_contents_without_showing_a_popup(self):
        user = C.WinDLL("user32")
        count = n._bind(user, "GetMenuItemCount", C.c_int, W.HMENU)
        label = n._bind(user, "GetMenuStringW", C.c_int, W.HMENU, W.UINT, W.LPWSTR, C.c_int, W.UINT)
        menus = Queue()
        original = n._bind

        def capture(menu, *_):
            text = []
            for pos in range(count(menu)):
                buffer = C.create_unicode_buffer(256)
                label(menu, pos, buffer, len(buffer), 0x400)  # MF_BYPOSITION
                text.append(buffer.value)
            menus.put(text)

        def bind(dll, name, *types):
            if name == "TrackPopupMenu":
                return capture
            if name == "SetForegroundWindow":
                return lambda _: True
            return original(dll, name, *types)

        with patch.object(n, "_bind", bind):
            self.assertTrue(self.icon.start())
        self.icon.update("3 / 10 · GPU 28%", "pause", True)
        self.message(n._WM_ICON, 1, 0x205)
        running = menus.get(timeout=3)
        self.assertIn("3 / 10 · GPU 28%", running[0])
        self.assertIn("연구실 열기", running)
        self.assertIn("학습 일시정지", running)
        self.assertEqual(running[-1], "작업 완료 후 종료")
        self.icon.update("대기", "resume", False)
        self.message(n._WM_ICON, 1, 0x205)
        paused = menus.get(timeout=3)
        self.assertIn("학습 재개", paused)
        self.assertNotIn("학습 일시정지", paused)
        self.assertEqual(paused[-1], "ARGOS Lab 종료")

    def test_icon_registration_failure_frees_window_and_mutex(self):
        original = n._bind
        def bind(dll, name, *types):
            if name == "Shell_NotifyIconW":
                return lambda *_: False
            return original(dll, name, *types)

        with patch.object(n, "_bind", bind), self.assertRaises(OSError):
            self.icon.start()
        self.assertFalse(self.find(self.icon.class_name, None))
        self.assertTrue(self.tray().start())


if __name__ == "__main__":
    unittest.main(verbosity=2)
