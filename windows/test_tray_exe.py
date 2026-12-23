"""Exercise LAB_INSTALL/ArgosLab.exe on an interactive Windows desktop, without a browser."""
import ctypes as C
from ctypes import wintypes as W
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from argos_research_lab.tray import workspace_key
from argos_research_lab.tray.native import CMD_EXIT, _WM_COMMAND, _bind


@unittest.skipUnless(os.name == "nt", "Requires a Windows installation")
class InstalledTray(unittest.TestCase):
    def test_tray_only_start_and_clean_exit(self):
        user = C.WinDLL("user32", use_last_error=True)
        kernel = C.WinDLL("kernel32", use_last_error=True)
        find = _bind(user, "FindWindowW", W.HWND, W.LPCWSTR, W.LPCWSTR)
        if not find("Shell_TrayWnd", None):
            self.skipTest("Requires an interactive notification area")
        visible = _bind(user, "IsWindowVisible", W.BOOL, W.HWND)
        owner = _bind(user, "GetWindowThreadProcessId", W.DWORD, W.HWND, C.POINTER(W.DWORD))
        post = _bind(user, "PostMessageW", W.BOOL, W.HWND, W.UINT, W.WPARAM, W.LPARAM)
        create_job = _bind(kernel, "CreateJobObjectW", W.HANDLE, W.LPVOID, W.LPCWSTR)
        assign = _bind(kernel, "AssignProcessToJobObject", W.BOOL, W.HANDLE, W.HANDLE)
        member = _bind(kernel, "IsProcessInJob", W.BOOL, W.HANDLE, W.HANDLE, C.POINTER(W.BOOL))
        terminate = _bind(kernel, "TerminateJobObject", W.BOOL, W.HANDLE, W.UINT)
        process = _bind(kernel, "OpenProcess", W.HANDLE, W.DWORD, W.BOOL, W.DWORD)
        close = _bind(kernel, "CloseHandle", W.BOOL, W.HANDLE)
        exe = Path(os.environ["LAB_INSTALL"]).resolve() / "ArgosLab.exe"
        self.assertTrue(exe.is_file(), exe)
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp).resolve() / "임시 연구실"
            key = workspace_key(workspace)
            name = "ARGOS.Lab.Tray." + key
            self.assertFalse(find(name, None))
            # The launcher waits for a Python child. Bound timeout cleanup to this test's
            # job and require that the window belongs to it before posting any command.
            job = create_job(None, None)
            self.assertTrue(job)
            proc = None
            try:
                proc = subprocess.Popen([exe, "--workspace", workspace, "--tray"], cwd=tmp,
                                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                        creationflags=subprocess.CREATE_NO_WINDOW)
                self.assertTrue(assign(job, proc._handle), C.get_last_error())
                deadline = time.monotonic() + 15
                hwnd = None
                while time.monotonic() < deadline and proc.poll() is None:
                    hwnd = find(name, "ARGOS Lab")
                    if hwnd:
                        break
                    time.sleep(.05)
                self.assertTrue(hwnd, f"No tray window found, launcher status {proc.poll()}")
                self.assertFalse(visible(hwnd))
                self.assertTrue((workspace / "registry.sqlite3").is_file())
                pid, inside = W.DWORD(), W.BOOL()
                self.assertTrue(owner(hwnd, C.byref(pid)))
                child = process(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
                self.assertTrue(child)
                try:
                    self.assertTrue(member(child, job, C.byref(inside)))
                    self.assertTrue(inside.value)
                    self.assertTrue(post(hwnd, _WM_COMMAND, CMD_EXIT, 0))
                    self.assertEqual(proc.wait(timeout=12), 0)
                finally:
                    close(child)
                self.assertFalse(find(name, None))
            finally:
                if proc is not None and proc.poll() is None:
                    terminate(job, 1)
                    proc.kill()
                    proc.wait(timeout=5)
                close(job)


if __name__ == "__main__":
    unittest.main(verbosity=2)
