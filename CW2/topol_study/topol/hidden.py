"""Start TOPOL without any visible window.

TopolUI opens NEW console windows for its scripts (TOPOLPlot.bat ...) whatever flags it gets, and
clicking in one (QuickEdit "Select") freezes the job. Each job is therefore started on a separate,
never-displayed Windows desktop; all its child processes inherit it.
"""
import ctypes
import ctypes.wintypes as wintypes
import msvcrt
import os
import subprocess
import threading
from pathlib import Path

from .. import config as C

CREATE_NO_WINDOW = 0x08000000
HIDDEN_DESKTOP = "TopolStudyHidden"
_spawn_lock = threading.Lock()
_desktop_handle = None


def kill_tree(pid: int) -> None:
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True,
                   creationflags=CREATE_NO_WINDOW)


class _STARTUPINFOW(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("lpReserved", wintypes.LPWSTR),
                ("lpDesktop", wintypes.LPWSTR), ("lpTitle", wintypes.LPWSTR),
                ("dwX", wintypes.DWORD), ("dwY", wintypes.DWORD), ("dwXSize", wintypes.DWORD),
                ("dwYSize", wintypes.DWORD), ("dwXCountChars", wintypes.DWORD),
                ("dwYCountChars", wintypes.DWORD), ("dwFillAttribute", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("wShowWindow", wintypes.WORD),
                ("cbReserved2", wintypes.WORD), ("lpReserved2", ctypes.POINTER(ctypes.c_ubyte)),
                ("hStdInput", wintypes.HANDLE), ("hStdOutput", wintypes.HANDLE),
                ("hStdError", wintypes.HANDLE)]


class _PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [("hProcess", wintypes.HANDLE), ("hThread", wintypes.HANDLE),
                ("dwProcessId", wintypes.DWORD), ("dwThreadId", wintypes.DWORD)]


class HiddenProcess:
    """Minimal Popen look-alike (pid, wait(timeout), poll, returncode)."""
    def __init__(self, handle, pid, args):
        self._h, self.pid, self.args, self.returncode = handle, pid, args, None

    def poll(self):
        return self.wait(0) if self.returncode is None else self.returncode

    def wait(self, timeout=None):
        if self.returncode is not None:
            return self.returncode
        k32 = ctypes.windll.kernel32
        ms = 0xFFFFFFFF if timeout is None else max(0, int(timeout * 1000))
        if k32.WaitForSingleObject(self._h, ms) == 0x102:          # WAIT_TIMEOUT
            if timeout == 0:
                return None
            raise subprocess.TimeoutExpired(self.args, timeout)
        code = wintypes.DWORD()
        k32.GetExitCodeProcess(self._h, ctypes.byref(code))
        self.returncode = code.value
        k32.CloseHandle(self._h)
        return self.returncode


def _hidden_desktop() -> str | None:
    global _desktop_handle
    if _desktop_handle is None:
        u32 = ctypes.windll.user32
        u32.CreateDesktopW.restype = wintypes.HANDLE
        u32.CreateDesktopW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, ctypes.c_void_p,
                                       wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p]
        _desktop_handle = u32.CreateDesktopW(HIDDEN_DESKTOP, None, None, 0, 0x10000000, None) or 0
    return f"WinSta0\\{HIDDEN_DESKTOP}" if _desktop_handle else None


def spawn(args: list[str], cwd: Path, stdout=None):
    """Start a solver process without any visible window. stdout: open binary/text file or None.
    Falls back to subprocess.Popen(CREATE_NO_WINDOW) if the hidden desktop is unavailable."""
    desk = _hidden_desktop() if C.HIDE_WINDOWS else None
    if not desk:
        return subprocess.Popen(args, cwd=str(cwd), stdout=stdout or subprocess.DEVNULL,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                creationflags=CREATE_NO_WINDOW)
    k32 = ctypes.windll.kernel32
    si = _STARTUPINFOW()
    si.cb = ctypes.sizeof(si)
    si.lpDesktop = desk
    si.dwFlags = 0x100                                              # STARTF_USESTDHANDLES
    with open(os.devnull, "rb") as nul_in, open(os.devnull, "wb") as nul_out, _spawn_lock:
        out = stdout or nul_out
        hin, hout = msvcrt.get_osfhandle(nul_in.fileno()), msvcrt.get_osfhandle(out.fileno())
        for h in (hin, hout):
            os.set_handle_inheritable(h, True)
        try:
            si.hStdInput, si.hStdOutput, si.hStdError = hin, hout, hout
            pi = _PROCESS_INFORMATION()
            cmdline = ctypes.create_unicode_buffer(subprocess.list2cmdline(args))
            ok = k32.CreateProcessW(None, cmdline, None, None, True, CREATE_NO_WINDOW, None,
                                    str(cwd), ctypes.byref(si), ctypes.byref(pi))
        finally:
            for h in (hin, hout):
                os.set_handle_inheritable(h, False)
    if not ok:
        raise OSError(f"CreateProcessW failed ({ctypes.GetLastError()}): {args}")
    k32.CloseHandle(pi.hThread)
    return HiddenProcess(pi.hProcess, pi.dwProcessId, args)


def run_hidden(args: list[str], cwd: Path, timeout: float | None = None, stdout=None) -> int:
    proc = spawn(args, cwd, stdout)
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_tree(proc.pid)
        raise
