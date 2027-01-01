"""Clipboard support for the CLI (copy answer / question).

Uses the Win32 clipboard API on Windows so Turkish characters survive, and
``pbcopy``/``wl-copy``/``xclip``/``xsel`` elsewhere. Returns False when no
clipboard mechanism is available instead of raising.
"""

import shutil
import subprocess
import sys


def _copy_windows(text: str) -> bool:
    try:
        import ctypes

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        CF_UNICODETEXT = 13
        GMEM_MOVEABLE = 0x0002
        GMEM_ZEROINIT = 0x0040

        # 64-bit safe signatures: without these ctypes truncates handles.
        kernel32.GlobalAlloc.restype = ctypes.c_void_p
        kernel32.GlobalAlloc.argtypes = [ctypes.c_uint, ctypes.c_size_t]
        kernel32.GlobalLock.restype = ctypes.c_void_p
        kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
        kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
        kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
        user32.SetClipboardData.restype = ctypes.c_void_p
        user32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]
        user32.OpenClipboard.argtypes = [ctypes.c_void_p]

        if not user32.OpenClipboard(None):
            return False
        try:
            user32.EmptyClipboard()
            data = text.encode("utf-16-le") + b"\x00\x00"
            handle = kernel32.GlobalAlloc(GMEM_MOVEABLE | GMEM_ZEROINIT,
                                          len(data))
            if not handle:
                return False
            ptr = kernel32.GlobalLock(handle)
            ctypes.memmove(ptr, data, len(data))
            kernel32.GlobalUnlock(handle)
            if not user32.SetClipboardData(CF_UNICODETEXT, handle):
                kernel32.GlobalFree(handle)
                return False
            return True
        finally:
            user32.CloseClipboard()
    except Exception:
        return False


def _copy_unix(text: str) -> bool:
    if sys.platform == "darwin":
        candidates = [["pbcopy"]]
    else:
        candidates = [["wl-copy"], ["xclip", "-selection", "clipboard"],
                      ["xsel", "--clipboard", "--input"]]
    for cmd in candidates:
        if shutil.which(cmd[0]):
            try:
                return subprocess.run(cmd, input=text, text=True,
                                      encoding="utf-8",
                                      timeout=5).returncode == 0
            except (OSError, subprocess.SubprocessError):
                continue
    return False


def copy_to_clipboard(text: str) -> bool:
    """Copy ``text`` to the system clipboard; returns True on success."""
    if not text:
        return False
    if sys.platform == "win32":
        return _copy_windows(text)
    return _copy_unix(text)
