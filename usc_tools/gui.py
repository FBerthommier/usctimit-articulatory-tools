# -*- coding: utf-8 -*-
"""File/directory pickers (tkinter, stdlib only) for the interactive tools.

Every manual interface of the repository (demos, quality estimators,
diagnostics, correlation viewer) can be launched without CLI arguments:
`usc_tools.gui` then collects its inputs through these pickers instead.
Last-visited folders are remembered in ``~/.usc_tools_gui.json``.

Test hook: setting ``USC_TOOLS_GUI_SCRIPT`` to a JSON list of paths makes
the pickers return the entries in order (then ``None``) without opening
any dialog, so menu modes stay testable headless — see tests/test_gui.py.

Headless environments: ``available()`` reports whether tkinter can open
a window; ``require_tk()`` prints an explicit message and exits with
code 2 when it cannot (set USC_TOOLS_NO_GUI=1 to force that path).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

MEMORY_FILE = Path.home() / ".usc_tools_gui.json"

# Pre-filters by data kind (name shown to the user, patterns).
FILETYPES = {
    "mat":   [("USC-TIMIT EMA (.mat)", "*.mat"), ("All files", "*.*")],
    "wav":   [("Audio (.wav)", "*.wav"), ("All files", "*.*")],
    "npy":   [("NumPy array (.npy)", "*.npy"), ("All files", "*.*")],
    "avi":   [("Video (.avi .mp4)", "*.avi *.mp4"), ("All files", "*.*")],
    "trans": [("Phonetic transcript (.trans)", "*.trans"), ("All files", "*.*")],
    "gif":   [("Animated GIF (.gif)", "*.gif"), ("All files", "*.*")],
    "json":  [("JSON (.json)", "*.json"), ("All files", "*.*")],
    "any":   [("All files", "*.*")],
}

_TK_AVAILABLE: bool | None = None
_scripted: list[str] | None = None


def available() -> bool:
    """True if tkinter can create a window in this environment."""
    global _TK_AVAILABLE
    if _TK_AVAILABLE is None:
        try:
            import tkinter
            root = tkinter.Tk()
            root.withdraw()
            root.destroy()
            _TK_AVAILABLE = True
        except Exception:
            _TK_AVAILABLE = False
    return _TK_AVAILABLE


def require_tk() -> None:
    """Exit with an explicit message when no GUI is possible."""
    if os.environ.get("USC_TOOLS_NO_GUI"):
        sys.exit("[gui] USC_TOOLS_NO_GUI is set — pass the files as CLI "
                 "arguments instead of using the menu mode.")
    if not available():
        sys.exit("[gui] tkinter is unavailable or headless — pass the "
                 "files as CLI arguments instead of using the menu mode "
                 "(exit code 2).")


def _next_scripted() -> str | None:
    """Next path from the USC_TOOLS_GUI_SCRIPT test hook, if any.

    Returns None outside a scripted session. Inside one, an exhausted
    queue yields "" (scripted cancellation) — never a real dialog.
    """
    global _scripted
    raw = os.environ.get("USC_TOOLS_GUI_SCRIPT")
    if raw is None:
        return None
    if _scripted is None:
        try:
            _scripted = list(json.loads(raw))
        except ValueError:  # also accept os.pathsep-separated paths
            _scripted = [p for p in raw.split(os.pathsep) if p]
    return _scripted.pop(0) if _scripted else ""


def _load_memory() -> dict:
    try:
        return json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _remember(key: str, path: Path) -> None:
    memory = _load_memory()
    memory[key] = str(path)
    try:
        MEMORY_FILE.write_text(json.dumps(memory, indent=1), encoding="utf-8")
    except OSError:
        pass  # read-only home: memory is a convenience, not a contract


def _initial_dir(key: str) -> str | None:
    last = _load_memory().get(key)
    if last and Path(last).is_dir():
        return last
    return None


def pick_file(title: str, kind: str = "any", remember_key: str | None = None):
    """Pick one existing file; returns a Path or None when cancelled."""
    key = remember_key or f"file:{kind}"
    scripted = _next_scripted()
    if scripted is not None:
        path = Path(scripted)
        if path.is_file():
            _remember(key, path.parent)
            return path
        return None  # scripted cancellation
    require_tk()
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    path = filedialog.askopenfilename(
        title=title, filetypes=FILETYPES.get(kind, FILETYPES["any"]),
        initialdir=_initial_dir(key))
    root.destroy()
    if path:
        _remember(key, Path(path).parent)
        return Path(path)
    return None


def pick_directory(title: str, remember_key: str = "dir:out"):
    """Pick one directory; returns a Path or None when cancelled."""
    scripted = _next_scripted()
    if scripted is not None:
        path = Path(scripted)
        if path.is_dir():
            _remember(remember_key, path)
            return path
        return None
    require_tk()
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    path = filedialog.askdirectory(title=title, initialdir=_initial_dir(remember_key))
    root.destroy()
    if path:
        _remember(remember_key, Path(path))
        return Path(path)
    return None


def pick_file_or_exit(title: str, kind: str = "any"):
    """Pick one file; exit(1) with a clear message when cancelled."""
    path = pick_file(title, kind=kind)
    if path is None:
        sys.exit(f"[gui] cancelled: {title}")
    return path


def pick_directory_or_exit(title: str):
    """Pick a directory; exit(1) with a clear message when cancelled."""
    path = pick_directory(title)
    if path is None:
        sys.exit(f"[gui] cancelled: {title}")
    return path
