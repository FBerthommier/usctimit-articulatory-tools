# -*- coding: utf-8 -*-
"""GUI layer (usc_tools.gui) + correlation viewer (corr_viewer) tests.

Menu modes are exercised headless through the ``USC_TOOLS_GUI_SCRIPT``
hook: the pickers replay a scripted list of paths instead of opening
dialogs, so the menu code paths run in CI exactly as on a desktop.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import REPO, TESTS

sys.path.insert(0, str(REPO))

from usc_tools import gui


# ------------------------------------------------------------------ gui.py
def test_filetypes_presets():
    for kind in ("mat", "wav", "npy", "avi", "trans", "gif"):
        assert kind in gui.FILETYPES
        patterns = " ".join(p for _, p in gui.FILETYPES[kind])
        assert f"*.{kind}" in patterns


def test_memory_roundtrip(tmp_path, monkeypatch):
    memory = tmp_path / "gui_memory.json"
    monkeypatch.setattr(gui, "MEMORY_FILE", memory)
    gui._remember("file:mat", tmp_path)
    assert gui._load_memory()["file:mat"] == str(tmp_path)
    assert gui._initial_dir("file:mat") == str(tmp_path)
    assert gui._initial_dir("file:unknown") is None


def test_scripted_picker_returns_paths_in_order(tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "MEMORY_FILE", tmp_path / "m.json")
    target = TESTS / "usctimit_ema_f1_001_005.mat"
    monkeypatch.setenv("USC_TOOLS_GUI_SCRIPT",
                       json.dumps([str(target), str(tmp_path)]))
    monkeypatch.setattr(gui, "_scripted", None)  # reset the module cache
    assert gui.pick_file("pick a mat", kind="mat") == target
    assert gui.pick_directory("pick a dir") == tmp_path
    # exhausted -> scripted cancellation
    assert gui.pick_file("pick again", kind="mat") is None


def test_require_tk_no_gui_env(monkeypatch):
    monkeypatch.setenv("USC_TOOLS_NO_GUI", "1")
    with pytest.raises(SystemExit) as exc:
        gui.require_tk()
    assert "USC_TOOLS_NO_GUI" in str(exc.value)


def test_tkinter_smoke():
    """tkinter present in CPython Windows; available() must answer."""
    pytest.importorskip("tkinter")
    assert isinstance(gui.available(), bool)


# ---------------------------------------------------------- corr_viewer API
def test_load_any_ema_mat_and_npy():
    from usc_tools.align.corr_viewer import load_any_ema
    data, fs, labels = load_any_ema(TESTS / "usctimit_ema_f1_001_005.mat")
    assert data.shape[1] == 12
    assert 99 < fs < 101
    assert labels[0] == "TT-x" and labels[-1] == "LL-y"

    data2, fs2, labels2 = load_any_ema(TESTS / "fixtures" / "sparc_ref_ema.npy")
    assert data2.shape == (919, 12)
    assert fs2 == 50.0
    assert labels2[0] == "TDX"


def test_load_any_ema_pickled_dict_is_measured_rate(tmp_path):
    """Pipeline dict pickles (aligned/ESTIM .npy) are measured-rate ~100 Hz,
    not SPARC-rate 50 Hz — resampling with 50 Hz would read only half the
    signal and collapse the correlations (campaign v0.2.1, finding F7)."""
    from usc_tools.align.corr_viewer import load_any_ema
    blocks = {s: np.arange(200, dtype=float).reshape(100, 2) + i
              for i, s in enumerate(["TT", "TD", "TB", "JAW", "UL", "LL"])}
    p = tmp_path / "aligned_dict.npy"
    np.save(p, {"ema_blocks": blocks}, allow_pickle=True)
    data, fs, labels = load_any_ema(p)
    assert data.shape == (100, 12)
    assert fs == 100.0
    assert labels[0] == "TT-x" and labels[-1] == "LL-y"


def test_per_channel_corr_and_lag():
    from usc_tools.align.corr_viewer import (local_lag, per_channel_corr,
                                             resample_to, sliding_corr)
    t = np.arange(500) / 100.0
    ref = np.column_stack([np.sin(2 * np.pi * 2 * t + i) for i in range(3)])
    r = per_channel_corr(ref, ref)
    assert np.allclose(r, 1.0, atol=1e-6)
    assert local_lag(ref, ref, max_lag_samples=10) == 0
    shifted = np.roll(ref, 5, axis=0)  # est delayed by 5 frames -> lag +5
    assert local_lag(ref, shifted, max_lag_samples=10) == pytest.approx(
        5, abs=1)
    up = resample_to(1000, 100.0, ref, 50.0)
    assert up.shape == (1000, 3)

    centers, series = sliding_corr(ref, ref, 100.0, 50, 25)
    assert len(centers) == len(series) and len(series) > 5
    assert np.allclose(series, 1.0, atol=1e-6)


def test_local_lag_short_window():
    """The slider's minimum window (0.5 s = 50 samples @ ~100 Hz) must not
    crash the xcorr lag when the search range exceeds the window (caught
    by the automated slider sweep, campaign v0.2.1)."""
    from usc_tools.align.corr_viewer import local_lag
    rng = np.random.default_rng(0)
    a = rng.normal(size=(50, 3))
    lag = local_lag(a, np.roll(a, 2, axis=0), max_lag_samples=100)
    assert abs(lag) <= 25  # a sane lag within the clamped search range


def test_corr_viewer_headless_export(tmp_path):
    script = REPO / "usc_tools" / "align" / "corr_viewer.py"
    prefix = tmp_path / "view"
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
    res = subprocess.run(
        [sys.executable, str(script),
         "--ref", str(TESTS / "usctimit_ema_f1_001_005.mat"),
         "--est", str(TESTS / "fixtures" / "sparc_ref_ema.npy"),
         "--no-show", "--export-prefix", str(prefix)],
        cwd=str(tmp_path), env=env, capture_output=True, text=True,
        errors="replace", timeout=300)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    assert Path(f"{prefix}.png").stat().st_size > 10_000
    csv_text = Path(f"{prefix}.csv").read_text(encoding="utf-8")
    assert "channel,label,r_whole_file" in csv_text
    assert "window_center_s,mean_abs_r" in csv_text


def test_diagnostic_menu_mode_scripted(tmp_path):
    """video_ema_irm --diagnostic without --ref-npy/--tar-npy: the pickers
    feed the two committed SPARC fixtures (menu path, headless)."""
    script = REPO / "usc_tools" / "render" / "video_ema_irm.py"
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8",
               USC_TOOLS_GUI_SCRIPT=json.dumps([
                   str(TESTS / "fixtures" / "sparc_ref_ema.npy"),
                   str(TESTS / "fixtures" / "sparc_tar_ema.npy")]),
               OUTPUTS_DIR=str(tmp_path))
    res = subprocess.run(
        [sys.executable, str(script), "--diagnostic"],
        cwd=str(tmp_path), env=env, capture_output=True, text=True,
        errors="replace", timeout=300)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    assert "[test] inter-session shift absorbed" in res.stdout
    out_dir = tmp_path / "video_ema_irm" / "diagnostic"
    mapping = list(out_dir.glob("*_ref2tar.npy"))
    assert mapping and len(np.load(mapping[0])) == 919
    assert list(out_dir.glob("*_mapping.png"))
