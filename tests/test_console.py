# -*- coding: utf-8 -*-
"""Console (usc_tools.console) tests: parsing, torch-free chain on seeded
caches, piped REPL session, and a real SPARC chain [slow]."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import FIX_REF, FIX_TAR, REPO

sys.path.insert(0, str(REPO))

from usc_tools.console.cli import parse_align_args
from usc_tools.console.pipeline import Console, parse_stem


STEM = "001_005"


def seed_caches(console: Console, tests: Path):
    """Seed the console inversion caches with the committed SPARC fixtures
    (same motif as the render test): the chain then runs without torch."""
    console.cache_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(FIX_REF, console.cache_dir / f"f1_ema_{STEM}.npy")
    shutil.copy2(FIX_TAR, console.cache_dir / f"f1_mri_{STEM}.npy")


# ------------------------------------------------------------- parsing
def test_parse_stem():
    assert parse_stem("001_005") == ("001_005", None)
    assert parse_stem("001_005:3") == ("001_005", "3")
    assert parse_stem(" 346_350 ") == ("346_350", None)


def test_parse_align_args():
    tokens = "001_005:2 --method dtw --apply video".split()
    stem, label, method, apply_to = parse_align_args(tokens)
    assert (stem, label, method, apply_to) == ("001_005", "2", "dtw", "video")
    assert parse_align_args(["006_010"])[:3] == ("006_010", None, "ctw")


# --------------------------------------------------------- console core
def test_console_stems_and_files(mini_corpus):
    console = Console("F1", usc_root=mini_corpus)
    assert console.corpus_mounted()
    assert console.stems() == [STEM]
    files = console.files(STEM)
    assert files["mat"].name == f"usctimit_ema_f1_{STEM}.mat"
    with pytest.raises(FileNotFoundError):
        console.files("996_999")


def test_align_chain_on_seeded_caches(mini_corpus, tmp_path, capsys):
    """Full invert -> align -> diag without torch (fixtures as caches)."""
    console = Console("F1", usc_root=mini_corpus, outputs_root=tmp_path)
    seed_caches(console, REPO / "tests")

    estim = console.invert(STEM)
    assert estim["ema"].shape == (919, 12)
    assert estim["mri"].shape == (953, 12)

    result = console.align(STEM, method="ctw")
    out = tmp_path / "video" / "F1ctw" / "EMA" / f"usctimit_ema_f1_{STEM}.npy"
    assert result["out"] == out and out.exists()
    payload = np.load(out, allow_pickle=True).item()
    assert set(payload["ema_blocks"]) == {"TT", "TD", "TB", "JAW", "UL", "LL"}
    idx = result["ema_indices"]
    n_mat = payload["ema_blocks"]["TT"].shape[0]
    assert idx.min() >= 0 and idx.max() <= n_mat - 1

    mean_abs_r = console.diag(STEM)
    captured = capsys.readouterr().out
    assert "[test] inter-session shift absorbed" in captured
    # reference value on this sentence: end offset +34 frames
    assert "+34" in captured or "end +3" in captured
    assert 0.6 < mean_abs_r < 0.9
    assert (tmp_path / "console" / "log.md").exists()


def test_align_refuses_video_and_unknown_method(mini_corpus, tmp_path):
    console = Console("F1", usc_root=mini_corpus, outputs_root=tmp_path)
    with pytest.raises(NotImplementedError):
        console.align(STEM, apply_to=("video",))
    with pytest.raises(ValueError):
        console.align(STEM, method="sparc")


def test_align_method_dtw_on_seeded_caches(mini_corpus, tmp_path):
    console = Console("F1", usc_root=mini_corpus, outputs_root=tmp_path)
    seed_caches(console, REPO / "tests")
    result = console.align(STEM, method="dtw")
    assert result["out"].parent.name == "EMA"
    assert result["out"].parent.parent.name == "F1"  # non-ctw tree


# ------------------------------------------------------------- REPL e2e
def test_cli_piped_session(mini_corpus, tmp_path):
    script = REPO / "usc_tools" / "console" / "cli.py"
    # Seed the SUBPROCESS caches: a bare checkout (CI fast job) has no
    # SPARC checkpoints, and without a cache the piped `invert` would
    # attempt a real torch inversion and print no shapes. Same motif as
    # seed_caches above, pointed at the session's outputs dir.
    cache_dir = tmp_path / "console" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(FIX_REF, cache_dir / f"f1_ema_{STEM}.npy")
    shutil.copy2(FIX_TAR, cache_dir / f"f1_mri_{STEM}.npy")
    commands = "\n".join([
        f"load F1 --root {mini_corpus}",
        "sentences",
        f"invert {STEM}",
        f"diag {STEM}",
        f"align {STEM} --method ctw",
        f"align {STEM} --apply video",     # refused with a clear message
        "cache list",
        "report",
        "export",
        "quit", "",
    ])
    env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONIOENCODING="utf-8")
    res = subprocess.run(
        [sys.executable, str(script), "--speaker", "F1",
         "--usc-timit-root", str(mini_corpus), "--outputs-dir", str(tmp_path)],
        input=commands, cwd=str(tmp_path), env=env, capture_output=True,
        text=True, errors="replace", timeout=300)
    out = res.stdout
    assert res.returncode == 0, out[-2000:] + res.stderr[-2000:]
    assert "sentence files" in out and STEM in out
    assert "(919, 12)" in out and "(953, 12)" in out
    assert "[test] correlations ref EMA vs warped MRI" in out
    assert "not implemented in the MVP" in out
    assert (tmp_path / "video" / "F1ctw" / "EMA" /
            f"usctimit_ema_f1_{STEM}.npy").exists()
    assert (tmp_path / "console" / "report.md").exists()
    assert (tmp_path / "console" / "log.md").exists()


# ------------------------------------------------------------------ slow
@pytest.mark.slow
def test_console_real_sparc_chain(mini_corpus, tmp_path, sparc_models):
    """Session complete load -> invert (real SPARC) -> align -> diag."""
    console = Console("F1", usc_root=mini_corpus, outputs_root=tmp_path)
    console.load_models()
    estim = console.invert(STEM)
    assert estim["ema"].shape == (919, 12)
    assert estim["mri"].shape == (953, 12)
    result = console.align(STEM, method="ctw")
    assert result["out"].exists()
    mean_abs_r = console.diag(STEM)
    assert 0.6 < mean_abs_r < 0.9
