# -*- coding: utf-8 -*-
"""Shared pytest fixtures/helpers for the usc_tools end-to-end suite."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

# Force the headless backend before any test imports pyplot: in-process
# analyses (EffectiveDim/DetectHoarseShoes) end with plt.show(), which would
# otherwise open an interactive window (Qt/Tk) and block the suite on
# desktop machines.
os.environ.setdefault("MPLBACKEND", "Agg")

REPO = Path(__file__).resolve().parents[1]
TESTS = REPO / "tests"
sys.path.insert(0, str(REPO))

# SPARC outputs of the EMA/MRI sessions of sentence F1 001_005 (committed
# fixtures, produced by the validated pipeline — see TECHNIQUES.md)
FIX_REF = TESTS / "fixtures" / "sparc_ref_ema.npy"    # EMA session, (919, 12) @ 50 Hz
FIX_TAR = TESTS / "fixtures" / "sparc_tar_ema.npy"    # MRI session, (953, 12) @ 50 Hz


def ffmpeg() -> str:
    """ffmpeg binary via common.usc (skips the test if unavailable)."""
    from common.usc import find_ffmpeg
    try:
        return find_ffmpeg()
    except FileNotFoundError:
        pytest.skip("ffmpeg not available (set FFMPEG_PATH or add it to the PATH)")


def ffprobe_json(path) -> dict:
    """Stream/duration info of an audio/video file via ffprobe."""
    import json
    ff = ffmpeg()
    ffprobe = str(Path(ff).with_name("ffprobe.exe" if os.name == "nt" else "ffprobe"))
    out = subprocess.run([ffprobe, "-v", "error", "-print_format", "json",
                          "-show_format", "-show_streams", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def run_py(script: Path, *args, cwd=None, check=True, timeout=900):
    """Run a repo script as a subprocess (Agg backend, FFMPEG_PATH forwarded)."""
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
    cmd = [sys.executable, str(script), *[str(a) for a in args]]
    return subprocess.run(cmd, cwd=cwd, env=env, check=check, timeout=timeout,
                          capture_output=True, text=True, errors="replace")


@pytest.fixture(scope="session")
def mini_corpus(tmp_path_factory) -> Path:
    """One-sentence USC-TIMIT corpus root (F1 001_005) built from tests/."""
    root = tmp_path_factory.mktemp("mini_corpus")
    f1 = root / "EMA" / "Data" / "F1"
    mri = root / "MRI" / "Data" / "F1"
    for sub in ("wav", "mat", "trans"):
        (f1 / sub).mkdir(parents=True)
    for sub in ("wav", "wav2", "trans", "avi_25Hz", "avi_withaudio"):
        (mri / sub).mkdir(parents=True)
    shutil.copy(TESTS / "usctimit_ema_f1_001_005.wav", f1 / "wav")
    shutil.copy(TESTS / "usctimit_ema_f1_001_005.mat", f1 / "mat")
    shutil.copy(TESTS / "usctimit_ema_f1_001_005.trans", f1 / "trans")
    shutil.copy(TESTS / "usctimit_mri_f1_001_005.wav", mri / "wav")
    shutil.copy(TESTS / "usctimit_mri_f1_001_005.avi", mri / "avi_25Hz")
    shutil.copy(TESTS / "usctimit_mri_f1_001_005_withaudio.avi", mri / "avi_withaudio")
    return root


@pytest.fixture(scope="session")
def sparc_models() -> None:
    """Skip slow tests when the SPARC checkpoints are not downloaded."""
    pytest.importorskip("torch")
    linear = REPO / "models" / "wavlm_large-9_cut-10_mngu_linear.pkl"
    ckpt = REPO / "models" / "model_english_1500k.ckpt"
    if not (linear.exists() and ckpt.exists()):
        pytest.skip("SPARC models not downloaded (see models/README.md)")
