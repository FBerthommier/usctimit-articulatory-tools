"""Tests of the USC-TIMIT readers (without torch) — used by the CI.

Run:  pytest tests/test_readers.py -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "usc_tools" / "io"))

MAT = REPO / "tests" / "usctimit_ema_f1_001_005.mat"
TRANS = REPO / "tests" / "usctimit_ema_f1_001_005.trans"


def test_common_constants():
    from common.usc import EMA_CHANNELS_9, FS_EMA_SPARC, FS_EMA_USC, FS_VIDEO_MRI

    assert EMA_CHANNELS_9 == ["TTx", "TTy", "TDx", "TDy", "TBx", "TBy", "JAW", "LP", "LA"]
    assert (FS_EMA_USC, FS_EMA_SPARC, FS_VIDEO_MRI) == (100.08, 50.0, 25.0)


def test_ema12_to_9():
    from common.usc import ema12_to_9

    data12 = np.arange(24, dtype=float).reshape(12, 2)
    data9 = ema12_to_9(data12)
    assert data9.shape == (9, 2)
    # JAW = norm(LIx, LIy) ; LIX = row 6 = [12, 13], LIY = row 7 = [14, 15]
    assert data9[6, 0] == pytest.approx(np.hypot(12, 14))


def test_readmat():
    from readmat import read_ema_and_audio

    channels = read_ema_and_audio(str(MAT))
    for sensor in ("TT", "TB", "TD", "JAW", "UL", "LL"):
        assert sensor in channels, f"missing sensor {sensor}"
        sig = channels[sensor]["signal"]
        assert sig.ndim == 2 and sig.shape[1] >= 2
    # native USC-TIMIT frequency (~100.08 Hz in the .mat files)
    assert channels["TT"]["srate"] == pytest.approx(100.08, abs=0.5)


def test_readtrans():
    from readtrans import parse_trans_file

    matches = parse_trans_file(str(TRANS), target_phonemes=("iy", "aa", "uw"))
    assert matches, "no target vowel found"
    for phoneme, start, end in matches:
        assert phoneme in ("iy", "aa", "uw")
        assert 0.0 <= start < end
