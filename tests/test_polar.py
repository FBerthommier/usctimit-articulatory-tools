# -*- coding: utf-8 -*-
"""End-to-end test of the polar module: ema2polar GIF + cumlangue matrix."""
import numpy as np

from conftest import REPO, TESTS, mini_corpus, run_py


def test_ema2polar_gif(tmp_path):
    """Animation GIF produced, lightweight at --stride 40 (~2.5 fps, < 5 MB;
    --stride 20 yields 6.7 MB, above the budget)."""
    gif = tmp_path / "ema2polar_animation.gif"
    res = run_py(REPO / "usc_tools" / "polar" / "ema2polar.py",
                 "--mat", TESTS / "usctimit_ema_f1_001_005.mat",
                 "--trans", TESTS / "usctimit_ema_f1_001_005.trans",
                 "--out-gif", gif,
                 "--stride", "40", "--fps", "5")
    assert res.returncode == 0, res.stderr[-2000:]
    assert gif.exists(), "GIF not produced"
    size_mb = gif.stat().st_size / 1e6
    assert size_mb < 5.0, f"GIF is {size_mb:.1f} MB (expected < 5 MB)"


def test_cumlangue_tongue_matrix(mini_corpus, tmp_path):
    """Tongue-sensor matrix at vowel mid-points: shape (7, N) with one row
    per channel (x, y) + mid-point info and N >= 5 vowels on one sentence
    (the full corpus yields ~2300 columns)."""
    res = run_py(REPO / "usc_tools" / "polar" / "cumlangue.py",
                 "--usc-timit-root", mini_corpus, "--speaker", "F1",
                 "--n-max", "5", cwd=tmp_path)
    assert res.returncode == 0, res.stderr[-2000:]

    matrix = tmp_path / "langue_matrix.npy"
    assert matrix.exists(), "langue_matrix.npy not produced"
    data = np.load(str(matrix))
    assert data.ndim == 2 and data.shape[0] == 7, \
        f"expected (7, N) tongue matrix, got {data.shape}"
    assert data.shape[1] >= 5, f"expected >= 5 vowel columns, got {data.shape[1]}"
    assert np.isfinite(data).all()
