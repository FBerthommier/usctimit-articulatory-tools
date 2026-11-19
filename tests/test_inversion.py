# -*- coding: utf-8 -*-
"""End-to-end test of the inversion module: SPARC wav -> EMA (slow: torch/WavLM)."""
import time

import numpy as np
import pytest
import soundfile as sf

from conftest import REPO, TESTS

pytestmark = [pytest.mark.slow]


def test_sparc_inversion_shape_fs_cache(sparc_models, tmp_path):
    from usc_tools.inversion.api import sparc_inversion

    wav = TESTS / "usctimit_ema_f1_001_005.wav"
    cache = tmp_path / "ema_cache.npy"

    t0 = time.perf_counter()
    ema = sparc_inversion(wav, cache)
    t_first = time.perf_counter() - t0

    # shape: (L, 12) at ~50 Hz
    assert ema.ndim == 2 and ema.shape[1] == 12, f"unexpected shape {ema.shape}"
    duration = sf.info(str(wav)).duration
    fs_eff = ema.shape[0] / duration
    assert 49.0 < fs_eff < 51.0, f"effective SPARC rate {fs_eff:.2f} Hz out of (49, 51)"
    assert np.isfinite(ema).all()

    # second call: cache hit, no re-inversion (< 1 s)
    t0 = time.perf_counter()
    ema2 = sparc_inversion(wav, cache)
    t_cached = time.perf_counter() - t0
    assert t_cached < 1.0, f"cache not reused ({t_cached:.2f} s)"
    assert np.allclose(ema, ema2)
    print(f"[inversion] first {t_first:.1f}s / cached {t_cached:.3f}s "
          f"shape {ema.shape} fs {fs_eff:.2f} Hz")
