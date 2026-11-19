# -*- coding: utf-8 -*-
"""End-to-end test of the analysis module: EffectiveDim (5 estimators) and
DetectHoarseShoes (13-test oscillation battery) on the committed .mat.

Protects against regressions of the report structure (English keys:
'quality_score' per estimator, 'global_score'/'confidence_score' for the
oscillation verdict)."""
import sys
from pathlib import Path

import pytest

from conftest import REPO, TESTS

sys.path.insert(0, str(REPO / "usc_tools" / "analysis"))
pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("sklearn")


@pytest.fixture(scope="module")
def ema_data():
    """(n_samples, n_channels) EMA matrix from the committed .mat (~100 Hz)."""
    from DetectHoarseShoes import read_ema_npy_or_mat
    data = read_ema_npy_or_mat(Path(TESTS / "usctimit_ema_f1_001_005.mat"))
    assert data.ndim == 2 and data.shape[1] == 12
    return data


def test_effective_dim_reports(ema_data):
    from EffectiveDim import compare_dimensionality_methods

    results = compare_dimensionality_methods(ema_data.T, window_size=25,
                                             step_size=5, fs=100.0)
    methods = results["detailed_reports"]
    expected = {"entropy", "participation", "mle", "correlation", "svd"}
    assert expected <= set(methods), f"missing estimators: {expected - set(methods)}"
    for name, report in methods.items():
        assert hasattr(report, "quality_score"), f"{name}: missing quality_score"
        assert 0.0 <= report.quality_score <= 1.0, \
            f"{name}: quality_score {report.quality_score} out of [0, 1]"
        assert len(report.d_eff) > 0, f"{name}: empty d_eff series"


def test_detect_hoarse_shoes_report(ema_data):
    from DetectHoarseShoes import comprehensive_oscillation_validation

    report = comprehensive_oscillation_validation(
        ema_data.T, window_size=15, step_size=1, fs=100.0)

    # English report keys (regression guard)
    detailed = report.detailed_results["detailed_scores"]
    assert "global_score" in detailed, f"missing 'global_score' in {detailed.keys()}"
    assert 0.0 <= report.confidence_score <= 1.0
    text = str(report)
    assert "CONFIDENCE SCORE" in text and "VERDICT" in text.upper()
