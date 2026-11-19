# -*- coding: utf-8 -*-
"""End-to-end test of the video part of the align module: ctw_ref_to_tar()
mapping and its application to the 25 Hz MRI frames (F1 001_005).

Reference value measured on the validated pipeline (2026-11-19):
end-of-sentence absorbed offset = +34 frames (+-10 tolerated)."""
import cv2
import numpy as np

from conftest import FIX_REF, FIX_TAR, TESTS


def test_ctw_ref_to_tar_mapping():
    """Mapping: one index per ref frame, bounded, absorbs ~+34 frames at
    the end of the sentence (inter-session EMA/MRI offset)."""
    from usc_tools.align.ctw import ctw_ref_to_tar

    ref = np.load(FIX_REF)
    tar = np.load(FIX_TAR)
    m = ctw_ref_to_tar(ref, tar)

    assert len(m) == len(ref), "one (float) target index per ref frame expected"
    assert m.min() >= 0.0 and m.max() <= tar.shape[0] - 1, "mapping out of bounds"

    lag_end = m[-1] - (len(m) - 1)
    assert 24.0 <= lag_end <= 44.0, \
        f"end-of-sentence absorbed offset {lag_end:+.1f} fr outside [+24, +44] (ref +34)"


def test_apply_mapping_to_mri_frames(tmp_path):
    """Re-timing the 25 Hz MRI video with the CTW mapping: output has 25 fps
    and exactly one output frame per EMA (25 Hz) frame."""
    from usc_tools.align.ctw import ctw_ref_to_tar

    ref = np.load(FIX_REF)[::2]     # 50 -> 25 Hz (video rate)
    tar = np.load(FIX_TAR)[::2]

    cap = cv2.VideoCapture(str(TESTS / "usctimit_mri_f1_001_005.avi"))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    n_vid, h, w = len(frames), frames[0].shape[0], frames[0].shape[1]
    fps_in = 25.0

    mapping = ctw_ref_to_tar(ref, tar)
    idx = np.clip(np.rint(mapping).astype(int), 0, n_vid - 1)

    out_path = tmp_path / "mri_retimed.avi"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"XVID"),
                             fps_in, (w, h))
    for i in idx:
        writer.write(frames[i])
    writer.release()

    cap = cv2.VideoCapture(str(out_path))
    n_out = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_out = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    assert n_out == len(idx), f"{n_out} frames written, expected {len(idx)}"
    assert abs(fps_out - 25.0) < 0.5, f"output fps {fps_out}"
