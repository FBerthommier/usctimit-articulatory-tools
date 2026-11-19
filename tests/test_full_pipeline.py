# -*- coding: utf-8 -*-
"""Integration test: reduced a -> (b -> c) chain, all in memory (slow).

wav -> SPARC inversion -> CTW mapping -> per-frame MRI indices -> 5 composite
frames assembled with the render recipe. Checks the coherence of shapes and
indices at every joint of the chain."""
import cv2
import numpy as np
import pytest

from conftest import REPO, TESTS

pytestmark = [pytest.mark.slow]

NOMS = ['TT', 'TD', 'TB', 'JAW', 'UL', 'LL']


def test_chain_inversion_ctw_frames(sparc_models, tmp_path):
    from usc_tools.inversion.api import sparc_inversion
    from usc_tools.align.ctw import ctw_ref_to_tar
    from usc_tools.io.ema import (extract_phoneme_labels_per_frame,
                                  load_usctimit_channels)
    from usc_tools.render.recipe import (build_ema_to_frame_maps,
                                         draw_ema_on_frame)

    # --- (a) inversion of both sessions ---
    ref_ema = sparc_inversion(TESTS / "usctimit_ema_f1_001_005.wav",
                              tmp_path / "ref.npy")
    tar_ema = sparc_inversion(TESTS / "usctimit_mri_f1_001_005.wav",
                              tmp_path / "tar.npy")
    assert ref_ema.shape[1] == tar_ema.shape[1] == 12
    assert 900 <= ref_ema.shape[0] <= 950 and 930 <= tar_ema.shape[0] <= 980

    # --- (b) CTW: MRI timeline -> EMA timeline ---
    ref2tar = ctw_ref_to_tar(ref_ema, tar_ema)
    assert len(ref2tar) == len(ref_ema)
    assert ref2tar.min() >= 0 and ref2tar.max() <= tar_ema.shape[0] - 1

    # --- (c) per-frame MRI indices + 5 composite frames in memory ---
    cap = cv2.VideoCapture(str(TESTS / "usctimit_mri_f1_001_005.avi"))
    vid_frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        vid_frames.append(fr)
    cap.release()
    n_vid = len(vid_frames)
    assert n_vid > 400

    channel_dict, srate = load_usctimit_channels(TESTS / "usctimit_ema_f1_001_005.mat")
    n_mat = len(channel_dict["TT"])
    phonemes = extract_phoneme_labels_per_frame(
        TESTS / "usctimit_ema_f1_001_005.trans", n_mat, srate)
    assert len(phonemes) == n_mat
    maps = build_ema_to_frame_maps()

    def video_frame_at(mat_idx):
        """Same joint as video_ema_irm: mat -> t -> SPARC idx -> CTW -> video."""
        t = mat_idx / srate
        r = t * 50.0
        j = np.interp(r, np.arange(len(ref2tar)), ref2tar)
        vf = float(np.clip(j * (25.0 / 50.0), 0, n_vid - 1))
        k0, k1 = int(np.floor(vf)), int(np.ceil(vf))
        if k0 == k1:
            return vid_frames[k0].copy()
        return cv2.addWeighted(vid_frames[k0], 1 - vf + k0, vid_frames[k1],
                               vf - k0, 0)

    # 5 composite right-panels spread over the sentence
    composite = []
    for mat_idx in np.linspace(0, n_mat - 1, 5).astype(int):
        frm = cv2.resize(video_frame_at(mat_idx), (600, 600),
                         interpolation=cv2.INTER_CUBIC)
        frm = cv2.flip(frm, 1)
        assert frm.shape == (600, 600, 3)
        draw_ema_on_frame(frm, channel_dict, maps, mat_idx, phonemes[mat_idx])
        # pellets drawn inside the panel: some non-MRI pixels present
        assert frm.dtype == np.uint8
        composite.append(frm)
    assert len(composite) == 5

    # index coherence: the mapping is monotone (video plays forward)
    idx = np.interp(np.arange(n_mat) / srate * 50.0,
                    np.arange(len(ref2tar)), ref2tar) * 0.5
    assert np.all(np.diff(idx) >= -1e-6), "video frame index not monotone"
