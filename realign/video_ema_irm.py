# -*- coding: utf-8 -*-
"""Composite video EMA/MRI realigned by CTW (via SPARC) - MP4 with soundtrack.

Pipeline (one sentence, default usctimit f1_001_005 from tests/):

  1. SPARC inversion of the wavs from the EMA (reference) and MRI (target)
     sessions -> estimated EMA trajectories 12 channels @ 50 Hz;
  2. CTW (tslearn) between the two estimations: the MRI timeline is warped
     onto the EMA timeline (MRI -> EMA realignment, cf. batch_ctw2video.py);
  3. Slowdown composite video (`--slowdown`, default 4):
       - left panel: measured EMA (.mat) + PCA ellipses + projected point
         (pca_objects_<spk>.json, cf. animelaudio.py) + current phoneme;
       - right panel: MRI frame (avi_25Hz only, never 23.x Hz)
         warped onto the EMA timeline, with the 6 projected EMA sensors;
  4. Soundtrack: EMA session audio slowed by the same factor
     (phase vocoder) -> MP4 libx264 + AAC.

Outputs in <outputs>/video_ema_irm/<stem>/: CTW path (.npy), silent AVI,
slowed audio (.wav), final MP4.

Examples:
    python realign/video_ema_irm.py                       # tests/, F1 001_005, x4
    python realign/video_ema_irm.py --speaker F1 --fname 006_010 \
        --usc-timit-root /path/OneDrive_1_16-06-2025      # full corpus
"""
import sys
import argparse
from pathlib import Path

import numpy as np
import scipy.io
import cv2
import csv
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.usc import add_repo_to_path, linear_model_path, outputs_dir, usc_dir

add_repo_to_path()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.backends.backend_agg import FigureCanvasAgg
from sklearn.decomposition import PCA
from scipy.signal import butter, filtfilt

_parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
_parser.add_argument("--usc-timit-root", default=None)
_parser.add_argument("--speaker", default="F1")
_parser.add_argument("--fname", default="001_005", help="Sentence suffix (e.g. 001_005)")
_parser.add_argument("--slowdown", type=float, default=4.0, help="Slowdown factor (default 4)")
_parser.add_argument("--outputs-dir", default=None)
_parser.add_argument("--device", default="cpu")
_parser.add_argument("--fps-out", type=float, default=25.0,
                     help="Output FPS; the ~100 Hz data are rendered at fps_out "
                          "(x4 -> 4x slowdown). The MRI video is interpolated accordingly.")
_parser.add_argument("--ref-avi", default=None,
                     help="Reference MRI video for head registration "
                          "(default: tests/usctimit_mri_f1_001_005.avi)")
_parser.add_argument("--no-autoshift", action="store_true",
                     help="Disable the automatic head translation registration")
_parser.add_argument("--dx-tongue", type=float, default=0.0, help="Manual px fine-tuning (600 panel), tongue")
_parser.add_argument("--dy-tongue", type=float, default=0.0, help="Manual px fine-tuning (600 panel), tongue")
_parser.add_argument("--dx-jawlip", type=float, default=0.0, help="Manual px fine-tuning (600 panel), lips/jaw")
_parser.add_argument("--dy-jawlip", type=float, default=0.0, help="Manual px fine-tuning (600 panel), lips/jaw")
_parser.add_argument("--sil-brightness", type=float, default=0.25,
                     help="Brightness of the pellets during silences (sil/sp): "
                          "color strongly attenuated without erasing the pellet "
                          "(default 0.25; 0.0 = invisible; 1.0 = disable)")
_parser.add_argument("--normal-brightness", type=float, default=1.0,
                     help="Brightness of dots outside silence (default 1.0)")
_args, _parser = _parser.parse_known_args()

SPK = _args.speaker.upper()
STEM = f"usctimit_ema_{SPK.lower()}_{_args.fname}"
MRI_STEM = f"usctimit_mri_{SPK.lower()}_{_args.fname}"
OUT_DIR = outputs_dir(_args.outputs_dir) / "video_ema_irm" / STEM
NOMS = ['TT', 'TD', 'TB', 'JAW', 'UL', 'LL']
COLORS_BGR = [(0, 0, 255), (0, 255, 0), (255, 0, 0),
              (0, 255, 255), (255, 0, 255), (255, 255, 0)]  # NOMS order


# ------------------------------------------------------------------ inputs
def resolve_inputs():
    """Looks for each input in tests/ then in the USC-TIMIT corpus."""
    repo = Path(__file__).resolve().parents[1]
    tests = repo / "tests"
    cands = {
        "ema_wav": [tests / f"{STEM}.wav", usc_dir("ema_wav", SPK, _args.usc_timit_root) / f"{STEM}.wav"],
        "mri_wav": [tests / f"{MRI_STEM}.wav", usc_dir("mri_wav", SPK, _args.usc_timit_root) / f"{MRI_STEM}.wav"],
        "mat": [tests / f"{STEM}.mat", usc_dir("mat", SPK, _args.usc_timit_root) / f"{STEM}.mat"],
        "trans": [tests / f"{STEM}.trans", usc_dir("trans", SPK, _args.usc_timit_root) / f"{STEM}.trans"],
        # MRI: avi_25Hz only (25 frames/s) — never the 23.x Hz avi_withaudio
        "mri_avi": [tests / f"{MRI_STEM}.avi", usc_dir("mri_avi", SPK, _args.usc_timit_root) / f"{MRI_STEM}.avi"],
    }
    out = {}
    for key, paths in cands.items():
        for p in paths:
            if p.exists():
                out[key] = p
                break
        else:
            sys.exit(f"Input not found: {key} (searched: {[str(p) for p in paths]})")
    return out


# ------------------------------------------------------------------ SPARC/CTW
def sparc_inversion(wav_path, cache_path):
    """SPARC inversion wav -> EMA (L,12) @ 50 Hz (with .npy cache)."""
    if cache_path.exists():
        print(f"[ctw] cache: {cache_path.name}")
        return np.load(cache_path)
    import torch
    from sparc.src_extractor import SourceExtractor
    from sparc.inversion import Inversion
    fx = SourceExtractor(device=_args.device)
    inv = Inversion(linear_model_path=str(linear_model_path()), device=_args.device)
    feats = fx([str(wav_path)])
    ema = inv._extract_ema(wavs=feats.get("wav"), outputs=feats).get("ema")
    ema = ema[0] if ema.ndim == 3 else ema
    np.save(cache_path, ema)
    return ema


def ctw_ref_to_tar(ref_ema, tar_ema):
    """CTW path -> for each ref frame (EMA timeline), (float) index in tar (MRI timeline).

    Taken from batch_ctw2video.apply_ctw_alignment('source_to_target'): mean
    of the target indices per source frame, then monotone interpolation over all
    the source frames.
    """
    from tslearn.metrics import ctw_path
    result = ctw_path(ref_ema, tar_ema)
    path = result[0] if isinstance(result, tuple) else result
    path = path.path_ if hasattr(path, "path_") else path
    idx_ref, idx_tar = np.asarray(path)[:, 0], np.asarray(path)[:, 1]

    # mean of the j for each i present in the path
    uniq_ref = np.unique(idx_ref)
    mean_tar = np.array([idx_tar[idx_ref == i].mean() for i in uniq_ref])
    # linear interpolation over all the ref frames (extended bounds)
    all_ref = np.arange(ref_ema.shape[0])
    mapped = np.interp(all_ref, uniq_ref, mean_tar)
    return np.clip(mapped, 0, tar_ema.shape[0] - 1)


def test_alignment(ref_ema, tar_ema, ref2tar):
    """Test of the inter-session EMA/MRI offset handling (cf. batch_estimEMA).

    Measures the temporal offset absorbed by the CTW (deviation from the
    identity mapping, shifts at sentence start/end) and the per-channel
    correlations between the EMA reference and the warped MRI target - with
    sign inversion if r < 0 (SPARC/USC-TIMIT axes opposed), as in the
    original programs.
    """
    # MRI trajectory warped onto the EMA timeline
    idx = np.clip(np.rint(ref2tar).astype(int), 0, tar_ema.shape[0] - 1)
    tar_warped = tar_ema[idx]
    L = min(len(ref_ema), len(tar_warped))
    r, t = ref_ema[:L], tar_warped[:L]

    corrs = []
    for c in range(r.shape[1]):
        rc = np.corrcoef(r[:, c], t[:, c])[0, 1]
        corrs.append(rc)
    corrs = np.nan_to_num(np.asarray(corrs), nan=0.0)
    # possible inversion of the negatively correlated channels (axis test)
    n_flipped = int((corrs < 0).sum())
    corrs_abs = np.abs(corrs)

    # absorbed offset: identity = mapping without realignment
    ident = np.arange(len(ref2tar))
    lag_start = ref2tar[0]                      # shift at sentence start
    lag_end = ref2tar[-1] - (len(ref2tar) - 1)  # shift at sentence end
    print(f"[test] inter-session shift absorbed by the CTW: "
          f"start {lag_start:+.0f} fr. ({lag_start/50:+.2f} s), "
          f"end {lag_end:+.0f} fr. ({lag_end/50:+.2f} s), "
          f"mean deviation from no-realignment {np.mean(np.abs(ref2tar - ident)):.1f} fr.")
    print(f"[test] correlations ref EMA vs warped MRI (12 channels, |r|): "
          f"mean {corrs_abs.mean():.3f}, max {corrs_abs.max():.3f}, "
          f"min {corrs_abs.min():.3f} ; inverted channels: {n_flipped}/12")
    return corrs_abs.mean()


# ------------------------------------------------------------------ measured EMA
def load_usctimit_channels(mat_path, cutoff=8.0):
    mat = scipy.io.loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    ema_key = [k for k in mat.keys() if not k.startswith("__")][0]
    st = mat[ema_key]
    channel_dict, srate = {}, None
    for i in range(len(st)):
        name = str(st[i].NAME)
        if name != 'AUDIO':
            srate = float(st[i].SRATE)
            sig = np.array(st[i].SIGNAL)[:, :2].astype(float)
            # Sentence-edge NaNs: per-column interpolation (cf.
            # interpolate_nans from the original pipeline) then filtering
            for c in range(sig.shape[1]):
                col = sig[:, c]
                nan = np.isnan(col)
                if nan.any() and (~nan).sum() > 1:
                    col[nan] = np.interp(np.flatnonzero(nan),
                                         np.flatnonzero(~nan), col[~nan])
                elif nan.all():
                    col[:] = 0.0
                sig[:, c] = col
            b, a = butter(2, cutoff / (srate / 2), btype='low')
            sig = filtfilt(b, a, sig, axis=0)
            channel_dict[name] = sig
    return channel_dict, srate


def load_pca_objects(filename):
    with open(filename, 'r') as f:
        pca_dict = json.load(f)
    pca_objects = {}
    for param, data in pca_dict.items():
        pca = PCA(n_components=2)
        pca.mean_ = np.array(data['mean'])
        pca.components_ = np.array(data['components'])
        pca.explained_variance_ = np.array(data['explained_variance'])
        pca_objects[param] = pca
    return pca_objects


def transform_with_pca(pca_obj, point, k=2):
    point = np.asarray(point)
    centered = point - pca_obj.mean_
    proj = pca_obj.components_ @ centered
    phase = np.arctan2(proj[1], proj[0])
    u = np.array([np.cos(phase), np.sin(phase)])
    scaled_u = u * np.sqrt(pca_obj.explained_variance_) * k
    return pca_obj.components_.T @ scaled_u + pca_obj.mean_


def extract_phoneme_labels_per_frame(trans_path, n_frames, srate):
    labels = [''] * n_frames
    with open(trans_path, 'r') as f:
        for row in csv.reader(f):
            if len(row) < 3:
                continue
            try:
                s, e = int(float(row[0]) * srate), min(int(float(row[1]) * srate), n_frames)
                for i in range(s, e):
                    labels[i] = row[2].strip()
            except ValueError:
                continue
    return labels


# ------------------------------------------------------------------ left panel (matplotlib)
def build_left_figure(channel_dict, pca_objects):
    """EMA figure: trajectories, PCA ellipses, moving points, phoneme (cf. animelaudio.py)."""
    fig, ax = plt.subplots(figsize=(8, 6), dpi=100)
    cmap = plt.get_cmap('tab10')
    for i, param in enumerate(NOMS):
        data = channel_dict[param]
        ax.plot(data[:, 0], data[:, 1], lw=0.5, color=cmap(i), alpha=0.8, label=param)
        pca = pca_objects[param]
        angle = np.degrees(np.arctan2(pca.components_[0, 1], pca.components_[0, 0]))
        ellipse = patches.Ellipse(pca.mean_,
                                  4 * np.sqrt(pca.explained_variance_[0]),
                                  4 * np.sqrt(pca.explained_variance_[1]),
                                  angle=angle, edgecolor='r', linestyle='--',
                                  fill=False, alpha=0.7)
        ax.add_patch(ellipse)

    lines_proj, lines_raw, texts = [], [], []
    for i in range(len(NOMS)):
        (lp,) = ax.plot([], [], 'o', color='red', markersize=9,
                        label='proj. PCA' if i == 0 else "")
        (lr,) = ax.plot([], [], 'o', color=cmap(i), markersize=4,
                        label='measured EMA' if i == 0 else "")
        txt = ax.text(0, 0, "", fontsize=14, color='black', ha='center', va='bottom')
        lines_proj.append(lp)
        lines_raw.append(lr)
        texts.append(txt)

    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.axis('equal')
    # caption (the legend): bottom left, compact — short title (sentence
    # identifier) to keep the original width, nothing elsewhere
    ax.legend(loc='lower left', fontsize=8,
              title=f"EMA {SPK} {_args.fname}", title_fontsize=9)
    fig.subplots_adjust(bottom=0.14)
    return fig, lines_proj, lines_raw, texts


# ------------------------------------------------------------------ right panel (opencv)
# Original recipe for mapping the EMA pellets onto the MRI (found in
# plot2irm4/5.py, calibrated for the 1400x600 composites: 800x600 figure +
# 600x600 MRI horizontally mirrored in x∈[800,1400], cf. associerIRM.py mirror_x).
# x_px = x_e*sx + ox ; y_px = y_e*sy + oy (absolute offsets of the 1400x600 composite;
# here we draw in the MRI panel only -> ox - 800).
RECIPE_TONGUE = {"sx": 3.5, "sy": -2.70, "ox": 1220, "oy": 103}   # TT, TD, TB
RECIPE_JAWLIP = {"sx": 2.5, "sy": -2.5, "ox": 1200, "oy": 100}    # JAW, UL, LL
LEFT_PANEL_W = 800   # width of the matplotlib figure (left panel)


def estimate_head_shift(frames, ref_frames):
    """Head translation in the frame (sequence vs reference), in panel px.

    Phase correlation between mean frames (mirrored, as displayed).
    The head does not occupy exactly the same place in the frame across
    sequences (speaker repositioning): the estimated translation corrects
    the recipe offsets. Returns (dx, dy, confidence).
    """
    def mean_gray(fs):
        acc = None
        for f in fs:
            g = cv2.flip(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), 1)
            acc = g.astype(np.float32) if acc is None else acc + g
        return ((acc / len(fs)) - np.mean(acc / len(fs))).astype(np.float32)

    a, b = mean_gray(ref_frames), mean_gray(frames)
    h, w = a.shape
    win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
    scale = 600.0 / h    # native -> 600 panel
    return dx * scale, dy * scale, float(resp)


def build_ema_to_frame_maps(shift=(0.0, 0.0)):
    """EMA(mm) -> MRI panel pixel maps: plot2irm recipe + head translation.

    shift: (dx, dy) in panel px (automatic registration); the manual
    fine-tunings per group (--dx-tongue etc.) are added afterwards.
    """
    dx, dy = shift
    recs = {
        'tongue': dict(RECIPE_TONGUE, dx=dx + _args.dx_tongue, dy=dy + _args.dy_tongue),
        'jawlip': dict(RECIPE_JAWLIP, dx=dx + _args.dx_jawlip, dy=dy + _args.dy_jawlip),
    }

    def make(rec):
        ox = rec["ox"] - LEFT_PANEL_W + rec["dx"]
        oy = rec["oy"] + rec["dy"]
        return lambda x, y: (int(round(x * rec["sx"] + ox)),
                             int(round(y * rec["sy"] + oy)))

    f_tongue = make(recs['tongue'])
    f_jawlip = make(recs['jawlip'])
    return {n: (f_tongue if n in ('TT', 'TD', 'TB') else f_jawlip) for n in NOMS}


def draw_ema_on_frame(frame, channel_dict, maps, idx, phoneme):
    """Draws the 6 sensors (index idx) + phoneme on the MRI frame (already resized).

    During silences (sil/sp labels from the .trans), the color of the pellets
    and their labels is strongly attenuated - pellets never erased
    (cf. plot2irm: sil_brightness/normal_brightness).
    """
    h, w = frame.shape[:2]
    label = (phoneme or "").strip().lower()
    is_silence = any(s in label for s in ('sil', 'sp'))
    brightness = _args.sil_brightness if is_silence else _args.normal_brightness
    for i, n in enumerate(NOMS):
        x_e, y_e = channel_dict[n][idx]
        px, py = maps[n](x_e, y_e)
        px = min(max(px, 2), w - 3)   # safety: pellet always inside the panel
        py = min(max(py, 2), h - 3)
        color = tuple(int(c * brightness) for c in COLORS_BGR[i])
        cv2.circle(frame, (px, py), 6, color, -1)
        # label to the right of the point, bounded within the image (shifted left if near the edge)
        lx = min(max(px + 8, 1), w - 30)
        ly = min(max(py - 6, 12), h - 4)
        cv2.putText(frame, n, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, color, 1, cv2.LINE_AA)
    if phoneme:
        cv2.putText(frame, f"/{phoneme}/", (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


# ------------------------------------------------------------------ assembly
def main():
    args = _args
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    inputs = resolve_inputs()
    print(f"[in ] EMA wav {inputs['ema_wav']}")
    print(f"[in ] IRM wav {inputs['mri_wav']}")
    print(f"[in ] IRM avi {inputs['mri_avi']} (25 Hz)")
    print(f"[in ] mat     {inputs['mat']}")

    # 1. SPARC + CTW (MRI -> EMA)
    ref_ema = sparc_inversion(inputs["ema_wav"], OUT_DIR / "sparc_ref_ema.npy")
    tar_ema = sparc_inversion(inputs["mri_wav"], OUT_DIR / "sparc_tar_ema.npy")
    print(f"[ctw] SPARC ref {ref_ema.shape} / target {tar_ema.shape} @ 50 Hz")
    ref2tar = ctw_ref_to_tar(ref_ema, tar_ema)
    np.save(OUT_DIR / "ctw_ref2tar.npy", ref2tar)
    # test of the inter-session offset handling (cf. batch_estimEMA)
    test_alignment(ref_ema, tar_ema, ref2tar)

    # 2. 25 Hz MRI video: check the frame rate, load the frames
    cap = cv2.VideoCapture(str(inputs["mri_avi"]))
    fps_in = cap.get(cv2.CAP_PROP_FPS)
    if abs(fps_in - 25.0) > 0.5:
        sys.exit(f"The MRI video must be at 25 Hz (avi_25Hz), not {fps_in:.2f} Hz: "
                 f"{inputs['mri_avi']}")
    vid_frames = []
    while True:
        ret, fr = cap.read()
        if not ret:
            break
        vid_frames.append(fr)
    cap.release()
    n_vid = len(vid_frames)
    print(f"[vid] {n_vid} MRI frames @ {fps_in:.1f} Hz")

    # 3. measured EMA (reference timeline ~100 Hz)
    channel_dict, srate = load_usctimit_channels(inputs["mat"])
    n_mat = len(channel_dict['TT'])
    phonemes = extract_phoneme_labels_per_frame(inputs["trans"], n_mat, srate)
    pca_file = Path(__file__).resolve().parent / f"pca_objects_{SPK.lower()}.json"
    pca_objects = load_pca_objects(pca_file)

    # pre-computed projected PCA points (ellipse)
    pts_proj = {n: np.array([transform_with_pca(pca_objects[n], pt, 2)
                             for pt in channel_dict[n]]) for n in NOMS}

    # 4. left figure + right panel maps (plot2irm recipe + head registration)
    fig, lines_proj, lines_raw, texts = build_left_figure(channel_dict, pca_objects)
    frame_h = 600

    shift = (0.0, 0.0)
    if not args.no_autoshift:
        ref_avi = (Path(args.ref_avi) if args.ref_avi
                   else Path(__file__).resolve().parents[1] / "tests" / "usctimit_mri_f1_001_005.avi")
        if ref_avi.exists() and ref_avi != inputs["mri_avi"]:
            cap_r = cv2.VideoCapture(str(ref_avi))
            ref_frames = []
            while True:
                ret, f = cap_r.read()
                if not ret:
                    break
                ref_frames.append(f)
            cap_r.release()
            if ref_frames:
                shift = estimate_head_shift(vid_frames, ref_frames)
                print(f"[rec] head translation (vs {ref_avi.stem}): "
                      f"({shift[0]:+.0f}, {shift[1]:+.0f}) panel px, "
                      f"confidence {shift[2]:.2f}")
                shift = (shift[0], shift[1])
        else:
            print("[rec] reference video unavailable or identical: no registration")
    side = build_ema_to_frame_maps(shift)

    # common timeline: n_mat frames @ srate rendered at fps_out => slowdown = srate/fps_out
    effective_slowdown = srate / args.fps_out
    print(f"[out] effective slowdown x{effective_slowdown:.2f} "
          f"({n_mat} frames @ {srate:.2f} Hz -> {args.fps_out:.0f} fps)")

    def video_frame_at(mat_idx):
        """Warped MRI: mat_idx -> t -> SPARC ref frame -> CTW -> MRI index -> video frame (interp.)."""
        t = mat_idx / srate                      # seconds on the EMA timeline
        r = t * 50.0                             # SPARC ref index (50 Hz)
        j = np.interp(r, np.arange(len(ref2tar)), ref2tar)  # -> MRI index (50 Hz)
        vf = j * (fps_in / 50.0)                 # -> 25 Hz video frame
        vf = float(np.clip(vf, 0, n_vid - 1))
        k0, k1 = int(np.floor(vf)), int(np.ceil(vf))
        if k0 == k1:
            return vid_frames[k0].copy()
        alpha = vf - k0
        return cv2.addWeighted(vid_frames[k0], 1 - alpha, vid_frames[k1], alpha, 0)

    # 5. composite AVI rendering
    avi_out = OUT_DIR / f"{STEM}_ema_irm.avi"
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    writer = None
    canvas = FigureCanvasAgg(fig)
    for f in range(n_mat):
        # left panel slowed down: index = f (each ~100 Hz frame shown
        # srate/fps_out times -> x4 slowdown at 25 fps)
        idx = f % n_mat
        for i, n in enumerate(NOMS):
            xp, yp = pts_proj[n][idx]
            lines_proj[i].set_data([xp], [yp])
            lines_raw[i].set_data([channel_dict[n][idx, 0]], [channel_dict[n][idx, 1]])
            texts[i].set_position((xp, yp + 1.5))
            texts[i].set_text(phonemes[idx] if n == 'TT' else "")

        canvas.draw()
        img = np.frombuffer(canvas.buffer_rgba(), dtype='uint8').reshape(
            fig.canvas.get_width_height()[::-1] + (4,))[:, :, :3].copy()

        # right panel: warped MRI, horizontal mirror (original recipe:
        # head toward the right in the composite) + projected EMA
        frm = cv2.resize(video_frame_at(f), (frame_h, frame_h),
                         interpolation=cv2.INTER_CUBIC)
        frm = cv2.flip(frm, 1)
        draw_ema_on_frame(frm, channel_dict, side, idx, phonemes[idx])

        if writer is None:
            h_img = img.shape[0]
            writer = cv2.VideoWriter(str(avi_out), fourcc, args.fps_out,
                                     (img.shape[1] + frm.shape[1], h_img))
        writer.write(cv2.cvtColor(np.hstack([img, cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)]),
                                  cv2.COLOR_RGB2BGR))
        if f % 250 == 0:
            print(f"  frame {f}/{n_mat}  t={f/srate:5.2f}s")
    writer.release()
    plt.close(fig)
    print(f"[avi] {avi_out}")

    # 6. soundtrack: slowed EMA audio (phase vocoder) + MP4 mux
    import librosa
    import soundfile as sf
    import subprocess

    slow_wav = OUT_DIR / "audio_ema_slow.wav"
    y, sr = librosa.load(str(inputs["ema_wav"]), sr=None)
    D = librosa.stft(y)
    D_slow = librosa.phase_vocoder(D, rate=1 / args.slowdown, hop_length=512)
    y_slow = librosa.istft(D_slow, hop_length=512)
    # normalization: the source EMA wavs are low (peak ~-21 dB over
    # the whole corpus) -> raise the soundtrack to ~-1 dB peak
    peak = np.max(np.abs(y_slow))
    if peak > 0:
        y_slow = y_slow * (0.89 / peak)
    sf.write(str(slow_wav), y_slow, sr)
    print(f"[snd] audio slowed x{args.slowdown:g}: {slow_wav}")

    mp4_out = OUT_DIR / f"{STEM}_ema_irm.mp4"
    # direct ffmpeg mux (more compatible with players than moviepy):
    # H.264 yuv420p + AAC 44100 Hz stereo, faststart
    from common.usc import find_ffmpeg
    cmd = [find_ffmpeg(), "-y", "-v", "error",
           "-i", str(avi_out), "-i", str(slow_wav),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
           "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
           "-movflags", "+faststart", "-shortest", str(mp4_out)]
    subprocess.run(cmd, check=True)
    print(f"[out] {mp4_out}")


if __name__ == "__main__":
    main()
