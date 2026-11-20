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
    python usc_tools/render/video_ema_irm.py                   # tests/, F1 001_005, x4
    python -m usc_tools.render.video_ema_irm --speaker F1 --fname 006_010 \
        --usc-timit-root /path/OneDrive_1_16-06-2025           # full corpus

Reusable pieces: usc_tools.inversion.api.sparc_inversion,
usc_tools.align.ctw (ctw_ref_to_tar, test_alignment),
usc_tools.io.ema (readers), usc_tools.render.recipe (dots recipe,
head registration, PCA objects).
"""
import sys
import argparse
from pathlib import Path

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.usc import add_repo_to_path, outputs_dir, usc_dir

add_repo_to_path()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.backends.backend_agg import FigureCanvasAgg

from usc_tools.inversion.api import sparc_inversion
from usc_tools.align.ctw import ctw_ref_to_tar, test_alignment
from usc_tools.io.ema import (extract_phoneme_labels_per_frame,
                              load_usctimit_channels)
from usc_tools.render.recipe import (SENSOR_NAMES,
                                     build_ema_to_frame_maps,
                                     draw_ema_on_frame, estimate_head_shift,
                                     load_pca_objects, transform_with_pca)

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
_parser.add_argument("--diagnostic", action="store_true",
                     help="Offset/correlation diagnostic only (no render): "
                          "CTW between two SPARC .npy trajectories + "
                          "test_alignment; files via --ref-npy/--tar-npy "
                          "or file pickers when omitted")
_parser.add_argument("--ref-npy", default=None,
                     help="Diagnostic: reference EMA .npy (L, 12) @ 50 Hz")
_parser.add_argument("--tar-npy", default=None,
                     help="Diagnostic: target (MRI) EMA .npy (L, 12) @ 50 Hz")
_args, _ = _parser.parse_known_args()

SPK = _args.speaker.upper()
STEM = f"usctimit_ema_{SPK.lower()}_{_args.fname}"
MRI_STEM = f"usctimit_mri_{SPK.lower()}_{_args.fname}"
OUT_DIR = outputs_dir(_args.outputs_dir) / "video_ema_irm" / STEM


# ------------------------------------------------------------------ inputs
def resolve_inputs():
    """Looks for each input in tests/ then in the USC-TIMIT corpus."""
    repo = Path(__file__).resolve().parents[2]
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


# ------------------------------------------------------------------ measured EMA (left panel)
def build_left_figure(channel_dict, pca_objects):
    """EMA figure: trajectories, PCA ellipses, moving points, phoneme (cf. animelaudio.py)."""
    fig, ax = plt.subplots(figsize=(8, 6), dpi=100)
    cmap = plt.get_cmap('tab10')
    for i, param in enumerate(SENSOR_NAMES):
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
    for i in range(len(SENSOR_NAMES)):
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
# The EMA(mm) -> MRI panel px recipe, the head registration and the pellet
# drawing live in usc_tools/render/recipe.py (RECIPE_TONGUE / RECIPE_JAWLIP,
# estimate_head_shift, build_ema_to_frame_maps, draw_ema_on_frame).


# ------------------------------------------------------------------ assembly
def diagnostic_main(args):
    """Offset + correlation diagnostic (ctw.test_alignment) on two .npy.

    Same computation as steps 1-2 of the render (ctw_ref_to_tar +
    test_alignment), without any video: --ref-npy/--tar-npy or, when
    omitted, file pickers (usc_tools.gui menu mode).
    """
    ref_path, tar_path = args.ref_npy, args.tar_npy
    if ref_path is None or tar_path is None:
        from usc_tools import gui
        if ref_path is None:
            ref_path = gui.pick_file_or_exit(
                "Reference EMA trajectory (.npy, SPARC output)", kind="npy")
        if tar_path is None:
            tar_path = gui.pick_file_or_exit(
                "Target (MRI session) EMA trajectory (.npy)", kind="npy")
    ref_ema = np.load(ref_path)
    tar_ema = np.load(tar_path)
    print(f"[diag] ref {ref_ema.shape} / tar {tar_ema.shape} @ 50 Hz")
    ref2tar = ctw_ref_to_tar(ref_ema, tar_ema)
    mean_abs_r = test_alignment(ref_ema, tar_ema, ref2tar)

    out_dir = outputs_dir(args.outputs_dir) / "video_ema_irm" / "diagnostic"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"{Path(ref_path).stem}_ref2tar.npy", ref2tar)
    ident = np.arange(len(ref2tar))
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(ident, ref2tar, lw=1.5, label="CTW mapping")
    ax.plot(ident, ident, "k--", alpha=0.5, label="no realignment")
    ax.set_xlabel("reference frame (EMA session, 50 Hz)")
    ax.set_ylabel("target frame (MRI session, 50 Hz)")
    ax.set_title(f"{Path(ref_path).stem} vs {Path(tar_path).stem} — "
                 f"mean |r| {mean_abs_r:.3f}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / f"{Path(ref_path).stem}_mapping.png", dpi=110)
    print(f"[diag] mapping figure + .npy saved in {out_dir}")
    return 0


def main():
    args = _args
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    inputs = resolve_inputs()
    print(f"[in ] EMA wav {inputs['ema_wav']}")
    print(f"[in ] IRM wav {inputs['mri_wav']}")
    print(f"[in ] IRM avi {inputs['mri_avi']} (25 Hz)")
    print(f"[in ] mat     {inputs['mat']}")

    # 1. SPARC + CTW (MRI -> EMA)
    ref_ema = sparc_inversion(inputs["ema_wav"], OUT_DIR / "sparc_ref_ema.npy",
                              device=args.device)
    tar_ema = sparc_inversion(inputs["mri_wav"], OUT_DIR / "sparc_tar_ema.npy",
                              device=args.device)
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
                             for pt in channel_dict[n]]) for n in SENSOR_NAMES}

    # 4. left figure + right panel maps (plot2irm recipe + head registration)
    fig, lines_proj, lines_raw, texts = build_left_figure(channel_dict, pca_objects)
    frame_h = 600

    shift = (0.0, 0.0)
    if not args.no_autoshift:
        ref_avi = (Path(args.ref_avi) if args.ref_avi
                   else Path(__file__).resolve().parents[2] / "tests" / "usctimit_mri_f1_001_005.avi")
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
    side = build_ema_to_frame_maps(shift,
                                   dx_tongue=args.dx_tongue, dy_tongue=args.dy_tongue,
                                   dx_jawlip=args.dx_jawlip, dy_jawlip=args.dy_jawlip)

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
        for i, n in enumerate(SENSOR_NAMES):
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
        draw_ema_on_frame(frm, channel_dict, side, idx, phonemes[idx],
                          sil_brightness=args.sil_brightness,
                          normal_brightness=args.normal_brightness)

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
    if _args.diagnostic:
        sys.exit(diagnostic_main(_args))
    main()
