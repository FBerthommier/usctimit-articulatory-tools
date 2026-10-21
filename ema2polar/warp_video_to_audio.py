#!/usr/bin/env python3
"""
warp_video_to_audio.py
Warp (déforme temporellement) une vidéo pour que sa piste audio colle à une référence.
Usage :
    python warp_video_to_audio.py input_video.mp4 ref_audio.wav output_video.mp4
"""

import subprocess, sys, os, json, tempfile
from pathlib import Path
import numpy as np
import librosa
from scipy.spatial.distance import cdist
from scipy.interpolate import interp1d
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.usc import find_ffmpeg

# ---------- CONFIG ----------
SR = 22050              # fréquence d’échantillonnage commune
CHROMA_HOP = 512        # hop_length pour les chroma
SMOOTH_SIGMA = 9        # lissage du chemin DTW
try:
    FFMPEG = find_ffmpeg()   # $FFMPEG_PATH / PATH (voir common/usc.py)
except FileNotFoundError:
    FFMPEG = "ffmpeg"
# ----------------------------

def extract_audio(video_path, out_wav):
    """Extrait la piste audio d’une vidéo vers un wav 1 canal / 22050 Hz."""
    cmd = [FFMPEG, "-y", "-i", video_path,
           "-ac", "1", "-ar", str(SR), "-loglevel", "error", out_wav]
    subprocess.check_call(cmd)

def compute_chroma(path):
    y, _ = librosa.load(path, sr=SR)
    chroma = librosa.feature.chroma_stft(y=y, sr=SR, hop_length=CHROMA_HOP)
    # normalisation par colonne (frame)
    chroma /= (chroma.max(axis=0, keepdims=True) + 1e-8)
    return chroma.T  # (frames, 12)

def dtw_path(x, y):
    """Chemin DTW simple (programmation dynamique) entre deux matrices."""
    dist = cdist(x, y, metric="cosine")
    N, M = dist.shape
    acc = np.zeros((N+1, M+1))
    acc[0, 1:] = np.inf
    acc[1:, 0] = np.inf
    acc[1:, 1:] = dist
    for i in range(1, N+1):
        for j in range(1, M+1):
            acc[i, j] += min(acc[i-1, j], acc[i, j-1], acc[i-1, j-1])
    # backtrack
    path = []
    i, j = N, M
    while i > 0 and j > 0:
        path.append((i-1, j-1))
        dirs = np.argmin([acc[i-1, j-1], acc[i-1, j], acc[i, j-1]])
        if dirs == 0: i -= 1; j -= 1
        elif dirs == 1: i -= 1
        else: j -= 1
    path.reverse()
    return np.array(path)  # (len, 2)

def smooth_dtw(path, sigma):
    """Lissage gaussien du chemin."""
    from scipy.ndimage import gaussian_filter1d
    x = gaussian_filter1d(path[:, 0].astype(float), sigma=sigma)
    y = gaussian_filter1d(path[:, 1].astype(float), sigma=sigma)
    return np.column_stack([x, y])

def create_time_map(dtw_path, fps_in, fps_out, n_frames_in):
    """Renvoie une fonction t_out → t_in (en secondes)."""
    hop_sec = CHROMA_HOP / SR
    ref_sec = dtw_path[:, 1] * hop_sec   # temps dans la référence
    src_sec = dtw_path[:, 0] * hop_sec   # temps dans la vidéo source
    # Interpolation monotone
    f = interp1d(ref_sec, src_sec, kind='linear',
                 bounds_error=False, fill_value=(src_sec[0], src_sec[-1]))
    # On échantillonne sur chaque frame de sortie
    out_dur = ref_sec[-1]
    n_out = int(np.round(out_dur * fps_out))
    out_times = np.arange(n_out) / fps_out
    in_times = f(out_times)
    return in_times  # array(n_out,)

def write_time_map_file(time_map, path):
    """Crée un fichier texte frame-by-frame pour minterpolate."""
    with open(path, "w") as f:
        for t in time_map:
            f.write(f"{t:.6f}\n")

def warp_video(input_vid, time_map_txt, fps_out, output_vid):
    """Warp la vidéo via le filtre vid stab / minterpolate."""
    # On récupère le fps et le nombre de frames
    probe = subprocess.check_output([
        FFMPEG, "-i", input_vid, "-hide_banner"
    ], stderr=subprocess.STDOUT).decode()
    for line in probe.splitlines():
        if "Stream" in line and "Video" in line:
            fps_str = line.split(",")[-2].strip()
            break
    else:
        raise RuntimeError("Impossible de lire le fps d’entrée.")
    # Conversion fps_str → float (e.g. "30 fps" ou "30000/1001")
    if "/" in fps_str:
        num, den = map(float, fps_str.split("/"))
        fps_in = num / den
    else:
        fps_in = float(fps_str.split()[0])

    cmd = [
        FFMPEG, "-y",
        "-i", input_vid,
        "-filter_complex",
        f"setpts=N/FRAME_RATE/TB, "
        f"minterpolate=mi_mode=mci:me_mode=obmc:mc_mode=aobmc:me=epzs:mb_size=16:vsbmc=1:fps={fps_out}:ts={time_map_txt}",
        "-map", "0:v:0",
        "-map", "-0:a",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        output_vid
    ]
    subprocess.check_call(cmd)

def replace_audio_with_ref(video_warped, ref_audio, final_out):
    """Remplace l’audio de la vidéo warped par l’audio de référence."""
    cmd = [
        FFMPEG, "-y",
        "-i", video_warped,
        "-i", ref_audio,
        "-c:v", "copy",
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-shortest",
        final_out
    ]
    subprocess.check_call(cmd)

def main():
    import sys
    import argparse
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common.usc import usc_dir

    _p = argparse.ArgumentParser(
        description="Warping simple d'une vidéo IRM sur un audio de référence (DTW chroma).")
    _p.add_argument("--usc-timit-root", default=None)
    _p.add_argument("--speaker", default="F1")
    _p.add_argument("--stem", default="usctimit_mri_f1_001_005",
                    help="Préfixe des fichiers (vidéo avi_withaudio + audio EMA homologue)")
    _p.add_argument("--input-video", default=None,
                    help="Chemin direct de la vidéo (surcharge --stem/base USC-TIMIT)")
    _p.add_argument("--ref-audio", default=None,
                    help="Chemin direct de l'audio de référence (surcharge)")
    _p.add_argument("--output-video", default="testvideowarp.avi")
    _p.add_argument("--fps-out", type=float, default=23.18)
    _a, _ = _p.parse_known_args()

    if _a.input_video and _a.ref_audio:
        input_video, ref_audio = _a.input_video, _a.ref_audio
    else:
        input_video = usc_dir("mri_avi_audio", speaker=_a.speaker, cli_root=_a.usc_timit_root) / f"{_a.stem}_withaudio.avi"
        ref_audio = usc_dir("ema_wav", speaker=_a.speaker, cli_root=_a.usc_timit_root) / f"{_a.stem.replace('mri', 'ema')}.wav"
    output_video = _a.output_video
    fps_out = _a.fps_out

    with tempfile.TemporaryDirectory() as tmp:
        print("Extraction audio…")
        src_wav = os.path.join(tmp, "src.wav")
        extract_audio(input_video, src_wav)

        print("Calcul des chroma…")
        chroma_src = compute_chroma(src_wav)
        chroma_ref = compute_chroma(ref_audio)

        print("Alignement DTW…")
        path = dtw_path(chroma_src, chroma_ref)
        path = smooth_dtw(path, SMOOTH_SIGMA)

        print("Création du time-map…")
        time_map = create_time_map(path, fps_in=None, fps_out=fps_out,
                                   n_frames_in=None)
        time_map_txt = os.path.join(tmp, "timestamps.txt")
        write_time_map_file(time_map, time_map_txt)

        print("Warping vidéo…")
        warped_no_audio = os.path.join(tmp, "warped_no_audio.mp4")
        warp_video(input_video, time_map_txt, fps_out, warped_no_audio)

        print("Injection de l’audio de référence…")
        replace_audio_with_ref(warped_no_audio, ref_audio, output_video)

    print("Fini ! Vidéo warpée :", output_video)

if __name__ == "__main__":
    main()
