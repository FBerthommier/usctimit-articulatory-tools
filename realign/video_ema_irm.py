# -*- coding: utf-8 -*-
"""Vidéo composite EMA/IRM réalignée par CTW (via SPARC) — MP4 avec bande son.

Pipeline (une phrase, par défaut usctimit f1_001_005 depuis tests/) :

  1. Inversion SPARC des wav des sessions EMA (référence) et IRM (cible)
     -> trajectoires EMA estimées 12 canaux @ 50 Hz ;
  2. CTW (tslearn) entre les deux estimations : la timeline IRM est warpée
     sur la timeline EMA (réalignement IRM -> EMA, cf. batch_ctw2video.py) ;
  3. Vidéo composite ralentie (`--slowdown`, défaut 4) :
       - panneau gauche : EMA mesurés (.mat) + ellipses PCA + point projeté
         (pca_objects_<spk>.json, cf. animelaudio.py) + phonème courant ;
       - panneau droite : frame IRM (avi_25Hz uniquement, jamais 23.x Hz)
         warpée sur la timeline EMA, avec les 6 capteurs EMA projetés ;
  4. Bande son : audio de la session EMA ralenti du même facteur
     (phase vocoder) -> MP4 libx264 + AAC.

Sorties dans <outputs>/video_ema_irm/<stem>/ : chemin CTW (.npy), AVI muet,
audio ralenti (.wav), MP4 final.

Exemples :
    python realign/video_ema_irm.py                       # tests/, F1 001_005, x4
    python realign/video_ema_irm.py --speaker F1 --fname 006_010 \
        --usc-timit-root /chemin/OneDrive_1_16-06-2025    # base complète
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
_parser.add_argument("--fname", default="001_005", help="Suffixe de phrase (ex. 001_005)")
_parser.add_argument("--slowdown", type=float, default=4.0, help="Facteur de ralentissement (défaut 4)")
_parser.add_argument("--outputs-dir", default=None)
_parser.add_argument("--device", default="cpu")
_parser.add_argument("--fps-out", type=float, default=25.0,
                     help="FPS de sortie ; les données ~100 Hz sont rendues à fps_out "
                          "(x4 -> ralenti 4). La vidéo IRM est interpolée en conséquence.")
_parser.add_argument("--ref-avi", default=None,
                     help="Vidéo IRM de référence pour le recalage de la tête "
                          "(défaut : tests/usctimit_mri_f1_001_005.avi)")
_parser.add_argument("--no-autoshift", action="store_true",
                     help="Désactiver le recalage automatique de la translation de tête")
_parser.add_argument("--dx-tongue", type=float, default=0.0, help="Raffinage manuel px (panneau 600), langue")
_parser.add_argument("--dy-tongue", type=float, default=0.0, help="Raffinage manuel px (panneau 600), langue")
_parser.add_argument("--dx-jawlip", type=float, default=0.0, help="Raffinage manuel px (panneau 600), lèvres/mâchoire")
_parser.add_argument("--dy-jawlip", type=float, default=0.0, help="Raffinage manuel px (panneau 600), lèvres/mâchoire")
_parser.add_argument("--sil-brightness", type=float, default=0.25,
                     help="Luminance des pastilles pendant les silences (sil/sp) : "
                          "couleur fortement atténuée sans effacer la pastille "
                          "(défaut 0.25 ; 0.0 = invisibles ; 1.0 = désactiver)")
_parser.add_argument("--normal-brightness", type=float, default=1.0,
                     help="Luminance des pastilles hors silence (défaut 1.0)")
_parser.add_argument("--contours", action="store_true",
                     help="Superposer les contours à champs récepteurs (langue/lèvres/"
                          "mâchoire, cf. ema_fields.py + AUDIT_PROJECTION_EMA_IRM.md) ; "
                          "sorties suffixées _contours (anciennes vidéos conservées)")
_args, _parser = _parser.parse_known_args()

SPK = _args.speaker.upper()
STEM = f"usctimit_ema_{SPK.lower()}_{_args.fname}"
MRI_STEM = f"usctimit_mri_{SPK.lower()}_{_args.fname}"
OUT_DIR = outputs_dir(_args.outputs_dir) / "video_ema_irm" / STEM
NOMS = ['TT', 'TD', 'TB', 'JAW', 'UL', 'LL']
COLORS_BGR = [(0, 0, 255), (0, 255, 0), (255, 0, 0),
              (0, 255, 255), (255, 0, 255), (255, 255, 0)]  # ordre NOMS


# ------------------------------------------------------------------ entrées
def resolve_inputs():
    """Cherche chaque entrée dans tests/ puis dans la base USC-TIMIT."""
    repo = Path(__file__).resolve().parents[1]
    tests = repo / "tests"
    cands = {
        "ema_wav": [tests / f"{STEM}.wav", usc_dir("ema_wav", SPK, _args.usc_timit_root) / f"{STEM}.wav"],
        "mri_wav": [tests / f"{MRI_STEM}.wav", usc_dir("mri_wav", SPK, _args.usc_timit_root) / f"{MRI_STEM}.wav"],
        "mat": [tests / f"{STEM}.mat", usc_dir("mat", SPK, _args.usc_timit_root) / f"{STEM}.mat"],
        "trans": [tests / f"{STEM}.trans", usc_dir("trans", SPK, _args.usc_timit_root) / f"{STEM}.trans"],
        # IRM : avi_25Hz uniquement (25 images/s) — jamais les avi_withaudio à 23.x Hz
        "mri_avi": [tests / f"{MRI_STEM}.avi", usc_dir("mri_avi", SPK, _args.usc_timit_root) / f"{MRI_STEM}.avi"],
    }
    out = {}
    for key, paths in cands.items():
        for p in paths:
            if p.exists():
                out[key] = p
                break
        else:
            sys.exit(f"Entrée introuvable : {key} (recherché : {[str(p) for p in paths]})")
    return out


# ------------------------------------------------------------------ SPARC/CTW
def sparc_inversion(wav_path, cache_path):
    """Inversion SPARC wav -> EMA (L,12) @ 50 Hz (avec cache .npy)."""
    if cache_path.exists():
        print(f"[ctw] cache : {cache_path.name}")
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
    """Chemin CTW -> pour chaque frame de ref (timeline EMA), index (float) dans tar (timeline IRM).

    Repris de batch_ctw2video.apply_ctw_alignment('source_to_target') : moyenne
    des index cibles par frame source, puis interpolation monotone sur toutes
    les frames source.
    """
    from tslearn.metrics import ctw_path
    result = ctw_path(ref_ema, tar_ema)
    path = result[0] if isinstance(result, tuple) else result
    path = path.path_ if hasattr(path, "path_") else path
    idx_ref, idx_tar = np.asarray(path)[:, 0], np.asarray(path)[:, 1]

    # moyenne des j pour chaque i présent dans le chemin
    uniq_ref = np.unique(idx_ref)
    mean_tar = np.array([idx_tar[idx_ref == i].mean() for i in uniq_ref])
    # interpolation linéaire sur toutes les frames de ref (bornes étendues)
    all_ref = np.arange(ref_ema.shape[0])
    mapped = np.interp(all_ref, uniq_ref, mean_tar)
    return np.clip(mapped, 0, tar_ema.shape[0] - 1)


def test_alignment(ref_ema, tar_ema, ref2tar):
    """Test de prise en compte du décalage inter-sessions EMA/IRM (cf. batch_estimEMA).

    Mesure l'offset temporel absorbé par la CTW (écart au mapping identité,
    décalages en début/fin de phrase) et les corrélations par canal entre la
    référence EMA et la cible IRM warpée — avec inversion de signe si r < 0
    (axes SPARC/USC-TIMIT opposés), comme dans les programmes d'origine.
    """
    # trajectoire IRM warpée sur la timeline EMA
    idx = np.clip(np.rint(ref2tar).astype(int), 0, tar_ema.shape[0] - 1)
    tar_warped = tar_ema[idx]
    L = min(len(ref_ema), len(tar_warped))
    r, t = ref_ema[:L], tar_warped[:L]

    corrs = []
    for c in range(r.shape[1]):
        rc = np.corrcoef(r[:, c], t[:, c])[0, 1]
        corrs.append(rc)
    corrs = np.nan_to_num(np.asarray(corrs), nan=0.0)
    # inversion éventuelle des canaux à corrélation négative (test d'axes)
    n_flipped = int((corrs < 0).sum())
    corrs_abs = np.abs(corrs)

    # offset absorbé : identité = mapping sans réalignement
    ident = np.arange(len(ref2tar))
    lag_start = ref2tar[0]                      # décalage en début de phrase
    lag_end = ref2tar[-1] - (len(ref2tar) - 1)  # décalage en fin de phrase
    print(f"[test] décalage inter-sessions absorbé par la CTW : "
          f"début {lag_start:+.0f} tr. ({lag_start/50:+.2f} s), "
          f"fin {lag_end:+.0f} tr. ({lag_end/50:+.2f} s), "
          f"écart moyen au non-réalignement {np.mean(np.abs(ref2tar - ident)):.1f} tr.")
    print(f"[test] corrélations EMA réf vs IRM warpée (12 canaux, |r|) : "
          f"moyenne {corrs_abs.mean():.3f}, max {corrs_abs.max():.3f}, "
          f"min {corrs_abs.min():.3f} ; canaux inversés : {n_flipped}/12")
    return corrs_abs.mean()


# ------------------------------------------------------------------ EMA mesurés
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
            # NaN de bords de phrase : interpolation par colonne (cf.
            # interpolate_nans du pipeline d'origine) puis filtrage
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


# ------------------------------------------------------------------ panneau gauche (matplotlib)
def build_left_figure(channel_dict, pca_objects):
    """Figure EMA : trajectoires, ellipses PCA, points mobiles, phonème (cf. animelaudio.py)."""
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
                        label='EMA mesuré' if i == 0 else "")
        txt = ax.text(0, 0, "", fontsize=14, color='black', ha='center', va='bottom')
        lines_proj.append(lp)
        lines_raw.append(lr)
        texts.append(txt)

    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.axis('equal')
    # caption (la légende) : en bas à gauche, compact — titre court (identifiant
    # de la phrase) pour conserver la largeur d'origine, rien ailleurs
    ax.legend(loc='lower left', fontsize=8,
              title=f"EMA {SPK} {_args.fname}", title_fontsize=9)
    fig.subplots_adjust(bottom=0.14)
    return fig, lines_proj, lines_raw, texts


# ------------------------------------------------------------------ panneau droit (opencv)
# Recette d'origine du recadrage des pastilles EMA sur l'IRM (retrouvée dans
# plot2irm4/5.py, calibrée pour les composites 1400x600 : figure 800x600 +
# IRM 600x600 miroir horizontal en x∈[800,1400], cf. associerIRM.py mirror_x).
# x_px = x_e*sx + ox ; y_px = y_e*sy + oy (offsets absolus du composite 1400x600 ;
# ici on dessine dans le panneau IRM seul -> ox - 800).
RECIPE_TONGUE = {"sx": 3.5, "sy": -2.70, "ox": 1220, "oy": 103}   # TT, TD, TB
RECIPE_JAWLIP = {"sx": 2.5, "sy": -2.5, "ox": 1200, "oy": 100}    # JAW, UL, LL
LEFT_PANEL_W = 800   # largeur de la figure matplotlib (panneau gauche)


def estimate_head_shift(frames, ref_frames):
    """Translation de la tête dans le cadre (séquence vs référence), en px du panneau.

    Corrélation de phase entre frames moyennes (en miroir, comme à l'affichage).
    La tête n'occupe pas exactement la même place dans le cadre selon les
    séquences (repositionnement du locuteur) : la translation estimée vient
    corriger les offsets de la recette. Retourne (dx, dy, confiance).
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
    scale = 600.0 / h    # natif -> panneau 600
    return dx * scale, dy * scale, float(resp)


def build_ema_to_frame_maps(shift=(0.0, 0.0)):
    """Maps EMA(mm) -> pixels du panneau IRM : recette plot2irm + translation de tête.

    shift : (dx, dy) en px du panneau (recalage automatique) ; les raffinages
    manuels par groupe (--dx-tongue etc.) s'ajoutent ensuite.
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
    """Dessine les 6 capteurs (index idx) + phonème sur la frame IRM (déjà redimensionnée).

    Pendant les silences (labels sil/sp du .trans), la couleur des pastilles et
    de leurs étiquettes est fortement atténuée — pastilles jamais effacées
    (cf. plot2irm : sil_brightness/normal_brightness).
    """
    h, w = frame.shape[:2]
    label = (phoneme or "").strip().lower()
    is_silence = any(s in label for s in ('sil', 'sp'))
    brightness = _args.sil_brightness if is_silence else _args.normal_brightness
    for i, n in enumerate(NOMS):
        x_e, y_e = channel_dict[n][idx]
        px, py = maps[n](x_e, y_e)
        px = min(max(px, 2), w - 3)   # sécurité : pastille toujours dans le panneau
        py = min(max(py, 2), h - 3)
        color = tuple(int(c * brightness) for c in COLORS_BGR[i])
        cv2.circle(frame, (px, py), 6, color, -1)
        # label à droite du point, borné dans l'image (décalé vers la gauche si près du bord)
        lx = min(max(px + 8, 1), w - 30)
        ly = min(max(py - 6, 12), h - 4)
        cv2.putText(frame, n, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, color, 1, cv2.LINE_AA)
    if phoneme:
        cv2.putText(frame, f"/{phoneme}/", (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


# couleurs des contours (BGR) — même code que la démo ema_fields.py
CONTOUR_STYLES = {"tongue": (0, 0, 255), "lips": (255, 0, 255), "jaw": (255, 255, 0)}


def _silence_brightness(phoneme):
    label = (phoneme or "").strip().lower()
    if any(s in label for s in ('sil', 'sp')):
        return _args.sil_brightness
    return _args.normal_brightness


def draw_contours_on_frame(frame, contours, idx, mmap, phoneme):
    """Dessine les contours à champs récepteurs (mm) sur la frame (panneau IRM).

    Atténuation pendant les silences identique aux pastilles.
    """
    brightness = _silence_brightness(phoneme)
    for struct, color in CONTOUR_STYLES.items():
        pts = contours[struct][idx]
        px = np.array([mmap(x, y) for x, y in pts], dtype=np.int32)
        c = tuple(int(v * brightness) for v in color)
        cv2.polylines(frame, [px], isClosed=False, color=c, thickness=2, lineType=cv2.LINE_AA)
    return frame


# ------------------------------------------------------------------ assemblage
def main():
    args = _args
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    inputs = resolve_inputs()
    print(f"[in ] EMA wav {inputs['ema_wav']}")
    print(f"[in ] IRM wav {inputs['mri_wav']}")
    print(f"[in ] IRM avi {inputs['mri_avi']} (25 Hz)")
    print(f"[in ] mat     {inputs['mat']}")

    # 1. SPARC + CTW (IRM -> EMA)
    ref_ema = sparc_inversion(inputs["ema_wav"], OUT_DIR / "sparc_ref_ema.npy")
    tar_ema = sparc_inversion(inputs["mri_wav"], OUT_DIR / "sparc_tar_ema.npy")
    print(f"[ctw] SPARC réf {ref_ema.shape} / cible {tar_ema.shape} @ 50 Hz")
    ref2tar = ctw_ref_to_tar(ref_ema, tar_ema)
    np.save(OUT_DIR / "ctw_ref2tar.npy", ref2tar)
    # test de prise en compte du décalage inter-sessions (cf. batch_estimEMA)
    test_alignment(ref_ema, tar_ema, ref2tar)

    # 2. vidéo IRM 25 Hz : vérifier la cadence, charger les frames
    cap = cv2.VideoCapture(str(inputs["mri_avi"]))
    fps_in = cap.get(cv2.CAP_PROP_FPS)
    if abs(fps_in - 25.0) > 0.5:
        sys.exit(f"La vidéo IRM doit être à 25 Hz (avi_25Hz), pas {fps_in:.2f} Hz : "
                 f"{inputs['mri_avi']}")
    vid_frames = []
    while True:
        ret, fr = cap.read()
        if not ret:
            break
        vid_frames.append(fr)
    cap.release()
    n_vid = len(vid_frames)
    print(f"[vid] {n_vid} frames IRM @ {fps_in:.1f} Hz")

    # 3. EMA mesurés (timeline de référence ~100 Hz)
    channel_dict, srate = load_usctimit_channels(inputs["mat"])
    n_mat = len(channel_dict['TT'])
    phonemes = extract_phoneme_labels_per_frame(inputs["trans"], n_mat, srate)
    pca_file = Path(__file__).resolve().parent / f"pca_objects_{SPK.lower()}.json"
    pca_objects = load_pca_objects(pca_file)

    # points projetés PCA (ellipse) pré-calculés
    pts_proj = {n: np.array([transform_with_pca(pca_objects[n], pt, 2)
                             for pt in channel_dict[n]]) for n in NOMS}

    # 4. figure gauche + maps panneau droit (recette plot2irm + recalage tête)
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
                print(f"[rec] translation de tête (vs {ref_avi.stem}) : "
                      f"({shift[0]:+.0f}, {shift[1]:+.0f}) px panneau, "
                      f"confiance {shift[2]:.2f}")
                shift = (shift[0], shift[1])
        else:
            print("[rec] vidéo de référence indisponible ou identique : pas de recalage")
    side = build_ema_to_frame_maps(shift)

    # contours à champs récepteurs (option --contours ; cf. ema_fields.py)
    contours = None
    mmap_contours = None
    if _args.contours:
        from ema_fields import (KALMAN_Q, SENSOR_NOISE, kalman_coils,
                                receptive_field_contour, rigid_map)
        rest = {n: channel_dict[n].mean(axis=0) for n in NOMS}
        coils_k = kalman_coils(channel_dict, srate, KALMAN_Q, SENSOR_NOISE)
        contours = receptive_field_contour(coils_k, rest)
        # similitude rigide (échelle physique 2,9 mm/px) ancrée sur la recette
        panel_ref = {}
        for n, rec in (("TT", RECIPE_TONGUE), ("TD", RECIPE_TONGUE), ("TB", RECIPE_TONGUE),
                       ("JAW", RECIPE_JAWLIP), ("UL", RECIPE_JAWLIP), ("LL", RECIPE_JAWLIP)):
            panel_ref[n] = np.array([rec["ox"] - LEFT_PANEL_W + rec["sx"] * rest[n][0],
                                     rec["oy"] + rec["sy"] * rest[n][1]])
        mmap0, k_scale = rigid_map(rest, panel_ref)
        # la translation rigide intègre aussi le recalage de tête (shift)
        def mmap_contours(x, y, _m0=mmap0, _dx=shift[0], _dy=shift[1]):
            px, py = _m0(x, y)
            return px + _dx, py + _dy
        print(f"[fld] contours champs récepteurs actifs (échelle rigide {k_scale:.2f} px/mm)")

    # timeline commune : n_mat frames @ srate rendus à fps_out => slowdown = srate/fps_out
    effective_slowdown = srate / args.fps_out
    print(f"[out] ralenti effectif x{effective_slowdown:.2f} "
          f"({n_mat} trames @ {srate:.2f} Hz -> {args.fps_out:.0f} fps)")

    def video_frame_at(mat_idx):
        """IRM warpée : mat_idx -> t -> frame SPARC réf -> CTW -> index IRM -> frame vidéo (interp.)."""
        t = mat_idx / srate                      # secondes sur la timeline EMA
        r = t * 50.0                             # index SPARC réf (50 Hz)
        j = np.interp(r, np.arange(len(ref2tar)), ref2tar)  # -> index IRM (50 Hz)
        vf = j * (fps_in / 50.0)                 # -> frame vidéo 25 Hz
        vf = float(np.clip(vf, 0, n_vid - 1))
        k0, k1 = int(np.floor(vf)), int(np.ceil(vf))
        if k0 == k1:
            return vid_frames[k0].copy()
        alpha = vf - k0
        return cv2.addWeighted(vid_frames[k0], 1 - alpha, vid_frames[k1], alpha, 0)

    # 5. rendu AVI composite
    # suffixe _contours pour ne pas écraser les vidéos sans contours
    _sfx = "_contours" if _args.contours else ""
    avi_out = OUT_DIR / f"{STEM}{_sfx}_ema_irm.avi"
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    writer = None
    canvas = FigureCanvasAgg(fig)
    for f in range(n_mat):
        # panneau gauche au ralenti : index = f (chaque trame ~100 Hz montrée
        # srate/fps_out fois -> ralenti x4 à 25 fps)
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

        # panneau droit : IRM warpée, miroir horizontal (recette d'origine :
        # tête vers la droite dans le composite) + EMA projetée
        frm = cv2.resize(video_frame_at(f), (frame_h, frame_h),
                         interpolation=cv2.INTER_CUBIC)
        frm = cv2.flip(frm, 1)
        draw_ema_on_frame(frm, channel_dict, side, idx, phonemes[idx])
        if contours is not None:
            draw_contours_on_frame(frm, contours, idx, mmap_contours, phonemes[idx])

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

    # 6. bande son : audio EMA ralenti (phase vocoder) + mux MP4
    import librosa
    import soundfile as sf
    import subprocess

    slow_wav = OUT_DIR / "audio_ema_slow.wav"
    y, sr = librosa.load(str(inputs["ema_wav"]), sr=None)
    D = librosa.stft(y)
    D_slow = librosa.phase_vocoder(D, rate=1 / args.slowdown, hop_length=512)
    y_slow = librosa.istft(D_slow, hop_length=512)
    # normalisation : les wav EMA sources sont faibles (crête ~-21 dB sur
    # toute la base) -> monter la bande son à ~-1 dB crête
    peak = np.max(np.abs(y_slow))
    if peak > 0:
        y_slow = y_slow * (0.89 / peak)
    sf.write(str(slow_wav), y_slow, sr)
    print(f"[snd] audio ralenti x{args.slowdown:g} : {slow_wav}")

    mp4_out = OUT_DIR / f"{STEM}{_sfx}_ema_irm.mp4"
    # mux ffmpeg direct (plus compatible lecteurs que moviepy) :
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
