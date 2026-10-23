# -*- coding: utf-8 -*-
"""Champs récepteurs EMA -> contours articulatoires (étude/prototype).

Méthode étudiée pour « rattraper » le dos de la langue, les lèvres et la
mâchoire à partir des pastilles, sans discontinuités (cf. Kim et al. 2014,
JASA EL115 — co-enregistrement EMA/rtMRI ; leur Discussion appelle à
reconstruire le contour lingual depuis les capteurs, cf. Qin et al.) :

  1. chaque structure (langue, lèvres, mâchoire) est un contour paramétrique
     (points de contrôle) dont la forme au repos est un gabarit anatomique ;
  2. chaque pastille q possède un CHAMP RÉCEPTEUR gaussien sur le contour :
     le déplacement d'un point du contour est la somme pondérée des
     déplacements des pastilles (par rapport à leur position de repos) ;
     le dos de la langue (au-delà de TD) est donc entraîné par les champs de
     TD/TB, les lèvres par UL/LL, la mâchoire par JAW — interpolation et
     extrapolation lisses, pas de discontinuité spatiale ;
  3. ANCHES : les extrémités des contours (pointe anatomique ≈ TT + 5 mm vers
     l'avant — la pastille est posée ~5 mm en retrait, cf. article — et
    attaches postérieures) sont fixées ou à priori faible ;
  4. FILTRAGE DE KALMAN (vitesse constante, par coordonnée) sur les
     trajectoires des pastilles avant reconstruction : suppression du bruit
     haute fréquence et continuité temporelle garantie.

Ce script produit une figure de démonstration (frame IRM moyenne + contours
reconstruits + pastilles) et des métriques de régularité (sauts inter-trames,
jerk) avant/après filtrage.

Usage :
    python realign/ema_fields.py [--mat tests/usctimit_ema_f1_001_005.mat]
                                  [--avi tests/usctimit_mri_f1_001_005.avi]
"""
import sys
import argparse
from pathlib import Path

import numpy as np
import scipy.io
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.usc import find_ffmpeg  # noqa: F401  (résolution ffmpeg si besoin)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "ema_fields"

# Valeurs par défaut (constants réutilisables par d'autres scripts)
KALMAN_Q = 30.0        # bruit de processus (mm/s^2)
SENSOR_NOISE = 0.3     # bruit de mesure pastille (mm)


# --------------------------------------------------------------- chargement
def load_coils(mat_path):
    mat = scipy.io.loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    st = mat[[k for k in mat if not k.startswith("__")][0]]
    coils, srate = {}, None
    for i in range(len(st)):
        name = str(st[i].NAME)
        if name != "AUDIO":
            srate = float(st[i].SRATE)
            coils[name] = np.array(st[i].SIGNAL)[:, :2].astype(float)
    # NaN de bords : interpolation
    for k, sig in coils.items():
        for c in range(2):
            col = sig[:, c]
            nan = np.isnan(col)
            if nan.any() and (~nan).sum() > 1:
                col[nan] = np.interp(np.flatnonzero(nan), np.flatnonzero(~nan), col[~nan])
            sig[:, c] = col
    return coils, srate


def mean_mri_frame(avi_path, mirror=True):
    cap = cv2.VideoCapture(str(avi_path))
    acc, n = None, 0
    while True:
        ret, f = cap.read()
        if not ret:
            break
        if mirror:
            f = cv2.flip(f, 1)
        acc = f.astype(np.float32) if acc is None else acc + f
        n += 1
    cap.release()
    return (acc / n).astype(np.uint8)


# --------------------------------------------------------------- Kalman 1D
def kalman_1d(x, dt, q_acc, r_meas):
    """Filtre de Kalman vitesse constante sur un signal 1D (positions)."""
    F = np.array([[1.0, dt], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    Q = q_acc * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
    R = np.array([[r_meas ** 2]])
    P = np.eye(2) * 10.0
    s = np.array([x[0], 0.0])
    out = np.empty_like(x)
    for i, z in enumerate(x):
        # prédiction
        s = F @ s
        P = F @ P @ F.T + Q
        # gain
        S = H @ P @ H.T + R
        K = (P @ H.T) @ np.linalg.inv(S)
        # correction
        innov = z - (H @ s)[0]
        s = s + (K * innov).ravel()
        P = (np.eye(2) - K @ H) @ P
        out[i] = s[0]
    return out


def kalman_coils(coils, srate, q_acc, r_meas):
    dt = 1.0 / srate
    return {k: np.column_stack([kalman_1d(v[:, 0], dt, q_acc, r_meas),
                                kalman_1d(v[:, 1], dt, q_acc, r_meas)])
            for k, v in coils.items()}


# ------------------------------------------------- contours à champs récepteurs
def receptive_field_contour(coils, rest):
    """Reconstruit les contours (mm, repère EMA) par champs récepteurs.

    coils : {nom: (N,2)} trajectoires ; rest : {nom: (2,)} positions de repos.
    Retourne {structure: (N, K, 2)} — K points par contour, pour chaque trame.
    """
    N = len(next(iter(coils.values())))

    def displacement(qname):
        return coils[qname] - rest[qname]           # (N,2)

    def build(template, weights):
        """template : (K,2) repos ; weights : (K, Q) champs récepteurs (normalisés)."""
        K = len(template)
        disp = np.zeros((N, K, 2))
        for qi, qname in enumerate(weights["coils"]):
            d = displacement(qname)                  # (N,2)
            w = weights["w"][:, qi]                  # (K,)
            disp += np.einsum("k,nf->nkf", w, d)
        return template[None, :, :] + disp

    # --- LANGUE : gabarit du dos (pointe anatomique -> racine), mm, x+=avant, y+=haut
    TT, TB, TD = rest["TT"], rest["TB"], rest["TD"]
    tongue_t = np.array([
        TT + np.array([5.0, -1.0]),        # pointe anatomique (pastille à ~5 mm en retrait, cf. Kim 2014)
        TT,
        (TT + TB) / 2,
        TB,
        (TB + TD) / 2,
        TD,
        TD + np.array([-16.0, 6.0]),       # dos/racine tiré vers la paroi pharyngée (ancre faible)
    ])
    idx = {"TT": 0, "TB": 2, "TD": 4}      # centre du champ de chaque pastille sur le gabarit
    tongue_w = np.zeros((len(tongue_t), 3))
    for qi, q in enumerate(("TT", "TB", "TD")):
        for k in range(len(tongue_t)):
            tongue_w[k, qi] = np.exp(-((k - idx[q]) ** 2) / (2 * 1.1 ** 2))
    tongue_w /= tongue_w.sum(axis=1, keepdims=True)
    # ancre faible sur la racine : amortir le champ à 50 % sur le dernier point
    tongue_w[-1] *= 0.5
    tongue_w[-1] /= tongue_w[-1].sum()

    # --- LÈVRES : bord externe supérieur -> UL -> LL -> bord inférieur
    UL, LL = rest["UL"], rest["LL"]
    lips_t = np.array([
        UL + np.array([-2.0, 2.0]), UL, (UL + LL) / 2, LL, LL + np.array([-2.0, -2.0]),
    ])
    lips_w = np.zeros((len(lips_t), 2))
    for qi, q in enumerate(("UL", "LL")):
        for k in range(len(lips_t)):
            lips_w[k, qi] = np.exp(-((k - (1 if q == "UL" else 3)) ** 2) / (2 * 0.9 ** 2))
    lips_w /= lips_w.sum(axis=1, keepdims=True)

    # --- MÂCHOIRE : pointe du menton (JAW) vers l'attache postérieure (fixe)
    JAW = rest["JAW"]
    jaw_t = np.array([
        JAW,
        JAW + np.array([-25.0, 0.0]),     # attache postérieure (ancre fixe : poids 0)
    ])
    jaw_w = np.zeros((len(jaw_t), 1))
    jaw_w[0, 0] = 1.0
    jaw_w[1, 0] = 0.0                     # ancre : la borne postérieure ne bouge pas

    return {
        "tongue": build(tongue_t, {"coils": ("TT", "TB", "TD"), "w": tongue_w}),
        "lips": build(lips_t, {"coils": ("UL", "LL"), "w": lips_w}),
        "jaw": build(jaw_t, {"coils": ("JAW",), "w": jaw_w}),
    }


# --------------------------------------------------------------- carte rigide mm -> panneau
def rigid_map(coils_rest, panel_ref_points):
    """Similarité rigide (échelle physique + translation, sans rotation : les
    repères EMA et image miroir sont déjà alignés en orientation) mm -> panneau.

    Échelle : résolution IRM USC-TIMIT 2,9 mm/px natif, panneau 600 px pour 68 px
    natifs -> k = (600/68)/2.9 px/mm (cf. Kim et al. 2014 : l'échelle est connue).
    Translation : moindres carrés sur les pastilles vers leurs positions de
    référence (recette plot2irm) pour ancrer la démonstration sur les visuels
    actuels ; en production elle serait estimée sur la trace palatine (article).
    """
    k = (600.0 / 68.0) / 2.9     # ~3.04 px/mm — à comparer aux 2.5-3.5 réglés à la main
    names = ("TT", "TD", "TB", "JAW", "UL", "LL")
    src = np.array([coils_rest[n] for n in names])            # (Q, 2)
    dst = np.array([panel_ref_points[n] for n in names])      # (Q, 2)
    # px = b + k*x ; py = c - k*y  (miroir horizontal : avant -> droite)
    b = float(np.mean(dst[:, 0] - k * src[:, 0]))
    c = float(np.mean(dst[:, 1] + k * src[:, 1]))
    return lambda x, y: (b + k * x, c - k * y), k


# --------------------------------------------------------------- métriques
def smoothness_metrics(traj):
    """traj : (N, K, 2). Retourne (saut max inter-trames, jerk RMS) en mm."""
    step = np.linalg.norm(np.diff(traj, axis=0), axis=2)      # (N-1, K)
    jerk = np.diff(traj, n=3, axis=0)
    return step.max(), np.sqrt((jerk ** 2).mean())


# --------------------------------------------------------------- démonstration
def main():
    import argparse
    _p = argparse.ArgumentParser(description="Champs récepteurs EMA -> contours (prototype).")
    _p.add_argument("--mat", default=str(Path(__file__).resolve().parents[1] / "tests" / "usctimit_ema_f1_001_005.mat"))
    _p.add_argument("--avi", default=str(Path(__file__).resolve().parents[1] / "tests" / "usctimit_mri_f1_001_005.avi"))
    _p.add_argument("--kalman-q", type=float, default=KALMAN_Q)
    _p.add_argument("--sensor-noise", type=float, default=SENSOR_NOISE)
    args, _ = _p.parse_known_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    coils, srate = load_coils(args.mat)
    print(f"[in ] {len(coils)} capteurs @ {srate:.2f} Hz, {len(coils['TT'])} trames")

    # repos = moyenne de la phrase (peut être remplacée par une pose de repos)
    rest = {k: v.mean(axis=0) for k, v in coils.items()}

    # contours bruts vs kalman
    contours_raw = receptive_field_contour(coils, rest)
    coils_k = kalman_coils(coils, srate, args.kalman_q, args.sensor_noise)
    contours_k = receptive_field_contour(coils_k, rest)

    for name in ("tongue", "lips", "jaw"):
        s0, j0 = smoothness_metrics(contours_raw[name])
        s1, j1 = smoothness_metrics(contours_k[name])
        print(f"[met] {name:6s} saut max {s0:5.2f} -> {s1:5.2f} mm/trame ; "
              f"jerk RMS {j0:8.3f} -> {j1:8.3f} mm/trame^3")

    # frame IRM moyenne + carte rigide ancrée sur la recette actuelle
    frame = mean_mri_frame(args.avi)
    from video_ema_irm import RECIPE_JAWLIP, RECIPE_TONGUE, LEFT_PANEL_W  # recette (même dossier)
    panel_ref = {}
    for n, rec in (("TT", RECIPE_TONGUE), ("TD", RECIPE_TONGUE), ("TB", RECIPE_TONGUE),
                   ("JAW", RECIPE_JAWLIP), ("UL", RECIPE_JAWLIP), ("LL", RECIPE_JAWLIP)):
        panel_ref[n] = np.array([rec["ox"] - LEFT_PANEL_W + rec["sx"] * rest[n][0],
                                 rec["oy"] + rec["sy"] * rest[n][1]])
    mmap, k = rigid_map(rest, panel_ref)
    print(f"[map] échelle physique rigide : {k:.2f} px/mm "
          f"(recettes manuelles plot2irm : {RECIPE_TONGUE['sx']} / {RECIPE_JAWLIP['sx']})")

    # figure : repos, 3 instants (voyelle ouverte / fermée / milieu) avec contours kalman
    N = len(coils["TT"])
    frames_sel = [int(N * f) for f in (0.25, 0.5, 0.75)]
    fig, axes = plt.subplots(1, len(frames_sel) + 1, figsize=(5 * (len(frames_sel) + 1), 5))
    axes[0].imshow(frame, cmap="gray")
    axes[0].set_title("IRM moyenne + contours (repos)")
    styles = {"tongue": ("r", "-"), "lips": ("m", "-"), "jaw": ("c", "-")}

    def draw(ax, t_idx, title):
        ax.imshow(frame, cmap="gray")
        for struct, (col, ls) in styles.items():
            pts = contours_k[struct][t_idx]
            px = [mmap(x, y) for x, y in pts]
            ax.plot([p[0] for p in px], [p[1] for p in px], ls, color=col, lw=2,
                    label=struct if t_idx == frames_sel[0] else "")
            # gabarit de repos en pointillés (premier sous-graphique seulement)
        for n in coils:
            x, y = mmap(*coils_k[n][t_idx])
            ax.plot(x, y, "o", color="yellow", mec="k", ms=5)
        ax.set_title(title)
        ax.set_xlim(0, 600)
        ax.set_ylim(600, 0)

    # panneau repos
    axes[0].imshow(frame, cmap="gray")
    for struct, (col, _) in styles.items():
        pts = receptive_field_contour({k2: np.array([v]) for k2, v in rest.items()}, rest)[struct][0]
        px = [mmap(x, y) for x, y in pts]
        axes[0].plot([p[0] for p in px], [p[1] for p in px], "--", color=col, lw=1.5)
    for i, t in enumerate(frames_sel):
        draw(axes[i + 1], t, f"t = {t / srate:.2f} s (Kalman)")
    axes[1].legend(fontsize=8)
    fig.suptitle("Champs récepteurs EMA -> contours (langue/lèvres/mâchoire) — prototype")
    fig.tight_layout()
    out_png = OUT_DIR / "ema_fields_demo.png"
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    print(f"[out] {out_png}")

    # sauvegarde des contours kalman (N, K, 2) pour réutilisation
    np.savez(OUT_DIR / "contours_kalman.npz", **{f"{k}_raw": v for k, v in contours_raw.items()},
             **{k: v for k, v in contours_k.items()}, srate=srate)
    print(f"[out] {OUT_DIR / 'contours_kalman.npz'}")


if __name__ == "__main__":
    main()
