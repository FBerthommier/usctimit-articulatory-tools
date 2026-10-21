# corrected_vlam_main.py
import numpy as np
import matplotlib.pyplot as plt
from scipy.io.wavfile import write
from scipy.signal import find_peaks, lfilter, medfilt
from scipy.interpolate import interp1d
import librosa
import librosa.display
from numpy.polynomial import Polynomial
import sounddevice as sd
import cv2
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from PIL import Image
import ctypes
import os
import argparse
from pathlib import Path

    

SRATE=100
# ---------------------------
# petites fonctions utilitaires
# ---------------------------
def softrect(x, S):
    return (np.sqrt(x**2 + S) + x) / 2


# ---------------------------
# VLAM core (init + forward)
# ---------------------------
def initVLAMLength(Ap, L):
    gui = {}
    gui['sagittal'] = np.zeros((58, 2))
    gui['inci'] = np.zeros((1, 2))
    gui['area'] = np.zeros((29, 2))
    gui['PD'] = 0
    gui['LH'] = 0
    gui['LHI'] = 0
    gui['B'] = 0
    gui['A'] = 0

    kage = 5.4749 * L - 407.1374
    gui['prm'] = np.zeros(11)
    gui['prm'][0:7] = Ap
    gui['prm'][7] = kage
    gui['prm'][8] = 0
    gui['prm'][10] = 0
    gui['prm'][9] = 0
    return gui

# DV Deepseek 
def vlam2009NN(gui):
    # Extraction et réorganisation des paramètres (identique à l'original)
    parametres = np.zeros(10)
    parametres[0] = gui['prm'][0]  # Jaw
    parametres[1] = gui['prm'][1]  # Body
    parametres[2] = gui['prm'][2]  # Drsm    
    parametres[3] = gui['prm'][3]  # Apex
    parametres[4] = gui['prm'][5]  # LipP
    parametres[5] = gui['prm'][4]  # LipH   
    parametres[6] = gui['prm'][6]  # Larynx
    parametres[7] = gui['prm'][7]  # Age
    
    # mode Human (identique à l'original)
    parametres[8] = 0.8   # k_Pharynx
    parametres[9] = 0.35  # k_Mouth
    
    # paramètres d'applatissement et de rotation (identique à l'original)
    Flat_P = -gui['prm'][8]
    Flat_T = -gui['prm'][10]
    phi = gui['prm'][9]
    AF_correc = 1
    
    # Matrices et vecteurs constants (identiques à l'original)
    A_tng = np.array([[1.000000, 0.000000, 0.000000, 0.000000],
                      [-0.464047, 0.098776, -0.251690, 0.000000],
                      [-0.328015, 0.337579, -0.283667, 0.000000],
                      [-0.213039, 0.485565, -0.283533, 0.000000],
                      [-0.302565, 0.705432, -0.379044, 0.000000],
                      [-0.327806, 0.786897, -0.388116, 0.000000],
                      [-0.325065, 0.852409, -0.285125, 0.000000],
                      [-0.325739, 0.904725, -0.142602, 0.000000],
                      [-0.313741, 0.926339, 0.021042, 0.000000],
                      [-0.288138, 0.924019, 0.131949, 0.000000],
                      [-0.249008, 0.909585, 0.250320, 0.000000],
                      [-0.196936, 0.882236, 0.369083, 0.000000],
                      [-0.128884, 0.830243, 0.499894, 0.000000],
                      [-0.040825, 0.730520, 0.651662, 0.112048],
                      [0.073420, 0.543080, 0.807947, 0.126204],
                      [0.202726, 0.230555, 0.919065, 0.163735],
                      [0.298853, -0.162541, 0.899074, 0.213884],
                      [0.332785, -0.491647, 0.748869, 0.243163],
                      [0.349955, -0.681313, 0.567615, 0.245295],
                      [0.377277, -0.771200, 0.410502, 0.249425],
                      [0.422713, -0.804874, 0.270513, 0.274015],
                      [0.474635, -0.797704, 0.129324, 0.314454],
                      [0.526087, -0.746938, -0.026201, 0.366149],
                      [0.549466, -0.643572, -0.190005, 0.422848],
                      [0.494200, -0.504012, -0.350434, 0.488056],
                      [0.448797, -0.417352, -0.445410, 0.500909]])

    s_tng = np.array([27.674635, 29.947931, 44.694466, 99.310226, 96.871323,
                      84.140404, 78.357513, 73.387718, 72.926758, 71.453232,
                      69.288765, 66.615509, 63.603722, 59.964859, 56.695446,
                      56.415058, 62.016468, 73.235176, 84.008438, 91.488312,
                      94.124176, 95.246323, 93.516365, 93.000343, 100.934669,
                      106.512482])

    u_tng = np.array([104.271675, 443.988434, 450.481689, 399.942200, 348.603088,
                      351.181122, 365.404633, 370.290955, 356.202301, 341.890167,
                      332.117523, 326.826599, 326.512512, 331.631989, 343.175323,
                      361.265900, 385.231201, 411.826599, 435.691711, 455.040466,
                      462.736023, 453.025055, 432.250488, 407.358368, 384.551056,
                      363.836212])

    A_lip = np.array([[1.000000, 0.000000, 0.000000],
                      [0.178244, -0.395733, 0.888897],
                      [-0.154638, 0.987971, 0.000000],
                      [-0.217332, 0.825187, -0.303429]])

    s_lip = np.array([27.674635, 33.068081, 99.392258, 213.996170])
    u_lip = np.array([104.271675, 122.812141, 135.938339, 460.440857])

    A_lrx = np.array([[1.000000, 0.000000],
                      [-0.208338, 0.262446],
                      [0.127814, 0.991798],
                      [-0.131840, 0.300784],
                      [0.097688, 0.934267]])

    s_lrx = np.array([27.674635, 41.593315, 65.562340, 44.372742, 66.147499])
    u_lrx = np.array([104.271675, 143.138733, -948.229309, 404.678223, -962.936401])

    u_wal = np.array([550.196533, 604.878601, 674.127197, 678.776489, 665.905579,
                      653.312134, 643.223511, 633.836243, 636.994202, 668.834290,
                      703.098267, 600, 610, 610, 605, 600, 600, 600, 600, 600,
                      600, 600, 600, 600, 600])

    # Calculs initiaux (identique à l'original)
    k_age = parametres[7]
    k_age_max = 650
    Pharynx_scale = k_age * parametres[8] / k_age_max + 0.3
    Mouth_scale = k_age * parametres[9] / k_age_max + 0.65
    
    # Facteur de conversion
    vp_map = 1 / 29.5
    TEKvt = 188.679245
    TEKvt *= vp_map
    
    # Mise à l'échelle (identique à l'original)
    s_tng /= TEKvt
    u_tng /= TEKvt
    s_lip /= TEKvt
    u_lip /= TEKvt
    s_lrx /= TEKvt
    u_lrx /= TEKvt
    u_wal /= TEKvt
    
    # Calculs des contours (identique à l'original)
    v_tng = s_tng * (A_tng @ parametres[:4]) + u_tng
    v_lip = s_lip * (A_lip @ [parametres[0], parametres[4], parametres[5]]) + u_lip
    v_lip[v_lip < 0] = 0
    v_lrx = s_lrx * (A_lrx @ [parametres[0], parametres[6]]) + u_lrx
    
    # Points de référence (identique à l'original)
    ix0, iy0 = 2200, 2000
    r, dl, m1, m2, m3 = 5, 0.5, 14, 11, 6
    omega, theta = -11.25, 11.25
    
    # Conversion en unités virtuelles
    r_vp = r / vp_map
    dlPharynx_vp = Pharynx_scale * dl / vp_map
    dlPalatal_vp = Mouth_scale * dl / vp_map
    ome = np.radians(omega)
    the = np.radians(theta)
    
    # Construction de la grille (corrigée selon l'original)
    # Partie pharyngale
    dx_i = dlPharynx_vp * np.cos(ome - np.pi/2)
    dy_i = dlPharynx_vp * np.sin(ome - np.pi/2)
    dx_e = r_vp * np.cos(ome)
    dy_e = r_vp * np.sin(ome)
    
    igd1 = np.column_stack((dx_i * np.arange(m1-1, -1, -1) + ix0,
                           dy_i * np.arange(m1-1, -1, -1) + iy0))
    egd1 = np.column_stack((dx_e + igd1[:, 0], dy_e + igd1[:, 1]))
    
    # Partie palatale
    gam = the * np.arange(1, m2+1) + ome
    igd2 = np.column_stack((np.full(m2, ix0), np.full(m2, iy0)))
    egd2 = np.column_stack((r_vp * np.cos(gam) + ix0, r_vp * np.sin(gam) + iy0))
    
    # Partie labiale
    dx_i = dlPalatal_vp * np.cos(gam[-1] + np.pi/2)
    dy_i = dlPalatal_vp * np.sin(gam[-1] + np.pi/2)
    dx_e = r_vp * np.cos(gam[-1])
    dy_e = r_vp * np.sin(gam[-1])
    
    igd3 = np.column_stack((dx_i * np.arange(1, m3+1) + ix0,
                           dy_i * np.arange(1, m3+1) + iy0))
    egd3 = np.column_stack((dx_e + igd3[:, 0], dy_e + igd3[:, 1]))
    
    # Assemblage final
    igd = np.vstack((igd1, igd2, igd3))
    egd = np.vstack((egd1, egd2, egd3))
    
    # Vecteurs normalisés
    p, q = egd[:, 0] - igd[:, 0], egd[:, 1] - igd[:, 1]
    s = np.hypot(p, q)
    vtos = np.column_stack((p/s, q/s))
    
    # Calculs de la mâchoire (corrigé selon l'original)
    omg = np.radians(omega)
    JAW = 0
    
    # Point 1 (ivt1)
    x1, y1 = v_lrx[JAW+1], v_lrx[JAW+2]
    b = y1 - np.tan(omg + np.pi/2) * x1
    x0 = b / (np.tan(omg) - np.tan(omg + np.pi/2))
    y0 = np.tan(omg) * x0
    
    x1 = Pharynx_scale * (x1 - x0) + x0
    y1 = Pharynx_scale * (y1 - y0) + y0
    b = y1 - np.tan(omg) * x1
    x0 = b / (np.tan(omg + np.pi/2) - np.tan(omg))
    y0 = np.tan(omg + np.pi/2) * x0
    
    ivt1 = np.array([[Pharynx_scale * (x1 - x0) + x0 + ix0,
                     Pharynx_scale * (y1 - y0) + y0 + iy0]])
    
    # Point 2 (evt1)
    x1, y1 = v_lrx[JAW+3], v_lrx[JAW+4]
    b = y1 - np.tan(omg + np.pi/2) * x1
    x0 = b / (np.tan(omg) - np.tan(omg + np.pi/2))
    y0 = np.tan(omg) * x0
    
    x1 = Pharynx_scale * (x1 - x0) + x0
    y1 = Pharynx_scale * (y1 - y0) + y0
    b = y1 - np.tan(omg) * x1
    x0 = b / (np.tan(omg + np.pi/2) - np.tan(omg))
    y0 = np.tan(omg + np.pi/2) * x0
    
    evt1 = np.array([[Pharynx_scale * (x1 - x0) + x0 + ix0,
                     Pharynx_scale * (y1 - y0) + y0 + iy0]])
    
    # Facteurs d'échelle (identique à l'original)
    scale_factor1 = Pharynx_scale * np.ones((8, 1))
    scale_factor2 = (Mouth_scale - Pharynx_scale) * np.arange(1, m2+1).reshape(-1, 1) / m2 + Pharynx_scale
    scale_factor3 = Mouth_scale * np.ones((6, 1))
    scale_factor = np.vstack((scale_factor1, scale_factor2, scale_factor3)).flatten()
    
    # Contour de la langue (identique à l'original)
    v = scale_factor[:25] * np.minimum(v_tng[1:26], u_wal)
    xy1 = igd[6:31] + vtos[6:31] * v.reshape(-1, 1)
    xy2 = igd[6:31] + vtos[6:31] * (u_wal * scale_factor[:25]).reshape(-1, 1)
    
    # Assemblage des points
    ivt2 = (ivt1 + xy1[0]) / 2
    evt2 = (evt1 + xy2[0]) / 2
    ivt4 = np.vstack((ivt1, ivt2, xy1))
    evt4 = np.vstack((evt1, evt2, xy2))
    
    # Points labiaux (corrigé selon l'original)
    inci_x, inci_y, inci_lip = 2212.354492, 1999.574219, 0.8
    inci_x = (inci_x - 3000) / TEKvt
    inci_y = (inci_y - 1850) / TEKvt
    inci_lip_vp = inci_lip / vp_map
    
    the_rad = np.radians(theta)
    x1, y1 = inci_x, inci_y + inci_lip_vp
    b = y1 - np.tan(the_rad + np.pi/2) * x1
    x0 = b / (np.tan(the_rad) - np.tan(the_rad + np.pi/2))
    y0 = np.tan(the_rad) * x0
    
    x1 = Mouth_scale * (x1 - x0) + x0
    y1 = Mouth_scale * (y1 - y0) + y0
    b = y1 - np.tan(the_rad) * x1
    x0 = b / (np.tan(the_rad + np.pi/2) - np.tan(the_rad))
    y0 = np.tan(the_rad + np.pi/2) * x0
    
    evtn = np.array([[Mouth_scale * (x1 - x0) + x0 + ix0,
                     Mouth_scale * (y1 - y0) + y0 + iy0]])
    ivtn = evtn.copy()
    ivtn[0, 1] -= Mouth_scale * v_lip[2]
    
    evtn = np.vstack((evtn, [evtn[0, 0] - Mouth_scale * v_lip[1], evtn[0, 1]]))
    ivtn = np.vstack((ivtn, [evtn[1, 0], ivtn[0, 1]]))
    
    # Assemblage sagittal
    ivt = np.vstack((ivt4, ivtn))
    evt = np.vstack((evt4, evtn))
    sagittal = np.vstack((np.flipud(ivt), evt))
    
    # Calcul des métriques
    x56, y56 = sagittal[55]
    x42, y42 = sagittal[41]
    x29_30 = np.mean(sagittal[28:30], axis=0)
    
    gui['PD'] = np.hypot(x42 - x56, y42 - y56)
    gui['LH'] = np.hypot(x29_30[0] - x42, x29_30[1] - y42)
    gui['LHI'] = gui['LH'] / gui['PD']
    
    # Aplatissement et rotation (identiques à l'original)
    if Flat_P != 0 or Flat_T != 0:
        x50, y50 = sagittal[49]
        x9, y9 = sagittal[8]
        x44, y44 = sagittal[43]
        x15, y15 = sagittal[14]
        
        A1 = np.linalg.lstsq([[x44, 1], [x15, 1]], [y44, y15], rcond=None)[0]
        A2 = np.linalg.lstsq([[x50, 1], [x9, 1]], [y50, y9], rcond=None)[0]
        
        A = np.array([[-A1[0], 1], [-A2[0], 1]])
        B = np.array([[A1[1]], [A2[1]]])
        intersec = np.linalg.lstsq(A, B, rcond=None)[0]
        
        if Flat_P != 0:
            eps = np.arange(0, np.pi, np.pi/14)
            sagpalais = sagittal[41:56]
            vect_AI = np.column_stack((intersec[0] - sagpalais[:, 0], intersec[1] - sagpalais[:, 1]))
            sagittal[41:56] += Flat_P * np.column_stack((np.sin(eps) * vect_AI[:, 0], np.sin(eps) * vect_AI[:, 1]))
        
        if Flat_T != 0:
            eps = np.arange(0, np.pi, np.pi/15)
            saglangue = sagittal[2:17]
            vect_AI = np.column_stack((intersec[0] - saglangue[:, 0], intersec[1] - saglangue[:, 1]))
            sagittal[2:17] += Flat_T * np.column_stack((np.sin(eps) * vect_AI[:, 0], np.sin(eps) * vect_AI[:, 1]))
    
    if phi != 0:
        phi_rad = np.radians(phi)
        cphi = np.array([x42 + 50, y42 + 50])
        
        sagintrot = sagittal[:17]
        sagmiddle = sagittal[17:41]
        sagextrot = sagittal[41:]
        
        sagintrot = (sagintrot - cphi) @ np.array([[np.cos(phi_rad), -np.sin(phi_rad)],
                                                  [np.sin(phi_rad), np.cos(phi_rad)]]) + cphi
        sagextrot = (sagextrot - cphi) @ np.array([[np.cos(phi_rad), -np.sin(phi_rad)],
                                                  [np.sin(phi_rad), np.cos(phi_rad)]]) + cphi
        
        sagittal = np.vstack((sagintrot, sagmiddle, sagextrot))
    
    # Sauvegarde
    gui['inci'] = sagittal[55]
    gui['sagittal'] = sagittal
    
    # Calcul des aires (identiques à l'original)
    alpha = np.array([1.8]*13 + [1.7]*9 + [1.8, 1.8, 1.9, 2.0, 2.6])
    beta = np.array([1.2]*12 + [1.3] + [1.4]*2 + [1.5]*12)
    
    c = AF_correc * vp_map
    cc = c * c
    
    NP = 29
    ivt = np.flipud(sagittal[:NP])
    evt = sagittal[NP:58]
    
    nb_permut = len(ivt) - 1
    ivt2 = np.roll(ivt, nb_permut, axis=0)
    evt2 = np.roll(evt, nb_permut, axis=0)
    
    p = np.hypot(ivt[:, 0] - ivt2[:, 0], ivt[:, 1] - ivt2[:, 1])[:27]
    q = np.hypot(evt[:, 0] - evt2[:, 0], evt[:, 1] - evt2[:, 1])[:27]
    r = np.hypot(evt[:, 0] - ivt[:, 0], evt[:, 1] - ivt[:, 1])[:27]
    s = np.hypot(ivt2[:, 0] - evt2[:, 0], ivt2[:, 1] - evt2[:, 1])[:27]
    t = np.hypot(ivt[:, 0] - evt2[:, 0], ivt[:, 1] - evt2[:, 1])[:27]
    
    a1 = 0.5 * (p + s + t)
    a2 = 0.5 * (q + r + t)
    s1 = np.sqrt(a1 * (a1 - p) * (a1 - s) * (a1 - t))
    s2 = np.sqrt(a2 * (a2 - q) * (a2 - r) * (a2 - t))
    
    d = 0.5 * np.hypot(ivt2[:27, 0] + evt2[:27, 0] - ivt[:27, 0] - evt[:27, 0],
                      ivt2[:27, 1] + evt2[:27, 1] - ivt[:27, 1] - evt[:27, 1])
    w = c * (s1 + s2) / d
    
    af = np.zeros((29, 2))
    af[:27, 0] = c * d
    af[:27, 1] = 1.4 * alpha * (w ** beta)
    
    lip_h = Mouth_scale * v_lip[2] / 2
    lip_w = Mouth_scale * v_lip[3] / 2
    af[27:, 0] = (ivt[NP-2, 0] - ivt[NP-1, 0]) * c
    af[27:, 1] = np.pi * lip_h * lip_w * cc
    
    af[af[:, 0] <= 0, 0] = 0.01
    
    gui['B'] = lip_h * c
    gui['A'] = lip_w * c
    gui['area'] = af
    
    return gui

# ---------------------------
# Adapter: freqevalNN wrapper expected by playVLAMvid
# ---------------------------
def freqevalNN(prm_vector, gui, valrect):
    """
    Wrapper to mimic older API: update gui.prm with prm_vector and call vlam2009NN.
    Returns a tuple with some placeholders so existing calls like
    '_,_,_, gui, _ = freqevalNN(...)' keep working.
    """
    prm_vector = np.asarray(prm_vector, dtype=float).flatten()
    # ensure length 7 -> place into gui['prm'] first 7 entries
    gui = gui.copy()
    gui['prm'][0:len(prm_vector)] = prm_vector
    # call vlam forward
    gui = vlam2009NN(gui)
    # return placeholders consistent with older API
    return None, None, None, gui, None


# ---------------------------
# display / rendering
# ---------------------------
def showgui(gui):
    fig, ax = plt.subplots(figsize=(6, 4))
    mx = -0.0153
    my = 138.4566
    sag = gui['sagittal'] / 29.5
    h1, = ax.plot((sag[:, 0] - sag[55, 0] + mx), (sag[:, 1] + sag[55, 1]) - my, '-b')
    h1.set_color('g')
    h1.set_linewidth(2)
    ax.text(-0.5, -7.5, 'VLAM Display/GIPSA-LAB', fontsize=18)
    ax.axis([-1.5, 8.5, -7.5, 2.5])
    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')
    plt.tight_layout()
    return fig


def close_on_enter(event):
    if event.key == 'enter':
        plt.close(event.canvas.figure)


def plot_Pv(Pv,
            labels=('J', 'B', 'D', 'T', 'LP', 'LH', 'Hy'),
            x_label='Frame index',
            y_label='Parameter value',
            title='Evolution of articulatory parameters (Pv)',
            x_range=None,
            y_range=None,
            grid=True,
            fig_number=None):
    T, N = Pv.shape
    t = np.arange(T)
    fig = plt.figure(fig_number) if fig_number is not None else plt.figure()
    fig.canvas.mpl_connect('key_press_event', close_on_enter)
    plt.plot(t, Pv)
    xmin, xmax = x_range if x_range is not None else (0, T-1)
    ymin, ymax = y_range if y_range is not None else (-4, 5)
    plt.xlim(xmin, xmax)
    plt.ylim(ymin, ymax)
    plt.legend(labels, loc='best', ncol=N, frameon=False)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    if grid:
        plt.grid(True)
    plt.tight_layout()
    plt.show(block=False)


# ---------------------------
# Video and GIF production
# ---------------------------

def playVLAMvid_fast(output_video, fps, gui, Pval, valrect):
    """
    Version simplifiée avec pré-calcul et écriture optimisée.
    """
    if Pval is None or len(Pval) == 0:
        raise ValueError("Pval is empty. Nothing to render.")
    
    # Pré-calcul des états
    print("Pré-calcul des états...")
    gui_states = []
    current_gui = gui.copy()
    
    for k in range(len(Pval)):
        _, _, _, updated_gui, _ = freqevalNN(Pval[k, :], current_gui, valrect)
        gui_states.append(updated_gui.copy())
        current_gui = updated_gui
    
    # Initialisation du writer
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    video_writer = None
    
    # Génération et écriture des frames
    print(f"Génération des {len(gui_states)} frames...")
    
    for idx, state in enumerate(gui_states):
        # Création de la figure avec taille fixe pour éviter les réallocations
        fig = showgui(state)
        fig.set_dpi(100)  # DPI fixe pour une taille cohérente
        
        canvas = FigureCanvas(fig)
        canvas.draw()
        
        # Récupération optimisée du buffer
        buf = canvas.buffer_rgba()
        img_array = np.array(buf, dtype=np.uint8)
        height, width = img_array.shape[:2]
        
        # Conversion RGB -> BGR (sans copie supplémentaire)
        img_bgr = cv2.cvtColor(img_array[:, :, :3], cv2.COLOR_RGB2BGR)
        
        # Initialisation du writer si nécessaire
        if video_writer is None:
            video_writer = cv2.VideoWriter(output_video, fourcc, float(fps), (width, height))
            print(f"Vidéo initialisée: {width}x{height}")
        
        # Écriture
        video_writer.write(img_bgr)
        
        # Fermeture propre
        plt.close(fig)
        
        # Feedback
        if (idx + 1) % 50 == 0:
            print(f"Progress: {idx + 1}/{len(gui_states)}")
    
    # Fermeture
    if video_writer is not None:
        video_writer.release()
        print(f"Vidéo sauvegardée: {output_video}")
        
def playVLAMvid(output_video, fps, gui, Pval, valrect):
    """
    Render frames using showgui after updating gui via freqevalNN and write to AVI.
    """
    # Paramètres pour l'objet VideoWriter (OpenCV)
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    video = None  # VideoWriter initialisé après première frame

    if Pval is None or len(Pval) == 0:
        raise ValueError("Pval is empty. Nothing to render.")

    for k in range(len(Pval)):
        # update gui
        _, _, _, gui, _ = freqevalNN(Pval[k, :], gui, valrect)
        fig = showgui(gui)

        # Convertir figure -> RGB image
        canvas = FigureCanvas(fig)
        canvas.draw()
        width, height = fig.canvas.get_width_height()
        # img = np.frombuffer(canvas.tostring_rgb(), dtype='uint8')
        # img = img.reshape((height, width, 3))
        buf = canvas.buffer_rgba()
        img = np.frombuffer(buf, dtype='uint8').reshape(height, width, 4)
        plt.close(fig)

        # Initialiser VideoWriter avec (width, height)
        if video is None:
            video = cv2.VideoWriter(output_video, fourcc, float(fps), (width, height))

        # Convert RGB to BGR
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        video.write(img_bgr)

    # release VideoWriter properly
    if video is not None:
        video.release()


def playVLAM(output_gif, fps, gui, Pval, valrect):
    frames = []
    if Pval is None or len(Pval) == 0:
        raise ValueError("Pval is empty. Nothing to render.")

    for k in range(len(Pval)):
        _, _, _, gui, _ = freqevalNN(Pval[k, :], gui, valrect)
        fig = showgui(gui)
        canvas = FigureCanvas(fig)
        canvas.draw()
        width, height = fig.canvas.get_width_height()
        # img = np.frombuffer(canvas.tostring_rgb(), dtype='uint8').reshape((height, width, 3))
        buf = canvas.buffer_rgba()
        img = np.frombuffer(buf, dtype='uint8').reshape(height, width, 4)
        # Si vous avez besoin de réorganiser les canaux ARGB vers RGBA:
        # img = np.roll(img, 1, axis=2)  # Décale les canaux pour passer ARGB->RGBA

        plt.close(fig)
        frames.append(Image.fromarray(img))

    if len(frames) == 0:
        raise RuntimeError("No frames generated for GIF.")
    frames[0].save(output_gif, save_all=True, append_images=frames[1:], duration=int(1000/fps), loop=0)


# ---------------------------
# Param file reader + resampler
# ---------------------------
def read_params_npy(path: Path):
    arr = np.load(str(path), allow_pickle=False)
    if arr.ndim != 2 or arr.shape[1] != 6:
        raise ValueError(f"Fichier {path} doit contenir un array shape (N,6). Got {arr.shape}")
    arr = arr.astype(float)
    hy_col = np.zeros((arr.shape[0], 1), dtype=float)
    arr7 = np.hstack([arr, hy_col])  # (N,7)
    return arr7


def resample_to_fs(data: np.ndarray, fs_in: float, fs_out: float):
    if fs_in == fs_out:
        return data.copy()
    N_in = data.shape[0]
    N_out = int(round(N_in * float(fs_out) / float(fs_in)))
    if N_out < 1:
        raise ValueError("N_out < 1 after resampling - check fs_in/fs_out and data length")
    t_in = np.linspace(0.0, 1.0, N_in)
    t_out = np.linspace(0.0, 1.0, N_out)
    data_out = np.empty((N_out, data.shape[1]), dtype=data.dtype)
    for c in range(data.shape[1]):
        data_out[:, c] = np.interp(t_out, t_in, data[:, c])
    return data_out


# ---------------------------
# main CLI
# ---------------------------
def main():
    p = argparse.ArgumentParser(description="Play VLAM video from 6-param .npy (adds Hy=0).")
    p.add_argument("param_file", type=str, help="Path to .npy file containing (N,6) array")
    p.add_argument("--fs-in", type=float, default=100.0, help="Sampling rate of input params (Hz). Default 50 Hz")
    p.add_argument("--fs-out", type=float, default=100.0, help="Desired output framerate (Hz). Default 100 Hz")
    p.add_argument("--no-video", action="store_true", help="Do not produce video (only load & preprocess).")
    p.add_argument("--out", type=str, default="vlm_output.avi", help="Output video filename (default vlm_output.avi)")
    p.add_argument("--valrect", type=float, default=0.75, help="valrect parameter for playVLAMvid (kept from your script)")
    p.add_argument("--gui-len", type=int, default=195, help="Length argument for initVLAMLength")
    p.add_argument("--ffmpeg", type=str, default=None, help="Chemin ffmpeg (défaut : $FFMPEG_PATH / PATH)")
    args = p.parse_args()

    # ffmpeg pour la conversion 25 fps / doublage audio
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from common.usc import find_ffmpeg
    global _FFMPEG
    _FFMPEG = find_ffmpeg(args.ffmpeg)

    if 1:
        param_path = Path(args.param_file)
        if not param_path.exists():
            raise FileNotFoundError(f"Parameter file not found: {param_path}")

        # Lecture et préparation Pval (N,7)
        Pval = read_params_npy(param_path)
        print(f"Loaded params: {Pval.shape[0]} frames x {Pval.shape[1]} params (should be 7)")

        # Rééchantillonnage temporel vers fs_out si nécessaire
        if args.fs_in != args.fs_out:
            Pval_resampled = resample_to_fs(Pval, fs_in=args.fs_in, fs_out=args.fs_out)
            print(f"Resampled: {Pval.shape[0]} -> {Pval_resampled.shape[0]} frames ({args.fs_out} Hz)")
            Pval = Pval_resampled
        else:
            print(f"No resampling needed (fs_in == fs_out == {args.fs_in} Hz)")

        Pval = np.nan_to_num(Pval, nan=0.0, posinf=0.0, neginf=0.0)
        Pval = (Pval - np.mean(Pval, axis=0, keepdims=True)) / \
               (np.std(Pval, axis=0, keepdims=True) + 1e-9)
        # Correctifs après normalisation (amplitude et onset)
        Pval[:, 0] = Pval[:, 0]+1
        Pval[:, 1] = 0.75*Pval[:, 1]

    else:
        # data = np.load('1000syllabes-K1000.npy', allow_pickle=True).item()
        data = np.load('Ohman.npy', allow_pickle=True).item()

        # Choix entre Fréquences et Paramètres articulatoires
        # ema_data = np.squeeze(data['fval']).T
        Pval = np.squeeze(data['Pv'])
        # Prise en compte de 10 secondes
        n_frames_10s = 10 * SRATE
        if Pval.shape[0] > n_frames_10s:
            Pval = Pval[:n_frames_10s, :]
            print(f"Données articulatoires tronquées à {n_frames_10s} trames (10 secondes)")
        
        # Normalisation centrée et renormalisation entre -3 et +3
        # On normalise par capteur sur la fenêtre utilisée (après troncature)
        # ema_mean = np.mean(ema_data, axis=1, keepdims=True)
        # ema_std = np.std(ema_data, axis=1, keepdims=True) + 1e-8
        # ema_params_norm = (ema_data - ema_mean) / ema_std
        # Pval = np.clip(ema_params_norm, -3.0, 3.0)

    # ----- Initialisation VLAM (ton code existant) -----
    gui = initVLAMLength(np.zeros(7), args.gui_len)

    # ----- Produire la vidéo via ton moteur existant -----
    # if not args.no_video:
        # out_path = Path(args.out)
        # print(f"Producing video '{out_path}' at {args.fs_out} Hz, frames={Pval.shape[0]} ...")
        # playVLAMvid(str(out_path), int(round(args.fs_out)), gui, Pval, args.valrect)
        # print("Video produced.")
    # else:
        # print("Video production suppressed (--no-video).")
    
    # ----- Produire la vidéo via ton moteur existant -----
    if not args.no_video:
        out_path = Path(args.out)
        print(f"Producing video '{out_path}' at {args.fs_out} Hz, frames={Pval.shape[0]} ...")
        playVLAMvid_fast(str(out_path), int(round(args.fs_out)), gui, Pval, args.valrect)
        print("Video produced.")

        # ---------- CONVERSION FPS 100 -> 25 ----------
        video_25fps_path = out_path.with_name(out_path.stem + "_25fps.mp4")

        cmd_fps = [
            _FFMPEG,
            "-y",
            "-i", str(out_path),
            "-filter:v", "fps=25",
            "-c:a", "copy",
            str(video_25fps_path)
        ]
        import subprocess
        subprocess.run(cmd_fps, check=True)
        print(f"25 fps video created: {video_25fps_path}")

        # ---------- DOUBLAGE AVEC essai.wav ----------
        audio_path = out_path.with_name("essai.wav")
        dubbed_path = out_path.with_name(out_path.stem + "_25fps_dubbed.mp4")

        if audio_path.exists():
            print(f"Adding audio '{audio_path.name}' to video ...")

            cmd = [
                _FFMPEG,
                "-y",
                "-i", str(video_25fps_path),
                "-i", str(audio_path),
                "-c:v", "copy",
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-shortest",
                str(dubbed_path)
            ]

            try:
                subprocess.run(cmd, check=True)
                print(f"Dubbed video created: {dubbed_path}")
            except Exception as e:
                print(f"Error while dubbing audio: {e}")

        else:
            print(f"WARNING: Audio file '{audio_path}' not found. Skipping dubbing.")
    else:
        print("Video production suppressed (--no-video).")

    # ----- Optionnel : affichage Pval (plot_Pv si disponible) -----
    # try:
        # plot_Pv(Pval, labels=['JAW', 'Body', 'Drsm', 'Tip', 'LP', 'LA', 'Hy'],
                # x_range=(0, Pval.shape[0]-1), y_range=(-4, 5), fig_number=5)
    # except Exception:
        # print("plot_Pv() introuvable ou erreur d'affichage : saut de l'affichage Pv.")

    print("Done.")


if __name__ == "__main__":
    main()
