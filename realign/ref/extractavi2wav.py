#!/usr/bin/env python3
# coding: utf-8

import subprocess
from pathlib import Path
import re
import shutil
import sys
import os
from scipy.io.wavfile import write as wavwrite


# --- Répertoires (paramétrables) ---
import argparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.usc import usc_dir

_p = argparse.ArgumentParser(
    description="Extraction de l'audio des AVI IRM (avi_withaudio) vers wav2/ (20 kHz mono).")
_p.add_argument("--usc-timit-root", default=None)
_p.add_argument("--speaker", default="F1")
_a, _ = _p.parse_known_args()

avi_dir = usc_dir("mri_avi_audio", speaker=_a.speaker, cli_root=_a.usc_timit_root)
wav_dir = usc_dir("mri_wav2", speaker=_a.speaker, cli_root=_a.usc_timit_root)
wav_dir.mkdir(parents=True, exist_ok=True)

# --- Paramètres ---
TARGET_FS = 20000  # 20 kHz
CHANNELS = 1       # mono
FFMPEG_BIN = "ffmpeg"  # ou chemin complet vers ffmpeg.exe

# --- Helpers ---
def find_ffmpeg():
    """Vérifie que ffmpeg est disponible."""
    if shutil.which(FFMPEG_BIN) is not None:
        return FFMPEG_BIN
    # tenter quelques chemins courants sous Windows (optionnel)
    common_paths = [
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        r"C:\ffmpeg\bin\ffmpeg.exe",
    ]
    for p in common_paths:
        if Path(p).exists():
            return p
    return None


def extract_fname_strict(filename):
    """
    Extraction stricte :
    On récupère exactement les deux blocs numériques avant 'withaudio'.
    Exemple :
      usctimit_mri_f1_451_455_withaudio.avi → 451_455
    """
    name = os.path.splitext(filename)[0]
    parts = name.split("_")

    # On recherche un motif ..._<num1>_<num2>_withaudio
    if len(parts) < 4:
        return None

    # Num1 = avant dernier bloc
    # Num2 = bloc encore avant
    num1 = parts[-3]
    num2 = parts[-2]

    # Vérification stricte (doivent être numériques)
    if not (num1.isdigit() and num2.isdigit()):
        return None

    return f"{num1}_{num2}"



def extract_audio_with_ffmpeg(src_avi: Path, dst_wav: Path, fs=TARGET_FS, channels=CHANNELS, ffmpeg_bin="ffmpeg"):
    """
    Utilise ffmpeg pour extraire l'audio en .wav, fs échantillonnage, mono/stereo.
    Renvoie True si ok, False sinon.
    """
    # ligne ffmpeg :
    # -y overwrite, -i input, -vn(no video), -ar sample rate, -ac channels, -f wav output
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i", str(src_avi),
        "-vn",
        "-ar", str(fs),
        "-ac", str(channels),
        "-loglevel", "error",  # réduire la verbosité
        str(dst_wav)
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return True
    except subprocess.CalledProcessError as e:
        print(f"!!! ffmpeg failed for {src_avi.name} -> returncode {e.returncode}. stderr:\n{e.stderr.decode('utf-8', errors='ignore')}")
        return False
    except FileNotFoundError:
        print("ffmpeg not found. Set FFMPEG_BIN to the full path of ffmpeg executable.")
        return False

# --- Main ---
ff = find_ffmpeg()
if ff is None:
    print("ffmpeg introuvable. Installe ffmpeg et/ou ajoute-le au PATH.")
    sys.exit(1)
else:
    print("Utilisation de ffmpeg :", ff)

n_done = 0
n_failed = 0

for avi_file in sorted(avi_dir.glob("*.avi")):
    print(f"Traitement : {avi_file.name}")
    fname = extract_fname_strict(avi_file.name)
    wav_out = wav_dir / f"usctimit_mri_f1_{fname}.wav"

    # Si le wav existe déjà, on l'ignore (ou override si on veut)
    if wav_out.exists():
        print(f" → Ignoré (déjà présent) : {wav_out.name}")
        continue

    ok = extract_audio_with_ffmpeg(avi_file, wav_out, fs=TARGET_FS, channels=CHANNELS, ffmpeg_bin=ff)
    if ok:
        print(f" → OK : {wav_out.name}")
        n_done += 1
    else:
        print(f" !!! Erreur sur {avi_file.name}")
        n_failed += 1

print("Extraction terminée. OK:", n_done, "Échecs:", n_failed)
