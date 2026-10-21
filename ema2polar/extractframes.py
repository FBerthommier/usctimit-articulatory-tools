import numpy as np
import scipy.io
import soundfile as sf
import os

def extract_reference_frames(mat_file, time_ms, nb_frames=15, output_prefix='ref_example'):
    # Chargement du fichier .mat
    mat = scipy.io.loadmat(mat_file)
    ema_key = [k for k in mat.keys() if not k.startswith("__")][0]
    ema_struct = mat[ema_key]

    # Lecture des canaux dans un dictionnaire
    channel_dict = {}
    for i in range(ema_struct.shape[1]):
        name_chan = ema_struct[0, i]['NAME'][0]
        if name_chan != 'AUDIO':
            srate = float(ema_struct[0, i]['SRATE'][0][0])
            signal = np.array(ema_struct[0, i]['SIGNAL'])
            channel_dict[name_chan] = {'srate': srate, 'signal': signal}
        else:
            audio_srate = float(ema_struct[0, i]['SRATE'][0][0])
            audio_signal = np.array(ema_struct[0, i]['SIGNAL']).flatten()

    # Vérification des canaux
    required_channels = ['TT', 'TB', 'TD', 'JAW']
    if not all(k in channel_dict for k in required_channels):
        print(f"❌ Fichier incomplet : canaux requis manquants dans {mat_file}")
        return

    TT = channel_dict['TT']['signal']
    TB = channel_dict['TB']['signal']
    TD = channel_dict['TD']['signal']
    JH = channel_dict['JAW']['signal']  # forme attendue : (N, 2)
    ema_srate = srate  # identique pour tous les canaux EMA

    # Conversion temps en index
    frame_index = int(time_ms * ema_srate / 1000)
    half = nb_frames // 2
    start = max(0, frame_index - half)
    end = start + nb_frames

    # Vérification des bornes
    if end > TT.shape[0]:
        print("⚠️ Trames demandées hors limites.")
        return

    # Extraction
    TT_frames = TT[start:end,:2]
    TB_frames = TB[start:end,:2]
    TD_frames = TD[start:end,:2]
    JH_frames = JH[start:end,:2]

    data_to_save = {
        'TT': TT_frames,
        'TB': TB_frames,
        'TD': TD_frames,
        'JH': JH_frames,  # (nb_frames, 2)
        'frame_index': frame_index,
        'time_ms': time_ms,
        'ema_srate': ema_srate
    }

    npy_file = output_prefix + '_ema.npy'
    np.save(npy_file, data_to_save)
    print(f"✅ Données EMA enregistrées : {npy_file} ({TT_frames.shape[0]} trames)")

    # Extraction audio associée
    time_center = frame_index / ema_srate
    audio_center = int(time_center * audio_srate)
    margin = int((nb_frames / ema_srate) * audio_srate // 2)
    audio_start = max(0, audio_center - margin)
    audio_end = min(len(audio_signal), audio_center + margin)
    audio_segment = audio_signal[audio_start:audio_end]

    audio_output = output_prefix + '_audio.wav'
    sf.write(audio_output, audio_segment, int(audio_srate))
    print(f"✅ Segment audio enregistré : {audio_output} (durée: {len(audio_segment) / audio_srate:.2f}s)")

# Exemple d'utilisation (paramétrable par CLI) :
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.usc import usc_dir

_p = argparse.ArgumentParser(
    description="Extraction d'un extrait EMA (.mat) + segment audio en .npy/.wav (référence pour comparaison vidéo).")
_p.add_argument("--usc-timit-root", default=None)
_p.add_argument("--speaker", default="F1")
_p.add_argument("--stem", default="usctimit_ema_f1_041_045", help="Préfixe du fichier .mat")
_p.add_argument("--time-ms", type=int, default=1517)
_p.add_argument("--nb-frames", type=int, default=15)
_p.add_argument("--output-prefix", default="ref_example")
_a, _ = _p.parse_known_args()

extract_reference_frames(
    mat_file=usc_dir("mat", speaker=_a.speaker, cli_root=_a.usc_timit_root) / f"{_a.stem}.mat",
    time_ms=_a.time_ms,
    nb_frames=_a.nb_frames,
    output_prefix=_a.output_prefix
)
