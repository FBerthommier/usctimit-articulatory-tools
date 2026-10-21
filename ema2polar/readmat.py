import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat

def read_ema_and_audio(filepath):
    mat = loadmat(filepath)
    ema_key = next((k for k in mat if not k.startswith("__")), None)
    if not ema_key:
        raise ValueError("Structure EMA non trouvée.")

    ema_blocks = mat[ema_key]
    n_blocks = ema_blocks.shape[1]
    channel_data = {}

    for i in range(n_blocks):
        ema_struct = ema_blocks[0, i]
        name = ema_struct['NAME'][0] if ema_struct['NAME'].size > 0 else f"Block_{i}"
        srate = float(ema_struct['SRATE'][0, 0])
        signal = ema_struct['SIGNAL']
        channel_data[name.upper()] = {
            'srate': srate,
            'signal': signal
        }

    return channel_data


def plot_ema_and_audio(channel_data):
    articulatory_channels = {k: v for k, v in channel_data.items() if k != 'AUDIO'}
    n = len(articulatory_channels) + (1 if 'AUDIO' in channel_data else 0)
    fig, axes = plt.subplots(n, 1, figsize=(10, 2.5 * n), sharex=True)
    if n == 1:
        axes = [axes]

    idx = 0
    # Audio en haut
    if 'AUDIO' in channel_data:
        audio = channel_data['AUDIO']
        t_audio = np.arange(audio['signal'].shape[0]) / audio['srate']
        axes[0].plot(t_audio, audio['signal'][:, 0], color='gray')
        axes[0].set_ylabel("AUDIO")
        axes[0].set_title("Piste audio")
        axes[0].grid(True)
        idx = 1

    # Articulateurs
    for i, (name, data) in enumerate(articulatory_channels.items()):
        ax = axes[idx]
        t = np.arange(data['signal'].shape[0]) / data['srate']
        ax.plot(t, data['signal'][:, 0], label='X')
        ax.plot(t, data['signal'][:, 1], label='Y')
        ax.plot(t, data['signal'][:, 2], label='Z')
        ax.set_ylabel(name)
        ax.legend(loc='upper right')
        ax.grid(True)
        idx += 1

    axes[-1].set_xlabel("Temps (s)")
    fig.suptitle("Piste audio et données EMA par canal", fontsize=14)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()


# === Utilisation ===
if __name__ == "__main__":
    import argparse
    from pathlib import Path

    _p = argparse.ArgumentParser(description="Lecture et tracé d'un .mat USC-TIMIT (canaux EMA + audio).")
    _p.add_argument("mat", nargs="?", default=str(Path(__file__).resolve().parents[1] / "tests" / "usctimit_ema_f1_001_005.mat"))
    _a, _ = _p.parse_known_args()
    channel_data = read_ema_and_audio(_a.mat)
    plot_ema_and_audio(channel_data)
