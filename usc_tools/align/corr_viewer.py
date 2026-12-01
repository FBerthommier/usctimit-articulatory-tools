# -*- coding: utf-8 -*-
"""Local correlation explorer: measured EMA (.mat) vs estimated EMA (.npy).

Interactive (default) or headless (``--no-show``) exploration of how well
an estimated trajectory tracks a reference over time:

  * per-channel Pearson correlations (whole file);
  * sliding-window mean |r| with adjustable window/position;
  * local lag estimated by cross-correlation inside the window;
  * optional third trace: an *aligned* .npy (realignment output).

Inputs: --ref takes a USC-TIMIT .mat (sensors stacked in USC order,
≈100 Hz); --est/--aligned take a (L, 12) array @ 50 Hz (SPARC output
order) or a pickled {sensor: (N, 2)} / {'ema_blocks': ...} dict produced
by the align pipelines. Columns are compared positionally (0-11); the
axis labels show each source's own channel naming.

Menu mode: launched with no argument, the files are chosen through the
usc_tools.gui pickers (reference .mat, estimated .npy, optional aligned
.npy — cancelling the third picker skips the trace).

Examples:
    python usc_tools/align/corr_viewer.py                       # menu mode
    python -m usc_tools.align.corr_viewer --ref tests/usctimit_ema_f1_001_005.mat \\
        --est tests/fixtures/sparc_ref_ema.npy
    # headless export (CI-friendly): PNG + CSV, no window
    python -m usc_tools.align.corr_viewer --ref ... --est ... --no-show \\
        --export-prefix outputs/corr_view
"""
import sys
import argparse
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.usc import SPARC_EMA_CHANNELS_12, USC_EMA_SENSORS  # noqa: E402

DEFAULT_WINDOW_S = 2.0
DEFAULT_MAX_LAG_S = 1.0


# ------------------------------------------------------------------ loaders
def load_any_ema(path):
    """Any supported EMA source -> (data (N, D), fs, labels list)."""
    path = Path(path)
    if path.suffix == ".mat":
        from usc_tools.io.ema import load_usctimit_channels
        channels, srate = load_usctimit_channels(str(path))
        sensors = [s for s in USC_EMA_SENSORS if s in channels]
        data = np.hstack([channels[s] for s in sensors])
        labels = [f"{s}-{xy}" for s in sensors for xy in ("x", "y")]
        return data, float(srate), labels
    obj = np.load(path, allow_pickle=True)
    if obj.dtype == object:  # pickled dict
        item = obj.item()
        blocks = item.get("ema_blocks", item)
        sensors = [s for s in USC_EMA_SENSORS if s in blocks]
        data = np.hstack([np.asarray(blocks[s])[:, :2] for s in sensors])
        labels = [f"{s}-{xy}" for s in sensors for xy in ("x", "y")]
        # Pipeline dict pickles hold measured-rate data (~100 Hz): the
        # aligned .npy (save_ema_npy: warped .mat) and the batch_estimEMA
        # outputs (50->100 Hz upsampled) — SPARC-rate arrays are the plain
        # (L, 12) .npy handled below, not dicts
        return data, 100.0, labels
    data = np.asarray(obj, dtype=float)
    if data.ndim != 2:
        raise ValueError(f"{path}: expected a 2-D array, got {data.shape}")
    labels = (SPARC_EMA_CHANNELS_12 if data.shape[1] == 12
              else [f"ch{i + 1}" for i in range(data.shape[1])])
    return data, 50.0, labels


def resample_to(ref_len, ref_fs, tar, tar_fs):
    """Resample tar onto the exact ref frame grid (linear, by duration)."""
    n_in = len(tar)
    if n_in == 0:
        return np.zeros((ref_len, tar.shape[1]))
    t_in = np.arange(n_in) / tar_fs
    t_out = np.clip(np.arange(ref_len) / ref_fs, t_in[0], t_in[-1])
    out = np.zeros((ref_len, tar.shape[1]))
    for c in range(tar.shape[1]):
        out[:, c] = np.interp(t_out, t_in, tar[:, c])
    return out


# ------------------------------------------------------------ correlations
def per_channel_corr(ref, est):
    """Pearson r per column (NaN -> 0)."""
    n = min(len(ref), len(est))
    r = [np.corrcoef(ref[:n, c], est[:n, c])[0, 1]
         for c in range(ref.shape[1])]
    return np.nan_to_num(np.asarray(r), nan=0.0)


def sliding_corr(ref, est, fs, win_samples, hop_samples):
    """Mean |r| per window -> (window centers in s, values)."""
    n = min(len(ref), len(est))
    centers, values = [], []
    for start in range(0, max(n - win_samples + 1, 1), hop_samples):
        stop = min(start + win_samples, n)
        if stop - start < 3:
            break
        r = per_channel_corr(ref[start:stop], est[start:stop])
        centers.append((start + stop) / 2 / fs)
        values.append(np.abs(r).mean())
    return np.asarray(centers), np.asarray(values)


def local_lag(ref, est, max_lag_samples):
    """Mean per-channel xcorr lag (frames) inside the current window."""
    n = min(len(ref), len(est))
    # the search range cannot exceed the window: the slider allows
    # windows (0.5 s) shorter than the default max lag (1 s)
    max_lag_samples = min(max_lag_samples, max(n - 1, 0))
    lags = []
    for c in range(ref.shape[1]):
        a = ref[:n, c] - ref[:n, c].mean()
        b = est[:n, c] - est[:n, c].mean()
        denom = np.sqrt((a * a).sum() * (b * b).sum())
        if denom == 0:
            continue
        best_lag, best = 0, -np.inf
        for lag in range(-max_lag_samples, max_lag_samples + 1):
            if lag < 0:
                cc = np.dot(a[-lag:], b[:lag]) / denom
            else:
                cc = np.dot(a[:n - lag], b[lag:]) / denom
            if cc > best:
                best, best_lag = cc, lag
        lags.append(best_lag)
    return float(np.mean(lags)) if lags else 0.0


# ------------------------------------------------------------------ viewer
def make_layout():
    """Create the explorer figure + its three plotting axes (once)."""
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(12.5, 7))
    gs = fig.add_gridspec(3, 2, height_ratios=[3, 2, 0.9],
                          hspace=0.55, wspace=0.25)
    ax_tr = fig.add_subplot(gs[:, 0])
    ax_bar = fig.add_subplot(gs[0, 1])
    ax_win = fig.add_subplot(gs[1, 1])
    return fig, ax_tr, ax_bar, ax_win


def draw_state(ax_tr, ax_bar, ax_win, ref, est, aligned, ref_labels,
               est_labels, fs, channel, win_s, pos_s,
               max_lag_s=DEFAULT_MAX_LAG_S):
    """(Re)draw the three axes for the current slider state."""
    r_all = per_channel_corr(ref, est)
    win = int(round(win_s * fs))
    centers, series = sliding_corr(ref, est, fs, win, max(win // 2, 1))

    i0, i1 = int(pos_s * fs), min(int((pos_s + win_s) * fs), len(ref))
    n = min(len(ref), len(est))
    t = np.arange(n) / fs
    ax_tr.cla()
    ax_tr.plot(t[:n], ref[:n, channel], lw=1.0, color="tab:blue",
               label=f"ref {ref_labels[channel]}")
    ax_tr.plot(t[:n], est[:n, channel], lw=1.0, alpha=0.85,
               color="tab:orange", label=f"est {est_labels[channel]}")
    if aligned is not None:
        ax_tr.plot(t[:n], aligned[:n, channel], lw=1.0, alpha=0.7,
                   color="tab:green", label="aligned")
    ax_tr.axvspan(i0 / fs, i1 / fs, color="gold", alpha=0.2)
    r_win = per_channel_corr(ref[i0:i1], est[i0:i1])
    lag = local_lag(ref[i0:i1], est[i0:i1], int(max_lag_s * fs))
    ax_tr.set_title(f"channel {channel} — window |r| mean "
                    f"{np.abs(r_win).mean():.3f}, local lag {lag:+.0f} fr "
                    f"({lag / fs:+.2f} s)", fontsize=10)
    ax_tr.set_xlabel("time (s)")
    ax_tr.legend(fontsize=8, loc="upper right")
    ax_tr.grid(alpha=0.3)

    ax_bar.cla()
    colors = ["tab:red" if v < 0 else "tab:blue" for v in r_all]
    ax_bar.bar(range(len(r_all)), r_all, color=colors)
    ax_bar.axhline(0, color="k", lw=0.5)
    ax_bar.set_title("per-channel r (whole file)", fontsize=9)
    ax_bar.set_xticks(range(len(r_all)))
    ax_bar.set_xticklabels([l.split("-")[0] for l in ref_labels],
                           rotation=45, fontsize=7)

    ax_win.cla()
    ax_win.plot(centers, series, lw=1.2, color="tab:purple")
    ax_win.axvline(pos_s + win_s / 2, color="gold")
    ax_win.set_title(f"sliding mean |r| (window {win_s:.1f} s)", fontsize=9)
    ax_win.set_xlabel("window center (s)")
    ax_win.set_ylim(0, 1)
    ax_win.grid(alpha=0.3)
    return r_all, (centers, series)


def export_csv(path, r_all, ref_labels, centers, series):
    import csv
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["channel", "label", "r_whole_file"])
        for i, r in enumerate(r_all):
            writer.writerow([i, ref_labels[i], f"{r:.6f}"])
        writer.writerow([])
        writer.writerow(["window_center_s", "mean_abs_r"])
        for c, v in zip(centers, series):
            writer.writerow([f"{c:.3f}", f"{v:.6f}"])


def add_interactive_sliders(fig, n_channels, duration, channel, window_s):
    """Create the three sliders with their labels ABOVE the bars (the
    default left-side labels overlap the previous slider's value text);
    returns (s_channel, s_window, s_position)."""
    from matplotlib.widgets import Slider
    fig.subplots_adjust(bottom=0.22)
    ax_ch = fig.add_axes([0.13, 0.06, 0.24, 0.03])
    ax_win_s = fig.add_axes([0.40, 0.06, 0.24, 0.03])
    ax_pos = fig.add_axes([0.69, 0.06, 0.24, 0.03])
    s_ch = Slider(ax_ch, "channel", 0, n_channels - 1,
                  valinit=channel, valstep=1)
    s_win = Slider(ax_win_s, "window s", 0.5, min(10.0, duration),
                   valinit=window_s)
    s_pos = Slider(ax_pos, "position s", 0.0,
                   max(duration - window_s, 0.0), valinit=0.0)
    for s in (s_ch, s_win, s_pos):
        s.label.set_position((0.0, 1.4))          # above the bar, left
        s.label.set_horizontalalignment("left")
        s.label.set_verticalalignment("bottom")
        s.label.set_fontsize(8)
        s.valtext.set_fontsize(8)                 # value at the bar's end
    return s_ch, s_win, s_pos


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Local correlation explorer: EMA .mat vs estimated .npy.")
    parser.add_argument("--ref", default=None, help="reference USC-TIMIT .mat")
    parser.add_argument("--est", default=None,
                        help="estimated EMA .npy ((L,12) @ 50 Hz or pickled dict)")
    parser.add_argument("--aligned", default=None,
                        help="optional aligned .npy (realignment output)")
    parser.add_argument("--window-s", type=float, default=DEFAULT_WINDOW_S)
    parser.add_argument("--channel", type=int, default=0)
    parser.add_argument("--export-prefix", default=None,
                        help="write <prefix>.png and <prefix>.csv")
    parser.add_argument("--no-show", action="store_true",
                        help="headless: export only, do not open a window")
    args = parser.parse_args(argv)

    if args.ref is None or args.est is None:
        if args.no_show:
            parser.error("--ref and --est are required with --no-show")
        from usc_tools import gui
        ref_path = gui.pick_file_or_exit("Reference EMA (.mat)", kind="mat")
        est_path = gui.pick_file_or_exit("Estimated EMA (.npy)", kind="npy")
        aligned_path = gui.pick_file("Aligned EMA (.npy, optional)", kind="npy")
        args.aligned = str(aligned_path) if aligned_path else args.aligned
        args.ref, args.est = str(ref_path), str(est_path)

    ref, fs, ref_labels = load_any_ema(args.ref)
    est, est_fs, est_labels = load_any_ema(args.est)
    if ref.shape[1] != est.shape[1]:
        sys.exit(f"[corr_viewer] channel count mismatch: ref "
                 f"{ref.shape[1]} vs est {est.shape[1]}")
    est = resample_to(len(ref), fs, est, est_fs)
    aligned = None
    if args.aligned:
        aligned, al_fs, _ = load_any_ema(args.aligned)
        aligned = resample_to(len(ref), fs, aligned, al_fs)

    print(f"[corr_viewer] ref {args.ref}: {ref.shape} @ {fs:.2f} Hz")
    print(f"[corr_viewer] est {args.est}: resampled to the ref grid")
    r_all = per_channel_corr(ref, est)
    print(f"[corr_viewer] whole-file |r|: mean {np.abs(r_all).mean():.3f}, "
          f"max {np.abs(r_all).max():.3f}, min {np.abs(r_all).min():.3f}")

    if not args.no_show:
        try:
            import matplotlib
            matplotlib.use("TkAgg")
        except Exception:
            pass  # keep whatever headless backend is active
    fig, ax_tr, ax_bar, ax_win = make_layout()
    r_all, (centers, series) = draw_state(
        ax_tr, ax_bar, ax_win, ref, est, aligned, ref_labels, est_labels,
        fs, channel=args.channel, win_s=args.window_s, pos_s=0.0)

    if args.export_prefix:
        prefix = Path(args.export_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(f"{prefix}.png", dpi=110)
        export_csv(f"{prefix}.csv", r_all, ref_labels, centers, series)
        print(f"[corr_viewer] exported {prefix}.png / {prefix}.csv")

    if args.no_show:
        return 0

    # interactive: sliders for channel / window / position
    import matplotlib.pyplot as plt
    duration = len(ref) / fs
    s_ch, s_win, s_pos = add_interactive_sliders(
        fig, ref.shape[1], duration, args.channel, args.window_s)

    def refresh(_val=None):
        win_s = float(s_win.val)
        pos_s = min(float(s_pos.val), max(duration - win_s, 0.0))
        draw_state(ax_tr, ax_bar, ax_win, ref, est, aligned, ref_labels,
                   est_labels, fs, channel=int(s_ch.val), win_s=win_s,
                   pos_s=pos_s)
        fig.canvas.draw_idle()

    s_ch.on_changed(refresh)
    s_win.on_changed(refresh)
    s_pos.on_changed(refresh)
    fig.canvas.manager.set_window_title("corr_viewer — local EMA correlation")
    plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
