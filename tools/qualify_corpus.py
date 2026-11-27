#!/usr/bin/env python3
# coding: utf-8
"""Qualification harness: systematic post-run verification of the batch
pipelines on a whole USC-TIMIT speaker (campaign T1, v0.2.1).

Checks, per sentence (sentences identified by the numeric key XXX_YYY so
that `usctimit_ema_f1_001_005` and `usctimit_mri_f1_001_005` match):

  wav2    <root>/MRI/Data/<spk>/wav2/*.wav        wave module: 20 kHz mono, frames > 0
  ctw     <outputs>/video/<spk>ctw/EMA/*.npy      aligned measured EMA: 6 sensors (N,2),
                                                  NaN fraction, length bounds vs .mat
  estim   <outputs>/video/<spk>ctw/ESTIM/*.npy    renormalized SPARC estimate: loadable, NaN-free
  video   <outputs>/video/<spk>ctw/{AVI,MP4}/*    exists, size floor, frame count in bounds
  dtw     <outputs>/video/<spk>/EMA/*.npy         same checks as ctw

Quality recoupment (no SPARC re-run; usc_tools.align.corr_viewer
loaders on the saved artifacts):

  r_brut  measured .mat vs ESTIM (same EMA session, no realignment)
  r_warp  ESTIM vs aligned .npy (measured warped by CTW), both on the
          .mat grid — the post-realignment estimated-vs-measured match
  lag     per-channel xcorr best lag (ESTIM vs .mat, +/-1 s search):
          inter-session offset estimate, reported in 50 Hz frames
  estimEMA log corrs: per-channel r printed by batch_estimEMA (parsed
          from the log), its native "inversion quality" metric

Performance parsing (--logs): per-step wall times from the
``run_logged.py`` START/END markers and per-pair durations from the
"EMA reference" / "Processing pair" lines.

Exit code 1 iff at least one structural FAIL (missing/corrupt output);
soft quality flags are reported but do not change the exit code.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import wave
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.usc import find_ffmpeg, outputs_dir, usc_dir  # noqa: E402
from usc_tools.align.corr_viewer import (load_any_ema, per_channel_corr,  # noqa: E402
                                         resample_to)

SENSORS = ["TT", "TD", "TB", "JAW", "UL", "LL"]
NAN_DOMINANT = 0.05          # aligned signal: flag a sensor above this NaN fraction
R_BRUT_FLAG = 0.3            # flag a sentence whose semantic r_brut is below this
LAG_FLAG_FR = 80             # flag |offset| above this (50 Hz frames; ~1.6 s)
SIZE_FLOOR = {".mp4": 50_000, ".avi": 50_000, ".wav": 10_000}
KEY_RE = re.compile(r"(\d{3}_\d{3})")


class Report:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lines = []
        self.fail = 0
        self.warn = 0

    def h(self, level, text):
        self.lines.append(f"{'#' * level} {text}")

    def row(self, text):
        self.lines.append(text)

    def failf(self, text):
        self.fail += 1
        self.lines.append(f"- **FAIL** {text}")

    def warnf(self, text):
        self.warn += 1
        self.lines.append(f"- **FLAG** {text}")

    def save(self):
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def key_of(name):
    m = KEY_RE.search(name)
    return m.group(1) if m else None


def check_step(rep, name, tree, suffix, expected_keys, per_file):
    """Per-file tree check, paired by numeric sentence key."""
    rep.h(2, f"{name} — {tree}")
    if not Path(tree).is_dir():
        rep.failf(f"output tree missing: {tree}")
        return
    got = [p for p in Path(tree).glob(f"*{suffix}")]
    got_keys = [key_of(p.stem) for p in got]
    got_keys = [k for k in got_keys if k]
    dupes = {k for k in got_keys if got_keys.count(k) > 1}
    for k in sorted(dupes):
        rep.failf(f"{name}: duplicate outputs for key {k}")
    got_set = set(got_keys)
    for k in expected_keys:
        if k not in got_set:
            rep.failf(f"{name}: missing output for sentence {k}")
    for k in got_set - set(expected_keys):
        rep.warnf(f"{name}: unexpected extra output {k}")
    n_bad = 0
    for p in got:
        k = key_of(p.stem)
        if k not in expected_keys or k in dupes:
            continue
        err = per_file(p)
        if err:
            n_bad += 1
            rep.failf(f"{name}/{p.name}: {err}")
    rep.row(f"\n{n_bad} defective / {len(expected_keys)} expected files.\n")


# ------------------------------------------------------------------ per-file
def wav2_check(path):
    try:
        with wave.open(str(path), "rb") as w:
            if w.getframerate() != 20000:
                return f"framerate {w.getframerate()} != 20000"
            if w.getnchannels() != 1:
                return f"channels {w.getnchannels()} != 1"
            if w.getnframes() <= 0:
                return "empty (0 frames)"
    except Exception as e:
        return f"unreadable wave: {e}"
    return None


def npy_dict_check(path, min_n=50):
    """Aligned / ESTIM pickled dict {sensor: (N,2)} -> error string or None."""
    try:
        obj = np.load(path, allow_pickle=True)
        item = obj.item() if obj.dtype == object else obj
        blocks = item.get("ema_blocks", item) if isinstance(item, dict) else item
        if not isinstance(blocks, dict) or not blocks:
            return "not a sensor dict"
        ns = []
        for s in SENSORS:
            if s not in blocks:
                return f"missing sensor {s}"
            sig = np.asarray(blocks[s], dtype=float)
            if sig.ndim != 2 or sig.shape[1] < 2:
                return f"sensor {s}: bad shape {sig.shape}"
            nan_frac = float(np.isnan(sig).mean())
            if nan_frac > NAN_DOMINANT:
                return f"sensor {s}: NaN fraction {nan_frac:.2f} > {NAN_DOMINANT}"
            ns.append(len(sig))
        if min(ns) < min_n:
            return f"too short: min sensor length {min(ns)} < {min_n}"
        if max(ns) - min(ns) > 2:
            return f"sensor length mismatch: {sorted(set(ns))}"
    except Exception as e:
        return f"unreadable npy: {e}"
    return None


def mat_frames(path):
    data, fs, _ = load_any_ema(path)
    return len(data), fs


def video_frame_count(path):
    try:
        import cv2
        cap = cv2.VideoCapture(str(path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return n
    except Exception:
        return -1


def ffprobe_duration(path, ffprobe):
    try:
        out = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, timeout=60, check=True)
        return float(out.stdout.strip())
    except Exception:
        return -1.0


# ------------------------------------------------------------------ quality
# Semantic channel pairing (demos/demo_b_dtw_ctw.py sparc_col): USC-TIMIT
# sensor s corresponds to the SPARC columns below. The ESTIM .npy files
# are sliced positionally by batch_estimEMA (labels TT,TD,TB over SPARC
# contents TD,TB,TT), so a corrected re-stacking is needed to compare
# sensor-to-sensor; the positional comparison is kept as the tool-native
# (shipped) metric and both are reported.
SPARC_COL_OF_USC = {"TD": 0, "TB": 2, "TT": 4, "JAW": 6, "UL": 8, "LL": 10}
# permutation from the loaded ESTIM stack (labels TT,TD,TB,JAW,UL,LL whose
# contents are SPARC TD,TB,TT,LI,UL,LL) to the USC sensor order:
ESTIM_PERM = []
for _s in SENSORS:  # TT, TD, TB, JAW, UL, LL
    _c = SPARC_COL_OF_USC[_s]
    ESTIM_PERM += [_c, _c + 1]


def restack_estim_semantic(est):
    """Loaded ESTIM (positional labels) -> columns in USC sensor order."""
    return est[:, ESTIM_PERM]


def best_lag_channel(a, b, max_lag):
    """Best |xcorr| lag and value for one channel (finite samples only)."""
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 30:
        return 0, 0.0
    a = a[mask] - a[mask].mean()
    b = b[mask] - b[mask].mean()
    n = len(a)
    d = np.sqrt(np.sum(a * a) * np.sum(b * b))
    if d == 0 or not np.isfinite(d):
        return 0, 0.0
    best_lag, best = 0, 0.0
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            cc = np.dot(a[-lag:], b[:lag]) / d
        else:
            cc = np.dot(a[:n - lag], b[lag:]) / d
        if np.isfinite(cc) and abs(cc) > abs(best):
            best, best_lag = cc, lag
    return best_lag, abs(best)


def quality_pass(rep, keys, mat_dir, est_dir, aligned_dir, dtw_dir, log_corrs):
    rep.h(2, "Quality recoupment (saved artifacts, no SPARC re-run)")
    rep.row("\nMetrics: r_brut = measured .mat vs ESTIM (same session, no "
            "realignment) ; r_warp = ESTIM vs CTW-aligned measured (both on "
            "the .mat grid) ; lag = per-channel xcorr best lag (+/-1 s "
            "search, 50 Hz frames) ; log r = batch_estimEMA's printed "
            "correlations. Each ESTIM-based metric is reported twice: with "
            "the positional labels as shipped (batch_estimEMA slices SPARC "
            "columns under USC labels) and with the semantic pairing of "
            "demos/demo_b (sparc_col: USC TT<->SPARC TTX etc.).\n")
    rows = []
    r_brut_all, r_brut_fix_all, r_warp_all, r_warp_lag_all = [], [], [], []
    r_lag_all, lag_all, lag_warp_all = [], [], []
    for k in keys:
        mat_p = None
        for p in Path(mat_dir).glob(f"*{k}.mat"):
            mat_p = p
            break
        est_p = None
        for p in Path(est_dir).glob(f"*{k}.npy"):
            est_p = p
            break
        if mat_p is None or est_p is None:
            rep.warnf(f"quality: missing inputs for {k} (mat/estim)")
            continue
        try:
            ref, fs, _ = load_any_ema(mat_p)
            est_raw, est_fs, _ = load_any_ema(est_p)
            # pickled sensor dicts hold measured-rate (~100 Hz) data: the
            # 50 Hz label from load_any_ema is wrong for pipeline outputs
            # (finding F7); resample with the true source rate
            est = resample_to(len(ref), fs, est_raw, 100.0)
            est_fix = restack_estim_semantic(est)
            entry = {"key": k}
            r_brut = per_channel_corr(ref, est)
            entry["r_brut_mean"] = float(np.abs(r_brut).mean())
            entry["r_brut_per_channel"] = np.round(r_brut, 4).tolist()
            r_brut_all.append(r_brut)
            r_brut_fix = per_channel_corr(ref, est_fix)
            entry["r_brut_fix_mean"] = float(np.abs(r_brut_fix).mean())
            entry["r_brut_fix_per_channel"] = np.round(r_brut_fix, 4).tolist()
            r_brut_fix_all.append(r_brut_fix)

            lags, r_lag = [], []
            max_lag = int(1.0 * fs)
            for c in range(ref.shape[1]):
                lg, rv = best_lag_channel(ref[:, c], est[:, c], max_lag)
                lags.append(lg)
                r_lag.append(rv)
            entry["lag_fr_50Hz"] = float(np.mean(lags) / fs * 50.0)
            entry["lag_spread_fr_50Hz"] = float((max(lags) - min(lags)) / fs * 50.0)
            entry["r_at_best_lag"] = float(np.mean(r_lag))
            lag_all.append(np.mean(lags) / fs * 50.0)
            r_lag_all.append(r_lag)

            ali_p = None
            if Path(aligned_dir).is_dir():
                for p in Path(aligned_dir).glob(f"*{k}.npy"):
                    ali_p = p
                    break
            if ali_p is not None:
                ali, ali_fs, _ = load_any_ema(ali_p)
                ali = resample_to(len(ref), fs, ali, fs)  # aligned = measured ~100 Hz
                r_warp = per_channel_corr(est_fix, ali)
                entry["r_warp_mean"] = float(np.abs(r_warp).mean())
                r_warp_all.append(r_warp)
                # absorbed inter-session offset: best xcorr lag ESTIM vs
                # aligned, per channel (zero-lag r_warp is expected LOW —
                # it compares two recording sessions)
                lags_w, r_lag_w = [], []
                for c in range(est_fix.shape[1]):
                    lg, rv = best_lag_channel(est_fix[:, c], ali[:, c],
                                              int(2.0 * fs))
                    lags_w.append(lg)
                    r_lag_w.append(rv)
                entry["lag_warp_fr_50Hz"] = float(np.mean(lags_w) / fs * 50.0)
                entry["r_warp_at_best_lag"] = float(np.mean(r_lag_w))
                lag_warp_all.append(np.mean(lags_w) / fs * 50.0)
                r_warp_lag_all.append(r_lag_w)
            if dtw_dir and Path(dtw_dir).is_dir():
                for p in Path(dtw_dir).glob(f"*{k}.npy"):
                    dtwa, _, _ = load_any_ema(p)
                    dtwa = resample_to(len(ref), fs, dtwa, fs)
                    r_dtw = per_channel_corr(est, dtwa)
                    entry["r_dtw_warp_mean"] = float(np.abs(r_dtw).mean())
                    break
            if k in log_corrs:
                entry["estimema_log_r_mean"] = float(np.abs(log_corrs[k]).mean())
                entry["estimema_log_r"] = np.round(log_corrs[k], 4).tolist()
            rows.append(entry)
        except Exception as e:
            rep.warnf(f"quality: {k} failed ({e})")

    if not rows:
        rep.warnf("quality: nothing computed")
        return rows

    def stat(v):
        v = np.asarray(v, dtype=float)
        return (f"mean {np.nanmean(v):.3f}, median {np.nanmedian(v):.3f}, "
                f"min {np.nanmin(v):.3f}, max {np.nanmax(v):.3f}")

    rep.row("")
    rep.row(f"- r_brut (mat vs ESTIM, positional labels as shipped): "
            f"{stat([e['r_brut_mean'] for e in rows])}")
    rep.row(f"- r_brut (semantic pairing, cf. demo_b sparc_col): "
            f"{stat([e['r_brut_fix_mean'] for e in rows])}")
    if r_brut_fix_all:
        per_ch_fix = np.abs(np.vstack(r_brut_fix_all)).mean(axis=0)
        rep.row("- per-sensor mean |r| brut, semantic pairing (12 channels): "
                + ", ".join(f"{l} {v:.2f}" for l, v in
                            zip([f"{s}{xy}" for s in SENSORS for xy in "xy"],
                                per_ch_fix)))
    if r_warp_all:
        rep.row(f"- r_warp (ESTIM vs aligned, semantic pairing, ZERO lag): "
                f"{stat([e['r_warp_mean'] for e in rows])} — expected LOW: "
                "two recording sessions; the CTW absorbs a real inter-session "
                "offset, so zero-lag agreement is small by construction")
    if r_warp_lag_all:
        rep.row(f"- r_warp (ESTIM vs aligned, semantic pairing, per-channel "
                f"BEST lag +/-2 s): {stat([e['r_warp_at_best_lag'] for e in rows])}")
    if lag_warp_all:
        lw = np.asarray(lag_warp_all)
        rep.row(f"- absorbed inter-session offset (ESTIM vs aligned best lag, "
                f"50 Hz frames): median {np.median(lw):+.0f}, mean {lw.mean():+.0f}, "
                f"p5 {np.percentile(lw, 5):+.0f}, p95 {np.percentile(lw, 95):+.0f} "
                f"(single-file reference: +34 fr end offset, 46 fr mean deviation)")
    if r_lag_all:
        per_ch = np.asarray(r_lag_all)
        rep.row(f"- |r| at per-channel best lag: {stat(per_ch.mean(axis=1))}")
    if lag_all:
        la = np.asarray(lag_all)
        rep.row(f"- absorbed offset lag (50 Hz frames): median {np.median(la):+.0f}, "
                f"mean {la.mean():+.0f}, p5 {np.percentile(la, 5):+.0f}, "
                f"p95 {np.percentile(la, 95):+.0f} "
                f"(single-file reference: +34 fr end offset, 46 fr mean deviation)")
    if any("estimema_log_r_mean" in e for e in rows):
        rep.row(f"- batch_estimEMA log correlations (tool-native pairing, "
                f"sign-flipped): "
                f"{stat([e.get('estimema_log_r_mean', np.nan) for e in rows])}")
    for e in rows:
        if e["r_brut_fix_mean"] < R_BRUT_FLAG:
            rep.warnf(f"quality: {e['key']} r_brut (semantic) "
                      f"{e['r_brut_fix_mean']:.3f} < {R_BRUT_FLAG}")
        if abs(e["lag_fr_50Hz"]) > LAG_FLAG_FR:
            rep.warnf(f"quality: {e['key']} lag {e['lag_fr_50Hz']:+.0f} fr "
                      f"beyond +/-{LAG_FLAG_FR} (channel spread "
                      f"{e['lag_spread_fr_50Hz']:.0f} fr)")
    rep.row("")
    return rows


# ------------------------------------------------------------------ estimEMA log
def parse_estimema_log(path):
    """Extract per-file correlation vectors printed by batch_estimEMA."""
    if not path or not Path(path).is_file():
        return {}
    out = {}
    cur = None
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.search(r"Processing pair: ref=(\S+)", line)
        if m:
            k = key_of(m.group(1))
            cur = k
            continue
        m = re.search(r"Correlations \(after possible inversion\):\s*\[([^\]]+)\]", line)
        if m and cur:
            vals = [float(x) for x in m.group(1).replace("nan", "0").split()]
            out[cur] = np.asarray(vals)
    return out


# ------------------------------------------------------------------ perf
def parse_perf(rep, logs_dir):
    rep.h(2, "Performance (parsed from run_logged.py timestamps)")
    logs = sorted(Path(logs_dir).glob("t1_step*.log"))
    if not logs:
        rep.warnf("no t1_step*.log found")
        return
    pat_a = re.compile(r"^\[(\d\d:\d\d:\d\d)\].*EMA reference: (\S+)")
    pat_b = re.compile(r"^\[(\d\d:\d\d:\d\d)\].*Processing pair: ref=(\S+)")
    for log in logs:
        walls, pairs = [], []
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if "END:" in line:
                m = re.search(r"wall (\d\d):(\d\d):([\d.]+)", line)
                if m:
                    walls.append(int(m.group(1)) * 3600 + int(m.group(2)) * 60
                                 + float(m.group(3)))
            m = pat_a.match(line) or pat_b.match(line)
            if m:
                pairs.append((m.group(1), m.group(2)))
        rep.row(f"\n### {log.name}")
        if walls:
            w = walls[0]
            rep.row(f"- wall {int(w // 3600):02d}:{int(w % 3600 // 60):02d}:{w % 60:04.1f}"
                    f" ; pairs: {len(pairs)}")
        if len(pairs) > 1:
            def sec(t):
                hh, mm, ss = map(int, t.split(":"))
                return hh * 3600 + mm * 60 + ss
            durs = []
            for (t1, n1), (t2, n2) in zip(pairs, pairs[1:]):
                d = sec(t2) - sec(t1)
                if d < 0:  # midnight wrap
                    d += 86400
                durs.append((n1, d))
            ds = np.array([d for _, d in durs])
            rep.row(f"- per-pair duration: median {np.median(ds):.0f} s, "
                    f"mean {ds.mean():.0f} s, min {ds.min()} s, max {ds.max()} s")
            slowest = sorted(durs, key=lambda x: -x[1])[:5]
            rep.row("- slowest pairs: " + ", ".join(f"{key_of(n) or n} {d} s"
                                                    for n, d in slowest))


def disk_memo(rep, outputs):
    rep.h(2, "Disk memo")
    total = 0
    for p in sorted(Path(outputs).rglob("*")):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    rep.row(f"\n`{outputs}` total: {total / 1e6:.1f} MB\n")


# ------------------------------------------------------------------ main
args = None


def main():
    global args
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--speaker", default="F1")
    ap.add_argument("--usc-timit-root", default=None)
    ap.add_argument("--outputs-dir", default=None)
    ap.add_argument("--report", default=None,
                    help="markdown report path (default: <outputs>/qualification/T1_report.md)")
    ap.add_argument("--logs", default=None, help="qualification log folder for perf parsing")
    ap.add_argument("--estimema-log", default=None,
                    help="batch_estimEMA log to parse for its printed correlations")
    ap.add_argument("--json-out", default=None, help="optional machine-readable summary")
    ap.add_argument("--skip-videos", action="store_true",
                    help="skip frame-count/ffprobe checks (slow)")
    args = ap.parse_args()

    root = args.usc_timit_root
    out = outputs_dir(args.outputs_dir)
    rep = Report(args.report or (out / "qualification" / "T1_report.md"))

    mat_dir = usc_dir("mat", speaker=args.speaker, cli_root=root)
    ema_wav_dir = usc_dir("ema_wav", speaker=args.speaker, cli_root=root)
    avi_dir = usc_dir("mri_avi", speaker=args.speaker, cli_root=root)
    keys_mat = {key_of(p.stem) for p in mat_dir.glob("*.mat")}
    keys_wav = {key_of(p.stem) for p in ema_wav_dir.glob("*.wav")}
    keys_avi = {key_of(p.stem) for p in avi_dir.glob("*.avi")}

    rep.h(1, f"T1 qualification report — speaker {args.speaker}")
    rep.row(f"\nGenerated {datetime.now():%Y-%m-%d %H:%M:%S}  \n"
            f"corpus root: `{root or '($USCTIMIT_ROOT)'}`  \n"
            f"outputs: `{out}`  \n"
            f"corpus keys: {len(keys_mat)} .mat / {len(keys_wav)} ema wav / "
            f"{len(keys_avi)} avi_25Hz\n")
    if keys_mat != keys_wav or keys_mat != keys_avi:
        rep.failf("pairing: key sets differ across mat/ema-wav/avi trees")
    keys = sorted(keys_mat)

    # --- wav2 ---------------------------------------------------------
    wav2 = usc_dir("mri_wav2", speaker=args.speaker, cli_root=root)
    check_step(rep, "wav2 (extractavi2wav)", wav2, ".wav", keys_avi, wav2_check)

    # --- aligned EMA (CTW / DTW) ----------------------------------------
    ali_dir = out / "video" / f"{args.speaker}ctw" / "EMA"

    def ali_check(p):
        err = npy_dict_check(p)
        if err:
            return err
        k = key_of(p.stem)
        mat_p = next((q for q in Path(mat_dir).glob(f"*{k}.mat")), None)
        if mat_p is not None:
            n_mat, _ = mat_frames(mat_p)
            data, _, _ = load_any_ema(p)
            ratio = len(data) / max(n_mat, 1)
            if not 0.3 < ratio < 3.0:
                return f"length {len(data)} vs .mat {n_mat} (ratio {ratio:.2f} out of bounds)"
        return None

    check_step(rep, "aligned EMA (batch_ctw2ema)", ali_dir, ".npy", keys_mat, ali_check)

    # --- ESTIM ----------------------------------------------------------
    est_dir = out / "video" / f"{args.speaker}ctw" / "ESTIM"
    check_step(rep, "ESTIM (batch_estimEMA)", est_dir, ".npy", keys_mat,
               lambda p: npy_dict_check(p, min_n=100))

    # --- DTW aligned EMA -------------------------------------------------
    dtw_dir = out / "video" / args.speaker / "EMA"
    check_step(rep, "aligned EMA (batch_dtw2ema)", dtw_dir, ".npy", keys_mat, ali_check)

    # --- videos ----------------------------------------------------------
    if not args.skip_videos:
        ff = find_ffmpeg()
        ffprobe = str(Path(ff).with_name("ffprobe.exe"))
        for kind in ("AVI", "MP4"):
            tree = out / "video" / f"{args.speaker}ctw" / kind

            def vid_check(p, kind=kind):
                if p.stat().st_size < SIZE_FLOOR[p.suffix.lower()]:
                    return f"suspiciously small ({p.stat().st_size} B)"
                n = video_frame_count(p)
                if n <= 0:
                    return "frame count unreadable"
                if n < 50:
                    return f"only {n} frames"
                if kind == "MP4":
                    d = ffprobe_duration(p, ffprobe)
                    if d <= 0:
                        return "ffprobe duration unreadable"
                return None

            check_step(rep, f"video {kind} (batch_ctw2video)", tree,
                       f".{kind.lower()}", keys_avi, vid_check)

    # --- quality recoupment ----------------------------------------------
    log_corrs = parse_estimema_log(args.estimema_log)
    rows = quality_pass(rep, keys, mat_dir, est_dir, ali_dir, dtw_dir, log_corrs)

    # --- performance + disk ------------------------------------------------
    if args.logs:
        parse_perf(rep, args.logs)
    disk_memo(rep, out)

    rep.h(2, "Verdict")
    rep.row(f"\n- structural FAILs: {rep.fail}  \n- quality flags: {rep.warn}\n")
    rep.save()

    if args.json_out:
        summary = {
            "speaker": args.speaker,
            "n_keys": len(keys),
            "fails": rep.fail,
            "flags": rep.warn,
            "quality": rows,
        }
        Path(args.json_out).write_text(json.dumps(summary, indent=1),
                                       encoding="utf-8")
    print(f"[qualify_corpus] FAILs: {rep.fail}, FLAGs: {rep.warn}, "
          f"report: {rep.path}")
    return 1 if rep.fail else 0


if __name__ == "__main__":
    sys.exit(main())
