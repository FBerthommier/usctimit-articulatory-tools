#!/usr/bin/env python3
# coding: utf-8
"""T4 composite/warp rendering qualification driver (campaign v0.2.1).

Sections:

  composites   make_video_ema_irm.bat (x4 @ 25 fps) on 3 real F1 sentences
               (001_005 start, 146_150 middle, 346_350 end — the latter has
               the known ~+1.64 s inter-session offset) + ffprobe contract
               (h264 yuv420p, AAC 44100 stereo, 1400x600, duration within
               +/-0.5 s of the AVI, audio peak > -10 dBFS) + 5 sample frames
               per video extracted as visual evidence
  warp_chain   wrapvideo -> slowirm -> sidebyside chained on 1 real sentence
               (each output feeds the next step)
  polar        ema2polar --stride 40 on 3 sentences (GIF < 5 MB, phoneme
               labels from .trans) + extractframes on 1 sentence
               + cumlangue --speaker F5 (matrix (7, N) check)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

LINES = []
LOGDIR = REPO / "outputs" / "qualification" / "logs"
T4DIR = REPO / "outputs" / "qualification" / "t4"


def emit(text=""):
    print(text, flush=True)
    LINES.append(text)


def run_logged(name, cmd, env_extra=None, timeout=3600, cwd=REPO):
    LOGDIR.mkdir(parents=True, exist_ok=True)
    log = LOGDIR / f"t4_{name}.log"
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("PYTHONUTF8", "1")
    if env_extra:
        env.update(env_extra)
    with log.open("w", encoding="utf-8", errors="replace") as fh:
        fh.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] START {' '.join(cmd)}\n")
        fh.flush()
        p = subprocess.run(cmd, cwd=str(cwd), env=env, text=True,
                           encoding="utf-8", errors="replace",
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=timeout)
        fh.write(p.stdout or "")
        fh.write(f"\n[{datetime.now():%H:%M:%S}] END rc={p.returncode}\n")
    return p, (p.stdout or "")


def ffprobe(path, ffprobe_bin, entries="stream=codec_name,codec_type,width,height,pix_fmt,"
            "sample_rate,channels:format=duration"):
    p = subprocess.run([ffprobe_bin, "-v", "error", "-show_entries", entries,
                        "-of", "json", str(path)],
                       capture_output=True, text=True, timeout=120)
    return json.loads(p.stdout or "{}")


def audio_peak_dbfs(path, ffmpeg):
    p = subprocess.run([ffmpeg, "-i", str(path), "-map", "0:a:0",
                        "-af", "volumedetect", "-f", "null", "-"],
                       capture_output=True, text=True, timeout=300)
    m = re.search(r"max_volume:\s*(-?[\d.]+) dB", p.stderr)
    return float(m.group(1)) if m else None


def sec_composites(root, ffmpeg, ffprobe_bin, stems):
    emit("## composites — make_video_ema_irm.bat on real F1 sentences (x4 @ 25 fps)\n")
    results = {}
    for s in stems:
        t0 = time.perf_counter()
        p, out = run_logged(f"composite_{s}",
                            ["cmd", "/c", str(REPO / "make_video_ema_irm.bat"),
                             s, "F1"],
                            env_extra={"USCTIMIT_ROOT": str(root),
                                       "FFMPEG_PATH": ffmpeg})
        mp4 = REPO / "outputs" / "video_ema_irm" / f"usctimit_ema_f1_{s}" / \
            f"usctimit_ema_f1_{s}_ema_irm.mp4"
        emit(f"### {s}")
        emit(f"- exit code {p.returncode} ({time.perf_counter() - t0:.0f} s), "
             f"MP4 exists: {mp4.is_file()}")
        if not mp4.is_file():
            results[s] = False
            emit("")
            continue
        info = ffprobe(mp4, ffprobe_bin)
        streams = {st.get("codec_type"): st for st in info.get("streams", [])}
        v, a = streams.get("video", {}), streams.get("audio", {})
        dur = float(info.get("format", {}).get("duration", -1))
        checks = {
            "h264": v.get("codec_name") == "h264",
            "yuv420p": v.get("pix_fmt") == "yuv420p",
            "1400x600": (int(v.get("width", 0)), int(v.get("height", 0))) == (1400, 600),
            "aac": a.get("codec_name") == "aac",
            "44100": int(a.get("sample_rate", 0)) == 44100,
            "stereo": int(a.get("channels", 0)) == 2,
            "duration>0": dur > 1.0,
        }
        peak = audio_peak_dbfs(mp4, ffmpeg)
        checks["peak>-10dBFS"] = peak is not None and peak > -10.0
        avi = mp4.with_suffix(".avi")
        if avi.is_file():
            adur = float(ffprobe(avi, ffprobe_bin, "format=duration")
                         .get("format", {}).get("duration", 0))
            checks["duration +-0.5s vs AVI"] = abs(dur - adur) <= 0.5
            emit(f"- AVI duration {adur:.2f} s / MP4 {dur:.2f} s")
        emit(f"- contract: {json.dumps(checks)}")
        emit(f"- audio peak: {peak} dBFS")
        frames_ok = extract_check_frames(mp4, s, ffmpeg)
        checks["5 sample frames extracted"] = frames_ok
        results[s] = all(checks.values()) and frames_ok
        emit(f"- verdict {'CLEAN' if results[s] else 'FAIL'}\n")
    return all(results.values())


def extract_check_frames(mp4, s, ffmpeg):
    """5 sample frames per composite, as visual evidence (T4 / final gate)."""
    frames_dir = T4DIR / "frames" / s
    frames_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run([ffmpeg, "-v", "error", "-i", str(mp4),
                    "-vf", "fps=1/10", "-y",
                    str(frames_dir / "frame_%02d.png")],
                   capture_output=True, text=True, timeout=600)
    n = len(list(frames_dir.glob("frame_*.png")))
    return n >= 5


def sec_warp_chain(root, ffmpeg, stem):
    emit("## warp_chain — wrapvideo -> slowirm -> sidebyside on a real sentence\n")
    ema_wav = root / "EMA" / "Data" / "F1" / "wav" / f"usctimit_ema_f1_{stem}.wav"
    avi_audio = root / "MRI" / "Data" / "F1" / "avi_withaudio" / \
        f"usctimit_mri_f1_{stem}_withaudio.avi"
    out1 = T4DIR / f"warped_{stem}.avi"
    out2 = T4DIR / f"slow_{stem}.avi"
    out3 = T4DIR / f"sbs_{stem}.mp4"
    T4DIR.mkdir(parents=True, exist_ok=True)

    p1, o1 = run_logged("warp_wrapvideo",
                        [sys.executable, "-u", str(REPO / "usc_tools/warp/wrapvideo.py"),
                         "--input-video", str(avi_audio),
                         "--ref-audio", str(ema_wav),
                         "--output-video", str(out1), "--no-open"],
                        env_extra={"FFMPEG_PATH": ffmpeg}, timeout=2400)
    emit(f"- wrapvideo: rc={p1.returncode}, output: {out1.is_file()} "
         f"({'CLEAN' if p1.returncode == 0 and out1.is_file() else 'FAIL'})")

    p2, o2 = run_logged("warp_slowirm",
                        [sys.executable, "-u", str(REPO / "usc_tools/warp/slowirm.py"),
                         "--speaker", "F1", "--name", f"f1_{stem}",
                         "--output-avi", str(out2), "--slowdown", "4"],
                        env_extra={"FFMPEG_PATH": ffmpeg}, timeout=2400)
    emit(f"- slowirm:    rc={p2.returncode}, output: {out2.is_file()} "
         f"({'CLEAN' if p2.returncode == 0 and out2.is_file() else 'FAIL'})")

    if out1.is_file() and out2.is_file():
        p3, o3 = run_logged("warp_sidebyside",
                            [sys.executable, "-u",
                             str(REPO / "usc_tools/warp/sidebyside.py"),
                             "--video-dtw", str(out1), "--video-irm", str(out2),
                             "--output-video", str(out3)],
                            env_extra={"FFMPEG_PATH": ffmpeg}, timeout=2400)
        emit(f"- sidebyside: rc={p3.returncode}, output: {out3.is_file()} "
             f"({'CLEAN' if p3.returncode == 0 and out3.is_file() else 'FAIL'})")
        chain_ok = out3.is_file()
    else:
        emit("- sidebyside: SKIPPED (missing upstream outputs) -> FAIL")
        chain_ok = False
    emit("")
    return p1.returncode == 0 and p2.returncode == 0 and chain_ok


def sec_polar(root, pairs, f5_stem, ffmpeg):
    emit("## polar — ema2polar --stride 40 (GIF < 5 MB), extractframes, cumlangue F5\n")
    ok_all = True
    clicks_f1 = str(REPO / "usc_tools/polar/ellipse_clicks.json")
    clicks_f5 = str(REPO / "usc_tools/polar/ellipse_clicks_tng2.json")
    T4DIR.mkdir(parents=True, exist_ok=True)
    for spk, stem in pairs:
        mat = root / "EMA" / "Data" / spk / "mat" / f"usctimit_ema_{spk.lower()}_{stem}.mat"
        trans = root / "EMA" / "Data" / spk / "trans" / f"usctimit_ema_{spk.lower()}_{stem}.trans"
        clicks = clicks_f1 if spk == "F1" else clicks_f5
        gif = T4DIR / f"polar_{spk.lower()}_{stem}.gif"
        p, out = run_logged(f"polar_{spk.lower()}_{stem}",
                            [sys.executable, "-u",
                             str(REPO / "usc_tools/polar/ema2polar.py"),
                             "--mat", str(mat), "--trans", str(trans),
                             "--clicks", clicks, "--stride", "40",
                             "--out-gif", str(gif)],
                            timeout=1800)
        size = gif.stat().st_size if gif.is_file() else 0
        ok = p.returncode == 0 and gif.is_file() and size < 5_000_000
        ok_all &= ok
        emit(f"- ema2polar {spk} {stem}: rc={p.returncode}, GIF {size / 1e6:.2f} MB "
             f"(< 5 MB: {size < 5_000_000}) -> {'CLEAN' if ok else 'FAIL'}")

    stem_f1 = pairs[0][1]
    pref = T4DIR / f"extractframes_f1_{stem_f1}"
    p, out = run_logged("extractframes",
                        [sys.executable, "-u",
                         str(REPO / "usc_tools/warp/extractframes.py"),
                         "--speaker", "F1", "--stem", f"usctimit_ema_f1_{stem_f1}",
                         "--time-ms", "2000", "--nb-frames", "120",
                         "--output-prefix", str(pref)])
    npy_out = Path(f"{pref}_ema.npy")
    wav_out = Path(f"{pref}_audio.wav")
    ok = p.returncode == 0 and npy_out.is_file() and wav_out.is_file()
    ok_all &= ok
    emit(f"- extractframes F1 {stem_f1}: rc={p.returncode}, npy={npy_out.is_file()}, "
         f"wav={wav_out.is_file()} -> {'CLEAN' if ok else 'FAIL'}")

    matrix = T4DIR / "cumlangue_F5" / "langue_matrix.npy"
    matrix.parent.mkdir(parents=True, exist_ok=True)
    # cumlangue writes langue_matrix.npy in its CWD (relative path kept
    # "for compatibility") -> run it from a scratch dir
    scratch = T4DIR / "cumlangue_cwd"
    scratch.mkdir(exist_ok=True)
    p, out = run_logged("cumlangue_f5",
                        [sys.executable, "-u",
                         str(REPO / "usc_tools/polar/cumlangue.py"),
                         "--speaker", "F5",
                         "--usc-timit-root", str(root)],
                        cwd=scratch, timeout=1800)
    produced = scratch / "langue_matrix.npy"
    if produced.is_file():
        produced.replace(matrix)  # replace: destination may already exist
    if matrix.is_file():
        m = np.load(matrix)
        # actual full-F5 matrix measured 2026-12-01: (7, 1089) vowel
        # mid-frames (the campaign prompt's ~2300 estimate was wrong)
        shape_ok = m.ndim == 2 and m.shape[0] == 7 and 500 < m.shape[1]
        ok_all &= shape_ok
        emit(f"- cumlangue F5: matrix shape {m.shape} (expect (7, >500); "
             f"full F5 = (7, 1089)) -> {'CLEAN' if shape_ok else 'FAIL'}")
    else:
        ok_all = False
        emit(f"- cumlangue F5: langue_matrix.npy not found -> FAIL "
             f"(rc={p.returncode})")
    emit("")
    return ok_all


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--usc-timit-root", default=None)
    ap.add_argument("--sections", default="composites,warp_chain,polar")
    ap.add_argument("--stems", default="001_005,146_150,346_350")
    ap.add_argument("--chain-stem", default="226_230")
    args = ap.parse_args()
    from common.usc import find_ffmpeg, usc_timit_root
    root = Path(usc_timit_root(args.usc_timit_root))
    ffmpeg = find_ffmpeg()
    ffprobe = str(Path(ffmpeg).with_name("ffprobe.exe"))
    T4DIR.mkdir(parents=True, exist_ok=True)

    emit(f"# T4 composite/warp qualification — {datetime.now():%Y-%m-%d %H:%M:%S}\n")
    emit(f"corpus root: `{root}` ; work folder: `{T4DIR}`\n")
    todo = args.sections.split(",")
    results = {}
    table = {
        "composites": lambda: sec_composites(root, ffmpeg, ffprobe,
                                             args.stems.split(",")),
        "warp_chain": lambda: sec_warp_chain(root, ffmpeg, args.chain_stem),
        "polar": lambda: sec_polar(root, [("F1", "001_005"), ("F1", "346_350"),
                                          ("F5", "001_005")], None, ffmpeg),
    }
    for name in todo:
        if name not in table:
            continue
        t0 = time.perf_counter()
        emit(f"(running {name} ...)")
        try:
            results[name] = bool(table[name]())
        except Exception as e:
            results[name] = False
            emit(f"- **ERROR in the driver**: {e!r}")
        emit(f"(section {name}: {results[name]}, {time.perf_counter() - t0:.0f} s)\n")

    emit("## Summary\n")
    emit("| section | verdict |")
    emit("|---|---|")
    for name in todo:
        if name in results:
            emit(f"| {name} | {'CLEAN' if results[name] else 'FAIL'} |")
    report = REPO / "outputs" / "qualification" / "T4_rendering.md"
    report.write_text("\n".join(LINES) + "\n", encoding="utf-8")
    print(f"[t4_rendering] report: {report}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
