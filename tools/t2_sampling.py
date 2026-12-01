#!/usr/bin/env python3
# coding: utf-8
"""T2 sampling + determinism driver (campaign v0.2.1).

Sections:

  f5_sampling   the F5 corpus must run WITHOUT any code change:
                extractavi2wav F5 -> batch_ctw2ema F5 --limit 3 ->
                batch_ctw2video F5 --limit 3 -> batch_estimEMA F5 (full 92)
                -> cumlangue F5 (langue_matrix.npy (7, ~2300))
                + documents the extractavi2wav output naming for F5
                (known hardcoded "f1" prefix — P1 finding)
  determinism   batch_ctw2ema --limit 1 re-run: ema_blocks arrays bit-exact
                vs the T1 full-corpus output (file hash NOT expected equal:
                pickles embed timestamps, finding F6);
                console session on an unprocessed stem run twice (cache
                cleared in between): aligned arrays and diag mean |r|
                bit-exact.

Edge cases (console errors, corrupt inputs, oversized --limit, spaces in
paths, external CWD) live in tools/edge_cases.py.
"""
from __future__ import annotations

import argparse
import hashlib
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
T2DIR = REPO / "outputs" / "qualification" / "t2"


def emit(text=""):
    print(text, flush=True)
    LINES.append(text)


def run_logged(name, cmd, env_extra=None, timeout=7200, cwd=REPO,
               stdin_text=None):
    LOGDIR.mkdir(parents=True, exist_ok=True)
    log = LOGDIR / f"t2_{name}.log"
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("PYTHONUTF8", "1")
    if env_extra:
        env.update(env_extra)
    with log.open("w", encoding="utf-8", errors="replace") as fh:
        fh.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] START {' '.join(cmd)}\n")
        fh.flush()
        p = subprocess.run(cmd, cwd=str(cwd), env=env, input=stdin_text,
                           text=True, encoding="utf-8", errors="replace",
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=timeout)
        fh.write(p.stdout or "")
        fh.write(f"\n[{datetime.now():%H:%M:%S}] END rc={p.returncode}\n")
    return p, (p.stdout or "")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_blocks(path):
    obj = np.load(path, allow_pickle=True)
    item = obj.item() if obj.dtype == object else obj
    return item.get("ema_blocks", item)


def blocks_equal(a, b):
    if set(a) != set(b):
        return False
    return all(np.array_equal(a[k], b[k]) for k in a)


def sec_f5_sampling(root, ffmpeg):
    emit("## f5_sampling — F5 corpus without any code change\n")
    ok_all = True

    p, out = run_logged("f5_extractavi2wav",
                        [sys.executable, "-u",
                         str(REPO / "usc_tools/io/extractavi2wav.py"),
                         "--speaker", "F5", "--usc-timit-root", str(root)],
                        env_extra={"FFMPEG_PATH": ffmpeg}, timeout=1800)
    wav2 = root / "MRI" / "Data" / "F5" / "wav2"
    n_wav2 = len(list(wav2.glob("*.wav"))) if wav2.is_dir() else 0
    f5_named = len(list(wav2.glob("usctimit_mri_f5_*.wav"))) if wav2.is_dir() else 0
    ok = p.returncode == 0 and n_wav2 == 92
    ok_all &= ok
    emit(f"- extractavi2wav F5: rc={p.returncode}, wav2 files: {n_wav2}/92 "
         f"-> {'CLEAN' if ok else 'FAIL'}")
    emit(f"- P1 (naming, post-fix): files named usctimit_mri_f5_*: {f5_named}/92 "
         f"(speaker now in the output name; pre-fix the script hardcoded "
         f"'f1' for every speaker)")

    p, out = run_logged("f5_ctw2ema_limit3",
                        [sys.executable, "-u",
                         str(REPO / "usc_tools/align/batch_ctw2ema.py"),
                         "--speaker", "F5", "--limit", "3",
                         "--usc-timit-root", str(root)], timeout=3600)
    n_out = len(list((REPO / "outputs" / "video" / "F5ctw" / "EMA").glob("*.npy"))) \
        if (REPO / "outputs" / "video" / "F5ctw" / "EMA").is_dir() else 0
    # --limit N in batch_ctw2ema/dtw2ema = the N-th pair only (index
    # semantics), unlike batch_ctw2video (first N) — inconsistency F15
    ok = p.returncode == 0 and n_out >= 1
    ok_all &= ok
    emit(f"- batch_ctw2ema F5 --limit 3: rc={p.returncode}, outputs: {n_out} "
         f"(--limit = N-th pair in this script, see finding F15) "
         f"-> {'CLEAN' if ok else 'FAIL'}")

    # batch_ctw2video needs MRI/Data/<spk>/avi_25Hz; the F5 corpus only
    # ships the 23.18 fps avi/avi_withaudio trees -> not applicable
    avi25 = root / "MRI" / "Data" / "F5" / "avi_25Hz"
    if not avi25.is_dir() or not list(avi25.glob("*.avi")):
        emit("- batch_ctw2video F5: **NOTE** — the F5 corpus has no "
             "avi_25Hz tree (only 23.18 fps avi/avi_withaudio, verified by "
             "ffprobe), so the 25 Hz re-timing pipeline is not applicable "
             "to F5; skipped (corpus property, not a code failure)")
        p = None
    else:
        p, out = run_logged("f5_ctw2video_limit3",
                            [sys.executable, "-u",
                             str(REPO / "usc_tools/align/batch_ctw2video.py"),
                             "--speaker", "F5", "--limit", "3",
                             "--usc-timit-root", str(root)],
                            env_extra={"FFMPEG_PATH": ffmpeg}, timeout=3600)
        n_mp4 = len(list((REPO / "outputs" / "video" / "F5ctw" / "MP4").glob("*.mp4"))) \
            if (REPO / "outputs" / "video" / "F5ctw" / "MP4").is_dir() else 0
        ok = p.returncode == 0 and n_mp4 >= 3
        ok_all &= ok
        emit(f"- batch_ctw2video F5 --limit 3: rc={p.returncode}, MP4: {n_mp4} "
             f"-> {'CLEAN' if ok else 'FAIL'}")

    p, out = run_logged("f5_estimema_full",
                        [sys.executable, "-u",
                         str(REPO / "usc_tools/align/batch_estimEMA.py"),
                         "--speaker", "F5", "--usc-timit-root", str(root)],
                        timeout=7200)
    n_est = len(list((REPO / "outputs" / "video" / "F5ctw" / "ESTIM").glob("*.npy"))) \
        if (REPO / "outputs" / "video" / "F5ctw" / "ESTIM").is_dir() else 0
    ok = p.returncode == 0 and n_est == 92
    ok_all &= ok
    emit(f"- batch_estimEMA F5 (full): rc={p.returncode}, ESTIM: {n_est}/92 "
         f"-> {'CLEAN' if ok else 'FAIL'}")
    emit("")
    ok_all &= sec_cumlangue(root)
    return ok_all


def sec_cumlangue(root):
    """cumlangue on the full F5 corpus (tongue matrix (7, N))."""
    emit("## cumlangue — full F5 tongue matrix\n")
    ok = True
    matrix = T2DIR / "cumlangue_F5" / "langue_matrix.npy"
    matrix.parent.mkdir(parents=True, exist_ok=True)
    # cumlangue writes langue_matrix.npy in its CWD (relative path kept
    # "for compatibility") -> run it from a scratch dir
    scratch = T2DIR / "cumlangue_cwd"
    scratch.mkdir(exist_ok=True)
    p, out = run_logged("f5_cumlangue",
                        [sys.executable, "-u",
                         str(REPO / "usc_tools/polar/cumlangue.py"),
                         "--speaker", "F5", "--usc-timit-root", str(root)],
                        cwd=scratch, timeout=3600)
    produced = scratch / "langue_matrix.npy"
    if produced.is_file():
        produced.replace(matrix)  # replace: destination may already exist
    if matrix.is_file():
        m = np.load(matrix)
        # actual full-F5 matrix measured 2026-11-28: (7, 1089) vowel
        # mid-frames (the campaign prompt's ~2300 estimate was wrong)
        shape_ok = m.ndim == 2 and m.shape[0] == 7 and 500 < m.shape[1]
        ok &= shape_ok
        emit(f"- cumlangue F5: matrix {m.shape} (expect (7, >500); full F5 "
             f"= (7, 1089)) -> {'CLEAN' if shape_ok else 'FAIL'}")
    else:
        ok = False
        emit(f"- cumlangue F5: langue_matrix.npy missing (rc={p.returncode}) -> FAIL")
    emit("")
    return ok


def sec_determinism(root, console_stem):
    emit("## determinism — bit-exact re-runs\n")

    # batch_ctw2ema --limit 1 vs the T1 full run
    target = REPO / "outputs" / "video" / "F1ctw" / "EMA" / \
        "usctimit_ema_f1_001_005.npy"
    before_hash = sha256(target)
    before = load_blocks(target)
    p, out = run_logged("determ_ctw2ema_limit1",
                        [sys.executable, "-u",
                         str(REPO / "usc_tools/align/batch_ctw2ema.py"),
                         "--speaker", "F1", "--limit", "1",
                         "--usc-timit-root", str(root)], timeout=3600)
    after_hash = sha256(target)
    after = load_blocks(target)
    same_arrays = blocks_equal(before, after)
    emit(f"- batch_ctw2ema --limit 1 re-run: rc={p.returncode}")
    emit(f"  - ema_blocks arrays bit-exact: **{same_arrays}**")
    emit(f"  - file sha256 equal: {before_hash == after_hash} "
         f"(expected False: embedded timestamps, finding F6)")
    det_batch = same_arrays

    # console session twice, cache cleared in between
    cache = REPO / "outputs" / "console" / "cache"
    cmds = [f"invert {console_stem}", f"align {console_stem} --method ctw",
            f"diag {console_stem}"]
    p1, out1 = run_logged("determ_console_run1",
                          [sys.executable, "-u", "-m", "usc_tools.console.cli",
                           "--speaker", "F1", "--usc-timit-root", str(root)],
                          stdin_text="\n".join(cmds) + "\nquit\n", timeout=1800)
    ali = REPO / "outputs" / "video" / "F1ctw" / "EMA" / \
        f"usctimit_ema_f1_{console_stem}.npy"
    first = load_blocks(ali) if ali.is_file() else None
    diag1 = re.search(r"mean ([\d.]+), max", out1)
    val1 = float(diag1.group(1)) if diag1 else None

    # clear ONLY this stem's cache
    cleared = 0
    for f in cache.glob(f"*_{console_stem}.npy"):
        f.unlink()
        cleared += 1
    p2, out2 = run_logged("determ_console_run2",
                          [sys.executable, "-u", "-m", "usc_tools.console.cli",
                           "--speaker", "F1", "--usc-timit-root", str(root)],
                          stdin_text="\n".join(cmds) + "\nquit\n", timeout=1800)
    second = load_blocks(ali) if ali.is_file() else None
    diag2 = re.search(r"mean ([\d.]+), max", out2)
    val2 = float(diag2.group(1)) if diag2 else None
    same_console = (first is not None and second is not None
                    and blocks_equal(first, second))
    emit(f"- console session on {console_stem} run twice (cache cleared "
         f"between: {cleared} files):")
    emit(f"  - aligned arrays bit-exact: **{same_console}**")
    emit(f"  - diag mean |r| identical: {val1} vs {val2} -> "
         f"{val1 == val2 if (val1 is not None and val2 is not None) else 'n/a'}")
    emit("")
    return det_batch and same_console


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--usc-timit-root", default=None)
    ap.add_argument("--sections", default="f5_sampling,determinism")
    ap.add_argument("--console-stem", default="231_235")
    args = ap.parse_args()
    from common.usc import find_ffmpeg, usc_timit_root
    root = Path(usc_timit_root(args.usc_timit_root))
    ffmpeg = find_ffmpeg()
    T2DIR.mkdir(parents=True, exist_ok=True)

    emit(f"# T2 sampling + determinism — {datetime.now():%Y-%m-%d %H:%M:%S}\n")
    emit(f"corpus root: `{root}` ; work folder: `{T2DIR}`\n")
    todo = args.sections.split(",")
    results = {}
    table = {
        "f5_sampling": lambda: sec_f5_sampling(root, ffmpeg),
        "cumlangue": lambda: sec_cumlangue(root),
        "determinism": lambda: sec_determinism(root, args.console_stem),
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
    report = REPO / "outputs" / "qualification" / "T2_sampling.md"
    report.write_text("\n".join(LINES) + "\n", encoding="utf-8")
    print(f"[t2_sampling] report: {report}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
