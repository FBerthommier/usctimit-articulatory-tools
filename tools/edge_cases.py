#!/usr/bin/env python3
# coding: utf-8
"""T2 edge-case battery: directed bad-input cases, documented expected
results, automatic CLEAN / RAW verdict (campaign v0.2.1, pre-release).

A case passes ("CLEAN") when the program reports a clear message and
either exits non-zero or keeps the console session alive — never a raw
Python traceback. A raw traceback is a documented finding ("RAW").

Cases (see QUALIFICATION report for the observed results):
  console_missing_stem   invert 999_999                -> clean error, session alive
  console_bad_root       load F1 --root <nowhere>      -> clean error, session alive
  console_unknown_spk    load F9                       -> clean error
  console_unknown_method align 001_005 --method bogus  -> clean error (no traceback)
  console_apply_video    align 001_005 --apply video   -> clean "not implemented"
  console_bad_cache      corrupted .npy cache + invert -> clean error
  console_corrupt_mat    truncated .mat + align        -> clean error
  batch_limit_oversize   batch_ctw2ema --limit 200     -> clean message, no traceback
  batch_empty_wav        0-second wav in mini corpus   -> clean message, no traceback
  batch_corrupt_mat      truncated .mat in mini corpus -> clean message, no traceback
  batch_avi_23hz         23.18 fps AVI fed to ctw2video-> documented behaviour
  path_with_spaces       corpus root containing spaces -> same results as without
  cwd_outside_repo       run from an unrelated CWD     -> tools still work
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import wave
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

REPORT_LINES = []


def emit(text=""):
    print(text, flush=True)
    REPORT_LINES.append(text)


def run(cmd, cwd=REPO, env_extra=None, stdin_text=None, timeout=600):
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("PYTHONUTF8", "1")
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        cmd, cwd=str(cwd), env=env,
        input=stdin_text, text=True, encoding="utf-8", errors="replace",
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    return proc


def verdict(proc, must_not_contain=("Traceback",)):
    """CLEAN if no raw traceback in stderr; RAW otherwise."""
    err = proc.stderr or ""
    if any(s in err for s in must_not_contain):
        last = [l for l in err.splitlines() if l.strip()][-4:]
        return "RAW", " | ".join(last)
    out = (proc.stdout or "").strip().splitlines()
    msg = out[-1] if out else ""
    return "CLEAN", msg


# ------------------------------------------------------------- mini corpus
def build_mini(tmp, corrupt_mat=False, empty_wav=False):
    """One-pair corpus (F1 001_005) under tmp/ (real files from tests/)."""
    for sub in ("EMA/Data/F1/mat", "EMA/Data/F1/wav", "EMA/Data/F1/trans",
                "MRI/Data/F1/wav", "MRI/Data/F1/wav2", "MRI/Data/F1/avi_25Hz"):
        (tmp / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO / "tests/usctimit_ema_f1_001_005.wav",
                tmp / "EMA/Data/F1/wav/usctimit_ema_f1_001_005.wav")
    shutil.copy(REPO / "tests/usctimit_mri_f1_001_005.wav",
                tmp / "MRI/Data/F1/wav/usctimit_mri_f1_001_005.wav")
    shutil.copy(REPO / "tests/usctimit_mri_f1_001_005.wav",
                tmp / "MRI/Data/F1/wav2/usctimit_mri_f1_001_005.wav")
    shutil.copy(REPO / "tests/usctimit_ema_f1_001_005.trans",
                tmp / "EMA/Data/F1/trans/usctimit_ema_f1_001_005.trans")
    if empty_wav:
        with wave.open(str(tmp / "EMA/Data/F1/wav/usctimit_ema_f1_001_005.wav"),
                       "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(20000)
            w.writeframes(b"")
    shutil.copy(REPO / "tests/usctimit_ema_f1_001_005.mat",
                tmp / "EMA/Data/F1/mat/usctimit_ema_f1_001_005.mat")
    if corrupt_mat:
        data = (REPO / "tests/usctimit_ema_f1_001_005.mat").read_bytes()
        (tmp / "EMA/Data/F1/mat/usctimit_ema_f1_001_005.mat") \
            .write_bytes(data[:len(data) // 3])


def console_run(root, outputs, commands, timeout=900):
    return run([sys.executable, "-u", "-m", "usc_tools.console.cli",
                "--speaker", "F1", "--usc-timit-root", str(root),
                "--outputs-dir", str(outputs)],
               stdin_text="\n".join(commands) + "\nquit\n", timeout=timeout)


# ----------------------------------------------------------------- cases
def case_console_missing_stem(base, real_root):
    build_mini(base / "mini")
    p = console_run(base / "mini", base / "out1",
                    ["sentences", "invert 999_999", "sentences"])
    v, msg = verdict(p)
    emit(f"### console_missing_stem — invert 999_999\n"
         f"expected: clean error, session still alive; got: **{v}** — `{msg}`\n")
    return v


def case_console_bad_root(base, real_root):
    p = console_run(base / "mini", base / "out2",
                    ["load F1 --root D:\\__no_such_dir__", "sentences"])
    v, msg = verdict(p)
    emit(f"### console_bad_root — load F1 --root <nowhere>\n"
         f"expected: clean 'corpus not found' error, session alive; got: **{v}** — `{msg}`\n")
    return v


def case_console_unknown_spk(base, real_root):
    p = console_run(real_root, base / "out3",
                    ["load F9", "sentences"])
    v, msg = verdict(p)
    emit(f"### console_unknown_spk — load F9\n"
         f"expected: clean error (no such speaker); got: **{v}** — `{msg}`\n")
    return v


def case_console_unknown_method(base, real_root):
    p = console_run(base / "mini", base / "out4",
                    ["invert 001_005", "align 001_005 --method bogus", "sentences"])
    v, msg = verdict(p)
    emit(f"### console_unknown_method — align --method bogus\n"
         f"expected: clean 'unknown method' error, session alive; got: **{v}** — `{msg}`\n")
    return v


def case_console_apply_video(base, real_root):
    p = console_run(base / "mini", base / "out5",
                    ["invert 001_005", "align 001_005 --apply video"])
    v, msg = verdict(p)
    emit(f"### console_apply_video — align --apply video\n"
         f"expected: clean 'not implemented in the MVP'; got: **{v}** — `{msg}`\n")
    return v


def case_console_bad_cache(base, real_root):
    out = base / "out6"
    p1 = console_run(base / "mini", out, ["invert 001_005"])
    cache = out / "console/cache/f1_ema_001_005.npy"
    if not cache.is_file():
        emit("### console_bad_cache\nexpected: cache hit then clean error on "
             "corrupt cache; got: **NOTE** — cache file not created: "
             f"{p1.stderr[-200:] if p1.returncode else 'rc=0?'}\n")
        return "NOTE"
    data = cache.read_bytes()
    cache.write_bytes(data[:len(data) // 4])
    p2 = console_run(base / "mini", out, ["invert 001_005", "cache list"])
    v, msg = verdict(p2)
    emit(f"### console_bad_cache — truncated .npy cache\n"
         f"expected: clean error mentioning the cache, session alive; got: **{v}** — `{msg}`\n")
    return v


def case_console_corrupt_mat(base, real_root):
    out = base / "out7"
    build_mini(base / "mini7", corrupt_mat=True)
    p = console_run(base / "mini7", out,
                    ["invert 001_005", "align 001_005", "cache list"])
    v, msg = verdict(p)
    emit(f"### console_corrupt_mat — truncated .mat + align\n"
         f"expected: clean error about the unreadable .mat; got: **{v}** — `{msg}`\n")
    return v


def case_batch_corrupt_mat(base, real_root, ffmpeg):
    build_mini(base / "mini_batch", corrupt_mat=True)
    p = run([sys.executable, "-u", str(REPO / "usc_tools/align/batch_estimEMA.py"),
             "--usc-timit-root", str(base / "mini_batch"),
             "--outputs-dir", str(base / "out_batch")],
            env_extra={"FFMPEG_PATH": ffmpeg}, timeout=900)
    v, msg = verdict(p)
    emit(f"### batch_corrupt_mat — batch_estimEMA on truncated .mat\n"
         f"expected: clean error, non-zero exit, no traceback; got: **{v}** "
         f"(rc={p.returncode}) — `{msg}`\n")
    return v


def case_batch_limit_oversize(base, real_root):
    p = run([sys.executable, "-u", str(REPO / "usc_tools/align/batch_ctw2ema.py"),
             "--usc-timit-root", str(real_root),
             "--outputs-dir", str(base / "out_limit"), "--limit", "200"],
            timeout=900)
    v, msg = verdict(p)
    emit(f"### batch_limit_oversize — batch_ctw2ema --limit 200 (92 pairs)\n"
         f"expected: clean message (limit clamped or explicit error); got: **{v}** "
         f"(rc={p.returncode}) — `{msg}`\n")
    return v


def case_batch_empty_wav(base, real_root):
    build_mini(base / "mini_empty", empty_wav=True)
    p = run([sys.executable, "-u", str(REPO / "usc_tools/align/batch_estimEMA.py"),
             "--usc-timit-root", str(base / "mini_empty"),
             "--outputs-dir", str(base / "out_empty")],
            timeout=900)
    v, msg = verdict(p)
    emit(f"### batch_empty_wav — 0-second wav through SPARC\n"
         f"expected: clean message (empty input rejected), no traceback; got: **{v}** "
         f"(rc={p.returncode}) — `{msg}`\n")
    return v


def case_batch_avi_23hz(base, real_root, ffmpeg):
    build_mini(base / "mini_23hz")
    src = REPO / "tests/usctimit_mri_f1_001_005.avi"
    dst = base / "mini_23hz/MRI/Data/F1/avi_25Hz/usctimit_mri_f1_001_005.avi"
    r = run([ffmpeg, "-y", "-i", str(src), "-r", "23.18", str(dst)])
    if r.returncode != 0:
        emit(f"### batch_avi_23hz\n**NOTE** — could not build the 23.18 fps AVI: "
             f"{r.stderr[-200:]}\n")
        return "NOTE"
    p = run([sys.executable, "-u", str(REPO / "usc_tools/align/batch_ctw2video.py"),
             "--usc-timit-root", str(base / "mini_23hz"),
             "--outputs-dir", str(base / "out_23hz"), "--limit", "1"],
            env_extra={"FFMPEG_PATH": ffmpeg}, timeout=900)
    v, msg = verdict(p)
    fps_note = ("proceeded SILENTLY on a 23.18 fps input (no fps guard)"
                if "CLEAN" in v and p.returncode == 0 else "reported/failed")
    emit(f"### batch_avi_23hz — 23.18 fps AVI to batch_ctw2video\n"
         f"expected: documented behaviour (fps guard or explicit warning); got: **{v}** "
         f"(rc={p.returncode}) — {fps_note} — `{msg}`\n")
    return v


def case_path_with_spaces(base, real_root):
    spaced = base / "dir with spaces"
    shutil.copytree(base / "mini", spaced, dirs_exist_ok=True)
    p = console_run(spaced, base / "out_spaces",
                    ["sentences", "cache list"])
    v, msg = verdict(p)
    emit(f"### path_with_spaces — corpus root containing spaces\n"
         f"expected: same results as without spaces; got: **{v}** — `{msg}`\n")
    return v


def case_cwd_outside_repo(base, real_root):
    outside = base / "outside_cwd"
    outside.mkdir(exist_ok=True)
    p = run([sys.executable, "-u", str(REPO / "usc_tools/align/corr_viewer.py"),
             "--ref", str(REPO / "tests/usctimit_ema_f1_001_005.mat"),
             "--est", str(REPO / "tests/fixtures/sparc_ref_ema.npy"),
             "--no-show", "--export-prefix", str(outside / "corr_out")],
            cwd=outside)
    ok = (outside / "corr_out.png").is_file() and (outside / "corr_out.csv").is_file()
    v, msg = verdict(p)
    final = "CLEAN" if (v == "CLEAN" and ok) else "RAW"
    emit(f"### cwd_outside_repo — corr_viewer from an unrelated CWD\n"
         f"expected: PNG+CSV exported; got: **{final}** (files: {ok}) — `{msg}`\n")
    return final


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--usc-timit-root", default=None)
    ap.add_argument("--base", default=None,
                    help="work folder (default <repo>/outputs/qualification/t2)")
    ap.add_argument("--skip", default="", help="comma-separated case ids to skip")
    args = ap.parse_args()
    from common.usc import find_ffmpeg, usc_timit_root
    real_root = Path(usc_timit_root(args.usc_timit_root))
    ffmpeg = find_ffmpeg()
    base = Path(args.base) if args.base else \
        REPO / "outputs" / "qualification" / "t2"
    base.mkdir(parents=True, exist_ok=True)
    skip = set(args.skip.split(",")) - {""}

    emit(f"# T2 edge-case battery — {datetime.now():%Y-%m-%d %H:%M:%S}\n")
    emit(f"corpus root: `{real_root}` ; work folder: `{base}`\n")
    cases = [
        ("console_missing_stem", lambda: case_console_missing_stem(base, real_root)),
        ("console_bad_root", lambda: case_console_bad_root(base, real_root)),
        ("console_unknown_spk", lambda: case_console_unknown_spk(base, real_root)),
        ("console_unknown_method", lambda: case_console_unknown_method(base, real_root)),
        ("console_apply_video", lambda: case_console_apply_video(base, real_root)),
        ("console_bad_cache", lambda: case_console_bad_cache(base, real_root)),
        ("console_corrupt_mat", lambda: case_console_corrupt_mat(base, real_root)),
        ("batch_corrupt_mat", lambda: case_batch_corrupt_mat(base, real_root, ffmpeg)),
        ("batch_limit_oversize", lambda: case_batch_limit_oversize(base, real_root)),
        ("batch_empty_wav", lambda: case_batch_empty_wav(base, real_root)),
        ("batch_avi_23hz", lambda: case_batch_avi_23hz(base, real_root, ffmpeg)),
        ("path_with_spaces", lambda: case_path_with_spaces(base, real_root)),
        ("cwd_outside_repo", lambda: case_cwd_outside_repo(base, real_root)),
    ]
    results = {}
    for name, fn in cases:
        if name in skip:
            emit(f"### {name} — SKIPPED\n")
            continue
        try:
            results[name] = fn()
        except Exception as e:
            results[name] = "ERROR"
            emit(f"### {name} — **ERROR** in the battery itself: {e!r}\n")

    emit("## Summary\n")
    emit("| case | verdict |")
    emit("|---|---|")
    for name, _ in cases:
        if name in results:
            emit(f"| {name} | {results[name]} |")
    raw = [n for n, v in results.items() if v == "RAW"]
    emit(f"\nRAW findings: {len(raw)}"
         + (f" — {', '.join(raw)}" if raw else ""))
    report = base / "T2_edge_cases.md"
    report.write_text("\n".join(REPORT_LINES) + "\n", encoding="utf-8")
    print(f"[edge_cases] report: {report}")
    return 1 if raw else 0


if __name__ == "__main__":
    sys.exit(main())
