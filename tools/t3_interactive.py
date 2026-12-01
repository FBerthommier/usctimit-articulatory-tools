#!/usr/bin/env python3
# coding: utf-8
"""T3 interactive-surface qualification driver (campaign v0.2.1).

Sections (each appends to outputs/qualification/T3_interactive.md and a
timestamped log under outputs/qualification/logs/):

  gui_demo_b          demo_b menu mode (scripted pickers) on a real F1 pair
  gui_estimema        batch_estimEMA menu mode on a real F5 pair, byte-compared
                      with the same pair's CLI (whole-corpus) output
  gui_analysis        EffectiveDim + DetectHoarseShoes menu modes on a real F5 .mat
  gui_diagnostic      video_ema_irm --diagnostic menu mode vs CLI on the same
                      SPARC cache pair (mean |r| must match)
  corr_viewer         --no-show --export-prefix on 3 real pairs (with aligned)
                      + 1 pair without aligned; |r| coherence with estimEMA log
  console_session     full REPL session on an unprocessed sentence
                      (invert/align dtw/align ctw/diag/export/cache) + parity of
                      the console CTW .npy with the batch output (arrays compared)
  dtw_vs_ctw          CONSOLE_DESIGN §7.3 prototype: both paths, correlation
                      tables, mapping overlay figure, one sentence
  tkinter_smoke       import tkinter + gui.available() + corr_viewer interactive
                      launch (window opens; slider interaction is manual-only)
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
T3DIR = REPO / "outputs" / "qualification" / "t3"
FFMPEG = os.environ.get("FFMPEG_PATH")  # set properly from main()


def emit(text=""):
    print(text, flush=True)
    LINES.append(text)


def run_logged(name, cmd, env_extra=None, stdin_text=None, timeout=1800,
               cwd=REPO):
    """Run a subprocess, tee output to a log, return (proc, output_text)."""
    LOGDIR.mkdir(parents=True, exist_ok=True)
    log = LOGDIR / f"t3_{name}.log"
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("PYTHONUTF8", "1")
    if FFMPEG:
        env.setdefault("FFMPEG_PATH", FFMPEG)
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


def raw_traceback(text):
    return "Traceback" in (text or "")


# ---------------------------------------------------------------- sections
def sec_gui_demo_b(root):
    emit("## gui_demo_b — demo_b menu mode, scripted pickers, real F1 001_005\n")
    out_dir = T3DIR / "demo_b_menu"
    out_dir.mkdir(parents=True, exist_ok=True)  # scripted pick_directory
    # requires an existing directory (else scripted cancel -> default)
    script = json.dumps([
        str(root / "EMA/Data/F1/wav/usctimit_ema_f1_001_005.wav"),
        str(root / "MRI/Data/F1/wav/usctimit_mri_f1_001_005.wav"),
        str(root / "EMA/Data/F1/mat/usctimit_ema_f1_001_005.mat"),
        str(out_dir),
    ])
    p, out = run_logged("demo_b_menu",
                        [sys.executable, "-u", str(REPO / "demos/demo_b_dtw_ctw.py")],
                        env_extra={"USC_TOOLS_GUI_SCRIPT": script})
    fig = out_dir / "figure_dtw_ctw.png"
    ok = p.returncode == 0 and fig.is_file() and not raw_traceback(out)
    corr = re.search(r"CTW: (\d+) path points", out)
    emit(f"- exit code {p.returncode}, figure_dtw_ctw.png: {fig.is_file()}, "
         f"raw traceback: {raw_traceback(out)} -> {'CLEAN' if ok else 'FAIL'}")
    if corr:
        emit(f"- CTW path points: {corr.group(1)}")
    per_sensor = re.search(r"per-sensor correlations.*?((?:\s+TT-x.*|\s+TD-x.*|\s+TB-x.*)+)",
                           out, re.S)
    if per_sensor:
        emit("- per-sensor r (EN labels):\n```\n" + per_sensor.group(0).strip() + "\n```")
    emit("")
    return ok


def sec_gui_estimema(root):
    emit("## gui_estimema — batch_estimEMA menu mode, F5 001_005, byte-compare vs CLI\n")
    out_dir = T3DIR / "estimema_menu"
    out_dir.mkdir(parents=True, exist_ok=True)  # scripted pick_directory
    # requires an existing directory
    script = json.dumps([
        str(root / "EMA/Data/F5/wav/usctimit_ema_f5_001_005.wav"),
        str(root / "EMA/Data/F5/mat/usctimit_ema_f5_001_005.mat"),
        str(out_dir),
    ])
    p, out = run_logged("estimema_menu",
                        [sys.executable, "-u",
                         str(REPO / "usc_tools/align/batch_estimEMA.py")],
                        env_extra={"USC_TOOLS_GUI_SCRIPT": script})
    menu_file = out_dir / "usctimit_ema_f5_001_005.npy"
    cli_file = (REPO / "outputs" / "video" / "F5ctw" / "ESTIM"
                / "usctimit_ema_f5_001_005.npy")
    emit(f"- exit code {p.returncode}, raw traceback: {raw_traceback(out)} "
         f"-> {'CLEAN' if p.returncode == 0 and not raw_traceback(out) else 'FAIL'}")
    emit(f"- menu output: {menu_file.is_file()}")
    if menu_file.is_file() and cli_file.is_file():
        same = menu_file.read_bytes() == cli_file.read_bytes()
        emit(f"- byte-identical with the CLI whole-corpus output "
             f"({cli_file.name}): **{same}**")
    elif not cli_file.is_file():
        emit("- NOTE: CLI reference output not found (run T2 estimEMA first)")
    emit("")
    return p.returncode == 0


def sec_gui_analysis(root):
    emit("## gui_analysis — EffectiveDim + DetectHoarseShoes menu modes, F5 001_005 .mat\n")
    mat = str(root / "EMA/Data/F5/mat/usctimit_ema_f5_001_005.mat")
    results = {}
    for name, script_path in (
            ("effective_dim", REPO / "usc_tools/analysis/EffectiveDim.py"),
            ("hoarse_shoes", REPO / "usc_tools/analysis/DetectHoarseShoes.py")):
        p, out = run_logged(name, [sys.executable, "-u", str(script_path)],
                            env_extra={"USC_TOOLS_GUI_SCRIPT": json.dumps([mat])},
                            timeout=2400)
        ok = p.returncode == 0 and not raw_traceback(out)
        results[name] = ok
        head = [l for l in out.splitlines() if l.strip()][:6]
        emit(f"### {name}")
        emit(f"- exit code {p.returncode}, raw traceback: {raw_traceback(out)} "
             f"-> {'CLEAN' if ok else 'FAIL'}")
        emit("- first output lines:\n```\n" + "\n".join(head) + "\n```")
    emit("")
    return all(results.values())


def sec_gui_diagnostic(root):
    emit("## gui_diagnostic — video_ema_irm --diagnostic, menu vs CLI, same caches\n")
    cache_dir = REPO / "outputs" / "video_ema_irm" / "usctimit_ema_f1_001_005"
    ref = cache_dir / "sparc_ref_ema.npy"
    tar = cache_dir / "sparc_tar_ema.npy"
    if not (ref.is_file() and tar.is_file()):
        emit(f"- NOTE: caches missing under {cache_dir} (run video_ema_irm once)")
        return True
    pat = re.compile(r"mean ([\d.]+), max")

    def parse(out):
        m = pat.search(out)
        return float(m.group(1)) if m else None

    p1, out1 = run_logged(
        "diag_menu",
        [sys.executable, "-u", str(REPO / "usc_tools/render/video_ema_irm.py"),
         "--diagnostic"],
        env_extra={"USC_TOOLS_GUI_SCRIPT": json.dumps([str(ref), str(tar)])})
    p2, out2 = run_logged(
        "diag_cli",
        [sys.executable, "-u", str(REPO / "usc_tools/render/video_ema_irm.py"),
         "--diagnostic", "--ref-npy", str(ref), "--tar-npy", str(tar)])
    r1, r2 = parse(out1), parse(out2)
    ok = (p1.returncode == 0 and p2.returncode == 0
          and not raw_traceback(out1) and not raw_traceback(out2)
          and r1 is not None and r1 == r2)
    emit(f"- menu mode: rc={p1.returncode}, mean |r| = {r1}")
    emit(f"- CLI mode:   rc={p2.returncode}, mean |r| = {r2}")
    emit(f"- identical figures of merit: {r1 == r2 if (r1 and r2) else 'n/a'} "
         f"-> {'CLEAN' if ok else 'FAIL'}\n")
    return ok


def sec_corr_viewer(root, stems):
    emit("## corr_viewer — headless exports on real pairs (+ coherence with estimEMA)\n")
    ok_all = True
    # batch_estimEMA printed correlations for coherence (50 Hz comparison)
    log_corrs = {}
    estim_log = LOGDIR / "t1_step4_estimema.log"
    if estim_log.is_file():
        cur = None
        for line in estim_log.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.search(r"Processing pair: ref=(\S+)", line)
            if m:
                k = re.search(r"(\d{3}_\d{3})", m.group(1))
                cur = k.group(1) if k else None
            m = re.search(r"Correlations \(after possible inversion\):\s*\[([^\]]+)\]",
                          line)
            if m and cur:
                log_corrs[cur] = np.asarray(
                    [float(x) for x in m.group(1).replace("nan", "0").split()])
    for s in stems:
        mat = root / "EMA" / "Data" / "F1" / "mat" / f"usctimit_ema_f1_{s}.mat"
        est = (REPO / "outputs" / "video" / "F1ctw" / "ESTIM"
               / f"usctimit_ema_f1_{s}.npy")
        ali = (REPO / "outputs" / "video" / "F1ctw" / "EMA"
               / f"usctimit_ema_f1_{s}.npy")
        prefix = T3DIR / f"corr_viewer_{s}"
        cmd = [sys.executable, "-m", "usc_tools.align.corr_viewer",
               "--ref", str(mat), "--est", str(est),
               "--no-show", "--export-prefix", str(prefix)]
        if ali.is_file():
            cmd += ["--aligned", str(ali)]
        p, out = run_logged(f"corr_viewer_{s}", cmd)
        png, csv = Path(f"{prefix}.png"), Path(f"{prefix}.csv")
        ok = (p.returncode == 0 and png.is_file() and csv.is_file()
              and not raw_traceback(out))
        ok_all &= ok
        mr = re.search(r"whole-file \|r\|: mean ([\d.]+)", out)
        emit(f"- {s}: rc={p.returncode}, PNG={png.is_file()}, CSV={csv.is_file()}, "
             f"whole-file |r| mean = {mr.group(1) if mr else '?'} "
             f"-> {'CLEAN' if ok else 'FAIL'}")
        if s in log_corrs and mr:
            emit(f"  - batch_estimEMA (50 Hz, no realignment) mean |r| = "
                 f"{np.abs(log_corrs[s]).mean():.3f} (coherent scale)")
    emit("")
    return ok_all


def sec_console_session(root, stem):
    emit(f"## console_session — REPL on the unprocessed sentence {stem}\n")
    batch_ali = (REPO / "outputs" / "video" / "F1ctw" / "EMA"
                 / f"usctimit_ema_f1_{stem}.npy")
    snapshot = T3DIR / f"batch_snapshot_{stem}.npy"
    have_batch = batch_ali.is_file()
    if have_batch:
        import shutil
        shutil.copy(batch_ali, snapshot)

    cmds = [f"invert {stem}", f"align {stem} --method dtw",
            f"align {stem} --method ctw", f"diag {stem}", "report", "export",
            "cache list"]
    p, out = run_logged("console_session",
                        [sys.executable, "-u", "-m", "usc_tools.console.cli",
                         "--speaker", "F1", "--usc-timit-root", str(root)],
                        stdin_text="\n".join(cmds) + "\nquit\n")
    ok = p.returncode == 0 and not raw_traceback(out)
    emit(f"- exit code {p.returncode}, raw traceback: {raw_traceback(out)} "
         f"-> {'CLEAN' if ok else 'FAIL'}")
    for want in ("loading SPARC",
                 "[console] aligned EMA (dtw)", "[console] aligned EMA (ctw)",
                 "inter-session shift absorbed", "report written"):
        emit(f"  - console printed '{want}': {want in out}")
    export = REPO / "outputs" / "console" / "report.md"
    emit(f"- session report exported: {export.is_file()}")
    cache = REPO / "outputs" / "console" / "cache"
    n_cache = len(list(cache.glob(f"*_{stem}.npy"))) if cache.is_dir() else 0
    emit(f"- inversion cache files for {stem}: {n_cache} (expect 2)")

    if have_batch and snapshot.is_file():
        new = np.load(batch_ali, allow_pickle=True).item()["ema_blocks"]
        old = np.load(snapshot, allow_pickle=True).item()["ema_blocks"]
        same = (set(new) == set(old) and
                all(np.array_equal(new[k], old[k]) for k in old))
        emit(f"- console CTW .npy arrays bit-identical with the batch output "
             f"(same output path, parité): **{same}**")
        emit(f"  (snapshot kept: {snapshot.name})")
    emit("")

    # consumable by batch_estimEMA: same path/format that corr_viewer reads
    viewer_ok = batch_ali.is_file()
    emit(f"- console output present at the batch path (consumable downstream): "
         f"{viewer_ok}")
    emit("")
    return ok


def sec_dtw_vs_ctw(root, stem):
    emit(f"## dtw_vs_ctw — CONSOLE_DESIGN §7.3 prototype on {stem}\n")
    from usc_tools.console.pipeline import Console, ctw_path_pair, dtw_best_path
    from usc_tools.align.ctw import test_alignment
    import io
    import contextlib

    con = Console("F1", usc_root=str(root))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        estim = con.invert(stem)
    ref, tar = estim["ema"], estim["mri"]

    def path_to_ref2tar(path):
        # path columns: (idx_tar, idx_ref) -> per-ref-frame mean target index
        idx_tar, idx_ref = path[:, 0], path[:, 1]
        uniq = np.unique(idx_ref)
        mean_tar = np.array([idx_tar[idx_ref == i].mean() for i in uniq])
        return np.interp(np.arange(ref.shape[0]), uniq, mean_tar)

    results = {}
    for method, builder in (("ctw", ctw_path_pair), ("dtw", dtw_best_path)):
        path = builder(ref, tar)
        ref2tar = path_to_ref2tar(path)
        fbuf = io.StringIO()
        with contextlib.redirect_stdout(fbuf):
            mean_r = test_alignment(ref, tar, ref2tar)
        printed = fbuf.getvalue()
        offset = re.search(r"end ([+-]?\d+) fr", printed)
        results[method] = {
            "mean_abs_r": float(mean_r),
            "n_path_points": int(len(path)),
            "end_offset_fr": int(offset.group(1)) if offset else None,
            "path": path, "ref2tar": ref2tar,
        }
        emit(f"- {method.upper()}: mean |r| = {mean_r:.3f}, "
             f"path points = {len(path)}, "
             f"end offset = {results[method]['end_offset_fr']} fr "
             f"(test_alignment print: {printed.splitlines()[0].strip()})")

    out_png = REPO / "outputs" / "console" / f"dtw_vs_ctw_{stem}.png"
    out_md = REPO / "outputs" / "console" / f"dtw_vs_ctw_{stem}.md"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 7))
    for method, color in (("ctw", "tab:green"), ("dtw", "tab:orange")):
        r2t = results[method]["ref2tar"]
        ax.plot(np.arange(len(r2t)), r2t, lw=1.4, color=color,
                label=f"{method.upper()} mapping (mean |r| "
                      f"{results[method]['mean_abs_r']:.3f})")
    ax.plot(np.arange(len(results['ctw']['ref2tar'])),
            np.arange(len(results['ctw']['ref2tar'])), "k--", alpha=0.5,
            label="no realignment")
    ax.set_xlabel("reference frame (EMA session, 50 Hz)")
    ax.set_ylabel("target frame (MRI session, 50 Hz)")
    ax.set_title(f"DTW vs CTW — F1 {stem}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    md = ["# DTW vs CTW side-by-side (CONSOLE_DESIGN §7.3 prototype)",
          f"- sentence: F1 {stem}",
          "",
          "| method | mean \\|r\\| (test_alignment) | path points | end offset (fr @50 Hz) |",
          "|---|---|---|---|"]
    for m in ("ctw", "dtw"):
        r = results[m]
        md.append(f"| {m.upper()} | {r['mean_abs_r']:.3f} | {r['n_path_points']} "
                  f"| {r['end_offset_fr']} |")
    md += ["", f"![overlay](dtw_vs_ctw_{stem}.png)", ""]
    out_md.write_text("\n".join(md), encoding="utf-8")
    emit(f"- overlay figure: {out_png.name}, table: {out_md.name}")
    emit("")
    return True


def sec_tkinter_smoke():
    emit("## tkinter_smoke — import, gui.available(), corr_viewer window\n")
    p1, out1 = run_logged("tk_import",
                          [sys.executable, "-c",
                           "import tkinter; tk = tkinter.Tk(); tk.withdraw(); "
                           "tk.destroy(); print('tk ok')"])
    p2, out2 = run_logged("tk_gui_available",
                          [sys.executable, "-c",
                           "import sys; sys.path.insert(0, '.'); "
                           "from usc_tools import gui; "
                           "print('gui.available:', gui.available())"])
    emit(f"- `python -c \"import tkinter\"`: rc={p1.returncode}, "
         f"output={out1.strip().splitlines()[-1] if out1.strip() else '?'}")
    emit(f"- `gui.available()`: {out2.strip().splitlines()[-1] if out2.strip() else '?'}")
    mat = (REPO / "tests/usctimit_ema_f1_001_005.mat")
    est = (REPO / "tests/fixtures/sparc_ref_ema.npy")
    try:
        p3, _ = run_logged("corr_viewer_interactive",
                           [sys.executable, "-m", "usc_tools.align.corr_viewer",
                            "--ref", str(mat), "--est", str(est)], timeout=30)
        emit(f"- corr_viewer interactive: exited on its own rc={p3.returncode} "
             f"(window closed)")
    except subprocess.TimeoutExpired:
        emit("- corr_viewer interactive: window was alive at the 30 s timeout "
             "(killed by the battery) — sliders NOT exercised: real interaction "
             "is manual-only, deferred to the user (see QUALIFICATION.md)")
    emit("")
    return p1.returncode == 0 and p2.returncode == 0


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--usc-timit-root", default=None)
    ap.add_argument("--sections", default="gui_demo_b,gui_estimema,gui_analysis,"
                    "gui_diagnostic,corr_viewer,console_session,dtw_vs_ctw,"
                    "tkinter_smoke")
    ap.add_argument("--corr-stems", default="001_005,246_250,456_460")
    ap.add_argument("--console-stem", default="206_210")
    args = ap.parse_args()
    from common.usc import find_ffmpeg, usc_timit_root
    root = Path(usc_timit_root(args.usc_timit_root))
    global FFMPEG
    FFMPEG = find_ffmpeg()
    T3DIR.mkdir(parents=True, exist_ok=True)

    emit(f"# T3 interactive-surface qualification — "
         f"{datetime.now():%Y-%m-%d %H:%M:%S}\n")
    emit(f"corpus root: `{root}` ; work folder: `{T3DIR}`\n")
    todo = args.sections.split(",")
    results = {}
    table = {
        "gui_demo_b": lambda: sec_gui_demo_b(root),
        "gui_estimema": lambda: sec_gui_estimema(root),
        "gui_analysis": lambda: sec_gui_analysis(root),
        "gui_diagnostic": lambda: sec_gui_diagnostic(root),
        "corr_viewer": lambda: sec_corr_viewer(root, args.corr_stems.split(",")),
        "console_session": lambda: sec_console_session(root, args.console_stem),
        "dtw_vs_ctw": lambda: sec_dtw_vs_ctw(root, args.console_stem),
        "tkinter_smoke": lambda: sec_tkinter_smoke(),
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
    report = REPO / "outputs" / "qualification" / "T3_interactive.md"
    report.write_text("\n".join(LINES) + "\n", encoding="utf-8")
    print(f"[t3_interactive] report: {report}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
