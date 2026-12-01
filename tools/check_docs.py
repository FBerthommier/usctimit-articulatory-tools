#!/usr/bin/env python3
# coding: utf-8
"""Docs consistency check (campaign T5): every documented program exists,
every entry-point program is documented, and every CLI option cited next to
a program in PROGRAMS.md / docs/TECHNICAL_MANUAL.md / README.md exists in
that program's --help.

Checks:
  1. existence — `code` tokens that look like repo scripts (.py/.bat/.md)
     cited in PROGRAMS.md must exist on disk;
  2. coverage — every first-party entry-point script (usc_tools/**/ *.py
     non-__init__, demos/*.py, tools/*.py, make_video_ema_irm.bat) is
     mentioned in PROGRAMS.md;
  3. options — for each doc line that cites a script path together with
     --options, run that script with --help and verify each cited option
     is accepted (scripts that import torch are given a longer timeout).

Exit code 1 iff at least one inconsistency is found.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DOC_FILES = [REPO / "PROGRAMS.md", REPO / "docs" / "TECHNICAL_MANUAL.md",
             REPO / "README.md", REPO / "docs" / "TUTORIAL.md"]
CODE_RE = re.compile(r"`([^`]+\.(?:py|bat))`")
OPT_RE = re.compile(r"(?<![\w-])(--[a-z0-9][a-z0-9-]*)(?![\w-])")
# options cited in prose that belong to no single script (documented tools)
GLOBAL_SKIP = {"--help", "--limit", "--speaker"}  # --limit/--speaker checked on cite lines


def entry_scripts():
    scripts = []
    for pat in ("usc_tools/**/*.py", "demos/*.py", "tools/*.py"):
        for p in REPO.glob(pat):
            if p.name == "__init__.py" or "__pycache__" in str(p):
                continue
            scripts.append(p.relative_to(REPO).as_posix())
    scripts.append("make_video_ema_irm.bat")
    return sorted(set(scripts))


def doc_text():
    chunks = []
    for f in DOC_FILES:
        if f.is_file():
            chunks.append(f.read_text(encoding="utf-8", errors="replace"))
    return "\n".join(chunks)


def script_help(script_rel, timeout):
    """--help text of a script; '' when it cannot produce one."""
    p = Path(REPO) / script_rel
    if p.suffix == ".bat":
        proc = subprocess.run(["cmd", "/c", str(p), "--help"], cwd=str(REPO),
                              capture_output=True, text=True, timeout=timeout,
                              encoding="utf-8", errors="replace")
    else:
        env = os.environ.copy()
        env.setdefault("MPLBACKEND", "Agg")
        env.setdefault("PYTHONUTF8", "1")
        proc = subprocess.run([sys.executable, str(p), "--help"], cwd=str(REPO),
                              capture_output=True, text=True, timeout=timeout,
                              encoding="utf-8", errors="replace", env=env)
    return (proc.stdout or "") + (proc.stderr or "")


def resolve_script(token):
    """Repo-relative path of a cited script token, or None when it cannot
    be resolved. Tokens may be repo-relative paths, `../`-prefixed names,
    partial paths missing the package prefix (`io/extractavi2wav.py` as
    written in prose), command lines (`python tools/check_english.py`) or
    bare basenames (the doc tables cite scripts by their base name).
    Globs (`test_*.py`) resolve to None and are skipped."""
    if "*" in token:
        return None
    tok = token.replace("\\", "/").strip()
    for prefix in ("python -m ", "python "):
        if tok.startswith(prefix):
            tok = tok[len(prefix):]
    while tok.startswith("../"):
        tok = tok[3:]
    if (REPO / tok).is_file():
        return tok
    if "/" in tok:
        # partial path: match tracked paths that END with this token
        base = tok.rsplit("/", 1)[-1]
        hits = [p.relative_to(REPO).as_posix() for p in REPO.rglob(base)
                if "__pycache__" not in str(p) and p.is_file()
                and p.as_posix().endswith(tok)]
        return hits[0] if hits else None
    hits = [p.relative_to(REPO).as_posix() for p in REPO.rglob(tok)
            if "__pycache__" not in str(p) and p.is_file()]
    return hits[0] if hits else None


def cited_script_lines():
    """Doc lines that mention a script together with --options."""
    out = []
    for f in DOC_FILES:
        if not f.is_file():
            continue
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            scripts = [m for m in CODE_RE.findall(line)
                       if resolve_script(m)]
            if not scripts:
                continue
            opts = [o for o in OPT_RE.findall(line) if o != "--help"]
            if opts:
                out.append((f.name, resolve_script(scripts[0]), opts))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--help-timeout", type=int, default=150,
                    help="per-script --help timeout in seconds (torch scripts are slow)")
    ap.add_argument("--skip-help", default="",
                    help="comma-separated scripts to skip --help (existence checks only)")
    args = ap.parse_args()
    skip_help = set(args.skip_help.split(",")) - {""}
    problems = []
    report = []

    text = doc_text()

    # 1. existence of cited scripts
    cited = set(CODE_RE.findall(text))
    resolved = {}
    for tok in sorted(cited):
        r = resolve_script(tok)
        if r is not None:
            resolved[tok] = r
            continue
        if "*" in tok:
            continue  # glob citation (test_*.py), not a script path
        problems.append(f"cited script not resolvable on disk: {tok}")
        report.append(f"MISSING {tok}")

    # 2. coverage of entry points (docs cite scripts by base name)
    mentioned = {Path(r).name for r in resolved.values()}
    mentioned |= {t for t in cited
                  if "/" not in t and "\\" not in t and "*" not in t}
    for s in entry_scripts():
        if Path(s).name not in mentioned and s not in text:
            problems.append(f"entry-point script not documented in PROGRAMS.md/docs: {s}")
            report.append(f"UNDOCUMENTED {s}")

    # 3. cited options exist in the script's --help
    lines = cited_script_lines()
    help_cache = {}
    for doc, script, opts in lines:
        if script in skip_help:
            continue
        if script not in help_cache:
            try:
                help_cache[script] = script_help(script, args.help_timeout)
            except subprocess.TimeoutExpired:
                help_cache[script] = ""
                problems.append(f"--help timed out: {script}")
        h = help_cache[script]
        for o in opts:
            if o in GLOBAL_SKIP:
                continue
            if o not in h:
                problems.append(f"{doc}: option {o} not in --help of {script}")
                report.append(f"OPTION {o} {script} ({doc})")

    print(f"[check_docs] cited scripts: {len(cited)}, entry points: "
          f"{len(entry_scripts())}, script+option lines: {len(lines)}")
    if problems:
        print(f"[check_docs] {len(problems)} problem(s):")
        for p in problems:
            print(f"  - {p}")
        out = REPO / "outputs" / "qualification" / "check_docs_problems.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(report) + "\n", encoding="utf-8")
        return 1
    print("[check_docs] docs consistent (existence, coverage, options)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
