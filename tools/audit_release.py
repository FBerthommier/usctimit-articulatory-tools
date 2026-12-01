#!/usr/bin/env python3
# coding: utf-8
"""Pre-publication audit (campaign T5): repository hygiene for release.

Checks (all read-only):
  1. personal paths — no `P:\\Pythoncode`, `C:\\Users\\<user>` or other
     machine-specific absolute paths in tracked files, except the
     documented "TO ADAPT" fallback lines in .bat files;
  2. excluded data — no USC-TIMIT corpus tree, no models/*.ckpt|*.pkl,
     no outputs/ files in the git index (tests/ committed excerpts are
     the documented exception);
  3. size — tracked payload < 40 MB;
  4. licensing — LICENSE present, CITATION.cff version field present,
     README credits SPARC (MIT Berkeley) and USC-TIMIT (corpus not
     redistributed), experimental/ labelled as not maintained.

Exit code 1 iff at least one blocking problem is found.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

PERSONAL_PATTERNS = [
    r"P:\\Pythoncode",
    r"C:\\Users\\[A-Za-z]+",
    r"C:/Users/[A-Za-z]+",
    r"P:/Pythoncode",
    r"P:\\ffmpeg",
    r"P:/ffmpeg",
]
ALLOWED_FALLBACK = re.compile(
    r"(TO ADAPT|to adapt|set USCTIMIT_ROOT=|set FFMPEG_PATH=)")


def tracked_files():
    p = subprocess.run(["git", "ls-files"], cwd=str(REPO), capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    return [Path(REPO) / line for line in p.stdout.splitlines() if line.strip()]


def main():
    problems, warnings = [], []

    files = tracked_files()

    # 1. personal paths in tracked text files
    for f in files:
        rel = f.relative_to(REPO).as_posix()
        if rel == "tools/audit_release.py":
            continue  # this scanner: its pattern literals are the needles
        confined = rel.startswith("experimental/")
        if f.suffix.lower() not in (".py", ".md", ".txt", ".bat", ".cff",
                                    ".yml", ".yaml", ".json", ".cfg", ".in",
                                    ".sty", ".tex", ".toml", ".ipynb"):
            continue
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            for pat in PERSONAL_PATTERNS:
                if re.search(pat, line):
                    if f.suffix.lower() == ".bat" and ALLOWED_FALLBACK.search(line):
                        warnings.append(
                            f"documented fallback path kept: {f.name}:{i}")
                    elif confined:
                        warnings.append(
                            f"personal path kept in confined (unmaintained) "
                            f"code: {f.name}:{i}")
                    else:
                        problems.append(
                            f"personal path in tracked file {f.name}:{i}: "
                            f"{line.strip()[:100]}")

    # 2. excluded data in the index
    for f in files:
        rel = f.relative_to(REPO).as_posix()
        if rel.startswith("outputs/"):
            problems.append(f"outputs/ file tracked: {rel}")
        elif rel.startswith(("models/", "sparc/")) and \
                rel.endswith((".ckpt", ".pkl")):
            problems.append(f"model checkpoint tracked: {rel}")
        elif rel.startswith("USC-TIMIT"):
            problems.append(f"corpus file tracked: {rel}")
        elif rel.startswith("tests/") and f.stat().st_size > 12_000_000:
            warnings.append(f"large committed test excerpt: {rel} "
                            f"({f.stat().st_size / 1e6:.1f} MB)")

    # corpus basename sanity: any tracked path containing the OneDrive bundle
    for f in files:
        if "OneDrive_1_16-06-2025" in str(f):
            problems.append(f"corpus bundle tracked: {f}")

    # 3. size
    total = sum(f.stat().st_size for f in files if f.is_file())
    mb = total / 1e6
    if mb >= 40:
        problems.append(f"tracked payload too large: {mb:.1f} MB >= 40 MB")
    else:
        warnings.append(f"tracked payload: {mb:.1f} MB (< 40 MB)")

    # 4. licensing / citation / credits
    lic = REPO / "LICENSE"
    if not lic.is_file():
        problems.append("LICENSE missing")
    cff = REPO / "CITATION.cff"
    if not cff.is_file():
        problems.append("CITATION.cff missing")
    else:
        t = cff.read_text(encoding="utf-8", errors="replace")
        if not re.search(r"^version:\s*\S+", t, re.M):
            problems.append("CITATION.cff has no version field")
    readme = (REPO / "README.md")
    if readme.is_file():
        rt = readme.read_text(encoding="utf-8", errors="replace")
        for needle, what in (
                ("SPARC", "SPARC credit"),
                ("USC-TIMIT", "USC-TIMIT credit"),
                ("not distributed", "corpus-not-distributed note")):
            if needle.lower() not in rt.lower():
                problems.append(f"README lacks the {what}")
    exp = REPO / "experimental" / "README.md"
    if exp.is_file():
        t = exp.read_text(encoding="utf-8", errors="replace").lower()
        if "not maintained" not in t and "non maintenu" not in t \
                and "not tested" not in t:
            problems.append("experimental/README.md not labelled unmaintained")
    else:
        problems.append("experimental/README.md missing")

    print(f"[audit_release] tracked files: {len(files)}")
    for w in warnings:
        print(f"  note: {w}")
    if problems:
        print(f"[audit_release] {len(problems)} BLOCKING problem(s):")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("[audit_release] repository hygiene OK (release-ready)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
