#!/usr/bin/env python
"""Scan tracked text files for leftover French before the v0.2 EN-US pass.

Two detectors:
  1. accented characters (French letters and guillemets);
  2. French stop words written without accents (chemin, sortie, ...).

Default scope (what the CI ``english-check`` step enforces):
  * Python sources and docs under ``usc_tools/ common/ demos/ tests/ tools/``;
  * every ``.md`` file in the repository;
  * root-level scripts and config (``.bat``, ``.yml``, ``.ini``, ``Makefile``).

``--all`` extends the scan to the whole repository minus the declared
exclusions below; combine with ``--strict`` to make those hits blocking.

Exit code: 0 when clean, 1 when at least one hit is reported in blocking
mode (default scope, or ``--all --strict``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# French accented letters + guillemets. Typographic dashes/quotes used in
# English prose (em dash, curly quotes) are intentionally NOT flagged.
ACCENTS = set("àâäçéèêëîïôöùûüœÀÂÄÇÉÈÊËÎÏÔÖÙÛÜŒ«»")

# French words that carry no accent and must not appear in English output.
# Every entry was checked against common English technical vocabulary.
STOPWORDS = {
    # domain nouns
    "trame", "trames", "locuteur", "locuteurs", "chemin", "chemins",
    "pastille", "pastilles", "capteur", "capteurs", "phrase", "phrases",
    "sortie", "sorties", "entree", "entrees", "dossier", "dossiers",
    "fichier", "fichiers", "repertoire", "repertoires", "fenetre",
    "fenetres", "echantillon", "echantillons", "langue", "langues",
    "levre", "levres", "machoire", "palais", "voyelle", "voyelles",
    "consonne", "consonnes", "canaux", "decalage", "decalages",
    "modele", "modeles", "donnee", "donnees", "parametre", "parametres",
    "qualite", "duree", "courbe", "courbes", "legende", "titre",
    "tableau", "tableaux", "exemple", "exemples", "comparaison",
    "chaine", "chaines", "alignement", "realignement", "reel", "reels",
    "reelle", "reelles", "glissant", "glissante",
    # frequent function words that are never English
    "avec", "dans", "aucun", "aucune", "plusieurs",
    # common French identifier verbs / nouns (accent-free)
    "afficher", "affiche", "retourne", "retourner", "calcule", "lire",
    "ecrire", "nom", "noms", "couleur", "couleurs", "cible", "cibles",
    "toutes", "tous", "voir", "aussi", "donc", "puis", "vers",
}

TEXT_EXTENSIONS = {".py", ".md", ".bat", ".yml", ".yaml", ".ini", ".cfg",
                   ".toml", ".txt"}

ROOT_FILES = ["make_video_ema_irm.bat", "Makefile", "pytest.ini"]

# Declared exclusions -- each entry documents WHY it is out of scope.
DECLARED_EXCLUDES = [
    "sparc/**",             # upstream SPARC code, never modified here
    "CITATION.cff",         # author names are functional metadata
    "experimental/synth/**",  # Maeda/VLAM vowel tables ('è', 'é') are data
    "tools/check_english.py",  # this scanner: its stopword list is French
    ".git/**",              # repository internals
    ".pytest_cache/**",     # transient pytest cache
    "**/__pycache__/**",    # bytecode caches
    "outputs/**",           # generated artifacts, never committed
    "models/**",            # checkpoints, never committed
]

# Directories scanned by default (Python sources + their docs).
DEFAULT_DIRS = ["usc_tools", "common", "demos", "tests", "tools"]


def _is_excluded(rel_posix: str) -> bool:
    from fnmatch import fnmatch
    return any(fnmatch(rel_posix, pattern) for pattern in DECLARED_EXCLUDES)


def iter_target_files(scope_roots: list[str], include_root_files: bool):
    """Yield (absolute path, repo-relative posix path) for files to scan."""
    seen: set[Path] = set()
    for root in scope_roots:
        base = REPO_ROOT / root
        if base.is_file():
            candidates = [base]
        else:
            candidates = sorted(base.rglob("*")) if base.is_dir() else []
        for path in candidates:
            if not path.is_file() or path.suffix.lower() not in TEXT_EXTENSIONS:
                continue
            rel = path.relative_to(REPO_ROOT).as_posix()
            if _is_excluded(rel):
                continue
            if path not in seen:
                seen.add(path)
                yield path, rel
    if include_root_files:
        # Every .md anywhere in the repo (default scope promise), plus the
        # root-level scripts/config listed above.
        for path in sorted(REPO_ROOT.rglob("*.md")):
            rel = path.relative_to(REPO_ROOT).as_posix()
            if _is_excluded(rel) or path in seen:
                continue
            seen.add(path)
            yield path, rel
        for name in ROOT_FILES:
            path = REPO_ROOT / name
            if path.is_file() and path not in seen:
                seen.add(path)
                yield path, path.relative_to(REPO_ROOT).as_posix()


def read_text(path: Path) -> str:
    data = path.read_bytes()
    for encoding in ("utf-8", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def scan_file(path: Path, rel: str) -> list[str]:
    hits = []
    import re
    word_re = re.compile(r"[A-Za-z_]+")
    backticks = re.compile(r"`[^`]*`")
    # File names may legitimately derive from French (historical artifacts
    # such as langue_matrix.npy or ema-mri-alignement*.png): they are data.
    filename_re = re.compile(
        r"[A-Za-z0-9_\-]+\*?\.(?:npy|png|csv|mat|mp4|avi|wav|json|gif|"
        r"jpg|jpeg|txt|trans|log)\b")
    is_md = path.suffix == ".md"
    for lineno, line in enumerate(read_text(path).splitlines(), start=1):
        if "# noqa: en" in line:
            continue  # explicit per-line allowance
        for char in line:
            if char in ACCENTS:
                hits.append(f"{rel}:{lineno}: [accent] {char!r} in: "
                            f"{line.strip()[:90]}")
                break  # one report per line is enough
        # Drop file names, and in Markdown also code spans (identifiers,
        # paths), then check every identifier part against the stop list.
        haystack = filename_re.sub(" ", line)
        if is_md:
            haystack = backticks.sub(" ", haystack)
        for token in word_re.findall(haystack):
            for part in token.split("_"):
                if part.lower() in STOPWORDS:
                    hits.append(f"{rel}:{lineno}: [fr-word] {part!r} in: "
                                f"{line.strip()[:90]}")
    return hits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check that shipped text is US English.")
    parser.add_argument("--scope", nargs="*", default=None,
                        help="directories or files to scan "
                             "(default: enforced CI scope)")
    parser.add_argument("--all", action="store_true",
                        help="scan the whole repository except declared "
                             "exclusions (informational unless --strict)")
    parser.add_argument("--strict", action="store_true",
                        help="exit 1 on hits even in --all mode")
    args = parser.parse_args(argv)

    if args.all:
        all_hits = [h for path, rel in iter_target_files(["."], True)
                    for h in scan_file(path, rel)]
        blocking = args.strict
    else:
        roots = args.scope if args.scope else DEFAULT_DIRS
        all_hits = []
        for path, rel in iter_target_files(roots, include_root_files=True):
            all_hits.extend(scan_file(path, rel))
        blocking = True

    for hit in all_hits:
        print(hit)
    print(f"\n{len(all_hits)} hit(s) in scope "
          f"({'blocking' if blocking else 'informational'}).")
    if all_hits and blocking:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
