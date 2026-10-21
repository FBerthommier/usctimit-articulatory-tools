"""Lecture d'un fichier .trans USC-TIMIT (CSV : début, fin, phonème)."""
from pathlib import Path
import argparse


def parse_trans_file(filepath, target_phonemes=('iy', 'aa', 'uw')):
    matches = []
    with open(filepath, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 3:
                continue
            start, end, phoneme = float(parts[0]), float(parts[1]), parts[2].lower()
            if phoneme in target_phonemes:
                matches.append((phoneme, start, end))
    return matches


if __name__ == "__main__":
    _p = argparse.ArgumentParser(description="Extraction des voyelles cibles d'un .trans USC-TIMIT.")
    _p.add_argument("trans", nargs="?",
                    default=str(Path(__file__).resolve().parents[1] / "tests" / "usctimit_ema_f1_001_005.trans"))
    _a, _ = _p.parse_known_args()

    target_vowels = ['iy', 'ih', 'aa', 'ah', 'uw', 'uh']  # variantes de /i/, /a/, /u/
    occurrences = parse_trans_file(_a.trans, target_vowels)

    for phoneme, start, end in occurrences:
        print(f"{phoneme.upper()} de {start:.3f}s à {end:.3f}s")
