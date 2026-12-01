# -*- coding: utf-8 -*-
"""On-demand realignment console (stdlib REPL on cmd.Cmd — no new dependency).

Commands (see docs/CONSOLE_DESIGN.md for the full design):

    load <speaker> [--root DIR]     select speaker + corpus root
    sentences                       list the sentence-file stems
    invert <stem>                   SPARC inversion of both sessions (cached)
    align <stem> [--method ctw|dtw] [--apply ema|video]
    diag <stem>                     absorbed offset + per-channel |r|
    report                          session summary
    export                          write outputs/console/report.md
    cache list|clear                inversion cache inventory / delete
    help, quit

Batch usage (stdin piped): the tests drive the console with
``python -m usc_tools.console.cli --speaker F1 --usc-timit-root R <
commands.txt``; every command is journaled in outputs/console/log.md.
"""
from __future__ import annotations

import argparse
import shlex
import sys
from cmd import Cmd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from usc_tools.console.pipeline import Console, parse_stem  # noqa: E402

PROMPT = "(usc) "


def tokenize(arg: str):
    """Split a command line without eating Windows path backslashes
    (shlex posix mode treats '\\' as an escape character)."""
    return [tok.strip('"\'') for tok in shlex.split(arg, posix=False)]


def parse_align_args(tokens):
    """'stem --method dtw --apply video' -> (stem, label, method, apply)."""
    method, apply_to = "ctw", "ema"
    positional = []
    it = iter(tokens)
    for tok in it:
        if tok == "--method":
            method = next(it, "")
        elif tok == "--apply":
            apply_to = next(it, "")
        elif tok.startswith("--method="):
            method = tok.split("=", 1)[1]
        elif tok.startswith("--apply="):
            apply_to = tok.split("=", 1)[1]
        else:
            positional.append(tok)
    stem, label = parse_stem(positional[0]) if positional else ("", None)
    return stem, label, method, apply_to


class UscConsole(Cmd):
    intro = ("usc_tools console — DTW/CTW realignment on demand "
             "(type help or ? to list commands)")
    prompt = PROMPT

    def __init__(self, speaker="F1", usc_root=None, outputs_root=None,
                 device="cpu"):
        super().__init__()
        self.console = Console(speaker, usc_root=usc_root,
                               outputs_root=outputs_root, device=device)

    # ------------------------------------------------------------ helpers
    def _error(self, message):
        print(f"[console] error: {message}")
        self.console.log(f"error: {message}")

    # ----------------------------------------------------------- commands
    def do_load(self, arg):
        """load <speaker> [--root DIR] — select the speaker + corpus root."""
        tokens = tokenize(arg)
        if not tokens:
            print("[console] usage: load <speaker> [--root DIR] "
                  "(current: {0})".format(self.console.speaker))
            return
        speaker = tokens[0]
        root = None
        if "--root" in tokens:
            root = tokens[tokens.index("--root") + 1]
        try:
            new = Console(speaker, usc_root=root,
                          outputs_root=self.console.outputs,
                          device=self.console.device)
        except Exception as exc:
            self._error(f"cannot load {speaker}: {exc}")
            return
        if not new.corpus_mounted():
            self._error(
                f"corpus not found at {new.root} — pass --root DIR or set "
                "USCTIMIT_ROOT (expected EMA/Data/<spk>/... MRI/Data/<spk>/...)")
            return
        self.console = new
        stems = self.console.stems()
        print(f"[console] speaker {self.console.speaker} loaded "
              f"({len(stems)} sentence files, root {self.console.root})")
        self.console.log(f"load {self.console.speaker} "
                         f"({len(stems)} stems)")

    def do_sentences(self, arg):
        """sentences — list the sentence-file stems of the corpus."""
        stems = self.console.stems()
        if not stems:
            self._error(f"no sentence files under "
                        f"{self.console.dirs()['ema_wav']} (corpus mounted?)")
            return
        for stem in stems[:10]:
            print(f"  {stem}   (5 sentences: {stem.replace('_', ' to ')})")
        if len(stems) > 10:
            print(f"  ... {len(stems) - 10} more (total {len(stems)})")

    def do_invert(self, arg):
        """invert <stem> — SPARC inversion of both sessions (cached)."""
        stem, label, *_ = parse_align_args(tokenize(arg))
        if not stem:
            self._error("usage: invert <stem> (e.g. invert 001_005)")
            return
        display = f"{stem}:{label}" if label else stem
        try:
            estim = self.console.invert(stem)
        except FileNotFoundError as exc:
            self._error(str(exc))
            return
        for session, arr in estim.items():
            print(f"[console] {display} {session}: {arr.shape} @ 50 Hz")

    def do_align(self, arg):
        """align <stem> [--method ctw|dtw] [--apply ema|video]"""
        stem, label, method, apply_to = parse_align_args(tokenize(arg))
        if not stem:
            self._error("usage: align <stem> [--method ctw|dtw] "
                        "[--apply ema|video]")
            return
        try:
            result = self.console.align(stem, method=method,
                                        apply_to=(apply_to,))
        except NotImplementedError as exc:
            self._error(str(exc))
            return
        except FileNotFoundError as exc:
            self._error(str(exc))
            return
        except (ValueError, KeyError, OSError) as exc:
            # unknown method / unreadable .mat: report and keep the REPL
            self._error(f"cannot realign {stem} ({exc})")
            return
        print(f"[console] mapping: {result['n_in']} -> {result['n_out']} "
              f"frames, indices in "
              f"[{result['ema_indices'].min()}, {result['ema_indices'].max()}]")

    def do_diag(self, arg):
        """diag <stem> — absorbed inter-session offset + correlations."""
        stem, label, *_ = parse_align_args(tokenize(arg))
        if not stem:
            self._error("usage: diag <stem> (e.g. diag 001_005)")
            return
        try:
            self.console.diag(stem)
        except FileNotFoundError as exc:
            self._error(str(exc))
            return

    def do_report(self, arg):
        """report — session summary (events, cache)."""
        print(self.console.report())

    def do_export(self, arg):
        """export — write the session report to outputs/console/report.md."""
        out = self.console.outputs / "console" / "report.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.console.report() + "\n", encoding="utf-8")
        print(f"[console] report written: {out}")
        self.console.log("export report")

    def do_cache(self, arg):
        """cache list|clear — inversion cache inventory / delete."""
        sub = tokenize(arg)
        if not sub:
            self._error("usage: cache list|clear")
            return
        if sub[0] == "list":
            caches = self.console.cache_list()
            if not caches:
                print("[console] cache empty")
                return
            for cache in caches:
                print(f"  {cache.name}")
            print(f"[console] {len(caches)} file(s)")
        elif sub[0] == "clear":
            print(f"[console] removed {self.console.cache_clear()} "
                  f"cache file(s)")
        else:
            self._error(f"unknown cache sub-command {sub[0]!r} (list|clear)")

    def do_quit(self, arg):
        """quit — exit the console."""
        print("[console] bye")
        return True

    do_EOF = do_quit

    def emptyline(self):
        return None  # empty line: no-op (do not repeat the last command)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="On-demand DTW/CTW realignment console (REPL).")
    parser.add_argument("--speaker", default="F1")
    parser.add_argument("--usc-timit-root", default=None)
    parser.add_argument("--outputs-dir", default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    console = UscConsole(speaker=args.speaker, usc_root=args.usc_timit_root,
                         outputs_root=args.outputs_dir, device=args.device)
    console.cmdloop()   # interactive REPL; stdin may also be piped
    return 0


if __name__ == "__main__":
    sys.exit(main())
