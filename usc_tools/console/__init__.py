# -*- coding: utf-8 -*-
"""On-demand DTW/CTW realignment console (v0.2 MVP).

``pipeline.Console`` — per-sentence inversion (SPARC models loaded once
per session, .npy caching) and per-sentence realignment numerically
identical to ``batch_dtw2ema``/``batch_ctw2ema`` (same output paths).
``cli.UscConsole`` — stdlib REPL on ``cmd.Cmd``. Design record:
``docs/CONSOLE_DESIGN.md``.
"""
