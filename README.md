# usctimit-articulatory-tools

Tools around the **USC-TIMIT** articulatory speech corpus
(Narayanan et al. 2014, USC SAIL lab; speakers F1/F5 among others):
speech-to-articulation
inversion (**SPARC**), inter-session EMA/MRI realignment by DTW/CTW,
composite EMA/MRI video rendering, polar/ellipse transforms and
dimensionality analyses.

[![CI](https://github.com/FBerthommier/usctimit-articulatory-tools/actions/workflows/ci.yml/badge.svg)](https://github.com/FBerthommier/usctimit-articulatory-tools/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.9%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Every kept technique is validated, isolated in a functional module and
covered by an automated end-to-end test — the decisions and evidence are
recorded in **[TECHNIQUES.md](TECHNIQUES.md)**. Studies that did not make
the cut are confined in `experimental/` (not maintained, not tested in CI).

```
               ┌─────────────────────────────────────────────────────────┐
 audio (.wav) ─┤  SPARC (WavLM)  →  estimated EMA, 12 channels @ 50 Hz    │
               │  usc_tools/inversion/   (vendored sparc/, MIT)           │
               └───────┬─────────────────────────────────────────────────┘
                       │
               ┌───────▼─────────────────────────────────────────────────┐
               │  Inter-session realignment DTW / CTW                     │
               │  EMA-session wav ↔ MRI-session wav → measured EMA (.mat) │
               │  and 25 Hz MRI video frames                              │
               │  usc_tools/align/                                         │
               └───────┬───────────────────────────┬─────────────────────┘
                       │                           │
            ┌──────────▼──────────┐     ┌──────────▼──────────────────────┐
            │ composite EMA/MRI   │     │ MFCC video warping, slow-mo     │
            │ video + soundtrack  │     │ usc_tools/warp/                 │
            │ usc_tools/render/   │     └─────────────────────────────────┘
            └─────────────────────┘
                       │
     ┌─────────────────┼───────────────────┐
     ▼                 ▼                   ▼
 ellipses/polar   dimensionality &    readers .mat/.trans/.ema
 usc_tools/polar/ oscillation tests   usc_tools/io/
                  usc_tools/analysis/
```

## Repository layout

| Folder | Contents |
|---|---|
| `usc_tools/` | The validated toolkit, one capability per module (see the module READMEs): `io` (readers, AVI audio extraction), `inversion` (SPARC wrappers), `align` (DTW/CTW pipelines + video re-timing + `corr_viewer` local-correlation explorer), `render` (composite EMA/MRI video), `polar` (ellipses/polar coordinates), `analysis` (effective dimensionality, oscillation battery), `warp` (video warping/slow-motion), `console` (on-demand realignment REPL), `gui.py` (shared tkinter file pickers for the menu modes). |
| `sparc/` | Upstream **SPARC** package, vendored unmodified (MIT, Berkeley Speech Group) — see `sparc/README.md`. |
| `common/` | Shared constants (EMA channels 12→9, sampling rates 100.08/50/25 Hz) and path resolution (CLI > env variable > default). |
| `demos/` | Step-by-step demonstrations (a → e), runnable on the committed `tests/` data only. |
| `tests/` | pytest end-to-end suite (36 tests, `slow` marker for SPARC-dependent ones) + committed USC-TIMIT excerpts (F1/F5, 13.5 MB) and SPARC fixtures. |
| `experimental/` | Confined studies — kept for reference, **not maintained, not tested in CI** (see `experimental/README.md`). |
| `models/` | SPARC checkpoints (to download, see `models/README.md`). |

Status of every technique (kept / confined / dropped, with the evidence):
**[TECHNIQUES.md](TECHNIQUES.md)**. Program catalog:
**[PROGRAMS.md](PROGRAMS.md)**. Methodological audit of the EMA→MRI
projection (Kim et al. 2014): `AUDIT_PROJECTION_EMA_IRM.md`.

## Documentation

- **[docs/TUTORIAL.md](docs/TUTORIAL.md)** — hands-on tutorial, from a
  first SPARC inversion to the composite EMA/MRI video (runs on the
  committed `tests/` data, real output values included).
- **[docs/TECHNICAL_MANUAL.md](docs/TECHNICAL_MANUAL.md)** — reference
  manual: architecture, data formats, algorithms, complete CLI and
  importable-API reference, known pitfalls, measured performance.
- **[docs/CONSOLE_DESIGN.md](docs/CONSOLE_DESIGN.md)** — design of the
  on-demand realignment console (`usc_tools/console/`).

## Requirements

- **Python ≥ 3.9** (tested 3.11 / 3.14), **PyTorch ≥ 2.6** to load WavLM
  (SPARC steps only; the fast test suite runs without torch).
- **ffmpeg** in the `PATH`, or the `FFMPEG_PATH` variable (video steps).
- Packages: `pip install -r requirements.txt`
- Models: see `models/README.md` (66 MB checkpoint + 110 KB linear model).
- **USC-TIMIT corpus** (8.3 GB): *not distributed* — request it from the
  corpus authors. Once extracted it must expose
  `EMA/Data/F1/{wav,mat,trans}` and `MRI/Data/F1/{wav,wav2,trans,avi_25Hz,avi_withaudio}`.

## Path configuration

Three mechanisms, in priority order (CLI argument > environment variable >
default) — see `common/usc.py`:

| Resource | CLI | Env variable | Default |
|---|---|---|---|
| USC-TIMIT corpus | `--usc-timit-root` | `USCTIMIT_ROOT` | `<repo>/USC-TIMIT/OneDrive_1_16-06-2025` |
| Outputs | `--outputs-dir` | `OUTPUTS_DIR` | `<repo>/outputs` |
| ffmpeg | `--ffmpeg` | `FFMPEG_PATH` | `ffmpeg` from the PATH |

Shared constants: `common/usc.py` (`USC_EMA_SENSORS`,
`SPARC_EMA_CHANNELS_12`, `EMA_CHANNELS_9`, `FS_EMA_USC=100.08`,
`FS_EMA_SPARC=50`, `FS_VIDEO_MRI=25`, `ema12_to_9()`).

## Quickstart (demos, no corpus needed)

```bash
pip install -r requirements.txt
# models (once):
huggingface-cli download cheoljun95/Speech-Articulatory-Coding \
    model_english_1500k.ckpt wavlm_large-9_cut-10_mngu_linear.pkl --local-dir models

cd demos
python demo_a_sparc_inversion.py      # (a) SPARC inversion on tests/usctimit_ema_f1_001_005.wav
python demo_b_dtw_ctw.py              # (b) DTW/CTW: estimated vs measured EMA (.mat)
python demo_c_video_realign.py        # (c) MFCC warping of an MRI video onto the EMA audio
# (d) 3D interactive views: see demos/demo_d_view3d.md (confined tools)
python demo_e_ema2polar.py            # (e) EMA → ellipses/polar + animated GIF
```

Every demo runs on the sole files of `tests/`; the batch pipelines process
the whole corpus via `--usc-timit-root`.

## Full pipelines (corpus required)

```bash
# CTW realignment of every F1 sentence (measured EMA warped per sentence)
python -m usc_tools.align.batch_ctw2ema --speaker F1 --usc-timit-root <root> --limit 1

# re-timing of the 25 Hz MRI videos along the same paths
python -m usc_tools.align.batch_ctw2video --speaker F1 --usc-timit-root <root> --limit 1

# aligned-EMA quality (per-channel correlations)
python -m usc_tools.align.batch_estimEMA --speaker F1 --usc-timit-root <root>
```

Reference figures (F1): mean |r| = 0.77 (max 0.85) measured EMA vs warped
MRI session; inter-session offset absorbed by CTW ≈ +34 frames at the end
of sentence 001_005.

## Composite EMA/MRI video (flagship demo)

One sentence → MP4: SPARC + CTW realignment of the MRI video, left panel
EMA + PCA ellipses + phoneme, right panel EMA pellets projected on the
mirrored MRI (calibrated recipe, automatic head registration), ×4
slow-down, normalized soundtrack:

```bash
python usc_tools/render/video_ema_irm.py                     # tests/, F1 001_005, ×4
python usc_tools/render/video_ema_irm.py --speaker F1 --fname 006_010 \
    --usc-timit-root <root> --slowdown 4
# Windows launcher (sequence name as argument):
make_video_ema_irm.bat 006_010 F1
```

The pellet placement recipe (mirrored MRI, tongue scale (3.5, −2.70) /
offset (1220, 103), lips-jaw (2.5, −2.5) / (1200, 100)) is the historical
`plot2irm.py` calibration, now embedded in `usc_tools/render/recipe.py`
with automatic head-translation registration (phase correlation,
confidences 0.93–0.99). Physical scale: 2.9 mm/px → 3.04 px/mm on the
600-px panel (audit A2 in `AUDIT_PROJECTION_EMA_IRM.md`).

## Tests

```bash
pytest -m "not slow"      # fast suite (no torch): readers, alignment on
                          # committed fixtures, analysis, warp, polar — ~1 min
pytest -m slow            # SPARC end-to-end: inversion, composite render,
                          # full in-memory chain (torch CPU, models required)
make test                 # same as the first line (Makefile)
```

CI (`.github/workflows/ci.yml`): `fast-tests` on every push (no torch) and
`slow-tests` on demand / weekly (torch CPU + checkpoints).

## License and credits

- **SPARC**: MIT © Berkeley Speech Group (Cheol Jun Cho) —
  <https://github.com/Berkeley-Speech-Group/Speech-Articulatory-Coding>,
  "Coding Speech through Vocal Tract Kinematics"
  ([arXiv:2406.12998](https://arxiv.org/abs/2406.12998)). Vendored as-is
  in `sparc/`.
- **USC-TIMIT**: rtMRI + EMA speech production corpus (USC, SAIL lab).
  Cite *Narayanan et al. (2014)*, "Real-time magnetic resonance imaging
  and electromagnetic articulography database for speech production
  research (TC)", *J. Acoust. Soc. Am.* 136(4), 1787–1801,
  [DOI 10.1121/1.4894181](https://doi.org/10.1121/1.4894181). The corpus
  is **not distributed** with this repository and must be obtained from
  its authors; this code only provides readers and processing.
- Original scripts (`usc_tools/`, `common/`, `demos/`): MIT, see
  `LICENSE`.

## History / migration

This repository consolidates two historical development zones; the
renames, the module restructure and the paths to reconfigure are
documented in `MIGRATION.md`.
