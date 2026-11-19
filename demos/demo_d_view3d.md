# Demo (d) — animated 3D EMA / MRI views

The interactive view scripts now live in `experimental/` (**confined**:
not maintained, excluded from CI — see `TECHNIQUES.md`): they must be run
from a graphical terminal, not headless. They need data produced by the
upstream steps (realignment pipelines, video overlays) or the USC-TIMIT
corpus.

## EMA + MRI + 3D model view (main)

```bash
# with the USC-TIMIT corpus (pointed to by $USCTIMIT_ROOT or
# --usc-timit-root) and the pipeline outputs in outputs/:
python experimental/View3DMRIema.py --speaker F1 --fname 106_110
# fname = sentence suffix, e.g. 106_110 (usctimit_ema_f1_106_110.mat)
```

The window shows the EMA trajectory (.mat), the overlaid MRI video
(`outputs/video/F1ctw/EMA2IRMdtwSuperpose/…_overlay.mp4`) and the VLAM
model (`experimental/synth/Maeda/vlm_output.avi`, produced by
`experimental/synth/Maeda/VLAMvidmaker.py`).

## Simplified view + correlations

```bash
python experimental/View3DEMAsimplified.py --speaker F1 --fname 006_010
```

## Non-interactive analyses (kept, tested)

```bash
python usc_tools/analysis/EffectiveDim.py      --speaker F1   # effective dimensionality
python usc_tools/analysis/DetectHoarseShoes.py --speaker F1   # oscillation artefacts
# (CausalDim.py and Ref3Dchoice.py: confined in experimental/)
```

## Without the corpus: quick checks

`EffectiveDim.py` and `DetectHoarseShoes.py` accept `--mat` to analyse a
single file, e.g. the committed test .mat:

```bash
python usc_tools/analysis/EffectiveDim.py --mat ../tests/usctimit_ema_f1_001_005.mat
python usc_tools/analysis/DetectHoarseShoes.py --mat ../tests/usctimit_ema_f1_001_005.mat
```
