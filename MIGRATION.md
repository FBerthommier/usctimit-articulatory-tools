# MIGRATION — de `P:\Pythoncode\{SPARC,Ema2polar}` vers ce dépôt

Ce document recense les renommages effectués (retrait des suffixes
d'itération) et les chemins à reconfigurer après migration.

## 1. Origines

| Zone historique | Contenu | Destination |
|---|---|---|
| `P:\Pythoncode\SPARC\Speech-Articulatory-Coding-main\` | pipeline SPARC + scripts expérimentaux | `sparc/`, `realign/`, `view3d/`, `synth/` |
| `P:\Pythoncode\Ema2polar\` | conversion EMA→polaire, lecteurs | `ema2polar/` |
| `P:\Pythoncode\Ema2polar\USC-TIMIT\` | scripts tournant à côté de la base | `ema2polar/` |

La copie a été faite par `P:\Pythoncode\SPARC\build_repo.py` (reproductible).

## 2. Renommages (suffixes d'itération supprimés)

### realign/ (depuis Speech-Articulatory-Coding-main\)
| Avant | Après |
|---|---|
| `apply_dtw_video7.py` | `realign/apply_dtw_video.py` |
| `batch_ctw2video4.py` | `realign/batch_ctw2video.py` |
| `run_inversion_dtw11.py` | `realign/run_inversion_dtw.py` |
| `batch_2mask2.py` | `realign/batch_2mask.py` |
| `plot2irm5.py` | `realign/plot2irm.py` |
| `comparema8b.py` | `realign/comparema.py` |
| `batch_dynacorr3.py` | `realign/batch_dynacorr.py` |
| `animelaudio8.py` | `realign/animelaudio.py` |
| `verifdur3.py` | `realign/ref/verifdur.py` |
| `extractavi2wav2.py` | `realign/ref/extractavi2wav.py` |
| `batch_ctw2ema.py`, `batch_dtw2ema.py`, `batch_estimEMA.py`, `CTWimprove.py`, `remixref.py` | noms inchangés (`realign/`, `realign/ref/`) |

Script **nouveau** : `realign/video_ema_irm.py` (vidéo composite EMA/IRM
monophrase : SPARC + CTW IRM→EMA, panneau PCA/ellipse + projection sur l'IRM,
ralenti ×4, MP4 avec bande son) — consolide `animelaudio.py` (panneau gauche,
audio ralenti), `plot2irm.py` (overlay, dont la recette exacte de recadrage :
miroir horizontal de l'IRM + `scale_tongue (3.5,-2.70)/offset (1220,103)`,
`scale_jawlip (2.5,-2.5)/offset (1200,100)` en coordonnées du composite
1400×600) et `batch_ctw2video.py` (application du chemin CTW aux frames
25 Hz). Lanceur batch : `make_video_ema_irm.bat` (séquence en argument).

### view3d/
| Avant | Après |
|---|---|
| `View3DEMAsimplified6.py` | `view3d/View3DEMAsimplified.py` |
| `View3DMRIema4.py` | `view3d/View3DMRIema.py` |
| `EffectiveDim2.py` | `view3d/EffectiveDim.py` |
| `CausalDim4.py` | `view3d/CausalDim.py` |
| `DetectHoarseShoes7.py` | `view3d/DetectHoarseShoes.py` |
| `Ref3Dchoice.py` | `view3d/Ref3Dchoice.py` |

### ema2polar/ (depuis Ema2polar\ et Ema2polar\USC-TIMIT\)
| Avant | Après |
|---|---|
| `ema2polar3g.py` | `ema2polar/ema2polar.py` |
| `drawellipse6.py` | `ema2polar/drawellipse.py` |
| `projectR2C2.py` | `ema2polar/projectR2C.py` |
| `readema8.py` | `ema2polar/readema.py` |
| `readmat4.py` | `ema2polar/readmat.py` |
| `readtrans3.py` | `ema2polar/readtrans.py` |
| `plotmat12.py` | `ema2polar/plotmat.py` |
| `plotphase6.py` | `ema2polar/plotphase.py` |
| `compact4.py` | `ema2polar/compact.py` |
| `cumlangue2.py` | `ema2polar/cumlangue.py` |
| `icalangue3.py` | `ema2polar/icalangue.py` |
| `associerIRM6.py` | `ema2polar/associerIRM.py` |
| `wrapvideo9.py` | `ema2polar/wrapvideo.py` |
| `slowirm3.py` | `ema2polar/slowirm.py` |
| `sidebyside4.py` | `ema2polar/sidebyside.py` |
| `extractframes2.py` | `ema2polar/extractframes.py` |
| `warp_video_to_audio.py`, `convert2mp4.py`, `vocema.py`, `BSpca.py` | noms inchangés |

### synth/
| Avant | Après |
|---|---|
| `synthSYL.py` (racine) | `synth/synthSYL.py` |
| `Maeda\synthSYLVcourtes3.py` | `synth/Maeda/synthSYLVcourtes.py` |
| `Maeda\VLAMvidmaker2.py` | `synth/Maeda/VLAMvidmaker.py` |
| `Maeda\VLAMmetrics5.py` | `synth/Maeda/VLAMmetrics.py` |
| `Maeda\superpose2.py` | `synth/Maeda/superpose.py` |

### sparc/ (upstream intact, hors backups)
Les fichiers `*_sau.py` / `src_extractor-sau.py` (copies de sauvegarde
locales) n'ont **pas** été repris ; le package amont est inchangé par
ailleurs. Assets ajoutés à côté des scripts qui les chargent :
`mask_680x680.png`, `param6.json`, `pca_objects_f1.json` (realign/),
`ellipse_clicks.json`, `ellipse_clicks_tng2.json` (ema2polar/).

## 3. Chemins à reconfigurer

Tous les chemins absolus (`P:\ffmpeg\ffmpeg.exe`,
`P:\Pythoncode\...`, `P:\Pythoncode\Ema2polar\USC-TIMIT\...`) ont été
remplacés par la résolution CLI > variable d'environnement > défaut
(voir `common/usc.py`) :

| Ancien codage en dur | Nouveau |
|---|---|
| `P:\ffmpeg\ffmpeg.exe` | `--ffmpeg` / `$FFMPEG_PATH` / `ffmpeg` du PATH |
| `...\Ema2polar\USC-TIMIT\OneDrive_1_16-06-2025\...` | `--usc-timit-root` / `$USCTIMIT_ROOT` (défaut `<dépôt>/USC-TIMIT/OneDrive_1_16-06-2025`) |
| `P:\Pythoncode\SPARC\outputs\...` | `--outputs-dir` / `$OUTPUTS_DIR` (défaut `<dépôt>/outputs`) |
| `...models\wavlm_large-9_cut-10_mngu_linear.pkl` | `$SPARC_LINEAR_MODEL` (défaut `<dépôt>/models/...`, voir `models/README.md`) |
| `Maeda\vlm_output.avi`, `vlm_output_25fps_dubbed.mp4` | générés par `synth/Maeda/VLAMvidmaker.py` dans le dossier du script |
| cwd `Ema2polar\USC-TIMIT` (chemins relatifs `OneDrive_...`) | résolus via `usc_dir()` ; fichiers de travail (warps, GIF) → `<dépôt>/outputs/` ou cwd |

Correspondance des sorties : `P:\Pythoncode\SPARC\outputs\video\F1ctw\...`
devient `<dépôt>/outputs/video/<locuteur>ctw/...` (le locuteur est
paramétrable via `--speaker`).

## 4. Ajustements de compatibilité (API récentes)

- `dtw-python` : `_, _, _, path = dtw(...)` (ancien unpack) remplacé par
  l'objet retourné (`alignment.index1/.index2`) dans `realign/batch_dtw2ema.py`,
  `realign/batch_ctw2ema.py` et `demos/demo_b_dtw_ctw.py`.
- numpy 2.x : `ndarray.ptp()` → `np.ptp()` (démo b).
- `moviepy` épinglé `<2.0` (l'API `moviepy.editor` n'existe plus en 2.x).
- `wrapvideo.py` : ouverture automatique du lecteur média neutralisable (`--no-open`).
- `ema2polar.py` : options `--stride`/`--fps` (GIF temps réel allégé).

## 5. Non migrés (voir RAPPORT_PACKAGING.md)

jPCA, versions intermédiaires numérotées, binaires lourds régénérables,
`MOCHA/`, `PB/`, zip de `D:\USC-TIMIT\`, `F1cut/`, `alvocbase/` (inexistant),
`F01_B01_S01_R01_F.mov` (fichier corrompu — placeholder OneDrive).

## 6. Restructuration en modules fonctionnels (2e vague, 2026-11-19)

After the triage (see `TECHNIQUES.md`), the kept scripts were regrouped by
capability into the `usc_tools/` package; confined studies moved to
`experimental/` (not maintained, excluded from CI):

| Old path | New path |
|---|---|
| `ema2polar/readmat.py`, `readtrans.py` | `usc_tools/io/` |
| `realign/ref/extractavi2wav.py` | `usc_tools/io/` (ffmpeg now resolved via `common.usc.find_ffmpeg`: `--ffmpeg` > `$FFMPEG_PATH` > PATH) |
| `realign/batch_dtw2ema.py`, `batch_ctw2ema.py`, `batch_ctw2video.py`, `batch_estimEMA.py` | `usc_tools/align/` |
| `realign/video_ema_irm.py` (+ `pca_objects_f1.json`) | `usc_tools/render/` |
| `ema2polar/ema2polar.py`, `cumlangue.py` (+ `ellipse_clicks*.json`) | `usc_tools/polar/` |
| `view3d/EffectiveDim.py`, `DetectHoarseShoes.py` | `usc_tools/analysis/` |
| `ema2polar/wrapvideo.py`, `slowirm.py`, `sidebyside.py`, `extractframes.py` | `usc_tools/warp/` |
| confined techniques (see `TECHNIQUES.md`) | `experimental/` |

Reusable logic extracted into importable modules (identical numerics,
no algorithm change):

- `usc_tools/inversion/api.py` — `sparc_inversion(wav, cache, device)`
  (from `video_ema_irm.py`);
- `usc_tools/align/ctw.py` — `ctw_ref_to_tar()`, `test_alignment()`
  (from `video_ema_irm.py`);
- `usc_tools/io/ema.py` — `load_usctimit_channels()`,
  `extract_phoneme_labels_per_frame()` (from `video_ema_irm.py`);
- `usc_tools/render/recipe.py` — dots recipe (`RECIPE_TONGUE/JAWLIP`,
  `build_ema_to_frame_maps()`), head registration (`estimate_head_shift()`),
  PCA objects (`load_pca_objects()`, `transform_with_pca()`),
  `draw_ema_on_frame()` (from `video_ema_irm.py`).

Batch scripts remain CLI-runnable: `python -m usc_tools.align.batch_ctw2ema
--speaker F1 --limit 1` (or direct path `python usc_tools/align/batch_ctw2ema.py`).
All moved scripts had their repo-root `sys.path` anchor bumped one level
(`parents[1]` -> `parents[2]`); `make_video_ema_irm.bat`, the demos and the
CI compile/lint paths now point at `usc_tools/`.
