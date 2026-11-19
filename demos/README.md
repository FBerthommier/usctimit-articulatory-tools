# Démos pas-à-pas

Cinq démonstrations indépendantes, exécutables **sans la base USC-TIMIT**
(uniquement avec `tests/`), dans l'ordre du pipeline :

| Démo | Commande | Étape illustrée | Sorties |
|---|---|---|---|
| (a) | `python demo_a_sparc_inversion.py` | extraction SPARC (WavLM) + inversion wav→EMA | `outputs/demo_a/` : `.npy` 12 canaux @ 50 Hz + figure |
| (b) | `python demo_b_dtw_ctw.py` | DTW (dtw-python) / CTW (tslearn) entre sessions EMA et IRM, application au `.mat` de référence | `outputs/demo_b/` : EMA réalignés, chemin DTW, corrélations + figure |
| (c) | `python demo_c_video_realign.py` | warping temporel d'une vidéo IRM sur l'audio EMA | `outputs/demo_c/` : vidéo `.mp4` réalignée |
| (d) | `demo_d_view3d.md` (à lire) | vues 3D interactives EMA/IRM/VLAM | fenêtre matplotlib (nécessite données amont ou base) |
| (e) | `python demo_e_ema2polar.py` | EMA → ellipses → coordonnées polaires (ema2polar) | `outputs/demo_e/` : GIF animé par capteur |
| (f) | `python ../usc_tools/render/video_ema_irm.py` | vidéo composite EMA/IRM : CTW IRM→EMA (SPARC), PCA/ellipse + projection IRM, ralenti 4×, MP4 avec bande son | `outputs/video_ema_irm/<stem>/` : MP4 + AVI + chemin CTW |

## Prérequis

- (a) et (b) : `torch>=2.6`, `transformers`, `models/wavlm_large-9_cut-10_mngu_linear.pkl`
  (voir `../models/README.md`) ; le premier appel télécharge WavLM depuis le
  Hub Hugging Face.
- (c) : `ffmpeg` dans le `PATH` (ou `$FFMPEG_PATH`), `librosa`, `moviepy`.
- (e) : `matplotlib` (PillowWriter).
- Tous : lancer depuis ce dossier `demos/` ou depuis la racine du dépôt
  (les chemins sont résolus relativement au dépôt).

## Équivalents « pipeline complet »

Chaque démo est la version mono-phrase des scripts de production :

| Démo | Scripts complets |
|---|---|
| (a) | `usc_tools/align/batch_dtw2ema.py`, `usc_tools/align/batch_ctw2ema.py` (inversion incluse) |
| (b) | `usc_tools/align/batch_dtw2ema.py`, `usc_tools/align/batch_ctw2ema.py`, `usc_tools/align/batch_estimEMA.py` |
| (c) | `usc_tools/warp/wrapvideo.py` ; pipeline IRM complet : `usc_tools/align/batch_ctw2video.py` |
| (d) | analyses : `usc_tools/analysis/*` ; vues interactives confinées : `experimental/*` |
| (e) | `usc_tools/polar/ema2polar.py`, `usc_tools/polar/cumlangue.py` |

Ces scripts traitent la base entière : `--usc-timit-root /chemin/OneDrive_1_16-06-2025 --speaker F1`.
