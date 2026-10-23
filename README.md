# usctimit-articulatory-tools

Outils autour du corpus **USC-TIMIT** (Byrd & Narayanan, USC Speech Dynamics
; locuteurs F1/F5 notamment) : extraction d'articulation depuis l'audio
(**SPARC**), inversion wav→EMA, réalignement EMA/IRM par DTW/CTW, vues 3D,
conversion EMA→ellipses/coordonnées polaires et synthèse articulatoire
(modèle de Maeda / VLAM).

```
                 ┌─────────────────────────────────────────────────────────┐
   audio (.wav) ─┤  SPARC (WavLM)  →  EMA estimés 12 canaux @ 50 Hz        │
                 │  sparc/                                                  │
                 └───────┬─────────────────────────────────────────────────┘
                         │
                 ┌───────▼─────────────────────────────────────────────────┐
                 │  Réalignement DTW / CTW                                 │
                 │  EMA (réf .mat 200 Hz)  ↔  EMA estimés ↔  vidéo IRM     │
                 │  realign/  (batch_dtw2ema, batch_ctw2ema,               │
                 │            batch_ctw2video, apply_dtw_video, ...)       │
                 └───────┬─────────────────────────────┬───────────────────┘
                         │                             │
              ┌──────────▼──────────┐        ┌─────────▼──────────────────┐
              │  Vues 3D / analyses │        │  EMA → ellipses / polaire  │
              │  view3d/            │        │  ema2polar/                │
              └─────────────────────┘        └─────────┬──────────────────┘
                                                        │
                                              ┌─────────▼──────────────┐
                                              │  Synthèse (Maeda/VLAM) │
                                              │  synth/                │
                                              └────────────────────────┘
```

## Organisation du dépôt

| Dossier | Contenu |
|---|---|
| `sparc/` | Package upstream **SPARC** intact (MIT, Berkeley Speech Group) : extraction articulatoire, inversion, synthèse. Voir `sparc/README.md`. |
| `realign/` | Pipelines de réalignement EMA/IRM par DTW et CTW, application aux vidéos IRM, estimation de qualité, animations. `ref/` : helpers (amélioration CTW, remix audio, extraction wav des AVI). |
| `view3d/` | Vues 3D interactives EMA/IRM et analyses de dimensionnalité effective / causalité. |
| `ema2polar/` | Lecteurs `.mat`/`.trans`/`.ema` USC-TIMIT, conversion EMA→ellipses→coordonnées polaires, warping vidéo/audio, montages. |
| `synth/` | Synthèse articulatory-to-acoustic via le modèle de Maeda (`synthSYL`, variantes « courtes ») et vidéos VLAM. |
| `common/` | Constantes partagées (canaux EMA 12→9, fréquences 200/50/25 Hz) et résolution des chemins (CLI / variables d'environnement). |
| `tests/` | Petits fichiers USC-TIMIT de démonstration (F1/F5, EMA/IRM, `.mat`/`.trans`/wav/avi) + figures d'alignement + tests lecteurs. |
| `models/` | Checkpoints SPARC (à télécharger, voir `models/README.md`). |
| `demos/` | Démonstrations pas-à-pas (a → e), voir `demos/README.md`. |

## Prérequis

- **Python ≥ 3.9** (testé 3.9 / 3.14), **PyTorch ≥ 2.6** (chargement de WavLM).
- **ffmpeg** dans le `PATH` (étapes vidéo), ou variable `FFMPEG_PATH`.
- Paquets : `pip install -r requirements.txt`
  (sparc, tslearn, dtw-python, dtaidistance, librosa, soundfile, opencv,
  scipy, matplotlib, scikit-learn, pandas, moviepy, sympy, ...).
- Modèles : voir `models/README.md` (checkpoint 66 Mo + modèle linéaire).
- **Base USC-TIMIT** (8,3 Go) : *non distribuée* — à obtenir auprès des
  auteurs du corpus (cf. crédits). Décompressée, elle doit exposer
  `EMA/Data/F1/{wav,mat,trans}` et `MRI/Data/F1/{wav,wav2,trans,avi_25Hz,avi_withaudio}`.

## Configuration des chemins

Trois mécanismes, par ordre de priorité (argument CLI > variable
d'environnement > défaut) :

| Ressource | CLI | Variable d'env | Défaut |
|---|---|---|---|
| Base USC-TIMIT | `--usc-timit-root` | `USCTIMIT_ROOT` | `<dépôt>/USC-TIMIT/OneDrive_1_16-06-2025` |
| Sorties | `--outputs-dir` | `OUTPUTS_DIR` | `<dépôt>/outputs` |
| ffmpeg | `--ffmpeg` | `FFMPEG_PATH` | `ffmpeg` du `PATH` |

Constantes partagées (canaux EMA, fréquences) : `common/usc.py`
(`USC_EMA_SENSORS`, `SPARC_EMA_CHANNELS_12`, `EMA_CHANNELS_9`,
`FS_EMA_USC=200`, `FS_EMA_SPARC=50`, `FS_VIDEO_MRI=25`, `ema12_to_9()`).

## Démarrage rapide

```bash
pip install -r requirements.txt
# modèles (une fois) :
huggingface-cli download cheoljun95/Speech-Articulatory-Coding \
    model_english_1500k.ckpt wavlm_large-9_cut-10_mngu_linear.pkl --local-dir models

cd demos
python demo_a_sparc_inversion.py      # (a) SPARC + inversion sur usctimit_ema_f1_001_005.wav
python demo_b_dtw_ctw.py              # (b) DTW/CTW EMA estimés vs .mat de référence
python demo_c_video_realign.py        # (c) réalignement/warping d'une vidéo IRM
# (d) vues 3D interactives : suivre demos/demo_d_view3d.md (nécessite données amont ou base)
python demo_e_ema2polar.py            # (e) ema2polar sur le .mat F1 (ellipses + GIF)
```

Chaque démo fonctionne avec les seuls fichiers de `tests/` (pas besoin de la
base complète) ; les pipelines complets (`realign/batch_*.py`) traitent la
base entière via `--usc-timit-root`.

## Exemple : pipeline complet

```bash
# réalignement CTW de toutes les phrases F1 (EMA estimés → .npy réalignés)
python realign/batch_ctw2ema.py --speaker F1 --usc-timit-root /chemin/vers/OneDrive_1_16-06-2025

# réalignement des vidéos IRM correspondantes (avi_25Hz)
python realign/batch_ctw2video.py --speaker F1 --usc-timit-root /chemin/...

# qualité des EMA réalignés (corrélations par capteur)
python realign/batch_estimEMA.py --speaker F1
```

## Exemple : vidéo composite EMA/IRM (CTW, ralenti, avec bande son)

Production d'un MP4 d'une phrase : réalignement de la vidéo IRM (25 Hz)
sur la timeline EMA via SPARC + CTW, ralenti 4×, panneau gauche
EMA + PCA + projection sur ellipse, panneau droite EMA projetée sur l'IRM,
bande son = audio EMA ralenti :

```bash
python realign/video_ema_irm.py                      # phrase de tests/ (F1 001_005)
python realign/video_ema_irm.py --speaker F1 --fname 006_010 \
    --usc-timit-root /chemin/OneDrive_1_16-06-2025 --slowdown 4
```

Ou avec le lanceur Windows (nom de séquence en argument, ou à éditer en tête
de fichier) :

```bat
make_video_ema_irm.bat 006_010 F1
```

Le positionnement des pastilles EMA sur l'IRM (panneau droite) reprend la
recette historique de `plot2irm.py` — IRM en miroir horizontal (tête à
droite), langue `scale (3.5, -2.70) / offset (1220, 103)`, lèvres-mâchoire
`scale (2.5, -2.5) / offset (1200, 100)` — calibrée pour les composites
1400×600 (figure 800×600 + IRM 600×600), avec recalage automatique de la
translation de tête (corrélation de phase des frames moyennes).

Option `--contours` : superpose en plus les **contours à champs récepteurs**
(langue de la pointe au dos, lèvres, mâchoire ; gabarits + champs gaussiens
par pastille + Kalman, similitude rigide à l'échelle physique 2,9 mm/px) —
cf. `realign/ema_fields.py` et `AUDIT_PROJECTION_EMA_IRM.md`. Les sorties
sont suffixées `_contours` pour conserver les vidéos sans contours.

## Licences et crédits

- **SPARC** : MIT © Berkeley Speech Group (Cheol Jun Cho) —
  <https://github.com/Berkeley-Speech-Group/Speech-Articulatory-Coding>,
  article « Coding Speech through Vocal Tract Kinematics »
  ([arXiv:2406.12998](https://arxiv.org/abs/2406.12998)). Le package est
  vendorisé tel quel dans `sparc/`.
- **USC-TIMIT** : corpus de Dani Byrd & Shrikanth Narayanan (USC). Citer
  *Byrd & Narayanan (2014)* — « USC-TIMIT : an MRI-based articulatory speech
  corpus », ICASSP. La base **n'est pas distribuée** avec ce dépôt et doit
  être obtenue auprès de ses auteurs ; ce code ne fournit que des lecteurs
  et des traitements.
- Scripts originaux (realign/, view3d/, ema2polar/, synth/, common/) : MIT,
  voir `LICENSE`.

## Historique / migration

Ce dépôt consolide deux zones de développement historiques. Les renommages
(fins d'itération supprimées : `apply_dtw_video7.py` → `apply_dtw_video.py`,
...) et les chemins à reconfigurer sont documentés dans `MIGRATION.md`.
