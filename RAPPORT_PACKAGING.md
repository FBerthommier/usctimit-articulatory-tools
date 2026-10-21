# Rapport de packaging — usctimit-articulatory-tools

Date : 2026-10-21. Sources : `P:\Pythoncode\SPARC\Speech-Articulatory-Coding-main\`
(« SPARC » ci-dessous) et `P:\Pythoncode\Ema2polar\` + `P:\Pythoncode\Ema2polar\USC-TIMIT\`
(« Ema2polar »). Copie réalisée par `P:\Pythoncode\SPARC\build_repo.py` (98 fichiers),
puis nettoyage des chemins et ajout de `common/`, `demos/`, docs, tests, CI.

## 1. Fichiers retenus (49 scripts + assets)

### sparc/ — upstream intact (MIT, Berkeley Speech Group)
sparc/{block,generator,inversion,sparc,speech,spk_encoder,src_extractor,__init__}.py,
scripts/{encode_audio.py, extract_librittsr.sh}, configs/*.yaml, models/*.yaml,
notebooks/demo.ipynb, setup.py, requirements-minimal.txt, README.md,
images/articulatory_coding.png, sample_audio/*.wav.
**Écartés dans la zone** : `inversion_sau.py`, `sparc_sau.py`, `spk_encoder_sau.py`,
`src_extractor-sau.py` (backups locaux de l'amont).

### realign/ (15)
`batch_ctw2ema`, `batch_dtw2ema`, `batch_estimEMA`, `apply_dtw_video` (ex-7),
`batch_ctw2video` (ex-4), `run_inversion_dtw` (ex-11), `batch_2mask` (ex-2),
`plot2irm` (ex-5), `comparema` (ex-8b), `batch_dynacorr` (ex-3), `animelaudio` (ex-8) ;
ref/ : `CTWimprove`, `remixref`, `verifdur` (ex-3), `extractavi2wav` (ex-2).
Assets : `mask_680x680.png`, `param6.json`, `pca_objects_f1.json`.

### view3d/ (6)
`View3DEMAsimplified` (ex-6), `View3DMRIema` (ex-4), `EffectiveDim` (ex-2),
`CausalDim` (ex-4), `DetectHoarseShoes` (ex-7), `Ref3Dchoice`.

### ema2polar/ (20 + 2 JSON)
`ema2polar` (ex-3g), `drawellipse` (ex-6), `projectR2C` (ex-2), `readema` (ex-8),
`readmat` (ex-4), `readtrans` (ex-3), `plotmat` (ex-12), `plotphase` (ex-6),
`compact` (ex-4), `cumlangue` (ex-2), `icalangue` (ex-3), `associerIRM` (ex-6),
`warp_video_to_audio`, `wrapvideo` (ex-9), `slowirm` (ex-3), `sidebyside` (ex-4),
`convert2mp4`, `vocema`, `extractframes` (ex-2), `BSpca`.
Assets : `ellipse_clicks.json`, `ellipse_clicks_tng2.json`.
NB : `readema.py` et `vocema.py` lisent le corpus **MOCHA** (hors périmètre,
non inclus) ; conservés comme utilitaires avec `--mocha-dir`.

### synth/ (5)
`synthSYL` (racine SPARC), Maeda/`synthSYLVcourtes` (ex-3, version finale
04/2026 des synthSYL*), Maeda/`VLAMvidmaker` (ex-2), Maeda/`VLAMmetrics` (ex-5),
Maeda/`superpose` (ex-2).

### tests/ (~9,4 Mo commités)
wavs F1/F5 EMA+IRM (`usctimit_{ema,mri}_{f1,f5}_001_005.wav`, `f1_036_040`),
`usctimit_ema_f1_001_005.{mat,trans}` (+ `usctimit_ema_f5_001_005.mat`),
`usctimit_mri_f1_001_005.avi` (100 Ko) et `usctimit_mri_f1_001_005_withaudio.avi`
(6,9 Mo — entrée de la démo c), figures existantes (ema-mri-alignement*.png,
emasynt*.png, usctimit_mri_f1_046_050_compare_ctw.png), `sample1/2.wav`,
`001.wav`, `001-synth.wav`, `test_readers.py`.

### Ajouts nouveaux
`common/usc.py` (constantes EMA 12→9 : TTx,TTy,TDx,TDy,TBx,TBy,JAW,LP,LA avec
JAW=‖LIx,LIy‖, LP=(ULx+LLx)/2, LA=‖UL−LL‖ ; FS_EMA_USC=100.08 Hz,
FS_EMA_SPARC=50 Hz, FS_VIDEO_MRI=25 Hz ; résolution USCTIMIT_ROOT/FFMPEG_PATH/
OUTPUTS_DIR), `demos/` (a–e), `README.md`, `requirements.txt`, `.gitignore`,
`models/README.md`, `LICENSE`, `MIGRATION.md`, CI GitHub Actions (compileall +
pytest lecteurs + ruff E9,F).

## 2. Fichiers écartés (avec raison)

| Catégorie | Exemples | Raison |
|---|---|---|
| Bloc jPCA complet | `JpcaBasic*.py` (5), `jPCAfeed*.py` (3), `jPCATestboucle*.py` (9), `ijPCABasic*.py` (5), `jpca_results_corriges.npz`, figures `jpca_*.png`, `Comp-jPCA*.png`, `jPCAtrajectories*.png` | directive explicite du cahier des charges |
| Versions intermédiaires numérotées (~150 fichiers) | `comparema` 1–8a, `View3DEMA` 2–6b, `View3DEMAsimplified` 1–5, `View3DMRIema` 1–3b, `run_inversion_dtw` 1–10 + dummy/sau, `plotmat` 1–11, `wrapvideo` 1–8, `associerIRM` 1–5, `drawellipse` 1–5, `readema` 1–7, `readmat` 1–3, `readtrans` 1–2, `compact` 1–3, `plotphase` 1–5, `cumlangue` 1, `icalangue` 1–2, `slowirm` 1–2, `sidebyside` 1–3, `batch_ctw2video` 1–3, `apply_dtw_video` 1–6, `plot2irm` 1–4, `batch_dynacorr` 1–2 + `dynacorr*`, `batch_2mask` 1, `animelaudio` 1–7, `verifdur` 1–2, `extractavi2wav` 1, `ema2polar` 1–4 + 3–3f, `synthSYLVcourtes` 1–2, `VLAMmetrics` 1–4, `VLAMvidmaker` 1, `Maeda/VLAMaudmaker`, `VLAMgifmaker2`, `synthSYLVcourtes*` obsolètes, `batch_ctwinv2ROI*` (7), `batch_compare2ctwROI*`, `analyzeParam*`, `batch2param*`, `make6P*`, `Checkcorr*`, `analyseCorr*`, `visu*`, `isomix`, `riemann`, `LspEMA`, `MfccEMA`, `testcorr7`, `testson`, `click*`, `addAtoV`, `convert_video_dtw`, `batch_dtw2video`, `batch_plot2irm`, `batchrealign`, `associerIRMbatch`, `anim6ellipse`, `animellipse`, `addAudio2ellipse`, `createjson`, `testphase`, `testellipse3pt` | seule la version finale de chaque famille est retenue |
| Prototypes jacables / jetables | `gauss2polar.py`, `trialsvd.py`, `essaiclick.py`, `drawmatlab.py`, `vocemaclick.py`, `run_inversion_dummy.py`, `run_inversion_sau.py`, `dummy_linear_model.pkl`, dossier `rgr_obs)` (parenthèse parasite), `warp_video_to_audio..py` (double extension) | jetables ou accidents d'éditeur |
| Binaires lourds régénérables | `Speech-Articulatory-Coding-main.zip`, `vs_BuildTools.zip`, `__pycache__`, `.pytest_cache`, `*.egg-info`, vidéos de sortie (`video_comparative_final_stereo.avi` 980 Mo, `SVD_Deff\Test_OhmanK3\` ~88 Mo, `essai*.mp4`, `output*.avi/mp4`, `audio_video*.mp4`, `12secondes.avi`, `Ohman.avi`, `vlm_output*`, overlays), `.npy` intermédiaires racine (ema_segments*, corr*, Ohman*, usctimit_*_ctw_aligned...), `files/librittsr/train.txt` (43 Mo), `Kasper\` (~200 Mo), checkpoints `.pth`/`scaler_*.pkl` de la racine Pythoncode | régénérables ou privés ; commandes de régénération documentées (demos/README.md) |
| Modèles versionnés | `model_english_1500k.ckpt` (66 Mo), `wavlm_large-9_cut-10_mngu_linear.pkl` | téléchargeables (models/README.md, HF `cheoljun95/Speech-Articulatory-Coding`) ; gitignore `models/*.ckpt|*.pkl` |
| Corpus / projets hors périmètre | `Ema2polar\MOCHA\` (+ `mocha-timit.txt`), `Ema2polar\PB\`, zip `D:\USC-TIMIT\OneDrive_1_16-06-2025.zip` (14,2 Go), base décompressée (8,3 Go) | directive explicite ; la base reste locale, pointée par `$USCTIMIT_ROOT` |
| Divers | `F1cut\` (9,3 Mo, coupes dérivées des wav de la base), `alvocbase/` (introuvable), `F01_B01_S01_R01_F.mov` (corrompu : « moov atom not found »), figures de travail non pipeline (BSextract*.png, Triangle*, phase-distrib*, XY-separation*, jpca_*, etc.), GIF/vidéos USC-TIMIT\ | régénérables, inexistants ou invalides |

## 3. Tests réalisés (2026-10-21, Python 3.14.7, Windows)

| Test | Résultat |
|---|---|
| `python -m compileall` sur les 58 .py du dépôt | ✅ 0 erreur |
| `pytest tests/test_readers.py` | ✅ 4/4 (constantes, ema12_to_9, lecture .mat 100.08 Hz, .trans) |
| Démo a — SPARC + inversion | ✅ (919×12 @ 50 Hz sur 18,4 s ; figure + .npy) |
| Démo b — DTW/CTW + réalignement .mat | ✅ (DTW r̄=0.663 ; CTW 1141 pts ; .mat 1831→1898 trames ; corrélations par capteur \|r\|=0.44–0.79) |
| Démo c — warping vidéo IRM (wrapvideo) | ✅ (DTW MFCC 1643×1586 ; 442→427 trames ; .avi final audio EMA) |
| Démo e — ema2polar + GIF | ✅ (GIF 14 Mo à --stride 10 ; 104 Mo en pleine résolution — option ajoutée) |
| `view3d/EffectiveDim.py --mat tests/...` | ✅ headless (1831×12 ; classement des 5 méthodes) |
| `view3d/DetectHoarseShoes.py --mat tests/...` | ✅ headless (rapport exhaustif 13 tests — verdict sévère par conception) |
| `realign/batch_dtw2ema.py --limit 1` (base réelle via `$USCTIMIT_ROOT`) | ✅ (92 paires détectées ; sortie `outputs/video/F1/EMA/usctimit_ema_f1_001_005.npy`) |
| `realign/batch_ctw2ema.py --limit 1` (idem) | ✅ (voie CTW tslearn) |
| view3d interactifs (View3DMRIema, View3DEMAsimplified), synth/ (synthSYL interactif, VLAMvidmaker), realign batch vidéo (batch_ctw2video, batch_2mask, plot2irm, comparema, batch_estimEMA, batch_dynacorr, animelaudio), ref/ | non exécutés ici : interactifs (GUI/sond) ou nécessitent des sorties des étapes amont sur la base complète ; compilation + chemins vérifiés |

## 4. Analyse de viabilité

- **Fonctionnel de bout en bout** : extraction SPARC → inversion → DTW/CTW →
  réalignement .mat/vidéo → conversion polaire/GIF, en mode autonome (tests/)
  comme en mode base complète (`--usc-timit-root`).
- **Corrélations réf vs SPARC** : \|r\| = 0,44–0,79 par axe selon le capteur
  (démo b). Les x sont systématiquement *négatifs* : inversion d'axe x entre
  le repère SPARC (style MNGU) et le repère USC-TIMIT (IRM) — normalisée,
  la correspondance est bonne (JAW \|r\|≈0,79).
- **Compatibilités API corrigées au passage** : dtw-python (objet au lieu du
  tuple — `batch_dtw2ema`, `batch_ctw2ema`), numpy 2 (`np.ptp`), moviepy<2
  (`moviepy.editor`), probe ffmpeg invalide de `warp_video_to_audio.py`
  (`ffmpeg -i` sans sortie, exit 1) — la démo c utilise le warper éprouvé
  `wrapvideo.py` (OpenCV).
- **Points de vigilance** :
  - le pickle d'inversion vient de scikit-learn 1.1.2 (avertissement
    InconsistentVersionWarning en 1.9) : fonctionnement constaté OK, mais
    épingler `scikit-learn` ou régénérer le pickle serait plus sûr ;
  - `moviepy==1.0.3` tire `decorator<5` en conflit avec librosa récent
    (constaté sans impact fonctionnel ici) ;
  - `batch_estimEMA.py`/`comparema.py`/etc. traitent la base entière (pas de
    `--limit` hérité) — prévoir du temps ou surcharger les dossiers en entrée ;
  - WavLM (~1,2 Go) est téléchargé au premier appel SPARC depuis le Hub HF ;
  - `DetectHoarseShoes.py` rend un verdict « INVALIDES » même sur données
    réelles : la batterie de 13 tests est volontairement sévère (veto) ;
    c'est un outil de diagnostic, pas un goulot du pipeline.

## 5. Commandes de régénération des gros fichiers écartés

- `.npy` alignés (`usctimit_*_ctw_aligned.npy`, `outputs/video/.../EMA/*.npy`) :
  `python realign/batch_ctw2ema.py --speaker F1 --limit N` (ou `batch_dtw2ema.py`).
- Vidéos réalignées : `python realign/batch_ctw2video.py --speaker F1 ...` puis
  `realign/batch_2mask.py`, `realign/apply_dtw_video.py`.
- Vidéos warpées : `python ema2polar/wrapvideo.py --input-video ... --ref-audio ...`.
- Vidéos modèle VLAM : `python synth/Maeda/VLAMvidmaker.py params.npy`.
- Figures jPCA : non migrées (périmètre exclu).
