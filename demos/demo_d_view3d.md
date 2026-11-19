# Démo (d) — Vues 3D animées EMA / IRM

Les scripts de vues interactives sont désormais dans `experimental/`
(**confinés** : non maintenus, hors CI — voir `TECHNIQUES.md`) : ils se
lancent depuis un terminal graphique, pas en headless. Ils nécessitent des
données produites par les étapes amont (réalignement `realign/`, overlays
vidéo) ou la base USC-TIMIT.

## Vue EMA + IRM + modèle 3D (principal)

```bash
# avec la base USC-TIMIT (pointée par $USCTIMIT_ROOT ou --usc-timit-root) et
# les sorties de realign/ dans outputs/ :
python experimental/View3DMRIema.py --speaker F1 --fname 106_110
#fname = suffixe de phrase, ex. 106_110 (usctimit_ema_f1_106_110.mat)
```

La fenêtre affiche la trajectoire EMA (.mat 200 Hz), la vidéo IRM overlay
(`outputs/video/F1ctw/EMA2IRMdtwSuperpose/…_overlay.mp4`) et le modèle VLAM
(`synth/Maeda/vlm_output.avi`, produit par `synth/Maeda/VLAMvidmaker.py`).

## Vue simplifiée + corrélations

```bash
python experimental/View3DEMAsimplified.py --speaker F1 --fname 006_010
```

## Analyses (non interactives)

```bash
python usc_tools/analysis/EffectiveDim.py      --speaker F1   # dimensionnalité effective
python usc_tools/analysis/DetectHoarseShoes.py --speaker F1   # oscillations parasites
# (CausalDim.py et Ref3Dchoice.py : confinés dans experimental/)
```

## Sans la base : contrôles rapides

`EffectiveDim.py` et `DetectHoarseShoes.py` acceptent `--mat` pour analyser
un unique fichier, par exemple le .mat de test du dépôt :

```bash
python usc_tools/analysis/EffectiveDim.py --mat ../tests/usctimit_ema_f1_001_005.mat
python usc_tools/analysis/DetectHoarseShoes.py --mat ../tests/usctimit_ema_f1_001_005.mat
```
