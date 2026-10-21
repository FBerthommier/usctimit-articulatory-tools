# Démo (d) — Vues 3D animées EMA / IRM

Les scripts de `view3d/` sont **interactifs** (curseurs matplotlib, lecture
vidéo synchronisée) : ils se lancent depuis un terminal graphique, pas en
headless. Ils nécessitent des données produites par les étapes amont
(réalignement `realign/`, overlays vidéo) ou la base USC-TIMIT.

## Vue EMA + IRM + modèle 3D (principal)

```bash
# avec la base USC-TIMIT (pointée par $USCTIMIT_ROOT ou --usc-timit-root) et
# les sorties de realign/ dans outputs/ :
python view3d/View3DMRIema.py --speaker F1 --fname 106_110
#fname = suffixe de phrase, ex. 106_110 (usctimit_ema_f1_106_110.mat)
```

La fenêtre affiche la trajectoire EMA (.mat 200 Hz), la vidéo IRM overlay
(`outputs/video/F1ctw/EMA2IRMdtwSuperpose/…_overlay.mp4`) et le modèle VLAM
(`synth/Maeda/vlm_output.avi`, produit par `synth/Maeda/VLAMvidmaker.py`).

## Vue simplifiée + corrélations

```bash
python view3d/View3DEMAsimplified.py --speaker F1 --fname 006_010
```

## Analyses (non interactives)

```bash
python view3d/EffectiveDim.py      --speaker F1   # dimensionnalité effective
python view3d/CausalDim.py                         # dimensionnalité causale
python view3d/DetectHoarseShoes.py --speaker F1   # oscillations parasites
python view3d/Ref3Dchoice.py                       # choix des triplets de référence
```

## Sans la base : contrôles rapides

`EffectiveDim.py` et `DetectHoarseShoes.py` acceptent `--mat` pour analyser
un unique fichier, par exemple le .mat de test du dépôt :

```bash
python view3d/EffectiveDim.py --mat ../tests/usctimit_ema_f1_001_005.mat
python view3d/DetectHoarseShoes.py --mat ../tests/usctimit_ema_f1_001_005.mat
```
