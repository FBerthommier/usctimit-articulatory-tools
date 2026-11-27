# Prompt de campagne — USC-TIMIT v0.2.1 : campagne de tests d'épreuve (pre-release) des outils avant mise en ligne

> Prompt prêt à coller dans une nouvelle session. Contexte arrêté au 2026-11-20,
> après l'édition PDF des manuels (`57fc45b`/`0e047d8`), push jamais exécuté.

## Contexte (état au démarrage)

Dépôt `D:\Pythoncode\usctimit-articulatory-tools` (git `main`, tag `v0.2.0`, commits
`f391231` (i18n + CI english-check) → `29f082f` (manuels docs/) → `e63bab2` (menus GUI +
corr_viewer) → `03aee3c` (console REPL) → `57fc45b`/`0e047d8` (éditions LaTeX/PDF des
manuels), **remote absent — push jamais exécuté**). La mise en ligne (création du remote
GitHub + push de `main` et du tag) est le but final de cette campagne : **elle n'est
exécutée qu'à la toute fin, après validation explicite du rapport de tests**.

État des tests : **34 tests pytest verts** (30 fast ≈ 2 min 40 sans torch, 4 slow ≈ 3 min
20 avec torch CPU), ruff E9,F propre, `tools/check_english.py` à 0 hits, 24,3 Mo trackés.
Corpus USC-TIMIT : **`$USCTIMIT_ROOT` = `P:\Pythoncode\Ema2polar\USC-TIMIT\OneDrive_1_16-06-2025`**
(92 fichiers-sentences de 5 phrases par locuteur F1 ; F5 existe aussi). Modèles SPARC
déjà téléchargés dans `models/` ; WavLM déjà en cache HF. ffmpeg :
`set "FFMPEG_PATH=P:\ffmpeg\ffmpeg.exe"` ; toujours `set "MPLBACKEND=Agg"` pour tout
batch (sinon Qt bloque) ; `set "VAR=valeur"` **toujours quoted** (espace final sinon).

Le périmètre des outils à éprouver (tout validé en v0.1/v0.2 mais **jamais confronté au
corpus complet d'un seul tenant**) :

- `usc_tools/io/` — readmat, readtrans, extractavi2wav (wav2/) ;
- `usc_tools/inversion/api.py` — `sparc_inversion` + cache .npy ;
- `usc_tools/align/` — batch_dtw2ema, batch_ctw2ema, batch_ctw2video, batch_estimEMA,
  `ctw.py`, `corr_viewer.py` (v0.2, modes menu + `--no-show`) ;
- `usc_tools/render/` — video_ema_irm.py (+ `--diagnostic`), recipe.py ;
- `usc_tools/polar/` — ema2polar, cumlangue ;
- `usc_tools/analysis/` — EffectiveDim, DetectHoarseShoes (modes menu v0.2) ;
- `usc_tools/warp/` — wrapvideo, slowirm, sidebyside, extractframes ;
- `usc_tools/gui.py` (hook `USC_TOOLS_GUI_SCRIPT`) et `usc_tools/console/` (REPL) ;
- CI `.github/workflows/ci.yml` (fast-tests + english-check bloquants, slow-tests manuel).

Rappels techniques établis (**ne pas redécouvrir**) :

- corrélations EMA réf vs IRM warpée : **0,77 moyenne / 0,85 max** (CTW) ; offset fin
  **+34 trames** sur F1 `001_005` (moyenne 46 trames de déviation) ; DTW démo b :
  0,663 best-channel, 1141 points CTW, application 1831→1898 trames ;
- fréquences : .mat ≈100,08 Hz, SPARC 50 Hz, vidéo `avi_25Hz` 25 Hz —
  **`avi_withaudio` (23,18 Hz) jamais en entrée de rendu** ;
- recette pastilles : langue scale (3,5, −2,70)/offset (1220,103), lèvres-mâchoire
  (2,5, −2,5)/(1200,100), composite 1400×600, recalage tête 0,93–0,99 de confiance ;
- `langue_matrix.npy` : (7, 5) sur 1 fichier, (7, ~2300) sur corpus F5 complet ;
- GIF ema2polar : stride 40 < 5 Mo (budget test) ; cumlangue par défaut speaker F5 ;
- **batchs = scripts linéaires torch-au-module** (pas d'API par sentence hors console) ;
  la console porte leurs maths (parité gardée par `tests/test_console.py`) ;
- sous-processus SPARC lancé depuis pytest quand le parent a torch → segfault
  0xC0000005 : les tests slow sèment les caches depuis `tests/fixtures/` (garder ce
  motif, ne pas « simplifier ») ;
- moviepy 1.0.3 + decorator 5.x casse `write_videofile` → mux ffmpeg direct partout ;
- hook GUI de test : `USC_TOOLS_GUI_SCRIPT='["chemin1","chemin2"]'` (JSON, `/` ou
  `os.pathsep`), mode scripté « collant » (liste épuisée = annulation) ;
- `python -c` multi-lignes casse sous cmd → écrire des fichiers script ;
- exclusions permanentes : **ne jamais modifier `sparc/`** ; **ne jamais committer**
  la base USC-TIMIT, `models/*.ckpt|*.pkl`, `outputs/` ; tout livrable en anglais US.

## Mission générale

Éprouver **exhaustivement** la chaîne complète sur le corpus réel monté (F1 intégral,
F5 en sondage), **en conditions de mise en ligne** : robustesse aux données réelles
(complet 92 fichiers, pas `--limit`), gestion d'erreurs, reproductibilité des chiffres
de référence, performance mesurée, hygiène de dépôt — et produire le **rapport de
qualification** qui autorisera (ou non) le push. Un commit par opération ; tout échec
est un **finding documenté**, pas un contournement silencieux.

## Opération T1 — Test de charge corpus complet F1 (cœur de la campagne)

Lancer les pipelines batch sur les **92 paires de F1, sans `--limit`**, dans l'ordre des
dépendances, avec journalisation des durées par étape et par fichier :

1. `extractavi2wav` (remplissage `wav2/`) → 2. `batch_ctw2ema` (92 inversions ×2 +
   CTW + .mat alignés) → 3. `batch_ctw2video` (92 re-timings vidéo + mux MP4) →
   4. `batch_estimEMA` (92 rapports qualité) → 5. `batch_dtw2ema` (chaîne DTW
   complète, comparative).
2. Vérifications systématiques post-run (script `tools/qualify_corpus.py` à écrire,
   commité) : présence et intégrité de chaque sortie attendue (92 `.npy` alignés par
   arbre, 92 AVI+MP4, 92 ESTIM), tailles non nulles, nombres de trames dans des
   bornes, **aucun NaN dominant** dans les alignés, taux de réussite = 100 % ou liste
   exhaustive des échecs avec cause ;
3. Recoupement qualité : distribution des corrélations |r| par capteur sur les 92
   fichiers (moyenne attendue ≈ 0,77 ; flaguer tout fichier < 0,5), distribution de
   l'offset absorbé en fin de sentence (concentration attendue autour de +30 ±20
   trames ; flaguer les extrêmes) ;
4. Performance : tableau des durées (total et par fichier, chaque étape) ; mémo
   disque `outputs/` ; comparaison avec les durées v0.1 mesurées sur 1 fichier.

Preuves : `outputs/qualification/T1_report.md` (généré, non commité) + chiffres clés
dans le rapport de campagne. Commit : `test: full-corpus F1 qualification harness (tools/qualify_corpus.py) + report`.

## Opération T2 — Sondage F5 + robustesse aux cas limites

1. `batch_ctw2ema --speaker F5 --limit 3` + `batch_ctw2video --speaker F5 --limit 3` +
   `batch_estimEMA --speaker F5` + `cumlangue --speaker F5` (matrix (7, ~2300)
   attendue) : le corpus F5 doit passer **sans modification de code** (sinon finding
   bloquant pour la mise en ligne) ;
2. Cas limites dirigés (chaque cas = résultat attendu documenté, jamais un crash
   Python brut) : stem absent console (`invert 999_999`), corpus non monté (`load` avec
   mauvais `--root`), `.mat` tronqué/copie corrompue dans un mini-corpus temporaire,
   wav vide de 0 s, AVI 23,18 Hz proposé au rendu, `--limit 200` (> nb de paires),
   méthode inconnue console, `--apply video`, cache .npy corrompu (truncation) :
   message propre + exit code ≠ 0 + session console vivante ;
3. Déterminisme : ré-exécution de `batch_ctw2ema --limit 1` et de la session console
   `invert→align→diag` : **chiffres identiques bit-à-bit** aux runs précédents (hash des
   .npy) ;
4. Windows specifically : chemins avec espaces dans `--usc-timit-root` (copie
   temporaire avec espace), exécution depuis un CWD extérieur au dépôt.

Commit : `test: F5 sampling + edge-case battery (corrupt/empty/oversized inputs, console errors)`.

## Opération T3 — Épreuve des interfaces interactives v0.2

1. **GUI scriptée de bout en bout** (hook `USC_TOOLS_GUI_SCRIPT`) : demo_b en mode
   menu sur une paire réelle du corpus (3 pickers + dossier de sortie),
   `batch_estimEMA` en mode menu sur 1 paire F5, EffectiveDim et
   DetectHoarseShoes en mode menu sur un .mat réel de F5, `video_ema_irm --diagnostic`
   en mode menu sur les caches de F5 — tous avec affichages EN vérifiés et chiffres
   identiques au mode CLI ;
2. **corr_viewer** : headless `--no-show --export-prefix` sur 3 paires réelles
   (réf .mat vs estimé .npy, avec et sans `--aligned`) : PNG + CSV produits, |r|
   cohérents avec batch_estimEMA ; test interactif réel (TkAgg, fenêtre + sliders)
   fait **manuellement une fois** et consigné dans le rapport (pas automatisable) ;
3. **Console REPL en réel** : session complète `load F1 → sentences → invert 046_050 →
   align 046_050 --method dtw → align 046_050 --method ctw → diag 046_050 → export →
   cache list` sur une sentence **jamais traitée** ; comparaison DTW vs CTW sur la
   même sentence (rapport de la feuille de route CONSOLE_DESIGN §7 — prototype du
   comparatif) ; vérification que les sorties console sont consommables par
   `batch_estimEMA` (chemins identiques) ;
4. Smoke test tkinter documenté (`python -c "import tkinter"` + `gui.available()`),
   lancé manuellement, consigné.

Commit : `test: interactive-surface qualification (scripted GUI menus, corr_viewer exports, console DTW-vs-CTW)`.

## Opération T4 — Rendu composite et vidéo sur corpus réel

1. `make_video_ema_irm.bat` (rendu par défaut ×4 @ 25 fps) sur 3 sentences F1
   représentatives (une début `001_005`, une milieu `146_150`, une fin `346_350` —
   cette dernière a un offset inter-session ≈ +1,64 s : cas intéressant) : MP4 de
   qualité (ffprobe : h264, AAC 44100 stéréo, 1400×600, durée audio ±0,5 s, crête
   > −10 dBFS), pastilles alignées visuellement (contrôle échantillon : extraire 5
   frames par vidéo, vérifier position des pastilles sur la langue) ;
2. Chaîne warp complète : `wrapvideo` puis `slowirm` puis `sidebyside` enchaînés sur
   1 sentence réelle (les 3 utilitaires se passent les sorties) ;
3. `ema2polar --stride 40` sur 3 sentences F1/F5 ; GIF < 5 Mo, labels phonèmes
   corrects ; `extractframes` sur 1 sentence.

Commit : `test: composite/warp rendering qualification on real-corpus sentences (3 + chain)`.

## Opération T5 — Hygiène de mise en ligne (pre-publication audit)

1. **Secrets et données** : vérifier qu'aucun chemin personnel
   (`P:\Pythoncode\...`, `C:\Users\berthomf\...`) n'est câblé dans le code commité ni
   dans les docs (greppes ; les `.bat` et README doivent documenter les variables
   d'env, pas des chemins fixes — le `set` de repli du `.bat` est acceptable s'il est
   marqué « to adapt ») ; aucun fichier du corpus, aucun `.ckpt/.pkl`, aucun `outputs/`
   dans l'index (`git ls-files` + greppes) ; taille du dépôt < 40 Mo ;
2. **CI** : exécuter localement l'équivalent exact du job `fast-tests` (compileall,
   english-check, `pytest -m "not slow"`, ruff) dans un clone propre
   (`git worktree` ou clone temporaire) pour prouver que le checkout nu est
   auto-suffisant ; relancer la suite slow complète ;
3. **Docs** : cohérence finale PROGRAMS.md ↔ README ↔ manuels ↔ code (chaque script
   documenté existe et ses options citées existent — script de vérification
   `tools/check_docs.py` à écrire : parse `--help` de chaque script et croise avec
   PROGRAMS.md/TECHNICAL_MANUAL.md) ; PDFs régénérés si les MD ont changé ;
4. **Licence/citation** : LICENSE MIT couvre les scripts originaux, crédits SPARC
   (MIT Berkeley) et USC-TIMIT (corpus non distribué) présents dans README + CITATION.cff
   à jour pour v0.2.1 ; `experimental/` clairement étiqueté non maintenu ;
5. Rapport final `QUALIFICATION.md` (commité) : tableau récapitulatif T1–T4 (taux de
   réussite, chiffres clés, durées), liste des findings avec sévérité (bloquant /
   mineur / accepté), GO ou NO-GO pour la mise en ligne.

Commit : `test: pre-publication audit (clean-checkout proof, docs consistency, QUALIFICATION.md report)`.

## Opération T6 — Mise en ligne (unique, finale, après GO)

Si et seulement si QUALIFICATION.md conclut **GO** (0 finding bloquant) :

1. Demander la validation de l'utilisateur (comme en v0.1.0 et v0.2.0) ;
2. Créer le remote GitHub (`FBerthommier/usctimit-articulatory-tools`, l'URL du badge
   CI du README fixe déjà le slug), pousser `main` + tags `v0.1.0` `v0.2.0` + nouveau
   tag `v0.2.1` ;
3. Vérifier le 1er run de la CI sur GitHub : `fast-tests` + `english-check` verts
   (slow-tests laissé manuel) ; corriger si rouge et re-pousser ;
4. Vérifier le rendu GitHub des docs (README, liens docs/, badges).

Commit/tag : `release: v0.2.1 — qualification campaign passed` + tag `v0.2.1`.
**Si NO-GO** : s'arrêter, restituer les findings bloquants, ne rien pousser.

## Ordre d'exécution et critères d'acceptation

T1 → T2 → T3 → T4 → T5 → T6, un commit par opération (T6 inclus si GO). Critères
globaux :

- **T1** : 92/92 paires F1 traitées par chaque pipeline ; `tools/qualify_corpus.py`
  commité et 100 % vert (ou échecs tous expliqués) ; corrélations cohérentes avec les
  références (moyenne ≈ 0,77) ; tableau de performance produit ;
- **T2** : F5 passe sans modification de code ; chaque cas limite produit un message
  propre (aucun traceback brut exposé à l'utilisateur) ; déterminisme bit-à-bit prouvé
  (hashs) ;
- **T3** : toutes les surfaces v0.2 éprouvées en réel ; smoke tkinter consigné ;
  comparatif DTW/CTW sur une même sentence documenté ;
- **T4** : 3 MP4 composites conformes au contrat ffprobe ; chaîne warp bout-en-bout
  OK sur corpus réel ;
- **T5** : clone propre = CI locale verte ; `tools/check_docs.py` vert ; aucun chemin
  personnel ni donnée exclue dans l'index ; `QUALIFICATION.md` commité avec verdict
  GO/NO-GO motivé ;
- **T6** : push exécuté **uniquement après validation utilisateur explicite** ; CI
  GitHub verte sur `main` ;
- sur toute la campagne : `pytest` (34+ nouveaux tests si ajoutés) au vert,
  `tools/check_english.py` à 0 hits, ruff E9,F propre, dépôt < 40 Mo,
  `sparc/` intouché, base USC-TIMIT / `models/` / `outputs/` jamais commités.

## Environnement

Python 3.14 local ; torch 2.14 CPU (pas de GPU requis) ; à positionner dans chaque
shell : `set "MPLBACKEND=Agg"`, `set "FFMPEG_PATH=P:\ffmpeg\ffmpeg.exe"`,
`set "USCTIMIT_ROOT=P:\Pythoncode\Ema2polar\USC-TIMIT\OneDrive_1_16-06-2025"`.
Durée de session implicite : les fichiers 001→460 de F1 sont du premier au dernier
du corpus ; tout sous-processus long se lance en arrière-plan avec log fichier.
Ne jamais modifier `sparc/` ; ne jamais committer `USC-TIMIT/`, `models/*.ckpt|*.pkl`,
`outputs/` (seule exception : les rapports `.md` de qualification, recopiés à la racine
ou dans `docs/`, sans données brutes).
