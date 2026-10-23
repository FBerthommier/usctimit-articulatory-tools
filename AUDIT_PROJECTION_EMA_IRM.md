# Audit de la projection EMA→IRM et étude d'une méthode à champs récepteurs

**Périmètre** : superposition des pastilles EMA sur les vidéos IRM dans
`realign/video_ema_irm.py` (recette `plot2irm` + recalage automatique).
**Référence** : Kim, Lammert, Ghosh & Narayanan (2014), « Co-registration of
speech production datasets from electromagnetic articulography and real-time
magnetic resonance imaging », *JASA* 135(2) EL115–EL121
(doi:10.1121/1.4862880) — l'article du corpus USC-TIMIT lui-même.
**Prototype** : `realign/ema_fields.py` (+ `outputs/ema_fields/`).

---

## 1. Ce que dit l'article (points normatifs pour l'audit)

1. **Alignement spatial** = transformation **rigide** (translation + rotation),
   avec **échelle connue par construction** : la résolution IRM rtMRI de
   USC-TIMIT est de **2,9 mm/pixel** (échelle jamais estimée, seulement
   imposée). La translation/rotation optimale est trouvée par **recherche sur
   grille** en alignant la **trace palatine estimée depuis l'EMA** sur la
   **surface supérieure des voies aériennes extraite de l'image
   d'écart-type IRM**. Aucune déformation, aucune échelle libre, aucune carte
   par groupe d'organes.
2. **Correction du plan occlusal** appliquée aux trajectoires EMA avant tout
   (repère anatomique commun aux deux modalités).
3. **Alignement temporel** = JAATA (MFCC + features articulatoires + DTW),
   validé à **APD 4,31 ms** ; c'est le principe que notre chaîne SPARC+CTW
   ré-implémente (features articulatoires estimées au lieu de pixels).
4. **La pastille de pointe n'est PAS la pointe anatomique** : elle est posée
   **~5 mm en retrait** de la pointe de la langue (art. §4.2) — toute
   correspondance pastille↔repère anatomique doit corriger ce décalage.
5. **Perspective assumée par l'article** (§5) : « reconstruire le contour de
   la langue depuis les capteurs EMA en apprenant la relation statistique
   avec les contours médio-sagittaux visibles en rtMRI » (cf. Qin et al.) —
   c'est exactement l'objet de la méthode étudiée ici.

## 2. Audit de l'implémentation actuelle

| # | Constat | Gravité | Conformité article |
|---|---|---|---|
| A1 | **Deux affines indépendantes** (langue : sx=3,5 / sy=−2,70 ; lèvres-mâchoire : 2,5/−2,5) avec offsets fixes (1220,103)/(1200,100) — anisotropes, non rigides, incohérentes entre elles (une même distance mm n'a pas la même taille selon l'organe) | majeure | non (l'article impose une seule similitude, échelle connue) |
| A2 | **Échelles ajustées à la main** ; or l'échelle physique est connue : (600/68)/2,9 = **3,04 px/mm** sur le panneau 600 — pile entre les deux valeurs manuelles (3,5 / 2,5). Le réglage manuel **compensait l'absence de modèle de contour** (le dos de la langue « manquait » → on agrandissait la langue) | majeure | non |
| A3 | Aucune estimation **rotation** ; recalage automatique actuel = translation seule (corrélation de phase des frames moyennes, robuste : confiances 0,93–0,99 mesurées) mais ne corrige ni rotation ni scale | moyenne | partielle |
| A4 | Pas d'ancrage anatomique : rien n'aligne la **trace palatine EMA** sur les voies aériennes IRM ; la position absolue dépend d'offsets hérités d'un composite disparu | majeure | non |
| A5 | **Pointe de langue** affichée à la position de la pastille TT (≈5 mm en retrait de la pointe anatomique) — le « rattrapage » demandé n'existe pas ; de même rien derrière TD (dos/racine) ni autour de UL/LL/JAW | majeure | non (art. §4.2 corrige explicitement) |
| A6 | Lissage temporel : Butterworth passe-bas 8 Hz zéro-phase sur les .mat — correct mais sans modèle dynamique ; l'affichage à 25 fps après ralenti ×4 ne crée pas de jitter (chaque échantillon ~100 Hz est montré ~4 fois) | mineure | — |
| A7 | Atténuation de luminance pendant les silences (sil/sp) — cosmétique, conforme à l'esprit plot2irm | info | — |
| A8 | Le pipeline temporel (SPARC→CTW, diagnostic d'offset inter-sessions, corrélations 0,77–0,85) reprend correctement le principe JAATA (features articulatoires + DTW/CTW) | positif | oui |

**Verdict** : la partie temporelle est saine ; la partie **spatiale est un
plâtre empirique** (A1–A5) qui explique les décalages observés sur les
séquences tardives (tête repositionnée → translation absorbée, mais
anisotropie et absence de contour restent).

## 3. Méthode étudiée : champs récepteurs + ancres + Kalman

### Principe

Pour chaque structure (langue, lèvres, mâchoire), un **contour
paramétrique** K points, doté d'un **gabarit de repos** anatomique. Chaque
pastille q possède un **champ récepteur gaussien** w_q(k) sur les points du
contour. À chaque trame :

```
contour(k, t) = gabarit(k) + Σ_q w_q(k) · (x_q(t) − x̄_q)
```

- les pastilles **ancrent localement** le contour (poids max au niveau du
  capteur) ;
- **entre et au-delà des pastilles**, les champs s'étendent et se
  recouvrent → le **dos de la langue** (au-delà de TD) est tiré par les
  champs de TD/TB, les lèvres par UL/LL, la mâchoire par JAW —
  interpolation/extrapolation **lisses par construction** (pas de
  discontinuité spatiale) ;
- **ancres** : pointe anatomique = TT + 5 mm vers l'avant (correction de
  l'article) ; attache postérieure de la mâchoire fixe (poids 0) ; racine
  linguale à priori amorti (×0,5) pour éviter une extrapolation excessive ;
- **filtrage de Kalman** (vitesse constante, par coordonnée, bruit de
  mesure 0,3 mm, bruit de processus ~30 mm/s²) appliqué aux trajectoires
  des pastilles avant reconstruction → continuité temporelle ;
- la projection vers l'image utilise **une seule similitude rigide**
  d'échelle physique (3,04 px/mm) + translation (+ rotation si besoin),
  conformément à l'article — plus aucun réglage par organe.

### Prototype (`realign/ema_fields.py`) — résultats sur f1_001_005

Gabarits : langue 7 points (pointe→TT→TB→TD→racine), lèvres 5 points,
mâchoire 2 points (menton + attache fixe). Sorties :
`outputs/ema_fields/ema_fields_demo.png` (IRM moyenne + contours repos +
3 instants) et `contours_kalman.npz`.

**Régularité temporelle (1831 trames @ 100,08 Hz) :**

| structure | saut max inter-trames | jerk RMS |
|---|---|---|
| langue | 2,48 → **1,64** mm | 0,039 → **0,014** mm/tr³ (−64 %) |
| lèvres | 1,75 → **1,17** mm | 0,035 → **0,010** (−71 %) |
| mâchoire | 0,84 → **0,64** mm | 0,020 → **0,006** (−70 %) |

Le contrôle visuel confirme : contour lingual étendu de la pointe au dos
(direction paroi pharyngée), placement anatomique plausible, contours
lisses, mouvement visible selon l'articulation.

### Limites actuelles du prototype (et suites)

1. **Gabarits anatomiques définis à la main** (constantes en mm) — la suite
   naturelle est de les **apprendre** : extraction des contours
   air-tissu des images IRM (cf. article §4.2, logiciel refs 13/15) puis
   regression gabarit↔pastilles (l'« apprentissage statistique » que
   l'article appelle de ses vœux, cf. Qin et al.).
2. Translation de la similitude ancrée sur la recette actuelle (pour la
   démonstration) ; en production : **grid-search trace palatine EMA ↔
   surface des voies aériennes** (article §2), séquence par séquence —
   remplacerait le recalage par corrélation de phase (qui garde l'avantage
   de l'initialisation automatique).
3. Rotation non estimée dans le prototype (repères déjà alignés après
   miroir) ; à ajouter au grid-search si nécessaire.
4. Champs gaussiens isotropes en indice de contour ; on peut les définir en
   **abscisse curviligne** et les asymétriser (dos plus « rigide »).
5. Le Kalman vitesse-constante est le modèle minimal ; un modèle
   **accélération + entrée de commande pastille** (filtre de Kalman avec
   commande) ou un RTS smoother (off-line, double passe) améliorerait
   encore la régularité sans ajouter de retard.

## 4. Recommandations (ordre proposé)

1. **Court terme** : remplacer les deux affines par la similitude rigide
   (échelle 3,04 px/mm, translation par corrélation de phase existante) pour
   les pastilles brutes — élimine A1/A2.
2. **Moyen terme** : intégrer `ema_fields.py` à `video_ema_irm.py`
   (option `--contours` : dessine les 3 contours au lieu des seules
   pastilles) ; valider visuellement sur plusieurs séquences (début/milieu/
   fin de base).
3. **Long terme** : apprentissage des gabarits depuis les contours IRM
   (supervision sur la base USC-TIMIT), ancrage palatin par grid-search —
   ré-implémentation complète et conforme de Kim et al. 2014, avec en plus
   la reconstruction de contour que l'article laisse en perspective.

## 5. Intégration vidéo (réalisée)

L'option **`--contours`** de `realign/video_ema_irm.py` superpose les trois
contours (langue pointe→dos en rouge, lèvres en magenta, mâchoire en cyan)
sur le panneau IRM, en plus des pastilles, avec :

- **Kalman** vitesse-constante sur les pastilles avant reconstruction
  (jerk −64…−71 %, cf. §3) ;
- **similitude rigide** à l'échelle physique (3,04 px/mm), translation
  ancrée sur la recette + recalage de tête par corrélation de phase ;
- **atténuation pendant les silences** identique aux pastilles
  (`--sil-brightness`, défaut 0,25 — pastilles et contours restent visibles
  mais fortement estompés) ;
- sorties suffixées **`_contours`** (`*_contours_ema_irm.mp4`) : les vidéos
  précédentes sans contours sont conservées à côté.

Vidéos générées : `f1_001_005` et `f1_346_350` (parole et silence vérifiés
visuellement). Les points 1 et 3 ci-dessus restent ouverts (pastilles
brutes toujours affichées selon la recette historique ; gabarits non
appris).
