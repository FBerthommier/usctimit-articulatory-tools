# Audit of the EMA→MRI projection and study of a receptive-field method

**Scope**: overlay of the EMA pellets on the MRI videos in
`usc_tools/render/video_ema_irm.py` (plot2irm recipe + automatic
registration). **Reference**: Kim, Lammert, Ghosh & Narayanan (2014),
"Co-registration of speech production datasets from electromagnetic
articulography and real-time magnetic resonance imaging", *JASA* 135(2)
EL115–EL121 (doi:10.1121/1.4862880) — the USC-TIMIT corpus paper itself.
**Prototype**: `experimental/ema_fields.py` (+ `outputs/ema_fields/`).

---

## 1. What the paper says (normative points for the audit)

1. **Spatial alignment** = a **rigid** transform (translation + rotation),
   with a **scale known by construction**: the rtMRI resolution of
   USC-TIMIT is **2.9 mm/pixel** (the scale is never estimated, only
   imposed). The optimal translation/rotation is found by a **grid search**
   aligning the **palatal trace estimated from EMA** onto the **upper
   airway surface extracted from the MRI standard-deviation image**. No
   deformation, no free scale, no per-organ mapping.
2. **Occlusal-plane correction** applied to the EMA trajectories first
   (anatomical reference frame common to both modalities).
3. **Temporal alignment** = JAATA (MFCC + articulatory features + DTW),
   validated at **APD 4.31 ms**; this is the principle re-implemented by
   our SPARC+CTW chain (estimated articulatory features instead of
   pixels).
4. **The tongue-tip pellet is NOT the anatomical tip**: it is placed
   **~5 mm behind** the actual tongue tip (paper §4.2) — any
   pellet↔anatomical-landmark correspondence must correct this offset.
5. **Perspective stated by the paper** (§5): "reconstruct the tongue
   contour from EMA sensors by learning the statistical relationship with
   the mid-sagittal contours visible in rtMRI" (cf. Qin et al.) — exactly
   the subject of the method studied here.

## 2. Audit of the current implementation

| # | Finding | Severity | Paper compliance |
|---|---|---|---|
| A1 | **Two independent affines** (tongue: sx=3.5 / sy=−2.70; lips-jaw: 2.5/−2.5) with fixed offsets (1220,103)/(1200,100) — anisotropic, non-rigid, mutually inconsistent (the same mm distance has a different size depending on the organ) | major | no (the paper imposes a single similarity with known scale) |
| A2 | **Hand-tuned scales**; the physical scale is known: (600/68)/2.9 = **3.04 px/mm** on the 600-px panel — right between the two manual values (3.5 / 2.5). The manual tuning **compensated for the missing contour model** (the tongue back was "missing" → the tongue was enlarged) | major | no |
| A3 | No **rotation** estimation; the current automatic registration is translation-only (phase correlation of mean frames, robust: confidences 0.93–0.99 measured) but corrects neither rotation nor scale | medium | partial |
| A4 | No anatomical anchoring: nothing aligns the **EMA palatal trace** onto the MRI airways; the absolute position depends on offsets inherited from a vanished composite | major | no |
| A5 | **Tongue tip** displayed at the TT pellet position (~5 mm behind the anatomical tip) — the required correction does not exist; likewise nothing behind TD (back/root) nor around UL/LL/JAW | major | no (paper §4.2 corrects explicitly) |
| A6 | Temporal smoothing: zero-phase 8 Hz Butterworth low-pass on the .mat — correct but no dynamical model; the ×4-slowed 25 fps display creates no jitter (each ~100 Hz sample is shown ~4 times) | minor | — |
| A7 | Luminance attenuation during silences (sil/sp) — cosmetic, in the spirit of plot2irm | info | — |
| A8 | The temporal pipeline (SPARC→CTW, inter-session offset diagnostic, correlations 0.77–0.85) correctly re-implements the JAATA principle (articulatory features + DTW/CTW) | positive | yes |

**Verdict**: the temporal part is sound; the **spatial part is an
empirical patch** (A1–A5), which explains the offsets observed on late
sequences (head repositioned → translation absorbed, but the anisotropy
and the missing contour remain).

## 3. Studied method: receptive fields + anchors + Kalman

### Principle

For each structure (tongue, lips, jaw), a **parametric contour** of K
points, equipped with an anatomical **rest template**. Each pellet q owns
a **Gaussian receptive field** w_q(k) over the contour points. At each
frame:

```
contour(k, t) = template(k) + Σ_q w_q(k) · (x_q(t) − x̄_q)
```

- the pellets **locally anchor** the contour (maximum weight at the
  sensor);
- **between and beyond the pellets**, the fields extend and overlap → the
  **tongue back** (beyond TD) is pulled by the fields of TD/TB, the lips
  by UL/LL, the jaw by JAW — interpolation/extrapolation **smooth by
  construction** (no spatial discontinuity);
- **anchors**: anatomical tip = TT + 5 mm forward (paper correction);
  posterior jaw attachment fixed (weight 0); tongue root with a damped
  prior (×0.5) to avoid excessive extrapolation;
- **Kalman filtering** (constant velocity, per coordinate, measurement
  noise 0.3 mm, process noise ~30 mm/s²) applied to the pellet
  trajectories before reconstruction → temporal continuity;
- the projection to the image uses a **single rigid similarity** with the
  physical scale (3.04 px/mm) + translation (+ rotation if needed),
  following the paper — no per-organ tuning anymore.

### Prototype (`experimental/ema_fields.py`) — results on f1_001_005

Templates: tongue 7 points (tip→TT→TB→TD→root), lips 5 points, jaw 2
points (chin + fixed attachment). Outputs:
`outputs/ema_fields/ema_fields_demo.png` (mean MRI + rest contours + 3
instants) and `contours_kalman.npz`.

**Temporal regularity (1831 frames @ 100.08 Hz):**

| structure | max inter-frame jump | RMS jerk |
|---|---|---|
| tongue | 2.48 → **1.64** mm | 0.039 → **0.014** mm/frame³ (−64%) |
| lips | 1.75 → **1.17** mm | 0.035 → **0.010** (−71%) |
| jaw | 0.84 → **0.64** mm | 0.020 → **0.006** (−70%) |

Visual inspection confirms: tongue contour extended from tip to back
(towards the pharyngeal wall), plausible anatomical placement, smooth
contours, articulation-dependent visible motion.

### Current limits of the prototype (and next steps)

1. **Anatomical templates defined by hand** (constants in mm) — the
   natural next step is to **learn** them: air-tissue contour extraction
   from the MRI images (cf. paper §4.2, software refs 13/15) then a
   template↔pellets regression (the "statistical learning" the paper
   calls for, cf. Qin et al.).
2. Translation of the similarity anchored on the current recipe (for the
   demonstration); in production: **grid search EMA palatal trace ↔
   airway surface** (paper §2), sequence by sequence — would replace the
   phase-correlation registration (which keeps the advantage of automatic
   initialization).
3. Rotation not estimated in the prototype (frames already aligned after
   mirroring); to add to the grid search if needed.
4. Isotropic Gaussian fields in contour index; they could be defined in
   **curvilinear abscissa** and made asymmetric (a "stiffer" back).
5. The constant-velocity Kalman is the minimal model; an
   **acceleration + pellet-control-input** model (Kalman filter with
   control) or an RTS smoother (offline, double pass) would further
   improve regularity without adding lag.

## 4. Recommendations (proposed order)

1. **Short term**: replace the two affines with the rigid similarity
   (3.04 px/mm scale, existing phase-correlation translation) for the raw
   pellets — removes A1/A2.
2. **Medium term**: integrate `ema_fields.py` into `video_ema_irm.py`
   (`--contours` option: draw the 3 contours instead of the pellets
   only); validate visually on several sequences (beginning/middle/end of
   the corpus).
3. **Long term**: learn the templates from MRI contours (supervision over
   the USC-TIMIT corpus), palatal anchoring by grid search — a complete,
   compliant re-implementation of Kim et al. 2014, plus the contour
   reconstruction the paper leaves as a perspective.

## 5. Video integration (attempted then withdrawn)

The `--contours` option was integrated into `video_ema_irm.py` (tongue/
lips/jaw contours on the MRI panel, Kalman, rigid similarity, silence
attenuation, `_contours`-suffixed outputs) and then **withdrawn**: the
reconstructed contours did not stick convincingly to the anatomy on real
videos (hand-made templates too coarse for direct rendering). The
prototype `ema_fields.py` is kept as a study (regularity metrics, mean-
frame demonstration); steps 1 and 3 above remain the recommended path
(rigid similarity for the pellets, then templates learned from MRI
contours before any new contour rendering).
