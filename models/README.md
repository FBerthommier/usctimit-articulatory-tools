# Modèles SPARC

Le pipeline d'inversion (wav → EMA) repose sur deux fichiers de poids, **non
versionnés** dans ce dépôt :

| Fichier | Taille | Rôle |
|---|---|---|
| `model_english_1500k.ckpt` | ~66 Mo | checkpoint SPARC complet (extraction + synthèse), modèle `en` |
| `wavlm_large-9_cut-10_mngu_linear.pkl` | ~110 Ko | modèle linéaire d'inversion (WavLM → EMA), utilisé par `realign/` |

Les deux sont publiés par le projet upstream
[Speech-Articulatory-Coding](https://github.com/Berkeley-Speech-Group/Speech-Articulatory-Coding)
(Cho, 2024, MIT) sur le Hub Hugging Face `cheoljun95/Speech-Articulatory-Coding`.

## Téléchargement

Le plus simple — depuis la racine du dépôt :

```bash
pip install huggingface-hub
huggingface-cli download cheoljun95/Speech-Articulatory-Coding \
    model_english_1500k.ckpt wavlm_large-9_cut-10_mngu_linear.pkl \
    --local-dir models
```

ou en Python :

```python
from huggingface_hub import hf_hub_download
for f in ("model_english_1500k.ckpt", "wavlm_large-9_cut-10_mngu_linear.pkl"):
    hf_hub_download(repo_id="cheoljun95/Speech-Articulatory-Coding",
                    filename=f, local_dir="models")
```

Note : `load_model("en")` (cf. `sparc/README.md`) télécharge ces fichiers
automatiquement dans le cache Hugging Face ; le téléchargement ci-dessus n'est
utile que pour un usage hors-ligne ou pour les scripts de `realign/`, qui
chargent le modèle linéaire directement.

## Variantes

Les configurations YAML (`sparc/configs/`, `sparc/models/*.yaml`) sont
versionnées ; les checkpoints correspondants (`model_multiling.ckpt`,
`model_englishplus_2M.ckpt`) suivent la même procédure (voir upstream).
