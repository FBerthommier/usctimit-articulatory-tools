# SPARC models

The inversion pipeline (wav → EMA) relies on two weight files, **not
versioned** in this repository:

| File | Size | Role |
|---|---|---|
| `model_english_1500k.ckpt` | ~66 MB | full SPARC checkpoint (extraction + synthesis), `en` model |
| `wavlm_large-9_cut-10_mngu_linear.pkl` | ~110 KB | linear inversion model (WavLM → EMA), used by `usc_tools/` |

Both are published by the upstream project
[Speech-Articulatory-Coding](https://github.com/Berkeley-Speech-Group/Speech-Articulatory-Coding)
(Cho, 2024, MIT) on the Hugging Face Hub `cheoljun95/Speech-Articulatory-Coding`.

## Download

Simplest — from the repository root:

```bash
pip install huggingface-hub
huggingface-cli download cheoljun95/Speech-Articulatory-Coding \
    model_english_1500k.ckpt wavlm_large-9_cut-10_mngu_linear.pkl \
    --local-dir models
```

or in Python:

```python
from huggingface_hub import hf_hub_download
for f in ("model_english_1500k.ckpt", "wavlm_large-9_cut-10_mngu_linear.pkl"):
    hf_hub_download(repo_id="cheoljun95/Speech-Articulatory-Coding",
                    filename=f, local_dir="models")
```

Note: `load_model("en")` (see `sparc/README.md`) downloads these files
automatically into the Hugging Face cache; the download above is only
needed for offline use or for the `usc_tools/` scripts, which load the
linear model directly.

## Variants

The YAML configurations (`sparc/configs/`, `sparc/models/*.yaml`) are
versioned; the matching checkpoints (`model_multiling.ckpt`,
`model_englishplus_2M.ckpt`) follow the same procedure (see upstream).
