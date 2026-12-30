# Image-Based Detection for Scabies

A reproducible deep learning workflow for binary classification of clinical skin
images into **SCABIES** vs. **NON-SCABIES** (healthy skin and five look-alike
dermatoses) using transfer learning with **Inception-v3**, adapting the protocol
of Esteva et al. (2017) with strict patient-level anti-leakage evaluation.

Built following the five pillars and workflow standards of **Khan Lab CBIO7501:
*The Art of Reproducible Research*** (Pixi, Snakemake, Quarto, Docker/Apptainer,
FAIR metadata/checksums, and automated clean-clone GitHub Actions CI).

Authors: Azhar Aulia Priatna, Aidan Pitra Habibie, and Muhammad Daffa Indra Pradana (Universitas YARSI)

## Publication and Methodological Basis

No peer-reviewed manuscript for this repository has been published yet. The
pipeline adapts the Inception-v3 transfer learning protocol and datasets of:

- Esteva A, Kuprel B, Novoa RA, et al. (2017). Dermatologist-level
  classification of skin cancer with deep neural networks. *Nature*
  542(7639):115–118. <https://doi.org/10.1038/nature21056>
- Szegedy C, Vanhoucke V, Ioffe S, Shlens J, Wojna Z (2016). Rethinking the
  Inception Architecture for Computer Vision. *CVPR*, 2818–2826.
  <https://doi.org/10.1109/CVPR.2016.308>
- Sultana S, et al. (2025). *SkinDisNet: A Multi-Class Clinical Images and
  Metadata for Skin Disease* (Version 2). Mendeley Data.
  <https://doi.org/10.17632/yj3md44hxg.2>
- Shiblu MD, Aziz MFBA, Mahmud T, Datta P, Hridi NP, Zahra F (2025).
  *A Benchmark Image Dataset for Scabies Detection_2.0*. Mendeley Data.
  <https://doi.org/10.17632/mg6sb9b8x4.1>
- Cassidy B, Kendrick C, Brodzicki A, Jaworek-Korjakowska J, Yap MH (2022).
  Analysis of the ISIC image datasets: Usage, benchmarks and recommendations.
  *Medical Image Analysis* 75:102305.
  <https://doi.org/10.1016/j.media.2021.102305>

## Repository Contents

See [docs/structure.md](docs/structure.md) for the full folder table and
[docs/decisions.md](docs/decisions.md) for every methodological decision. Key
components:

- `config/config.yaml`: all split, balancing, model, optimizer, and evaluation settings
- `metadata/`: data provenance (`sources.tsv`), SHA-256 checksums, and data dictionary
- `scripts/`: modular data acquisition, preprocessing, training, evaluation, and verification scripts
- `workflow/Snakefile`: Snakemake pipeline (`docs/rulegraph.svg`)
- `reports/scabies-report.qmd`: Quarto literate report computing all numbers and figures from outputs
- `notebooks/`: cleared exploratory notebook (`explore-dataset.ipynb`) and Google Colab L4 launcher (`run-full-colab.ipynb`)
- `containers/`: `Dockerfile` (CPU & GPU) and `apptainer.def`, built directly from `pixi.lock`
- `pixi.toml` & `pixi.lock`: exact locked software environments (`default` CPU and `gpu` Linux CUDA)

## Reproduce the Results

Requirements: [Pixi](https://pixi.prefix.dev/latest/) and an internet
connection on Linux (`linux-64`) or macOS Apple Silicon (`osx-arm64`). No other
installation is required.

### 1. Fast end-to-end verification (`mode=demo`, CPU / CI default)

```bash
git clone https://github.com/azharaul/image-based-scabies-detection.git
cd image-based-scabies-detection
pixi run reproduce
```

`pixi run reproduce` installs the exact locked software in `pixi.lock`,
generates and SHA-256 verifies the synthetic demo dataset (`data/raw/demo/`),
runs the Snakemake workflow (`prepare_dataset` → `train_model` →
`evaluate_model`), verifies zero patient leakage and 1:1 train balance
(`scripts/verify_pipeline.py`), and renders `reports/scabies-report.html`.
A GitHub Action (`.github/workflows/reproduce.yml`) executes this exact check on
every push and pull request.

### 2. Full public-dataset reproduction (`mode=full`, GPU recommended)

On a Linux machine with an NVIDIA GPU or in **Google Colab (NVIDIA L4)** (see
`notebooks/run-full-colab.ipynb`):

```bash
git clone https://github.com/azharaul/image-based-scabies-detection.git
cd image-based-scabies-detection
pixi install --locked -e gpu
pixi run -e gpu reproduce-full
```

`pixi run -e gpu reproduce-full` downloads both public datasets from Mendeley
Data (`SkinDisNet_2.zip`, `SCAB_original.zip`, and `SCAB_metadata_CSV.csv`),
verifies every SHA-256 hash against `metadata/checksums-full.sha256`, extracts
only the required preprocessed images read-only, runs the patient-grouped split
(2,316 indexed images → 1,721 balanced modeling images across 585 unique
patients with 0% patient leakage), trains Inception-v3 (299×299, ImageNet
weights, 5 head epochs + up to 150 fine-tuning epochs with step decay and early
stopping on `val_auc`), evaluates clinical metrics, and renders
`results/full/report/scabies-report.html`.

If you already downloaded the Mendeley archives locally, you can verify and
reuse them without re-downloading:

```bash
pixi run python scripts/get_data.py full --local-archive-dir /path/to/archives
```

### Other entry points (`pixi task list`)

| Command | Description |
|---------|-------------|
| `pixi run check` | Verify Python, Quarto, TensorFlow, Keras, and GPU visibility |
| `pixi run get-data` | Generate and SHA-256 verify synthetic `demo` data (read-only) |
| `pixi run get-full-data` | Download, SHA-256 verify, and extract public `full` datasets (read-only) |
| `pixi run rulegraph` | Regenerate `docs/rulegraph.svg` from `workflow/Snakefile` |
| `pixi run jupyter lab` | Launch JupyterLab inside the locked Pixi environment |

Container execution from `containers/Dockerfile` (built from `pixi.lock`) is
documented in [containers/README.md](containers/README.md).

## Hardware

- **Demo mode (`pixi run reproduce`, CPU):** Any modern laptop (Linux `linux-64`
  or macOS `osx-arm64`). Measured on 2026-12-30 (Linux x86_64 / WSL2, 2 cores,
  CPU-only): 4.5 GB disk for the locked Pixi environment (`.pixi/envs/default`),
  4.7 MB for synthetic demo data (`data/raw/demo/`), ~85 MB for `results/demo/`
  (mostly `best_model.keras`); the Snakemake workflow finishes in **1 min 27 s**
  (~2 min total including Quarto HTML rendering).
- **Full mode (`pixi run -e gpu reproduce-full`, GPU):** Trained on Google Colab
  **NVIDIA L4 (24 GB VRAM)**; requires ~1.6 GB for downloaded Mendeley archives,
  ~400 MB for selectively extracted images, ~83 MB for `best_model.keras`, and
  ~5–6 GB for the locked CUDA Pixi environment.

## Outputs

| Path | Content |
|------|---------|
| `reports/scabies-report.html` | Self-contained HTML report (`mode=demo`): dataset overview, anti-leakage split, balancing, training curves, confusion matrix, ROC/PR curves, clinical metrics, and software versions |
| `results/full/report/scabies-report.html` | Same literate report rendered on the full public datasets (`mode=full`) |
| `data/processed/{mode}/split_manifest.csv` | Patient-grouped split manifest (0% patient leakage, 1:1 balanced train split) |
| `results/{mode}/model/best_model.keras` | Best validation-AUROC Inception-v3 checkpoint |
| `results/{mode}/model/training_log.csv` | Per-epoch Stage 2 loss, accuracy, AUROC, AUPRC, and learning rate log |
| `results/{mode}/test_predictions.csv` | Per-image held-out test probabilities and TP/TN/FP/FN outcomes |
| `results/{mode}/test_metrics.json` | Accuracy, Balanced Accuracy, AUROC, AUPRC, Sensitivity, Specificity, Precision, F1-Scabies, and confusion matrix |

Expected split invariants on the **full** public datasets (`seed=42`):
2,316 indexed images across 585 unique patients (0% patient leakage); balanced
training split = 1,126 images (563 SCABIES, 563 NON-SCABIES; 100% retention of
233 unique SkinDisNet NON-SCABIES patients and 280 patient-location units);
validation = 303 images (89 SCABIES, 214 NON-SCABIES); test = 292 images
(97 SCABIES, 195 NON-SCABIES). Note that single deep-learning runs can show
minor numerical variation across GPU architectures (e.g., L4 vs. A100 vs. CPU)
even with fixed seeds and `pixi.lock` (see `docs/decisions.md`).

## Data Availability

All clinical images used in `mode=full` are publicly hosted on Mendeley Data
and are **not committed to this repository**:

1. **SkinDisNet v2** — Sultana et al. (2025), DOI
   `10.17632/yj3md44hxg.2`, license **CC BY-NC 4.0** (Non-Commercial).
2. **A Benchmark Image Dataset for Scabies Detection_2.0** — Shiblu et al.
   (2025), DOI `10.17632/mg6sb9b8x4.1`, license **CC BY 4.0**.

Exact download URLs, licenses, and SHA-256 checksums are recorded in
`metadata/sources.tsv` and `metadata/checksums-full.sha256`. The synthetic demo
images generated by `scripts/make_demo_data.py` are released under **CC0-1.0**.

## License

- **Code** (`scripts/`, `workflow/`, `containers/`, configuration): **MIT License** (see [LICENSE](LICENSE)).
- **Text, documentation, and report** (`README.md`, `docs/`, `reports/`): **CC BY 4.0**.
- **Third-party clinical datasets**: governed by their original licenses on
  Mendeley Data (**CC BY-NC 4.0** for SkinDisNet v2; **CC BY 4.0** for Scabies
  Benchmark 2.0).

## How to Cite

If you use this workflow, please cite this repository using
[CITATION.cff](CITATION.cff) (or GitHub's *"Cite this repository"* button), and
cite Esteva et al. (2017) as well as both public dataset DOIs listed above.

## Contact

- **Authors:** Azhar Aulia Priatna (`azhar.aulia@students.yarsi.ac.id`)
- **Issues & reproducibility reports:** <https://github.com/azharaul/image-based-scabies-detection/issues>
