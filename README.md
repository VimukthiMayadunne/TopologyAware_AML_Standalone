# TopologyAware_AML_Standalone

## Topology-Aware Interpretable Ensemble for Anti-Money Laundering (AML)

**MSc research submission package** — self-contained source, trained artefacts, key notebooks, and a live Streamlit prototype for a **topology-aware, interpretable ensemble** approach to transaction-level AML detection on the IBM **HI-Small** synthetic dataset.

| Field | Detail |
|-------|--------|
| **Title** | Topology-Aware Interpretable Ensemble for Anti-Money Laundering |
| **Purpose** | Reproduce the study’s main detectors (tabular WGAN-GP + XGBoost → Optuna Stage-1 → specialised GraphSAGE cascade / SoftBoost-style fusion), inspect SHAP explanations, and run a regulator-style live demo |
| **Package type** | Standalone submission (does not require sibling research repos to run once data is placed) |
| **Python** | 3.10–3.12 recommended |

This package was assembled from a working Streamlit prototype and selected training / evaluation notebooks and model weights from the research pipeline. **No API keys, passwords, or machine-specific absolute paths** are required or embedded in configuration.

---

## Examiner Quick Start

1. **Unpack** this folder and open a terminal in the package root (`TopologyAware_AML_Standalone/`).
2. **Create and activate a virtual environment**, then install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. **Obtain the IBM HI-Small dataset** (not shipped) and place CSVs under `data/raw/` — see [`data/instructions.md`](data/instructions.md). Optionally try:
   ```bash
   python scripts/download_data.py --help
   python scripts/download_data.py
   ```
   (Kaggle remains the primary source if the optional mirror fails.)
4. **Confirm layout**: `data/raw/HI-Small_Trans.csv`, `data/raw/HI-Small_accounts.csv`, and trained files under `models/` (already included). Path registry:
   ```bash
   python config/settings.py
   ```
5. **Launch the Streamlit prototype** (from the package root, venv active):
   ```bash
   ./scripts/run_demo.sh
   ```
6. **Optional model switch** (tabular defaults work in the UI; cascade is documented in notebooks):
   ```bash
   export ACTIVE_MODEL=stage1_optuna_wgangp
   ./scripts/run_demo.sh
   ```
7. **Inspect notebooks** under `notebooks/` (Phase 18 final ensemble, Phase 17 Stage-1 Optuna, Phase 3.2 WGAN-GP, Phase 19 SHAP, etc.) and model roles in [`models/README_models.md`](models/README_models.md).

---

## 1. Project title and purpose

**Topology-Aware Interpretable Ensemble for Anti-Money Laundering** combines:

1. **Tabular scoring** — 19 engineered v3 transaction features, trained with **WGAN-GP** synthetic illicit augmentation and **XGBoost**.
2. **Hyperparameter-tuned Stage-1** — Optuna-tuned WGAN-GP + XGBoost (~**0.2107** test PR-AUC).
3. **Topology-aware Stage-2** — specialised **GraphSAGE** re-ranker on a high-score candidate pool, fused with Stage-1 via **original boost** (`k=0.06`, `β=0.8`) to form the **final cascade / ensemble** (~**0.2221** test PR-AUC).
4. **Interpretability** — TreeSHAP and cascade diagnostics (Phases 6, 16, 19).
5. **Live prototype** — Streamlit dashboard simulating a transaction monitor with risk scores and SHAP-backed explanations.

Reported headline metrics (test set, from the study metrics tables):

| System | Approx. test PR-AUC | Artefacts in this package |
|--------|---------------------|---------------------------|
| Final topology-aware cascade (Phase 18) | **0.2221** | Stage-1 + GraphSAGE + graph meta + config JSON |
| Stage-1 Optuna WGAN-GP + XGBoost | **0.2107** | `phase17_stage1_xgb_tuned.pkl` / Phase-18 Stage-1 copy |
| WGAN-GP + XGBoost tabular (demo default) | **~0.1788** | `xgb_v3_wgangp_augmented.pkl` |

---

## 2. Software and hardware requirements

### Software

| Requirement | Notes |
|-------------|--------|
| **OS** | Linux, macOS, or Windows (Linux/macOS preferred for scripts) |
| **Python** | **3.10, 3.11, or 3.12** |
| **pip / venv** | Standard library `venv` + `pip` |
| **Disk** | ~1 GB for package + models; **~500 MB+** for HI-Small CSVs; more if using Jupyter + torch caches |
| **Network** | Required only for `pip install`, optional Hugging Face download, and Kaggle data fetch |
| **Browser** | Any modern browser for Streamlit (local URL printed at launch) |

### Hardware

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **CPU** | 2 cores | 4+ cores |
| **RAM** | 8 GB | **16 GB+** (full HI-Small + GraphSAGE notebooks) |
| **GPU** | Not required for the Streamlit demo or tabular XGBoost | Optional CUDA GPU for faster GraphSAGE notebook re-runs |
| **Storage** | SSD preferred when loading `HI-Small_Trans.csv` (~450 MB) | |

The live demo scores individual synthetic transactions with a **joblib XGBoost** model and SHAP TreeExplainer — CPU is sufficient. Re-running cascade notebooks loads **PyTorch** / **PyTorch Geometric** graphs and benefits from more RAM.

---

## 3. Languages, libraries, and frameworks

| Layer | Technology |
|-------|------------|
| **Language** | Python 3 |
| **Demo UI** | Streamlit, Plotly |
| **Tabular ML** | XGBoost, scikit-learn, joblib, Optuna (notebooks) |
| **Deep learning / graphs** | PyTorch, PyTorch Geometric, NetworkX |
| **Explainability** | SHAP |
| **Data** | pandas, NumPy, SciPy, PyArrow |
| **Notebooks** | Jupyter / IPython |
| **Optional data helper** | `kagglehub` (primary), `huggingface_hub` (fallback) |

Full pins and install notes: **[`requirements.txt`](requirements.txt)**.

---

## 4. Installation

All commands assume the **package root** as the working directory (the folder that contains this `README.md`).

```bash
# 1) Create isolated environment
python3 -m venv .venv

# 2) Activate
source .venv/bin/activate                 # Linux / macOS
# .venv\Scripts\activate                  # Windows (cmd/PowerShell)

# 3) Upgrade installer
pip install --upgrade pip

# 4) Install all dependencies
pip install -r requirements.txt
```

**GPU (optional):** default `pip` may install a CPU PyTorch wheel. For CUDA, install a matching torch build from [pytorch.org](https://pytorch.org/get-started/locally/), then reinstall `torch-geometric` as needed.

Verify:

```bash
python -c "import streamlit, xgboost, shap, torch; print('OK')"
python config/settings.py
```

---

## 5. Dependency installation

Dependencies are declared **only** in `requirements.txt` at the package root (merged demo + notebook stack):

- Core: `numpy`, `pandas`, `scipy`, `scikit-learn`, `joblib`, `pyarrow`
- Models: `xgboost`, `optuna`
- Graph / DL: `torch`, `torch-geometric`, `networkx`
- Explainability: `shap`
- Demo: `streamlit`, `plotly`, `faker`
- Viz / notebooks: `matplotlib`, `seaborn`, `ipykernel`, `jupyter`, `notebook`
- Optional downloader: `kagglehub`, `huggingface_hub`
- Utilities: `tqdm`

There is no `conda` environment file; **venv + pip** is the supported path for examiners.

---

## 6. Dataset preparation

Raw IBM HI-Small files are **not** included (size / distribution terms).

| Required file | Destination |
|---------------|-------------|
| `HI-Small_Trans.csv` | `data/raw/HI-Small_Trans.csv` |
| `HI-Small_accounts.csv` | `data/raw/HI-Small_accounts.csv` |
| `HI-Small_Patterns.txt` (optional) | `data/raw/HI-Small_Patterns.txt` |

**Full examiner instructions:** [`data/instructions.md`](data/instructions.md)

- **Primary source:** [Kaggle — IBM Transactions for Anti Money Laundering (AML)](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) (`ealtman2019/ibm-transactions-for-anti-money-laundering-aml`)
- **Optional helper:** `python scripts/download_data.py` (uses **`kagglehub`** for the official Kaggle dataset; HF is a fallback only)

After placement:

```bash
ls -lh data/raw/
python config/settings.py    # should report RAW_TRANS / ACCOUNTS exist
```

---

## 7. Configuration

Central configuration: **[`config/settings.py`](config/settings.py)**.

### Paths (portable)

All paths are derived from the package root (parent of `config/`), e.g.:

- `PROJECT_ROOT`, `MODEL_DIR` → `models/`
- `DATA_RAW` → `data/raw/`
- `DATA_SAMPLE` → `data/sample/`
- `RAW_TRANS_PATH`, `ACCOUNTS_PATH`
- `FEATURE_COLS` — exact **19 v3** features used by Stage-1 and the demo preprocessor
- `DEFAULT_THRESHOLD = 0.02` — **single** decision threshold (unifies the old unused `0.002` vs hard-coded `0.02` inconsistency)

No absolute user home paths are used in `settings.py`.

### Model registry

Select a logical model key via environment variable or by changing the default in `settings.py`:

```bash
export ACTIVE_MODEL=wgangp_xgb              # default demo tabular model (~0.1788)
export ACTIVE_MODEL=stage1_optuna_wgangp    # Optuna Stage-1 (~0.2107)
export ACTIVE_MODEL=stage1_champion         # Phase-18 frozen Stage-1
export ACTIVE_MODEL=final_ensemble          # cascade metadata + Stage-1 entry
export ACTIVE_MODEL=topology_aware_cascade  # alias of final_ensemble
```

Helpers:

```python
from config.settings import (
    MODEL_REGISTRY, ACTIVE_MODEL_KEY, DEFAULT_THRESHOLD, FEATURE_COLS,
    get_model_entry, resolve_model_paths, package_paths_summary,
)

print(package_paths_summary())
print(resolve_model_paths("final_ensemble"))
```

Registry details and fusion hyperparameters (`original_boost`, `k=0.06`, `β=0.8`) live in `MODEL_REGISTRY` and `models/phase18_champion_config.json`.

### Application import note

`config/__init__.py` re-exports the public API from `config/settings.py`, so both of these work:

```python
from config import MODEL_PATH, FEATURE_COLS, DEFAULT_THRESHOLD
from config.settings import MODEL_REGISTRY, get_model_entry
```

---

## 8. How to run the live Streamlit prototype

**Recommended:**

```bash
source .venv/bin/activate
./scripts/run_demo.sh
```

**Manual:**

```bash
source .venv/bin/activate
cd /path/to/TopologyAware_AML_Standalone   # package root only
streamlit run app/main.py
```

`scripts/run_demo.sh` will:

- Prefer `.venv/`, `venv/`, or `venv_demo/` if present  
- Remind you to create a venv if none is found  
- Warn if HI-Small CSVs or the default model file are missing  
- Launch `streamlit run app/main.py` from the package root  

Open the local URL shown in the terminal (typically `http://localhost:8501`).

**Demo behaviour (as copied):**

- Simulates live batches of transactions (optional **Demo Mode** increases suspicious patterns)
- Preprocesses to the **19 v3 features**
- Scores with the active **tabular XGBoost** model (default file: `models/xgb_v3_wgangp_augmented.pkl`)
- Explains flags with **SHAP** TreeExplainer  

The full **topology-aware cascade** (GraphSAGE + fusion) is documented and artefact-complete under `models/` / notebooks; it is **not** yet the default interactive scorer in the Streamlit UI.

---

## 9. How to open / re-run the key notebooks

Notebooks shipped under **`notebooks/`** (final / key lineage only):

| Notebook | Role |
|----------|------|
| `Phase_3_2_CGAN.ipynb` | **WGAN-GP** augmentation + XGBoost training (filename is historical) |
| `Phase_6_Champion_SHAP_Thesis.ipynb` | Tabular champion SHAP / thesis-style interpretability (~0.1788) |
| `Phase_13_Cascaded_XGBoost_GraphSAGE.ipynb` | First cascade (XGB → GraphSAGE) |
| `Phase_14_Optimized_Cascade.ipynb` | Optimised cascade / original boost |
| `Phase_15_SoftBoost_RankFusion.ipynb` | SoftBoost / rank-fusion methods |
| `Phase_15_Specialized_GraphSAGE_Reranker.ipynb` | Specialised GraphSAGE re-ranker |
| `Phase_16_Champion_SHAP_Interpretability.ipynb` | Intermediate cascade SHAP |
| `Phase_17_Stage1_XGBoost_Tuning.ipynb` | **Optuna Stage-1** (~0.2107) |
| `Phase_17_Fusion_Hyperparameter_Search.ipynb` | Fusion grid → champion `k`, `β` |
| `Phase_18_Final_Champion_Pipeline.ipynb` | **Final ensemble** (~0.2221) |
| `Phase_19_FinalChampion_SHAP_Interpretability.ipynb` | Final champion SHAP |
| `Phase_20_Operating_Point_and_TopK_Evaluation.ipynb` | Thresholds / Precision@K |

**Launch Jupyter from the package root** (so relative paths stay consistent):

```bash
source .venv/bin/activate
jupyter notebook notebooks/
# or:  jupyter lab
```

**Re-run notes:**

- Setup cells resolve **`PROJECT_ROOT`** relative to this package (no absolute paths). Models read/write under **`models/`**; reports under **`output/`**. See [`notebooks/README.md`](notebooks/README.md).
- Full training (WGAN-GP, GraphSAGE, Optuna) is **compute-heavy** and optional; **pre-trained weights** are already under `models/`.
- Prefer **read-only inspection** of Phase 18/19/20 for thesis figures unless a full retrain is required.
- Intermediate Phase 13–15 artefacts and Phase-18 score dumps are not all shipped; re-runs may regenerate into `output/`.

---

## 10. Trained models — location and roles

Directory: **`models/`**  
Catalogue: **[`models/README_models.md`](models/README_models.md)**

| File | Role | Approx. test PR-AUC |
|------|------|---------------------|
| `phase18_stage1_xgb_champion.pkl` | Final cascade **Stage-1** XGBoost | 0.2107 alone; **0.2221** in ensemble |
| `phase18_specialized_graphsage.pt` | Final cascade **Stage-2** GraphSAGE | (with fusion → 0.2221) |
| `phase18_graph_meta.pkl` | Graph metadata sidecar for Stage-2 | — |
| `phase18_champion_config.json` | Fusion / HP / artefact map (`k=0.06`, `β=0.8`) | documents 0.2221 |
| `phase17_stage1_xgb_tuned.pkl` | Optuna Stage-1 source weights | **0.2107** |
| `phase17_stage1_xgb_best_params.pkl` | Optuna best hyperparameters | — |
| `xgb_v3_wgangp_augmented.pkl` | Plain WGAN-GP XGB; **Streamlit default** | **~0.1788** |
| `wgangp_scaler_v3.pkl` | WGAN-GP feature scaler | — |
| `wgangp_xgb_optuna_study.pkl` | Early Optuna study object (lineage) | — |

**Final ensemble composition (not a single pickle):** Stage-1 XGB + specialised GraphSAGE + original-boost fusion as in `phase18_champion_config.json`.

---

## 11. Known limitations

1. **Raw data not bundled** — Examiners must download HI-Small (Kaggle primary).  
2. **Demo is tabular by default** — UI scores with WGAN-GP XGBoost + SHAP; full cascade inference is in notebooks / artefacts, not fully interactive in Streamlit yet.  
3. **Threshold** — Demo default `DEFAULT_THRESHOLD=0.02` is alert-friendly; thesis F1-optimal for the Phase-18 champion was ≈**0.069** (Phase 20).  
4. **Notebook re-runs** — Paths are package-relative, but not every intermediate weight/score file is shipped; Phase 3.2 batch FE may need adaptation without the old research `data_processor` module.  
5. **Label encoders in demo FE** — Live preprocessor fits encoders per transaction for some categoricals (prototype simplification vs offline train pipeline).  
6. **Bank frequency** — Derived from full `HI-Small_Trans.csv` at load time (memory/IO cost).  
7. **No secrets in repo** — Do not commit Kaggle API tokens; keep `kaggle.json` outside the package.  
8. **GPU / torch wheels** — Platform-dependent; CPU is enough for the demo.

---

## 12. Repository structure

```text
TopologyAware_AML_Standalone/
├── README.md                 # This file
├── requirements.txt          # Merged demo + notebook dependencies
├── LICENSE
├── .streamlit/
│   └── config.toml           # Streamlit theme
├── config/
│   ├── __init__.py           # Re-exports public settings API
│   └── settings.py           # Portable paths, FEATURE_COLS, MODEL_REGISTRY, threshold
├── app/
│   ├── __init__.py
│   └── main.py               # Streamlit AML regulator dashboard
├── src/
│   ├── __init__.py
│   ├── model_utils.py        # Model load, predict, SHAP
│   └── preprocessor.py       # v3 19-feature engineering
├── models/                   # Trained artefacts only (key study models)
│   ├── README_models.md
│   ├── xgb_v3_wgangp_augmented.pkl
│   ├── phase17_stage1_xgb_tuned.pkl
│   ├── phase18_stage1_xgb_champion.pkl
│   ├── phase18_specialized_graphsage.pt
│   ├── phase18_graph_meta.pkl
│   ├── phase18_champion_config.json
│   └── …                     # scalers / Optuna sidecars
├── notebooks/                # Final / key phases only (see §9)
├── data/
│   ├── instructions.md       # How to obtain HI-Small
│   ├── raw/                  # Place HI-Small_*.csv here (git-ignored ideally)
│   └── sample/               # Optional small samples
├── scripts/
│   ├── download_data.py      # Kaggle (kagglehub) + optional HF fallback
│   └── run_demo.sh           # Examiner-friendly Streamlit launcher
├── tests/
│   ├── test_model.py
│   └── test_preprocessor.py
└── docs/                     # Additional documentation (optional)
```

---

## 13. Security, privacy, and reproducibility notes

- **No secrets** are stored in this package (no API keys, passwords, or cloud credentials).  
- **No absolute paths** in `config/settings.py`; paths resolve from the package location.  
- Dataset is **synthetic** IBM AML research data; still treat downloads per Kaggle / provider terms.  
- Models and metrics are those **copied from the completed study** — this package does not invent new trained weights.

---

## 14. Suggested examination checklist

- [ ] `pip install -r requirements.txt` succeeds in a fresh venv  
- [ ] `data/raw/` contains `HI-Small_Trans.csv` and `HI-Small_accounts.csv`  
- [ ] `python config/settings.py` shows expected paths and model file present  
- [ ] Streamlit demo launches via `./scripts/run_demo.sh`  
- [ ] `models/README_models.md` matches files on disk  
- [ ] Phase 18 / 19 / 20 notebooks open and describe the **0.2221** champion system  

---

## 15. Contact / academic context

This standalone package supports an MSc dissertation on **topology-aware, interpretable AML detection** using a cascaded tabular + graph ensemble with SHAP explanations. For dataset provenance see [`data/instructions.md`](data/instructions.md); for model provenance see [`models/README_models.md`](models/README_models.md).

---

*End of README — TopologyAware_AML_Standalone*
