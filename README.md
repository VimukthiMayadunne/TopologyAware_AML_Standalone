# Topology-Aware Interpretable Ensemble for Anti-Money Laundering

## Purpose

Standalone package for an MSc study on **transaction-level AML detection** on the IBM **HI-Small** synthetic dataset.

The system combines:

1. Tabular scoring — WGAN-GP synthetic illicit augmentation + XGBoost (19 engineered features)
2. Optuna-tuned Stage-1 XGBoost
3. Stage-2 specialised GraphSAGE re-ranker with original-boost fusion (`k=0.06`, `β=0.8`)
4. SHAP explanations
5. A Streamlit demo for live transaction monitoring

Reported test PR-AUC (study metrics):

| System | Test PR-AUC |
|--------|-------------|
| Final cascade (Phase 18) | 0.2221 |
| Stage-1 Optuna WGAN-GP + XGBoost | 0.2107 |
| WGAN-GP + XGBoost (Streamlit default) | ~0.1788 |

Trained models are under `models/`. Training notebooks are under `notebooks/`.

---

## Project structure

```text
TopologyAware_AML_Standalone/
├── app/main.py              # Streamlit demo
├── config/settings.py       # Paths, features, model registry, threshold
├── src/                     # Preprocessor, model load / predict / SHAP
├── models/                  # Pre-trained weights
├── notebooks/               # Training and evaluation notebooks
├── data/
│   ├── instructions.md
│   └── raw/                 # Place HI-Small CSVs here (not in git)
├── scripts/
│   ├── download_data.py
│   └── run_demo.sh
├── tests/
├── requirements.txt
└── README.md
```

---

## Software and hardware requirements

**Software**

- OS: Linux, macOS, or Windows
- Python 3.10, 3.11, or 3.12
- `pip` and `venv`
- Browser (for Streamlit)
- ~500 MB free for HI-Small CSVs; more if reinstalling packages / re-running notebooks

**Hardware**

- Demo / tabular XGBoost: 2+ CPU cores, 8 GB RAM minimum
- Full HI-Small + GraphSAGE notebooks: 16 GB RAM recommended
- GPU optional (helps notebook re-runs only; not required for the demo)

---

## Languages, libraries, and frameworks

| Role | Stack |
|------|--------|
| Language | Python 3 |
| Demo UI | Streamlit, Plotly |
| Tabular ML | XGBoost, scikit-learn, joblib, Optuna |
| Graphs / DL | PyTorch, PyTorch Geometric, NetworkX |
| Explainability | SHAP |
| Data | pandas, NumPy, SciPy, PyArrow |
| Notebooks | Jupyter |
| Data download (optional) | kagglehub, huggingface_hub |

Pinned ranges are in `requirements.txt`.

---

## Installation

From the package root (folder containing this README):

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

Optional check:

```bash
python -c "import streamlit, xgboost, shap, torch; print('OK')"
python config/settings.py
```

For a CUDA PyTorch build, install torch from [pytorch.org](https://pytorch.org/get-started/locally/) first, then reinstall `torch-geometric` if needed.

---

## Dependency installation

All dependencies are listed in `requirements.txt` only. Install with:

```bash
pip install -r requirements.txt
```

No conda environment file is provided. Use venv + pip.

---

## Dataset preparation

Raw HI-Small data is **not** shipped. Place these files under `data/raw/`:

```text
data/raw/HI-Small_Trans.csv        # required (~450 MB)
data/raw/HI-Small_accounts.csv     # required (~33 MB)
data/raw/HI-Small_Patterns.txt     # optional
```

**Source:** [IBM Transactions for Anti Money Laundering (AML) on Kaggle](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)

Use the **HI-Small** files only (models were trained on that split).

Automated helper (after accepting dataset terms on Kaggle):

```bash
# If Kaggle requires API access:
#   create token at https://www.kaggle.com/settings
#   save as ~/.kaggle/kaggle.json  (chmod 600)
python scripts/download_data.py
```

Manual download and copy into `data/raw/` also works. Full notes: `data/instructions.md`.

---

## Configuration

Central config: `config/settings.py`. Paths are relative to the package root (no machine-specific paths).

| Setting | Meaning |
|---------|---------|
| `FEATURE_COLS` | 19 v3 tabular features used by Stage-1 and the demo |
| `DEFAULT_THRESHOLD` | 0.02 (demo alert threshold) |
| `MODEL_REGISTRY` | Named models under `models/` |
| `ACTIVE_MODEL` | Env var selecting the active model (default: `final_ensemble`) |

Examples:

```bash
export ACTIVE_MODEL=final_ensemble          # default: Phase-18 cascade
export ACTIVE_MODEL=topology_aware_cascade  # alias of final_ensemble
export ACTIVE_MODEL=stage1_champion         # Phase-18 Stage-1 only
export ACTIVE_MODEL=stage1_optuna_wgangp    # Optuna Stage-1
export ACTIVE_MODEL=wgangp_xgb              # plain WGAN-GP XGBoost
```

```bash
python config/settings.py   # print paths and whether data/models exist
```

Streamlit theme only: `.streamlit/config.toml`. No app secrets file is required.

---

## Running the system

**Demo (recommended)**

```bash
source .venv/bin/activate
./scripts/run_demo.sh
```

Or:

```bash
streamlit run app/main.py
```

Open the URL printed in the terminal (usually `http://localhost:8501`).

The demo (default model `final_ensemble`):

- Generates synthetic transaction batches
- Builds the 19 v3 features
- **Stage-1:** Optuna WGAN-GP + XGBoost (`phase18_stage1_xgb_champion.pkl`)
- **Stage-2:** specialised GraphSAGE (`phase18_specialized_graphsage.pt` + graph meta / embeddings)
- **Fusion:** original_boost (`k=0.06`, `β=0.8`) → final risk score
- Explains flags with **SHAP on Stage-1** (tree model)

Optional node embeddings: `models/phase18_gs_emb.pt` or `output/embeddings/phase18_gs_emb.pt`. If missing, Stage-2 uses a mean embedding fallback (edge features still apply).

**Unit tests**

```bash
python -m pytest tests/ -q
# or: python tests/test_preprocessor.py && python tests/test_model.py
```

---

## Training and evaluation

Pre-trained models are already in `models/` (see `models/README_models.md`). Full re-training is optional and compute-heavy.

Open notebooks from the package root so relative paths resolve:

```bash
source .venv/bin/activate
jupyter notebook notebooks/
```

| Notebook | Role |
|----------|------|
| `Phase_3_2_CGAN.ipynb` | WGAN-GP + XGBoost training lineage |
| `Phase_6_Champion_SHAP_Thesis.ipynb` | Tabular champion SHAP |
| `Phase_13`–`Phase_15_*.ipynb` | Cascade / SoftBoost lineage |
| `Phase_17_Stage1_XGBoost_Tuning.ipynb` | Optuna Stage-1 (~0.2107) |
| `Phase_17_Fusion_Hyperparameter_Search.ipynb` | Fusion grid (`k`, `β`) |
| `Phase_18_Final_Champion_Pipeline.ipynb` | Final ensemble (~0.2221) |
| `Phase_19_FinalChampion_SHAP_Interpretability.ipynb` | Final champion SHAP |
| `Phase_20_Operating_Point_and_TopK_Evaluation.ipynb` | Thresholds / Precision@K |

Main artefacts:

| File | Role |
|------|------|
| `phase18_stage1_xgb_champion.pkl` | Cascade Stage-1 (default demo) |
| `phase18_specialized_graphsage.pt` | Cascade Stage-2 GraphSAGE |
| `phase18_graph_meta.pkl` | Graph metadata / edge scaler for Stage-2 |
| `phase18_champion_config.json` | Fusion config (`k`, `β`) |
| `phase18_gs_emb.pt` (optional) | Precomputed node embeddings for Stage-2 |
| `xgb_v3_wgangp_augmented.pkl` | Alternate tabular model (`ACTIVE_MODEL=wgangp_xgb`) |
| `phase17_stage1_xgb_tuned.pkl` | Optuna Stage-1 weights |

Not every intermediate weight or score dump is shipped. Re-running early cascade notebooks may regenerate files under `output/`. See `notebooks/README.md`.

---

## User credentials / test accounts

None. The Streamlit demo has no login. There are no default usernames or passwords.

---

## External services and API keys

| Need | Required? | Notes |
|------|-----------|--------|
| Internet for `pip install` | Yes (once) | |
| Kaggle account / API token | Only if using `scripts/download_data.py` | Token at `~/.kaggle/kaggle.json`, or `KAGGLE_USERNAME` / `KAGGLE_KEY`. Accept dataset terms on the Kaggle page. |
| Hugging Face | Optional fallback only | Used by the download script if Kaggle fails |
| App API keys, cloud auth, DB passwords | **None** | Not used by this package |

Do not commit `kaggle.json` or other secrets into the repository.

---

## Known limitations

1. Raw HI-Small CSVs must be obtained separately (size / licensing).
2. Demo threshold is 0.02 (alert-friendly). Phase-18 F1-optimal threshold from Phase 20 is about 0.069.
3. Cascade fusion uses an offline-calibrated Stage-1 candidate threshold (val top-6%); online single-tx boost approximates batch minmax with GraphSAGE sigmoid scores.
4. Synthetic demo accounts are usually outside the training node map → GraphSAGE uses mean (or loaded) embeddings; topology helps most on known HI-Small entities.
5. SHAP explains Stage-1 only (GraphSAGE + fusion are not tree models).
6. Not all intermediate Phase 13–15 weights are included; end-to-end notebook re-runs may need re-training.
7. Live preprocessor fits some categorical encoders per transaction (prototype simplification vs offline training).
8. Bank frequency features load from the full transactions CSV (memory/IO cost).
9. Default `pip` torch wheel may be CPU-only; CUDA is optional and platform-specific.
