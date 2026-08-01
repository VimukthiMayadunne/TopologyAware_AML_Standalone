# Notebooks — path conventions

All notebooks in this folder are configured for **`TopologyAware_AML_Standalone`**.

## Package root resolution

Each notebook’s setup cell does:

```python
cwd = Path.cwd().resolve()
PROJECT_ROOT = cwd.parent if cwd.name == "notebooks" else cwd
os.chdir(PROJECT_ROOT)
```

So you can launch Jupyter from either:

```bash
# package root
jupyter notebook notebooks/

# or open a notebook after:
cd TopologyAware_AML_Standalone
```

## Directory map

| Path | Role |
|------|------|
| `data/raw/` | `HI-Small_Trans.csv`, `HI-Small_accounts.csv` |
| `models/` | Trained weights (read + write on retrain) |
| `output/` | Reports, CSVs, JSON written by notebooks |
| `output/embeddings/` | Score / SHAP arrays (if re-generated) |
| `output/figures/` | Plots |

There are **no machine-specific absolute paths** and no dependency on `aml_hybrid_framework`.

## Shipped vs re-run

- **Shipped under `models/`:** key Stage-1 / WGAN-GP / Phase-18 cascade artefacts (see `models/README_models.md`).
- **Not all intermediate Phase 13–15 weights** are shipped; those notebooks document the cascade lineage and may need re-training or missing-file handling if run end-to-end.
- **Phase 20** expects precomputed scores under `output/embeddings/` (e.g. Phase-18 champion scores). Re-run Phase 18 first, or copy score dumps if you have them.
- **Phase 3.2** historically used `src.data_processor.AMLDataProcessor` from the research repo. That module is **not** in this package; re-training WGAN-GP from scratch may need local FE code or the preprocessor in `src/preprocessor.py` adapted for batch use. The **saved** WGAN-GP XGB model is already in `models/xgb_v3_wgangp_augmented.pkl`.

## Suggested order (read / evaluate)

1. `Phase_3_2_CGAN.ipynb` — WGAN-GP + XGBoost (training lineage)  
2. `Phase_6_Champion_SHAP_Thesis.ipynb` — tabular champion SHAP  
3. `Phase_13` → `Phase_15` — cascade / SoftBoost lineage  
4. `Phase_17_Stage1_XGBoost_Tuning.ipynb` + fusion search  
5. `Phase_18_Final_Champion_Pipeline.ipynb` — final ensemble  
6. `Phase_19_FinalChampion_SHAP_Interpretability.ipynb`  
7. `Phase_20_Operating_Point_and_TopK_Evaluation.ipynb`  
