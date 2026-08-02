# Model artefacts

Trained artefacts copied from `aml_hybrid_framework` for the topology-aware AML study.
PR-AUC / ROC-AUC values are **test-set** figures from the framework metrics tables
(`output/notebooks_model_metrics_key_models.csv`, `output/phase18_champion_config.json`).
No new models were trained for this package.

## Included files

| File | Approx. size | Test PR-AUC | Role | Produced by |
|------|-------------|-------------|------|-------------|
| `phase18_stage1_xgb_champion.pkl` | 3.1M | **0.2107** (Stage-1 alone); ensemble **0.2221** with GS + fusion | Final champion **Stage-1** XGBoost (frozen Optuna WGAN-GP tabular ranker; 19 v3 features) | `Phase_18_Final_Champion_Pipeline.ipynb` (from `phase17_stage1_xgb_tuned.pkl`) |
| `phase18_specialized_graphsage.pt` | 268K | **0.2221** (with Stage-1 + original boost); alone ~0.0236 | Final champion **Stage-2** specialised GraphSAGE re-ranker | `Phase_18_Final_Champion_Pipeline.ipynb` |
| `phase18_graph_meta.pkl` | 12M | — (sidecar) | Graph construction / node–edge metadata for Phase-18 cascade inference | `Phase_18_Final_Champion_Pipeline.ipynb` |
| `phase18_champion_config.json` | ~2K | documents **0.2221** / Stage-1 **0.2107** | Fusion & pipeline config: `original_boost`, `top_k_frac=0.06`, `boost_beta=0.8`, Optuna HPs, artifact paths | `Phase_18_Final_Champion_Pipeline.ipynb` |
| `phase17_stage1_xgb_tuned.pkl` | 3.1M | **0.2107** | Strong **Stage-1 Optuna-tuned** WGAN-GP + XGBoost (source of Phase-18 Stage-1) | `Phase_17_Stage1_XGBoost_Tuning.ipynb` |
| `phase17_stage1_xgb_best_params.pkl` | &lt;1K | — (sidecar) | Optuna best hyperparameters for Stage-1 | `Phase_17_Stage1_XGBoost_Tuning.ipynb` |
| `xgb_v3_wgangp_augmented.pkl` | 4.0M | **~0.1788** | Plain **WGAN-GP augmented XGBoost** (tabular champion / current Streamlit demo default) | WGAN-GP + XGBoost training (metrics in `Phase_6_Champion_SHAP_Thesis.ipynb`; ref **0.1791** in later phase tables) |
| `wgangp_scaler_v3.pkl` | 1.6K | — (sidecar) | Feature scaler used with the WGAN-GP v3 generator pipeline | WGAN-GP v3 training |
| `wgangp_xgb_optuna_study.pkl` | 63K | — (sidecar) | Early Optuna study object on WGAN-GP + XGBoost (lineage; not the Phase-17 Stage-1 study) | WGAN-GP + Optuna tuning notebooks |

## How the final ensemble is composed

The **proposed topology-aware ensemble** is not a single pickle. At inference time it is:

1. **Stage-1:** `phase18_stage1_xgb_champion.pkl` (scores all transactions)
2. **Stage-2:** `phase18_specialized_graphsage.pt` + `phase18_graph_meta.pkl` (specialised GraphSAGE on a high-score candidate pool)
3. **Fusion:** `original_boost` with `k=0.06`, `β=0.8` (see `phase18_champion_config.json`)

Reported **final ensemble Test PR-AUC ≈ 0.2221** (ROC-AUC ≈ 0.9742).

## Study comparison (context; not all artefacts shipped)

| System | Test PR-AUC | In this folder? |
|--------|-------------|-----------------|
| Final champion cascade (Phase 18) | **0.2221** | Yes (3 files + config) |
| Optuna Stage-1 alone (Phase 17/18) | **0.2107** | Yes |
| Pre-Optuna cascade peak (Phase 15) | ~0.1927 | No (superseded by Phase 18) |
| WGAN-GP + XGBoost tabular | **~0.1788** | Yes (`xgb_v3_wgangp_augmented.pkl`) |
| XGBoost tabular baseline (no GAN) | ~0.1367 | No (Phase-7 `phase7_xgb_A_tabular_only.pkl` ~4.9M omitted as optional/large) |

## Not included

- Full phase 7–14 ablation zoo, CGAN epoch checkpoints, large topology pickles (`phase9b_account_topology.pkl`, etc.)
- Precomputed embeddings / score dumps (`phase18_gs_emb.pt`, `phase18_champion_scores.npz`) — evaluation caches, not required to ship the trained weights
- Generator/critic weights (`wgangp_generator_v3.pth`, `wgangp_critic_v3.pth`) — needed only to re-synthesise training data, not for XGB/cascade scoring

## Demo note

The Streamlit app defaults to **`final_ensemble`** (Phase-18 cascade):

1. Stage-1: `phase18_stage1_xgb_champion.pkl`
2. Stage-2: `phase18_specialized_graphsage.pt` + `phase18_graph_meta.pkl`
3. Fusion: original_boost from `phase18_champion_config.json` (`k=0.06`, `β=0.8`)

Optional: place node embeddings at `models/phase18_gs_emb.pt` or `output/embeddings/phase18_gs_emb.pt` for full topology scoring. Without them, Stage-2 uses a mean-embedding fallback.

Override with `export ACTIVE_MODEL=wgangp_xgb` for the plain tabular model (`xgb_v3_wgangp_augmented.pkl`).
