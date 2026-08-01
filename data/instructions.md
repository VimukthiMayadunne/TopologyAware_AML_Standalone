# Dataset instructions — IBM HI-Small (AML)

This package expects the **IBM Transactions for Anti-Money Laundering** **HI-Small** split.
Raw data is **not** shipped with the repository (size and licensing). Obtain it as below
and place files under **`data/raw/`** before running the demo or notebooks.

---

## Primary source (recommended for examiners)

**Kaggle dataset**

| Field | Value |
|-------|--------|
| Name | IBM Transactions for Anti Money Laundering (AML) |
| Author | Erik Altman / IBM |
| URL | https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml |
| Slug | `ealtman2019/ibm-transactions-for-anti-money-laundering-aml` |

### Required files (HI-Small)

| File | Role | Approx. size (study setup) |
|------|------|----------------------------|
| **`HI-Small_Trans.csv`** | Transaction ledger (required) | ~450 MB |
| **`HI-Small_accounts.csv`** | Account / entity attributes (required for entity features) | ~33 MB |
| `HI-Small_Patterns.txt` | Laundering pattern documentation (optional but useful) | ~300 KB |

Use the **HI-Small** group only (higher illicit ratio, small scale). Do **not** substitute
LI-Small / Medium / Large unless you retrain models—the shipped artefacts were trained on HI-Small.

### Exact placement

From the package root (`TopologyAware_AML_Standalone/`):

```text
data/raw/HI-Small_Trans.csv
data/raw/HI-Small_accounts.csv
data/raw/HI-Small_Patterns.txt   # optional
```

Paths are resolved by `config/settings.py` as `DATA_RAW` / `RAW_TRANS_PATH` / `ACCOUNTS_PATH`.

### Steps (Kaggle website)

1. Create a free [Kaggle](https://www.kaggle.com/) account if needed.
2. Open the dataset URL above and accept any dataset terms.
3. Download the archive (or the individual HI-Small files).
4. Unzip if necessary and copy the three files into **`data/raw/`** with the exact names above.
5. Confirm:

   ```bash
   ls -lh data/raw/
   # HI-Small_Trans.csv
   # HI-Small_accounts.csv
   # HI-Small_Patterns.txt   # optional
   ```

### Steps (recommended automated helper — `kagglehub`)

```bash
cd TopologyAware_AML_Standalone
source .venv/bin/activate          # if using a venv
pip install kagglehub              # or: pip install -r requirements.txt

# One-time Kaggle API setup (if downloads require auth):
#   1. https://www.kaggle.com/settings → API → Create New Token
#   2. save as ~/.kaggle/kaggle.json  &&  chmod 600 ~/.kaggle/kaggle.json
#   3. accept dataset terms on the Kaggle dataset page in a browser

python scripts/download_data.py
# equivalent core API:
#   import kagglehub
#   path = kagglehub.dataset_download(
#       "ealtman2019/ibm-transactions-for-anti-money-laundering-aml"
#   )
# The script then copies HI-Small_*.csv into data/raw/
```

### Steps (classic Kaggle CLI, optional)

```bash
pip install kaggle
# Place kaggle.json under ~/.kaggle/ (see Kaggle account → API)

cd TopologyAware_AML_Standalone
mkdir -p data/raw
kaggle datasets download -d ealtman2019/ibm-transactions-for-anti-money-laundering-aml -p data/raw --unzip

# Keep only HI-Small files if the zip contains many splits:
# mv data/raw/HI-Small_*.csv data/raw/   # if nested in a subfolder, adjust path
ls -lh data/raw/HI-Small_*
```

---

## Automated helper summary

```bash
python scripts/download_data.py --help
python scripts/download_data.py                 # kagglehub first, then HF fallback
python scripts/download_data.py --source kaggle # kagglehub only
python scripts/download_data.py --source hf     # Hugging Face only (often incomplete)
python scripts/download_data.py --force         # re-copy into data/raw/
```

| Source | Library | Notes |
|--------|---------|--------|
| **Kaggle (primary)** | `kagglehub` | Full HI-Small bundle (Trans + accounts + patterns) |
| Hugging Face (fallback) | `huggingface_hub` | Often missing accounts; may not expose raw CSV filenames |

Always verify:

```bash
ls -lh data/raw/HI-Small_Trans.csv data/raw/HI-Small_accounts.csv
```

---

## Background / citation

- Synthetic AML transaction generator and datasets: Altman et al., *Realistic Synthetic Financial
  Transactions for Anti-Money Laundering Models* (NeurIPS Datasets and Benchmarks).
- IBM also documents related releases (e.g. [IBM/AML-Data](https://github.com/IBM/AML-Data));
  **this project standardises on the Kaggle HI-Small files** named above.

---

## After the files are in place

1. Run path check: `python config/settings.py` — should report `RAW_TRANS exists: True` and
   `ACCOUNTS exists: True`.
2. Launch the demo via `scripts/run_demo.sh` (once wired) or Streamlit under `app/`.
3. Do not commit the large CSVs to git unless your examiner explicitly requires it.
