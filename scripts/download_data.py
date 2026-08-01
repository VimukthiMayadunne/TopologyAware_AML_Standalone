#!/usr/bin/env python3
"""
Download IBM HI-Small AML CSVs into data/raw/.

Primary method (recommended):
  kagglehub.dataset_download("ealtman2019/ibm-transactions-for-anti-money-laundering-aml")

Optional fallback:
  Hugging Face mirror (transactions only; often incomplete)

Examples
--------
  pip install kagglehub
  python scripts/download_data.py --help
  python scripts/download_data.py
  python scripts/download_data.py --force
  python scripts/download_data.py --source kaggle
  python scripts/download_data.py --source hf

Kaggle authentication
---------------------
kagglehub uses the same credentials as the Kaggle API when required:
  1. Create an API token at https://www.kaggle.com/settings (API section)
  2. Place kaggle.json at ~/.kaggle/kaggle.json  (chmod 600)
  Or set KAGGLE_USERNAME / KAGGLE_KEY environment variables.

Exit codes
----------
  0  success
  1  missing dependency, auth/network error, or required files not obtained
  2  invalid arguments
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Package paths (script lives in scripts/ → package root is parent)
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"

KAGGLE_DATASET = "ealtman2019/ibm-transactions-for-anti-money-laundering-aml"

TRANS_NAME = "HI-Small_Trans.csv"
ACCOUNTS_NAME = "HI-Small_accounts.csv"
PATTERNS_NAME = "HI-Small_Patterns.txt"

# Optional HF fallback (repo_id, repo_type, candidate filenames)
HF_TRANS_CANDIDATES: Sequence[Tuple[str, str, Sequence[str]]] = (
    (
        "eexzzm/IBM-Transactions-for-Anti-Money-Laundering-HI-Small-Trans",
        "dataset",
        (
            "HI-Small_Trans.csv",
            "HI_Small_Trans.csv",
            "data/HI-Small_Trans.csv",
            "LI-Small_Trans.csv",
        ),
    ),
)

HF_ACCOUNTS_CANDIDATES: Sequence[Tuple[str, str, Sequence[str]]] = (
    (
        "eexzzm/IBM-Transactions-for-Anti-Money-Laundering-HI-Small-Trans",
        "dataset",
        (
            "HI-Small_accounts.csv",
            "HI_Small_accounts.csv",
            "data/HI-Small_accounts.csv",
            "accounts.csv",
        ),
    ),
)


def _print(msg: str) -> None:
    print(msg, flush=True)


def _err(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="download_data.py",
        description=(
            "Download IBM HI-Small transaction + accounts CSVs into data/raw/. "
            "Primary: Kaggle via kagglehub. Optional fallback: Hugging Face mirror."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Dataset:
  https://www.kaggle.com/datasets/{KAGGLE_DATASET}

Place files at:
  data/raw/{TRANS_NAME}
  data/raw/{ACCOUNTS_NAME}
  data/raw/{PATTERNS_NAME}   (optional)

Quick start:
  pip install kagglehub
  # ensure ~/.kaggle/kaggle.json exists if Kaggle requires auth
  python scripts/download_data.py
""",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_RAW,
        help=f"Destination directory (default: {DATA_RAW})",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Re-copy even if target files already exist",
    )
    p.add_argument(
        "--trans-only",
        action="store_true",
        help="Only require HI-Small_Trans.csv",
    )
    p.add_argument(
        "--accounts-only",
        action="store_true",
        help="Only require HI-Small_accounts.csv",
    )
    p.add_argument(
        "--source",
        choices=("auto", "kaggle", "hf"),
        default="auto",
        help="auto=try kagglehub then HF; kaggle=kagglehub only; hf=Hugging Face only",
    )
    return p.parse_args(argv)


def place_file(src: Path, dest: Path, force: bool) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        _print(f"  ✓ Already present (skip): {dest} ({dest.stat().st_size:,} bytes)")
        return True
    try:
        shutil.copy2(src, dest)
        _print(f"  ✓ Wrote {dest} ({dest.stat().st_size:,} bytes)")
        return True
    except OSError as e:
        _err(f"  ✗ Failed to write {dest}: {e}")
        return False


def find_named(root: Path, name: str) -> Optional[Path]:
    """Find file by exact name under root (any depth). Prefer shallower paths."""
    if not root.exists():
        return None
    direct = root / name
    if direct.is_file():
        return direct
    hits = sorted(root.rglob(name), key=lambda p: len(p.parts))
    for h in hits:
        if h.is_file():
            return h
    # case-insensitive fallback
    lower = name.lower()
    for h in sorted(root.rglob("*"), key=lambda p: len(p.parts)):
        if h.is_file() and h.name.lower() == lower:
            return h
    return None


# ---------------------------------------------------------------------------
# Kaggle via kagglehub
# ---------------------------------------------------------------------------
def download_via_kagglehub(out_dir: Path, force: bool, want_trans: bool, want_accounts: bool) -> bool:
    try:
        import kagglehub
    except ImportError:
        _err(
            "ERROR: 'kagglehub' is not installed.\n"
            "  Install with:  pip install kagglehub\n"
            "  Then re-run:   python scripts/download_data.py"
        )
        return False

    _print(f"[Kaggle] kagglehub.dataset_download({KAGGLE_DATASET!r})")
    _print("         This may take several minutes (large CSVs)…")
    try:
        cache_path = kagglehub.dataset_download(KAGGLE_DATASET)
    except Exception as e:
        _err(f"[Kaggle] Download failed: {type(e).__name__}: {e}")
        _err(
            "  Tips:\n"
            "  • Accept the dataset terms on the Kaggle website once\n"
            "  • Place API credentials at ~/.kaggle/kaggle.json (chmod 600)\n"
            "  • Or set KAGGLE_USERNAME and KAGGLE_KEY\n"
            f"  • Manual: https://www.kaggle.com/datasets/{KAGGLE_DATASET}"
        )
        return False

    src_root = Path(cache_path)
    _print(f"[Kaggle] Cache / extract path: {src_root}")

    # Show top-level contents for transparency
    try:
        top = sorted(src_root.iterdir())[:30]
        _print("[Kaggle] Top-level entries:")
        for item in top:
            kind = "dir" if item.is_dir() else "file"
            size = f" ({item.stat().st_size:,} B)" if item.is_file() else ""
            _print(f"         - [{kind}] {item.name}{size}")
    except OSError:
        pass

    mapping = {
        TRANS_NAME: want_trans,
        ACCOUNTS_NAME: want_accounts,
        PATTERNS_NAME: True,  # optional — copy if found
    }
    found: Dict[str, Path] = {}
    for name, required in mapping.items():
        hit = find_named(src_root, name)
        if hit is None and required and name != PATTERNS_NAME:
            # try common nested layouts
            for alt in (
                src_root / "HI-Small" / name,
                src_root / "hi-small" / name,
            ):
                if alt.is_file():
                    hit = alt
                    break
        if hit is not None:
            found[name] = hit
            _print(f"[Kaggle] Found {name} → {hit}")
        elif name == PATTERNS_NAME:
            _print(f"[Kaggle] Optional {name} not found (OK)")
        else:
            _err(f"[Kaggle] Missing required file in download: {name}")

    ok = True
    if want_trans:
        if TRANS_NAME not in found:
            ok = False
        else:
            ok = place_file(found[TRANS_NAME], out_dir / TRANS_NAME, force) and ok
    if want_accounts:
        if ACCOUNTS_NAME not in found:
            ok = False
        else:
            ok = place_file(found[ACCOUNTS_NAME], out_dir / ACCOUNTS_NAME, force) and ok
    if PATTERNS_NAME in found:
        place_file(found[PATTERNS_NAME], out_dir / PATTERNS_NAME, force)

    return ok


# ---------------------------------------------------------------------------
# Hugging Face fallback
# ---------------------------------------------------------------------------
def try_hf_download(
    repo_id: str,
    repo_type: str,
    filename: str,
    cache_dir: Path,
) -> Optional[Path]:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError, HfHubHTTPError, RepositoryNotFoundError

    try:
        _print(f"  → Trying {repo_id} :: {filename} …")
        path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type=repo_type,
            local_dir=str(cache_dir / "hf_cache"),
        )
        return Path(path)
    except EntryNotFoundError:
        _print(f"     (not found: {filename})")
        return None
    except RepositoryNotFoundError:
        _err(f"     Repository not found: {repo_id}")
        return None
    except HfHubHTTPError as e:
        _err(f"     HTTP error from Hugging Face: {e}")
        return None
    except OSError as e:
        _err(f"     Network or filesystem error: {e}")
        return None
    except Exception as e:
        _err(f"     Unexpected error: {type(e).__name__}: {e}")
        return None


def fetch_first_available(
    candidates: Sequence[Tuple[str, str, Sequence[str]]],
    cache_dir: Path,
) -> Optional[Tuple[Path, str, str]]:
    for repo_id, repo_type, filenames in candidates:
        _print(f"Checking mirror: {repo_id} ({repo_type})")
        for name in filenames:
            local = try_hf_download(repo_id, repo_type, name, cache_dir)
            if local is not None and local.is_file():
                return local, repo_id, name
    return None


def download_via_hf(out_dir: Path, force: bool, want_trans: bool, want_accounts: bool) -> bool:
    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        _err(
            "ERROR: 'huggingface_hub' is not installed (HF fallback).\n"
            "  Install with:  pip install huggingface_hub\n"
            "  Prefer:        pip install kagglehub  &&  python scripts/download_data.py --source kaggle"
        )
        return False

    cache_dir = out_dir / ".download_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    ok = True

    if want_trans:
        dest = out_dir / TRANS_NAME
        if dest.exists() and not force:
            _print(f"[HF Trans] Using existing file: {dest}")
        else:
            _print("[HF Trans] Downloading from Hugging Face …")
            hit = fetch_first_available(HF_TRANS_CANDIDATES, cache_dir)
            if hit is None:
                _err("[HF Trans] FAILED — no matching file on configured mirrors.")
                ok = False
            else:
                src, repo_id, remote_name = hit
                if "LI-Small" in remote_name:
                    _print(
                        f"WARNING: used {remote_name!r} from {repo_id}; prefer official HI-Small from Kaggle."
                    )
                ok = place_file(src, dest, force=True) and ok

    if want_accounts:
        dest = out_dir / ACCOUNTS_NAME
        if dest.exists() and not force:
            _print(f"[HF Accounts] Using existing file: {dest}")
        else:
            _print("[HF Accounts] Attempting accounts CSV from Hugging Face …")
            hit = fetch_first_available(HF_ACCOUNTS_CANDIDATES, cache_dir)
            if hit is None:
                _err(
                    "[HF Accounts] Not on the HF mirror. Use Kaggle / kagglehub for accounts.\n"
                    f"  Need: {out_dir / ACCOUNTS_NAME}"
                )
                ok = False
            else:
                src, _, _ = hit
                ok = place_file(src, dest, force=True) and ok

    return ok


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    out_dir: Path = args.output_dir.resolve()
    want_trans = not args.accounts_only
    want_accounts = not args.trans_only

    _print("=" * 60)
    _print("TopologyAware_AML_Standalone — HI-Small data download")
    _print("=" * 60)
    _print(f"Package root : {PROJECT_ROOT}")
    _print(f"Output dir   : {out_dir}")
    _print(f"Source mode  : {args.source}")
    _print("")
    _print(f"Primary: Kaggle via kagglehub  ({KAGGLE_DATASET})")
    _print("Docs:     data/instructions.md")
    _print("")

    out_dir.mkdir(parents=True, exist_ok=True)

    # Already complete?
    if not args.force:
        have_t = (out_dir / TRANS_NAME).exists()
        have_a = (out_dir / ACCOUNTS_NAME).exists()
        if (not want_trans or have_t) and (not want_accounts or have_a):
            _print("Required files already present under data/raw/ (use --force to re-download).")
            _print(f"  Trans   : {have_t}  {(out_dir / TRANS_NAME)}")
            _print(f"  Accounts: {have_a}  {(out_dir / ACCOUNTS_NAME)}")
            return 0

    success = False
    if args.source in ("auto", "kaggle"):
        success = download_via_kagglehub(out_dir, args.force, want_trans, want_accounts)
        if not success and args.source == "auto":
            _print("")
            _print("Kaggle path failed or incomplete — trying Hugging Face fallback…")
            success = download_via_hf(out_dir, args.force, want_trans, want_accounts)
    elif args.source == "hf":
        success = download_via_hf(out_dir, args.force, want_trans, want_accounts)

    _print("")
    _print("-" * 60)
    trans_path = out_dir / TRANS_NAME
    accounts_path = out_dir / ACCOUNTS_NAME
    _print(f"Trans present   : {trans_path.exists()}  ({trans_path})")
    _print(f"Accounts present: {accounts_path.exists()}  ({accounts_path})")
    patterns = out_dir / PATTERNS_NAME
    _print(
        f"Patterns present: {patterns.exists()}  "
        f"({'optional' if not patterns.exists() else patterns})"
    )

    if want_trans and not trans_path.exists():
        _err("\nResult: FAILED (transactions missing).")
        _err("  pip install kagglehub && python scripts/download_data.py --source kaggle")
        _err("  Or download manually — see data/instructions.md")
        return 1
    if want_accounts and not accounts_path.exists():
        _err(
            "\nResult: PARTIAL / FAILED (accounts missing).\n"
            "  Transactions may be ready, but entity features need HI-Small_accounts.csv.\n"
            "  Use kagglehub / Kaggle for the full HI-Small bundle."
        )
        return 1

    _print("\nResult: OK — data/raw is ready for the demo and notebooks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
