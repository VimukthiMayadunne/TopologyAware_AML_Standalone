"""
Package-level config API for TopologyAware_AML_Standalone.

Re-exports settings so application code can use either::

    from config import MODEL_PATH, FEATURE_COLS, DEFAULT_THRESHOLD
    from config.settings import MODEL_REGISTRY, get_model_entry
"""

from config.settings import (  # noqa: F401
    PROJECT_ROOT,
    MODEL_DIR,
    DATA_DIR,
    DATA_RAW,
    DATA_SAMPLE,
    NOTEBOOKS_DIR,
    DOCS_DIR,
    APP_DIR,
    SRC_DIR,
    RAW_TRANS_PATH,
    ACCOUNTS_PATH,
    SAMPLE_TRANS_PATH,
    SAMPLE_ACCOUNTS_PATH,
    FEATURE_COLS,
    DEFAULT_THRESHOLD,
    THRESHOLD_F1_OPT_CHAMPION,
    THRESHOLD_HIGH_PRECISION,
    MODEL_REGISTRY,
    ACTIVE_MODEL_KEY,
    MODEL_PATH,
    get_model_entry,
    resolve_model_paths,
    package_paths_summary,
)

__all__ = [
    "PROJECT_ROOT",
    "MODEL_DIR",
    "DATA_DIR",
    "DATA_RAW",
    "DATA_SAMPLE",
    "NOTEBOOKS_DIR",
    "DOCS_DIR",
    "APP_DIR",
    "SRC_DIR",
    "RAW_TRANS_PATH",
    "ACCOUNTS_PATH",
    "SAMPLE_TRANS_PATH",
    "SAMPLE_ACCOUNTS_PATH",
    "FEATURE_COLS",
    "DEFAULT_THRESHOLD",
    "THRESHOLD_F1_OPT_CHAMPION",
    "THRESHOLD_HIGH_PRECISION",
    "MODEL_REGISTRY",
    "ACTIVE_MODEL_KEY",
    "MODEL_PATH",
    "get_model_entry",
    "resolve_model_paths",
    "package_paths_summary",
]
