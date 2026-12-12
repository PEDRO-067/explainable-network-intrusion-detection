# src/config.py
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Project data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR_UNSW = DATA_DIR / "UNSW_NB15" / "raw"
PROCESSED_DATA_DIR_UNSW = DATA_DIR / "UNSW_NB15" / "processed"

# Project artifacts directories
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
ARTIFACTS_UNSW_DIR = ARTIFACTS_DIR / "UNSW_NB15"
UNSW_EXPLORATORY_ANALYSIS_DIR = ARTIFACTS_UNSW_DIR / "exploratory_analysis"
UNSW_ALL_FEATURES_DIR = ARTIFACTS_UNSW_DIR / "all_features"
UNSW_SELECTED_FEATURES_DIR = ARTIFACTS_UNSW_DIR / "selected_features"

# Outputs consumed by later notebooks
UNSW_ALL_FEATURES_MODEL_PATH = UNSW_ALL_FEATURES_DIR / "model" / "hgbc_all_features.joblib"
UNSW_TOP_15_FEATURES_PATH = UNSW_ALL_FEATURES_DIR / "feature_selection" / "top_15_features.csv"

# Project constants
RANDOM_STATE = 42
TARGET_COLUMN = "Label"
