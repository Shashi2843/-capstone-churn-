"""
Configuration and constants
"""
import os

# Paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
INFERENCE_DATA_DIR = os.path.join(DATA_DIR, 'inference')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
REPORTS_DIR = os.path.join(PROJECT_ROOT, 'reports')
NOTEBOOKS_DIR = os.path.join(PROJECT_ROOT, 'notebooks')

# Data files
RAW_DATA_FILE = os.path.join(RAW_DATA_DIR, 'WA_Fn-UseC_-Telco-Customer-Churn.csv')
TRAIN_DATA_FILE = os.path.join(PROCESSED_DATA_DIR, 'train.parquet')
VALID_DATA_FILE = os.path.join(PROCESSED_DATA_DIR, 'valid.parquet')
TEST_DATA_FILE = os.path.join(PROCESSED_DATA_DIR, 'test.parquet')

# Model files
MODEL_FILE = os.path.join(MODELS_DIR, 'churn_xgb.joblib')
PIPELINE_FILE = os.path.join(MODELS_DIR, 'preprocessing_pipeline.joblib')

# Data split ratios
TRAIN_RATIO = 0.70
VALID_RATIO = 0.15
TEST_RATIO = 0.15

# Model hyperparameters
XGB_PARAMS = {
    'max_depth': 5,
    'learning_rate': 0.1,
    'n_estimators': 100,
    'random_state': 42,
    'n_jobs': -1,
}

# Random seed
RANDOM_SEED = 42
