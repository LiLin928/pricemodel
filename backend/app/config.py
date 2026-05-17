"""
backend/app/config.py

Unified configuration for PriceModel V2.
All paths, DB URL, and model parameters are centralized here.
"""

import os
from pathlib import Path

# Project root: backend/
BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent

# Data directories
DATA_DIR = BACKEND_DIR / "data"
MODELS_DIR = BACKEND_DIR / "models_storage"
LOGS_DIR = BACKEND_DIR / "logs"
EXPORTS_DIR = PROJECT_ROOT / "exports"

# Ensure directories exist
for d in [DATA_DIR, MODELS_DIR, LOGS_DIR, EXPORTS_DIR]:
    os.makedirs(d, exist_ok=True)

# Database
DATABASE_URL = f"sqlite:///{DATA_DIR / 'pricemodel.db'}"

# CORS
CORS_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]

# Model defaults
PROPHET_DEFAULT_PARAMS = {
    "seasonality_mode": "multiplicative",
    "yearly_seasonality": True,
    "weekly_seasonality": False,
    "daily_seasonality": False,
}

LGBM_DEFAULT_PARAMS = {
    "n_estimators": 150,
    "num_leaves": 31,
    "learning_rate": 0.05,
    "random_state": 42,
}

TRANSFORMER_DEFAULT_PARAMS = {
    "d_model": 64,
    "nhead": 4,
    "num_layers": 3,
    "seq_len": 12,
    "embedding_dim": 32,  # Product embedding dimension for global model
    "pretrain_epochs": 50,  # 减少预训练轮次，加速训练
    "finetune_epochs": 30,  # 减少微调轮次
    "learning_rate": 0.001,
}

# Global Transformer storage path
GLOBAL_TRANSFORMER_DIR = MODELS_DIR / "global" / "transformer"

# CSV import
CSV_REQUIRED_COLUMNS = ["sku", "record_date", "purchase_price"]
CSV_ALL_COLUMNS = [
    "sku", "product_name", "brand", "category_name",
    "record_date", "purchase_price", "market_price",
    "order_quantity", "shipping_cost", "payment_days", "supplier_name",
]

# Logging
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_MAX_BYTES = 10 * 1024 * 1024  # 10 MB
LOG_BACKUP_COUNT = 30

# Evaluation metrics threshold
MAPE_WARN_THRESHOLD = 20.0  # MAPE > 20% triggers warning
R2_MIN_THRESHOLD = 0.5  # R2 < 0.5 suggests poor model