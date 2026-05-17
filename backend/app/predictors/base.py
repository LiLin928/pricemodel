"""backend/app/predictors/base.py — 预测器抽象基类（模板方法模式）"""

import json
import logging
import os
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
from sqlalchemy.orm import Session

from app.config import MODELS_DIR

logger = logging.getLogger(__name__)


class BasePredictor(ABC):
    """Abstract base predictor using Template Method pattern."""

    MODEL_TYPE = "base"

    def __init__(self, product_id: int, db: Optional[Session] = None):
        self.product_id = product_id
        self.db = db
        self.is_trained = False
        self.model = None
        self._metrics = {}
        self._feature_names = []

    # ── Template Method ──

    def train_and_predict(self, db: Session, months: int = 1) -> dict:
        """Template method: prepare → train → predict → save → return result."""
        logger.info(f"[{self.MODEL_TYPE}] 开始训练 product_id={self.product_id}")

        # 1. Prepare data
        df = self._prepare_data(db)

        # 2. Train
        self.train(db, df)
        self.is_trained = True
        self._save_model(db)

        # 3. Predict
        result = self.predict(db, months=months)
        result["model_type"] = self.MODEL_TYPE
        result["model_version"] = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

        logger.info(f"[{self.MODEL_TYPE}] 预测完成: {result}")
        return result

    # ── Abstract Methods (subclasses must implement) ──

    @abstractmethod
    def _prepare_data(self, db: Session) -> pd.DataFrame:
        """Fetch & prepare training data from DB. Returns DataFrame."""
        ...

    @abstractmethod
    def train(self, db: Session, df: pd.DataFrame):
        """Train the model on prepared DataFrame."""
        ...

    @abstractmethod
    def predict(self, db: Session, months: int = 1) -> dict:
        """Make prediction. Returns dict with predicted_price, confidence_lower, confidence_upper."""
        ...

    @abstractmethod
    def _serialize_model(self) -> bytes:
        """Serialize model to bytes for saving."""
        ...

    @abstractmethod
    def _deserialize_model(self, model_data: bytes):
        """Deserialize model from bytes."""
        ...

    # ── Model Persistence ──

    def _get_model_dir(self) -> str:
        path = os.path.join(MODELS_DIR, str(self.product_id), self.MODEL_TYPE)
        os.makedirs(path, exist_ok=True)
        return path

    def _save_model(self, db: Session):
        """Save serialized model + metadata to disk."""
        model_dir = self._get_model_dir()

        # Save model file
        model_bytes = self._serialize_model()
        ext = self._get_file_extension()
        model_path = os.path.join(model_dir, f"model{ext}")
        with open(model_path, "wb") as f:
            f.write(model_bytes)

        # Save metadata
        metadata = {
            "model_type": self.MODEL_TYPE,
            "product_id": self.product_id,
            "model_version": datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"),
            "metrics": self._metrics,
            "feature_names": self._feature_names,
            "is_trained": self.is_trained,
        }
        meta_path = os.path.join(model_dir, "metadata.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        logger.info(f"[{self.MODEL_TYPE}] 模型已保存至 {model_dir}")

    def load_model(self, db: Session) -> bool:
        """Load serialized model from disk. Returns True if loaded."""
        model_dir = self._get_model_dir()
        ext = self._get_file_extension()
        model_path = os.path.join(model_dir, f"model{ext}")
        meta_path = os.path.join(model_dir, "metadata.json")

        if not os.path.exists(model_path) or not os.path.exists(meta_path):
            logger.warning(f"[{self.MODEL_TYPE}] 模型文件不存在: {model_dir}")
            return False

        with open(model_path, "rb") as f:
            model_bytes = f.read()
        self._deserialize_model(model_bytes)

        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        self._metrics = metadata.get("metrics", {})
        self._feature_names = metadata.get("feature_names", [])
        self.is_trained = True

        logger.info(f"[{self.MODEL_TYPE}] 模型已加载: {model_dir}")
        return True

    def get_model_info(self) -> dict:
        """Return model metadata and status."""
        return {
            "product_id": self.product_id,
            "model_type": self.MODEL_TYPE,
            "is_trained": self.is_trained,
            "metrics": self._metrics,
            "feature_names": self._feature_names,
        }

    def _get_file_extension(self) -> str:
        """Subclasses override for custom extension."""
        return ".bin"

    # ── Metrics ──

    def _compute_metrics(self, y_true, y_pred) -> dict:
        """Compute MAE, RMSE, MAPE, R2."""
        import numpy as np
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        mae = float(mean_absolute_error(y_true, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

        # MAPE: avoid division by zero
        mask = y_true != 0
        mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100) if mask.any() else 0.0

        r2 = float(r2_score(y_true, y_pred))

        self._metrics = {
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "mape": round(mape, 2),
            "r2": round(r2, 4),
            "train_samples": int(len(y_true)),
        }
        return self._metrics

    # ── Feature Engineering Helpers ──

    @staticmethod
    def _add_time_features(df: pd.DataFrame, date_col: str = "record_date") -> pd.DataFrame:
        """Add time-based features: year, month, quarter, sin/cos, peak/low season."""
        import numpy as np

        dates = pd.to_datetime(df[date_col])
        df["year"] = dates.dt.year
        df["month"] = dates.dt.month
        df["quarter"] = ((dates.dt.month - 1) // 3) + 1
        df["month_sin"] = np.sin(2 * np.pi * dates.dt.month / 12)
        df["month_cos"] = np.cos(2 * np.pi * dates.dt.month / 12)
        df["is_peak_season"] = dates.dt.month.isin([7, 8, 9]).astype(int)
        df["is_low_season"] = dates.dt.month.isin([1, 2, 3]).astype(int)
        return df

    @staticmethod
    def _add_lag_features(df: pd.DataFrame, col: str = "purchase_price", lags: list = None):
        """Add lag features for time series."""
        if lags is None:
            lags = [1, 2, 3, 6]
        for lag in lags:
            df[f"lag_{lag}"] = df[col].shift(lag)
        return df

    @staticmethod
    def _add_ma_features(df: pd.DataFrame, col: str = "purchase_price", windows: list = None):
        """Add moving average features."""
        if windows is None:
            windows = [3, 6]
        for w in windows:
            df[f"ma_{w}"] = df[col].rolling(w, min_periods=1).mean()
        return df