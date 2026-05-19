# Plan 02: 预测引擎 — BasePredictor / Prophet / LightGBM / Transformer

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 实现 4 个预测器核心文件：BasePredictor 抽象基类（模板方法模式）、ProphetPredictor、LightGBMPredictor、TransformerPredictor，包含特征工程、训练、预测、模型序列化

**Architecture:** BasePredictor 定义 `train_and_predict` 模板方法骨架 → 子类实现 `_prepare_data` / `train` / `predict` / `_serialize_model` / `_deserialize_model`。工厂函数 `get_predictor` 统一创建实例。

**Tech Stack:** Prophet 1.3+, LightGBM 4.6+, PyTorch 2.11+, scikit-learn 1.8+, pandas 2.1+

---

## 文件结构

```
backend/app/predictors/
├── __init__.py          # 工厂函数 get_predictor
├── base.py              # BasePredictor 抽象基类
├── prophet_predictor.py # Prophet 预测器
├── lgbm_predictor.py    # LightGBM 预测器
└── transformer_predictor.py  # Transformer 预测器（含 TimeSeriesTransformer 模型）
```

---

### Task 7: BasePredictor 抽象基类（模板方法模式）

**Files:**
- Create: `backend/app/predictors/__init__.py`
- Create: `backend/app/predictors/base.py`

- [ ] **Step 1: 编写 predictors/__init__.py（工厂函数）**

```python
"""backend/app/predictors/__init__.py — 预测器工厂"""

from typing import Optional


def get_predictor(product_id: int, model_type: str, db=None):
    """Factory: create predictor instance by model type."""
    if model_type == "prophet":
        from backend.app.predictors.prophet_predictor import ProphetPredictor
        return ProphetPredictor(product_id, db=db)
    elif model_type == "lgbm":
        from backend.app.predictors.lgbm_predictor import LightGBMPredictor
        return LightGBMPredictor(product_id, db=db)
    elif model_type == "transformer":
        from backend.app.predictors.transformer_predictor import TransformerPredictor
        return TransformerPredictor(product_id, db=db)
    else:
        raise ValueError(f"未知模型类型: {model_type}，可选: prophet, lgbm, transformer")
```

- [ ] **Step 2: 编写 BasePredictor 抽象基类**

```python
"""backend/app/predictors/base.py — 预测器抽象基类（模板方法模式）"""

import json
import logging
import os
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
from sqlalchemy.orm import Session

from backend.app.config import MODELS_DIR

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
```

- [ ] **Step 3: 验证导入**

Run:
```bash
cd /d/4-MyProject/PriceModel
python -c "
from backend.app.predictors.base import BasePredictor
from backend.app.predictors import get_predictor
print('BasePredictor import OK')
print('Factory import OK')
"
```

Expected: `BasePredictor import OK` / `Factory import OK`

- [ ] **Step 4: Commit**

```bash
git add backend/app/predictors/
git commit -m \"feat: add BasePredictor abstract class and predictor factory\"
```

---

### Task 8: ProphetPredictor 实现

**Files:**
- Create: `backend/app/predictors/prophet_predictor.py`

- [ ] **Step 1: 编写 ProphetPredictor**

```python
"""backend/app/predictors/prophet_predictor.py — Prophet 时间序列预测器"""

import json
import logging
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
from sqlalchemy.orm import Session

from backend.app.predictors.base import BasePredictor
from backend.app.crud.price_record import get_price_history_by_product
from backend.app.config import PROPHET_DEFAULT_PARAMS

logger = logging.getLogger(__name__)


class ProphetPredictor(BasePredictor):
    MODEL_TYPE = "prophet"

    def __init__(self, product_id: int, db: Optional[Session] = None):
        super().__init__(product_id, db)

    def _prepare_data(self, db: Session) -> pd.DataFrame:
        records = get_price_history_by_product(db, self.product_id)
        if len(records) < 3:
            raise ValueError(f"数据不足: product_id={self.product_id}, 需要至少 3 条记录")

        df = pd.DataFrame([{
            "ds": r.record_date,
            "y": r.purchase_price,
            "order_quantity": r.order_quantity or 0,
            "market_price": r.market_price or r.purchase_price,
        } for r in records])

        # Add boolean season flag
        df["is_peak"] = pd.to_datetime(df["ds"]).dt.month.isin([7, 8, 9]).astype(int)
        return df.sort_values("ds").reset_index(drop=True)

    def train(self, db: Session, df: pd.DataFrame):
        try:
            from prophet import Prophet
        except ImportError:
            raise ImportError("Prophet not installed. Run: pip install prophet")

        model = Prophet(**PROPHET_DEFAULT_PARAMS)
        model.add_regressor("order_quantity")
        model.add_regressor("market_price")
        model.add_regressor("is_peak")
        model.fit(df)
        self.model = model

        # Compute metrics on training data (in-sample)
        forecast = model.predict(df.drop(columns=["y"]))
        self._compute_metrics(df["y"].values, forecast["yhat"].values)

    def predict(self, db: Session, months: int = 1) -> dict:
        if self.model is None:
            raise RuntimeError("模型未训练，请先调用 train()")

        # Get last date from training data
        records = get_price_history_by_product(db, self.product_id)
        last_date = records[-1].record_date if records else datetime.now()

        # Create future dataframe
        future_dates = pd.DataFrame({
            "ds": pd.date_range(
                start=last_date + timedelta(days=28),
                periods=months,
                freq="MS",
            )
        })

        # Fill regressors with averages from training data
        df_train = self._prepare_data(db)
        avg_order_qty = df_train["order_quantity"].mean()
        avg_market_price = df_train["market_price"].mean()

        future_dates["order_quantity"] = avg_order_qty
        future_dates["market_price"] = avg_market_price
        future_dates["is_peak"] = pd.to_datetime(future_dates["ds"]).dt.month.isin([7, 8, 9]).astype(int)

        forecast = self.model.predict(future_dates)
        row = forecast.iloc[0]

        return {
            "predict_date": row["ds"].strftime("%Y-%m-%d") if hasattr(row["ds"], "strftime") else str(row["ds"]),
            "predicted_price": round(float(row["yhat"]), 2),
            "confidence_lower": round(float(row.get("yhat_lower", row["yhat"])), 2),
            "confidence_upper": round(float(row.get("yhat_upper", row["yhat"])), 2),
        }

    def _serialize_model(self) -> bytes:
        if self.model is None:
            raise RuntimeError("No model to serialize")
        return json.dumps(self.model_to_dict(), ensure_ascii=False).encode("utf-8")

    def _deserialize_model(self, model_data: bytes):
        try:
            from prophet.serialize import model_from_json
        except ImportError:
            raise ImportError("Prophet not installed")
        data = json.loads(model_data.decode("utf-8"))
        self.model = model_from_json(data)

    def model_to_dict(self) -> dict:
        """Convert Prophet model to JSON-serializable dict."""
        from prophet.serialize import model_to_json
        return json.loads(model_to_json(self.model))

    def _get_file_extension(self) -> str:
        return ".json"
```

- [ ] **Step 2: 验证导入（不跑 Prophet 训练）**

Run:
```bash
cd /d/4-MyProject/PriceModel
python -c "
from backend.app.predictors.prophet_predictor import ProphetPredictor
p = ProphetPredictor(1)
print('ProphetPredictor class OK, MODEL_TYPE:', p.MODEL_TYPE)
"
```

Expected: `ProphetPredictor class OK, MODEL_TYPE: prophet`

- [ ] **Step 3: Commit**

```bash
git add backend/app/predictors/prophet_predictor.py
git commit -m \"feat: add ProphetPredictor with time-series forecasting\"
```

---

### Task 9: LightGBMPredictor 实现

**Files:**
- Create: `backend/app/predictors/lgbm_predictor.py`

- [ ] **Step 1: 编写 LightGBMPredictor**

```python
"""backend/app/predictors/lgbm_predictor.py — LightGBM 多因子回归预测器"""

import gzip
import logging
import pickle
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session
from sklearn.preprocessing import LabelEncoder

from backend.app.predictors.base import BasePredictor
from backend.app.crud.price_record import get_price_history_by_product
from backend.app.config import LGBM_DEFAULT_PARAMS

logger = logging.getLogger(__name__)

# Optional dependency
LIGHTGBM_AVAILABLE = False
try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    logger.warning("LightGBM not installed, LightGBMPredictor unavailable")


class LightGBMPredictor(BasePredictor):
    MODEL_TYPE = "lgbm"

    FEATURE_COLUMNS = [
        "year", "month", "quarter", "month_sin", "month_cos",
        "is_peak_season", "is_low_season",
        "lag_1", "lag_2", "lag_3", "lag_6",
        "ma_3", "ma_6",
        "order_quantity", "shipping_cost", "payment_days",
        "market_price", "price_to_market_ratio",
        "category_encoded", "supplier_tier_encoded",
    ]

    def __init__(self, product_id: int, db: Optional[Session] = None):
        super().__init__(product_id, db)
        self._label_encoders = {}
        self._target_scaler = None

    def _prepare_data(self, db: Session) -> pd.DataFrame:
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("LightGBM not installed")

        records = get_price_history_by_product(db, self.product_id)
        if len(records) < 6:
            raise ValueError(f"数据不足: product_id={self.product_id}, 需要至少 6 条记录")

        # Build base DataFrame
        rows = []
        for r in records:
            row = {
                "record_date": r.record_date,
                "purchase_price": r.purchase_price,
                "market_price": r.market_price or r.purchase_price,
                "order_quantity": r.order_quantity or 0,
                "shipping_cost": r.shipping_cost or 0,
                "payment_days": r.payment_days or 30,
            }
            # Enrich with category/supplier info from relationships
            if r.product and r.product.category:
                row["category_path"] = r.product.category.name
            else:
                row["category_path"] = "unknown"
            if r.supplier:
                row["supplier_tier"] = r.supplier.tier or "B"
            else:
                row["supplier_tier"] = "B"
            rows.append(row)

        df = pd.DataFrame(rows)

        # Feature engineering
        df = self._add_time_features(df)
        df = self._add_lag_features(df, "purchase_price")
        df = self._add_ma_features(df, "purchase_price")

        df["price_to_market_ratio"] = df["purchase_price"] / df["market_price"].replace(0, np.nan)
        df["price_to_market_ratio"] = df["price_to_market_ratio"].fillna(1.0)

        # Encode categoricals
        for col in ["category_path", "supplier_tier"]:
            if col in df.columns:
                le = LabelEncoder()
                df[f"{col.split('_')[0]}_encoded"] = le.fit_transform(df[col].astype(str))
                self._label_encoders[col] = le

        self._feature_names = [c for c in self.FEATURE_COLUMNS if c in df.columns]
        return df.dropna().reset_index(drop=True)

    def train(self, db: Session, df: pd.DataFrame):
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("LightGBM not installed")

        X = df[self._feature_names]
        y = df["purchase_price"]

        # Time-based split: first 80% train, last 20% test
        split_idx = int(len(df) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        train_data = lgb.Dataset(X_train, label=y_train)
        valid_data = lgb.Dataset(X_test, label=y_test, reference=train_data)

        params = {**LGBM_DEFAULT_PARAMS, "verbosity": -1}
        self.model = lgb.train(
            params,
            train_data,
            valid_sets=[valid_data],
            callbacks=[lgb.early_stopping(10), lgb.log_evaluation(0)],
        )

        # Compute metrics on test set
        y_pred = self.model.predict(X_test)
        self._compute_metrics(y_test.values, y_pred)

    def predict(self, db: Session, months: int = 1) -> dict:
        if self.model is None:
            raise RuntimeError("模型未训练，请先调用 train()")

        records = get_price_history_by_product(db, self.product_id)
        last_record = records[-1]
        last_date = last_record.record_date

        # Build future row from last record + time features
        import calendar
        next_month = last_date.month + 1
        next_year = last_date.year
        if next_month > 12:
            next_month = 1
            next_year += 1
        _, last_day = calendar.monthrange(next_year, next_month)
        future_date = pd.Timestamp(year=next_year, month=next_month, day=min(last_day, 28))

        row = {
            "record_date": future_date,
            "purchase_price": last_record.purchase_price,
            "market_price": last_record.market_price or last_record.purchase_price,
            "order_quantity": last_record.order_quantity or 0,
            "shipping_cost": last_record.shipping_cost or 0,
            "payment_days": last_record.payment_days or 30,
        }
        if last_record.product and last_record.product.category:
            row["category_path"] = last_record.product.category.name
        else:
            row["category_path"] = "unknown"
        if last_record.supplier:
            row["supplier_tier"] = last_record.supplier.tier or "B"
        else:
            row["supplier_tier"] = "B"

        df_future = pd.DataFrame([row])
        df_future = self._add_time_features(df_future)
        df_future = self._add_lag_features(df_future, "purchase_price")
        df_future = self._add_ma_features(df_future, "purchase_price")
        df_future["price_to_market_ratio"] = df_future["purchase_price"] / df_future["market_price"].replace(0, np.nan)
        df_future["price_to_market_ratio"] = df_future["price_to_market_ratio"].fillna(1.0)

        if "category_path" in df_future.columns and "category_path" in self._label_encoders:
            le = self._label_encoders["category_path"]
            seen = set(le.classes_)
            val = df_future["category_path"].iloc[0]
            df_future["category_encoded"] = le.transform([val])[0] if val in seen else 0
        if "supplier_tier" in df_future.columns and "supplier_tier" in self._label_encoders:
            le = self._label_encoders["supplier_tier"]
            seen = set(le.classes_)
            val = df_future["supplier_tier"].iloc[0]
            df_future["supplier_tier_encoded"] = le.transform([val])[0] if val in seen else 0

        X_future = df_future[self._feature_names]
        predicted = float(self.model.predict(X_future)[0])

        # Feature importance
        importance = {}
        if hasattr(self.model, "feature_importance"):
            imp_values = self.model.feature_importance(importance_type="gain")
            for name, val in zip(self._feature_names, imp_values):
                if val > 0:
                    importance[name] = round(float(val), 4)

        return {
            "predict_date": future_date.strftime("%Y-%m-%d"),
            "predicted_price": round(predicted, 2),
            "confidence_lower": round(predicted * 0.9, 2),
            "confidence_upper": round(predicted * 1.1, 2),
            "feature_importance": importance,
        }

    def _serialize_model(self) -> bytes:
        if self.model is None:
            raise RuntimeError("No model to serialize")
        data = {
            "model": self.model,
            "label_encoders": self._label_encoders,
            "feature_names": self._feature_names,
            "metrics": self._metrics,
        }
        return gzip.compress(pickle.dumps(data))

    def _deserialize_model(self, model_data: bytes):
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("LightGBM not installed")
        data = pickle.loads(gzip.decompress(model_data))
        self.model = data["model"]
        self._label_encoders = data["label_encoders"]
        self._feature_names = data["feature_names"]
        self._metrics = data.get("metrics", {})

    def _get_file_extension(self) -> str:
        return ".pkl.gz"
```

- [ ] **Step 2: 验证导入**

Run:
```bash
cd /d/4-MyProject/PriceModel
python -c "
from backend.app.predictors.lgbm_predictor import LightGBMPredictor, LIGHTGBM_AVAILABLE
p = LightGBMPredictor(1)
print('LightGBMPredictor class OK, MODEL_TYPE:', p.MODEL_TYPE)
print('LightGBM available:', LIGHTGBM_AVAILABLE)
"
```

Expected: `LightGBMPredictor class OK, MODEL_TYPE: lgbm`

- [ ] **Step 3: Commit**

```bash
git add backend/app/predictors/lgbm_predictor.py
git commit -m \"feat: add LightGBMPredictor with multi-factor regression\"
```

---

### Task 10: TransformerPredictor + TimeSeriesTransformer 实现

**Files:**
- Create: `backend/app/predictors/transformer_predictor.py`

- [ ] **Step 1: 编写 TransformerPredictor（含 PyTorch 模型）**

```python
"""backend/app/predictors/transformer_predictor.py — Transformer 深度学习预测器"""

import json
import logging
import os
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session
from sklearn.preprocessing import StandardScaler

from backend.app.predictors.base import BasePredictor
from backend.app.crud.price_record import get_price_history_by_product
from backend.app.config import TRANSFORMER_DEFAULT_PARAMS, MODELS_DIR

logger = logging.getLogger(__name__)

# Optional dependency
PYTORCH_AVAILABLE = False
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    PYTORCH_AVAILABLE = True
except ImportError:
    logger.warning("PyTorch not installed, TransformerPredictor unavailable")


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for time series."""

    def __init__(self, d_model: int, max_len: int = 100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1), :]


class TimeSeriesTransformer(nn.Module):
    """Encoder-only Transformer for time-series prediction.

    Input: (batch, seq_len, input_dim)
    Output: (batch, 1) — predicted next value
    """

    def __init__(self, input_dim: int, d_model: int = 64, nhead: int = 4, num_layers: int = 3):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers

        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.fc = nn.Linear(d_model, 1)

    def forward(self, x):
        x = self.input_proj(x)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        # Use last timestep output
        x = x[:, -1, :]
        return self.fc(x).squeeze(-1)

    def save_to_pth(self, path: str):
        """Save model as .pth with architecture config."""
        torch.save(
            {
                "model_state_dict": self.state_dict(),
                "input_dim": self.input_dim,
                "d_model": self.d_model,
                "nhead": self.nhead,
                "num_layers": self.num_layers,
            },
            path,
        )

    @classmethod
    def load_from_pth(cls, path: str):
        """Load model from .pth checkpoint."""
        checkpoint = torch.load(path, map_location="cpu")
        model = cls(
            input_dim=checkpoint["input_dim"],
            d_model=checkpoint["d_model"],
            nhead=checkpoint["nhead"],
            num_layers=checkpoint["num_layers"],
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        return model


class TransformerPredictor(BasePredictor):
    """Transformer predictor supporting pre-train → fine-tune two-stage."""

    MODEL_TYPE = "transformer"

    def __init__(self, product_id: int, db: Optional[Session] = None):
        super().__init__(product_id, db)
        self.params = TRANSFORMER_DEFAULT_PARAMS
        self.scaler = StandardScaler()
        self._feature_dim = None

    def _prepare_data(self, db: Session) -> pd.DataFrame:
        records = get_price_history_by_product(db, self.product_id)
        if len(records) < self.params["seq_len"] + 1:
            raise ValueError(
                f"数据不足: product_id={self.product_id}, "
                f"需要至少 {self.params['seq_len'] + 1} 条记录"
            )

        df = pd.DataFrame([{
            "record_date": r.record_date,
            "purchase_price": r.purchase_price,
            "market_price": r.market_price or r.purchase_price,
            "order_quantity": r.order_quantity or 0,
            "shipping_cost": r.shipping_cost or 0,
        } for r in records])

        df = self._add_time_features(df)
        df = self._add_lag_features(df, "purchase_price", lags=[1, 2, 3])
        df = self._add_ma_features(df, "purchase_price", windows=[3])

        return df.dropna().reset_index(drop=True)

    def _df_to_sequences(self, df: pd.DataFrame):
        """Convert DataFrame to sliding window sequences."""
        feature_cols = [c for c in df.columns if c not in ("record_date", "purchase_price")]
        self._feature_names = feature_cols

        values = df[feature_cols].values.astype(np.float64)
        targets = df["purchase_price"].values.astype(np.float64)

        # Scale features
        values_scaled = self.scaler.fit_transform(values)

        seq_len = self.params["seq_len"]
        X, y = [], []
        for i in range(len(values_scaled) - seq_len):
            X.append(values_scaled[i : i + seq_len])
            y.append(targets[i + seq_len])

        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

    def _build_model(self):
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch not installed")
        return TimeSeriesTransformer(
            input_dim=self._feature_dim,
            d_model=self.params["d_model"],
            nhead=self.params["nhead"],
            num_layers=self.params["num_layers"],
        )

    def train(self, db: Session, df: pd.DataFrame):
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch not installed. Run: pip install torch")

        X, y = self._df_to_sequences(df)
        self._feature_dim = X.shape[2]

        # Time-based split
        split = int(len(X) * 0.8)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

        model = self._build_model()
        optimizer = optim.Adam(model.parameters(), lr=self.params["learning_rate"])
        loss_fn = nn.MSELoss()

        train_dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

        epochs = self.params["finetune_epochs"]
        for epoch in range(epochs):
            model.train()
            total_loss = 0
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                output = model(batch_X)
                loss = loss_fn(output, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            if (epoch + 1) % 20 == 0:
                logger.info(f"[Transformer] Epoch {epoch+1}/{epochs}, loss={total_loss:.4f}")

        self.model = model

        # Evaluate
        model.eval()
        with torch.no_grad():
            y_pred = model(torch.from_numpy(X_test)).numpy()
        self._compute_metrics(y_test, y_pred)

    def predict(self, db: Session, months: int = 1) -> dict:
        if self.model is None:
            raise RuntimeError("模型未训练，请先调用 train()")

        df = self._prepare_data(db)
        X, _ = self._df_to_sequences(df)

        self.model.eval()
        with torch.no_grad():
            last_seq = torch.from_numpy(X[-1:]).float()
            predicted = float(self.model(last_seq).numpy()[0])

        return {
            "predict_date": (datetime.now() + timedelta(days=30)).strftime("%Y-%m-%d"),
            "predicted_price": round(predicted, 2),
            "confidence_lower": round(predicted * 0.85, 2),
            "confidence_upper": round(predicted * 1.15, 2),
        }

    def _serialize_model(self) -> bytes:
        if self.model is None:
            raise RuntimeError("No model to serialize")
        import io
        buffer = io.BytesIO()
        self.model.save_to_pth(buffer)
        buffer.seek(0)

        # Also serialize scaler and metadata
        import pickle
        scaler_data = pickle.dumps(self.scaler)
        meta = json.dumps({
            "feature_names": self._feature_names,
            "metrics": self._metrics,
            "feature_dim": self._feature_dim,
        }).encode()

        # Combine: len(scaler_data):scaler_data:meta:model_bytes
        result = bytearray()
        result.extend(f"{len(scaler_data)}:".encode())
        result.extend(scaler_data)
        result.extend(b":")
        result.extend(meta)
        result.extend(b":")
        result.extend(buffer.read())
        return bytes(result)

    def _deserialize_model(self, model_data: bytes):
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch not installed")

        import io
        import pickle

        # Parse: len(scaler_data):scaler_data:meta:model_bytes
        parts = model_data.split(b":", 2)
        scaler_len = int(parts[0].decode())
        self.scaler = pickle.loads(parts[1][:scaler_len])
        meta = json.loads(parts[1][scaler_len + 1 :].split(b":", 1)[1].decode())
        model_bytes = b":".join(parts[1][scaler_len + 1 :].split(b":", 1)[1:])

        self._feature_names = meta["feature_names"]
        self._metrics = meta.get("metrics", {})
        self._feature_dim = meta["feature_dim"]

        buffer = io.BytesIO(model_bytes)
        self.model = TimeSeriesTransformer.load_from_pth(buffer)

    def _get_file_extension(self) -> str:
        return ".pth"

    # ── Pre-train / Fine-tune API ──

    @classmethod
    def pretrain(cls, db: Session, product_ids: list[int] = None):
        """Pre-train on all products' data."""
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch not installed")

        from backend.app.models.product import Product

        products = db.query(Product).filter(Product.status == "active").all()
        if product_ids:
            products = [p for p in products if p.id in product_ids]

        all_X, all_y = [], []
        predictor = cls(0)
        for prod in products:
            predictor.product_id = prod.id
            try:
                df = predictor._prepare_data(db)
                X, y = predictor._df_to_sequences(df)
                all_X.append(X)
                all_y.append(y)
            except (ValueError, Exception) as e:
                logger.warning(f"跳过 product_id={prod.id}: {e}")

        if not all_X:
            raise ValueError("没有足够的训练数据")

        X_all = np.concatenate(all_X, axis=0)
        y_all = np.concatenate(all_y, axis=0)
        predictor._feature_dim = X_all.shape[2]

        model = predictor._build_model()
        optimizer = optim.Adam(model.parameters(), lr=predictor.params["learning_rate"])
        loss_fn = nn.MSELoss()

        dataset = TensorDataset(torch.from_numpy(X_all), torch.from_numpy(y_all))
        loader = DataLoader(dataset, batch_size=32, shuffle=True)

        epochs = predictor.params["pretrain_epochs"]
        for epoch in range(epochs):
            model.train()
            total_loss = 0
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                output = model(batch_X)
                loss = loss_fn(output, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            if (epoch + 1) % 50 == 0:
                logger.info(f"[Pre-train] Epoch {epoch+1}/{epochs}, loss={total_loss:.4f}")

        # Save pre-trained model
        save_dir = os.path.join(MODELS_DIR, "pretrained", "transformer")
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, "base_model.pth")
        model.save_to_pth(path)
        logger.info(f"[Pre-train] 预训练模型已保存至 {path}")
        return path

    def load_pretrained(self, path: str = None):
        """Load pre-trained model for fine-tuning."""
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch not installed")
        if path is None:
            path = os.path.join(MODELS_DIR, "pretrained", "transformer", "base_model.pth")
        if not os.path.exists(path):
            raise FileNotFoundError(f"预训练模型不存在: {path}")
        self.model = TimeSeriesTransformer.load_from_pth(path)
        self.is_trained = True
        logger.info(f"[Transformer] 预训练模型已加载: {path}")
```

- [ ] **Step 2: 验证导入**

Run:
```bash
cd /d/4-MyProject/PriceModel
python -c "
from backend.app.predictors.transformer_predictor import (
    TransformerPredictor, TimeSeriesTransformer, PYTORCH_AVAILABLE
)
p = TransformerPredictor(1)
print('TransformerPredictor class OK, MODEL_TYPE:', p.MODEL_TYPE)
print('PyTorch available:', PYTORCH_AVAILABLE)
"
```

Expected: `TransformerPredictor class OK, MODEL_TYPE: transformer`

- [ ] **Step 3: Commit**

```bash
git add backend/app/predictors/transformer_predictor.py
git commit -m \"feat: add TransformerPredictor with pre-train/fine-tune support\"
```
