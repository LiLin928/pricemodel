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

from app.predictors.base import BasePredictor
from app.crud.price_record import get_price_history_by_product
from app.config import LGBM_DEFAULT_PARAMS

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