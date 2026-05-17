"""backend/app/predictors/lgbm_predictor.py — LightGBM 多因子回归预测器"""

import gzip
import json
import logging
import os
import pickle
from datetime import datetime, timedelta, timezone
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


# ── Global LightGBM Predictor ──


class GlobalLightGBMPredictor:
    """Global LightGBM predictor for all products.

    One model with product_id as categorical feature to differentiate products.
    """

    GLOBAL_DIR = None  # Set after importing config

    def __init__(self, db: Optional[Session] = None):
        from app.config import MODELS_DIR
        self.GLOBAL_DIR = os.path.join(MODELS_DIR, "global", "lgbm")

        self.db = db
        self.model = None
        self._label_encoders = {}
        self.product_encoder = {}  # product_id -> encoded_value
        self._metrics = {}
        self._feature_names = []
        self.params = {}

    def collect_global_training_data(self, db: Session) -> dict:
        """Collect training data from all products."""
        from app.models.product import Product

        products = db.query(Product).filter(Product.status == "active").all()
        product_ids = [p.id for p in products]

        logger.info(f"[Global LGBM] 查询到 {len(products)} 个活跃商品")

        # Create product_id encoder
        self.product_encoder = {pid: idx for idx, pid in enumerate(product_ids)}
        le_product = LabelEncoder()
        le_product.fit([str(pid) for pid in product_ids])
        self._label_encoders["product_id"] = le_product

        all_rows = []
        skipped_products = []

        for product in products:
            temp_predictor = LightGBMPredictor(product.id)
            temp_predictor.product_id = product.id
            try:
                records = get_price_history_by_product(db, product.id)
                if len(records) < 6:
                    skipped_products.append(product.id)
                    logger.warning(f"跳过 product_id={product.id}: 数据不足（需>=6条，实际{len(records)}条）")
                    continue

                # Build rows with product_id
                for r in records:
                    row = {
                        "record_date": r.record_date,
                        "purchase_price": r.purchase_price,
                        "market_price": r.market_price or r.purchase_price,
                        "order_quantity": r.order_quantity or 0,
                        "shipping_cost": r.shipping_cost or 0,
                        "payment_days": r.payment_days or 30,
                        "product_id": str(product.id),  # Will be encoded
                    }
                    if r.product and r.product.category:
                        row["category_path"] = r.product.category.name
                    else:
                        row["category_path"] = "unknown"
                    if r.supplier:
                        row["supplier_tier"] = r.supplier.tier or "B"
                    else:
                        row["supplier_tier"] = "B"
                    all_rows.append(row)
            except Exception as e:
                skipped_products.append(product.id)
                logger.warning(f"跳过 product_id={product.id}: {e}")

        if skipped_products:
            logger.info(f"[Global LGBM] 跳过 {len(skipped_products)} 个商品: {skipped_products[:10]}...")

        if not all_rows:
            raise ValueError("没有足够的训练数据")

        df = pd.DataFrame(all_rows)

        # Feature engineering
        df = self._add_time_features(df)
        df = self._add_lag_features(df, "purchase_price")
        df = self._add_ma_features(df, "purchase_price")
        df["price_to_market_ratio"] = df["purchase_price"] / df["market_price"].replace(0, np.nan)
        df["price_to_market_ratio"] = df["price_to_market_ratio"].fillna(1.0)

        # Encode all categoricals including product_id
        for col in ["product_id", "category_path", "supplier_tier"]:
            if col in df.columns:
                if col not in self._label_encoders:
                    le = LabelEncoder()
                    self._label_encoders[col] = le
                le = self._label_encoders[col]
                # Handle unseen values
                seen_classes = set(le.classes_)
                new_vals = set(df[col].astype(str).unique()) - seen_classes
                if new_vals:
                    # Extend encoder
                    le.classes_ = np.append(le.classes_, list(new_vals))
                df[f"{col}_encoded"] = le.transform(df[col].astype(str))

        # Build feature list (include product_id_encoded)
        self._feature_names = [
            "year", "month", "quarter", "month_sin", "month_cos",
            "is_peak_season", "is_low_season",
            "lag_1", "lag_2", "lag_3", "lag_6",
            "ma_3", "ma_6",
            "order_quantity", "shipping_cost", "payment_days",
            "market_price", "price_to_market_ratio",
            "category_encoded", "supplier_tier_encoded",
            "product_id_encoded",  # New feature
        ]
        self._feature_names = [c for c in self._feature_names if c in df.columns]

        logger.info(f"[Global LGBM] 成功收集 {len(df)} 条记录，来自 {len(product_ids) - len(skipped_products)} 个商品")

        return {
            "df": df.dropna().reset_index(drop=True),
            "num_products": len(product_ids),
        }

    def train_global(self, db: Session) -> dict:
        """Train global LightGBM model on all products."""
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("LightGBM not installed")

        from app.config import LGBM_DEFAULT_PARAMS

        logger.info("[Global LGBM] 开始收集训练数据...")

        # Collect data
        data = self.collect_global_training_data(db)
        df = data["df"]
        num_products = data["num_products"]

        logger.info(f"[Global LGBM] 数据收集完成: {len(df)} 条记录, {num_products} 个商品, 特征数: {len(self._feature_names)}")

        X = df[self._feature_names]
        y = df["purchase_price"]

        # Time-based split (approximately)
        split_idx = int(len(df) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        logger.info(f"[Global LGBM] 数据划分: 训练集 {len(X_train)} 条, 测试集 {len(X_test)} 条")

        train_data = lgb.Dataset(X_train, label=y_train)
        valid_data = lgb.Dataset(X_test, label=y_test, reference=train_data)

        params = {**LGBM_DEFAULT_PARAMS, "verbosity": -1}
        logger.info(f"[Global LGBM] 开始训练: n_estimators={params.get('n_estimators')}, learning_rate={params.get('learning_rate')}")
        self.model = lgb.train(
            params,
            train_data,
            valid_sets=[valid_data],
            callbacks=[lgb.early_stopping(10), lgb.log_evaluation(0)],
        )
        self.params = params

        logger.info("[Global LGBM] 训练完成，开始评估...")

        # Evaluate
        y_pred = self.model.predict(X_test)
        self._compute_metrics(y_test.values, y_pred)

        logger.info(f"[Global LGBM] 评估结果: MAE={self._metrics['mae']}, RMSE={self._metrics['rmse']}, MAPE={self._metrics['mape']}%, R2={self._metrics['r2']}")

        # Per-product metrics
        per_product_metrics = {}
        product_id_col = df["product_id_encoded"].iloc[split_idx:]
        unique_products = product_id_col.unique()
        for prod_enc in unique_products:
            mask = product_id_col == prod_enc
            if mask.sum() > 0:
                prod_y_true = y_test.iloc[mask].values if hasattr(y_test, 'iloc') else y_test[mask]
                prod_y_pred = y_pred[mask]
                prod_mae = float(np.mean(np.abs(prod_y_true - prod_y_pred)))
                prod_rmse = float(np.sqrt(np.mean((prod_y_true - prod_y_pred) ** 2)))
                # Find original product_id
                le = self._label_encoders["product_id"]
                product_id_str = le.inverse_transform([prod_enc])[0]
                product_id = int(product_id_str)
                per_product_metrics[str(product_id)] = {
                    "mae": round(prod_mae, 4),
                    "rmse": round(prod_rmse, 4),
                    "samples": int(mask.sum()),
                }

        # Save global model
        logger.info("[Global LGBM] 正在保存模型...")
        self._save_global_model()

        logger.info("[Global LGBM] ========== 全局训练完成 ========== ")

        return {
            "model_type": "lgbm_global",
            "num_products": num_products,
            "total_samples": len(df),
            "metrics": {
                "overall": self._metrics,
                "per_product": per_product_metrics,
            },
        }

    def incremental_update(self, db: Session, epochs: int = 5) -> dict:
        """Incremental update with new data (LightGBM supports warm_start)."""
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("LightGBM not installed")

        from app.models.price_record import PriceRecord
        from app.config import LGBM_DEFAULT_PARAMS

        logger.info("[Global LGBM] ========== 开始增量更新 ========== ")

        # Load existing model
        self._load_global_model()

        # Check for new products
        from app.models.product import Product
        products = db.query(Product).filter(Product.status == "active").all()
        existing_ids = set(self.product_encoder.keys())
        new_products = []

        for p in products:
            if p.id not in existing_ids:
                new_products.append(p.id)
                new_idx = len(self.product_encoder)
                self.product_encoder[p.id] = new_idx

        if new_products:
            logger.info(f"[Incremental LGBM] 发现 {len(new_products)} 个新商品: {new_products[:10]}...")
            # Extend product_id encoder
            le = self._label_encoders["product_id"]
            new_classes = [str(pid) for pid in new_products]
            le.classes_ = np.append(le.classes_, new_classes)

        # Collect all data again (LightGBM needs full data for warm_start)
        logger.info("[Incremental LGBM] 收集训练数据...")
        data = self.collect_global_training_data(db)
        df = data["df"]

        X = df[self._feature_names]
        y = df["purchase_price"]

        logger.info(f"[Incremental LGBM] 数据准备完成: {len(df)} 条记录, epochs={epochs}")

        # Continue training with warm_start
        params = {**LGBM_DEFAULT_PARAMS, "verbosity": -1}
        train_data = lgb.Dataset(X, label=y)

        # Use existing model as starting point
        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=epochs,
            init_model=self.model,  # warm_start
            callbacks=[lgb.log_evaluation(0)],
        )

        # Save updated model
        logger.info("[Incremental LGBM] 正在保存更新后的模型...")
        self._save_global_model(is_incremental=True)

        logger.info("[Incremental LGBM] ========== 增量更新完成 ========== ")

        return {
            "new_products": new_products,
            "total_samples": len(df),
            "epochs": epochs,
        }

    def predict_single(self, db: Session, product_id: int) -> dict:
        """Predict single product using global model."""
        if self.model is None:
            self._load_global_model()

        if product_id not in self.product_encoder:
            raise ValueError(f"商品 {product_id} 不在全局模型训练范围内")

        records = get_price_history_by_product(db, product_id)
        if not records:
            raise ValueError(f"商品 {product_id} 无历史数据")

        last_record = records[-1]
        last_date = last_record.record_date

        # Build future row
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
            "product_id": str(product_id),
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

        # Encode categoricals
        for col in ["product_id", "category_path", "supplier_tier"]:
            if col in df_future.columns and col in self._label_encoders:
                le = self._label_encoders[col]
                val = df_future[col].iloc[0]
                if val not in le.classes_:
                    df_future[f"{col}_encoded"] = 0  # Unknown value
                else:
                    df_future[f"{col}_encoded"] = le.transform([val])[0]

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

    def predict_batch(self, db: Session, product_ids: list[int]) -> list[dict]:
        """Batch predict multiple products."""
        results = []
        for product_id in product_ids:
            try:
                result = self.predict_single(db, product_id)
                result["product_id"] = product_id
                results.append(result)
            except ValueError as e:
                results.append({"product_id": product_id, "error": str(e)})
        return results

    def get_global_status(self) -> dict:
        """Get global model status."""
        import os
        if not os.path.exists(self.GLOBAL_DIR):
            return {"exists": False}

        metadata = self._load_metadata()
        return {
            "exists": True,
            "model_type": "lgbm_global",
            "num_products": metadata.get("num_products", 0),
            "total_samples": metadata.get("total_samples", 0),
            "metrics": metadata.get("metrics", {}),
            "last_training_time": metadata.get("last_training_time"),
            "model_version": metadata.get("model_version"),
        }

    # ── Internal Methods ──

    def _compute_metrics(self, y_true, y_pred) -> dict:
        """Compute MAE, RMSE, MAPE, R2."""
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        mae = float(mean_absolute_error(y_true, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

        mask = y_true != 0
        mape = (
            float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
            if mask.any()
            else 0.0
        )

        r2 = float(r2_score(y_true, y_pred))

        self._metrics = {
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "mape": round(mape, 2),
            "r2": round(r2, 4),
        }
        return self._metrics

    def _add_time_features(self, df: pd.DataFrame, date_col: str = "record_date") -> pd.DataFrame:
        """Add time-based features."""
        dates = pd.to_datetime(df[date_col])
        df["year"] = dates.dt.year
        df["month"] = dates.dt.month
        df["quarter"] = ((dates.dt.month - 1) // 3) + 1
        df["month_sin"] = np.sin(2 * np.pi * dates.dt.month / 12)
        df["month_cos"] = np.cos(2 * np.pi * dates.dt.month / 12)
        df["is_peak_season"] = dates.dt.month.isin([7, 8, 9]).astype(int)
        df["is_low_season"] = dates.dt.month.isin([1, 2, 3]).astype(int)
        return df

    def _add_lag_features(self, df: pd.DataFrame, col: str = "purchase_price", lags: list = None):
        """Add lag features."""
        if lags is None:
            lags = [1, 2, 3, 6]
        # For global data, need to group by product
        if "product_id" in df.columns:
            for lag in lags:
                df[f"lag_{lag}"] = df.groupby("product_id")[col].shift(lag)
        else:
            for lag in lags:
                df[f"lag_{lag}"] = df[col].shift(lag)
        return df

    def _add_ma_features(self, df: pd.DataFrame, col: str = "purchase_price", windows: list = None):
        """Add moving average features."""
        if windows is None:
            windows = [3, 6]
        if "product_id" in df.columns:
            for w in windows:
                df[f"ma_{w}"] = df.groupby("product_id")[col].rolling(w, min_periods=1).mean().reset_index(level=0, drop=True)
        else:
            for w in windows:
                df[f"ma_{w}"] = df[col].rolling(w, min_periods=1).mean()
        return df

    def _save_global_model(self, is_incremental: bool = False):
        """Save global model to disk."""
        import os
        os.makedirs(self.GLOBAL_DIR, exist_ok=True)

        # Save model + encoders
        model_path = os.path.join(self.GLOBAL_DIR, "model.pkl.gz")
        data = {
            "model": self.model,
            "label_encoders": self._label_encoders,
            "product_encoder": self.product_encoder,
            "feature_names": self._feature_names,
            "metrics": self._metrics,
            "params": self.params,
        }
        with open(model_path, "wb") as f:
            f.write(gzip.compress(pickle.dumps(data)))

        # Save metadata
        metadata = {
            "model_type": "lgbm_global",
            "model_version": datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"),
            "num_products": len(self.product_encoder),
            "total_samples": getattr(self, "_total_samples", 0),
            "metrics": self._metrics,
            "feature_names": self._feature_names,
            "last_training_time": datetime.now(timezone.utc).isoformat(),
            "is_incremental": is_incremental,
        }
        meta_path = os.path.join(self.GLOBAL_DIR, "metadata.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        logger.info(f"[Global LGBM] 全局模型已保存至 {self.GLOBAL_DIR}")

    def _load_global_model(self):
        """Load global model from disk."""
        import os
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("LightGBM not installed")

        model_path = os.path.join(self.GLOBAL_DIR, "model.pkl.gz")
        if not os.path.exists(model_path):
            raise FileNotFoundError("全局 LightGBM 模型不存在")

        data = pickle.loads(gzip.decompress(open(model_path, "rb").read()))
        self.model = data["model"]
        self._label_encoders = data["label_encoders"]
        self.product_encoder = data["product_encoder"]
        self._feature_names = data["feature_names"]
        self._metrics = data.get("metrics", {})
        self.params = data.get("params", {})

        logger.info(f"[Global LGBM] 全局模型已加载: {self.GLOBAL_DIR}")

    def _load_metadata(self) -> dict:
        """Load metadata from disk."""
        meta_path = os.path.join(self.GLOBAL_DIR, "metadata.json")
        if not os.path.exists(meta_path):
            return {}
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)