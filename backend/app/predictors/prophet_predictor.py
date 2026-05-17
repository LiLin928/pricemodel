"""backend/app/predictors/prophet_predictor.py — Prophet 时间序列预测器"""

import json
import logging
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
from sqlalchemy.orm import Session

from app.predictors.base import BasePredictor
from app.crud.price_record import get_price_history_by_product
from app.config import PROPHET_DEFAULT_PARAMS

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
        # model_from_json expects a JSON string, not a dict
        json_str = model_data.decode("utf-8")
        self.model = model_from_json(json_str)

    def model_to_dict(self) -> dict:
        """Convert Prophet model to JSON-serializable dict."""
        from prophet.serialize import model_to_json
        return json.loads(model_to_json(self.model))

    def _get_file_extension(self) -> str:
        return ".json"