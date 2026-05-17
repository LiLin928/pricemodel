"""backend/app/schemas/prediction.py"""

from datetime import date, datetime
from typing import Optional

from pydantic import BaseModel


class PredictionOut(BaseModel):
    id: int
    product_id: int
    predict_date: date
    predicted_price: float
    model_type: str
    confidence_lower: Optional[float] = None
    confidence_upper: Optional[float] = None
    feature_importance: Optional[str] = None
    model_version: Optional[str] = None
    created_at: Optional[datetime] = None
    product_name: Optional[str] = None

    model_config = {"from_attributes": True}


class PredictRequest(BaseModel):
    product_id: int
    model_type: str  # "prophet", "lgbm", "transformer"
    months: Optional[int] = 1


class MultiPredictRequest(BaseModel):
    product_id: int
    model_types: Optional[list[str]] = ["prophet", "lgbm", "transformer"]
    months: Optional[int] = 1