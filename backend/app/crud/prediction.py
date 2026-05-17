"""backend/app/crud/prediction.py"""

from sqlalchemy.orm import Session
from typing import Optional

from app.models.prediction import Prediction


def get_predictions(
    db: Session,
    product_id: Optional[int] = None,
    model_type: Optional[str] = None,
    skip: int = 0,
    limit: int = 100,
) -> list[Prediction]:
    query = db.query(Prediction)
    if product_id:
        query = query.filter(Prediction.product_id == product_id)
    if model_type:
        query = query.filter(Prediction.model_type == model_type)
    return query.order_by(Prediction.created_at.desc()).offset(skip).limit(limit).all()


def create_prediction(
    db: Session,
    product_id: int,
    predict_date,
    predicted_price: float,
    model_type: str,
    confidence_lower: Optional[float] = None,
    confidence_upper: Optional[float] = None,
    feature_importance: Optional[str] = None,
    model_version: Optional[str] = None,
) -> Prediction:
    pred = Prediction(
        product_id=product_id,
        predict_date=predict_date,
        predicted_price=predicted_price,
        model_type=model_type,
        confidence_lower=confidence_lower,
        confidence_upper=confidence_upper,
        feature_importance=feature_importance,
        model_version=model_version,
    )
    db.add(pred)
    db.commit()
    db.refresh(pred)
    return pred


def get_product_predictions(db: Session, product_id: int) -> list[Prediction]:
    return (
        db.query(Prediction)
        .filter(Prediction.product_id == product_id)
        .order_by(Prediction.predict_date.asc())
        .all()
    )