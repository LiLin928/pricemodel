"""backend/app/models/prediction.py — 预测结果表"""

from sqlalchemy import Column, Integer, String, Float, Date, DateTime, ForeignKey, Text
from sqlalchemy.orm import relationship
from datetime import datetime, timezone

from app.database import Base


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    product_id = Column(Integer, ForeignKey("products.id"), nullable=False)
    predict_date = Column(Date, nullable=False)
    predicted_price = Column(Float, nullable=False)
    model_type = Column(String(20), nullable=False)
    confidence_lower = Column(Float, nullable=True)
    confidence_upper = Column(Float, nullable=True)
    feature_importance = Column(Text, nullable=True)  # JSON string
    model_version = Column(String(50), nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    product = relationship("Product", back_populates="predictions", lazy="selectin")

    def __repr__(self):
        return f"<Prediction(id={self.id}, product_id={self.product_id}, model={self.model_type})>"