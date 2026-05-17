"""backend/app/models/price_record.py — 价格记录表（核心训练数据）"""

from sqlalchemy import Column, Integer, String, Float, Date, DateTime, ForeignKey, Text
from sqlalchemy.orm import relationship
from datetime import datetime, timezone

from app.database import Base


class PriceRecord(Base):
    __tablename__ = "price_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    product_id = Column(Integer, ForeignKey("products.id"), nullable=False)
    supplier_id = Column(Integer, ForeignKey("suppliers.id"), nullable=True)
    record_date = Column(Date, nullable=False)
    purchase_price = Column(Float, nullable=False)
    market_price = Column(Float, nullable=True)
    order_quantity = Column(Float, nullable=True)
    shipping_cost = Column(Float, nullable=True)
    payment_days = Column(Integer, default=30)
    currency = Column(String(10), default="CNY")
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    product = relationship("Product", back_populates="price_records", lazy="selectin")
    supplier = relationship("Supplier", back_populates="price_records", lazy="selectin")

    def __repr__(self):
        return f"<PriceRecord(id={self.id}, product_id={self.product_id}, date={self.record_date})>"