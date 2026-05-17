"""backend/app/models/product.py — 商品表"""

from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey
from sqlalchemy.orm import relationship
from datetime import datetime, timezone

from app.database import Base


class Product(Base):
    __tablename__ = "products"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(100), nullable=False)
    sku = Column(String(50), unique=True, nullable=True)
    category_id = Column(Integer, ForeignKey("categories.id"), nullable=True)
    brand = Column(String(100), nullable=True)
    spec = Column(String(200), nullable=True)
    unit = Column(String(20), default="个")
    min_order_qty = Column(Float, default=1)
    status = Column(String(10), default="active")
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))

    category = relationship("Category", back_populates="products", lazy="selectin")
    price_records = relationship("PriceRecord", back_populates="product", lazy="dynamic",
                                  order_by="PriceRecord.record_date.desc()")
    predictions = relationship("Prediction", back_populates="product", lazy="dynamic")

    def __repr__(self):
        return f"<Product(id={self.id}, name={self.name}, sku={self.sku})>"