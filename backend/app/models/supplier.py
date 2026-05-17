"""backend/app/models/supplier.py — 供应商表"""

from sqlalchemy import Column, Integer, String, DateTime
from sqlalchemy.orm import relationship
from datetime import datetime, timezone

from app.database import Base


class Supplier(Base):
    __tablename__ = "suppliers"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(100), nullable=False)
    region = Column(String(50), nullable=True)
    tier = Column(String(10), default="B")
    contact = Column(String(100), nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    price_records = relationship("PriceRecord", back_populates="supplier", lazy="dynamic")

    def __repr__(self):
        return f"<Supplier(id={self.id}, name={self.name}, tier={self.tier})>"