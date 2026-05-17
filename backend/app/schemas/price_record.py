"""backend/app/schemas/price_record.py"""

from datetime import date, datetime
from typing import Optional

from pydantic import BaseModel, field_validator


class PriceRecordCreate(BaseModel):
    product_id: int
    supplier_id: Optional[int] = None
    record_date: date
    purchase_price: float
    market_price: Optional[float] = None
    order_quantity: Optional[float] = None
    shipping_cost: Optional[float] = None
    payment_days: Optional[int] = 30
    currency: Optional[str] = "CNY"
    notes: Optional[str] = None

    @field_validator("purchase_price")
    @classmethod
    def price_positive(cls, v):
        if v <= 0:
            raise ValueError("进价必须大于 0")
        return v

    @field_validator("order_quantity")
    @classmethod
    def qty_non_negative(cls, v):
        if v is not None and v < 0:
            raise ValueError("订单数量不能为负")
        return v


class PriceRecordOut(BaseModel):
    id: int
    product_id: int
    supplier_id: Optional[int] = None
    record_date: date
    purchase_price: float
    market_price: Optional[float] = None
    order_quantity: Optional[float] = None
    shipping_cost: Optional[float] = None
    payment_days: Optional[int] = None
    currency: Optional[str] = None
    notes: Optional[str] = None
    created_at: Optional[datetime] = None
    supplier_name: Optional[str] = None
    product_name: Optional[str] = None

    model_config = {"from_attributes": True}