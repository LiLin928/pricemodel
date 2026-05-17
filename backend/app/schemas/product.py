"""backend/app/schemas/product.py"""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, field_validator


class ProductCreate(BaseModel):
    name: str
    sku: Optional[str] = None
    category_id: Optional[int] = None
    brand: Optional[str] = None
    spec: Optional[str] = None
    unit: Optional[str] = "个"
    min_order_qty: Optional[float] = 1
    status: Optional[str] = "active"

    @field_validator("name")
    @classmethod
    def name_not_empty(cls, v):
        if not v.strip():
            raise ValueError("商品名称不能为空")
        return v.strip()


class ProductUpdate(BaseModel):
    name: Optional[str] = None
    sku: Optional[str] = None
    category_id: Optional[int] = None
    brand: Optional[str] = None
    spec: Optional[str] = None
    unit: Optional[str] = None
    min_order_qty: Optional[float] = None
    status: Optional[str] = None


class ProductOut(BaseModel):
    id: int
    name: str
    sku: Optional[str] = None
    category_id: Optional[int] = None
    brand: Optional[str] = None
    spec: Optional[str] = None
    unit: Optional[str] = None
    min_order_qty: Optional[float] = None
    status: Optional[str] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    model_config = {"from_attributes": True}


class ProductListOut(BaseModel):
    id: int
    name: str
    sku: Optional[str] = None
    brand: Optional[str] = None
    category_name: Optional[str] = None
    status: Optional[str] = None
    price_count: Optional[int] = 0
    latest_price: Optional[float] = None

    model_config = {"from_attributes": True}