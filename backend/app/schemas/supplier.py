"""backend/app/schemas/supplier.py"""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, field_validator


class SupplierCreate(BaseModel):
    name: str
    region: Optional[str] = None
    tier: Optional[str] = "B"
    contact: Optional[str] = None

    @field_validator("name")
    @classmethod
    def name_not_empty(cls, v):
        if not v.strip():
            raise ValueError("供应商名称不能为空")
        return v.strip()

    @field_validator("tier")
    @classmethod
    def validate_tier(cls, v):
        if v and v.upper() not in ("A", "B", "C"):
            raise ValueError("等级必须为 A/B/C")
        return v.upper() if v else "B"


class SupplierUpdate(BaseModel):
    name: Optional[str] = None
    region: Optional[str] = None
    tier: Optional[str] = None
    contact: Optional[str] = None


class SupplierOut(BaseModel):
    id: int
    name: str
    region: Optional[str] = None
    tier: Optional[str] = None
    contact: Optional[str] = None
    created_at: Optional[datetime] = None

    model_config = {"from_attributes": True}