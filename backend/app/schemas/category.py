"""backend/app/schemas/category.py"""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, field_validator


class CategoryCreate(BaseModel):
    name: str
    parent_id: Optional[int] = None
    level: Optional[int] = 1

    @field_validator("name")
    @classmethod
    def name_not_empty(cls, v):
        if not v.strip():
            raise ValueError("分类名称不能为空")
        return v.strip()


class CategoryUpdate(BaseModel):
    name: Optional[str] = None
    parent_id: Optional[int] = None
    level: Optional[int] = None


class CategoryOut(BaseModel):
    id: int
    name: str
    parent_id: Optional[int] = None
    level: int
    created_at: Optional[datetime] = None

    model_config = {"from_attributes": True}


class CategoryTree(CategoryOut):
    children: list["CategoryTree"] = []