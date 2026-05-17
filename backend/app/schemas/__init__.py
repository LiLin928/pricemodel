"""backend/app/schemas/__init__.py — 通用响应模型"""

from pydantic import BaseModel
from typing import Optional, Any


class ApiResponse(BaseModel):
    success: bool = True
    message: str = "ok"
    data: Optional[Any] = None