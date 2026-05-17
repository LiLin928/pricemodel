"""backend/app/routers/suppliers.py — /api/suppliers"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.crud.supplier import get_suppliers, get_supplier, create_supplier, update_supplier
from app.schemas.supplier import SupplierCreate, SupplierUpdate, SupplierOut
from app.schemas import ApiResponse

router = APIRouter(prefix="/api/suppliers", tags=["供应商管理"])


@router.get("", response_model=ApiResponse)
def list_suppliers(db: Session = Depends(get_db)):
    sups = get_suppliers(db)
    return ApiResponse(data=[SupplierOut.model_validate(s).model_dump() for s in sups])


@router.post("", response_model=ApiResponse, status_code=201)
def create_sup(data: SupplierCreate, db: Session = Depends(get_db)):
    sup = create_supplier(db, data)
    return ApiResponse(message="供应商创建成功", data=SupplierOut.model_validate(sup).model_dump())


@router.put("/{supplier_id}", response_model=ApiResponse)
def update_sup(supplier_id: int, data: SupplierUpdate, db: Session = Depends(get_db)):
    sup = update_supplier(db, supplier_id, data)
    if not sup:
        raise HTTPException(status_code=404, detail="供应商不存在")
    return ApiResponse(message="供应商更新成功", data=SupplierOut.model_validate(sup).model_dump())