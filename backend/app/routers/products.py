"""backend/app/routers/products.py — /api/products"""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.database import get_db
from app.crud.product import (
    get_products, get_product, create_product, update_product, delete_product,
)
from app.crud.price_record import get_price_history_by_product
from app.crud.prediction import get_product_predictions
from app.schemas.product import ProductCreate, ProductUpdate, ProductOut, ProductListOut
from app.schemas.price_record import PriceRecordOut
from app.schemas.prediction import PredictionOut
from app.schemas import ApiResponse

router = APIRouter(prefix="/api/products", tags=["商品管理"])


@router.get("", response_model=ApiResponse)
def list_products(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
    search: Optional[str] = None,
    category_id: Optional[int] = None,
    status: Optional[str] = None,
    db: Session = Depends(get_db),
):
    products, total = get_products(db, skip, limit, search, category_id, status)
    items = []
    for p in products:
        latest = p.price_records.first()
        items.append(ProductListOut(
            id=p.id, name=p.name, sku=p.sku, brand=p.brand,
            category_name=p.category.name if p.category else None,
            status=p.status,
            price_count=p.price_records.count(),
            latest_price=latest.purchase_price if latest else None,
        ).model_dump())
    return ApiResponse(data={"items": items, "total": total})


@router.get("/{product_id}", response_model=ApiResponse)
def get_product_detail(product_id: int, db: Session = Depends(get_db)):
    prod = get_product(db, product_id)
    if not prod:
        raise HTTPException(status_code=404, detail="商品不存在")
    return ApiResponse(data=ProductOut.model_validate(prod).model_dump())


@router.post("", response_model=ApiResponse, status_code=201)
def create_prod(data: ProductCreate, db: Session = Depends(get_db)):
    prod = create_product(db, data)
    return ApiResponse(message="商品创建成功", data=ProductOut.model_validate(prod).model_dump())


@router.put("/{product_id}", response_model=ApiResponse)
def update_prod(product_id: int, data: ProductUpdate, db: Session = Depends(get_db)):
    prod = update_product(db, product_id, data)
    if not prod:
        raise HTTPException(status_code=404, detail="商品不存在")
    return ApiResponse(message="商品更新成功", data=ProductOut.model_validate(prod).model_dump())


@router.delete("/{product_id}", response_model=ApiResponse)
def delete_prod(product_id: int, db: Session = Depends(get_db)):
    if not delete_product(db, product_id):
        raise HTTPException(status_code=404, detail="商品不存在")
    return ApiResponse(message="商品删除成功")


@router.get("/{product_id}/prices", response_model=ApiResponse)
def product_prices(product_id: int, db: Session = Depends(get_db)):
    if not get_product(db, product_id):
        raise HTTPException(status_code=404, detail="商品不存在")
    records = get_price_history_by_product(db, product_id)
    items = []
    for r in records:
        items.append(PriceRecordOut(
            id=r.id, product_id=r.product_id, supplier_id=r.supplier_id,
            record_date=r.record_date, purchase_price=r.purchase_price,
            market_price=r.market_price, order_quantity=r.order_quantity,
            shipping_cost=r.shipping_cost, payment_days=r.payment_days,
            currency=r.currency, notes=r.notes, created_at=r.created_at,
            supplier_name=r.supplier.name if r.supplier else None,
            product_name=r.product.name if r.product else None,
        ).model_dump())
    return ApiResponse(data=items)


@router.get("/{product_id}/predictions", response_model=ApiResponse)
def product_predictions(product_id: int, db: Session = Depends(get_db)):
    if not get_product(db, product_id):
        raise HTTPException(status_code=404, detail="商品不存在")
    preds = get_product_predictions(db, product_id)
    items = []
    for p in preds:
        items.append(PredictionOut(
            id=p.id, product_id=p.product_id, predict_date=p.predict_date,
            predicted_price=p.predicted_price, model_type=p.model_type,
            confidence_lower=p.confidence_lower, confidence_upper=p.confidence_upper,
            feature_importance=p.feature_importance, model_version=p.model_version,
            created_at=p.created_at,
            product_name=p.product.name if p.product else None,
        ).model_dump())
    return ApiResponse(data=items)