"""backend/app/crud/product.py"""

from sqlalchemy.orm import Session
from sqlalchemy import or_
from typing import Optional

from app.models.product import Product
from app.models.price_record import PriceRecord
from app.schemas.product import ProductCreate, ProductUpdate


def get_products(
    db: Session,
    skip: int = 0,
    limit: int = 100,
    search: Optional[str] = None,
    category_id: Optional[int] = None,
    status: Optional[str] = None,
) -> tuple[list[Product], int]:
    query = db.query(Product)
    if search:
        query = query.filter(
            or_(Product.name.ilike(f"%{search}%"), Product.sku.ilike(f"%{search}%"))
        )
    if category_id:
        query = query.filter(Product.category_id == category_id)
    if status:
        query = query.filter(Product.status == status)
    total = query.count()
    products = query.order_by(Product.updated_at.desc()).offset(skip).limit(limit).all()
    return products, total


def get_product(db: Session, product_id: int) -> Optional[Product]:
    return db.query(Product).filter(Product.id == product_id).first()


def get_product_by_sku(db: Session, sku: str) -> Optional[Product]:
    return db.query(Product).filter(Product.sku == sku).first()


def create_product(db: Session, data: ProductCreate) -> Product:
    prod = Product(**data.model_dump())
    db.add(prod)
    db.commit()
    db.refresh(prod)
    return prod


def update_product(db: Session, product_id: int, data: ProductUpdate) -> Optional[Product]:
    prod = get_product(db, product_id)
    if not prod:
        return None
    update_data = data.model_dump(exclude_unset=True)
    for key, val in update_data.items():
        setattr(prod, key, val)
    db.commit()
    db.refresh(prod)
    return prod


def delete_product(db: Session, product_id: int) -> bool:
    prod = get_product(db, product_id)
    if not prod:
        return False
    db.delete(prod)
    db.commit()
    return True