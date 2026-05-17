"""backend/app/crud/category.py"""

from sqlalchemy.orm import Session
from sqlalchemy import select
from typing import Optional

from app.models.category import Category
from app.schemas.category import CategoryCreate, CategoryUpdate


def get_categories(db: Session) -> list[Category]:
    return db.query(Category).order_by(Category.level, Category.name).all()


def get_category_tree(db: Session) -> list[Category]:
    """Return top-level categories with children eagerly loaded."""
    return db.query(Category).filter(Category.parent_id.is_(None)).order_by(Category.name).all()


def get_category(db: Session, category_id: int) -> Optional[Category]:
    return db.query(Category).filter(Category.id == category_id).first()


def create_category(db: Session, data: CategoryCreate) -> Category:
    cat = Category(name=data.name, parent_id=data.parent_id, level=data.level)
    db.add(cat)
    db.commit()
    db.refresh(cat)
    return cat


def update_category(db: Session, category_id: int, data: CategoryUpdate) -> Optional[Category]:
    cat = get_category(db, category_id)
    if not cat:
        return None
    update_data = data.model_dump(exclude_unset=True)
    for key, val in update_data.items():
        setattr(cat, key, val)
    db.commit()
    db.refresh(cat)
    return cat


def delete_category(db: Session, category_id: int) -> bool:
    cat = get_category(db, category_id)
    if not cat:
        return False
    db.delete(cat)
    db.commit()
    return True