"""backend/app/routers/categories.py — /api/categories"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.crud.category import (
    get_categories, get_category_tree, get_category,
    create_category, update_category, delete_category,
)
from app.schemas.category import CategoryCreate, CategoryUpdate, CategoryOut, CategoryTree
from app.schemas import ApiResponse

router = APIRouter(prefix="/api/categories", tags=["分类管理"])


@router.get("", response_model=ApiResponse)
def list_categories(db: Session = Depends(get_db)):
    cats = get_categories(db)
    return ApiResponse(data=[CategoryOut.model_validate(c).model_dump() for c in cats])


@router.get("/tree", response_model=ApiResponse)
def category_tree(db: Session = Depends(get_db)):
    cats = get_category_tree(db)
    return ApiResponse(data=[CategoryTree.model_validate(c).model_dump() for c in cats])


@router.post("", response_model=ApiResponse, status_code=201)
def create_cat(data: CategoryCreate, db: Session = Depends(get_db)):
    cat = create_category(db, data)
    return ApiResponse(message="分类创建成功", data=CategoryOut.model_validate(cat).model_dump())


@router.put("/{category_id}", response_model=ApiResponse)
def update_cat(category_id: int, data: CategoryUpdate, db: Session = Depends(get_db)):
    cat = update_category(db, category_id, data)
    if not cat:
        raise HTTPException(status_code=404, detail="分类不存在")
    return ApiResponse(message="分类更新成功", data=CategoryOut.model_validate(cat).model_dump())


@router.delete("/{category_id}", response_model=ApiResponse)
def delete_cat(category_id: int, db: Session = Depends(get_db)):
    if not delete_category(db, category_id):
        raise HTTPException(status_code=404, detail="分类不存在")
    return ApiResponse(message="分类删除成功")