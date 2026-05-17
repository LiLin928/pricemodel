"""backend/app/routers/prices.py — /api/prices"""

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from sqlalchemy.orm import Session

from app.database import get_db
from app.crud.price_record import create_price_record, delete_price_record, bulk_create_price_records
from app.crud.product import get_product
from app.schemas.price_record import PriceRecordCreate, PriceRecordOut
from app.schemas import ApiResponse
from app.utils.csv_validator import validate_csv_content

router = APIRouter(prefix="/api/prices", tags=["价格记录"])


@router.post("", response_model=ApiResponse, status_code=201)
def add_price_record(data: PriceRecordCreate, db: Session = Depends(get_db)):
    if not get_product(db, data.product_id):
        raise HTTPException(status_code=404, detail="商品不存在")
    rec = create_price_record(db, data)
    return ApiResponse(message="价格记录添加成功", data=PriceRecordOut.model_validate(rec).model_dump())


@router.post("/batch-import", response_model=ApiResponse)
async def batch_import(file: UploadFile = File(...), db: Session = Depends(get_db)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="请上传 CSV 文件")
    content = (await file.read()).decode("utf-8-sig")
    result = validate_csv_content(content, db)

    if result.valid_records:
        bulk_create_price_records(db, result.valid_records)

    return ApiResponse(
        message=f"导入完成: {result.success_rows} 成功, {result.failed_rows} 失败",
        data=result.to_dict(),
    )


@router.delete("/{record_id}", response_model=ApiResponse)
def delete_record(record_id: int, db: Session = Depends(get_db)):
    if not delete_price_record(db, record_id):
        raise HTTPException(status_code=404, detail="记录不存在")
    return ApiResponse(message="删除成功")