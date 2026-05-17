"""backend/app/crud/price_record.py"""

from sqlalchemy.orm import Session
from sqlalchemy import and_
from typing import Optional
from datetime import date

from app.models.price_record import PriceRecord
from app.schemas.price_record import PriceRecordCreate


def get_price_records(
    db: Session,
    product_id: Optional[int] = None,
    skip: int = 0,
    limit: int = 200,
) -> list[PriceRecord]:
    query = db.query(PriceRecord)
    if product_id:
        query = query.filter(PriceRecord.product_id == product_id)
    return query.order_by(PriceRecord.record_date.desc()).offset(skip).limit(limit).all()


def get_price_history_by_product(db: Session, product_id: int) -> list[PriceRecord]:
    return (
        db.query(PriceRecord)
        .filter(PriceRecord.product_id == product_id)
        .order_by(PriceRecord.record_date.asc())
        .all()
    )


def create_price_record(db: Session, data: PriceRecordCreate) -> PriceRecord:
    rec = PriceRecord(**data.model_dump())
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return rec


def get_existing_record(db: Session, product_id: int, record_date: date) -> Optional[PriceRecord]:
    return (
        db.query(PriceRecord)
        .filter(
            and_(PriceRecord.product_id == product_id, PriceRecord.record_date == record_date)
        )
        .first()
    )


def bulk_create_price_records(db: Session, records: list[PriceRecordCreate]) -> list[PriceRecord]:
    """Bulk insert, returns created records."""
    instances = [PriceRecord(**r.model_dump()) for r in records]
    for inst in instances:
        db.add(inst)
    db.commit()
    for inst in instances:
        db.refresh(inst)
    return instances


def delete_price_record(db: Session, record_id: int) -> bool:
    rec = db.query(PriceRecord).filter(PriceRecord.id == record_id).first()
    if not rec:
        return False
    db.delete(rec)
    db.commit()
    return True