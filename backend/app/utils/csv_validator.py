"""backend/app/utils/csv_validator.py — CSV 批量导入验证管线"""

import csv
import io
import re
from datetime import datetime
from typing import Optional

from sqlalchemy.orm import Session

from app.crud.product import get_product_by_sku, create_product
from app.crud.price_record import get_existing_record
from app.schemas.price_record import PriceRecordCreate
from app.schemas.product import ProductCreate
from app.config import CSV_REQUIRED_COLUMNS, CSV_ALL_COLUMNS


class CSVRowError:
    def __init__(self, row: int, field: str, reason: str):
        self.row = row
        self.field = field
        self.reason = reason

    def to_dict(self):
        return {"row": self.row, "field": self.field, "reason": self.reason}


class CSVImportResult:
    def __init__(self):
        self.total_rows = 0
        self.success_rows = 0
        self.failed_rows = 0
        self.errors: list[CSVRowError] = []
        self.warnings: list[CSVRowError] = []
        self.valid_records: list[PriceRecordCreate] = []

    def to_dict(self):
        return {
            "total_rows": self.total_rows,
            "success_rows": self.success_rows,
            "failed_rows": self.failed_rows,
            "errors": [e.to_dict() for e in self.errors],
            "warnings": [w.to_dict() for w in self.warnings],
        }


_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}(-\d{2})?$")


def validate_csv_content(content: str, db: Session, duplicate_strategy: str = "skip") -> CSVImportResult:
    """
    Validate CSV content and return structured result.

    Args:
        content: Raw CSV text
        db: DB session
        duplicate_strategy: "skip", "overwrite", or "error"
    """
    result = CSVImportResult()
    reader = csv.DictReader(io.StringIO(content))

    # Validate headers
    if not reader.fieldnames:
        result.errors.append(CSVRowError(0, "header", "CSV 文件为空或格式错误"))
        return result

    missing = [c for c in CSV_REQUIRED_COLUMNS if c not in reader.fieldnames]
    if missing:
        result.errors.append(CSVRowError(0, "header", f"缺少必填列: {', '.join(missing)}"))
        return result

    for row_idx, row in enumerate(reader, start=2):
        result.total_rows += 1

        # 1. SKU validation - create product if not exists
        sku = row.get("sku", "").strip()
        product_name = row.get("product_name", "").strip()
        brand = row.get("brand", "").strip() or None
        category_name = row.get("category_name", "").strip() or None

        if not sku:
            result.errors.append(CSVRowError(row_idx, "sku", "SKU 不能为空"))
            result.failed_rows += 1
            continue

        product = get_product_by_sku(db, sku)
        if not product:
            # 自动创建商品
            if not product_name:
                product_name = sku  # 用 SKU 作为默认名称
            prod_create = ProductCreate(name=product_name, sku=sku, brand=brand)
            product = create_product(db, prod_create)
            result.warnings.append(CSVRowError(row_idx, "sku", f"SKU '{sku}' 已自动创建商品"))

        # 2. Date validation
        date_str = row.get("record_date", "").strip()
        if not _DATE_PATTERN.match(date_str):
            result.errors.append(CSVRowError(row_idx, "record_date", f"日期格式无效: '{date_str}'，需要 YYYY-MM"))
            result.failed_rows += 1
            continue
        try:
            parts = date_str.split("-")
            if len(parts) == 2:  # YYYY-MM
                record_date = datetime(int(parts[0]), int(parts[1]), 1).date()
            else:  # YYYY-MM-DD
                record_date = datetime.strptime(date_str, "%Y-%m-%d").date()
        except ValueError:
            result.errors.append(CSVRowError(row_idx, "record_date", "日期值无效"))
            result.failed_rows += 1
            continue

        # 3. purchase_price validation
        try:
            purchase_price = float(row.get("purchase_price", ""))
            if purchase_price <= 0:
                raise ValueError
        except (ValueError, TypeError):
            result.errors.append(CSVRowError(row_idx, "purchase_price", "进价必须为正数"))
            result.failed_rows += 1
            continue

        # 4. Optional numeric fields
        def safe_float(val, default=None):
            try:
                v = float(val)
                return v if v >= 0 else default
            except (ValueError, TypeError):
                return default

        market_price = safe_float(row.get("market_price"))
        order_quantity = safe_float(row.get("order_quantity"), 0)
        shipping_cost = safe_float(row.get("shipping_cost"), 0)

        try:
            payment_days = int(row.get("payment_days", 30))
        except (ValueError, TypeError):
            payment_days = 30

        # 5. Duplicate check
        existing = get_existing_record(db, product.id, record_date)
        if existing and duplicate_strategy == "error":
            result.errors.append(CSVRowError(row_idx, "record_date", f"该商品在 {record_date} 已有记录"))
            result.failed_rows += 1
            continue
        if existing and duplicate_strategy == "skip":
            result.warnings.append(CSVRowError(row_idx, "record_date", f"已存在，已跳过: {record_date}"))
            result.success_rows += 1
            continue

        # Build valid record
        rec = PriceRecordCreate(
            product_id=product.id,
            record_date=record_date,
            purchase_price=purchase_price,
            market_price=market_price,
            order_quantity=order_quantity,
            shipping_cost=shipping_cost,
            payment_days=payment_days,
            notes="CSV导入",
        )
        result.valid_records.append(rec)
        result.success_rows += 1

    return result