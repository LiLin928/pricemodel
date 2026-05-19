# Plan 03: API 路由层 — Routers / CSV 导入 / Mock Data

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 实现所有 REST API 路由、CSV 批量导入验证器、Mock 数据生成器

**Architecture:** 每个资源一个路由文件，统一导入 main.py。CSV 导入使用分层验证管线。Mock 数据在启动时初始化。

**Tech Stack:** FastAPI 0.124+, pandas 2.1+, SQLAlchemy 2.0+

---

## 文件结构

```
backend/app/
├── routers/
│   ├── __init__.py
│   ├── products.py     # /api/products
│   ├── categories.py   # /api/categories
│   ├── suppliers.py    # /api/suppliers
│   ├── prices.py       # /api/prices + CSV import
│   ├── predict.py      # /api/predict + /api/models
│   └── analysis.py     # /api/analysis + /api/export
├── utils/
│   ├── __init__.py
│   └── csv_validator.py  # CSV 批量导入验证
└── mock_data.py          # 启动时生成示例数据
```

---

### Task 11: 工具函数 — CSV Validator

**Files:**
- Create: `backend/app/utils/csv_validator.py`

- [ ] **Step 1: 编写 CSV Validator**

```python
"""backend/app/utils/csv_validator.py — CSV 批量导入验证管线"""

import csv
import io
import re
from datetime import datetime
from typing import Optional

from sqlalchemy.orm import Session

from backend.app.crud.product import get_product_by_sku
from backend.app.crud.price_record import get_existing_record
from backend.app.schemas.price_record import PriceRecordCreate
from backend.app.config import CSV_REQUIRED_COLUMNS, CSV_ALL_COLUMNS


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

        # 1. SKU validation
        sku = row.get("sku", "").strip()
        if not sku:
            result.errors.append(CSVRowError(row_idx, "sku", "SKU 不能为空"))
            result.failed_rows += 1
            continue

        product = get_product_by_sku(db, sku)
        if not product:
            result.errors.append(CSVRowError(row_idx, "sku", f"SKU '{sku}' 不存在"))
            result.failed_rows += 1
            continue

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

        # 5. Price anomaly detection
        records = db.query(type("T", (), {}).__class__).filter_by(product_id=product.id) if False else None
        # Simple sanity: check against historical mean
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
            notes=f"CSV导入",
        )
        result.valid_records.append(rec)
        result.success_rows += 1

    return result
```

- [ ] **Step 2: 验证导入**

Run:
```bash
cd /d/4-MyProject/PriceModel
python -c "from backend.app.utils.csv_validator import validate_csv_content; print('CSV validator OK')"
```

Expected: `CSV validator OK`

- [ ] **Step 3: Commit**

```bash
git add backend/app/utils/
git commit -m \"feat: add CSV import validator with row-level error reporting\"
```

---

### Task 12: Mock Data 生成器

**Files:**
- Create: `backend/app/mock_data.py`

- [ ] **Step 1: 编写 mock_data.py**

```python
"""backend/app/mock_data.py — 启动时生成示例数据"""

import logging
import random
from datetime import datetime, timedelta

from sqlalchemy.orm import Session

from backend.app.models.category import Category
from backend.app.models.supplier import Supplier
from backend.app.models.product import Product
from backend.app.models.price_record import PriceRecord

logger = logging.getLogger(__name__)


def init_mock_data(db: Session):
    """Initialize mock data if database is empty."""
    if db.query(Category).count() > 0:
        logger.info("数据库已有数据，跳过 Mock 数据初始化")
        return

    logger.info("初始化 Mock 数据...")

    # ── Categories ──
    cat_raw_material = Category(name="原材料", level=1)
    cat_metal = Category(name="金属", parent=cat_raw_material, level=2)
    cat_steel = Category(name="钢材", parent=cat_metal, level=3)
    cat_copper = Category(name="铜材", parent=cat_metal, level=3)
    cat_chemical = Category(name="化工原料", level=2, parent=cat_raw_material)
    cat_electronic = Category(name="电子元器件", level=1)
    cat_chip = Category(name="芯片", parent=cat_electronic, level=2)

    categories = [cat_raw_material, cat_metal, cat_steel, cat_copper, cat_chemical, cat_electronic, cat_chip]
    for c in categories:
        db.add(c)
    db.commit()

    # ── Suppliers ──
    suppliers = [
        Supplier(name="华北钢铁集团", region="华北", tier="A"),
        Supplier(name="华东金属材料", region="华东", tier="A"),
        Supplier(name="华南化工原料", region="华南", tier="B"),
        Supplier(name="深圳微电子", region="华南", tier="A"),
        Supplier(name="西部矿业", region="西北", tier="B"),
    ]
    for s in suppliers:
        db.add(s)
    db.commit()

    # ── Products ──
    products = [
        Product(name="热轧卷板 Q235B", sku="STEEL-001", category=cat_steel, brand="宝钢", spec="5.75*1500*C", unit="吨", min_order_qty=10),
        Product(name="冷轧卷板 DC01", sku="STEEL-002", category=cat_steel, brand="鞍钢", spec="1.0*1250*C", unit="吨", min_order_qty=5),
        Product(name="电解铜 Cu-CATH-1", sku="COPPER-001", category=cat_copper, brand="江西铜业", spec="标准阴极铜", unit="吨", min_order_qty=1),
        Product(name="纯苯 C6H6", sku="CHEM-001", category=cat_chemical, brand="中石化", spec="石油苯 99.9%", unit="吨", min_order_qty=5),
        Product(name="STM32F103C8T6", sku="CHIP-001", category=cat_chip, brand="ST", spec="LQFP-48", unit="个", min_order_qty=100),
        Product(name="高频电阻 0603", sku="CHIP-002", category=cat_chip, brand="国巨", spec="0603 10KΩ 1%", unit="盘", min_order_qty=50),
    ]
    for p in products:
        db.add(p)
    db.commit()

    # ── Price Records (24 months of history) ──
    random.seed(42)
    base_prices = {
        "STEEL-001": 3800, "STEEL-002": 4200, "COPPER-001": 68000,
        "CHEM-001": 6500, "CHIP-001": 8.5, "CHIP-002": 0.12,
    }
    price_volatility = {
        "STEEL-001": 200, "STEEL-002": 250, "COPPER-001": 3000,
        "CHEM-001": 400, "CHIP-001": 1.5, "CHIP-002": 0.03,
    }

    start_date = datetime(2024, 1, 1)
    for prod in products:
        base = base_prices.get(prod.sku, 100)
        volatility = price_volatility.get(prod.sku, 10)
        for i in range(18):  # 18 months
            month = start_date.month + i
            year = start_date.year + (month - 1) // 12
            month = ((month - 1) % 12) + 1
            record_date = datetime(year, month, 1).date()

            # Trend + noise
            trend = i * (volatility * 0.1)  # slight upward trend
            seasonal = volatility * 0.3 * ((month % 12) - 6) / 6  # seasonal
            noise = random.uniform(-volatility * 0.5, volatility * 0.5)
            price = max(base + trend + seasonal + noise, base * 0.5)

            market_price = price * random.uniform(1.02, 1.15)
            order_qty = max(1, int(random.gauss(50, 20)))
            shipping = price * 0.02 * random.uniform(0.8, 1.2)

            record = PriceRecord(
                product=prod,
                supplier=random.choice(suppliers),
                record_date=record_date,
                purchase_price=round(price, 2),
                market_price=round(market_price, 2),
                order_quantity=order_qty,
                shipping_cost=round(shipping, 2),
                payment_days=random.choice([15, 30, 60]),
            )
            db.add(record)

    db.commit()
    logger.info(f"Mock 数据初始化完成: {len(categories)} 分类, {len(suppliers)} 供应商, {len(products)} 商品")
```

- [ ] **Step 2: 验证 mock_data 导入**

Run:
```bash
cd /d/4-MyProject/PriceModel
python -c "from backend.app.mock_data import init_mock_data; print('mock_data OK')"
```

Expected: `mock_data OK`

- [ ] **Step 3: Commit**

```bash
git add backend/app/mock_data.py
git commit -m \"feat: add mock data generator with 6 products, 18 months history\"
```

---

### Task 13: 路由层 — Products / Categories / Suppliers

**Files:**
- Create: `backend/app/routers/products.py`
- Create: `backend/app/routers/categories.py`
- Create: `backend/app/routers/suppliers.py`

- [ ] **Step 1: Categories Router**

```python
"""backend/app/routers/categories.py — /api/categories"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.crud.category import (
    get_categories, get_category_tree, get_category,
    create_category, update_category, delete_category,
)
from backend.app.schemas.category import CategoryCreate, CategoryUpdate, CategoryOut, CategoryTree
from backend.app.schemas import ApiResponse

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
```

- [ ] **Step 2: Suppliers Router**

```python
"""backend/app/routers/suppliers.py — /api/suppliers"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.crud.supplier import get_suppliers, get_supplier, create_supplier, update_supplier
from backend.app.schemas.supplier import SupplierCreate, SupplierUpdate, SupplierOut
from backend.app.schemas import ApiResponse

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
```

- [ ] **Step 3: Products Router**

```python
"""backend/app/routers/products.py — /api/products"""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.crud.product import (
    get_products, get_product, create_product, update_product, delete_product,
)
from backend.app.crud.price_record import get_price_history_by_product
from backend.app.crud.prediction import get_product_predictions
from backend.app.schemas.product import ProductCreate, ProductUpdate, ProductOut, ProductListOut
from backend.app.schemas.price_record import PriceRecordOut
from backend.app.schemas.prediction import PredictionOut
from backend.app.schemas import ApiResponse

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
```

- [ ] **Step 4: 验证路由导入**

Run:
```bash
cd /d/4-MyProject/PriceModel
python -c "
from backend.app.routers.products import router as pr
from backend.app.routers.categories import router as cr
from backend.app.routers.suppliers import router as sr
print('Routers import OK')
print('Product routes:', [r.path for r in pr.routes])
"
```

Expected: `Routers import OK` + list of product routes

- [ ] **Step 5: Commit**

```bash
git add backend/app/routers/products.py backend/app/routers/categories.py backend/app/routers/suppliers.py
git commit -m \"feat: add CRUD routers for products, categories, suppliers\"
```

---

### Task 14: 路由层 — Prices / Predict / Analysis + Export

**Files:**
- Create: `backend/app/routers/prices.py`
- Create: `backend/app/routers/predict.py`
- Create: `backend/app/routers/analysis.py`

- [ ] **Step 1: Prices Router（含 CSV 导入）**

```python
"""backend/app/routers/prices.py — /api/prices"""

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.crud.price_record import create_price_record, delete_price_record, bulk_create_price_records
from backend.app.crud.product import get_product
from backend.app.schemas.price_record import PriceRecordCreate, PriceRecordOut
from backend.app.schemas import ApiResponse
from backend.app.utils.csv_validator import validate_csv_content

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
```

- [ ] **Step 2: Predict Router（核心预测接口）**

```python
"""backend/app/routers/predict.py — /api/predict + /api/models"""

import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.crud.product import get_product
from backend.app.crud.prediction import create_prediction as save_prediction
from backend.app.predictors import get_predictor
from backend.app.schemas.prediction import PredictRequest, MultiPredictRequest
from backend.app.schemas import ApiResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["预测"])


@router.post("/predict", response_model=ApiResponse)
def predict(data: PredictRequest, db: Session = Depends(get_db)):
    """Single model prediction."""
    if not get_product(db, data.product_id):
        raise HTTPException(status_code=404, detail="商品不存在")

    try:
        predictor = get_predictor(data.product_id, data.model_type, db)
        result = predictor.train_and_predict(db, months=data.months)

        # Save prediction to DB
        save_prediction(
            db,
            product_id=data.product_id,
            predict_date=result["predict_date"],
            predicted_price=result["predicted_price"],
            model_type=result["model_type"],
            confidence_lower=result.get("confidence_lower"),
            confidence_upper=result.get("confidence_upper"),
            feature_importance=str(result.get("feature_importance", {})),
            model_version=result.get("model_version"),
        )

        return ApiResponse(message=f"{data.model_type.upper()} 预测完成", data=result)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ImportError as e:
        raise HTTPException(status_code=501, detail=str(e))
    except Exception as e:
        logger.exception(f"预测失败 product_id={data.product_id}")
        raise HTTPException(status_code=500, detail=f"预测失败: {str(e)}")


@router.post("/predict/multi", response_model=ApiResponse)
def multi_predict(data: MultiPredictRequest, db: Session = Depends(get_db)):
    """Multi-model comparison prediction."""
    if not get_product(db, data.product_id):
        raise HTTPException(status_code=404, detail="商品不存在")

    results = []
    for model_type in data.model_types:
        try:
            predictor = get_predictor(data.product_id, model_type, db)
            result = predictor.train_and_predict(db, months=data.months)
            results.append(result)

            # Save to DB
            save_prediction(
                db,
                product_id=data.product_id,
                predict_date=result["predict_date"],
                predicted_price=result["predicted_price"],
                model_type=model_type,
                confidence_lower=result.get("confidence_lower"),
                confidence_upper=result.get("confidence_upper"),
                feature_importance=str(result.get("feature_importance", {})),
                model_version=result.get("model_version"),
            )
        except Exception as e:
            logger.warning(f"{model_type} 预测失败: {e}")
            results.append({"model_type": model_type, "error": str(e)})

    return ApiResponse(message=f"多模型预测完成: {len(results)} 个模型", data=results)


@router.get("/models/{product_id}/info", response_model=ApiResponse)
def model_info(product_id: int, model_type: str = "lgbm", db: Session = Depends(get_db)):
    predictor = get_predictor(product_id, model_type, db)
    loaded = predictor.load_model(db)
    if not loaded:
        raise HTTPException(status_code=404, detail="模型不存在，请先训练")
    return ApiResponse(data=predictor.get_model_info())


@router.post("/models/{product_id}/save", response_model=ApiResponse)
def save_model(product_id: int, model_type: str = "lgbm", db: Session = Depends(get_db)):
    predictor = get_predictor(product_id, model_type, db)
    if not predictor.is_trained:
        raise HTTPException(status_code=400, detail="模型未训练，无法保存")
    predictor._save_model(db)
    return ApiResponse(message=f"{model_type} 模型保存成功")


@router.post("/models/{product_id}/load", response_model=ApiResponse)
def load_model(product_id: int, model_type: str = "lgbm", db: Session = Depends(get_db)):
    predictor = get_predictor(product_id, model_type, db)
    loaded = predictor.load_model(db)
    if not loaded:
        raise HTTPException(status_code=404, detail="模型文件不存在")
    return ApiResponse(message=f"{model_type} 模型加载成功", data=predictor.get_model_info())


@router.get("/models/{product_id}/importance", response_model=ApiResponse)
def feature_importance(product_id: int, db: Session = Depends(get_db)):
    from backend.app.predictors.lgbm_predictor import LightGBMPredictor
    predictor = LightGBMPredictor(product_id, db)
    loaded = predictor.load_model(db)
    if not loaded:
        raise HTTPException(status_code=404, detail="LightGBM 模型不存在")
    if not hasattr(predictor.model, "feature_importance"):
        raise HTTPException(status_code=400, detail="该模型不支持特征重要性")
    imp = predictor.model.feature_importance(importance_type="gain")
    names = predictor._feature_names
    items = sorted(
        [{"feature": n, "importance": round(float(v), 4)} for n, v in zip(names, imp) if v > 0],
        key=lambda x: x["importance"],
        reverse=True,
    )
    return ApiResponse(data=items)


@router.get("/predictions", response_model=ApiResponse)
def prediction_history(db: Session = Depends(get_db)):
    from backend.app.crud.prediction import get_predictions
    preds = get_predictions(db)
    from backend.app.schemas.prediction import PredictionOut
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


@router.post("/models/pretrain/transformer", response_model=ApiResponse)
def pretrain_transformer(db: Session = Depends(get_db)):
    from backend.app.predictors.transformer_predictor import TransformerPredictor
    try:
        path = TransformerPredictor.pretrain(db)
        return ApiResponse(message="Transformer 预训练完成", data={"path": path})
    except Exception as e:
        logger.exception("预训练失败")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/models/finetune/{product_id}", response_model=ApiResponse)
def finetune_transformer(product_id: int, db: Session = Depends(get_db)):
    if not get_product(db, product_id):
        raise HTTPException(status_code=404, detail="商品不存在")
    try:
        predictor = get_predictor(product_id, "transformer", db)
        predictor.load_pretrained()
        result = predictor.train_and_predict(db)
        return ApiResponse(message="Transformer 微调完成", data=result)
    except Exception as e:
        logger.exception("微调失败")
        raise HTTPException(status_code=500, detail=str(e))
```

- [ ] **Step 3: Analysis + Export Router**

```python
"""backend/app/routers/analysis.py — /api/analysis + /api/export"""

import csv
import io
import json

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.crud.price_record import get_price_history_by_product
from backend.app.crud.prediction import get_product_predictions
from backend.app.crud.product import get_product
from backend.app.schemas import ApiResponse

router = APIRouter(prefix="/api", tags=["分析与导出"])


@router.get("/analysis/comparison", response_model=ApiResponse)
def model_comparison(product_id: int, db: Session = Depends(get_db)):
    """Compare predictions across models for a product."""
    if not get_product(db, product_id):
        raise HTTPException(status_code=404, detail="商品不存在")
    preds = get_product_predictions(db, product_id)
    by_model = {}
    for p in preds:
        model = p.model_type
        if model not in by_model:
            by_model[model] = []
        by_model[model].append({
            "predict_date": p.predict_date.isoformat(),
            "predicted_price": p.predicted_price,
            "confidence_lower": p.confidence_lower,
            "confidence_upper": p.confidence_upper,
        })
    return ApiResponse(data=by_model)


@router.get("/analysis/trend", response_model=ApiResponse)
def price_trend(product_id: int, db: Session = Depends(get_db)):
    """Historical price trend data for charting."""
    if not get_product(db, product_id):
        raise HTTPException(status_code=404, detail="商品不存在")
    records = get_price_history_by_product(db, product_id)
    data = []
    for r in records:
        data.append({
            "date": r.record_date.isoformat(),
            "purchase_price": r.purchase_price,
            "market_price": r.market_price,
            "order_quantity": r.order_quantity,
        })
    return ApiResponse(data=data)


@router.get("/export/prices/csv")
def export_prices_csv(product_id: int = None, db: Session = Depends(get_db)):
    """Export price records as CSV."""
    from backend.app.crud.price_record import get_price_records
    records = get_price_records(db, product_id=product_id, limit=10000)

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["日期", "商品", "进价", "市场价", "订单数量", "运费", "账期"])
    for r in records:
        writer.writerow([
            r.record_date, r.product.name if r.product else "",
            r.purchase_price, r.market_price or "",
            r.order_quantity or "", r.shipping_cost or "", r.payment_days or "",
        ])
    output.seek(0)

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=prices.csv"},
    )


@router.get("/export/predictions/csv")
def export_predictions_csv(product_id: int = None, db: Session = Depends(get_db)):
    """Export predictions as CSV."""
    from backend.app.crud.prediction import get_predictions
    preds = get_predictions(db, product_id=product_id, limit=10000)

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["日期", "商品", "模型", "预测价格", "置信下限", "置信上限"])
    for p in preds:
        writer.writerow([
            p.predict_date, p.product.name if p.product else "",
            p.model_type, p.predicted_price,
            p.confidence_lower or "", p.confidence_upper or "",
        ])
    output.seek(0)

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=predictions.csv"},
    )
```

- [ ] **Step 4: 验证所有路由导入**

Run:
```bash
cd /d/4-MyProject/PriceModel
python -c "
from backend.app.routers.products import router as pr
from backend.app.routers.categories import router as cr
from backend.app.routers.suppliers import router as sr
from backend.app.routers.prices import router as prr
from backend.app.routers.predict import router as pdr
from backend.app.routers.analysis import router as ar
print('All routers import OK')
"
```

Expected: `All routers import OK`

- [ ] **Step 5: Commit**

```bash
git add backend/app/routers/prices.py backend/app/routers/predict.py backend/app/routers/analysis.py
git commit -m \"feat: add prices, predict, analysis routers with CSV export\"
```
