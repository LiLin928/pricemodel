# Plan 01: 后端核心层 — Config / Database / Models / Schemas / CRUD

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 搭建 FastAPI 后端基础架构，包含配置、数据库连接、5 个 ORM 模型、Pydantic 验证模型、CRUD 操作层

**Architecture:** 分层结构：Config → Database Engine → ORM Models → Pydantic Schemas → CRUD Repository。每个模块独立文件，清晰依赖链。

**Tech Stack:** FastAPI 0.124+, SQLAlchemy 2.0+, SQLite (WAL), Pydantic 2.5+

---

## 文件结构

```
backend/
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── database.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── category.py
│   │   ├── supplier.py
│   │   ├── product.py
│   │   ├── price_record.py
│   │   └── prediction.py
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── category.py
│   │   ├── supplier.py
│   │   ├── product.py
│   │   ├── price_record.py
│   │   └── prediction.py
│   └── crud/
│       ├── __init__.py
│       ├── category.py
│       ├── supplier.py
│       ├── product.py
│       ├── price_record.py
│       └── prediction.py
```

---

### Task 1: 创建项目目录结构和 `__init__.py`

**Files:**
- Create: `backend/__init__.py`
- Create: `backend/app/__init__.py`
- Create: `backend/app/models/__init__.py`
- Create: `backend/app/schemas/__init__.py`
- Create: `backend/app/crud/__init__.py`
- Create: `backend/data/.gitkeep`
- Create: `backend/models_storage/.gitkeep`
- Create: `backend/logs/.gitkeep`

- [ ] **Step 1: 创建目录结构**

Run:
```bash
cd /d/4-MyProject/PriceModel
mkdir -p backend/app/models backend/app/schemas backend/app/crud backend/app/routers backend/app/predictors backend/app/utils backend/data backend/models_storage backend/logs frontend/src/api frontend/src/components frontend/src/views frontend/src/stores frontend/src/router frontend/public
touch backend/__init__.py backend/app/__init__.py backend/app/models/__init__.py backend/app/schemas/__init__.py backend/app/crud/__init__.py backend/app/routers/__init__.py backend/app/predictors/__init__.py backend/app/utils/__init__.py backend/data/.gitkeep backend/models_storage/.gitkeep backend/logs/.gitkeep frontend/src/api/.gitkeep
echo 'dirs created'
```

Expected: All directories and `__init__.py` files created.

- [ ] **Step 2: Commit**

```bash
git add backend/__init__.py backend/app/__init__.py backend/app/models/__init__.py backend/app/schemas/__init__.py backend/app/crud/__init__.py backend/app/routers/__init__.py backend/app/predictors/__init__.py backend/app/utils/__init__.py backend/data/.gitkeep backend/models_storage/.gitkeep backend/logs/.gitkeep
git commit -m "chore: create backend directory structure"
```

---

### Task 2: config.py — 统一配置

**Files:**
- Create: `backend/app/config.py`

- [ ] **Step 1: 编写 config.py**

```python
"""
backend/app/config.py

Unified configuration for PriceModel V2.
All paths, DB URL, and model parameters are centralized here.
"""

import os
from pathlib import Path

# Project root: backend/
BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent

# Data directories
DATA_DIR = BACKEND_DIR / "data"
MODELS_DIR = BACKEND_DIR / "models_storage"
LOGS_DIR = BACKEND_DIR / "logs"
EXPORTS_DIR = PROJECT_ROOT / "exports"

# Ensure directories exist
for d in [DATA_DIR, MODELS_DIR, LOGS_DIR, EXPORTS_DIR]:
    os.makedirs(d, exist_ok=True)

# Database
DATABASE_URL = f"sqlite:///{DATA_DIR / 'pricemodel.db'}"

# CORS
CORS_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]

# Model defaults
PROPHET_DEFAULT_PARAMS = {
    "seasonality_mode": "multiplicative",
    "yearly_seasonality": True,
    "weekly_seasonality": False,
    "daily_seasonality": False,
}

LGBM_DEFAULT_PARAMS = {
    "n_estimators": 150,
    "num_leaves": 31,
    "learning_rate": 0.05,
    "random_state": 42,
}

TRANSFORMER_DEFAULT_PARAMS = {
    "d_model": 64,
    "nhead": 4,
    "num_layers": 3,
    "seq_len": 12,
    "pretrain_epochs": 200,
    "finetune_epochs": 50,
    "learning_rate": 0.001,
}

# CSV import
CSV_REQUIRED_COLUMNS = ["sku", "record_date", "purchase_price"]
CSV_ALL_COLUMNS = [
    "sku", "record_date", "purchase_price", "market_price",
    "order_quantity", "shipping_cost", "payment_days", "supplier_name",
]

# Logging
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_MAX_BYTES = 10 * 1024 * 1024  # 10 MB
LOG_BACKUP_COUNT = 30

# Evaluation metrics threshold
MAPE_WARN_THRESHOLD = 20.0  # MAPE > 20% triggers warning
R2_MIN_THRESHOLD = 0.5  # R2 < 0.5 suggests poor model
```

- [ ] **Step 2: 验证导入**

Run:
```bash
cd /d/4-MyProject/PriceModel
python -c "from backend.app.config import DATA_DIR, MODELS_DIR; print('config OK:', DATA_DIR)"
```

Expected: `config OK: D:\4-MyProject\PriceModel\backend\data`

- [ ] **Step 3: Commit**

```bash
git add backend/app/config.py
git commit -m "feat: add unified config module"
```

---

### Task 3: database.py — 数据库引擎与会话管理

**Files:**
- Create: `backend/app/database.py`

- [ ] **Step 1: 编写 database.py**

```python
"""
backend/app/database.py

SQLAlchemy database engine with SQLite WAL mode.
Provides SessionLocal for DI and get_db dependency.
"""

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker, declarative_base

from backend.app.config import DATABASE_URL

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False, "timeout": 60},
    pool_pre_ping=True,
)


def _set_sqlite_pragmas(dbapi_conn, connection_record):
    cursor = dbapi_conn.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.execute("PRAGMA busy_timeout=60000")
    cursor.execute("PRAGMA cache_size=-64000")
    cursor.close()


event.listen(engine, "connect", _set_sqlite_pragmas)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    from backend.app.models.category import Category
    from backend.app.models.supplier import Supplier
    from backend.app.models.product import Product
    from backend.app.models.price_record import PriceRecord
    from backend.app.models.prediction import Prediction
    Base.metadata.create_all(bind=engine)
```

- [ ] **Step 2: 验证数据库初始化**

Run:
```bash
cd /d/4-MyProject/PriceModel
python -c "from backend.app.database import engine, Base; print('database OK:', engine.url)"
```

Expected: `database OK: sqlite:///D:\4-MyProject\PriceModel\backend\data\pricemodel.db`

- [ ] **Step 3: Commit**

```bash
git add backend/app/database.py
git commit -m "feat: add database engine with WAL mode"
```

---

### Task 4: 创建 5 个 SQLAlchemy ORM 模型

**Files:**
- Create: `backend/app/models/category.py`
- Create: `backend/app/models/supplier.py`
- Create: `backend/app/models/product.py`
- Create: `backend/app/models/price_record.py`
- Create: `backend/app/models/prediction.py`

- [ ] **Step 1: Category 模型**

```python
"""backend/app/models/category.py — 多级分类表"""

from sqlalchemy import Column, Integer, String, DateTime, ForeignKey
from sqlalchemy.orm import relationship
from datetime import datetime, timezone

from backend.app.database import Base


class Category(Base):
    __tablename__ = "categories"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(50), nullable=False)
    parent_id = Column(Integer, ForeignKey("categories.id"), nullable=True)
    level = Column(Integer, default=1)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    children = relationship("Category", backref="parent", remote_side=[id], lazy="selectin")
    products = relationship("Product", back_populates="category", lazy="dynamic")

    def __repr__(self):
        return f"<Category(id={self.id}, name={self.name}, level={self.level})>"
```

- [ ] **Step 2: Supplier 模型**

```python
"""backend/app/models/supplier.py — 供应商表"""

from sqlalchemy import Column, Integer, String, DateTime
from sqlalchemy.orm import relationship
from datetime import datetime, timezone

from backend.app.database import Base


class Supplier(Base):
    __tablename__ = "suppliers"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(100), nullable=False)
    region = Column(String(50), nullable=True)
    tier = Column(String(10), default="B")
    contact = Column(String(100), nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    price_records = relationship("PriceRecord", back_populates="supplier", lazy="dynamic")

    def __repr__(self):
        return f"<Supplier(id={self.id}, name={self.name}, tier={self.tier})>"
```

- [ ] **Step 3: Product 模型**

```python
"""backend/app/models/product.py — 商品表"""

from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey
from sqlalchemy.orm import relationship
from datetime import datetime, timezone

from backend.app.database import Base


class Product(Base):
    __tablename__ = "products"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(100), nullable=False)
    sku = Column(String(50), unique=True, nullable=True)
    category_id = Column(Integer, ForeignKey("categories.id"), nullable=True)
    brand = Column(String(100), nullable=True)
    spec = Column(String(200), nullable=True)
    unit = Column(String(20), default="个")
    min_order_qty = Column(Float, default=1)
    status = Column(String(10), default="active")
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))

    category = relationship("Category", back_populates="products", lazy="selectin")
    price_records = relationship("PriceRecord", back_populates="product", lazy="dynamic",
                                  order_by="PriceRecord.record_date.desc()")
    predictions = relationship("Prediction", back_populates="product", lazy="dynamic")

    def __repr__(self):
        return f"<Product(id={self.id}, name={self.name}, sku={self.sku})>"
```

- [ ] **Step 4: PriceRecord 模型**

```python
"""backend/app/models/price_record.py — 价格记录表（核心训练数据）"""

from sqlalchemy import Column, Integer, String, Float, Date, DateTime, ForeignKey, Text
from sqlalchemy.orm import relationship
from datetime import datetime, timezone

from backend.app.database import Base


class PriceRecord(Base):
    __tablename__ = "price_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    product_id = Column(Integer, ForeignKey("products.id"), nullable=False)
    supplier_id = Column(Integer, ForeignKey("suppliers.id"), nullable=True)
    record_date = Column(Date, nullable=False)
    purchase_price = Column(Float, nullable=False)
    market_price = Column(Float, nullable=True)
    order_quantity = Column(Float, nullable=True)
    shipping_cost = Column(Float, nullable=True)
    payment_days = Column(Integer, default=30)
    currency = Column(String(10), default="CNY")
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    product = relationship("Product", back_populates="price_records", lazy="selectin")
    supplier = relationship("Supplier", back_populates="price_records", lazy="selectin")

    def __repr__(self):
        return f"<PriceRecord(id={self.id}, product_id={self.product_id}, date={self.record_date})>"
```

- [ ] **Step 5: Prediction 模型**

```python
"""backend/app/models/prediction.py — 预测结果表"""

from sqlalchemy import Column, Integer, String, Float, Date, DateTime, ForeignKey, Text
from sqlalchemy.orm import relationship
from datetime import datetime, timezone

from backend.app.database import Base


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    product_id = Column(Integer, ForeignKey("products.id"), nullable=False)
    predict_date = Column(Date, nullable=False)
    predicted_price = Column(Float, nullable=False)
    model_type = Column(String(20), nullable=False)
    confidence_lower = Column(Float, nullable=True)
    confidence_upper = Column(Float, nullable=True)
    feature_importance = Column(Text, nullable=True)  # JSON string
    model_version = Column(String(50), nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    product = relationship("Product", back_populates="predictions", lazy="selectin")

    def __repr__(self):
        return f"<Prediction(id={self.id}, product_id={self.product_id}, model={self.model_type})>"
```

- [ ] **Step 6: 验证所有模型创建**

Run:
```bash
cd /d/4-MyProject/PriceModel
rm -f backend/data/pricemodel.db
python -c "
from backend.app.database import init_db
init_db()
from backend.app.database import SessionLocal
db = SessionLocal()
tables = db.execute('SELECT name FROM sqlite_master WHERE type=\"table\"').fetchall()
print('Tables:', [t[0] for t in tables])
db.close()
"
```

Expected: Tables: `['categories', 'suppliers', 'products', 'price_records', 'predictions']`

- [ ] **Step 7: Commit**

```bash
git add backend/app/models/
git commit -m "feat: add 5 ORM models (Category, Supplier, Product, PriceRecord, Prediction)"
```

---

### Task 5: Pydantic Schemas — 数据验证模型

**Files:**
- Create: `backend/app/schemas/category.py`
- Create: `backend/app/schemas/supplier.py`
- Create: `backend/app/schemas/product.py`
- Create: `backend/app/schemas/price_record.py`
- Create: `backend/app/schemas/prediction.py`

- [ ] **Step 1: Category schemas**

```python
"""backend/app/schemas/category.py"""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, field_validator


class CategoryCreate(BaseModel):
    name: str
    parent_id: Optional[int] = None
    level: Optional[int] = 1

    @field_validator("name")
    @classmethod
    def name_not_empty(cls, v):
        if not v.strip():
            raise ValueError("分类名称不能为空")
        return v.strip()


class CategoryUpdate(BaseModel):
    name: Optional[str] = None
    parent_id: Optional[int] = None
    level: Optional[int] = None


class CategoryOut(BaseModel):
    id: int
    name: str
    parent_id: Optional[int] = None
    level: int
    created_at: Optional[datetime] = None

    model_config = {"from_attributes": True}


class CategoryTree(CategoryOut):
    children: list["CategoryTree"] = []
```

- [ ] **Step 2: Supplier schemas**

```python
"""backend/app/schemas/supplier.py"""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, field_validator


class SupplierCreate(BaseModel):
    name: str
    region: Optional[str] = None
    tier: Optional[str] = "B"
    contact: Optional[str] = None

    @field_validator("name")
    @classmethod
    def name_not_empty(cls, v):
        if not v.strip():
            raise ValueError("供应商名称不能为空")
        return v.strip()

    @field_validator("tier")
    @classmethod
    def validate_tier(cls, v):
        if v and v.upper() not in ("A", "B", "C"):
            raise ValueError("等级必须为 A/B/C")
        return v.upper() if v else "B"


class SupplierUpdate(BaseModel):
    name: Optional[str] = None
    region: Optional[str] = None
    tier: Optional[str] = None
    contact: Optional[str] = None


class SupplierOut(BaseModel):
    id: int
    name: str
    region: Optional[str] = None
    tier: Optional[str] = None
    contact: Optional[str] = None
    created_at: Optional[datetime] = None

    model_config = {"from_attributes": True}
```

- [ ] **Step 3: Product schemas**

```python
"""backend/app/schemas/product.py"""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, field_validator


class ProductCreate(BaseModel):
    name: str
    sku: Optional[str] = None
    category_id: Optional[int] = None
    brand: Optional[str] = None
    spec: Optional[str] = None
    unit: Optional[str] = "个"
    min_order_qty: Optional[float] = 1
    status: Optional[str] = "active"

    @field_validator("name")
    @classmethod
    def name_not_empty(cls, v):
        if not v.strip():
            raise ValueError("商品名称不能为空")
        return v.strip()


class ProductUpdate(BaseModel):
    name: Optional[str] = None
    sku: Optional[str] = None
    category_id: Optional[int] = None
    brand: Optional[str] = None
    spec: Optional[str] = None
    unit: Optional[str] = None
    min_order_qty: Optional[float] = None
    status: Optional[str] = None


class ProductOut(BaseModel):
    id: int
    name: str
    sku: Optional[str] = None
    category_id: Optional[int] = None
    brand: Optional[str] = None
    spec: Optional[str] = None
    unit: Optional[str] = None
    min_order_qty: Optional[float] = None
    status: Optional[str] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    model_config = {"from_attributes": True}


class ProductListOut(BaseModel):
    id: int
    name: str
    sku: Optional[str] = None
    brand: Optional[str] = None
    category_name: Optional[str] = None
    status: Optional[str] = None
    price_count: Optional[int] = 0
    latest_price: Optional[float] = None

    model_config = {"from_attributes": True}
```

- [ ] **Step 4: PriceRecord schemas**

```python
"""backend/app/schemas/price_record.py"""

from datetime import date, datetime
from typing import Optional

from pydantic import BaseModel, field_validator


class PriceRecordCreate(BaseModel):
    product_id: int
    supplier_id: Optional[int] = None
    record_date: date
    purchase_price: float
    market_price: Optional[float] = None
    order_quantity: Optional[float] = None
    shipping_cost: Optional[float] = None
    payment_days: Optional[int] = 30
    currency: Optional[str] = "CNY"
    notes: Optional[str] = None

    @field_validator("purchase_price")
    @classmethod
    def price_positive(cls, v):
        if v <= 0:
            raise ValueError("进价必须大于 0")
        return v

    @field_validator("order_quantity")
    @classmethod
    def qty_non_negative(cls, v):
        if v is not None and v < 0:
            raise ValueError("订单数量不能为负")
        return v


class PriceRecordOut(BaseModel):
    id: int
    product_id: int
    supplier_id: Optional[int] = None
    record_date: date
    purchase_price: float
    market_price: Optional[float] = None
    order_quantity: Optional[float] = None
    shipping_cost: Optional[float] = None
    payment_days: Optional[int] = None
    currency: Optional[str] = None
    notes: Optional[str] = None
    created_at: Optional[datetime] = None
    supplier_name: Optional[str] = None
    product_name: Optional[str] = None

    model_config = {"from_attributes": True}
```

- [ ] **Step 5: Prediction schemas + 通用 schemas**

```python
"""backend/app/schemas/prediction.py"""

from datetime import date, datetime
from typing import Optional

from pydantic import BaseModel


class PredictionOut(BaseModel):
    id: int
    product_id: int
    predict_date: date
    predicted_price: float
    model_type: str
    confidence_lower: Optional[float] = None
    confidence_upper: Optional[float] = None
    feature_importance: Optional[str] = None
    model_version: Optional[str] = None
    created_at: Optional[datetime] = None
    product_name: Optional[str] = None

    model_config = {"from_attributes": True}


class PredictRequest(BaseModel):
    product_id: int
    model_type: str  # "prophet", "lgbm", "transformer"
    months: Optional[int] = 1


class MultiPredictRequest(BaseModel):
    product_id: int
    model_types: Optional[list[str]] = ["prophet", "lgbm", "transformer"]
    months: Optional[int] = 1
```

Also create a common response schema:

```python
"""backend/app/schemas/__init__.py"""

from pydantic import BaseModel
from typing import Optional, Any


class ApiResponse(BaseModel):
    success: bool = True
    message: str = "ok"
    data: Optional[Any] = None
```

- [ ] **Step 6: 验证 schemas 导入**

Run:
```bash
cd /d/4-MyProject/PriceModel
python -c "
from backend.app.schemas.product import ProductCreate, ProductOut
from backend.app.schemas.price_record import PriceRecordCreate
from backend.app.schemas.prediction import PredictRequest
p = ProductCreate(name='测试商品')
print('schemas OK:', p.model_dump())
"
```

Expected: `schemas OK: {'name': '测试商品', 'sku': None, 'category_id': None, 'brand': None, 'spec': None, 'unit': '个', 'min_order_qty': 1.0, 'status': 'active'}`

- [ ] **Step 7: Commit**

```bash
git add backend/app/schemas/
git commit -m "feat: add Pydantic schemas with validation"
```

---

### Task 6: CRUD 操作层

**Files:**
- Create: `backend/app/crud/__init__.py`
- Create: `backend/app/crud/category.py`
- Create: `backend/app/crud/supplier.py`
- Create: `backend/app/crud/product.py`
- Create: `backend/app/crud/price_record.py`
- Create: `backend/app/crud/prediction.py`

- [ ] **Step 1: Category CRUD**

```python
"""backend/app/crud/category.py"""

from sqlalchemy.orm import Session
from sqlalchemy import select
from typing import Optional

from backend.app.models.category import Category
from backend.app.schemas.category import CategoryCreate, CategoryUpdate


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
```

- [ ] **Step 2: Supplier CRUD**

```python
"""backend/app/crud/supplier.py"""

from sqlalchemy.orm import Session
from typing import Optional

from backend.app.models.supplier import Supplier
from backend.app.schemas.supplier import SupplierCreate, SupplierUpdate


def get_suppliers(db: Session) -> list[Supplier]:
    return db.query(Supplier).order_by(Supplier.name).all()


def get_supplier(db: Session, supplier_id: int) -> Optional[Supplier]:
    return db.query(Supplier).filter(Supplier.id == supplier_id).first()


def create_supplier(db: Session, data: SupplierCreate) -> Supplier:
    sup = Supplier(**data.model_dump())
    db.add(sup)
    db.commit()
    db.refresh(sup)
    return sup


def update_supplier(db: Session, supplier_id: int, data: SupplierUpdate) -> Optional[Supplier]:
    sup = get_supplier(db, supplier_id)
    if not sup:
        return None
    update_data = data.model_dump(exclude_unset=True)
    for key, val in update_data.items():
        setattr(sup, key, val)
    db.commit()
    db.refresh(sup)
    return sup
```

- [ ] **Step 3: Product CRUD**

```python
"""backend/app/crud/product.py"""

from sqlalchemy.orm import Session
from sqlalchemy import or_
from typing import Optional

from backend.app.models.product import Product
from backend.app.models.price_record import PriceRecord
from backend.app.schemas.product import ProductCreate, ProductUpdate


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
```

- [ ] **Step 4: PriceRecord CRUD**

```python
"""backend/app/crud/price_record.py"""

from sqlalchemy.orm import Session
from sqlalchemy import and_
from typing import Optional
from datetime import date

from backend.app.models.price_record import PriceRecord
from backend.app.schemas.price_record import PriceRecordCreate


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
```

- [ ] **Step 5: Prediction CRUD**

```python
"""backend/app/crud/prediction.py"""

from sqlalchemy.orm import Session
from typing import Optional

from backend.app.models.prediction import Prediction


def get_predictions(
    db: Session,
    product_id: Optional[int] = None,
    model_type: Optional[str] = None,
    skip: int = 0,
    limit: int = 100,
) -> list[Prediction]:
    query = db.query(Prediction)
    if product_id:
        query = query.filter(Prediction.product_id == product_id)
    if model_type:
        query = query.filter(Prediction.model_type == model_type)
    return query.order_by(Prediction.created_at.desc()).offset(skip).limit(limit).all()


def create_prediction(
    db: Session,
    product_id: int,
    predict_date,
    predicted_price: float,
    model_type: str,
    confidence_lower: Optional[float] = None,
    confidence_upper: Optional[float] = None,
    feature_importance: Optional[str] = None,
    model_version: Optional[str] = None,
) -> Prediction:
    pred = Prediction(
        product_id=product_id,
        predict_date=predict_date,
        predicted_price=predicted_price,
        model_type=model_type,
        confidence_lower=confidence_lower,
        confidence_upper=confidence_upper,
        feature_importance=feature_importance,
        model_version=model_version,
    )
    db.add(pred)
    db.commit()
    db.refresh(pred)
    return pred


def get_product_predictions(db: Session, product_id: int) -> list[Prediction]:
    return (
        db.query(Prediction)
        .filter(Prediction.product_id == product_id)
        .order_by(Prediction.predict_date.asc())
        .all()
    )
```

- [ ] **Step 6: 验证 CRUD 导入**

Run:
```bash
cd /d/4-MyProject/PriceModel
python -c "
from backend.app.crud.product import get_products, create_product
from backend.app.crud.price_record import get_price_records
from backend.app.crud.prediction import get_predictions
print('CRUD import OK')
"
```

Expected: `CRUD import OK`

- [ ] **Step 7: Commit**

```bash
git add backend/app/crud/
git commit -m "feat: add CRUD operations for all models"
```
