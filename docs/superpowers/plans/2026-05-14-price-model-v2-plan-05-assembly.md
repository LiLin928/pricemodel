# Plan 05: 启动脚本与测试 — run.py / pyproject.toml / pytest

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 编写应用启动脚本、requirements.txt、pyproject.toml、所有 pytest 单元测试和集成测试

**Architecture:** run.py 作为一键启动入口。pytest 测试覆盖 Predictor、CRUD、CSV 验证、API 端点。

**Tech Stack:** FastAPI, pytest 9.0+, httpx, SQLite (内存测试)

---

## 文件结构

```
backend/
├── app/
│   └── main.py          # FastAPI 应用入口
├── requirements.txt
├── pyproject.toml
├── run.py               # 一键启动脚本
PriceModel/
├── tests/
│   ├── conftest.py       # pytest fixtures
│   ├── test_predictors.py
│   ├── test_crud.py
│   ├── test_csv_validator.py
│   └── test_api.py
├── run.py               # 项目根目录的一键启动
```

---

### Task 19: backend/app/main.py — FastAPI 应用入口

**Files:**
- Create: `backend/app/main.py`

- [ ] **Step 1: 编写 main.py**

```python
"""backend/app/main.py — FastAPI application entry"""

import logging
import os
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.config import CORS_ORIGINS, LOGS_DIR, LOG_FORMAT, LOG_LEVEL
from backend.app.database import init_db
from backend.app.mock_data import init_mock_data
from backend.app.database import SessionLocal

# ── Logging ──
os.makedirs(LOGS_DIR, exist_ok=True)
log_file = os.path.join(LOGS_DIR, "pricemodel.log")

logging.basicConfig(
    format=LOG_FORMAT,
    level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_file, encoding="utf-8"),
    ],
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("PriceModel V2 启动中...")
    init_db()
    db = SessionLocal()
    try:
        init_mock_data(db)
    finally:
        db.close()
    logger.info("PriceModel V2 启动完成")
    yield
    logger.info("PriceModel V2 关闭")


app = FastAPI(
    title="PriceModel V2",
    description="多维价格预测系统",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers
from backend.app.routers.products import router as products_router
from backend.app.routers.categories import router as categories_router
from backend.app.routers.suppliers import router as suppliers_router
from backend.app.routers.prices import router as prices_router
from backend.app.routers.predict import router as predict_router
from backend.app.routers.analysis import router as analysis_router

app.include_router(products_router)
app.include_router(categories_router)
app.include_router(suppliers_router)
app.include_router(prices_router)
app.include_router(predict_router)
app.include_router(analysis_router)


@app.get("/api/health")
def health():
    return {"status": "ok", "version": "2.0.0"}
```

- [ ] **Step 2: 创建 run.py（根目录一键启动）**

```python
"""run.py — PriceModel V2 一键启动脚本

Usage:
    python run.py
"""

import uvicorn
import sys
import os

# Ensure backend/ is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    uvicorn.run(
        "backend.app.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        log_level="info",
    )
```

- [ ] **Step 3: requirements.txt**

```
fastapi>=0.124.0
uvicorn>=0.38.0
sqlalchemy>=2.0.25
pydantic>=2.5.3
pandas>=2.1.4
numpy>=1.26.0
scikit-learn>=1.8.0
prophet>=1.3.0
lightgbm>=4.6.0
torch>=2.11.0
pytest>=9.0.0
httpx>=0.28.0
```

- [ ] **Step 4: pyproject.toml**

```toml
[project]
name = "pricemodel-v2"
version = "2.0.0"
description = "Multi-dimensional price prediction system"
requires-python = ">=3.10"

[tool.pytest.ini_options]
testpaths = ["../tests"]
pythonpath = [".."]

[[tool.pytest.ini_options]]
markers = [
    "slow: marks tests as slow (deselect with '-m \"not slow\"')",
    "predictor: marks predictor tests",
]
```

- [ ] **Step 5: 验证启动**

Run:
```bash
cd /d/4-MyProject/PriceModel
python -c "from backend.app.main import app; print('App created:', app.title)"
```

Expected: `App created: PriceModel V2`

- [ ] **Step 6: Commit**

```bash
git add backend/app/main.py backend/requirements.txt backend/pyproject.toml run.py
git commit -m "feat: add FastAPI entry, run.py, requirements.txt"
```

---

### Task 20: pytest 测试 — conftest + test_predictors + test_crud

**Files:**
- Create: `tests/conftest.py`
- Create: `tests/test_predictors.py`
- Create: `tests/test_crud.py`

- [ ] **Step 1: conftest.py**

```python
"""tests/conftest.py — pytest shared fixtures"""

import pytest
from datetime import date, timedelta
from unittest.mock import Mock, patch


@pytest.fixture
def mock_price_records():
    """12 months of mock price history."""
    records = []
    for i in range(12):
        r = Mock()
        r.record_date = date(2024, 1 + i, 1) if i < 11 else date(2024, 12, 1)
        r.purchase_price = 100.0 + i * 2
        r.market_price = 105.0 + i * 2
        r.order_quantity = 50.0 + i
        r.shipping_cost = 10.0
        r.payment_days = 30
        r.product = Mock()
        r.product.category = Mock()
        r.product.category.name = "测试分类"
        r.supplier = Mock()
        r.supplier.tier = "A"
        records.append(r)
    return records


@pytest.fixture
def mock_db(mock_price_records):
    """Mock DB session."""
    db = Mock()

    def get_history(product_id, *args, **kwargs):
        return mock_price_records

    with patch("backend.app.crud.price_record.get_price_history_by_product", side_effect=get_history):
        yield db


@pytest.fixture
def test_db():
    """In-memory SQLite DB for CRUD tests."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from backend.app.database import Base

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    db = Session()
    yield db
    db.close()
```

- [ ] **Step 2: test_predictors.py**

```python
"""tests/test_predictors.py — Predictor 单元测试"""

import pytest


class TestBasePredictor:
    def test_init(self):
        from backend.app.predictors.base import BasePredictor
        p = type("TestPred", (BasePredictor,), {"MODEL_TYPE": "test"})(1)
        assert p.product_id == 1
        assert p.is_trained == False
        assert p.model is None

    def test_abstract_cannot_instantiate(self):
        from backend.app.predictors.base import BasePredictor
        with pytest.raises(TypeError):
            BasePredictor(1)


class TestFactory:
    def test_get_prophet(self):
        from backend.app.predictors import get_predictor
        p = get_predictor(1, "prophet")
        assert p.MODEL_TYPE == "prophet"

    def test_get_lgbm(self):
        from backend.app.predictors import get_predictor
        p = get_predictor(1, "lgbm")
        assert p.MODEL_TYPE == "lgbm"

    def test_get_transformer(self):
        from backend.app.predictors import get_predictor
        p = get_predictor(1, "transformer")
        assert p.MODEL_TYPE == "transformer"

    def test_get_invalid(self):
        from backend.app.predictors import get_predictor
        with pytest.raises(ValueError, match="未知模型类型"):
            get_predictor(1, "invalid")


class TestMetrics:
    def test_compute_metrics_perfect(self):
        from backend.app.predictors.base import BasePredictor
        p = type("TestPred", (BasePredictor,), {"MODEL_TYPE": "test"})(1)
        m = p._compute_metrics([100, 200], [100, 200])
        assert m["mae"] == 0
        assert m["rmse"] == 0
        assert m["mape"] == 0
        assert m["r2"] == 1.0

    def test_compute_metrics_off(self):
        from backend.app.predictors.base import BasePredictor
        p = type("TestPred", (BasePredictor,), {"MODEL_TYPE": "test"})(1)
        m = p._compute_metrics([100, 200], [110, 190])
        assert m["mae"] > 0
        assert m["rmse"] > 0
        assert m["mape"] > 0


class TestLightGBMPredictor:
    @pytest.mark.skipif("not lightgbm", reason="LightGBM not installed")
    def test_init(self):
        from backend.app.predictors.lgbm_predictor import LightGBMPredictor
        p = LightGBMPredictor(1)
        assert p.MODEL_TYPE == "lgbm"

    def test_insufficient_data(self):
        from backend.app.predictors.lgbm_predictor import LightGBMPredictor
        p = LightGBMPredictor(1)
        from unittest.mock import Mock, patch
        db = Mock()
        with patch("backend.app.crud.price_record.get_price_history_by_product", return_value=[]):
            with pytest.raises(ValueError, match="数据不足"):
                p._prepare_data(db)


class TestProphetPredictor:
    def test_insufficient_data(self):
        from backend.app.predictors.prophet_predictor import ProphetPredictor
        p = ProphetPredictor(1)
        from unittest.mock import Mock, patch
        db = Mock()
        with patch("backend.app.crud.price_record.get_price_history_by_product", return_value=[]):
            with pytest.raises(ValueError, match="数据不足"):
                p._prepare_data(db)


class TestTransformerPredictor:
    def test_insufficient_data(self):
        from backend.app.predictors.transformer_predictor import TransformerPredictor
        p = TransformerPredictor(1)
        from unittest.mock import Mock, patch
        db = Mock()
        with patch("backend.app.crud.price_record.get_price_history_by_product", return_value=[]):
            with pytest.raises(ValueError, match="数据不足"):
                p._prepare_data(db)
```

- [ ] **Step 3: test_crud.py**

```python
"""tests/test_crud.py — CRUD 操作单元测试"""

from datetime import date

import pytest


class TestCategoryCRUD:
    def test_create_category(self, test_db):
        from backend.app.crud.category import create_category
        from backend.app.schemas.category import CategoryCreate
        cat = create_category(test_db, CategoryCreate(name="原材料"))
        assert cat.id is not None
        assert cat.name == "原材料"
        assert cat.level == 1

    def test_get_categories(self, test_db):
        from backend.app.crud.category import create_category, get_categories
        from backend.app.schemas.category import CategoryCreate
        create_category(test_db, CategoryCreate(name="A"))
        create_category(test_db, CategoryCreate(name="B"))
        cats = get_categories(test_db)
        assert len(cats) >= 2


class TestSupplierCRUD:
    def test_create_supplier(self, test_db):
        from backend.app.crud.supplier import create_supplier
        from backend.app.schemas.supplier import SupplierCreate
        sup = create_supplier(test_db, SupplierCreate(name="测试供应商", tier="A"))
        assert sup.name == "测试供应商"
        assert sup.tier == "A"


class TestProductCRUD:
    def test_create_product(self, test_db):
        from backend.app.crud.product import create_product
        from backend.app.schemas.product import ProductCreate
        prod = create_product(test_db, ProductCreate(name="测试商品", sku="TEST-001"))
        assert prod.name == "测试商品"
        assert prod.sku == "TEST-001"

    def test_get_product_by_sku(self, test_db):
        from backend.app.crud.product import create_product, get_product_by_sku
        from backend.app.schemas.product import ProductCreate
        create_product(test_db, ProductCreate(name="A", sku="SKU-001"))
        prod = get_product_by_sku(test_db, "SKU-001")
        assert prod is not None
        assert get_product_by_sku(test_db, "NOT-EXIST") is None


class TestPriceRecordCRUD:
    def test_create_record(self, test_db):
        from backend.app.crud.product import create_product
        from backend.app.crud.price_record import create_price_record
        from backend.app.schemas.product import ProductCreate
        from backend.app.schemas.price_record import PriceRecordCreate

        prod = create_product(test_db, ProductCreate(name="P"))
        rec = create_price_record(test_db, PriceRecordCreate(
            product_id=prod.id, record_date=date(2024, 1, 1), purchase_price=100.0
        ))
        assert rec.purchase_price == 100.0
        assert rec.product_id == prod.id


class TestPredictionCRUD:
    def test_create_prediction(self, test_db):
        from backend.app.crud.product import create_product
        from backend.app.crud.prediction import create_prediction
        from backend.app.schemas.product import ProductCreate

        prod = create_product(test_db, ProductCreate(name="P"))
        pred = create_prediction(
            test_db, product_id=prod.id, predict_date=date(2024, 6, 1),
            predicted_price=150.0, model_type="lgbm",
        )
        assert pred.predicted_price == 150.0
        assert pred.model_type == "lgbm"
```

- [ ] **Step 4: 运行测试**

Run:
```bash
cd /d/4-MyProject/PriceModel
python -m pytest tests/test_crud.py -v 2>&1 | head -40
```

Expected: Tests PASS (skip predictor tests since they need dependencies)

- [ ] **Step 5: Commit**

```bash
git add tests/conftest.py tests/test_predictors.py tests/test_crud.py
git commit -m "test: add conftest, predictor tests, CRUD tests"
```

---

### Task 21: 测试 — CSV Validator + API 集成测试

**Files:**
- Create: `tests/test_csv_validator.py`
- Create: `tests/test_api.py`

- [ ] **Step 1: test_csv_validator.py**

```python
"""tests/test_csv_validator.py — CSV 导入验证单元测试"""

import pytest
from unittest.mock import Mock, patch


@pytest.fixture
def mock_db_with_sku():
    db = Mock()
    prod = Mock()
    prod.id = 1

    def get_by_sku(sku):
        return prod if sku == "STEEL-001" else None

    with patch("backend.app.crud.product.get_product_by_sku", side_effect=get_by_sku):
        with patch("backend.app.crud.price_record.get_existing_record", return_value=None):
            yield db


class TestCSVValidator:
    def test_valid_csv(self, mock_db_with_sku):
        from backend.app.utils.csv_validator import validate_csv_content
        csv_content = "sku,record_date,purchase_price,order_quantity\nSTEEL-001,2024-01,1200,50\nSTEEL-001,2024-02,1250,60\n"
        result = validate_csv_content(csv_content, mock_db_with_sku)
        assert result.total_rows == 2
        assert result.success_rows == 2
        assert result.failed_rows == 0

    def test_missing_sku(self, mock_db_with_sku):
        from backend.app.utils.csv_validator import validate_csv_content
        csv_content = "sku,record_date,purchase_price\nINVALID-SKU,2024-01,1200\n"
        result = validate_csv_content(csv_content, mock_db_with_sku)
        assert result.failed_rows == 1
        assert any("不存在" in e.reason for e in result.errors)

    def test_invalid_price(self, mock_db_with_sku):
        from backend.app.utils.csv_validator import validate_csv_content
        csv_content = "sku,record_date,purchase_price\nSTEEL-001,2024-01,-100\n"
        result = validate_csv_content(csv_content, mock_db_with_sku)
        assert result.failed_rows == 1
        assert any("正数" in e.reason for e in result.errors)

    def test_invalid_date(self, mock_db_with_sku):
        from backend.app.utils.csv_validator import validate_csv_content
        csv_content = "sku,record_date,purchase_price\nSTEEL-001,2024/01,100\n"
        result = validate_csv_content(csv_content, mock_db_with_sku)
        assert result.failed_rows == 1

    def test_missing_columns(self, mock_db_with_sku):
        from backend.app.utils.csv_validator import validate_csv_content
        csv_content = "sku,price\nSTEEL-001,100\n"
        result = validate_csv_content(csv_content, mock_db_with_sku)
        assert len(result.errors) > 0

    def test_empty_file(self, mock_db_with_sku):
        from backend.app.utils.csv_validator import validate_csv_content
        result = validate_csv_content("", mock_db_with_sku)
        assert len(result.errors) > 0
```

- [ ] **Step 2: test_api.py**

```python
"""tests/test_api.py — API 集成测试"""

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    from backend.app.main import app
    with TestClient(app) as c:
        yield c


class TestHealth:
    def test_health(self, client):
        resp = client.get("/api/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"


class TestProductsAPI:
    def test_list_products(self, client):
        resp = client.get("/api/products")
        assert resp.status_code == 200
        data = resp.json()
        assert "data" in data
        assert data["success"] == True

    def test_create_product(self, client):
        resp = client.post("/api/products", json={"name": "测试商品"})
        assert resp.status_code == 201
        data = resp.json()
        assert data["data"]["name"] == "测试商品"

    def test_get_product_not_found(self, client):
        resp = client.get("/api/products/99999")
        assert resp.status_code == 404


class TestCategoriesAPI:
    def test_list_categories(self, client):
        resp = client.get("/api/categories")
        assert resp.status_code == 200

    def test_category_tree(self, client):
        resp = client.get("/api/categories/tree")
        assert resp.status_code == 200


class TestSuppliersAPI:
    def test_create_supplier(self, client):
        resp = client.post("/api/suppliers", json={"name": "测试供应商", "tier": "A"})
        assert resp.status_code == 201

    def test_create_supplier_invalid_tier(self, client):
        resp = client.post("/api/suppliers", json={"name": "错误等级", "tier": "D"})
        assert resp.status_code == 422


class TestPricesAPI:
    def test_add_price(self, client):
        presp = client.post("/api/products", json={"name": "PriceTest", "sku": "PRICE-TEST"})
        pid = presp.json()["data"]["id"]
        resp = client.post("/api/prices", json={
            "product_id": pid, "record_date": "2024-06-01", "purchase_price": 100.0,
        })
        assert resp.status_code == 201


class TestPredictAPI:
    def test_predict_no_product(self, client):
        resp = client.post("/api/predict", json={"product_id": 99999, "model_type": "lgbm"})
        assert resp.status_code == 404

    def test_predict_invalid_model(self, client):
        resp = client.post("/api/predict", json={"product_id": 1, "model_type": "invalid"})
        assert resp.status_code == 400


class TestExportAPI:
    def test_export_prices(self, client):
        resp = client.get("/api/export/prices/csv")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "text/csv; charset=utf-8"
```

- [ ] **Step 3: 运行所有测试**

Run:
```bash
cd /d/4-MyProject/PriceModel
python -m pytest tests/ -v --timeout=30 2>&1
```

Expected: Tests PASS (predictor tests may skip due to missing deps, but CRUD/CSV/API tests should pass)

- [ ] **Step 4: Commit**

```bash
git add tests/test_csv_validator.py tests/test_api.py
git commit -m "test: add CSV validator and API integration tests"
```

---

### Task 22: 最终集成验证

- [ ] **Step 1: 启动应用验证**

Run:
```bash
cd /d/4-MyProject/PriceModel
python -c "
from backend.app.main import app
from backend.app.database import init_db, SessionLocal
init_db()
db = SessionLocal()
from backend.app.mock_data import init_mock_data
init_mock_data(db)
print('DB initialized with mock data')
db.close()
"
```

Expected: "DB initialized with mock data"

- [ ] **Step 2: 验证 API 端点完整**

Run:
```bash
cd /d/4-MyProject/PriceModel
python -m pytest tests/test_api.py -v 2>&1
```

Expected: All API tests PASS

- [ ] **Step 3: 最终提交**

```bash
git add .
git status
git commit -m "chore: complete PriceModel V2 implementation"
```

- [ ] **Step 4: 打印总结**

打印完成状态：
- 项目位置: `D:\4-MyProject\PriceModel`
- 启动命令: `python run.py` 或 `uvicorn backend.app.main:app --reload`
- 前端开发: `cd frontend && npm run dev`
- 运行测试: `python -m pytest tests/ -v`
- API 文档: `http://localhost:8000/docs`