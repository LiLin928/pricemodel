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