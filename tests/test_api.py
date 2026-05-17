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


class TestExportAPI:
    def test_export_prices(self, client):
        resp = client.get("/api/export/prices/csv")
        assert resp.status_code == 200
        assert "text/csv" in resp.headers["content-type"]