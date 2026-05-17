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