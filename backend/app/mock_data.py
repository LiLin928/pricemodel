"""backend/app/mock_data.py — 启动时生成示例数据"""

import logging
import random
from datetime import datetime, timedelta

from sqlalchemy.orm import Session

from app.models.category import Category
from app.models.supplier import Supplier
from app.models.product import Product
from app.models.price_record import PriceRecord

logger = logging.getLogger(__name__)


def init_mock_data(db: Session):
    """Initialize mock data if database is empty."""
    if db.query(Category).count() > 0:
        logger.info("数据库已有数据，跳过 Mock 数据初始化")
        return

    logger.info("初始化 Mock 数据...")

    # ── Categories (level 1 first, then sub-levels) ──
    cat_raw_material = Category(name="原材料", level=1)
    cat_electronic = Category(name="电子元器件", level=1)
    db.add_all([cat_raw_material, cat_electronic])
    db.commit()

    # Level 2 categories
    cat_metal = Category(name="金属", parent_id=cat_raw_material.id, level=2)
    cat_chemical = Category(name="化工原料", parent_id=cat_raw_material.id, level=2)
    cat_chip = Category(name="芯片", parent_id=cat_electronic.id, level=2)
    db.add_all([cat_metal, cat_chemical, cat_chip])
    db.commit()

    # Level 3 categories
    cat_steel = Category(name="钢材", parent_id=cat_metal.id, level=3)
    cat_copper = Category(name="铜材", parent_id=cat_metal.id, level=3)
    db.add_all([cat_steel, cat_copper])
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

    # ── Price Records (18 months of history) ──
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
    logger.info(f"Mock 数据初始化完成: 7 分类, {len(suppliers)} 供应商, {len(products)} 商品, 18个月历史价格")