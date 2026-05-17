"""
生成电脑数码类商品价格CSV数据
- 100个商品
- 2025-01-01 到 2026-05-14（约17个月）
- 模拟真实市场价格波动
"""

import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

# 供应商列表
SUPPLIERS = [
    "京东自营", "天猫数码", "深圳华强北", "北京中关村",
    "广州天河", "上海浦东", "成都数码城", "杭州电子市场",
    "南京珠江路", "武汉广埠屯", "西安赛格", "沈阳三好街"
]

# 商品分类和基础数据
PRODUCTS_DATA = [
    # CPU处理器 (15个)
    {"category": "CPU处理器", "brand": "Intel", "base_price": 2000, "volatility": 100},
    {"category": "CPU处理器", "brand": "Intel", "base_price": 1500, "volatility": 80},
    {"category": "CPU处理器", "brand": "Intel", "base_price": 2800, "volatility": 150},
    {"category": "CPU处理器", "brand": "Intel", "base_price": 3200, "volatility": 200},
    {"category": "CPU处理器", "brand": "Intel", "base_price": 4200, "volatility": 250},
    {"category": "CPU处理器", "brand": "AMD", "base_price": 1200, "volatility": 60},
    {"category": "CPU处理器", "brand": "AMD", "base_price": 1800, "volatility": 90},
    {"category": "CPU处理器", "brand": "AMD", "base_price": 2500, "volatility": 120},
    {"category": "CPU处理器", "brand": "AMD", "base_price": 3500, "volatility": 180},
    {"category": "CPU处理器", "brand": "AMD", "base_price": 4500, "volatility": 220},
    {"category": "CPU处理器", "brand": "Intel", "base_price": 800, "volatility": 40},
    {"category": "CPU处理器", "brand": "Intel", "base_price": 600, "volatility": 30},
    {"category": "CPU处理器", "brand": "AMD", "base_price": 500, "volatility": 25},
    {"category": "CPU处理器", "brand": "AMD", "base_price": 700, "volatility": 35},
    {"category": "CPU处理器", "brand": "Intel", "base_price": 5500, "volatility": 300},

    # 显卡GPU (15个)
    {"category": "显卡GPU", "brand": "NVIDIA", "base_price": 2500, "volatility": 200},
    {"category": "显卡GPU", "brand": "NVIDIA", "base_price": 3500, "volatility": 300},
    {"category": "显卡GPU", "brand": "NVIDIA", "base_price": 5500, "volatility": 400},
    {"category": "显卡GPU", "brand": "NVIDIA", "base_price": 8500, "volatility": 600},
    {"category": "显卡GPU", "brand": "NVIDIA", "base_price": 12000, "volatility": 800},
    {"category": "显卡GPU", "brand": "NVIDIA", "base_price": 18000, "volatility": 1200},
    {"category": "显卡GPU", "brand": "NVIDIA", "base_price": 22000, "volatility": 1500},
    {"category": "显卡GPU", "brand": "AMD", "base_price": 2000, "volatility": 150},
    {"category": "显卡GPU", "brand": "AMD", "base_price": 3000, "volatility": 250},
    {"category": "显卡GPU", "brand": "AMD", "base_price": 4500, "volatility": 350},
    {"category": "显卡GPU", "brand": "AMD", "base_price": 6500, "volatility": 500},
    {"category": "显卡GPU", "brand": "AMD", "base_price": 9000, "volatility": 700},
    {"category": "显卡GPU", "brand": "NVIDIA", "base_price": 1500, "volatility": 100},
    {"category": "显卡GPU", "brand": "NVIDIA", "base_price": 1000, "volatility": 80},
    {"category": "显卡GPU", "brand": "AMD", "base_price": 800, "volatility": 60},

    # 内存条 (10个)
    {"category": "内存条", "brand": "金士顿", "base_price": 200, "volatility": 30},
    {"category": "内存条", "brand": "金士顿", "base_price": 350, "volatility": 40},
    {"category": "内存条", "brand": "金士顿", "base_price": 600, "volatility": 50},
    {"category": "内存条", "brand": "威刚", "base_price": 180, "volatility": 25},
    {"category": "内存条", "brand": "威刚", "base_price": 320, "volatility": 35},
    {"category": "内存条", "brand": "海盗船", "base_price": 450, "volatility": 45},
    {"category": "内存条", "brand": "海盗船", "base_price": 800, "volatility": 60},
    {"category": "内存条", "brand": "芝奇", "base_price": 500, "volatility": 50},
    {"category": "内存条", "brand": "芝奇", "base_price": 900, "volatility": 70},
    {"category": "内存条", "brand": "三星", "base_price": 280, "volatility": 35},

    # 固态硬盘 (10个)
    {"category": "固态硬盘", "brand": "三星", "base_price": 300, "volatility": 40},
    {"category": "固态硬盘", "brand": "三星", "base_price": 500, "volatility": 50},
    {"category": "固态硬盘", "brand": "三星", "base_price": 800, "volatility": 60},
    {"category": "固态硬盘", "brand": "西部数据", "base_price": 250, "volatility": 35},
    {"category": "固态硬盘", "brand": "西部数据", "base_price": 400, "volatility": 45},
    {"category": "固态硬盘", "brand": "西部数据", "base_price": 650, "volatility": 55},
    {"category": "固态硬盘", "brand": "致钛", "base_price": 350, "volatility": 40},
    {"category": "固态硬盘", "brand": "致钛", "base_price": 550, "volatility": 50},
    {"category": "固态硬盘", "brand": "英特尔", "base_price": 450, "volatility": 45},
    {"category": "固态硬盘", "brand": "英特尔", "base_price": 750, "volatility": 60},

    # 显示器 (10个)
    {"category": "显示器", "brand": "戴尔", "base_price": 800, "volatility": 50},
    {"category": "显示器", "brand": "戴尔", "base_price": 1500, "volatility": 80},
    {"category": "显示器", "brand": "戴尔", "base_price": 3000, "volatility": 150},
    {"category": "显示器", "brand": "LG", "base_price": 1200, "volatility": 70},
    {"category": "显示器", "brand": "LG", "base_price": 2500, "volatility": 120},
    {"category": "显示器", "brand": "华硕", "base_price": 2000, "volatility": 100},
    {"category": "显示器", "brand": "华硕", "base_price": 4500, "volatility": 200},
    {"category": "显示器", "brand": "飞利浦", "base_price": 600, "volatility": 40},
    {"category": "显示器", "brand": "飞利浦", "base_price": 1000, "volatility": 60},
    {"category": "显示器", "brand": "小米", "base_price": 900, "volatility": 50},

    # 主板 (10个)
    {"category": "主板", "brand": "华硕", "base_price": 600, "volatility": 40},
    {"category": "主板", "brand": "华硕", "base_price": 1200, "volatility": 60},
    {"category": "主板", "brand": "华硕", "base_price": 2500, "volatility": 120},
    {"category": "主板", "brand": "微星", "base_price": 500, "volatility": 35},
    {"category": "主板", "brand": "微星", "base_price": 1000, "volatility": 50},
    {"category": "主板", "brand": "微星", "base_price": 1800, "volatility": 90},
    {"category": "主板", "brand": "技嘉", "base_price": 450, "volatility": 30},
    {"category": "主板", "brand": "技嘉", "base_price": 800, "volatility": 45},
    {"category": "主板", "brand": "技嘉", "base_price": 1500, "volatility": 75},
    {"category": "主板", "brand": "华擎", "base_price": 350, "volatility": 25},

    # 机箱电源散热 (10个)
    {"category": "机箱", "brand": "酷冷至尊", "base_price": 150, "volatility": 20},
    {"category": "机箱", "brand": "先马", "base_price": 80, "volatility": 15},
    {"category": "机箱", "brand": "爱国者", "base_price": 120, "volatility": 18},
    {"category": "电源", "brand": "海韵", "base_price": 500, "volatility": 40},
    {"category": "电源", "brand": "海盗船", "base_price": 650, "volatility": 50},
    {"category": "电源", "brand": "长城", "base_price": 200, "volatility": 25},
    {"category": "散热器", "brand": "猫扇", "base_price": 300, "volatility": 30},
    {"category": "散热器", "brand": "九州风神", "base_price": 150, "volatility": 20},
    {"category": "散热器", "brand": "利民", "base_price": 200, "volatility": 25},
    {"category": "散热器", "brand": "雅浚", "base_price": 250, "volatility": 28},

    # 笔记本电脑 (10个)
    {"category": "笔记本", "brand": "联想", "base_price": 4500, "volatility": 200},
    {"category": "笔记本", "brand": "联想", "base_price": 6500, "volatility": 300},
    {"category": "笔记本", "brand": "联想", "base_price": 8500, "volatility": 400},
    {"category": "笔记本", "brand": "戴尔", "base_price": 5000, "volatility": 250},
    {"category": "笔记本", "brand": "戴尔", "base_price": 8000, "volatility": 350},
    {"category": "笔记本", "brand": "华硕", "base_price": 4000, "volatility": 180},
    {"category": "笔记本", "brand": "华硕", "base_price": 7000, "volatility": 300},
    {"category": "笔记本", "brand": "惠普", "base_price": 5500, "volatility": 220},
    {"category": "笔记本", "brand": "苹果", "base_price": 12000, "volatility": 600},
    {"category": "笔记本", "brand": "苹果", "base_price": 18000, "volatility": 800},

    # 外设键盘鼠标耳机 (10个)
    {"category": "键盘", "brand": "罗技", "base_price": 300, "volatility": 30},
    {"category": "键盘", "brand": "雷蛇", "base_price": 450, "volatility": 40},
    {"category": "键盘", "brand": "Cherry", "base_price": 800, "volatility": 50},
    {"category": "鼠标", "brand": "罗技", "base_price": 150, "volatility": 20},
    {"category": "鼠标", "brand": "雷蛇", "base_price": 250, "volatility": 30},
    {"category": "鼠标", "brand": "赛睿", "base_price": 350, "volatility": 35},
    {"category": "耳机", "brand": "索尼", "base_price": 1200, "volatility": 80},
    {"category": "耳机", "brand": "森海塞尔", "base_price": 800, "volatility": 60},
    {"category": "耳机", "brand": "铁三角", "base_price": 500, "volatility": 40},
    {"category": "耳机", "brand": "漫步者", "base_price": 150, "volatility": 20},
]

def generate_sku(category, brand, index):
    """生成SKU编码"""
    cat_code = {
        "CPU处理器": "CPU", "显卡GPU": "GPU", "内存条": "MEM",
        "固态硬盘": "SSD", "显示器": "MON", "主板": "MBD",
        "机箱": "CAS", "电源": "PSU", "散热器": "FAN",
        "笔记本": "LAP", "键盘": "KEY", "鼠标": "MSE", "耳机": "AUD"
    }
    brand_code = brand[:3].upper()
    return f"{cat_code.get(category, 'DIG')}-{brand_code}-{index:03d}"

def generate_product_name(category, brand, base_price):
    """生成商品名称"""
    specs = {
        "CPU处理器": ["i5-12400F", "i7-13700K", "i9-14900K", "R5-5600X", "R7-7800X3D", "R9-7950X"],
        "显卡GPU": ["RTX3060", "RTX4060", "RTX4070", "RTX4080", "RTX4090", "RX6600XT", "RX7800XT"],
        "内存条": ["DDR4-8G", "DDR4-16G", "DDR5-16G", "DDR5-32G", "DDR5-64G"],
        "固态硬盘": ["128GB SATA", "256GB NVMe", "512GB NVMe", "1TB NVMe", "2TB NVMe"],
        "显示器": ["24寸1080P", "27寸2K", "32寸4K", "27寸电竞165Hz", "34寸曲面"],
        "主板": ["B660M", "Z790", "X670E", "B550M", "H610"],
        "机箱": ["中塔ATX", "全塔E-ATX", "迷你ITX", "静音机箱"],
        "电源": ["550W铜牌", "650W金牌", "850W金牌", "1000W钛牌"],
        "散热器": ["风冷双塔", "240水冷", "360水冷", "下压式风冷"],
        "笔记本": ["轻薄本13寸", "游戏本15寸", "商务本14寸", "工作站17寸"],
        "键盘": ["机械键盘RGB", "薄膜办公键盘", "无线键盘", "客制化键盘"],
        "鼠标": ["有线电竞鼠标", "无线办公鼠标", "轻量化鼠标", "轨迹球"],
        "耳机": ["头戴式监听", "入耳式HiFi", "无线降噪", "游戏耳机"],
    }
    spec_list = specs.get(category, ["标准款"])
    spec = random.choice(spec_list)
    return f"{brand} {category} {spec}"

def generate_price_data():
    """生成CSV数据"""
    rows = []

    # 时间范围：2025-01-01 到 2026-05-14
    start_date = datetime(2025, 1, 1)
    end_date = datetime(2026, 5, 14)
    total_days = (end_date - start_date).days + 1

    for i, prod in enumerate(PRODUCTS_DATA):
        sku = generate_sku(prod["category"], prod["brand"], i + 1)
        name = generate_product_name(prod["category"], prod["brand"], prod["base_price"])
        base_price = prod["base_price"]
        volatility = prod["volatility"]

        # 模拟价格趋势（电子产品通常缓慢下降）
        price_decline_rate = random.uniform(0.001, 0.003)  # 每月下降0.1%-0.3%

        # 当前价格（相对于开始）
        current_day = 0

        while current_day <= total_days:
            record_date = start_date + timedelta(days=current_day)

            # 模拟真实情况：约80%的天数有数据
            if random.random() > 0.85:
                current_day += random.randint(1, 5)  # 跳过1-5天
                continue

            # 价格计算
            months_passed = current_day / 30

            # 基础趋势：缓慢下降
            trend_factor = 1 - (months_passed * price_decline_rate)

            # 季节波动：618（6月）和双十一（11月）促销
            month = record_date.month
            seasonal_factor = 1.0
            if month == 6:  # 618大促
                seasonal_factor = 0.85 + random.uniform(0, 0.05)
            elif month == 11:  # 双十一
                seasonal_factor = 0.80 + random.uniform(0, 0.06)
            elif month == 12:  # 双十二+圣诞
                seasonal_factor = 0.88 + random.uniform(0, 0.04)
            elif month in [1, 2]:  # 年初淡季
                seasonal_factor = 1.05 + random.uniform(0, 0.03)

            # 随机波动
            random_factor = random.uniform(-volatility * 0.3, volatility * 0.3)

            purchase_price = round(base_price * trend_factor * seasonal_factor + random_factor, 2)
            purchase_price = max(purchase_price, base_price * 0.5)  # 价格不低于原价的50%

            # 市场价：通常比进价高5%-15%
            market_price = round(purchase_price * random.uniform(1.05, 1.15), 2)

            # 订单数量
            order_quantity = random.randint(5, 100)

            # 运费
            shipping_cost = round(random.uniform(0, 20), 2)

            # 账期
            payment_days = random.choice([15, 30, 45, 60])

            # 供应商
            supplier = random.choice(SUPPLIERS)

            rows.append({
                "sku": sku,
                "product_name": name,
                "brand": prod["brand"],
                "category_name": prod["category"],
                "record_date": record_date.strftime("%Y-%m-%d"),
                "purchase_price": purchase_price,
                "market_price": market_price,
                "order_quantity": order_quantity,
                "shipping_cost": shipping_cost,
                "payment_days": payment_days,
                "supplier_name": supplier,
            })

            # 间隔1-3天（模拟真实采购频率）
            current_day += random.randint(1, 3)

    return rows

def main():
    rows = generate_price_data()

    # 写入CSV
    output_path = Path(__file__).parent.parent / "exports" / "computer_digital_prices.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["sku", "product_name", "brand", "category_name",
                  "record_date", "purchase_price", "market_price",
                  "order_quantity", "shipping_cost", "payment_days", "supplier_name"]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"生成完成！")
    print(f"文件路径: {output_path}")
    print(f"总记录数: {len(rows)}")
    print(f"商品数量: {len(PRODUCTS_DATA)}")

    # 统计各商品记录数
    sku_counts = {}
    for row in rows:
        sku_counts[row["sku"]] = sku_counts.get(row["sku"], 0) + 1

    print(f"\n各商品记录数示例:")
    for sku, count in sorted(sku_counts.items())[:10]:
        print(f"  {sku}: {count} 条")

if __name__ == "__main__":
    main()