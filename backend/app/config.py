#!/usr/bin/env python3
"""后端配置文件

集中管理所有路径、数据库连接和模型参数。
改配置时只需要改这一个文件，其他地方会自动读取这里的值。
"""

import os
from pathlib import Path

# ============================================================
# 项目目录结构
# ============================================================

# __file__ 是当前文件(config.py)的绝对路径
# .parent.parent → backend/
BACKEND_DIR = Path(__file__).resolve().parent.parent

# 再往上退一级就是项目根目录(pricemodel-app/)
PROJECT_ROOT = BACKEND_DIR.parent

# 各功能目录
DATA_DIR = BACKEND_DIR / "data"          # 存放 SQLite 数据库文件
MODELS_DIR = BACKEND_DIR / "models_storage"  # 存放训练好的模型文件
LOGS_DIR = BACKEND_DIR / "logs"          # 存放日志文件
EXPORTS_DIR = PROJECT_ROOT / "exports"   # 存放导出文件(CSV等)

# 自动创建上述目录（如果不存在的话）
for d in [DATA_DIR, MODELS_DIR, LOGS_DIR, EXPORTS_DIR]:
    os.makedirs(d, exist_ok=True)

# ============================================================
# 数据库
# ============================================================
# 使用 SQLite，数据库文件在 data/pricemodel.db
DATABASE_URL = f"sqlite:///{DATA_DIR / 'pricemodel.db'}"

# ============================================================
# CORS 跨域设置
# ============================================================
# 允许前端开发服务器访问后端 API
CORS_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]

# ============================================================
# 模型参数默认值
# ============================================================

# Prophet 时间序列模型参数
PROPHET_DEFAULT_PARAMS = {
    "seasonality_mode": "multiplicative",  # 季节性模式：乘法（适合价格这种值越大波动越大的数据）
    "yearly_seasonality": True,            # 开启年度周期性
    "weekly_seasonality": False,           # 关闭周度周期性（商品价格一般没每周规律）
    "daily_seasonality": False,            # 关闭日度周期性
}

# LightGBM 梯度提升树模型参数
LGBM_DEFAULT_PARAMS = {
    "n_estimators": 150,       # 树的棵树，越多越准但也越容易过拟合
    "num_leaves": 31,          # 每棵树的叶子数，越大模型越复杂
    "learning_rate": 0.05,     # 学习率，越小每棵树贡献越少但更稳健
    "random_state": 42,        # 随机种子，固定后每次训练结果一样
}

# Transformer 深度学习模型参数
TRANSFORMER_DEFAULT_PARAMS = {
    "d_model": 64,             # Transformer 内部向量的维度，越大模型容量越大
    "nhead": 4,                # 注意力头数，多头机制让模型从不同角度学习规律
    "num_layers": 3,           # Transformer 编码器层数，层数越深能学到的模式越复杂
    "seq_len": 12,             # 输入序列长度，用过去 12 个月的数据预测下一个月
    "embedding_dim": 32,       # 商品嵌入向量的维度，全局模型用来区分不同商品
    "pretrain_epochs": 200,    # 预训练轮次（用所有商品数据），越多模型越充分收敛
    "finetune_epochs": 100,    # 微调轮次（用单个商品数据微调），在上一步基础上进一步优化
    "learning_rate": 0.001,    # Adam 优化器的初始学习率
    # ==================== 以下为新增的正则化参数 ====================
    "dropout": 0.3,            # Dropout比例，防止过拟合。0.3表示随机丢弃30%的神经元
    "weight_decay": 0.01,      # L2正则化系数，防止权重过大。值越大正则化越强
    "early_stopping_patience": 20,  # 早停耐心值。连续N轮验证集loss不下降就停止训练
    "use_huber_loss": True,    # 是否使用Huber Loss（对异常值更鲁棒）。False则使用MSE
    "huber_delta": 100.0,      # Huber Loss的阈值参数，超过此值用线性损失，否则用平方损失
}

# 全局 Transformer 模型的存储路径
# 全局模型 = 用所有商品数据一起训练的模型，通过嵌入向量区分不同商品
GLOBAL_TRANSFORMER_DIR = MODELS_DIR / "global" / "transformer"

# ============================================================
# CSV 导入配置
# ============================================================
# 导入 CSV 时必须包含的列
CSV_REQUIRED_COLUMNS = ["sku", "record_date", "purchase_price"]
# CSV 中可用的所有列
CSV_ALL_COLUMNS = [
    "sku", "product_name", "brand", "category_name",
    "record_date", "purchase_price", "market_price",
    "order_quantity", "shipping_cost", "payment_days", "supplier_name",
]

# ============================================================
# 日志配置
# ============================================================
LOG_LEVEL = "INFO"              # 日志级别：DEBUG < INFO < WARNING < ERROR
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_MAX_BYTES = 10 * 1024 * 1024   # 每个日志文件最大 10MB
LOG_BACKUP_COUNT = 30              # 保留最近 30 个日志文件

# ============================================================
# 模型评估阈值
# ============================================================
# 当模型效果低于这些阈值时，系统会发出警告
MAPE_WARN_THRESHOLD = 20.0  # MAPE（平均绝对百分比误差）> 20% 说明预测偏差较大
R2_MIN_THRESHOLD = 0.5      # R²（决定系数）< 0.5 说明模型拟合效果很差
