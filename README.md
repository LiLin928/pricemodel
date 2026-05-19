# 商品价格预测系统

一个基于 Vue 3 + FastAPI 的商品价格智能预测系统，支持多种机器学习模型进行价格预测。

## 功能特性

- **多模型支持**：Prophet、LightGBM、Transformer 三种预测模型
- **全局模型**：LightGBM 和 Transformer 支持全局训练，一个模型服务所有商品
- **增量更新**：支持在现有模型基础上进行增量训练
- **可视化界面**：Vue 3 + Element Plus 构建的现代化前端
- **数据导入**：支持 CSV 文件批量导入商品价格数据
- **预测对比**：支持多模型同时预测，对比不同模型的预测效果

## 技术栈

### 后端
- **框架**：FastAPI
- **数据库**：SQLite (SQLAlchemy ORM)
- **机器学习**：
  - Prophet（时间序列预测）
  - LightGBM（梯度提升树）
  - PyTorch + Transformer（深度学习）

### 前端
- **框架**：Vue 3 + TypeScript
- **UI组件**：Element Plus
- **状态管理**：Pinia
- **构建工具**：Vite

## 项目结构

```
pricemodel-app/
├── backend/                    # 后端代码
│   ├── app/
│   │   ├── predictors/         # 预测模型实现
│   │   │   ├── prophet_predictor.py
│   │   │   ├── lgbm_predictor.py
│   │   │   └── transformer_predictor.py
│   │   ├── routers/            # API 路由
│   │   │   ├── training.py     # 训练接口
│   │   │   ├── predict.py      # 预测接口
│   │   │   └── products.py     # 商品管理接口
│   │   ├── models/             # 数据库模型
│   │   ├── schemas/            # Pydantic 模型
│   │   ├── crud/               # 数据库操作
│   │   └── config.py           # 配置文件
│   ├── data/                   # 数据库文件
│   ├── models_storage/         # 训练好的模型文件
│   └── logs/                   # 日志文件
│
├── frontend/                   # 前端代码
│   ├── src/
│   │   ├── views/              # 页面组件
│   │   ├── components/         # 通用组件
│   │   ├── api/                # API 调用
│   │   └── stores/             # Pinia 状态
│   └── package.json
│
└── docs/                       # 文档
    └── MODEL_TRAINING_PREDICTION.md  # 训练与预测逻辑详解
```

## 快速开始

### 环境要求

- Python 3.10+
- Node.js 18+
- pip 或 uv（Python 包管理器）

### 后端安装

```bash
cd backend

# 创建虚拟环境
python -m venv .venv

# 激活虚拟环境
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

# 安装依赖
pip install -r requirements.txt

# 启动后端服务
uvicorn app.main:app --reload --port 8000
```

### 前端安装

```bash
cd frontend

# 安装依赖
npm install

# 启动开发服务器
npm run dev
```

### 访问应用

- 前端界面：http://localhost:5173
- API 文档：http://localhost:8000/docs

## 模型说明

### Prophet（单商品模型）

适用于单个商品的时间序列预测，自动处理季节性和趋势。

**特点**：
- 训练速度快
- 自动处理季节性
- 最少需要 3 条历史记录

**使用场景**：单个商品的快速预测

### LightGBM 全局模型

使用梯度提升决策树，一个模型服务所有商品。

**特点**：
- 通过商品ID编码区分不同商品
- 支持特征重要性分析
- 训练效率高

**使用场景**：商品数量多，需要快速训练和预测

### Transformer 全局模型

基于深度学习的注意力机制，能捕获复杂的时序依赖。

**特点**：
- 通过商品嵌入区分不同商品
- 能学习商品间的相似性
- 支持增量更新

**使用场景**：数据量大，需要捕获复杂模式

## API 接口

### 训练接口

```bash
# 训练单个商品的 Prophet 模型
POST /api/training/prophet/{product_id}

# 批量训练所有商品的 Prophet 模型
POST /api/training/batch/prophet

# 训练全局 LightGBM 模型
POST /api/training/lgbm/global

# 增量更新 LightGBM 模型
POST /api/training/lgbm/incremental

# 训练全局 Transformer 模型
POST /api/training/transformer/global

# 增量更新 Transformer 模型
POST /api/training/transformer/incremental
```

### 预测接口

```bash
# 单模型预测
POST /api/predict
{
    "product_id": 1,
    "model_type": "lgbm",
    "months": 1
}

# 多模型对比预测
POST /api/predict/multi
{
    "product_id": 1,
    "model_types": ["prophet", "lgbm", "transformer"],
    "months": 1
}
```

### 状态查询接口

```bash
# LightGBM 全局模型状态
GET /api/training/lgbm/global/status

# Transformer 全局模型状态
GET /api/training/transformer/global/status

# 训练统计状态
GET /api/training/status
```

## 使用流程

### 1. 导入数据

1. 准备 CSV 文件，包含以下列：
   - `sku`（必填）：商品编码
   - `record_date`（必填）：记录日期
   - `purchase_price`（必填）：采购价格
   - `market_price`（可选）：市场价格
   - `order_quantity`（可选）：订单量
   - `shipping_cost`（可选）：运费

2. 在前端「数据管理」页面上传 CSV 文件

### 2. 训练模型

#### Prophet 模型训练

1. 进入「模型训练」页面
2. 选择要训练的商品
3. 点击「训练 Prophet」按钮

#### 全局模型训练

1. 进入「模型训练」页面
2. 点击「全局训练 LightGBM」或「全局训练 Transformer」按钮
3. 等待训练完成

### 3. 执行预测

1. 进入「预测中心」页面
2. 选择要预测的商品
3. 勾选要使用的模型
4. 点击「开始预测」按钮
5. 查看预测结果和置信区间

## 配置说明

主要配置文件：`backend/app/config.py`

```python
# Prophet 参数
PROPHET_DEFAULT_PARAMS = {
    "seasonality_mode": "multiplicative",
    "yearly_seasonality": True,
    "weekly_seasonality": False,
}

# LightGBM 参数
LGBM_DEFAULT_PARAMS = {
    "n_estimators": 150,
    "num_leaves": 31,
    "learning_rate": 0.05,
}

# Transformer 参数
TRANSFORMER_DEFAULT_PARAMS = {
    "d_model": 64,
    "nhead": 4,
    "num_layers": 3,
    "seq_len": 12,           # 输入序列长度
    "embedding_dim": 32,     # 商品嵌入维度
    "pretrain_epochs": 200,  # 训练轮次
    "learning_rate": 0.001,
}
```

## 详细文档

更详细的训练和预测逻辑说明，请参阅：

- [模型训练与预测逻辑详解](docs/MODEL_TRAINING_PREDICTION.md)

## 依赖安装

### 后端依赖

```bash
# 基础依赖
pip install fastapi uvicorn sqlalchemy pydantic python-multipart

# 机器学习依赖
pip install prophet lightgbm scikit-learn pandas numpy

# Transformer 依赖（可选）
pip install torch
```

### 前端依赖

```bash
npm install vue vue-router pinia element-plus axios
npm install -D typescript vite @vitejs/plugin-vue
```

## 开发指南

### 添加新的预测模型

1. 在 `backend/app/predictors/` 创建新的预测器文件
2. 继承 `BasePredictor` 类（单商品模型）或创建独立类（全局模型）
3. 实现必要的方法：
   - `train()`：训练模型
   - `predict()`：预测
   - `_serialize_model()`：序列化
   - `_deserialize_model()`：反序列化
4. 在 `backend/app/predictors/__init__.py` 注册模型
5. 在 `backend/app/routers/training.py` 和 `predict.py` 添加相关接口

### 添加新的 API 接口

1. 在 `backend/app/routers/` 创建或修改路由文件
2. 定义接口处理函数
3. 在 `backend/app/main.py` 注册路由

## 常见问题

### Q: 模型训练失败，提示数据不足？

A: 不同模型对数据量有不同要求：
- Prophet：最少 3 条记录
- LightGBM：最少 6 条记录/商品
- Transformer：最少 13 条记录/商品（seq_len + 1）

### Q: 全局模型预测时提示"商品不在训练范围内"？

A: 全局模型只能预测训练时包含的商品。对于新商品：
1. 执行增量更新（`POST /api/training/{model}/incremental`）
2. 或重新执行全局训练

### Q: 如何查看模型训练效果？

A: 访问模型状态接口：
- LightGBM：`GET /api/training/lgbm/global/status`
- Transformer：`GET /api/training/transformer/global/status`

返回的 `metrics` 字段包含 MAE、RMSE、MAPE、R² 等评估指标。

## 许可证

MIT License
