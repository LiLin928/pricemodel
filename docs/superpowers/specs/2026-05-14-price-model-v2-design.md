---
name: PriceModel V2 设计方案
description: FastAPI + Vue 3 SPA 多模型价格预测系统重设计
type: project
---

# PriceModel V2 设计方案

> 日期：2026-05-14
> 状态：设计稿
> 前置项目：[PriceModel V1](2026-03-30-price-prediction-model-design.md)

---

## 一、项目概述

### 1.1 定位

从零开始全新设计的多维价格预测系统。基于商品的进价历史、订单数量、类别等多维度特征，使用 Prophet / LightGBM / Transformer 三种模型预测未来商品价格。

### 1.2 核心能力

| 能力 | 说明 |
|------|------|
| 多维特征管理 | 商品属性、进价、订单量、供应商、运费、账期等多维数据录入 |
| 三种预测模型 | Prophet（时间序列）/ LightGBM（多因子回归）/ Transformer（深度学习） |
| 多模型对比 | 同一商品多模型同步预测，对比结果选最优 |
| 特征重要性分析 | LightGBM 原生特征权重，解释预测依据 |
| 批量导入 | CSV 批量导入价格历史数据 |
| 可视化看板 | Vue 3 + Plotly 价格趋势、预测对比图表 |

---

## 二、技术栈

| 层级 | 技术 | 用途 |
|------|------|------|
| 前端框架 | Vue 3 + Vite + Vue Router | SPA 应用框架 |
| 状态管理 | Pinia | 前端状态管理 |
| HTTP 客户端 | Axios | API 通信 |
| 图表 | Plotly.js (via vue-plotly) | 趋势图、对比图、置信区间图 |
| UI 组件 | 自建组件 + 轻量 UI 库 | 保持轻量可控 |
| Web 框架 | FastAPI 0.124+ | REST API |
| 数据库 ORM | SQLAlchemy 2.0+ | 数据持久化 |
| 数据库 | SQLite (WAL 模式) | 轻量嵌入式 |
| 数据验证 | Pydantic 2.5+ | 请求/响应验证 |
| 时间序列 | Prophet 1.3+ | 季节性趋势预测 |
| 梯度提升 | LightGBM 4.6+ | 多因子回归 |
| 深度学习 | PyTorch 2.11+ / Transformer | 复杂模式识别 |
| 文本特征 | scikit-learn 1.8+ (LabelEncode/TF-IDF) | 类别/商品名编码 |
| 测试 | pytest 9.0+ | 单元测试 |

---

## 三、数据模型

### 3.1 核心表设计

**Category（多级分类表）**

| 字段 | 类型 | 说明 |
|------|------|------|
| id | INTEGER PK | 主键，自增 |
| name | VARCHAR(50) NOT NULL | 分类名称 |
| parent_id | INTEGER FK NULL | 父分类 ID，null=顶级 |
| level | INTEGER DEFAULT 1 | 层级（1=大类, 2=中类, 3=小类） |
| created_at | DATETIME | 创建时间 |

示例：原材料(1) → 金属(2) → 钢材(3)

**Supplier（供应商表）**

| 字段 | 类型 | 说明 |
|------|------|------|
| id | INTEGER PK | 主键，自增 |
| name | VARCHAR(100) NOT NULL | 供应商名称 |
| region | VARCHAR(50) | 所属区域 |
| tier | VARCHAR(10) DEFAULT 'B' | 等级（A/B/C） |
| contact | VARCHAR(100) | 联系方式 |
| created_at | DATETIME | 创建时间 |

**Product（商品表）**

| 字段 | 类型 | 说明 |
|------|------|------|
| id | INTEGER PK | 主键，自增 |
| name | VARCHAR(100) NOT NULL | 商品名称 |
| sku | VARCHAR(50) UNIQUE | SKU 编码 |
| category_id | INTEGER FK | 关联分类（可关联到小类） |
| brand | VARCHAR(100) | 品牌 |
| spec | VARCHAR(200) | 规格型号 |
| unit | VARCHAR(20) DEFAULT '个' | 计量单位 |
| min_order_qty | FLOAT DEFAULT 1 | 最小起订量 |
| status | VARCHAR(10) DEFAULT 'active' | 状态（active/inactive） |
| created_at | DATETIME | 创建时间 |
| updated_at | DATETIME | 更新时间 |

**PriceRecord（价格记录表 — 核心训练数据）**

| 字段 | 类型 | 说明 |
|------|------|------|
| id | INTEGER PK | 主键，自增 |
| product_id | INTEGER FK NOT NULL | 关联商品 |
| supplier_id | INTEGER FK | 关联供应商 |
| record_date | DATE NOT NULL | 记录日期（年月） |
| purchase_price | FLOAT NOT NULL | **进价**（预测目标） |
| market_price | FLOAT | 市场价（特征） |
| order_quantity | FLOAT | 订单数量（特征） |
| shipping_cost | FLOAT | 运费（特征） |
| payment_days | INTEGER DEFAULT 30 | 账期天数（特征） |
| currency | VARCHAR(10) DEFAULT 'CNY' | 货币 |
| notes | TEXT | 备注 |
| created_at | DATETIME | 创建时间 |

**Prediction（预测结果表）**

| 字段 | 类型 | 说明 |
|------|------|------|
| id | INTEGER PK | 主键，自增 |
| product_id | INTEGER FK NOT NULL | 关联商品 |
| predict_date | DATE NOT NULL | 预测目标月份 |
| predicted_price | FLOAT NOT NULL | 预测价格 |
| model_type | VARCHAR(20) NOT NULL | 模型类型（prophet/lgbm/transformer） |
| confidence_lower | FLOAT | 置信下限 |
| confidence_upper | FLOAT | 置信上限 |
| feature_importance | TEXT JSON | 特征重要性（JSON 串） |
| model_version | VARCHAR(50) | 模型版本 |
| created_at | DATETIME | 创建时间 |

### 3.2 关系图

```
Category 1:N Product
Supplier 1:N PriceRecord
Product  1:N PriceRecord
Product  1:N Prediction
```

---

## 四、系统架构

### 4.1 分层架构

```
┌─────────────────────────────────────────────────────────┐
│                    Vue 3 SPA Frontend                    │
│  ┌──────────┬───────────┬───────────┬─────────────────┐ │
│  │ 商品管理  │ 价格录入   │ 预测中心   │ 结果分析        │ │
│  │ Products  │ Prices    │ Predict   │ Analysis        │ │
│  └────┬─────┴────┬──────┴────┬──────┴────────┬────────┘ │
│       │          │           │               │          │
│  ┌────┴──────────┴───────────┴───────────────┴────┐   │
│  │          Axios REST Client (api/)              │   │
│  └────────────────────────┬──────────────────────┘   │
└───────────────────────────┬───────────────────────────┘
                            │
┌───────────────────────────┴───────────────────────────┐
│                    FastAPI Backend                     │
│                                                       │
│  ┌──────────────────────────────────────────────────┐ │
│  │              Router Layer (routers/)              │ │
│  │  /api/products  /api/prices  /api/predict  ...   │ │
│  └──────┬──────────────────────────────────┬────────┘ │
│         │                                  │          │
│  ┌──────┴──────┐            ┌──────────────┴──────┐   │
│  │  CRUD Layer  │            │   Predictor Layer   │   │
│  │  crud/       │            │  predictors/        │   │
│  │  models/     │            │  ├── base.py        │   │
│  │  schemas/    │            │  ├── prophet_pred   │   │
│  │              │            │  ├── lgbm_pred      │   │
│  │              │            │  └── transformer_pred│   │
│  └──────┬───────┘            └──────────┬──────────┘   │
│         │                               │             │
│  ┌──────┴──────┐            ┌──────────┴──────────┐   │
│  │   SQLite    │            │   Model Files        │   │
│  │  (WAL)      │            │  *.pkl.gz / *.json   │   │
│  └─────────────┘            └─────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

### 4.2 核心设计模式

1. **模板方法模式**（BasePredictor）
   - 基类提供 save_model / load_model / get_model_info / train_and_predict
   - 子类实现 train / predict / _prepare_data / _serialize_model / _deserialize_model

2. **工厂函数**（get_predictor）
   - 统一创建不同预测器实例
   - 支持 "prophet" / "lgbm" / "transformer" 三种类型

3. **仓库模式**（CRUD 层）
   - 数据库操作与业务逻辑分离
   - 路由层只调用 CRUD 函数，不直接操作 ORM

### 4.3 前后端通信

- **开发模式**：前端 `:5173` → Vite Proxy → 后端 `:8000`
- **部署模式**：Vue `npm run build` → 产物放入 `backend/app/static` → uvicorn 单进程托管
- **数据格式**：JSON
- **长时间任务**：模型训练通过同步接口（FastAPI 异步支持），训练完成后返回结果

---

## 五、预测引擎设计

### 5.1 特征工程

**通用特征（所有模型共享的数据准备阶段）**

```python
def prepare_features(price_records):
    """从 PriceRecord 列表生成特征 DataFrame"""
    features = pd.DataFrame()
    
    # 时间特征
    features['year'] = df['record_date'].dt.year
    features['month'] = df['record_date'].dt.month
    features['quarter'] = (df['record_date'].dt.month - 1) // 3 + 1
    features['month_sin'] = sin(2π * month / 12)
    features['month_cos'] = cos(2π * month / 12)
    features['is_peak_season'] = month in [7,8,9]
    features['is_low_season'] = month in [1,2,3]
    
    # 滞后特征（LightGBM/Transformer 用）
    features['lag_1'] = purchase_price.shift(1)   # 前1个月
    features['lag_2'] = purchase_price.shift(2)   # 前2个月
    features['lag_3'] = purchase_price.shift(3)
    features['lag_6'] = purchase_price.shift(6)
    
    # 移动平均（LightGBM/Transformer 用）
    features['ma_3'] = purchase_price.rolling(3).mean()
    features['ma_6'] = purchase_price.rolling(6).mean()
    
    # 价格比率
    features['price_to_market_ratio'] = purchase_price / market_price
    
    # 类别编码
    features['category_encoded'] = label_encode(category_path)
    features['supplier_tier_encoded'] = label_encode(supplier_tier)
    
    return features
```

### 5.2 Prophet（时间序列）

| 项目 | 内容 |
|------|------|
| 输入 | ds=日期, y=进价, 额外回归变量 |
| 额外回归变量 | 订单数量(order_quantity)、市场价(market_price)、是否旺季 |
| 参数 | seasonality_mode=multiplicative, yearly_seasonality=True |
| 数据要求 | 至少 3 个月历史数据，推荐 12 个月以上 |
| 适用场景 | 季节性明显的商品，如农副产品、建筑材料 |

```python
class ProphetPredictor(BasePredictor):
    MODEL_TYPE = "prophet"
    
    def _prepare_data(self, db):
        # ds=日期, y=进价, extra_regressors=[订单量, 市场价]
        
    def train(self, db):
        model = Prophet(seasonality_mode='multiplicative', ...)
        model.add_regressor('order_quantity')
        model.add_regressor('market_price')
        model.fit(df)
```

### 5.3 LightGBM（多因子回归 — 主力模型）

| 项目 | 内容 |
|------|------|
| 输入 | 全部特征（时间+滞后+类别+数值） |
| 参数 | n_estimators=150, num_leaves=31, learning_rate=0.05 |
| 保存格式 | .pkl.gz（gzip + pickle 压缩） |
| 优势 | 训练极快，支持类别特征，原生特征重要性 |
| 适用场景 | 多因素影响的通用场景 |

```python
class LightGBMPredictor(BasePredictor):
    MODEL_TYPE = "lgbm"
    
    def _create_features(self, df):
        features = ['year', 'month', 'quarter', 'month_sin', 'month_cos',
                    'is_peak_season', 'is_low_season',
                    'lag_1', 'lag_2', 'lag_3', 'lag_6',
                    'ma_3', 'ma_6',
                    'order_quantity', 'shipping_cost', 'payment_days',
                    'market_price', 'price_to_market_ratio',
                    'category_encoded', 'supplier_tier_encoded']
        return features
```

### 5.4 Transformer（深度学习）

#### 5.4.1 两阶段训练策略（借鉴 LLM 范式）

```text
第一阶段：预训练 (Pre-train)
  数据：全部商品的所有历史价格数据
  目标：学习通用价格模式、季节性规律、类别间价格关联
  产物：基础模型 checkpoint (base_model.pth)
  适用：充分利用跨商品数据，提升小样本商品预测效果

第二阶段：微调 (Fine-tune)
  数据：单个商品的特定历史价格数据
  目标：适配该商品特有的价格波动模式
  方式：加载预训练权重 → 冻结部分层 → 小学习率微调
  优势：仅需 6 个月+ 数据即可达到较好效果
```

#### 5.4.2 模型规格

| 项目 | 内容 |
|------|------|
| 输入 | 滑动窗口序列（默认 seq_len=12 个月） |
| 架构 | Encoder-only + 位置编码 + 全连接层 |
| 训练 | 预训练 200 epochs / 微调 50 epochs, Adam 优化器 |
| 保存格式 | **.pth**（PyTorch 原生，仅保存 state_dict + 模型配置） |
| 适用场景 | 数据量大（>36 个月），模式复杂 |

```python
class TimeSeriesTransformer(nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=3):
        self.positional_encoding = PositionalEncoding(d_model)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, nhead), num_layers)
        self.fc = nn.Linear(d_model, 1)
    
    def save_to_pth(self, path):
        """保存为 .pth 格式"""
        torch.save({
            'model_state_dict': self.state_dict(),
            'input_dim': self.input_dim,
            'd_model': self.d_model,
            'nhead': self.nhead,
            'num_layers': self.num_layers,
        }, path)
    
    @classmethod
    def load_from_pth(cls, path):
        """从 .pth 加载"""
        checkpoint = torch.load(path)
        model = cls(
            input_dim=checkpoint['input_dim'],
            d_model=checkpoint['d_model'],
            nhead=checkpoint['nhead'],
            num_layers=checkpoint['num_layers'],
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        return model
```

#### 5.4.3 预训练/微调 API

| 方法 | 路径 | 功能 |
|------|------|------|
| POST | /api/models/pretrain/transformer | 触发预训练（全量数据） |
| POST | /api/models/finetune/{product_id} | 微调指定商品 |
| GET | /api/models/pretrain/status | 预训练状态查询 |

### 5.5 统一接口

所有预测器返回统一格式（模板方法保证）：

```json
{
    "predict_date": "2026-06-01",
    "predicted_price": 1250.50,
    "confidence_lower": 1180.00,
    "confidence_upper": 1320.00,
    "feature_importance": {
        "order_quantity": 0.35,
        "lag_1": 0.28,
        "market_price": 0.15,
        "category_encoded": 0.12,
        "month": 0.10
    },
    "model_type": "lgbm",
    "model_version": "20260514_120000",
    "message": "LightGBM 模型训练完成，预测下月进价: 1250.50"
}
```

---

## 六、API 接口设计

### 6.1 商品管理

| 方法 | 路径 | 功能 |
|------|------|------|
| GET | /api/products | 商品列表（支持搜索、分类筛选） |
| POST | /api/products | 创建商品 |
| GET | /api/products/{id} | 商品详情 |
| PUT | /api/products/{id} | 编辑商品 |
| DELETE | /api/products/{id} | 删除商品 |
| GET | /api/products/{id}/prices | 价格历史 |
| POST | /api/products/{id}/prices | 添加价格记录 |
| GET | /api/products/{id}/predictions | 预测结果 |

### 6.2 分类与供应商

| 方法 | 路径 | 功能 |
|------|------|------|
| GET | /api/categories | 分类列表 |
| GET | /api/categories/tree | 分类树（多级嵌套） |
| POST | /api/categories | 创建分类 |
| GET | /api/suppliers | 供应商列表 |
| POST | /api/suppliers | 创建供应商 |
| PUT | /api/suppliers/{id} | 编辑供应商 |

### 6.3 价格记录

| 方法 | 路径 | 功能 |
|------|------|------|
| POST | /api/prices/batch-import | CSV 批量导入 |
| DELETE | /api/prices/{id} | 删除记录 |

### 6.4 预测

| 方法 | 路径 | 功能 |
|------|------|------|
| POST | /api/predict | 触发预测（选商品+模型） |
| POST | /api/predict/multi | 多模型对比预测 |
| GET | /api/predictions | 全部预测历史 |
| GET | /api/models/{product_id}/info | 模型状态 |
| POST | /api/models/{product_id}/save | 保存模型 |
| POST | /api/models/{product_id}/load | 加载模型 |
| GET | /api/models/{product_id}/importance | 特征重要性 |

### 6.5 分析

| 方法 | 路径 | 功能 |
|------|------|------|
| GET | /api/analysis/comparison | 多模型预测对比 |
| GET | /api/analysis/trend | 价格趋势分析 |

---

## 七、前端页面设计

### 7.1 页面结构

```
├── /                    → Dashboard（概览看板）
├── /products            → 商品管理（CRUD + 分类筛选）
├── /products/:id        → 商品详情（价格历史 + 趋势图）
├── /prices              → 价格录入（按商品 + 批量导入）
├── /predict             → 预测中心（选商品+模型+触发+结果）
├── /analysis            → 结果分析（多模型对比 + 特征分析）
├── /suppliers           → 供应商管理
└── /categories          → 分类管理
```

### 7.2 关键交互流程

**预测流程：**

```
选择商品 → 选择模型(Prophet/LightGBM/Transformer/全部对比)
         → 点击「开始预测」
         → 后端训练+预测（同步接口）
         → 展示结果（价格 + 置信区间 + 特征重要性）
         → 可选：保存模型
```

**价格录入流程：**

```
选择商品 → 填写(日期/进价/订单量/市场价/运费/供应商)
         → 提交 → 更新价格趋势图

或：下载CSV模板 → 批量填写 → 上传 → 预览 → 确认导入
```

### 7.3 UI 组件树

```
App.vue
├── AppNav.vue              (顶部导航)
├── Dashboard.vue           (概览看板)
│   ├── StatCard.vue         (统计卡片)
│   └── PriceTrendChart.vue  (价格趋势图 - Plotly)
├── Products.vue            (商品管理)
│   ├── ProductTable.vue     (商品表格)
│   ├── ProductForm.vue      (商品表单弹窗)
│   └── CategoryFilter.vue   (分类筛选树)
├── ProductDetail.vue        (商品详情)
│   └── PriceHistoryChart.vue (价格历史折线图)
├── PriceRecords.vue         (价格录入)
│   ├── PriceForm.vue        (价格表单)
│   └── BatchImport.vue      (CSV 批量导入)
├── Predict.vue              (预测中心)
│   ├── ModelSelector.vue    (模型选择卡片)
│   ├── PredictResult.vue    (预测结果展示)
│   └── ConfidenceChart.vue  (置信区间图)
├── Analysis.vue             (结果分析)
│   ├── ModelComparison.vue  (多模型对比图)
│   └── FeatureImportance.vue(特征重要性柱状图)
└── Suppliers.vue            (供应商管理)
```

---

## 八、项目结构

```
PriceModel/
├── backend/
│   ├── app/
│   │   ├── main.py               # FastAPI 入口 + CORS
│   │   ├── config.py              # 统一配置
│   │   ├── database.py            # 数据库引擎
│   │   ├── models/
│   │   │   ├── __init__.py
│   │   │   ├── product.py
│   │   │   ├── price_record.py
│   │   │   ├── supplier.py
│   │   │   ├── category.py
│   │   │   └── prediction.py
│   │   ├── schemas/
│   │   │   ├── __init__.py
│   │   │   ├── product.py
│   │   │   ├── price_record.py
│   │   │   └── prediction.py
│   │   ├── crud/
│   │   │   ├── __init__.py
│   │   │   ├── product.py
│   │   │   ├── price_record.py
│   │   │   └── prediction.py
│   │   ├── routers/
│   │   │   ├── __init__.py
│   │   │   ├── products.py
│   │   │   ├── prices.py
│   │   │   ├── suppliers.py
│   │   │   ├── categories.py
│   │   │   ├── predict.py
│   │   │   └── analysis.py
│   │   ├── predictors/
│   │   │   ├── __init__.py
│   │   │   ├── base.py
│   │   │   ├── prophet_predictor.py
│   │   │   ├── lgbm_predictor.py
│   │   │   └── transformer_predictor.py
│   │   ├── utils/
│   │   │   └── __init__.py
│   │   └── mock_data.py
│   ├── data/
│   ├── models_storage/
│   ├── requirements.txt
│   └── pyproject.toml
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── api/
│   │   │   ├── products.js
│   │   │   ├── prices.js
│   │   │   ├── predict.js
│   │   │   ├── suppliers.js
│   │   │   └── categories.js
│   │   ├── components/
│   │   │   ├── AppNav.vue
│   │   │   ├── StatCard.vue
│   │   │   ├── PriceTrendChart.vue
│   │   │   └── ModelSelector.vue
│   │   ├── views/
│   │   │   ├── Dashboard.vue
│   │   │   ├── Products.vue
│   │   │   ├── ProductDetail.vue
│   │   │   ├── PriceRecords.vue
│   │   │   ├── Predict.vue
│   │   │   ├── Analysis.vue
│   │   │   └── Suppliers.vue
│   │   ├── stores/
│   │   ├── router/
│   │   │   └── index.js
│   │   ├── App.vue
│   │   └── main.js
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── run.py                     # 一键启动脚本
└── README.md
```

---

## 九、数据验证与清洗

### 9.1 CSV 批量导入管线

借鉴 LLM 训练中数据处理管线的理念，价格数据批量导入构建完整的验证-清洗-入库管线：

```text
上传CSV → 格式校验 → 逐行验证 → 清洗修复 → 预览 → 用户确认 → 批量入库
                                     ↓ 失败
                              返回错误报告（行号+字段+原因）
```

### 9.2 验证规则

| 场景 | 规则 | 处理方式 |
|------|------|----------|
| 必填字段为空 | purchase_price / record_date 不可为空 | 拒绝该行，标记错误 |
| 进价 <= 0 | purchase_price > 0 | 拒绝该行 |
| 订单数量 < 0 | order_quantity >= 0 | 自动取 0 |
| 日期格式错误 | 必须为 YYYY-MM 或 YYYY-MM-DD | 拒绝该行 |
| 进价异常偏离 | 超出历史均值加减5倍标准差 | 警告但仍入库，标记为异常 |
| 重复记录 | 同一商品+同一月份已存在 | 选项：覆盖/跳过/报错 |
| SKU 不存在 | 商品表中未找到对应 SKU | 拒绝该行 |
| 数值字段含文本 | purchase_price 中出现非数字 | 拒绝该行 |

### 9.3 导入结果反馈

```json
{
    "total_rows": 100,
    "success_rows": 95,
    "failed_rows": 5,
    "errors": [
        {"row": 12, "field": "purchase_price", "reason": "非数字"}
    ],
    "warnings_list": [
        {"row": 23, "field": "purchase_price", "reason": "超出范围"}
    ]
}
```

### 9.4 CSV 模板

前端提供下载模板功能：

```csv
sku,record_date,purchase_price,market_price,order_quantity,shipping_cost,payment_days,supplier_name
STEEL-001,2026-01,1200.50,1250.00,100,50.00,30,某钢厂
```

---

## 十、模型评估指标

### 10.1 核心指标

| 指标 | 公式 | 用途 | 越优方向 |
|------|------|------|----------|
| MAE | mean(abs(y - y_pred)) | 平均绝对误差 | 越小越好 |
| RMSE | sqrt(mean((y - y_pred)^2)) | 对大误差惩罚更强 | 越小越好 |
| MAPE | mean(abs((y - y_pred)/y)) * 100% | 相对百分比误差 | 越小越好 |
| R2 | 1 - SS_res / SS_tot | 拟合优度 | 越接近1越好 |

### 10.2 评估策略

- 按时间分割（前80%训练，后20%验证），避免未来信息泄露
- 滚动回测：每月生成预测并与实际值对比
- 每次训练后自动计算指标，在 Analysis 页面展示

### 10.3 评估结果持久化

模型保存时将评估指标写入元数据 JSON：

```json
{
    "model_type": "lgbm",
    "model_version": "20260514_120000",
    "metrics": {
        "mae": 23.50,
        "rmse": 31.20,
        "mape": 4.8,
        "r2": 0.92,
        "train_samples": 36,
        "test_samples": 9
    }
}
```

---

## 十一、模型重训练策略

### 11.1 训练触发方式

| 方式 | 触发条件 | 说明 |
|------|----------|------|
| 手动触发 | 用户点击开始预测 | 默认方式 |
| 新数据提示 | 录入新价格后 | 前端提示建议重新预测 |
| 定时重训练 | 每月1日 | 可选，通过调度器实现 |

### 11.2 训练策略

- 增量训练：LightGBM 支持 warm_start，新数据可增量更新
- 全量重训：Prophet/Transformer 仅支持全量重训
- Transformer 每 10 epochs 保存 checkpoint，训练中断可恢复

---

## 十二、用户认证

### 12.1 定位

本项目定位为个人/小团队工具，默认无用户认证系统。

### 12.2 场景建议

| 场景 | 建议 |
|------|------|
| 个人本地使用 | 默认无密码，绑定 127.0.0.1 |
| 内网小团队 | 增加 API Key 或 Basic Auth |
| 公网访问 | 前置 Nginx + HTTPS |

---

## 十三、日志与监控

### 13.1 日志系统

借鉴 LLM 训练的结构化日志设计：

```python
import logging
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("logs/pricemodel.log")],
    level=logging.INFO
)
```

### 13.2 日志分类

| 类型 | 记录内容 | 级别 |
|------|----------|------|
| 系统运行 | 应用启动/关闭 | INFO |
| 模型训练 | 开始/完成、epoch loss、评估指标 | INFO |
| 预测异常 | 数据不足、模型加载失败 | WARNING |
| 数据导入 | CSV 验证错误 | WARNING |
| 系统错误 | 未捕获异常 | ERROR |

### 13.3 异常处理流程

```text
预测失败 → 捕获异常 → 记录日志 → 返回友好错误 → 前端展示提示
训练中断 → 检测 checkpoint → 恢复训练 → 记录恢复日志
CSV导入失败 → 逐行验证 → 聚合错误 → 返回行级报告
```

---

## 十四、数据导出

### 14.1 导出接口

| 方法 | 路径 | 功能 |
|------|------|------|
| GET | /api/export/prices/csv | 导出价格记录 CSV |
| GET | /api/export/predictions/csv | 导出预测结果 CSV |
| GET | /api/export/report/xlsx | 导出完整报表 |

### 14.2 前端交互

Analysis 和 Predict 页面提供导出按钮，支持当前筛选结果或全部数据导出。

---

## 十五、开发与部署

### 15.1 开发环境

```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000

cd frontend
npm install
npm run dev
```

### 15.2 生产部署

```bash
cd frontend
npm run build
cd ../backend
mkdir -p logs
python run.py
```

---

## 十六、测试策略

| 层级 | 测试内容 | 工具 |
|------|----------|------|
| 单元测试 | Predictor 初始化/训练/预测/异常 | pytest |
| 单元测试 | CRUD 操作 | pytest + mock |
| 单元测试 | CSV 导入验证逻辑 | pytest |
| 单元测试 | 评估指标计算 | pytest |
| 集成测试 | API 端点 | pytest + httpx |
| 组件测试 | Vue 组件渲染/交互 | Vitest |

---

## 十七、关键约定

1. 依赖管理：使用 requirements.txt 锁定版本
2. 模型文件格式：各模型使用原生格式保存。Prophet=.json, LightGBM=.pkl.gz, Transformer=.pth（含 state_dict + 结构配置）。元数据使用 .json 单独保存。统一目录: models_storage/{product_id}/{model_type}/
3. 模型评估持久化：每次训练后将 MAE/RMSE/MAPE/R2 写入模型元数据
4. 错误处理：区分 ImportError / ValueError / RuntimeError / FileNotFoundError
5. 可选依赖：LightGBM / PyTorch 缺失时不影响应用启动
6. API 前缀：REST API 以 /api/ 开头
7. CORS：开发模式允许 localhost:5173 跨域
8. 时间字段：YYYY-MM-DD 格式，按月粒度存储
9. 日志目录：统一写入 logs/，按天滚动，保留30天
10. CSV 模板：统一表头格式，日期 YYYY-MM
