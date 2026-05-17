---
name: 全局 Transformer 模型设计
description: 将 Transformer 模型改为全局统一模型，通过商品 Embedding 区分不同商品
type: project
---

# 全局 Transformer 模型设计方案

> 日期：2026-05-15
> 状态：设计稿
> 前置项目：[PriceModel V2](2026-05-14-price-model-v2-design.md)

---

## 一、背景与目标

### 1.1 当前问题

当前 Transformer 模型架构：
- 每个商品单独训练一个模型
- 模型保存在 `models_storage/{product_id}/transformer/`
- 商品数量增加时，模型数量线性增长
- 小样本商品（数据 <12 个月）预测效果差
- 无法利用跨商品的价格模式关联

### 1.2 目标

将 Transformer 模型改为全局统一模型：
- **一个模型覆盖所有商品**
- 通过商品 Embedding 区分不同商品的价格特征
- 全量训练 + 增量更新模式
- 充分利用跨商品数据，提升小样本商品预测效果

---

## 二、模型架构

### 2.1 TimeSeriesTransformer 改动

**新增参数**：
```python
class TimeSeriesTransformer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_products: int,        # 新增：商品总数
        embedding_dim: int = 32,  # 新增：embedding 维度
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 3,
    ):
        super().__init__()

        # 商品 Embedding 层
        self.product_embedding = nn.Embedding(num_products, embedding_dim)

        # 输入投影（包含 embedding 维度）
        self.input_proj = nn.Linear(input_dim + embedding_dim, d_model)

        # 位置编码 + Transformer Encoder（保持不变）
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)

        # 输出层
        self.fc = nn.Linear(d_model, 1)
```

**前向传播改动**：
```python
def forward(self, x: torch.Tensor, product_ids: torch.Tensor):
    """
    Args:
        x: (batch, seq_len, input_dim) 时间序列特征
        product_ids: (batch,) 商品 ID tensor
    Returns:
        (batch,) 预测价格
    """
    # 1. 获取商品 embedding
    product_emb = self.product_embedding(product_ids)  # (batch, embedding_dim)

    # 2. 扩展 embedding 到每个时间步
    product_emb = product_emb.unsqueeze(1).expand(-1, x.size(1), -1)  # (batch, seq_len, embedding_dim)

    # 3. 拼接时间特征 + embedding
    x = torch.cat([x, product_emb], dim=-1)  # (batch, seq_len, input_dim + embedding_dim)

    # 4. 投影 + Transformer Encoder
    x = self.input_proj(x)
    x = self.pos_encoder(x)
    x = self.transformer_encoder(x)

    # 5. 取最后时间步输出
    x = x[:, -1, :]
    return self.fc(x).squeeze(-1)
```

### 2.2 模型结构图

```
输入:
  ┌─────────────────────────────────────────┐
  │ 时间序列特征 (batch, seq_len, feature_dim)│
  │ 商品 ID (batch,)                         │
  └─────────────────────────────────────────┘
                    │
                    ▼
  ┌─────────────────────────────────────────┐
  │ Embedding 层: product_id → 32维向量      │
  │ 扩展到每个时间步                          │
  └─────────────────────────────────────────┘
                    │
                    ▼
  ┌─────────────────────────────────────────┐
  │ Concat: 时间特征 + embedding             │
  │ (batch, seq_len, feature_dim + 32)      │
  └─────────────────────────────────────────┘
                    │
                    ▼
  ┌─────────────────────────────────────────┐
  │ Linear: 投影到 d_model=64                │
  └─────────────────────────────────────────┘
                    │
                    ▼
  ┌─────────────────────────────────────────┐
  │ PositionalEncoding + TransformerEncoder │
  │ 3 layers, 4 heads                        │
  └─────────────────────────────────────────┘
                    │
                    ▼
  ┌─────────────────────────────────────────┐
  │ 取最后时间步 → Linear → 预测价格         │
  └─────────────────────────────────────────┘
```

---

## 三、数据准备

### 3.1 全量训练数据收集

```python
def collect_global_training_data(db: Session):
    """收集所有商品的训练数据"""

    from app.models.product import Product

    products = db.query(Product).filter(Product.status == "active").all()
    product_ids = [p.id for p.id in products]

    # 创建 product_id → embedding_index 映射
    product_encoder = {pid: idx for idx, pid in enumerate(product_ids)}

    all_sequences = []
    all_targets = []
    all_product_indices = []

    for product in products:
        predictor = TransformerPredictor(product.id)
        try:
            df = predictor._prepare_data(db)
            X, y = predictor._df_to_sequences(df)

            # 记录每个样本对应的商品 embedding index
            product_idx = product_encoder[product.id]
            for i in range(len(X)):
                all_sequences.append(X[i])
                all_targets.append(y[i])
                all_product_indices.append(product_idx)
        except ValueError as e:
            logger.warning(f"跳过 product_id={product.id}: {e}")

    return {
        "X": np.array(all_sequences),
        "y": np.array(all_targets),
        "product_indices": np.array(all_product_indices),
        "product_encoder": product_encoder,
        "num_products": len(product_ids),
    }
```

### 3.2 增量更新数据收集

```python
def collect_incremental_data(db: Session, product_encoder: dict):
    """收集新增数据的训练样本"""

    # 检测有新数据的商品
    new_records = db.query(PriceRecord).filter(
        PriceRecord.created_at > last_training_time
    ).all()

    affected_products = set(r.product_id for r in new_records)

    sequences = []
    targets = []
    product_indices = []

    for product_id in affected_products:
        if product_id not in product_encoder:
            # 新商品：需要扩展 embedding 表
            new_idx = len(product_encoder)
            product_encoder[product_id] = new_idx

        predictor = TransformerPredictor(product_id)
        df = predictor._prepare_data(db)
        X, y = predictor._df_to_sequences(df)

        product_idx = product_encoder[product_id]
        for i in range(len(X)):
            sequences.append(X[i])
            targets.append(y[i])
            product_indices.append(product_idx)

    return np.array(sequences), np.array(targets), np.array(product_indices)
```

---

## 四、训练流程

### 4.1 全量训练

```
触发方式: POST /api/training/transformer/global

流程:
  1. 收集所有商品的训练数据（见 3.1）
  2. 创建全局 StandardScaler（fit 所有特征）
  3. 构建 TimeSeriesTransformer（传入 num_products）
  4. 训练 200 epochs（默认 pretrain_epochs）
  5. 评估：按商品分组计算各自 metrics
  6. 保存模型到 models_storage/global/transformer/
```

### 4.2 增量更新

```
触发方式: POST /api/training/transformer/incremental

流程:
  1. 加载全局模型 + product_encoder
  2. 检测新入库的 PriceRecord（created_at > last_training_time）
  3. 收集受影响商品的最新序列数据
  4. 处理新商品：扩展 embedding 表
  5. 设置小学习率 (lr=0.0001)
  6. 可选：冻结 embedding 层权重
  7. 训练 5-10 epochs
  8. 保存更新后的模型
```

### 4.3 冻结策略

增量更新时可选择冻结策略：

| 策略 | 说明 | 适用场景 |
|------|------|----------|
| 全部冻结 embedding | 只更新 Transformer Encoder | 新数据主要修正时间模式 |
| 全部不冻结 | embedding + Encoder 都更新 | 有大量新商品或价格模式变化大 |
| 冻结前2层 Encoder | 只更新最后一层 + embedding | 平衡稳定性与适应性 |

---

## 五、存储结构

### 5.1 目录变更

**原结构（废弃）**：
```
models_storage/
├── 76/
│   └── transformer/
│       ├── model.pth
│       └── metadata.json
├── 77/
│   └── transformer/
...
```

**新结构**：
```
models_storage/
├── global/
│   └── transformer/
│       ├── model.pth              → 全局 Transformer 模型
│       ├── metadata.json          → 模型元信息
│       ├── scaler.pkl             → 全局 StandardScaler
│       └── product_encoder.pkl    → product_id → embedding_index 映射
│
├── 76/                            → Prophet/LightGBM 仍按商品存储
│   ├── prophet/
│   └── lgbm/
├── 77/
│   ├── prophet/
│   └── lgbm/
```

### 5.2 metadata.json 内容

```json
{
  "model_type": "transformer_global",
  "model_version": "20260515_190000",
  "num_products": 85,
  "embedding_dim": 32,
  "d_model": 64,
  "nhead": 4,
  "num_layers": 3,
  "seq_len": 12,
  "total_samples": 2450,
  "metrics": {
    "overall": {
      "mae": 25.3,
      "rmse": 32.1,
      "mape": 4.2,
      "r2": 0.91
    },
    "per_product": {
      "76": {"mae": 18.5, "rmse": 24.3},
      "77": {"mae": 31.2, "rmse": 42.1}
    }
  },
  "last_training_time": "2026-05-15T19:00:00Z",
  "is_incremental": false
}
```

---

## 六、API 接口

### 6.1 新增接口

| 方法 | 路径 | 功能 | 请求体 |
|------|------|------|--------|
| POST | `/api/training/transformer/global` | 全量训练全局模型 | `{}` |
| POST | `/api/training/transformer/incremental` | 增量更新全局模型 | `{freeze_embedding: bool}` |
| GET | `/api/training/transformer/global/status` | 全局模型状态 | - |

### 6.2 修改接口

| 方法 | 路径 | 功能 | 变化 |
|------|------|------|------|
| POST | `/api/predict/transformer/{product_id}` | 预测指定商品 | 改为调用全局模型 |

### 6.3 废弃接口

| 方法 | 路径 | 功能 | 说明 |
|------|------|------|------|
| POST | `/api/training/transformer/{product_id}` | 单商品训练 | 废弃，改为全局训练 |
| DELETE | `/api/training/models/{product_id}/transformer` | 删除商品模型 | 废弃，全局模型不可按商品删除 |

### 6.4 响应格式

**全局训练响应**：
```json
{
  "message": "全局 Transformer 模型训练完成",
  "data": {
    "model_type": "transformer_global",
    "num_products": 85,
    "total_samples": 2450,
    "metrics": {
      "overall": {"mae": 25.3, "rmse": 32.1, "mape": 4.2, "r2": 0.91}
    },
    "training_time_seconds": 180
  }
}
```

**增量更新响应**：
```json
{
  "message": "增量更新完成",
  "data": {
    "affected_products": [76, 77, 78],
    "new_products": [79],
    "epochs": 10,
    "metrics_before": {"mae": 25.3},
    "metrics_after": {"mae": 24.8}
  }
}
```

---

## 七、预测流程

### 7.1 单商品预测

```python
def predict_single_product(db: Session, product_id: int) -> dict:
    """使用全局模型预测单个商品"""

    # 1. 加载全局模型
    model, scaler, product_encoder, metadata = load_global_transformer()

    # 2. 获取商品 embedding index
    if product_id not in product_encoder:
        raise ValueError(f"商品 {product_id} 不在全局模型训练范围内")
    product_idx = product_encoder[product_id]

    # 3. 准备输入数据
    predictor = TransformerPredictor(product_id)
    df = predictor._prepare_data(db)
    X = predictor._df_to_sequences(df)[0][-1:]  # 最后一个序列

    # 4. 标准化
    X_scaled = scaler.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)

    # 5. 预测
    model.eval()
    with torch.no_grad():
        X_tensor = torch.from_numpy(X_scaled).float()
        product_idx_tensor = torch.tensor([product_idx])
        predicted = model(X_tensor, product_idx_tensor).item()

    return {
        "predict_date": future_date,
        "predicted_price": round(predicted, 2),
        "confidence_lower": round(predicted * 0.85, 2),
        "confidence_upper": round(predicted * 1.15, 2),
    }
```

### 7.2 批量预测

```python
def predict_batch(db: Session, product_ids: list[int]) -> list[dict]:
    """批量预测多个商品"""

    model, scaler, product_encoder = load_global_transformer()

    results = []
    for product_id in product_ids:
        try:
            result = predict_single_product(db, product_id)
            results.append(result)
        except ValueError as e:
            results.append({"product_id": product_id, "error": str(e)})

    return results
```

---

## 八、前端改动

### 8.1 Training.vue

**新增元素**：
- 「全局训练」按钮 → 触发全量训练
- 「增量更新」按钮 → 触发增量训练
- 全局模型状态展示：
  - 已训练商品数
  - 最后训练时间
  - 总体 metrics

**移除元素**：
- 单商品的 Transformer 训练按钮（改为统一全局训练）

### 8.2 Predict.vue

**改动**：
- Transformer 选项说明改为「使用全局模型」
- 显示全局模型版本信息

### 8.3 Analysis.vue

**新增**：
- 全局模型分析视图
- 按商品分组的预测误差排行榜

---

## 九、关键约定

1. **Embedding 维度**：默认 32，可在 config.py 配置
2. **商品数上限**：建议 <5000，超过时考虑分层 embedding 或分组模型
3. **增量更新频率**：建议每周或每批量入库后触发
4. **冻结策略**：默认冻结 embedding 层，可通过 API 参数调整
5. **新商品处理**：增量更新时自动扩展 embedding 表，分配新 index
6. **模型版本**：每次训练后更新 metadata.json 中的 model_version

---

## 十、风险与应对

| 风险 | 应对措施 |
|------|----------|
| 商品数增加时 embedding 表过大 | 设置商品数上限，超过时考虑分组模型 |
| 增量更新导致过拟合 | 限制 epochs (5-10)，冻结部分层 |
| 新商品预测效果差 | 增量更新扩展 embedding，或使用相似商品 embedding 初始化 |
| 全局模型损坏影响所有商品 | 保留模型 checkpoint 历史，支持回滚 |

---

## 十一、实现优先级

| 优先级 | 内容 | 说明 |
|--------|------|------|
| P0 | 模型架构改动 | TimeSeriesTransformer 加入 Embedding 层 |
| P0 | 全量训练接口 | 收集数据 + 训练 + 保存 |
| P1 | 预测接口改动 | 改为调用全局模型 |
| P1 | 存储结构变更 | global/ 目录 |
| P2 | 增量更新接口 | 新数据入库后继续训练 |
| P2 | 前端 UI 改动 | Training.vue / Predict.vue |
| P3 | Analysis 全局分析 | 按商品分组 metrics |

---

## 十二、测试要点

| 测试项 | 说明 |
|--------|------|
| Embedding 层正确性 | 不同 product_id 输出不同 embedding |
| 全量训练数据收集 | 所有商品数据正确合并 |
| 增量更新数据检测 | 只收集新入库数据相关商品 |
| 新商品扩展 embedding | embedding 表正确扩展 |
| 模型序列化/反序列化 | product_encoder.pkl 正确保存和加载 |
| API 接口功能 | 全量训练 / 增量更新 / 预测 |
| 批量预测性能 | 多商品预测响应时间 <5s |