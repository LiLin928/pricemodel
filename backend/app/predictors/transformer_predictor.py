"""backend/app/predictors/transformer_predictor.py — Transformer 深度学习预测器（全局模型）

【模块概述】
本模块实现了基于 Transformer 架构的全局价格预测模型。
Transformer 是一种深度学习架构，最初用于自然语言处理（如 ChatGPT），
但也被证明在时间序列预测中非常有效。

【核心概念解释】
1. Transformer：一种基于"注意力机制"的神经网络架构
   - 不像 RNN 那样按顺序处理数据，而是并行处理所有数据
   - 通过注意力机制学习数据中不同位置之间的关系
   - 训练速度快，能捕获长距离依赖

2. 注意力机制（Attention）：
   - 让模型"关注"输入中最重要的部分
   - 例如：预测下个月价格时，模型会关注最近几个月的价格，以及去年同期的价格

3. 位置编码（Positional Encoding）：
   - Transformer 本身不知道数据的顺序
   - 位置编码给每个位置添加独特的标记，让模型知道"这是第几个月的数据"

4. 序列预测（Sequence-to-One）：
   - 输入：过去N个月的价格序列 → 输出：下个月的价格
   - 这种方式可以捕获价格的时间模式

【全局模型设计】
GlobalTransformerPredictor: 全局模型，一个模型服务所有商品
  - 使用商品嵌入（Product Embedding）区分不同商品
  - 类似推荐系统中为每个用户/商品学习一个向量表示
  - 相似商品的嵌入向量会自动变得相近

【依赖要求】
需要安装 PyTorch: pip install torch
"""

# ============================================================
# 标准库导入
# ============================================================
import json          # 用于读写 JSON 格式的元数据
import logging       # 用于记录日志
import os            # 用于文件和目录操作
from datetime import datetime, timedelta, timezone  # 用于处理日期时间
from typing import Optional  # 用于类型注解

# ============================================================
# 第三方库导入
# ============================================================
import numpy as np   # 数值计算库
import pandas as pd  # 数据处理库
from sqlalchemy.orm import Session  # SQLAlchemy 数据库会话
from sklearn.preprocessing import StandardScaler  # 特征标准化工具

# ============================================================
# 项目内部模块导入
# ============================================================
from app.crud.price_record import get_price_history_by_product  # 获取历史价格记录
from app.config import TRANSFORMER_DEFAULT_PARAMS, MODELS_DIR  # 模型参数和路径配置

# 创建日志记录器
logger = logging.getLogger(__name__)

# ============================================================
# 检查 PyTorch 是否安装
# ============================================================
# PyTorch 是可选依赖，用于深度学习模型
PYTORCH_AVAILABLE = False
try:
    import torch                    # PyTorch 核心库
    import torch.nn as nn          # 神经网络模块
    import torch.optim as optim    # 优化器
    from torch.utils.data import DataLoader, TensorDataset  # 数据加载工具
    PYTORCH_AVAILABLE = True
except ImportError:
    # 安装提示：pip install torch
    logger.warning("PyTorch not installed, TransformerPredictor unavailable")


class PositionalEncoding(nn.Module):
    """位置编码模块

    【功能说明】
    Transformer 本身不知道输入数据的顺序（位置信息），
    位置编码为每个位置添加独特的向量，让模型能够区分不同位置的数据。

    【原理：正弦余弦编码】
    使用不同频率的正弦和余弦函数来编码位置：
    - PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    - PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    这种编码方式有两个优点：
    1. 每个位置有唯一的编码
    2. 可以泛化到训练时未见过的序列长度

    【在时间序列中的应用】
    对于时间序列预测，位置编码帮助模型理解：
    - 这是序列的第几个时间点
    - 不同时间点之间的相对距离

    Args:
        d_model: 模型的隐藏维度（向量长度）
        max_len: 最大序列长度，默认100
    """

    def __init__(self, d_model: int, max_len: int = 100):
        super().__init__()

        # 创建位置编码矩阵：[max_len, d_model]
        pe = torch.zeros(max_len, d_model)

        # 位置索引：[0, 1, 2, ..., max_len-1]，形状变为 [max_len, 1]
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)

        # 计算分母项，用于控制不同维度的频率
        # 不同维度使用不同频率，让编码更丰富
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))

        # 偶数维度用正弦，奇数维度用余弦
        pe[:, 0::2] = torch.sin(position * div_term)  # 第0,2,4,...列
        pe[:, 1::2] = torch.cos(position * div_term)  # 第1,3,5,...列

        # 注册为 buffer（不参与训练，但会随模型移动到 GPU/CPU）
        # unsqueeze(0) 添加 batch 维度，形状变为 [1, max_len, d_model]
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        """前向传播：将位置编码加到输入上

        Args:
            x: 输入张量，形状 [batch_size, seq_len, d_model]

        Returns:
            添加了位置编码的张量，形状不变
        """
        # self.pe[:, :x.size(1), :] 截取与输入序列长度相同的位置编码
        return x + self.pe[:, : x.size(1), :]


class TimeSeriesTransformer(nn.Module):
    """时间序列 Transformer 模型

    【架构说明】
    这是一个 Encoder-only Transformer（只有编码器，没有解码器），
    用于时间序列预测任务。

    【模型结构】
    输入 → 商品嵌入 → 特征拼接 → 线性投影 → 位置编码 → Transformer编码器 → 输出层 → 预测值

    【输入输出】
    - 输入：
      - x: 时间序列特征，形状 [batch, seq_len, input_dim]
      - product_ids: 商品ID（用于嵌入），形状 [batch,]
    - 输出：预测价格，形状 [batch,]

    【商品嵌入说明】
    商品嵌入是让全局模型区分不同商品的关键：
    - 每个商品ID映射到一个 embedding_dim 维的向量
    - 这个向量在训练过程中学习得到
    - 相似商品的嵌入向量会相近，模型可以学习商品间的相似性

    【参数说明】
    - input_dim: 输入特征维度（特征数量）
    - num_products: 商品数量（用于嵌入层大小）
    - embedding_dim: 商品嵌入向量维度
    - d_model: Transformer 内部隐藏维度
    - nhead: 多头注意力的头数
    - num_layers: Transformer 编码器层数
    - dropout: Dropout比例，防止过拟合。默认0.3
    """

    def __init__(
        self,
        input_dim: int,
        num_products: int = 1,
        embedding_dim: int = 32,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 3,
        dropout: float = 0.3,  # 【新增】Dropout比例，防止过拟合
    ):
        """初始化 Transformer 模型

        Args:
            input_dim: 输入特征维度（特征数量）
            num_products: 商品总数（用于嵌入层）
            embedding_dim: 商品嵌入向量维度
            d_model: Transformer 隐藏维度
            nhead: 注意力头数
            num_layers: 编码器层数
            dropout: Dropout比例，默认0.3（随机丢弃30%神经元）
        """
        super().__init__()

        # 保存配置参数（用于保存和加载模型）
        self.input_dim = input_dim
        self.num_products = num_products
        self.embedding_dim = embedding_dim
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dropout = dropout  # 【新增】保存dropout参数

        # ============================================================
        # 商品嵌入层
        # ============================================================
        # 将商品ID映射为 embedding_dim 维的向量
        # 类似于自然语言处理中的词嵌入（Word Embedding）
        self.product_embedding = nn.Embedding(num_products, embedding_dim)

        # ============================================================
        # 输入投影层
        # ============================================================
        # 将输入特征 + 商品嵌入 映射到 d_model 维度
        # 输入维度 = 特征维度 + 嵌入维度
        self.input_proj = nn.Linear(input_dim + embedding_dim, d_model)

        # 位置编码
        self.pos_encoder = PositionalEncoding(d_model)

        # ============================================================
        # Transformer 编码器
        # ============================================================
        # 编码器层：包含自注意力、前馈网络和Dropout
        # 【优化】使用配置的dropout参数，而不是默认的0.1
        # dropout 作用于：
        #   1. 注意力权重的随机丢弃
        #   2. 前馈网络的随机丢弃
        # 这样可以有效防止过拟合，提高模型泛化能力
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, nhead,
            dropout=dropout,  # 【优化】使用更大的dropout防止过拟合
            batch_first=True
        )
        # 堆叠多层编码器
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)

        # 输出层：将 Transformer 输出映射到单一预测值
        self.fc = nn.Linear(d_model, 1)

    def forward(self, x, product_ids=None):
        """前向传播：输入序列，输出预测值

        【处理流程】
        1. 获取商品嵌入向量
        2. 将嵌入扩展到每个时间步
        3. 拼接特征和嵌入
        4. 投影到模型维度
        5. 添加位置编码
        6. 通过 Transformer 编码器
        7. 取最后一个时间步的输出
        8. 映射到预测值

        Args:
            x: 时间序列特征 [batch, seq_len, input_dim]
            product_ids: 商品ID张量 [batch,]，用于查找嵌入

        Returns:
            预测价格 [batch,]
        """
        batch_size, seq_len, _ = x.shape

        # ============================================================
        # 处理商品嵌入
        # ============================================================
        # 兼容模式：如果没有提供商品ID，使用零向量
        if product_ids is None:
            product_emb = torch.zeros(batch_size, self.embedding_dim, device=x.device)
        else:
            # 查找商品嵌入：product_ids [batch,] -> product_emb [batch, embedding_dim]
            product_emb = self.product_embedding(product_ids)

        # 将嵌入扩展到每个时间步
        # 从 [batch, embedding_dim] 扩展为 [batch, seq_len, embedding_dim]
        product_emb = product_emb.unsqueeze(1).expand(-1, seq_len, -1)

        # ============================================================
        # 拼接特征和嵌入
        # ============================================================
        # 将时间序列特征和商品嵌入拼接
        # [batch, seq_len, input_dim] + [batch, seq_len, embedding_dim]
        # -> [batch, seq_len, input_dim + embedding_dim]
        x = torch.cat([x, product_emb], dim=-1)

        # ============================================================
        # Transformer 处理
        # ============================================================
        # 线性投影：将维度映射到 d_model
        x = self.input_proj(x)

        # 添加位置编码
        x = self.pos_encoder(x)

        # 通过 Transformer 编码器
        # 输出形状：[batch, seq_len, d_model]
        x = self.transformer_encoder(x)

        # 取最后一个时间步的输出作为预测依据
        # 对于序列预测任务，最后一个位置的输出包含整个序列的信息
        x = x[:, -1, :]  # [batch, d_model]

        # 通过输出层得到预测值
        return self.fc(x).squeeze(-1)  # [batch,]

    def save_to_pth(self, path: str):
        """保存模型为 .pth 文件

        【功能说明】
        将模型权重和架构配置保存到文件，
        以便后续加载使用。

        【保存内容】
        - model_state_dict: 模型权重
        - 架构参数：input_dim, num_products, d_model, dropout 等

        Args:
            path: 保存路径
        """
        torch.save(
            {
                "model_state_dict": self.state_dict(),  # 模型权重
                "input_dim": self.input_dim,            # 输入维度
                "num_products": self.num_products,      # 商品数量
                "embedding_dim": self.embedding_dim,    # 嵌入维度
                "d_model": self.d_model,                # 隐藏维度
                "nhead": self.nhead,                    # 注意力头数
                "num_layers": self.num_layers,          # 编码器层数
                "dropout": self.dropout,                # 【新增】Dropout比例
            },
            path,
        )

    @classmethod
    def load_from_pth(cls, path: str):
        """从 .pth 文件加载模型

        【功能说明】
        从文件加载模型权重和架构配置，
        重建模型实例。

        【类方法说明】
        使用 @classmethod 装饰器，可以通过类直接调用：
        model = TimeSeriesTransformer.load_from_pth("model.pth")

        Args:
            path: 模型文件路径

        Returns:
            加载好权重的模型实例
        """
        # 加载检查点（map_location="cpu" 确保在 CPU 上加载）
        checkpoint = torch.load(path, map_location="cpu")

        # 根据保存的架构参数创建模型实例
        model = cls(
            input_dim=checkpoint["input_dim"],
            num_products=checkpoint.get("num_products", 1),
            embedding_dim=checkpoint.get("embedding_dim", 32),
            d_model=checkpoint["d_model"],
            nhead=checkpoint["nhead"],
            num_layers=checkpoint["num_layers"],
            dropout=checkpoint.get("dropout", 0.3),  # 【新增】兼容旧模型，默认0.3
        )

        # 加载权重
        model.load_state_dict(checkpoint["model_state_dict"])

        return model


# ============================================================
# 数据准备辅助类
# ============================================================


class _TransformerDataHelper:
    """Transformer 数据准备辅助类

    【功能说明】
    为全局 Transformer 模型提供数据准备功能，包括：
    - 从数据库获取历史数据
    - 特征工程（时间特征、滞后特征、移动平均）
    - 转换为序列格式

    这是一个内部辅助类，不对外暴露。
    """

    def __init__(self, product_id: int = 0, params: dict = None):
        """初始化数据辅助器

        Args:
            product_id: 商品ID
            params: Transformer 参数配置
        """
        self.product_id = product_id
        self.params = params or TRANSFORMER_DEFAULT_PARAMS
        self._feature_names = []

    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加时间特征

        【功能说明】
        从日期中提取有用的时间信息，帮助模型学习季节性规律。

        【特征说明】
        - year: 年份
        - month: 月份（1-12）
        - quarter: 季度（1-4）
        - day_of_week: 星期几（0-6）
        - day_of_year: 一年中的第几天
        - sin_month, cos_month: 月份的周期性编码
          - 使用正弦余弦让模型理解12月和1月是相邻的
        """
        df = df.copy()
        # 确保 record_date 是 datetime 类型
        df["record_date"] = pd.to_datetime(df["record_date"])
        df["year"] = df["record_date"].dt.year
        df["month"] = df["record_date"].dt.month
        df["quarter"] = df["record_date"].dt.quarter
        df["day_of_week"] = df["record_date"].dt.dayofweek
        df["day_of_year"] = df["record_date"].dt.dayofyear

        # 周期性编码：让模型理解时间的周期性
        # 例如：12月和1月是相邻的，但在数字上差11
        df["sin_month"] = np.sin(2 * np.pi * df["month"] / 12)
        df["cos_month"] = np.cos(2 * np.pi * df["month"] / 12)

        return df

    def _add_lag_features(self, df: pd.DataFrame, col: str, lags: list[int]) -> pd.DataFrame:
        """添加滞后特征

        【功能说明】
        添加过去N期的价格作为特征。

        【原理】
        过去的价格对预测未来价格有重要参考价值。
        例如，如果最近3个月价格都在上涨，下个月可能继续上涨。

        Args:
            df: 数据 DataFrame
            col: 要计算滞后的列名
            lags: 滞后期数列表，如 [1, 2, 3] 表示前1月、前2月、前3月
        """
        df = df.copy()
        for lag in lags:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)
        return df

    def _add_ma_features(self, df: pd.DataFrame, col: str, windows: list[int]) -> pd.DataFrame:
        """添加移动平均特征

        【功能说明】
        计算过去N期的平均值，平滑价格波动，反映趋势。

        【原理】
        移动平均可以：
        - 平滑短期波动
        - 显示价格趋势
        - 减少噪音影响

        Args:
            df: 数据 DataFrame
            col: 要计算移动平均的列名
            windows: 窗口大小列表，如 [3, 7] 表示3期和7期移动平均
        """
        df = df.copy()
        for w in windows:
            df[f"{col}_ma{w}"] = df[col].rolling(window=w).mean()
        return df

    def prepare_data(self, db: Session) -> pd.DataFrame:
        """准备训练数据

        【功能说明】
        从数据库查询历史数据，并进行特征工程。

        Args:
            db: 数据库会话

        Returns:
            处理后的 DataFrame

        Raises:
            ValueError: 数据量不足
        """
        # 获取历史记录
        records = get_price_history_by_product(db, self.product_id)

        # 检查数据量
        # seq_len 是输入序列长度，需要至少 seq_len + 1 条记录才能构建一个训练样本
        if len(records) < self.params["seq_len"] + 1:
            raise ValueError(
                f"数据不足: product_id={self.product_id}, "
                f"需要至少 {self.params['seq_len'] + 1} 条记录"
            )

        # 转换为 DataFrame
        df = pd.DataFrame([{
            "record_date": r.record_date,
            "purchase_price": r.purchase_price,
            "market_price": r.market_price or r.purchase_price,
            "order_quantity": r.order_quantity or 0,
            "shipping_cost": r.shipping_cost or 0,
        } for r in records])

        # 特征工程
        df = self._add_time_features(df)
        df = self._add_lag_features(df, "purchase_price", lags=[1, 2, 3])
        df = self._add_ma_features(df, "purchase_price", windows=[3])

        return df.dropna().reset_index(drop=True)

    def df_to_raw_sequences(self, df: pd.DataFrame):
        """将 DataFrame 转换为原始序列（不进行标准化）

        【功能说明】
        用于全局数据收集，标准化在全局统一进行。

        【为什么不在这里标准化？】
        全局模型需要用所有商品的数据统一计算均值和标准差，
        如果每个商品单独标准化，会破坏商品间的可比性。

        Args:
            df: 特征 DataFrame

        Returns:
            X: 原始特征序列 [样本数, seq_len, 特征数]
            y: 目标值 [样本数,]
        """
        feature_cols = [c for c in df.columns if c not in ("record_date", "purchase_price")]
        self._feature_names = feature_cols

        values = df[feature_cols].values.astype(np.float64)
        targets = df["purchase_price"].values.astype(np.float64)

        seq_len = self.params["seq_len"]
        X, y = [], []
        for i in range(len(values) - seq_len):
            X.append(values[i : i + seq_len])
            y.append(targets[i + seq_len])

        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


# ============================================================
# 全局 Transformer 预测器
# ============================================================


class GlobalTransformerPredictor:
    """全局 Transformer 预测器 - 一个模型服务所有商品

    【设计思路】
    与 GlobalLightGBMPredictor 类似，使用一个统一的 Transformer 模型
    来预测所有商品的价格。通过商品嵌入（Product Embedding）区分不同商品。

    【商品嵌入的作用】
    在 Transformer 中，商品嵌入是一个关键设计：
    - 每个商品ID对应一个可学习的向量
    - 模型通过嵌入向量识别不同商品
    - 相似商品的嵌入会自动变得相近
    - 模型可以学习商品间的共性模式

    【与全局 LightGBM 的区别】
    - LightGBM: 商品ID作为普通特征，通过决策树分裂区分
    - Transformer: 商品ID映射为嵌入向量，通过神经网络学习区分

    【优点】
    1. 端到端学习，无需手工特征工程
    2. 能捕获复杂的时序模式
    3. 支持预训练-微调范式
    """

    # 全局模型存储目录
    GLOBAL_DIR = os.path.join(MODELS_DIR, "global", "transformer")

    def __init__(self, db: Optional[Session] = None):
        """初始化全局 Transformer 预测器

        Args:
            db: 数据库会话（可选）
        """
        self.db = db
        self.model = None                     # Transformer 模型
        self.scaler = StandardScaler()        # 特征标准化器
        self.product_encoder = {}             # 商品ID -> 嵌入索引的映射
        self._metrics = {}                    # 评估指标
        self._feature_names = []              # 特征名列表
        self._feature_dim = None              # 特征维度
        self.params = TRANSFORMER_DEFAULT_PARAMS  # 超参数

    def collect_global_training_data(self, db: Session) -> dict:
        """收集所有商品的训练数据

        【功能说明】
        从数据库收集所有活跃商品的历史数据，
        并为每个样本记录对应的商品嵌入索引。

        【数据格式】
        返回的数据包含：
        - X: 特征序列 [样本数, seq_len, 特征数]
        - y: 目标值 [样本数,]
        - product_indices: 每个样本对应的商品索引 [样本数,]

        商品索引用于在模型中查找对应的嵌入向量。

        Args:
            db: 数据库会话

        Returns:
            包含训练数据的字典
        """
        from app.models.product import Product

        # 获取活跃商品
        products = db.query(Product).filter(Product.status == "active").all()
        product_ids = [p.id for p in products]

        logger.info(f"[Global] 查询到 {len(products)} 个活跃商品")

        # 创建商品编码器：product_id -> embedding_index
        self.product_encoder = {pid: idx for idx, pid in enumerate(product_ids)}

        all_sequences = []
        all_targets = []
        all_product_indices = []  # 每个样本对应的商品索引
        skipped_products = []

        # 使用数据辅助器准备数据
        data_helper = _TransformerDataHelper(0, self.params)

        for product in products:
            data_helper.product_id = product.id
            try:
                df = data_helper.prepare_data(db)
                X, y = data_helper.df_to_raw_sequences(df)

                # 为每个样本记录商品索引
                product_idx = self.product_encoder[product.id]
                for i in range(len(X)):
                    all_sequences.append(X[i])
                    all_targets.append(y[i])
                    all_product_indices.append(product_idx)

            except ValueError as e:
                skipped_products.append(product.id)
                logger.warning(f"跳过 product_id={product.id}: {e}")

        if skipped_products:
            logger.info(f"[Global] 跳过 {len(skipped_products)} 个商品（数据不足）: {skipped_products[:10]}...")

        if not all_sequences:
            raise ValueError("没有足够的训练数据")

        self._feature_names = data_helper._feature_names
        self._feature_dim = all_sequences[0].shape[1]

        logger.info(f"[Global] 成功收集 {len(all_sequences)} 个样本，来自 {len(product_ids) - len(skipped_products)} 个商品")

        return {
            "X": np.array(all_sequences, dtype=np.float32),
            "y": np.array(all_targets, dtype=np.float32),
            "product_indices": np.array(all_product_indices, dtype=np.int64),
            "product_encoder": self.product_encoder,
            "num_products": len(product_ids),
        }

    def train_global(self, db: Session) -> dict:
        """训练全局 Transformer 模型

        【功能说明】
        使用所有商品的数据训练一个统一的全局 Transformer 模型。

        【训练流程】
        1. 收集所有商品的序列数据
        2. 拟合全局标准化器
        3. 划分训练集/验证集/测试集
        4. 构建带嵌入层的 Transformer 模型
        5. 训练模型（含早停机制）
        6. 评估整体和分商品性能

        【优化措施】
        - Dropout正则化：防止过拟合
        - L2正则化(weight_decay)：防止权重过大
        - 早停机制：验证集loss连续N轮不下降就停止
        - Huber Loss：对异常值更鲁棒
        - 学习率调度：自动调整学习率

        Args:
            db: 数据库会话

        Returns:
            训练结果字典
        """
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch not installed. Run: pip install torch")

        import pickle

        logger.info("[Global] ========== 开始全局 Transformer 训练 ==========")

        # ============================================================
        # Step 1: 收集数据
        # ============================================================
        logger.info("[Global] 正在收集所有商品的训练数据...")

        data = self.collect_global_training_data(db)
        X = data["X"]
        y = data["y"]
        product_indices = data["product_indices"]
        num_products = data["num_products"]

        logger.info(f"[Global] 数据收集完成: {len(X)} 个样本, {num_products} 个商品, 特征维度: {self._feature_dim}")

        # ============================================================
        # Step 2: 数据标准化
        # ============================================================
        # 【为什么需要标准化？】
        # 不同特征的数值范围差异很大：
        #   - 价格：几千到上万
        #   - 月份：1-12
        #   - 销量：几十到几百
        # 如果不标准化，大数值会主导模型学习，小数值被忽略
        logger.info("[Global] 正在拟合全局 StandardScaler...")

        X_flat = X.reshape(-1, X.shape[-1])
        self.scaler.fit(X_flat)
        X_scaled = self.scaler.transform(X_flat).reshape(X.shape)

        # ============================================================
        # Step 3: 划分数据集（训练/验证/测试）
        # ============================================================
        # 【数据划分策略】
        # 按时间顺序划分，模拟真实预测场景：
        #   - 训练集70%：用于训练模型
        #   - 验证集10%：用于早停判断、超参数选择
        #   - 测试集20%：用于最终评估
        # 【为什么需要验证集？】
        # 训练集loss下降不代表模型变好，可能过拟合了
        # 需要验证集来监控泛化能力，及时停止训练
        total_samples = len(X_scaled)
        train_end = int(total_samples * 0.7)      # 70% 训练
        val_end = int(total_samples * 0.8)        # 10% 验证，剩余20%测试

        X_train = X_scaled[:train_end]
        X_val = X_scaled[train_end:val_end]
        X_test = X_scaled[val_end:]

        y_train = y[:train_end]
        y_val = y[train_end:val_end]
        y_test = y[val_end:]

        idx_train = product_indices[:train_end]
        idx_val = product_indices[train_end:val_end]
        idx_test = product_indices[val_end:]

        logger.info(f"[Global] 数据划分: 训练集 {len(X_train)} 条, 验证集 {len(X_val)} 条, 测试集 {len(X_test)} 条")

        # ============================================================
        # Step 4: 构建模型
        # ============================================================
        embedding_dim = self.params.get("embedding_dim", 32)
        dropout = self.params.get("dropout", 0.3)

        logger.info(f"[Global] 构建模型参数:")
        logger.info(f"        - embedding_dim={embedding_dim}")
        logger.info(f"        - d_model={self.params['d_model']}")
        logger.info(f"        - nhead={self.params['nhead']}")
        logger.info(f"        - num_layers={self.params['num_layers']}")
        logger.info(f"        - dropout={dropout} (防止过拟合)")

        self.model = TimeSeriesTransformer(
            input_dim=self._feature_dim,
            num_products=num_products,
            embedding_dim=embedding_dim,
            d_model=self.params["d_model"],
            nhead=self.params["nhead"],
            num_layers=self.params["num_layers"],
            dropout=dropout,  # 【优化】使用配置的dropout
        )

        # ============================================================
        # Step 5: 配置训练组件
        # ============================================================
        # 【优化器】Adam + L2正则化(weight_decay)
        # weight_decay 会在每次更新参数时加一个惩罚项，防止权重过大
        # 公式：新权重 = 旧权重 - lr × (梯度 + weight_decay × 旧权重)
        weight_decay = self.params.get("weight_decay", 0.01)
        learning_rate = self.params["learning_rate"]

        logger.info(f"[Global] 优化器配置:")
        logger.info(f"        - learning_rate={learning_rate}")
        logger.info(f"        - weight_decay={weight_decay} (L2正则化)")

        optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay  # 【优化】L2正则化
        )

        # 【学习率调度器】验证集loss不下降时降低学习率
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=10
        )

        # 【损失函数】Huber Loss 或 MSE
        # Huber Loss 对异常值更鲁棒：
        #   - 误差 <= delta 时：使用平方损失（精确）
        #   - 误差 > delta 时：使用线性损失（不会爆炸）
        use_huber = self.params.get("use_huber_loss", True)
        huber_delta = self.params.get("huber_delta", 100.0)

        if use_huber:
            loss_fn = nn.HuberLoss(delta=huber_delta)
            logger.info(f"[Global] 使用 Huber Loss (delta={huber_delta})，对异常值更鲁棒")
        else:
            loss_fn = nn.MSELoss()
            logger.info("[Global] 使用 MSE Loss")

        # 【数据加载器】
        batch_size = 32
        train_dataset = TensorDataset(
            torch.from_numpy(X_train),
            torch.from_numpy(y_train),
            torch.from_numpy(idx_train),
        )
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        # 验证集数据（不打乱）
        val_dataset = TensorDataset(
            torch.from_numpy(X_val),
            torch.from_numpy(y_val),
            torch.from_numpy(idx_val),
        )
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        # ============================================================
        # Step 6: 训练循环（含早停机制）
        # ============================================================
        epochs = self.params["pretrain_epochs"]
        early_stopping_patience = self.params.get("early_stopping_patience", 20)

        # 早停相关变量
        best_val_loss = float('inf')      # 最佳验证集loss
        best_model_state = None           # 最佳模型参数
        no_improve_count = 0              # 连续无改进的轮数

        logger.info(f"[Global] 开始训练，总 epochs={epochs}, 早停耐心={early_stopping_patience}")
        logger.info("[Global] " + "=" * 50)

        for epoch in range(epochs):
            # ==================== 训练阶段 ====================
            self.model.train()
            total_train_loss = 0

            for batch_X, batch_y, batch_idx in train_loader:
                optimizer.zero_grad()
                output = self.model(batch_X, batch_idx)
                loss = loss_fn(output, batch_y)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                total_train_loss += loss.item()

            avg_train_loss = total_train_loss / len(train_loader)

            # ==================== 验证阶段 ====================
            # 【为什么要验证？】
            # 训练集loss下降不代表模型变好
            # 需要在验证集上检验泛化能力
            self.model.eval()
            total_val_loss = 0

            with torch.no_grad():
                for batch_X, batch_y, batch_idx in val_loader:
                    output = self.model(batch_X, batch_idx)
                    loss = loss_fn(output, batch_y)
                    total_val_loss += loss.item()

            avg_val_loss = total_val_loss / len(val_loader)

            # ==================== 学习率调度 ====================
            scheduler.step(avg_val_loss)
            current_lr = optimizer.param_groups[0]['lr']

            # ==================== 早停判断 ====================
            # 【早停机制原理】
            # 如果验证集loss连续N轮没有下降，说明模型开始过拟合了
            # 这时候应该停止训练，使用最佳模型
            if avg_val_loss < best_val_loss:
                # 验证集loss下降了，保存最佳模型
                best_val_loss = avg_val_loss
                best_model_state = {
                    k: v.cpu().clone() for k, v in self.model.state_dict().items()
                }
                no_improve_count = 0
                improve_marker = "↓"  # 有改进
            else:
                no_improve_count += 1
                improve_marker = "→"  # 无改进

            # 打印日志
            if (epoch + 1) % 10 == 0:
                logger.info(
                    f"[Global] Epoch {epoch+1:3d}/{epochs} | "
                    f"train_loss={avg_train_loss:.2f} | "
                    f"val_loss={avg_val_loss:.2f} {improve_marker} | "
                    f"lr={current_lr:.6f} | "
                    f"no_improve={no_improve_count}/{early_stopping_patience}"
                )

            # 判断是否早停
            if no_improve_count >= early_stopping_patience:
                logger.info(f"[Global] 早停触发！连续 {early_stopping_patience} 轮验证集loss未下降")
                logger.info(f"[Global] 最佳验证集loss={best_val_loss:.2f}，在第 {epoch+1-early_stopping_patience} 轮达到")
                break

        # ============================================================
        # Step 7: 恢复最佳模型
        # ============================================================
        # 【为什么要恢复最佳模型？】
        # 训练结束时，模型可能已经过拟合了
        # 应该使用验证集上表现最好的那个模型
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
            logger.info("[Global] 已恢复验证集上表现最佳的模型参数")

        logger.info("[Global] " + "=" * 50)
        logger.info("[Global] 训练完成，开始在测试集上评估...")

        # ============================================================
        # Step 8: 测试集评估
        # ============================================================
        self.model.eval()
        with torch.no_grad():
            y_pred = self.model(
                torch.from_numpy(X_test),
                torch.from_numpy(idx_test),
            ).numpy()

        self._compute_metrics(y_test, y_pred)

        logger.info(f"[Global] 测试集评估结果:")
        logger.info(f"        - MAE  = {self._metrics['mae']} (平均绝对误差)")
        logger.info(f"        - RMSE = {self._metrics['rmse']} (均方根误差)")
        logger.info(f"        - MAPE = {self._metrics['mape']}% (平均百分比误差)")
        logger.info(f"        - R²   = {self._metrics['r2']} (决定系数)")

        # 计算每个商品的单独指标
        per_product_metrics = {}
        unique_products = np.unique(idx_test)

        for prod_idx in unique_products:
            mask = idx_test == prod_idx
            if mask.sum() > 0:
                prod_y_true = y_test[mask]
                prod_y_pred = y_pred[mask]
                prod_mae = float(np.mean(np.abs(prod_y_true - prod_y_pred)))
                prod_rmse = float(np.sqrt(np.mean((prod_y_true - prod_y_pred) ** 2)))

                product_id = next(
                    pid for pid, idx in self.product_encoder.items() if idx == prod_idx
                )
                per_product_metrics[str(product_id)] = {
                    "mae": round(prod_mae, 4),
                    "rmse": round(prod_rmse, 4),
                    "samples": int(mask.sum()),
                }

        # 保存模型
        self._save_global_model()

        logger.info("[Global] ========== 全局 Transformer 训练完成 ==========")

        return {
            "model_type": "transformer_global",
            "num_products": num_products,
            "total_samples": len(X),
            "best_val_loss": round(best_val_loss, 4),
            "metrics": {
                "overall": self._metrics,
                "per_product": per_product_metrics,
            },
        }

    def incremental_update(
        self, db: Session, freeze_embedding: bool = True, epochs: int = 10
    ) -> dict:
        """增量更新全局模型

        【功能说明】
        当有新数据或新商品时，在现有模型基础上进行增量训练，
        而不是从头重新训练。

        【增量更新策略】
        1. 检测新增的商品，扩展嵌入表
        2. 收集受影响商品的数据
        3. 可选：冻结嵌入层（保持已有商品的知识）
        4. 进行少量轮次的微调训练

        【冻结嵌入层的好处】
        - freeze_embedding=True：保持已有商品学到的嵌入表示
          适合已有商品数据变化不大的情况
        - freeze_embedding=False：允许嵌入层更新
          适合所有商品都需要重新适应的情况

        Args:
            db: 数据库会话
            freeze_embedding: 是否冻结嵌入层
            epochs: 增量训练轮次

        Returns:
            更新结果字典
        """
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch not installed")

        import pickle
        from app.models.price_record import PriceRecord

        logger.info("[Incremental] ========== 开始增量更新 Transformer ========== ")
        logger.info(f"[Incremental] 配置: freeze_embedding={freeze_embedding}, epochs={epochs}")

        # 加载现有模型
        self._load_global_model()
        logger.info("[Incremental] 已加载现有全局模型")

        # ============================================================
        # 检测新数据和新商品
        # ============================================================
        metadata = self._load_metadata()
        last_training_time = metadata.get("last_training_time")

        if last_training_time:
            # 查询上次训练后新增的记录
            last_dt = datetime.fromisoformat(last_training_time.replace("Z", "+00:00"))
            new_records = db.query(PriceRecord).filter(
                PriceRecord.created_at > last_dt
            ).all()
            logger.info(f"[Incremental] 检测到 {len(new_records)} 条新记录（自 {last_training_time}）")
        else:
            new_records = []
            logger.info("[Incremental] 无上次训练时间记录，使用所有商品数据")

        # 受影响的商品（有新数据的商品）
        affected_products = set(r.product_id for r in new_records)
        new_products = []

        # 检查是否有新商品（不在编码器中的）
        for product_id in affected_products:
            if product_id not in self.product_encoder:
                new_idx = len(self.product_encoder)
                self.product_encoder[product_id] = new_idx
                new_products.append(product_id)

        # ============================================================
        # 如果有新商品，需要扩展嵌入表
        # ============================================================
        if new_products:
            logger.info(f"[Incremental] 发现 {len(new_products)} 个新商品: {new_products[:10]}...")

            old_num_products = self.model.num_products
            new_num_products = len(self.product_encoder)
            logger.info(f"[Incremental] 扩展 embedding 表: {old_num_products} -> {new_num_products}")

            # 创建新模型（更大的嵌入表）
            new_model = TimeSeriesTransformer(
                input_dim=self.model.input_dim,
                num_products=new_num_products,
                embedding_dim=self.model.embedding_dim,
                d_model=self.model.d_model,
                nhead=self.model.nhead,
                num_layers=self.model.num_layers,
            )

            # 复制旧模型的权重
            old_state = self.model.state_dict()
            new_state = new_model.state_dict()

            # 复制 Transformer 编码器权重
            for key in old_state:
                if not key.startswith("product_embedding"):
                    new_state[key] = old_state[key]

            # 复制已有商品的嵌入向量
            old_emb = old_state["product_embedding.weight"]
            new_state["product_embedding.weight"][:old_num_products] = old_emb

            new_model.load_state_dict(new_state)
            self.model = new_model
            logger.info("[Incremental] 已完成 embedding 表扩展")

        # ============================================================
        # 收集受影响商品的数据
        # ============================================================
        logger.info(f"[Incremental] 收集受影响商品的训练数据: {len(affected_products)} 个商品")

        data_helper = _TransformerDataHelper(0, self.params)
        sequences = []
        targets = []
        product_indices = []

        for product_id in affected_products:
            data_helper.product_id = product_id
            try:
                df = data_helper.prepare_data(db)
                X, y = data_helper.df_to_raw_sequences(df)

                product_idx = self.product_encoder[product_id]
                for i in range(len(X)):
                    sequences.append(X[i])
                    targets.append(y[i])
                    product_indices.append(product_idx)
            except ValueError as e:
                logger.warning(f"跳过 product_id={product_id}: {e}")

        if not sequences:
            logger.info("[Incremental] 没有新数据需要更新")
            return {"message": "没有新数据", "affected_products": list(affected_products)}

        X = np.array(sequences, dtype=np.float32)
        y = np.array(targets, dtype=np.float32)
        product_indices = np.array(product_indices, dtype=np.int64)

        logger.info(f"[Incremental] 数据准备完成: {len(sequences)} 个样本")

        # 标准化（使用已有的标准化器）
        X_scaled = self.scaler.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)

        # ============================================================
        # 增量训练
        # ============================================================
        # 可选：冻结嵌入层
        if freeze_embedding:
            for param in self.model.product_embedding.parameters():
                param.requires_grad = False
            logger.info("[Incremental] 已冻结 embedding 层")

        # 使用较小的学习率进行微调
        optimizer = optim.Adam(self.model.parameters(), lr=0.0001)
        loss_fn = nn.MSELoss()

        dataset = TensorDataset(
            torch.from_numpy(X_scaled),
            torch.from_numpy(y),
            torch.from_numpy(product_indices),
        )
        loader = DataLoader(dataset, batch_size=16, shuffle=True)

        logger.info("[Incremental] 开始增量训练...")
        self.model.train()

        for epoch in range(epochs):
            total_loss = 0
            for batch_X, batch_y, batch_idx in loader:
                optimizer.zero_grad()
                output = self.model(batch_X, batch_idx)
                loss = loss_fn(output, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            if (epoch + 1) % 5 == 0:
                logger.info(f"[Incremental] Epoch {epoch+1}/{epochs}, loss={total_loss:.4f}")

        # 解冻嵌入层
        if freeze_embedding:
            for param in self.model.product_embedding.parameters():
                param.requires_grad = True

        # 保存更新后的模型
        logger.info("[Incremental] 正在保存更新后的模型...")
        self._save_global_model(is_incremental=True)

        logger.info("[Incremental] ========== 增量更新完成 ========== ")

        return {
            "affected_products": list(affected_products),
            "new_products": new_products,
            "epochs": epochs,
            "samples": len(sequences),
        }

    def predict_single(self, db: Session, product_id: int) -> dict:
        """使用全局模型预测单个商品的价格

        【功能说明】
        调用全局 Transformer 模型，预测指定商品的未来价格。

        【预测流程】
        1. 加载模型（如果尚未加载）
        2. 检查商品是否在训练范围内
        3. 准备数据并构建序列
        4. 获取商品嵌入索引
        5. 模型预测

        Args:
            db: 数据库会话
            product_id: 商品ID

        Returns:
            预测结果字典
        """
        # 懒加载模型
        if self.model is None:
            self._load_global_model()

        # 检查商品是否在模型中
        if product_id not in self.product_encoder:
            raise ValueError(f"商品 {product_id} 不在全局模型训练范围内")

        # 获取商品的嵌入索引
        product_idx = self.product_encoder[product_id]

        # 准备数据
        data_helper = _TransformerDataHelper(product_id, self.params)
        df = data_helper.prepare_data(db)
        X, _ = data_helper.df_to_raw_sequences(df)
        last_seq = X[-1:]  # 取最后一个序列

        # 使用全局标准化器进行标准化
        X_scaled = self.scaler.transform(last_seq.reshape(-1, last_seq.shape[-1])).reshape(
            last_seq.shape
        )

        # 预测
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.from_numpy(X_scaled).float()
            idx_tensor = torch.tensor([product_idx])  # 商品嵌入索引
            predicted = float(self.model(X_tensor, idx_tensor).numpy()[0])

        return {
            "predict_date": (datetime.now() + timedelta(days=30)).strftime("%Y-%m-%d"),
            "predicted_price": round(predicted, 2),
            "confidence_lower": round(predicted * 0.85, 2),
            "confidence_upper": round(predicted * 1.15, 2),
        }

    def predict_batch(self, db: Session, product_ids: list[int]) -> list[dict]:
        """批量预测多个商品的价格

        【功能说明】
        一次性预测多个商品的价格，提高效率。

        Args:
            db: 数据库会话
            product_ids: 商品ID列表

        Returns:
            预测结果列表
        """
        results = []
        for product_id in product_ids:
            try:
                result = self.predict_single(db, product_id)
                result["product_id"] = product_id
                results.append(result)
            except ValueError as e:
                results.append({"product_id": product_id, "error": str(e)})
        return results

    def get_global_status(self) -> dict:
        """获取全局模型状态

        【功能说明】
        返回模型的元数据信息，用于前端展示。

        Returns:
            状态字典
        """
        if not os.path.exists(self.GLOBAL_DIR):
            return {"exists": False}

        metadata = self._load_metadata()
        raw_metrics = metadata.get("metrics", {})

        # 包装为前端期望的嵌套格式
        metrics = {
            "overall": raw_metrics if raw_metrics else None,
            "per_product": None,
        }

        return {
            "exists": True,
            "model_type": "transformer_global",
            "num_products": metadata.get("num_products", 0),
            "total_samples": metadata.get("total_samples", 0),
            "metrics": metrics,
            "last_training_time": metadata.get("last_training_time"),
            "model_version": metadata.get("model_version"),
        }

    # ============================================================
    # 内部辅助方法
    # ============================================================

    def _compute_metrics(self, y_true, y_pred) -> dict:
        """计算评估指标（与 LightGBM 相同的实现）

        Args:
            y_true: 真实值
            y_pred: 预测值

        Returns:
            指标字典
        """
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        mae = float(mean_absolute_error(y_true, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

        mask = y_true != 0
        mape = (
            float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
            if mask.any()
            else 0.0
        )

        r2 = float(r2_score(y_true, y_pred))

        self._metrics = {
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "mape": round(mape, 2),
            "r2": round(r2, 4),
        }
        return self._metrics

    def _save_global_model(self, is_incremental: bool = False):
        """保存全局模型到磁盘

        【功能说明】
        将训练好的全局模型及所有相关组件保存到文件系统。

        【保存的文件】
        1. model.pth - Transformer 模型权重
        2. scaler.pkl - 特征标准化器
        3. product_encoder.pkl - 商品ID到嵌入索引的映射
        4. metadata.json - 模型元数据

        Args:
            is_incremental: 是否为增量更新
        """
        import pickle

        # 确保目录存在
        os.makedirs(self.GLOBAL_DIR, exist_ok=True)

        # 保存模型
        model_path = os.path.join(self.GLOBAL_DIR, "model.pth")
        self.model.save_to_pth(model_path)

        # 保存标准化器
        scaler_path = os.path.join(self.GLOBAL_DIR, "scaler.pkl")
        with open(scaler_path, "wb") as f:
            pickle.dump(self.scaler, f)

        # 保存商品编码器
        encoder_path = os.path.join(self.GLOBAL_DIR, "product_encoder.pkl")
        with open(encoder_path, "wb") as f:
            pickle.dump(self.product_encoder, f)

        # 保存元数据
        metadata = {
            "model_type": "transformer_global",
            "model_version": datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"),
            "num_products": len(self.product_encoder),
            "embedding_dim": self.model.embedding_dim,
            "d_model": self.model.d_model,
            "nhead": self.model.nhead,
            "num_layers": self.model.num_layers,
            "seq_len": self.params["seq_len"],
            "total_samples": getattr(self, "_total_samples", 0),
            "metrics": self._metrics,
            "feature_names": self._feature_names,
            "last_training_time": datetime.now(timezone.utc).isoformat(),
            "is_incremental": is_incremental,
        }
        meta_path = os.path.join(self.GLOBAL_DIR, "metadata.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        logger.info(f"[Global] 全局模型已保存至 {self.GLOBAL_DIR}")

    def _load_global_model(self):
        """从磁盘加载全局模型

        【功能说明】
        从文件系统加载之前保存的全局模型。

        【加载流程】
        1. 加载模型权重
        2. 加载标准化器
        3. 加载商品编码器
        4. 加载元数据
        """
        import pickle

        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch not installed")

        # 加载模型
        model_path = os.path.join(self.GLOBAL_DIR, "model.pth")
        if not os.path.exists(model_path):
            raise FileNotFoundError("全局 Transformer 模型不存在")

        self.model = TimeSeriesTransformer.load_from_pth(model_path)

        # 加载标准化器
        scaler_path = os.path.join(self.GLOBAL_DIR, "scaler.pkl")
        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)

        # 加载商品编码器
        encoder_path = os.path.join(self.GLOBAL_DIR, "product_encoder.pkl")
        with open(encoder_path, "rb") as f:
            self.product_encoder = pickle.load(f)

        # 加载元数据
        metadata = self._load_metadata()
        self._metrics = metadata.get("metrics", {})
        self._feature_names = metadata.get("feature_names", [])

        logger.info(f"[Global] 全局模型已加载: {self.GLOBAL_DIR}")

    def _load_metadata(self) -> dict:
        """加载元数据

        【功能说明】
        读取模型的元数据 JSON 文件。

        Returns:
            元数据字典
        """
        meta_path = os.path.join(self.GLOBAL_DIR, "metadata.json")
        if not os.path.exists(meta_path):
            return {}
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)