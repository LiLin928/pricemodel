"""backend/app/predictors/lgbm_predictor.py — LightGBM 全局预测器

【模块概述】
本模块实现了全局 LightGBM（Light Gradient Boosting Machine）价格预测模型。
LightGBM 是微软开源的梯度提升框架，相比传统 GBDT 具有更快的训练速度和更低的内存占用。

【核心概念解释】
1. 梯度提升（Gradient Boosting）：通过迭代地训练多个弱学习器（决策树），
   每个新模型都尝试纠正前一个模型的错误，最终得到强学习器。

2. 全局模型：一个模型服务所有商品，通过商品ID特征区分不同商品。
   这类似于推荐系统中的 Embedding 思想。

3. 特征工程：从原始数据中提取有用的特征，让模型更容易学习规律。
   - 时间特征：年、月、季度、周期性编码等
   - 滞后特征：过去 N 期的价格
   - 移动平均：过去 N 期的平均价格，用于平滑波动

【优点】
1. 训练效率高：只需要训练一次，就能服务所有商品
2. 数据共享：商品间的共性模式可以被学习到
3. 新商品适配：新增商品只需更新编码器，无需重新训练整个模型
"""

# ============================================================
# 标准库导入
# ============================================================
import gzip          # 用于压缩模型文件，减少存储空间
import json          # 用于读写 JSON 格式的元数据文件
import logging       # 用于记录日志，方便调试和监控
import os            # 用于文件和目录操作
import pickle        # 用于序列化 Python 对象（模型、编码器等）
from datetime import datetime, timedelta, timezone  # 用于处理日期时间
from typing import Optional  # 用于类型注解，表示参数可选

# ============================================================
# 第三方库导入
# ============================================================
import numpy as np   # 数值计算库，处理数组和矩阵运算
import pandas as pd  # 数据处理库，提供 DataFrame 结构
from sqlalchemy.orm import Session  # SQLAlchemy 数据库会话类型
from sklearn.preprocessing import LabelEncoder  # 用于将分类变量转为数字

# ============================================================
# 项目内部模块导入
# ============================================================
from app.crud.price_record import get_price_history_by_product  # 获取商品历史价格记录
from app.config import LGBM_DEFAULT_PARAMS  # LightGBM 默认超参数配置

# 创建日志记录器，名称为当前模块名
logger = logging.getLogger(__name__)

# ============================================================
# 检查 LightGBM 是否安装
# ============================================================
LIGHTGBM_AVAILABLE = False
try:
    import lightgbm as lgb  # LightGBM 主模块
    LIGHTGBM_AVAILABLE = True
except ImportError:
    logger.warning("LightGBM not installed, GlobalLightGBMPredictor unavailable")


# ============================================================
# 全局 LightGBM 预测器
# ============================================================


class GlobalLightGBMPredictor:
    """全局 LightGBM 预测器 - 一个模型服务所有商品

    【设计思路】
    使用一个统一的模型来预测所有商品的价格，
    通过添加 "product_id_encoded" 作为特征，让模型学会区分不同商品的价格模式。

    【优点】
    1. 训练效率高：只需要训练一次，就能服务所有商品
    2. 数据共享：商品间的共性模式可以被学习到
    3. 新商品适配：新增商品只需更新编码器，无需重新训练整个模型
    """

    # 全局模型存储目录（在 __init__ 中设置）
    GLOBAL_DIR = None

    # 特征列定义
    FEATURE_COLUMNS = [
        "year", "month", "quarter", "month_sin", "month_cos",
        "is_peak_season", "is_low_season",
        "lag_1", "lag_2", "lag_3", "lag_6",
        "ma_3", "ma_6",
        "order_quantity", "shipping_cost", "payment_days",
        "market_price", "price_to_market_ratio",
        "category_encoded", "supplier_tier_encoded",
        "product_id_encoded",
    ]

    def __init__(self, db: Optional[Session] = None):
        """初始化全局预测器

        Args:
            db: 数据库会话（可选）
        """
        from app.config import MODELS_DIR
        self.GLOBAL_DIR = os.path.join(MODELS_DIR, "global", "lgbm")

        self.db = db
        self.model = None
        self._label_encoders = {}
        self.product_encoder = {}
        self._metrics = {}
        self._feature_names = []
        self.params = {}

    def collect_global_training_data(self, db: Session) -> dict:
        """收集所有商品的训练数据

        【功能说明】
        从数据库查询所有活跃商品的历史价格记录，
        并为每个商品构建特征，最终合并为一个大的数据集。

        【数据处理流程】
        1. 查询所有状态为"active"的商品
        2. 为每个商品创建临时预测器并准备数据
        3. 给每条记录添加 product_id 标识
        4. 合并所有商品的数据
        5. 对分类变量进行编码（包括 product_id）

        【商品编码器说明】
        product_encoder 将商品ID映射到数字索引：
        - 例如：{商品1: 0, 商品2: 1, 商品3: 2}
        - 这样模型就能通过数字区分不同商品

        Args:
            db: 数据库会话

        Returns:
            包含数据和统计信息的字典：
            - df: 合并后的 DataFrame
            - num_products: 商品总数
        """
        from app.models.product import Product

        # 查询所有活跃商品
        products = db.query(Product).filter(Product.status == "active").all()
        product_ids = [p.id for p in products]

        logger.info(f"[Global LGBM] 查询到 {len(products)} 个活跃商品")

        # ============================================================
        # 创建商品ID编码器
        # ============================================================
        # 将每个商品ID映射到一个唯一的索引值
        # 例如：{1: 0, 2: 1, 5: 2} 表示商品1对应索引0，商品2对应索引1...
        self.product_encoder = {pid: idx for idx, pid in enumerate(product_ids)}

        # 同时创建 LabelEncoder，用于特征编码
        le_product = LabelEncoder()
        le_product.fit([str(pid) for pid in product_ids])
        self._label_encoders["product_id"] = le_product

        # 收集所有商品的数据
        all_rows = []
        skipped_products = []  # 记录跳过的商品（数据不足）

        # ============================================================
        # 遍历每个商品，收集数据
        # ============================================================
        for product in products:
            # 创建临时预测器用于数据准备
            temp_predictor = LightGBMPredictor(product.id)
            temp_predictor.product_id = product.id

            try:
                # 获取该商品的历史记录
                records = get_price_history_by_product(db, product.id)

                # 检查数据量是否足够
                if len(records) < 6:
                    skipped_products.append(product.id)
                    logger.warning(f"跳过 product_id={product.id}: 数据不足（需>=6条，实际{len(records)}条）")
                    continue

                # 为每条记录构建特征行，并添加商品ID标识
                for r in records:
                    row = {
                        "record_date": r.record_date,
                        "purchase_price": r.purchase_price,
                        "market_price": r.market_price or r.purchase_price,
                        "order_quantity": r.order_quantity or 0,
                        "shipping_cost": r.shipping_cost or 0,
                        "payment_days": r.payment_days or 30,
                        "product_id": str(product.id),  # 商品ID，将被编码
                    }

                    # 添加分类信息
                    if r.product and r.product.category:
                        row["category_path"] = r.product.category.name
                    else:
                        row["category_path"] = "unknown"
                    if r.supplier:
                        row["supplier_tier"] = r.supplier.tier or "B"
                    else:
                        row["supplier_tier"] = "B"

                    all_rows.append(row)

            except Exception as e:
                skipped_products.append(product.id)
                logger.warning(f"跳过 product_id={product.id}: {e}")

        # 记录跳过的商品信息
        if skipped_products:
            logger.info(f"[Global LGBM] 跳过 {len(skipped_products)} 个商品: {skipped_products[:10]}...")

        # 检查是否有足够的数据
        if not all_rows:
            raise ValueError("没有足够的训练数据")

        # 转换为 DataFrame
        df = pd.DataFrame(all_rows)

        # ============================================================
        # 特征工程
        # ============================================================
        df = self._add_time_features(df)
        df = self._add_lag_features(df, "purchase_price")
        df = self._add_ma_features(df, "purchase_price")
        df["price_to_market_ratio"] = df["purchase_price"] / df["market_price"].replace(0, np.nan)
        df["price_to_market_ratio"] = df["price_to_market_ratio"].fillna(1.0)

        # ============================================================
        # 编码所有分类变量（包括 product_id）
        # ============================================================
        for col in ["product_id", "category_path", "supplier_tier"]:
            if col in df.columns:
                if col not in self._label_encoders:
                    le = LabelEncoder()
                    le.fit(df[col].astype(str).unique())
                    self._label_encoders[col] = le

                le = self._label_encoders[col]
                # 处理未见过的值：扩展编码器
                seen_classes = set(le.classes_)
                new_vals = set(df[col].astype(str).unique()) - seen_classes
                if new_vals:
                    le.classes_ = np.append(le.classes_, list(new_vals))

                # 转换为编码值
                df[f"{col}_encoded"] = le.transform(df[col].astype(str))

        # ============================================================
        # 设置特征列表（包含 product_id_encoded）
        # ============================================================
        self._feature_names = [
            "year", "month", "quarter", "month_sin", "month_cos",
            "is_peak_season", "is_low_season",
            "lag_1", "lag_2", "lag_3", "lag_6",
            "ma_3", "ma_6",
            "order_quantity", "shipping_cost", "payment_days",
            "market_price", "price_to_market_ratio",
            "category_encoded", "supplier_tier_encoded",
            "product_id_encoded",  # 新增：商品ID编码，让模型区分不同商品
        ]
        self._feature_names = [c for c in self._feature_names if c in df.columns]

        logger.info(f"[Global LGBM] 成功收集 {len(df)} 条记录，来自 {len(product_ids) - len(skipped_products)} 个商品")

        return {
            "df": df.dropna().reset_index(drop=True),
            "num_products": len(product_ids),
        }

    def train_global(self, db: Session) -> dict:
        """训练全局 LightGBM 模型

        【功能说明】
        使用所有商品的数据训练一个统一的 LightGBM 模型。
        模型会学习所有商品的价格规律，并通过商品ID特征区分不同商品。

        【训练流程】
        1. 收集所有商品的数据
        2. 按时间顺序划分训练集和测试集
        3. 训练 LightGBM 模型
        4. 评估整体性能和各商品性能
        5. 保存模型

        【评估指标说明】
        - overall: 整体评估指标
        - per_product: 每个商品单独的评估指标
        这样可以了解模型在哪些商品上表现好，哪些商品上表现差。

        Args:
            db: 数据库会话

        Returns:
            训练结果字典，包含：
            - model_type: 模型类型
            - num_products: 商品数量
            - total_samples: 总样本数
            - metrics: 评估指标
        """
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("LightGBM not installed")

        from app.config import LGBM_DEFAULT_PARAMS

        logger.info("[Global LGBM] 开始收集训练数据...")

        # 收集所有商品的数据
        data = self.collect_global_training_data(db)
        df = data["df"]
        num_products = data["num_products"]

        logger.info(f"[Global LGBM] 数据收集完成: {len(df)} 条记录, {num_products} 个商品, 特征数: {len(self._feature_names)}")

        # 准备特征和目标变量
        X = df[self._feature_names]
        y = df["purchase_price"]

        # 按时间顺序划分数据集
        split_idx = int(len(df) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        logger.info(f"[Global LGBM] 数据划分: 训练集 {len(X_train)} 条, 测试集 {len(X_test)} 条")

        # 创建 LightGBM 数据集
        train_data = lgb.Dataset(X_train, label=y_train)
        valid_data = lgb.Dataset(X_test, label=y_test, reference=train_data)

        # 训练模型
        params = {**LGBM_DEFAULT_PARAMS, "verbosity": -1}
        logger.info(f"[Global LGBM] 开始训练: n_estimators={params.get('n_estimators')}, learning_rate={params.get('learning_rate')}")

        self.model = lgb.train(
            params,
            train_data,
            valid_sets=[valid_data],
            callbacks=[lgb.early_stopping(10), lgb.log_evaluation(0)],
        )
        self.params = params

        logger.info("[Global LGBM] 训练完成，开始评估...")

        # 在测试集上评估
        y_pred = self.model.predict(X_test)
        self._compute_metrics(y_test.values, y_pred)

        logger.info(f"[Global LGBM] 评估结果: MAE={self._metrics['mae']}, RMSE={self._metrics['rmse']}, MAPE={self._metrics['mape']}%, R2={self._metrics['r2']}")

        # ============================================================
        # 计算每个商品的单独指标
        # ============================================================
        per_product_metrics = {}
        product_id_col = df["product_id_encoded"].iloc[split_idx:]
        unique_products = product_id_col.unique()

        for prod_enc in unique_products:
            # 筛选该商品的测试数据
            mask = product_id_col == prod_enc
            if mask.sum() > 0:
                prod_y_true = y_test.iloc[mask].values if hasattr(y_test, 'iloc') else y_test[mask]
                prod_y_pred = y_pred[mask]

                # 计算该商品的评估指标
                prod_mae = float(np.mean(np.abs(prod_y_true - prod_y_pred)))
                prod_rmse = float(np.sqrt(np.mean((prod_y_true - prod_y_pred) ** 2)))

                # 将编码值转回商品ID
                le = self._label_encoders["product_id"]
                product_id_str = le.inverse_transform([prod_enc])[0]
                product_id = int(product_id_str)

                per_product_metrics[str(product_id)] = {
                    "mae": round(prod_mae, 4),
                    "rmse": round(prod_rmse, 4),
                    "samples": int(mask.sum()),
                }

        # 保存模型到磁盘
        logger.info("[Global LGBM] 正在保存模型...")
        self._save_global_model()

        logger.info("[Global LGBM] ========== 全局训练完成 ========== ")

        return {
            "model_type": "lgbm_global",
            "num_products": num_products,
            "total_samples": len(df),
            "metrics": {
                "overall": self._metrics,
                "per_product": per_product_metrics,
            },
        }

    def incremental_update(self, db: Session, epochs: int = 5) -> dict:
        """增量更新全局模型

        【功能说明】
        当有新商品或新数据时，不需要从头训练整个模型，
        而是在现有模型基础上进行增量学习。

        【增量更新 vs 全量训练】
        - 全量训练：丢弃旧模型，用所有数据重新训练
        - 增量更新：保留旧模型知识，只学习新变化

        【LightGBM 的增量学习】
        LightGBM 支持 init_model 参数，可以以已有模型为起点继续训练：
        - 保留已学习的模式
        - 只需要较少的迭代次数
        - 适合数据量大的场景

        Args:
            db: 数据库会话
            epochs: 增量训练的迭代次数（比全量训练少）

        Returns:
            更新结果字典，包含新商品列表、样本数等
        """
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("LightGBM not installed")

        from app.models.price_record import PriceRecord
        from app.config import LGBM_DEFAULT_PARAMS

        logger.info("[Global LGBM] ========== 开始增量更新 ========== ")

        # 加载现有模型
        self._load_global_model()

        # ============================================================
        # 检查是否有新商品
        # ============================================================
        from app.models.product import Product
        products = db.query(Product).filter(Product.status == "active").all()
        existing_ids = set(self.product_encoder.keys())
        new_products = []

        for p in products:
            if p.id not in existing_ids:
                new_products.append(p.id)
                # 为新商品分配编码索引
                new_idx = len(self.product_encoder)
                self.product_encoder[p.id] = new_idx

        if new_products:
            logger.info(f"[Incremental LGBM] 发现 {len(new_products)} 个新商品: {new_products[:10]}...")
            # 扩展商品ID编码器
            le = self._label_encoders["product_id"]
            new_classes = [str(pid) for pid in new_products]
            le.classes_ = np.append(le.classes_, new_classes)

        # 收集所有数据（LightGBM 需要完整数据进行增量训练）
        logger.info("[Incremental LGBM] 收集训练数据...")
        data = self.collect_global_training_data(db)
        df = data["df"]

        X = df[self._feature_names]
        y = df["purchase_price"]

        logger.info(f"[Incremental LGBM] 数据准备完成: {len(df)} 条记录, epochs={epochs}")

        # ============================================================
        # 增量训练（warm_start）
        # ============================================================
        params = {**LGBM_DEFAULT_PARAMS, "verbosity": -1}
        train_data = lgb.Dataset(X, label=y)

        # init_model 参数实现增量学习：以现有模型为起点继续训练
        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=epochs,
            init_model=self.model,  # 关键：使用现有模型作为起点
            callbacks=[lgb.log_evaluation(0)],
        )

        # 保存更新后的模型
        logger.info("[Incremental LGBM] 正在保存更新后的模型...")
        self._save_global_model(is_incremental=True)

        logger.info("[Incremental LGBM] ========== 增量更新完成 ========== ")

        return {
            "new_products": new_products,
            "total_samples": len(df),
            "epochs": epochs,
        }

    def predict_single(self, db: Session, product_id: int) -> dict:
        """使用全局模型预测单个商品的价格

        【功能说明】
        调用全局模型，预测指定商品下个月的价格。

        【预测流程】
        1. 加载全局模型（如果尚未加载）
        2. 检查商品是否在训练范围内
        3. 获取商品最新历史数据
        4. 构建预测特征（包含商品ID编码）
        5. 调用模型预测

        Args:
            db: 数据库会话
            product_id: 商品ID

        Returns:
            预测结果字典

        Raises:
            ValueError: 商品不在训练范围内或无历史数据
        """
        # 懒加载模型
        if self.model is None:
            self._load_global_model()

        # 检查商品是否在全局模型中
        if product_id not in self.product_encoder:
            raise ValueError(f"商品 {product_id} 不在全局模型训练范围内")

        # 获取历史数据
        records = get_price_history_by_product(db, product_id)
        if not records:
            raise ValueError(f"商品 {product_id} 无历史数据")

        last_record = records[-1]
        last_date = last_record.record_date

        # ============================================================
        # 计算预测日期
        # ============================================================
        import calendar
        next_month = last_date.month + 1
        next_year = last_date.year
        if next_month > 12:
            next_month = 1
            next_year += 1
        _, last_day = calendar.monthrange(next_year, next_month)
        future_date = pd.Timestamp(year=next_year, month=next_month, day=min(last_day, 28))

        # ============================================================
        # 构建预测特征行
        # ============================================================
        row = {
            "record_date": future_date,
            "purchase_price": last_record.purchase_price,
            "market_price": last_record.market_price or last_record.purchase_price,
            "order_quantity": last_record.order_quantity or 0,
            "shipping_cost": last_record.shipping_cost or 0,
            "payment_days": last_record.payment_days or 30,
            "product_id": str(product_id),  # 商品ID（关键特征）
        }

        # 添加分类信息
        if last_record.product and last_record.product.category:
            row["category_path"] = last_record.product.category.name
        else:
            row["category_path"] = "unknown"
        if last_record.supplier:
            row["supplier_tier"] = last_record.supplier.tier or "B"
        else:
            row["supplier_tier"] = "B"

        # 构建特征
        df_future = pd.DataFrame([row])
        df_future = self._add_time_features(df_future)
        df_future = self._add_lag_features(df_future, "purchase_price")
        df_future = self._add_ma_features(df_future, "purchase_price")
        df_future["price_to_market_ratio"] = df_future["purchase_price"] / df_future["market_price"].replace(0, np.nan)
        df_future["price_to_market_ratio"] = df_future["price_to_market_ratio"].fillna(1.0)

        # 编码分类变量（使用训练时的编码器）
        for col in ["product_id", "category_path", "supplier_tier"]:
            if col in df_future.columns and col in self._label_encoders:
                le = self._label_encoders[col]
                val = df_future[col].iloc[0]
                # 处理未知值
                if val not in le.classes_:
                    df_future[f"{col}_encoded"] = 0
                else:
                    df_future[f"{col}_encoded"] = le.transform([val])[0]

        # 预测
        X_future = df_future[self._feature_names]
        predicted = float(self.model.predict(X_future)[0])

        # 计算特征重要性
        importance = {}
        if hasattr(self.model, "feature_importance"):
            imp_values = self.model.feature_importance(importance_type="gain")
            for name, val in zip(self._feature_names, imp_values):
                if val > 0:
                    importance[name] = round(float(val), 4)

        return {
            "predict_date": future_date.strftime("%Y-%m-%d"),
            "predicted_price": round(predicted, 2),
            "confidence_lower": round(predicted * 0.9, 2),
            "confidence_upper": round(predicted * 1.1, 2),
            "feature_importance": importance,
        }

    def predict_batch(self, db: Session, product_ids: list[int]) -> list[dict]:
        """批量预测多个商品的价格

        【功能说明】
        一次性预测多个商品的价格，提高效率。

        【应用场景】
        - 仪表盘批量展示多个商品的预测价格
        - 定时任务批量更新预测结果

        Args:
            db: 数据库会话
            product_ids: 商品ID列表

        Returns:
            预测结果列表，每个元素是一个商品的结果字典
        """
        results = []
        for product_id in product_ids:
            try:
                result = self.predict_single(db, product_id)
                result["product_id"] = product_id
                results.append(result)
            except ValueError as e:
                # 如果预测失败，记录错误而不是中断整个批量
                results.append({"product_id": product_id, "error": str(e)})
        return results

    def get_global_status(self) -> dict:
        """获取全局模型的状态信息

        【功能说明】
        检查全局模型是否存在，并返回其状态信息。
        用于前端显示模型状态。

        Returns:
            状态字典：
            - exists: 模型是否存在
            - model_type: 模型类型
            - num_products: 训练过的商品数量
            - metrics: 评估指标
            - last_training_time: 上次训练时间
        """
        import os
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
            "model_type": "lgbm_global",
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
        """计算回归评估指标

        【指标说明】
        - MAE (Mean Absolute Error): 平均绝对误差
          → 预测值与真实值差值的平均数
          → 例如 MAE=5 表示平均偏差5元

        - RMSE (Root Mean Squared Error): 均方根误差
          → 对大误差更敏感（因为平方放大了）
          → 例如 RMSE > MAE 说明存在个别大的预测偏差

        - MAPE (Mean Absolute Percentage Error): 平均绝对百分比误差
          → 用百分比表示预测偏差
          → 例如 MAPE=10% 表示平均偏差10%
          → 更直观，便于比较不同价格水平商品的预测效果

        - R² (决定系数): 模型解释数据方差的比例
          → 0-1之间，越接近1越好
          → 例如 R²=0.8 表示模型解释了80%的价格变化

        Args:
            y_true: 真实值数组
            y_pred: 预测值数组

        Returns:
            包含各项指标的字典
        """
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        # 计算各指标
        mae = float(mean_absolute_error(y_true, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

        # MAPE 需要特殊处理（避免除以0）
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

    def _add_time_features(self, df: pd.DataFrame, date_col: str = "record_date") -> pd.DataFrame:
        """添加时间相关特征

        【功能说明】
        从日期列提取时间特征，帮助模型学习时间规律。

        【特征说明】
        - year, month, quarter: 基础时间单位
        - month_sin, month_cos: 月份的周期性编码
          → 为什么要用正弦/余弦？
          → 因为月份是循环的（12月后面是1月）
          → 直接用1-12表示会让模型认为12月和1月差距很大
          → 用三角函数编码后，12月和1月距离很近

        - is_peak_season: 是否旺季（7-9月）
        - is_low_season: 是否淡季（1-3月）

        Args:
            df: 原始 DataFrame
            date_col: 日期列名

        Returns:
            添加了时间特征的 DataFrame
        """
        dates = pd.to_datetime(df[date_col])

        # 基础时间特征
        df["year"] = dates.dt.year
        df["month"] = dates.dt.month
        df["quarter"] = ((dates.dt.month - 1) // 3) + 1

        # 周期性编码（让模型理解月份的循环性质）
        df["month_sin"] = np.sin(2 * np.pi * dates.dt.month / 12)
        df["month_cos"] = np.cos(2 * np.pi * dates.dt.month / 12)

        # 季节标记
        df["is_peak_season"] = dates.dt.month.isin([7, 8, 9]).astype(int)
        df["is_low_season"] = dates.dt.month.isin([1, 2, 3]).astype(int)

        return df

    def _add_lag_features(self, df: pd.DataFrame, col: str = "purchase_price", lags: list = None):
        """添加滞后特征（Lag Features）

        【功能说明】
        创建过去N期的价格作为新特征。
        这是时间序列预测中最重要的特征之一。

        【原理】
        价格通常有惯性，本月价格与上月价格高度相关。
        通过滞后特征，模型可以学习这种自相关性。

        【示例】
        假设价格序列：[100, 105, 110, 108, 112]
        lag_1: [NaN, 100, 105, 110, 108]  （上个月的价格）
        lag_2: [NaN, NaN, 100, 105, 110] （两个月前的价格）

        Args:
            df: DataFrame
            col: 要计算滞后的列名
            lags: 滞后期列表，默认[1,2,3,6]

        Returns:
            添加了滞后特征的 DataFrame
        """
        if lags is None:
            lags = [1, 2, 3, 6]

        # 全局数据需要按商品分组计算
        if "product_id" in df.columns:
            for lag in lags:
                # shift(lag) 表示向上移动lag行，即取lag期前的值
                df[f"lag_{lag}"] = df.groupby("product_id")[col].shift(lag)
        else:
            for lag in lags:
                df[f"lag_{lag}"] = df[col].shift(lag)

        return df

    def _add_ma_features(self, df: pd.DataFrame, col: str = "purchase_price", windows: list = None):
        """添加移动平均特征（Moving Average Features）

        【功能说明】
        计算过去N期的平均值作为特征。
        移动平均可以平滑短期波动，反映趋势。

        【原理】
        移动平均消除了个别异常值的影响，
        让模型更关注长期趋势而非短期波动。

        【示例】
        价格序列：[100, 105, 110, 108, 112]
        ma_3: [100, 102.5, 105, 107.67, 110]  （过去3期的平均）
        ma_6: ... （过去6期的平均）

        Args:
            df: DataFrame
            col: 要计算移动平均的列名
            windows: 窗口大小列表，默认[3, 6]

        Returns:
            添加了移动平均特征的 DataFrame
        """
        if windows is None:
            windows = [3, 6]

        if "product_id" in df.columns:
            # 全局数据：按商品分组计算
            for w in windows:
                df[f"ma_{w}"] = df.groupby("product_id")[col].rolling(w, min_periods=1).mean().reset_index(level=0, drop=True)
        else:
            # 单商品数据：直接计算
            for w in windows:
                df[f"ma_{w}"] = df[col].rolling(w, min_periods=1).mean()

        return df

    def _save_global_model(self, is_incremental: bool = False):
        """保存全局模型到磁盘

        【功能说明】
        将训练好的模型及所有相关数据保存到文件系统，
        以便后续加载使用。

        【保存内容】
        1. model.pkl.gz: 模型本身 + 编码器 + 特征名 + 指标（压缩格式）
        2. metadata.json: 元数据（JSON格式，便于阅读和查询）

        【元数据说明】
        元数据保存了模型的版本、训练时间、评估指标等信息，
        用于版本控制和状态查询。

        Args:
            is_incremental: 是否为增量更新
        """
        import os
        # 确保目录存在
        os.makedirs(self.GLOBAL_DIR, exist_ok=True)

        # ============================================================
        # 保存模型文件（二进制压缩格式）
        # ============================================================
        model_path = os.path.join(self.GLOBAL_DIR, "model.pkl.gz")
        data = {
            "model": self.model,                    # LightGBM 模型对象
            "label_encoders": self._label_encoders, # 分类变量编码器
            "product_encoder": self.product_encoder, # 商品ID编码映射
            "feature_names": self._feature_names,   # 特征列名
            "metrics": self._metrics,               # 评估指标
            "params": self.params,                  # 模型参数
        }
        with open(model_path, "wb") as f:
            f.write(gzip.compress(pickle.dumps(data)))

        # ============================================================
        # 保存元数据（JSON格式，便于读取和展示）
        # ============================================================
        metadata = {
            "model_type": "lgbm_global",
            "model_version": datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"),  # 版本号：时间戳
            "num_products": len(self.product_encoder),
            "total_samples": getattr(self, "_total_samples", 0),
            "metrics": self._metrics,
            "feature_names": self._feature_names,
            "last_training_time": datetime.now(timezone.utc).isoformat(),
            "is_incremental": is_incremental,
        }
        meta_path = os.path.join(self.GLOBAL_DIR, "metadata.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        logger.info(f"[Global LGBM] 全局模型已保存至 {self.GLOBAL_DIR}")

    def _load_global_model(self):
        """从磁盘加载全局模型

        【功能说明】
        从文件系统加载之前保存的模型，
        用于预测或增量更新。

        【加载流程】
        1. 检查文件是否存在
        2. 读取并解压模型文件
        3. 恢复模型对象和相关数据

        Raises:
            ImportError: LightGBM 未安装
            FileNotFoundError: 模型文件不存在
        """
        import os
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("LightGBM not installed")

        model_path = os.path.join(self.GLOBAL_DIR, "model.pkl.gz")
        if not os.path.exists(model_path):
            raise FileNotFoundError("全局 LightGBM 模型不存在")

        # 解压并反序列化
        data = pickle.loads(gzip.decompress(open(model_path, "rb").read()))

        # 恢复各个组件
        self.model = data["model"]
        self._label_encoders = data["label_encoders"]
        self.product_encoder = data["product_encoder"]
        self._feature_names = data["feature_names"]
        self._metrics = data.get("metrics", {})
        self.params = data.get("params", {})

        logger.info(f"[Global LGBM] 全局模型已加载: {self.GLOBAL_DIR}")

    def _load_metadata(self) -> dict:
        """加载元数据

        【功能说明】
        从磁盘读取模型的元数据（JSON格式），
        用于状态查询，无需加载完整模型。

        【使用场景】
        - 前端显示模型状态
        - 判断是否需要重新训练
        - 版本比较

        Returns:
            元数据字典，如果文件不存在则返回空字典
        """
        meta_path = os.path.join(self.GLOBAL_DIR, "metadata.json")
        if not os.path.exists(meta_path):
            return {}
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)