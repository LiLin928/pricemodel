"""backend/app/predictors/__init__.py — 预测器工厂

【模块概述】
提供预测器实例的工厂函数。

【支持的模型】
- prophet: Prophet 时间序列模型（单商品模型）
- lgbm_global: 全局 LightGBM 模型（通过 GlobalLightGBMPredictor）
- transformer_global: 全局 Transformer 模型（通过 GlobalTransformerPredictor）

【注意】
LightGBM 和 Transformer 仅支持全局模型，不再支持单商品模型。
"""

from typing import Optional


def get_predictor(product_id: int, model_type: str, db=None):
    """工厂函数：根据模型类型创建预测器实例

    【功能说明】
    根据模型类型返回对应的预测器实例。

    【支持的模型类型】
    - prophet: Prophet 时间序列模型（单商品模型）
    - lgbm/transformer: 已废弃，请使用全局模型

    Args:
        product_id: 商品ID
        model_type: 模型类型
        db: 数据库会话（可选）

    Returns:
        预测器实例

    Raises:
        ValueError: 不支持的模型类型
    """
    if model_type == "prophet":
        from app.predictors.prophet_predictor import ProphetPredictor
        return ProphetPredictor(product_id, db=db)
    elif model_type in ("lgbm", "transformer"):
        raise ValueError(
            f"模型类型 '{model_type}' 已不再支持单商品模式，请使用全局模型。"
            f"训练全局模型: POST /api/training/{model_type}/global"
        )
    else:
        raise ValueError(f"未知模型类型: {model_type}，可选: prophet")