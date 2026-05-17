"""backend/app/predictors/__init__.py — 预测器工厂"""

from typing import Optional


def get_predictor(product_id: int, model_type: str, db=None):
    """Factory: create predictor instance by model type."""
    if model_type == "prophet":
        from app.predictors.prophet_predictor import ProphetPredictor
        return ProphetPredictor(product_id, db=db)
    elif model_type == "lgbm":
        from app.predictors.lgbm_predictor import LightGBMPredictor
        return LightGBMPredictor(product_id, db=db)
    elif model_type == "transformer":
        from app.predictors.transformer_predictor import TransformerPredictor
        return TransformerPredictor(product_id, db=db)
    else:
        raise ValueError(f"未知模型类型: {model_type}，可选: prophet, lgbm, transformer")