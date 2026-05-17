"""backend/app/routers/predict.py — /api/predict + /api/models"""

import logging
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.crud.product import get_product
from app.crud.prediction import create_prediction as save_prediction
from app.predictors import get_predictor
from app.schemas.prediction import PredictRequest, MultiPredictRequest, PredictionOut
from app.schemas import ApiResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["预测"])


def _parse_predict_date(date_str: str):
    """Convert predict_date string to date object."""
    if isinstance(date_str, str):
        return datetime.strptime(date_str, "%Y-%m-%d").date()
    return date_str


@router.post("/predict", response_model=ApiResponse)
def predict(data: PredictRequest, db: Session = Depends(get_db)):
    """Single model prediction - train if not already trained.

    For transformer/lgbm: uses global model if available.
    """
    if not get_product(db, data.product_id):
        raise HTTPException(status_code=404, detail="商品不存在")

    try:
        # Check if global transformer exists for transformer predictions
        if data.model_type == "transformer":
            from app.predictors.transformer_predictor import GlobalTransformerPredictor
            import os
            from app.config import GLOBAL_TRANSFORMER_DIR

            if os.path.exists(GLOBAL_TRANSFORMER_DIR):
                # Use global model
                global_predictor = GlobalTransformerPredictor(db)
                result = global_predictor.predict_single(db, data.product_id)
                result["model_type"] = "transformer_global"

                metadata = global_predictor._load_metadata()
                result["model_version"] = metadata.get("model_version", "")

                # Save prediction to DB
                save_prediction(
                    db,
                    product_id=data.product_id,
                    predict_date=_parse_predict_date(result["predict_date"]),
                    predicted_price=result["predicted_price"],
                    model_type="transformer_global",
                    confidence_lower=result.get("confidence_lower"),
                    confidence_upper=result.get("confidence_upper"),
                    feature_importance=str(result.get("feature_importance", {})),
                    model_version=result.get("model_version"),
                )

                return ApiResponse(message="全局 Transformer 预测完成", data=result)

        # Check if global LightGBM exists for lgbm predictions
        if data.model_type == "lgbm":
            from app.predictors.lgbm_predictor import GlobalLightGBMPredictor
            import os
            from app.config import MODELS_DIR

            global_lgbm_dir = os.path.join(MODELS_DIR, "global", "lgbm")
            if os.path.exists(global_lgbm_dir):
                # Use global model
                global_predictor = GlobalLightGBMPredictor(db)
                result = global_predictor.predict_single(db, data.product_id)
                result["model_type"] = "lgbm_global"

                metadata = global_predictor._load_metadata()
                result["model_version"] = metadata.get("model_version", "")

                # Save prediction to DB
                save_prediction(
                    db,
                    product_id=data.product_id,
                    predict_date=_parse_predict_date(result["predict_date"]),
                    predicted_price=result["predicted_price"],
                    model_type="lgbm_global",
                    confidence_lower=result.get("confidence_lower"),
                    confidence_upper=result.get("confidence_upper"),
                    feature_importance=str(result.get("feature_importance", {})),
                    model_version=result.get("model_version"),
                )

                return ApiResponse(message="全局 LightGBM 预测完成", data=result)

        # Fall back to single-product model (prophet or legacy lgbm/transformer)
        predictor = get_predictor(data.product_id, data.model_type, db)

        # 先尝试加载已训练模型
        loaded = predictor.load_model(db)
        if not loaded:
            # 模型不存在则训练
            result = predictor.train_and_predict(db, months=data.months)
        else:
            # 使用已训练模型预测
            result = predictor.predict(db, months=data.months)
            result["model_type"] = data.model_type
            result["model_version"] = predictor._metrics.get("model_version", "")

        # Save prediction to DB
        save_prediction(
            db,
            product_id=data.product_id,
            predict_date=_parse_predict_date(result["predict_date"]),
            predicted_price=result["predicted_price"],
            model_type=result["model_type"],
            confidence_lower=result.get("confidence_lower"),
            confidence_upper=result.get("confidence_upper"),
            feature_importance=str(result.get("feature_importance", {})),
            model_version=result.get("model_version"),
        )

        return ApiResponse(message=f"{data.model_type.upper()} 预测完成", data=result)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ImportError as e:
        raise HTTPException(status_code=501, detail=str(e))
    except Exception as e:
        logger.exception(f"预测失败 product_id={data.product_id}")
        raise HTTPException(status_code=500, detail=f"预测失败: {str(e)}")


@router.post("/predict/multi", response_model=ApiResponse)
def multi_predict(data: MultiPredictRequest, db: Session = Depends(get_db)):
    """Multi-model comparison prediction - use trained models if available."""
    if not get_product(db, data.product_id):
        raise HTTPException(status_code=404, detail="商品不存在")

    results = []
    for model_type in data.model_types:
        try:
            predictor = get_predictor(data.product_id, model_type, db)

            # 先尝试加载已训练模型
            loaded = predictor.load_model(db)
            if loaded:
                result = predictor.predict(db, months=data.months)
                result["model_type"] = model_type
                result["model_version"] = predictor._metrics.get("model_version", "")
                result["using_trained"] = True
            else:
                # 模型不存在则训练后预测
                result = predictor.train_and_predict(db, months=data.months)
                result["using_trained"] = False
            results.append(result)

            # Save to DB
            save_prediction(
                db,
                product_id=data.product_id,
                predict_date=_parse_predict_date(result["predict_date"]),
                predicted_price=result["predicted_price"],
                model_type=model_type,
                confidence_lower=result.get("confidence_lower"),
                confidence_upper=result.get("confidence_upper"),
                feature_importance=str(result.get("feature_importance", {})),
                model_version=result.get("model_version"),
            )
        except Exception as e:
            logger.warning(f"{model_type} 预测失败: {e}")
            results.append({"model_type": model_type, "error": str(e)})

    return ApiResponse(message=f"多模型预测完成: {len(results)} 个模型", data=results)


@router.get("/models/{product_id}/info", response_model=ApiResponse)
def model_info(product_id: int, model_type: str = "lgbm", db: Session = Depends(get_db)):
    predictor = get_predictor(product_id, model_type, db)
    loaded = predictor.load_model(db)
    if not loaded:
        raise HTTPException(status_code=404, detail="模型不存在，请先训练")
    return ApiResponse(data=predictor.get_model_info())


@router.post("/models/{product_id}/save", response_model=ApiResponse)
def save_model(product_id: int, model_type: str = "lgbm", db: Session = Depends(get_db)):
    predictor = get_predictor(product_id, model_type, db)
    if not predictor.is_trained:
        raise HTTPException(status_code=400, detail="模型未训练，无法保存")
    predictor._save_model(db)
    return ApiResponse(message=f"{model_type} 模型保存成功")


@router.post("/models/{product_id}/load", response_model=ApiResponse)
def load_model(product_id: int, model_type: str = "lgbm", db: Session = Depends(get_db)):
    predictor = get_predictor(product_id, model_type, db)
    loaded = predictor.load_model(db)
    if not loaded:
        raise HTTPException(status_code=404, detail="模型文件不存在")
    return ApiResponse(message=f"{model_type} 模型加载成功", data=predictor.get_model_info())


@router.get("/models/{product_id}/importance", response_model=ApiResponse)
def feature_importance(product_id: int, db: Session = Depends(get_db)):
    predictor = get_predictor(product_id, "lgbm", db)
    loaded = predictor.load_model(db)
    if not loaded:
        raise HTTPException(status_code=404, detail="LightGBM 模型不存在")
    if not hasattr(predictor.model, "feature_importance"):
        raise HTTPException(status_code=400, detail="该模型不支持特征重要性")
    imp = predictor.model.feature_importance(importance_type="gain")
    names = predictor._feature_names
    items = sorted(
        [{"feature": n, "importance": round(float(v), 4)} for n, v in zip(names, imp) if v > 0],
        key=lambda x: x["importance"],
        reverse=True,
    )
    return ApiResponse(data=items)


@router.get("/predictions", response_model=ApiResponse)
def prediction_history(db: Session = Depends(get_db)):
    from app.crud.prediction import get_predictions
    preds = get_predictions(db)
    items = []
    for p in preds:
        items.append(PredictionOut(
            id=p.id, product_id=p.product_id, predict_date=p.predict_date,
            predicted_price=p.predicted_price, model_type=p.model_type,
            confidence_lower=p.confidence_lower, confidence_upper=p.confidence_upper,
            feature_importance=p.feature_importance, model_version=p.model_version,
            created_at=p.created_at,
            product_name=p.product.name if p.product else None,
        ).model_dump())
    return ApiResponse(data=items)


@router.post("/models/pretrain/transformer", response_model=ApiResponse)
def pretrain_transformer(db: Session = Depends(get_db)):
    from app.predictors.transformer_predictor import TransformerPredictor
    try:
        path = TransformerPredictor.pretrain(db)
        return ApiResponse(message="Transformer 预训练完成", data={"path": path})
    except Exception as e:
        logger.exception("预训练失败")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/models/finetune/{product_id}", response_model=ApiResponse)
def finetune_transformer(product_id: int, db: Session = Depends(get_db)):
    if not get_product(db, product_id):
        raise HTTPException(status_code=404, detail="商品不存在")
    try:
        predictor = get_predictor(product_id, "transformer", db)
        predictor.load_pretrained()
        result = predictor.train_and_predict(db)
        return ApiResponse(message="Transformer 微调完成", data=result)
    except Exception as e:
        logger.exception("微调失败")
        raise HTTPException(status_code=500, detail=str(e))


# ── Global Transformer Predict API ──


@router.post("/predict/transformer/batch", response_model=ApiResponse)
def batch_predict_transformer(
    product_ids: list[int],
    db: Session = Depends(get_db),
):
    """Batch predict using global Transformer model."""
    from app.predictors.transformer_predictor import GlobalTransformerPredictor

    try:
        predictor = GlobalTransformerPredictor(db)
        results = predictor.predict_batch(db, product_ids)

        # Save predictions to DB
        for r in results:
            if "error" not in r:
                save_prediction(
                    db,
                    product_id=r["product_id"],
                    predict_date=_parse_predict_date(r["predict_date"]),
                    predicted_price=r["predicted_price"],
                    model_type="transformer_global",
                    confidence_lower=r.get("confidence_lower"),
                    confidence_upper=r.get("confidence_upper"),
                    feature_importance=None,
                    model_version=None,
                )

        return ApiResponse(
            message=f"批量预测完成: {len([r for r in results if 'error' not in r])} 成功",
            data=results
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail="全局模型不存在，请先执行全量训练")
    except Exception as e:
        logger.exception("批量预测失败")
        raise HTTPException(status_code=500, detail=str(e))


# ── Global LightGBM Predict API ──


@router.post("/predict/lgbm/batch", response_model=ApiResponse)
def batch_predict_lgbm(
    product_ids: list[int],
    db: Session = Depends(get_db),
):
    """Batch predict using global LightGBM model."""
    from app.predictors.lgbm_predictor import GlobalLightGBMPredictor

    try:
        predictor = GlobalLightGBMPredictor(db)
        results = predictor.predict_batch(db, product_ids)

        # Save predictions to DB
        for r in results:
            if "error" not in r:
                save_prediction(
                    db,
                    product_id=r["product_id"],
                    predict_date=_parse_predict_date(r["predict_date"]),
                    predicted_price=r["predicted_price"],
                    model_type="lgbm_global",
                    confidence_lower=r.get("confidence_lower"),
                    confidence_upper=r.get("confidence_upper"),
                    feature_importance=str(r.get("feature_importance", {})),
                    model_version=None,
                )

        return ApiResponse(
            message=f"批量预测完成: {len([r for r in results if 'error' not in r])} 成功",
            data=results
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail="全局模型不存在，请先执行全量训练")
    except Exception as e:
        logger.exception("批量预测失败")
        raise HTTPException(status_code=500, detail=str(e))