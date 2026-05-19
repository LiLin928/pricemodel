"""backend/app/routers/predict.py — 预测 API 路由

【模块概述】
本模块定义了所有与价格预测相关的 API 接口。
前端通过调用这些接口来获取价格预测结果。

【主要接口】
1. POST /api/predict - 单模型预测
2. POST /api/predict/multi - 多模型对比预测
3. GET /api/models/{product_id}/info - 获取模型信息
4. GET /api/predictions - 获取预测历史

【预测流程】
1. 接收前端请求
2. 验证商品是否存在
3. 调用预测器进行预测
4. 将预测结果保存到数据库
5. 返回结果给前端

【模型策略】
- Prophet: 使用单商品模型（每个商品独立训练）
- LightGBM/Transformer: 使用全局模型（一个模型服务所有商品）
"""

import logging
from datetime import datetime

# FastAPI 相关导入
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

# 项目内部模块
from app.database import get_db  # 数据库会话依赖
from app.crud.product import get_product  # 商品查询
from app.crud.prediction import create_prediction as save_prediction  # 保存预测结果
from app.predictors import get_predictor  # 获取预测器
from app.schemas.prediction import PredictRequest, MultiPredictRequest, PredictionOut  # 请求/响应模型
from app.schemas import ApiResponse  # 统一响应格式

# 创建日志记录器
logger = logging.getLogger(__name__)

# 创建路由器，前缀为 /api，标签为"预测"
router = APIRouter(prefix="/api", tags=["预测"])


def _parse_predict_date(date_str: str):
    """解析预测日期字符串为日期对象

    Args:
        date_str: 日期字符串，格式为 "YYYY-MM-DD"

    Returns:
        date 对象
    """
    if isinstance(date_str, str):
        return datetime.strptime(date_str, "%Y-%m-%d").date()
    return date_str


@router.post("/predict", response_model=ApiResponse)
def predict(data: PredictRequest, db: Session = Depends(get_db)):
    """单模型预测接口

    【功能说明】
    使用指定的模型类型预测单个商品的价格。

    【模型策略】
    - transformer: 使用全局 Transformer 模型
    - lgbm: 使用全局 LightGBM 模型
    - prophet: 使用单商品模型（需先训练）

    【请求参数】
    - product_id: 商品ID
    - model_type: 模型类型（prophet/lgbm/transformer）
    - months: 预测月数

    【响应数据】
    - predict_date: 预测日期
    - predicted_price: 预测价格
    - confidence_lower/upper: 置信区间
    - feature_importance: 特征重要性
    - model_version: 模型版本
    """
    # 验证商品是否存在
    if not get_product(db, data.product_id):
        raise HTTPException(status_code=404, detail="商品不存在")

    try:
        # ============================================================
        # 全局 Transformer 模型预测
        # ============================================================
        if data.model_type == "transformer":
            from app.predictors.transformer_predictor import GlobalTransformerPredictor
            import os
            from app.config import GLOBAL_TRANSFORMER_DIR

            # 检查全局模型是否存在
            if not os.path.exists(GLOBAL_TRANSFORMER_DIR):
                raise HTTPException(
                    status_code=404,
                    detail="全局 Transformer 模型不存在，请先执行全局训练: POST /api/training/transformer/global"
                )

            global_predictor = GlobalTransformerPredictor(db)
            result = global_predictor.predict_single(db, data.product_id)
            result["model_type"] = "transformer_global"

            # 加载模型版本信息
            metadata = global_predictor._load_metadata()
            result["model_version"] = metadata.get("model_version", "")

            # 保存预测结果到数据库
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

        # ============================================================
        # 全局 LightGBM 模型预测
        # ============================================================
        if data.model_type == "lgbm":
            from app.predictors.lgbm_predictor import GlobalLightGBMPredictor
            import os
            from app.config import MODELS_DIR

            global_lgbm_dir = os.path.join(MODELS_DIR, "global", "lgbm")
            # 检查全局模型是否存在
            if not os.path.exists(global_lgbm_dir):
                raise HTTPException(
                    status_code=404,
                    detail="全局 LightGBM 模型不存在，请先执行全局训练: POST /api/training/lgbm/global"
                )

            global_predictor = GlobalLightGBMPredictor(db)
            result = global_predictor.predict_single(db, data.product_id)
            result["model_type"] = "lgbm_global"

            metadata = global_predictor._load_metadata()
            result["model_version"] = metadata.get("model_version", "")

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

        # ============================================================
        # Prophet 单商品模型预测
        # ============================================================
        # 获取预测器实例
        predictor = get_predictor(data.product_id, data.model_type, db)

        # 尝试加载已训练的模型
        loaded = predictor.load_model(db)
        if not loaded:
            # 模型不存在，先训练后预测
            result = predictor.train_and_predict(db, months=data.months)
        else:
            # 使用已训练模型预测
            result = predictor.predict(db, months=data.months)
            result["model_type"] = data.model_type
            result["model_version"] = predictor._metrics.get("model_version", "")

        # 保存预测结果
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
        # 参数错误
        raise HTTPException(status_code=400, detail=str(e))
    except ImportError as e:
        # 依赖缺失
        raise HTTPException(status_code=501, detail=str(e))
    except Exception as e:
        # 其他错误
        logger.exception(f"预测失败 product_id={data.product_id}")
        raise HTTPException(status_code=500, detail=f"预测失败: {str(e)}")


@router.post("/predict/multi", response_model=ApiResponse)
def multi_predict(data: MultiPredictRequest, db: Session = Depends(get_db)):
    """多模型对比预测接口

    【功能说明】
    同时使用多个模型预测同一个商品的价格，
    方便对比不同模型的预测效果。

    【应用场景】
    - 比较不同模型的预测差异
    - 选择最佳预测模型
    - 验证预测结果的稳定性

    【请求参数】
    - product_id: 商品ID
    - model_types: 模型类型列表（如 ["prophet", "lgbm", "transformer"]）
    - months: 预测月数

    【响应数据】
    返回每个模型的预测结果列表，包含：
    - using_trained: 是否使用已训练模型
    - 其他字段同单模型预测
    """
    # 验证商品存在
    if not get_product(db, data.product_id):
        raise HTTPException(status_code=404, detail="商品不存在")

    results = []

    # 遍历每个模型类型进行预测
    for model_type in data.model_types:
        try:
            # ============================================================
            # 全局 Transformer 模型
            # ============================================================
            if model_type == "transformer":
                from app.predictors.transformer_predictor import GlobalTransformerPredictor
                import os
                from app.config import GLOBAL_TRANSFORMER_DIR

                if not os.path.exists(GLOBAL_TRANSFORMER_DIR):
                    results.append({
                        "model_type": model_type,
                        "error": "全局 Transformer 模型不存在，请先执行全局训练"
                    })
                    continue

                global_predictor = GlobalTransformerPredictor(db)
                result = global_predictor.predict_single(db, data.product_id)
                result["model_type"] = "transformer_global"
                metadata = global_predictor._load_metadata()
                result["model_version"] = metadata.get("model_version", "")
                result["using_trained"] = True  # 标记使用已训练模型
                results.append(result)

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
                continue

            # ============================================================
            # 全局 LightGBM 模型
            # ============================================================
            if model_type == "lgbm":
                from app.predictors.lgbm_predictor import GlobalLightGBMPredictor
                import os
                from app.config import MODELS_DIR

                global_lgbm_dir = os.path.join(MODELS_DIR, "global", "lgbm")
                if not os.path.exists(global_lgbm_dir):
                    results.append({
                        "model_type": model_type,
                        "error": "全局 LightGBM 模型不存在，请先执行全局训练"
                    })
                    continue

                global_predictor = GlobalLightGBMPredictor(db)
                result = global_predictor.predict_single(db, data.product_id)
                result["model_type"] = "lgbm_global"
                metadata = global_predictor._load_metadata()
                result["model_version"] = metadata.get("model_version", "")
                result["using_trained"] = True
                results.append(result)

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
                continue

            # ============================================================
            # Prophet 单商品模型
            # ============================================================
            predictor = get_predictor(data.product_id, model_type, db)

            loaded = predictor.load_model(db)
            if loaded:
                # 使用已训练模型
                result = predictor.predict(db, months=data.months)
                result["model_type"] = model_type
                result["model_version"] = predictor._metrics.get("model_version", "")
                result["using_trained"] = True
            else:
                # 训练后预测
                result = predictor.train_and_predict(db, months=data.months)
                result["using_trained"] = False

            results.append(result)

            # 保存预测结果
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

        except Exception as e:
            # 单个模型预测失败不影响其他模型
            logger.warning(f"{model_type} 预测失败: {e}")
            results.append({"model_type": model_type, "error": str(e)})

    return ApiResponse(message=f"多模型预测完成: {len(results)} 个模型", data=results)


@router.get("/models/{product_id}/info", response_model=ApiResponse)
def model_info(product_id: int, model_type: str = "prophet", db: Session = Depends(get_db)):
    """获取模型信息接口

    【功能说明】
    获取指定商品的已训练 Prophet 模型信息，包括评估指标、训练时间等。

    【注意】
    仅支持 Prophet 模型。LightGBM 和 Transformer 为全局模型，
    请使用 /api/training/lgbm/global/status 和 /api/training/transformer/global/status 查询。

    Args:
        product_id: 商品ID
        model_type: 模型类型，默认 "prophet"

    Returns:
        模型信息字典
    """
    if model_type in ("lgbm", "transformer"):
        raise HTTPException(
            status_code=400,
            detail=f"{model_type} 为全局模型，请使用 /api/training/{model_type}/global/status 查询状态"
        )

    predictor = get_predictor(product_id, model_type, db)
    loaded = predictor.load_model(db)
    if not loaded:
        raise HTTPException(status_code=404, detail="模型不存在，请先训练")
    return ApiResponse(data=predictor.get_model_info())


@router.post("/models/{product_id}/save", response_model=ApiResponse)
def save_model(product_id: int, model_type: str = "prophet", db: Session = Depends(get_db)):
    """保存模型接口

    【功能说明】
    将内存中的 Prophet 模型保存到磁盘。

    【注意】
    仅支持 Prophet 模型。

    Args:
        product_id: 商品ID
        model_type: 模型类型（prophet）
    """
    if model_type in ("lgbm", "transformer"):
        raise HTTPException(
            status_code=400,
            detail=f"{model_type} 为全局模型，全局模型在训练时自动保存"
        )

    predictor = get_predictor(product_id, model_type, db)
    if not predictor.is_trained:
        raise HTTPException(status_code=400, detail="模型未训练，无法保存")
    predictor._save_model(db)
    return ApiResponse(message=f"{model_type} 模型保存成功")


@router.post("/models/{product_id}/load", response_model=ApiResponse)
def load_model(product_id: int, model_type: str = "prophet", db: Session = Depends(get_db)):
    """加载模型接口

    【功能说明】
    从磁盘加载已保存的 Prophet 模型到内存。

    【注意】
    仅支持 Prophet 模型。

    Args:
        product_id: 商品ID
        model_type: 模型类型（prophet）
    """
    if model_type in ("lgbm", "transformer"):
        raise HTTPException(
            status_code=400,
            detail=f"{model_type} 为全局模型，全局模型在预测时自动加载"
        )

    predictor = get_predictor(product_id, model_type, db)
    loaded = predictor.load_model(db)
    if not loaded:
        raise HTTPException(status_code=404, detail="模型文件不存在")
    return ApiResponse(message=f"{model_type} 模型加载成功", data=predictor.get_model_info())


@router.get("/models/{product_id}/importance", response_model=ApiResponse)
def feature_importance(product_id: int, db: Session = Depends(get_db)):
    """获取特征重要性接口（全局 LightGBM 模型）

    【功能说明】
    获取全局 LightGBM 模型的特征重要性排序。
    特征重要性可以帮助理解哪些因素对价格预测影响最大。

    【应用场景】
    - 分析价格影响因素
    - 特征工程优化
    - 模型可解释性分析

    Args:
        product_id: 商品ID（保留参数，实际使用全局模型）

    Returns:
        特征重要性列表，按重要性降序排列
    """
    import os
    from app.config import MODELS_DIR
    from app.predictors.lgbm_predictor import GlobalLightGBMPredictor

    global_lgbm_dir = os.path.join(MODELS_DIR, "global", "lgbm")
    if not os.path.exists(global_lgbm_dir):
        raise HTTPException(status_code=404, detail="全局 LightGBM 模型不存在，请先执行全局训练")

    predictor = GlobalLightGBMPredictor(db)
    predictor._load_global_model()

    if not hasattr(predictor.model, "feature_importance"):
        raise HTTPException(status_code=400, detail="该模型不支持特征重要性")

    # 获取特征重要性值（使用 gain 类型）
    imp = predictor.model.feature_importance(importance_type="gain")
    names = predictor._feature_names

    # 构建结果列表并排序
    items = sorted(
        [{"feature": n, "importance": round(float(v), 4)} for n, v in zip(names, imp) if v > 0],
        key=lambda x: x["importance"],
        reverse=True,
    )
    return ApiResponse(data=items)


@router.get("/predictions", response_model=ApiResponse)
def prediction_history(db: Session = Depends(get_db)):
    """获取预测历史记录接口

    【功能说明】
    获取所有商品的预测历史记录，用于历史查询和分析。

    Returns:
        预测记录列表
    """
    from app.crud.prediction import get_predictions
    preds = get_predictions(db)

    items = []
    for p in preds:
        items.append(PredictionOut(
            id=p.id,
            product_id=p.product_id,
            predict_date=p.predict_date,
            predicted_price=p.predicted_price,
            model_type=p.model_type,
            confidence_lower=p.confidence_lower,
            confidence_upper=p.confidence_upper,
            feature_importance=p.feature_importance,
            model_version=p.model_version,
            created_at=p.created_at,
            product_name=p.product.name if p.product else None,
        ).model_dump())

    return ApiResponse(data=items)


# ============================================================
# 全局模型批量预测接口
# ============================================================


@router.post("/predict/transformer/batch", response_model=ApiResponse)
def batch_predict_transformer(
    product_ids: list[int],
    db: Session = Depends(get_db),
):
    """全局 Transformer 批量预测接口

    【功能说明】
    使用全局 Transformer 模型一次性预测多个商品的价格。

    Args:
        product_ids: 商品ID列表（从请求体获取）

    Returns:
        批量预测结果列表
    """
    from app.predictors.transformer_predictor import GlobalTransformerPredictor

    try:
        predictor = GlobalTransformerPredictor(db)
        results = predictor.predict_batch(db, product_ids)

        # 保存预测结果到数据库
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

        success_count = len([r for r in results if 'error' not in r])
        return ApiResponse(
            message=f"批量预测完成: {success_count} 成功",
            data=results
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail="全局模型不存在，请先执行全量训练")
    except Exception as e:
        logger.exception("批量预测失败")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/predict/lgbm/batch", response_model=ApiResponse)
def batch_predict_lgbm(
    product_ids: list[int],
    db: Session = Depends(get_db),
):
    """全局 LightGBM 批量预测接口

    【功能说明】
    使用全局 LightGBM 模型一次性预测多个商品的价格。

    Args:
        product_ids: 商品ID列表（从请求体获取）

    Returns:
        批量预测结果列表
    """
    from app.predictors.lgbm_predictor import GlobalLightGBMPredictor

    try:
        predictor = GlobalLightGBMPredictor(db)
        results = predictor.predict_batch(db, product_ids)

        # 保存预测结果到数据库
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

        success_count = len([r for r in results if 'error' not in r])
        return ApiResponse(
            message=f"批量预测完成: {success_count} 成功",
            data=results
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail="全局模型不存在，请先执行全量训练")
    except Exception as e:
        logger.exception("批量预测失败")
        raise HTTPException(status_code=500, detail=str(e))