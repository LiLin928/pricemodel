"""backend/app/routers/training.py — 模型训练接口"""

import logging
import os
import json
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from sqlalchemy.orm import Session

from app.database import get_db
from app.crud.product import get_product, get_products
from app.predictors import get_predictor
from app.config import MODELS_DIR
from app.schemas import ApiResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/training", tags=["模型训练"])

# 预训练状态追踪
_pretrain_status = {"running": False, "path": None, "error": None}


@router.get("/models", response_model=ApiResponse)
def list_trained_models(db: Session = Depends(get_db)):
    """列出所有已训练的模型"""
    models = []
    if not os.path.exists(MODELS_DIR):
        return ApiResponse(data=models)

    for product_id_str in os.listdir(MODELS_DIR):
        product_path = os.path.join(MODELS_DIR, product_id_str)
        if not os.path.isdir(product_path):
            continue
        try:
            product_id = int(product_id_str)
            product = get_product(db, product_id)
            product_name = product.name if product else f"商品{product_id}"
        except (ValueError, Exception):
            product_name = f"商品{product_id_str}"
            product_id = product_id_str

        for model_type in os.listdir(product_path):
            model_dir = os.path.join(product_path, model_type)
            meta_path = os.path.join(model_dir, "metadata.json")
            if os.path.exists(meta_path):
                with open(meta_path, "r", encoding="utf-8") as f:
                    metadata = json.load(f)
                models.append({
                    "product_id": product_id,
                    "product_name": product_name,
                    "model_type": model_type,
                    "model_version": metadata.get("model_version", ""),
                    "metrics": metadata.get("metrics", {}),
                    "is_trained": metadata.get("is_trained", False),
                })

    return ApiResponse(data=models)


@router.get("/models/{product_id}", response_model=ApiResponse)
def list_product_models(product_id: int, db: Session = Depends(get_db)):
    """列出指定商品的已训练模型"""
    if not get_product(db, product_id):
        raise HTTPException(status_code=404, detail="商品不存在")

    models = []
    product_path = os.path.join(MODELS_DIR, str(product_id))
    if not os.path.exists(product_path):
        return ApiResponse(data=models)

    for model_type in ["prophet", "lgbm", "transformer"]:
        model_dir = os.path.join(product_path, model_type)
        meta_path = os.path.join(model_dir, "metadata.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            models.append({
                "model_type": model_type,
                "model_version": metadata.get("model_version", ""),
                "metrics": metadata.get("metrics", {}),
                "is_trained": True,
            })
        else:
            models.append({
                "model_type": model_type,
                "is_trained": False,
            })

    return ApiResponse(data=models)


@router.get("/status", response_model=ApiResponse)
def get_training_status(db: Session = Depends(get_db)):
    """获取训练统计状态"""
    products, total = get_products(db, limit=1000)

    trained_counts = {"prophet": 0, "lgbm": 0, "transformer": 0}
    untrained_products = []

    for p in products:
        product_path = os.path.join(MODELS_DIR, str(p.id))
        trained = {"prophet": False, "lgbm": False, "transformer": False}

        for model_type in ["prophet", "lgbm", "transformer"]:
            meta_path = os.path.join(product_path, model_type, "metadata.json")
            if os.path.exists(meta_path):
                trained[model_type] = True
                trained_counts[model_type] += 1

        if not all(trained.values()):
            untrained_products.append({
                "id": p.id,
                "name": p.name,
                "sku": p.sku,
            })

    return ApiResponse(data={
        "total_products": total,
        "trained_counts": trained_counts,
        "untrained_count": len(untrained_products),
        "untrained_products": untrained_products[:20],  # 只返回前20个
    })


@router.post("/batch/{model_type}", response_model=ApiResponse)
def batch_train_model(
    model_type: str,
    limit: int = 50,
    db: Session = Depends(get_db)
):
    """批量训练指定类型的模型（所有商品）"""
    if model_type not in ["prophet", "lgbm", "transformer"]:
        raise HTTPException(status_code=400, detail="模型类型必须是 prophet/lgbm/transformer")

    products, total = get_products(db, limit=limit)
    results = {"success": 0, "failed": 0, "errors": []}

    for p in products:
        try:
            predictor = get_predictor(p.id, model_type, db)
            df = predictor._prepare_data(db)
            predictor.train(db, df)
            predictor.is_trained = True
            predictor._save_model(db)
            results["success"] += 1
            logger.info(f"[{model_type}] 商品 {p.id} 训练成功")
        except ValueError as e:
            results["failed"] += 1
            results["errors"].append({"product_id": p.id, "name": p.name, "reason": str(e)})
        except Exception as e:
            results["failed"] += 1
            results["errors"].append({"product_id": p.id, "name": p.name, "reason": str(e)})
            logger.warning(f"[{model_type}] 商品 {p.id} 训练失败: {e}")

    return ApiResponse(
        message=f"批量训练完成: {results['success']} 成功, {results['failed']} 失败",
        data=results
    )


@router.post("/prophet/{product_id}", response_model=ApiResponse)
def train_prophet(product_id: int, db: Session = Depends(get_db)):
    """训练 Prophet 时间序列模型"""
    if not get_product(db, product_id):
        raise HTTPException(status_code=404, detail="商品不存在")

    try:
        predictor = get_predictor(product_id, "prophet", db)
        df = predictor._prepare_data(db)
        predictor.train(db, df)
        predictor.is_trained = True
        predictor._save_model(db)

        return ApiResponse(
            message="Prophet 模型训练完成",
            data={
                "model_type": "prophet",
                "metrics": predictor._metrics,
                "train_samples": len(df),
            }
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ImportError as e:
        raise HTTPException(status_code=501, detail=str(e))
    except Exception as e:
        logger.exception(f"Prophet 训练失败 product_id={product_id}")
        raise HTTPException(status_code=500, detail=f"训练失败: {str(e)}")


@router.post("/lgbm/{product_id}", response_model=ApiResponse)
def train_lgbm(product_id: int, db: Session = Depends(get_db)):
    """训练 LightGBM 多因子模型"""
    if not get_product(db, product_id):
        raise HTTPException(status_code=404, detail="商品不存在")

    try:
        predictor = get_predictor(product_id, "lgbm", db)
        df = predictor._prepare_data(db)
        predictor.train(db, df)
        predictor.is_trained = True
        predictor._save_model(db)

        return ApiResponse(
            message="LightGBM 模型训练完成",
            data={
                "model_type": "lgbm",
                "metrics": predictor._metrics,
                "train_samples": len(df),
                "feature_importance": predictor.get_feature_importance() if hasattr(predictor, 'get_feature_importance') else None,
            }
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ImportError as e:
        raise HTTPException(status_code=501, detail=str(e))
    except Exception as e:
        logger.exception(f"LightGBM 训练失败 product_id={product_id}")
        raise HTTPException(status_code=500, detail=f"训练失败: {str(e)}")


@router.post("/transformer/pretrain", response_model=ApiResponse)
def pretrain_transformer(background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    """预训练 Transformer 模型（后台异步执行）"""
    global _pretrain_status

    if _pretrain_status["running"]:
        return ApiResponse(message="预训练正在进行中，请稍后查询状态", data={"running": True})

    def run_pretrain():
        global _pretrain_status
        try:
            from app.predictors.transformer_predictor import TransformerPredictor
            # 创建新的数据库会话
            from app.database import SessionLocal
            new_db = SessionLocal()
            path = TransformerPredictor.pretrain(new_db)
            new_db.close()
            _pretrain_status = {"running": False, "path": path, "error": None}
            logger.info(f"Transformer 预训练完成: {path}")
        except Exception as e:
            _pretrain_status = {"running": False, "path": None, "error": str(e)}
            logger.exception("预训练失败")

    _pretrain_status = {"running": True, "path": None, "error": None}
    background_tasks.add_task(run_pretrain)
    return ApiResponse(message="预训练已启动，请稍后查询状态", data={"running": True})


@router.get("/transformer/pretrain/status", response_model=ApiResponse)
def get_pretrain_status():
    """获取预训练状态"""
    return ApiResponse(data=_pretrain_status)


@router.post("/transformer/{product_id}", response_model=ApiResponse)
def train_transformer(product_id: int, use_pretrained: bool = True, db: Session = Depends(get_db)):
    """训练 Transformer 深度学习模型"""
    if not get_product(db, product_id):
        raise HTTPException(status_code=404, detail="商品不存在")

    try:
        predictor = get_predictor(product_id, "transformer", db)

        # 如果有预训练模型则加载
        if use_pretrained:
            try:
                predictor.load_pretrained()
            except Exception as e:
                logger.warning(f"加载预训练模型失败，将从头训练: {e}")

        df = predictor._prepare_data(db)
        predictor.train(db, df)
        predictor.is_trained = True
        predictor._save_model(db)

        return ApiResponse(
            message="Transformer 模型训练完成",
            data={
                "model_type": "transformer",
                "metrics": predictor._metrics,
                "train_samples": len(df),
            }
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ImportError as e:
        raise HTTPException(status_code=501, detail=str(e))
    except Exception as e:
        logger.exception(f"Transformer 训练失败 product_id={product_id}")
        raise HTTPException(status_code=500, detail=f"训练失败: {str(e)}")


@router.delete("/models/{product_id}/{model_type}", response_model=ApiResponse)
def delete_model(product_id: int, model_type: str, db: Session = Depends(get_db)):
    """删除指定的训练模型"""
    import shutil
    model_dir = os.path.join(MODELS_DIR, str(product_id), model_type)
    if not os.path.exists(model_dir):
        raise HTTPException(status_code=404, detail="模型不存在")

    shutil.rmtree(model_dir)
    return ApiResponse(message=f"{model_type} 模型已删除")


# ── Global Transformer API ──


@router.post("/transformer/global", response_model=ApiResponse)
def train_global_transformer(db: Session = Depends(get_db)):
    """全量训练全局 Transformer 模型（覆盖所有商品）"""
    logger.info("[全局训练] ========== 开始全局 Transformer 训练 ========== ")
    try:
        from app.predictors.transformer_predictor import GlobalTransformerPredictor

        predictor = GlobalTransformerPredictor(db)
        start_time = datetime.now()
        logger.info("[全局训练] 正在收集所有商品的训练数据...")
        result = predictor.train_global(db)
        training_time = (datetime.now() - start_time).total_seconds()

        logger.info(f"[全局训练] ========== 全局 Transformer 训练完成 ========== ")
        logger.info(f"[全局训练] 商品数: {result['num_products']}, 样本数: {result['total_samples']}, 耗时: {training_time:.2f}s")
        logger.info(f"[全局训练] MAE: {result['metrics']['overall']['mae']}, MAPE: {result['metrics']['overall']['mape']}%")

        return ApiResponse(
            message="全局 Transformer 模型训练完成",
            data={
                "model_type": "transformer_global",
                "num_products": result["num_products"],
                "total_samples": result["total_samples"],
                "metrics": result["metrics"],
                "training_time_seconds": round(training_time, 2),
            }
        )
    except ValueError as e:
        logger.error(f"[全局训练] 参数错误: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except ImportError as e:
        logger.error(f"[全局训练] 缺少依赖: {e}")
        raise HTTPException(status_code=501, detail=str(e))
    except Exception as e:
        logger.exception("[全局训练] ========== 全局 Transformer 训练失败 ========== ")
        raise HTTPException(status_code=500, detail=f"训练失败: {str(e)}")


@router.post("/transformer/incremental", response_model=ApiResponse)
def incremental_update_transformer(
    freeze_embedding: bool = True,
    epochs: int = 10,
    db: Session = Depends(get_db),
):
    """增量更新全局 Transformer 模型"""
    logger.info("[增量更新] ========== 开始增量更新 Transformer ========== ")
    logger.info(f"[增量更新] 配置: freeze_embedding={freeze_embedding}, epochs={epochs}")
    try:
        from app.predictors.transformer_predictor import GlobalTransformerPredictor

        predictor = GlobalTransformerPredictor(db)
        result = predictor.incremental_update(
            db, freeze_embedding=freeze_embedding, epochs=epochs
        )

        logger.info(f"[增量更新] ========== 增量更新完成 ========== ")
        logger.info(f"[增量更新] 影响商品: {result.get('affected_products', [])}, 新商品: {result.get('new_products', [])}")

        return ApiResponse(
            message="增量更新完成",
            data=result
        )
    except FileNotFoundError as e:
        logger.error("[增量更新] 全局模型不存在")
        raise HTTPException(status_code=404, detail="全局模型不存在，请先执行全量训练")
    except ValueError as e:
        logger.error(f"[增量更新] 参数错误: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except ImportError as e:
        logger.error(f"[增量更新] 缺少依赖: {e}")
        raise HTTPException(status_code=501, detail=str(e))
    except Exception as e:
        logger.exception("[增量更新] ========== 增量更新失败 ========== ")
        raise HTTPException(status_code=500, detail=f"更新失败: {str(e)}")


@router.get("/transformer/global/status", response_model=ApiResponse)
def get_global_transformer_status():
    """获取全局 Transformer 模型状态"""
    try:
        from app.predictors.transformer_predictor import GlobalTransformerPredictor

        predictor = GlobalTransformerPredictor()
        status = predictor.get_global_status()

        return ApiResponse(data=status)
    except Exception as e:
        logger.exception("获取全局模型状态失败")
        raise HTTPException(status_code=500, detail=str(e))


# ── Global LightGBM API ──


@router.post("/lgbm/global", response_model=ApiResponse)
def train_global_lgbm(db: Session = Depends(get_db)):
    """全量训练全局 LightGBM 模型（覆盖所有商品）"""
    logger.info("[全局训练] ========== 开始全局 LightGBM 训练 ========== ")
    try:
        from app.predictors.lgbm_predictor import GlobalLightGBMPredictor

        predictor = GlobalLightGBMPredictor(db)
        start_time = datetime.now()
        logger.info("[全局训练] 正在收集所有商品的训练数据...")
        result = predictor.train_global(db)
        training_time = (datetime.now() - start_time).total_seconds()

        logger.info(f"[全局训练] ========== 全局 LightGBM 训练完成 ========== ")
        logger.info(f"[全局训练] 商品数: {result['num_products']}, 样本数: {result['total_samples']}, 耗时: {training_time:.2f}s")
        logger.info(f"[全局训练] MAE: {result['metrics']['overall']['mae']}, MAPE: {result['metrics']['overall']['mape']}%")

        return ApiResponse(
            message="全局 LightGBM 模型训练完成",
            data={
                "model_type": "lgbm_global",
                "num_products": result["num_products"],
                "total_samples": result["total_samples"],
                "metrics": result["metrics"],
                "training_time_seconds": round(training_time, 2),
            }
        )
    except ValueError as e:
        logger.error(f"[全局训练] 参数错误: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except ImportError as e:
        logger.error(f"[全局训练] 缺少依赖: {e}")
        raise HTTPException(status_code=501, detail=str(e))
    except Exception as e:
        logger.exception("[全局训练] ========== 全局 LightGBM 训练失败 ========== ")
        raise HTTPException(status_code=500, detail=f"训练失败: {str(e)}")


@router.post("/lgbm/incremental", response_model=ApiResponse)
def incremental_update_lgbm(
    epochs: int = 5,
    db: Session = Depends(get_db),
):
    """增量更新全局 LightGBM 模型"""
    logger.info("[增量更新] ========== 开始增量更新 LightGBM ========== ")
    logger.info(f"[增量更新] 配置: epochs={epochs}")
    try:
        from app.predictors.lgbm_predictor import GlobalLightGBMPredictor

        predictor = GlobalLightGBMPredictor(db)
        result = predictor.incremental_update(db, epochs=epochs)

        logger.info(f"[增量更新] ========== 增量更新完成 ========== ")
        logger.info(f"[增量更新] 新商品: {result.get('new_products', [])}, 总样本: {result.get('total_samples', 0)}")

        return ApiResponse(
            message="增量更新完成",
            data=result
        )
    except FileNotFoundError as e:
        logger.error("[增量更新] 全局模型不存在")
        raise HTTPException(status_code=404, detail="全局模型不存在，请先执行全量训练")
    except ValueError as e:
        logger.error(f"[增量更新] 参数错误: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except ImportError as e:
        logger.error(f"[增量更新] 缺少依赖: {e}")
        raise HTTPException(status_code=501, detail=str(e))
    except Exception as e:
        logger.exception("[增量更新] ========== 增量更新失败 ========== ")
        raise HTTPException(status_code=500, detail=f"更新失败: {str(e)}")


@router.get("/lgbm/global/status", response_model=ApiResponse)
def get_global_lgbm_status():
    """获取全局 LightGBM 模型状态"""
    try:
        from app.predictors.lgbm_predictor import GlobalLightGBMPredictor

        predictor = GlobalLightGBMPredictor()
        status = predictor.get_global_status()

        return ApiResponse(data=status)
    except Exception as e:
        logger.exception("获取全局模型状态失败")
        raise HTTPException(status_code=500, detail=str(e))