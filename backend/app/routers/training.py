"""backend/app/routers/training.py — 模型训练 API 路由

【模块概述】
本模块定义了所有与模型训练相关的 API 接口。
前端通过调用这些接口来训练、查询和管理机器学习模型。

【主要功能】
1. 单商品模型训练（仅 Prophet）
2. 全局模型训练（LightGBM、Transformer）
3. 增量更新（在现有模型基础上更新）
4. 模型状态查询和管理

【训练模式说明】
- 单商品训练（Prophet）：每个商品训练一个独立模型
- 全局训练（LightGBM、Transformer）：一个模型服务所有商品
  - LightGBM 通过商品ID特征区分商品
  - Transformer 通过商品嵌入区分商品
- 增量更新：在全局模型基础上用新数据微调

【API 路由列表】
- GET  /models                    - 列出所有已训练模型
- GET  /models/{product_id}       - 列出指定商品的模型
- GET  /status                    - 获取训练统计状态
- POST /batch/{model_type}        - 批量训练所有商品（仅 Prophet）
- POST /prophet/{product_id}      - 训练单商品 Prophet 模型
- POST /lgbm/global               - 训练全局 LightGBM 模型
- POST /lgbm/incremental          - 增量更新全局 LightGBM
- POST /transformer/global        - 训练全局 Transformer 模型
- POST /transformer/incremental   - 增量更新全局 Transformer
"""

import logging
import os
import json
from datetime import datetime

# FastAPI 相关导入
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

# 项目内部模块
from app.database import get_db
from app.crud.product import get_product, get_products
from app.predictors import get_predictor
from app.config import MODELS_DIR
from app.schemas import ApiResponse

# 创建日志记录器
logger = logging.getLogger(__name__)

# 创建路由器，前缀为 /api/training
router = APIRouter(prefix="/api/training", tags=["模型训练"])


@router.get("/models", response_model=ApiResponse)
def list_trained_models(db: Session = Depends(get_db)):
    """列出所有已训练的模型

    【功能说明】
    扫描模型存储目录，返回所有已训练模型的列表。

    【返回信息】
    - 商品ID和名称
    - 模型类型
    - 模型版本
    - 评估指标
    - 训练状态
    """
    models = []

    # 检查模型目录是否存在
    if not os.path.exists(MODELS_DIR):
        return ApiResponse(data=models)

    # 遍历每个商品的模型目录
    for product_id_str in os.listdir(MODELS_DIR):
        product_path = os.path.join(MODELS_DIR, product_id_str)

        # 跳过非目录文件
        if not os.path.isdir(product_path):
            continue

        try:
            # 尝试解析商品ID并获取商品信息
            product_id = int(product_id_str)
            product = get_product(db, product_id)
            product_name = product.name if product else f"商品{product_id}"
        except (ValueError, Exception):
            product_name = f"商品{product_id_str}"
            product_id = product_id_str

        # 遍历该商品的每个模型类型
        for model_type in os.listdir(product_path):
            model_dir = os.path.join(product_path, model_type)
            meta_path = os.path.join(model_dir, "metadata.json")

            # 读取模型元数据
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
    """列出指定商品的已训练模型

    【功能说明】
    获取某个商品的所有模型训练状态。

    【返回信息】
    返回该商品三种模型（prophet、lgbm、transformer）的训练状态

    Args:
        product_id: 商品ID
    """
    # 验证商品存在
    if not get_product(db, product_id):
        raise HTTPException(status_code=404, detail="商品不存在")

    models = []
    product_path = os.path.join(MODELS_DIR, str(product_id))

    # 如果该商品没有模型目录，返回空列表
    if not os.path.exists(product_path):
        return ApiResponse(data=models)

    # 检查每种模型的训练状态
    for model_type in ["prophet", "lgbm", "transformer"]:
        model_dir = os.path.join(product_path, model_type)
        meta_path = os.path.join(model_dir, "metadata.json")

        if os.path.exists(meta_path):
            # 模型已训练，读取元数据
            with open(meta_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            models.append({
                "model_type": model_type,
                "model_version": metadata.get("model_version", ""),
                "metrics": metadata.get("metrics", {}),
                "is_trained": True,
            })
        else:
            # 模型未训练
            models.append({
                "model_type": model_type,
                "is_trained": False,
            })

    return ApiResponse(data=models)


@router.get("/status", response_model=ApiResponse)
def get_training_status(db: Session = Depends(get_db)):
    """获取训练统计状态

    【功能说明】
    返回模型训练的整体统计信息，包括：
    - 商品总数
    - 各类型模型的已训练数量
    - 未完成训练的商品列表

    【应用场景】
    用于训练页面的状态概览显示
    """
    # 获取所有商品
    products, total = get_products(db, limit=1000)

    # 统计各模型的训练数量
    trained_counts = {"prophet": 0, "lgbm": 0, "transformer": 0}
    untrained_products = []

    for p in products:
        product_path = os.path.join(MODELS_DIR, str(p.id))
        trained = {"prophet": False, "lgbm": False, "transformer": False}

        # 检查每种模型是否已训练
        for model_type in ["prophet", "lgbm", "transformer"]:
            meta_path = os.path.join(product_path, model_type, "metadata.json")
            if os.path.exists(meta_path):
                trained[model_type] = True
                trained_counts[model_type] += 1

        # 记录未完全训练的商品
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
        "untrained_products": untrained_products[:20],  # 限制返回数量
    })


@router.post("/batch/{model_type}", response_model=ApiResponse)
def batch_train_model(
    model_type: str,
    limit: int = 50,
    db: Session = Depends(get_db)
):
    """批量训练指定类型的模型

    【功能说明】
    为所有商品批量训练指定类型的模型。

    【应用场景】
    - 初始化时批量训练所有商品模型
    - 数据更新后重新训练所有模型

    【注意】
    仅支持 Prophet 模型。LightGBM 和 Transformer 请使用全局训练接口。

    Args:
        model_type: 模型类型（prophet）
        limit: 最大训练商品数量，默认50
    """
    # 验证模型类型（仅支持 prophet）
    if model_type not in ["prophet"]:
        raise HTTPException(
            status_code=400,
            detail="批量训练仅支持 prophet 模型。LightGBM 和 Transformer 请使用全局训练接口。"
        )

    products, total = get_products(db, limit=limit)
    results = {"success": 0, "failed": 0, "errors": []}

    # 遍历每个商品进行训练
    for p in products:
        try:
            # 获取预测器实例
            predictor = get_predictor(p.id, model_type, db)
            # 准备训练数据
            df = predictor._prepare_data(db)
            # 训练模型
            predictor.train(db, df)
            predictor.is_trained = True
            # 保存模型
            predictor._save_model(db)
            results["success"] += 1
            logger.info(f"[{model_type}] 商品 {p.id} 训练成功")
        except ValueError as e:
            # 数据不足等参数错误
            results["failed"] += 1
            results["errors"].append({"product_id": p.id, "name": p.name, "reason": str(e)})
        except Exception as e:
            # 其他错误
            results["failed"] += 1
            results["errors"].append({"product_id": p.id, "name": p.name, "reason": str(e)})
            logger.warning(f"[{model_type}] 商品 {p.id} 训练失败: {e}")

    return ApiResponse(
        message=f"批量训练完成: {results['success']} 成功, {results['failed']} 失败",
        data=results
    )


@router.post("/prophet/{product_id}", response_model=ApiResponse)
def train_prophet(product_id: int, db: Session = Depends(get_db)):
    """训练单商品 Prophet 时间序列模型

    【功能说明】
    Prophet 是 Facebook 开发的时间序列预测工具，适合处理：
    - 季节性变化（年度、月度、周度）
    - 趋势变化
    - 节假日效应

    【适用场景】
    - 数据有明显季节性规律的商品
    - 样本量较少的情况

    Args:
        product_id: 商品ID
    """
    # 验证商品存在
    if not get_product(db, product_id):
        raise HTTPException(status_code=404, detail="商品不存在")

    try:
        # 获取 Prophet 预测器
        predictor = get_predictor(product_id, "prophet", db)
        # 准备数据
        df = predictor._prepare_data(db)
        # 训练模型
        predictor.train(db, df)
        predictor.is_trained = True
        # 保存模型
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


# ============================================================
# 全局 LightGBM 训练接口
# ============================================================


@router.post("/lgbm/global", response_model=ApiResponse)
def train_global_lgbm(db: Session = Depends(get_db)):
    """全量训练全局 LightGBM 模型

    【功能说明】
    使用所有商品的数据训练一个统一的 LightGBM 模型。
    模型通过商品ID特征区分不同商品。

    【与单商品模型的区别】
    - 单商品模型：每个商品独立训练，互不影响
    - 全局模型：一个模型学习所有商品的规律，商品间知识共享

    【适用场景】
    - 商品数量多，逐一训练成本高
    - 商品间存在相似的价格模式
    - 新商品快速预测（全局模型已包含该商品的知识）
    """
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
    """增量更新全局 LightGBM 模型

    【功能说明】
    在现有全局模型基础上，用新数据进行增量训练。
    比全量训练更快，适合定期更新场景。

    【更新内容】
    - 新商品：扩展模型以支持新商品
    - 新数据：用最新数据调整模型参数

    Args:
        epochs: 增量训练轮次，默认5
    """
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
    """获取全局 LightGBM 模型状态

    【功能说明】
    返回全局模型的元数据信息，包括：
    - 模型是否存在
    - 训练过的商品数量
    - 评估指标
    - 上次训练时间
    """
    try:
        from app.predictors.lgbm_predictor import GlobalLightGBMPredictor

        predictor = GlobalLightGBMPredictor()
        status = predictor.get_global_status()

        return ApiResponse(data=status)
    except Exception as e:
        logger.exception("获取全局模型状态失败")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================
# 全局 Transformer 训练接口
# ============================================================


@router.post("/transformer/global", response_model=ApiResponse)
def train_global_transformer(db: Session = Depends(get_db)):
    """全量训练全局 Transformer 模型

    【功能说明】
    使用所有商品的数据训练一个统一的 Transformer 模型。
    模型通过商品嵌入（Product Embedding）区分不同商品。

    【与 LightGBM 全局模型的区别】
    - LightGBM：商品ID作为普通特征
    - Transformer：商品ID映射为可学习的嵌入向量

    【适用场景】
    - 数据量较大
    - 商品间存在可迁移的模式
    - 需要捕获复杂的时序依赖关系
    """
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
    """增量更新全局 Transformer 模型

    【功能说明】
    在现有全局模型基础上进行增量更新。

    【参数说明】
    - freeze_embedding: 是否冻结嵌入层
      - True: 保持已有商品的嵌入不变，只更新其他层
      - False: 允许嵌入层也更新
    - epochs: 增量训练轮次

    Args:
        freeze_embedding: 是否冻结嵌入层，默认 True
        epochs: 训练轮次，默认 10
    """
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


@router.delete("/models/{product_id}/{model_type}", response_model=ApiResponse)
def delete_model(product_id: int, model_type: str, db: Session = Depends(get_db)):
    """删除指定的训练模型

    【功能说明】
    删除指定商品的指定类型模型文件。

    【注意事项】
    - 删除后无法恢复，需要重新训练
    - 不影响数据库中的数据
    - 仅支持删除 prophet 模型（LightGBM 和 Transformer 为全局模型）

    Args:
        product_id: 商品ID
        model_type: 模型类型（prophet）
    """
    import shutil

    model_dir = os.path.join(MODELS_DIR, str(product_id), model_type)

    if not os.path.exists(model_dir):
        raise HTTPException(status_code=404, detail="模型不存在")

    # 删除整个模型目录
    shutil.rmtree(model_dir)

    return ApiResponse(message=f"{model_type} 模型已删除")