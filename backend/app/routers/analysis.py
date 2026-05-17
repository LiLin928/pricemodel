"""backend/app/routers/analysis.py — /api/analysis + /api/export"""

import csv
import io

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.database import get_db
from app.crud.price_record import get_price_history_by_product, get_price_records
from app.crud.prediction import get_product_predictions, get_predictions
from app.crud.product import get_product
from app.schemas import ApiResponse

router = APIRouter(prefix="/api", tags=["分析与导出"])


@router.get("/analysis/comparison", response_model=ApiResponse)
def model_comparison(product_id: int, db: Session = Depends(get_db)):
    """Compare predictions across models for a product."""
    if not get_product(db, product_id):
        raise HTTPException(status_code=404, detail="商品不存在")
    preds = get_product_predictions(db, product_id)
    by_model = {}
    for p in preds:
        model = p.model_type
        if model not in by_model:
            by_model[model] = []
        by_model[model].append({
            "predict_date": p.predict_date.isoformat(),
            "predicted_price": p.predicted_price,
            "confidence_lower": p.confidence_lower,
            "confidence_upper": p.confidence_upper,
        })
    return ApiResponse(data=by_model)


@router.get("/analysis/trend", response_model=ApiResponse)
def price_trend(product_id: int, db: Session = Depends(get_db)):
    """Historical price trend data for charting."""
    if not get_product(db, product_id):
        raise HTTPException(status_code=404, detail="商品不存在")
    records = get_price_history_by_product(db, product_id)
    data = []
    for r in records:
        data.append({
            "date": r.record_date.isoformat(),
            "purchase_price": r.purchase_price,
            "market_price": r.market_price,
            "order_quantity": r.order_quantity,
        })
    return ApiResponse(data=data)


@router.get("/export/prices/csv")
def export_prices_csv(product_id: int = None, db: Session = Depends(get_db)):
    """Export price records as CSV."""
    records = get_price_records(db, product_id=product_id, limit=10000)

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["日期", "商品", "进价", "市场价", "订单数量", "运费", "账期"])
    for r in records:
        writer.writerow([
            r.record_date, r.product.name if r.product else "",
            r.purchase_price, r.market_price or "",
            r.order_quantity or "", r.shipping_cost or "", r.payment_days or "",
        ])
    output.seek(0)

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=prices.csv"},
    )


@router.get("/export/predictions/csv")
def export_predictions_csv(product_id: int = None, db: Session = Depends(get_db)):
    """Export predictions as CSV."""
    preds = get_predictions(db, product_id=product_id, limit=10000)

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["日期", "商品", "模型", "预测价格", "置信下限", "置信上限"])
    for p in preds:
        writer.writerow([
            p.predict_date, p.product.name if p.product else "",
            p.model_type, p.predicted_price,
            p.confidence_lower or "", p.confidence_upper or "",
        ])
    output.seek(0)

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=predictions.csv"},
    )


# ── Global Transformer Analysis ──


@router.get("/analysis/transformer/global", response_model=ApiResponse)
def global_transformer_analysis(db: Session = Depends(get_db)):
    """Get global Transformer model per-product error analysis."""
    import os
    from app.config import GLOBAL_TRANSFORMER_DIR
    from app.models.product import Product

    if not os.path.exists(GLOBAL_TRANSFORMER_DIR):
        return ApiResponse(data={"exists": False, "message": "全局模型不存在"})

    from app.predictors.transformer_predictor import GlobalTransformerPredictor

    predictor = GlobalTransformerPredictor()
    predictor._load_global_model()

    metadata = predictor._load_metadata()
    per_product_metrics = metadata.get("metrics", {}).get("per_product", {})

    # Build ranking list
    products = db.query(Product).filter(Product.status == "active").all()
    product_map = {p.id: p.name for p in products}

    ranking = []
    for product_id_str, metrics in per_product_metrics.items():
        product_id = int(product_id_str)
        ranking.append({
            "product_id": product_id,
            "product_name": product_map.get(product_id, f"商品{product_id}"),
            "mae": metrics.get("mae", 0),
            "rmse": metrics.get("rmse", 0),
            "samples": metrics.get("samples", 0),
        })

    # Sort by MAE (best to worst)
    ranking.sort(key=lambda x: x["mae"])

    # Top 10 best and worst
    best_10 = ranking[:10]
    worst_10 = ranking[-10:] if len(ranking) >= 10 else ranking

    return ApiResponse(data={
        "exists": True,
        "num_products": len(ranking),
        "overall_metrics": metadata.get("metrics", {}).get("overall", {}),
        "best_10": best_10,
        "worst_10": worst_10,
        "ranking": ranking,
    })


# ── Global LightGBM Analysis ──


@router.get("/analysis/lgbm/global", response_model=ApiResponse)
def global_lgbm_analysis(db: Session = Depends(get_db)):
    """Get global LightGBM model per-product error analysis."""
    import os
    from app.config import MODELS_DIR
    from app.models.product import Product

    global_lgbm_dir = os.path.join(MODELS_DIR, "global", "lgbm")
    if not os.path.exists(global_lgbm_dir):
        return ApiResponse(data={"exists": False, "message": "全局模型不存在"})

    from app.predictors.lgbm_predictor import GlobalLightGBMPredictor

    predictor = GlobalLightGBMPredictor()
    predictor._load_global_model()

    metadata = predictor._load_metadata()
    per_product_metrics = metadata.get("metrics", {}).get("per_product", {})

    # Build ranking list
    products = db.query(Product).filter(Product.status == "active").all()
    product_map = {p.id: p.name for p in products}

    ranking = []
    for product_id_str, metrics in per_product_metrics.items():
        product_id = int(product_id_str)
        ranking.append({
            "product_id": product_id,
            "product_name": product_map.get(product_id, f"商品{product_id}"),
            "mae": metrics.get("mae", 0),
            "rmse": metrics.get("rmse", 0),
            "samples": metrics.get("samples", 0),
        })

    # Sort by MAE (best to worst)
    ranking.sort(key=lambda x: x["mae"])

    # Top 10 best and worst
    best_10 = ranking[:10]
    worst_10 = ranking[-10:] if len(ranking) >= 10 else ranking

    return ApiResponse(data={
        "exists": True,
        "num_products": len(ranking),
        "overall_metrics": metadata.get("metrics", {}).get("overall", {}),
        "best_10": best_10,
        "worst_10": worst_10,
        "ranking": ranking,
    })