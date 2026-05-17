"""backend/app/main.py — FastAPI application entry"""

import logging
import os
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import CORS_ORIGINS, LOGS_DIR, LOG_FORMAT, LOG_LEVEL
from app.database import init_db, SessionLocal
from app.mock_data import init_mock_data

# ── Logging ──
os.makedirs(LOGS_DIR, exist_ok=True)
log_file = os.path.join(LOGS_DIR, "pricemodel.log")

logging.basicConfig(
    format=LOG_FORMAT,
    level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_file, encoding="utf-8"),
    ],
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("PriceModel V2 启动中...")
    init_db()
    db = SessionLocal()
    try:
        init_mock_data(db)
    finally:
        db.close()
    logger.info("PriceModel V2 启动完成")
    yield
    logger.info("PriceModel V2 关闭")


app = FastAPI(
    title="PriceModel V2",
    description="多维价格预测系统",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers
from app.routers.products import router as products_router
from app.routers.categories import router as categories_router
from app.routers.suppliers import router as suppliers_router
from app.routers.prices import router as prices_router
from app.routers.predict import router as predict_router
from app.routers.analysis import router as analysis_router
from app.routers.training import router as training_router

app.include_router(products_router)
app.include_router(categories_router)
app.include_router(suppliers_router)
app.include_router(prices_router)
app.include_router(predict_router)
app.include_router(analysis_router)
app.include_router(training_router)


@app.get("/api/health")
def health():
    return {"status": "ok", "version": "2.0.0"}