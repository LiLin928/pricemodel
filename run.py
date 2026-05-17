"""run.py — PriceModel V2 一键启动脚本

Usage:
    python run.py
"""

import uvicorn
import sys
import os

# Ensure backend/ is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    uvicorn.run(
        "backend.app.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        log_level="info",
    )