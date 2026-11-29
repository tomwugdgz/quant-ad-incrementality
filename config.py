"""全局配置。密钥只从环境变量读取，不硬编码。"""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
DB_PATH = DATA_DIR / "ad_lab.sqlite3"

# AI 分析层：留空则使用内置规则引擎，不调用任何外部服务
AI_API_KEY = os.getenv("AI_API_KEY", "")
AI_BASE_URL = os.getenv("AI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
AI_MODEL = os.getenv("AI_MODEL", "gpt-4o-mini")
AI_TIMEOUT_SECONDS = float(os.getenv("AI_TIMEOUT_SECONDS", "20"))

DEFAULT_ALPHA = 0.05
DEFAULT_POWER = 0.80
DEFAULT_BUSINESS_THRESHOLD = 0.003  # 0.3 个百分点，低于此值即使显著也不扩大产能

# Laya 快思维决策引擎（System 1，非生成式）
# 本系统占 8000 端口，自托管 Laya 改用 8001：laya-serve --port 8001
LAYA_BASE_URL = os.getenv("LAYA_BASE_URL", "http://127.0.0.1:8001").rstrip("/")
LAYA_API_KEY = os.getenv("LAYA_API_KEY", "")          # 自托管可留空；托管必填
LAYA_MODEL = os.getenv("LAYA_MODEL", "")              # 留空由路由自动选择 checkpoint
LAYA_LANG = os.getenv("LAYA_LANG", "zh")
LAYA_TIMEOUT_SECONDS = float(os.getenv("LAYA_TIMEOUT_SECONDS", "2.0"))
LAYA_HEALTH_CACHE_SECONDS = float(os.getenv("LAYA_HEALTH_CACHE_SECONDS", "10"))
