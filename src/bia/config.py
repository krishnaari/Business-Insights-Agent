"""Central configuration. Everything is overridable with environment variables."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SQL_DIR = ROOT / "sql"
CONF_DIR = ROOT / "conf"
REPORTS_DIR = Path(os.getenv("BIA_REPORTS_DIR", ROOT / "reports"))

# Local dev and CI use SQLite. In production this is the cloud database
# (any PostgreSQL-compatible endpoint) reached through a DB-API driver.
DB_PATH = Path(os.getenv("BIA_DB_PATH", ROOT / "data" / "business_insights.db"))

FIRST_MONTH = 202501
LAST_MONTH = 202610          # latest complete month in the synthetic data
AS_OF_DATE = "2026-10-31"

# LLM settings (AWS Bedrock through LangChain).
BEDROCK_MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "")   # your Bedrock model or inference profile id
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
MAX_RESULT_ROWS = 500


def llm_backend() -> str:
    """'bedrock' when explicitly enabled, otherwise the deterministic offline planner."""
    return os.getenv("BIA_LLM_BACKEND", "offline")
