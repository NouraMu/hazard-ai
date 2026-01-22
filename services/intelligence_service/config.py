"""Configuration for Sinkhole Intelligence Service"""
import os
from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from typing import Optional

# Timezone
TZ = ZoneInfo("Asia/Riyadh")

# Paths - Updated to match your structure
DASHBOARD_DIR = Path(os.environ.get("KSA_SINKHOLE_DASHBOARD_DIR", "services/intelligence_service/models"))
CKPT_PATH = Path(os.environ.get("KSA_SINKHOLE_CKPT", str(DASHBOARD_DIR / "best_swinunet_balanced.pt")))
NORM_PATH = Path(os.environ.get("KSA_SINKHOLE_NORM", str(DASHBOARD_DIR / "norm_stats.json")))

# Model parameters
PATCH_PX = int(os.environ.get("KSA_SINKHOLE_PATCH_PX", "64"))
SCALE_M = int(os.environ.get("KSA_SINKHOLE_SCALE_M", "30"))
MODEL_IN = int(os.environ.get("KSA_SINKHOLE_MODEL_IN", "224"))

# Date range for satellite data
END_DATE = datetime.now(TZ).date()
START_DATE = END_DATE - timedelta(days=730)
DATE_START = START_DATE.strftime("%Y-%m-%d")
DATE_END = END_DATE.strftime("%Y-%m-%d")

# Google Earth Engine Project ID
GEE_PROJECT_ID = os.environ.get("GEE_PROJECT_ID", "")

# Database query
SINKHOLE_SQL = os.environ.get(
    "SINKHOLE_SQL",
    """
    SELECT
        point_id AS sinkhole_id,
        point_lat AS lat,
        point_lon AS lon,
        region,
        regional_severity
    FROM hazard_points_joined
    WHERE point_hazard_type = 'sinkhole'
    ORDER BY point_id;
    """.strip()
)


def get_db_conn_url() -> Optional[str]:
    """
    Get database connection URL from environment variables.
    Checks multiple possible variable names.
    
    Returns:
        Database connection URL or None if not found
    """
    # Check all possible environment variable names
    for key in ["DATABASE_URL", "DB_CONN_URL", "db_conn_url", "db_conn"]:
        value = os.environ.get(key)
        if value:
            return value
    
    # Try Colab secrets as fallback (if running in Colab)
    try:
        from google.colab import userdata  # type: ignore
        for key in ["db_conn", "DATABASE_URL"]:
            try:
                value = userdata.get(key)
                if value:
                    return value
            except Exception:
                continue
    except ImportError:
        pass  # Not in Colab
    
    return None
