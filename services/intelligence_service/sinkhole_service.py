"""Main Sinkhole Intelligence Service"""
import psycopg
import pandas as pd
import numpy as np
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from pathlib import Path

from .config import (
    CKPT_PATH, NORM_PATH, PATCH_PX, SCALE_M, 
    DATE_START, DATE_END, SINKHOLE_SQL, get_db_conn_url
)
from .gee_handler import (
    initialize_earth_engine, 
    fetch_geophysical_patch,
    fetch_sentinel2_rgb
)
from .model_handler import SinkholeModelHandler
from .visualization import (
    create_overlay_figure,
    create_feature_visualization,
    mask_to_polygon_coords
)


class SinkholeIntelligenceService:
    """
    Main service for sinkhole analysis and intelligence generation
    """
    
    def __init__(self):
        self.model_handler = SinkholeModelHandler(CKPT_PATH, NORM_PATH)
        self.db_url = get_db_conn_url()
        self._initialized = False
        self._init_error: Optional[str] = None
    
    def initialize(self) -> Tuple[bool, Optional[str]]:
        """Initialize all components"""
        if self._initialized:
            return True, None
        
        # 1. Initialize Earth Engine
        success, error = initialize_earth_engine()
        if not success:
            self._init_error = f"GEE init failed: {error}"
            return False, self._init_error
        
        # 2. Load model
        success, error = self.model_handler.load()
        if not success:
            self._init_error = f"Model load failed: {error}"
            return False, self._init_error
        
        # 3. Check database
        if not self.db_url:
            self._init_error = "Database URL not configured"
            return False, self._init_error
        
        self._initialized = True
        self._init_error = None
        return True, None
    
    def is_ready(self) -> bool:
        """Check if service is ready"""
        return self._initialized
    
    def get_status(self) -> Dict:
        """Get service status"""
        return {
            "initialized": self._initialized,
            "error": self._init_error,
            "model_loaded": self.model_handler.is_loaded(),
            "db_configured": self.db_url is not None
        }
    
    def fetch_sinkhole_candidates(self) -> pd.DataFrame:
        """Fetch sinkhole candidate locations from database"""
        try:
            with psycopg.connect(self.db_url) as conn:
                df = pd.read_sql(SINKHOLE_SQL, conn)
            return df
        except Exception as e:
            raise RuntimeError(f"Database query failed: {e}")
    
    

    def analyze_single_sinkhole(
        self,
        sinkhole_id: str,
        lat: float,
        lon: float,
        region: Optional[str] = None
    ) -> Dict:
        """Analyze a single sinkhole candidate"""
        if not self._initialized:
            raise RuntimeError("Service not initialized")
        
        try:
            # 1. Fetch geophysical data
            patch = fetch_geophysical_patch(
                lat, lon, 
                patch_size_px=PATCH_PX,
                date_start=DATE_START,
                date_end=DATE_END,
                scale_m=SCALE_M
            )
            
            # 2. Run model inference
            prob_map, confidence = self.model_handler.predict(patch, threshold=0.5)
            pred_mask = (prob_map > 0.5).astype(np.uint8)
            
            # 3. Determine status
            if confidence >= 0.7:
                status = "confirmed"
            elif confidence >= 0.4:
                status = "uncertain"
            else:
                status = "rejected"
            
            # 4. Fetch RGB for visualization
            rgb_image = fetch_sentinel2_rgb(lat, lon, PATCH_PX, SCALE_M)
            
            # 5. Convert RGB to base64 for return
            import base64
            from io import BytesIO
            from PIL import Image
            
            rgb_base64 = None
            if rgb_image is not None:
                img_pil = Image.fromarray((rgb_image * 255).astype(np.uint8))
                buf = BytesIO()
                img_pil.save(buf, format='PNG')
                rgb_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
            
            # 6. Generate visualizations
            overlay_viz = create_overlay_figure(
                rgb_image, pred_mask, confidence, lat, lon, sinkhole_id
            )
            
            features_viz = create_feature_visualization(
                patch, sinkhole_id, lat, lon
            )
            
            return {
                'sinkhole_id': str(sinkhole_id),
                'lat': float(lat),
                'lon': float(lon),
                'region': region or "Unknown",
                'confidence': float(confidence),
                'detection_status': status,
                'rgb_image': rgb_base64,  # ← ADD THIS
                'overlay_viz': overlay_viz,
                'features_viz': features_viz,
                'analyzed_at': datetime.utcnow().isoformat() + 'Z'
            }
            
        except Exception as e:
            return {
                'sinkhole_id': str(sinkhole_id),
                'lat': float(lat),
                'lon': float(lon),
                'region': region or "Unknown",
                'confidence': 0.0,
                'detection_status': 'error',
                'error': str(e),
                'analyzed_at': datetime.utcnow().isoformat() + 'Z'
            }
