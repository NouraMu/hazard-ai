"""Google Earth Engine Handler"""
import os
import ee
import numpy as np
from typing import Optional, Tuple

# Get project ID from environment
GEE_PROJECT_ID = os.environ.get("GEE_PROJECT_ID", "")

def initialize_earth_engine() -> Tuple[bool, Optional[str]]:
    """
    Initialize Google Earth Engine with project ID
    
    Returns:
        (success: bool, error_message: Optional[str])
    """
    try:
        # Try to initialize without authentication first (if already authenticated)
        if GEE_PROJECT_ID:
            ee.Initialize(project=GEE_PROJECT_ID)
        else:
            ee.Initialize()
        return True, None
    except Exception as e:
        error_msg = str(e)
        
        # If initialization fails, try authentication
        try:
            print("Earth Engine not initialized. Attempting authentication...")
            ee.Authenticate()
            
            if GEE_PROJECT_ID:
                ee.Initialize(project=GEE_PROJECT_ID)
                print(f"✓ Earth Engine initialized with project: {GEE_PROJECT_ID}")
            else:
                ee.Initialize()
                print("✓ Earth Engine initialized (no project ID)")
            
            return True, None
            
        except Exception as auth_error:
            error_msg = f"Authentication failed: {str(auth_error)}"
            print(f"❌ {error_msg}")
            return False, error_msg


def _central_diff_kernels(scale_m: float):
    """Create central difference kernels for terrain analysis"""
    s = float(scale_m)
    k_dx = ee.Kernel.fixed(3, 3, [[0, 0, 0], [-1/(2*s), 0, 1/(2*s)], [0, 0, 0]])
    k_dy = ee.Kernel.fixed(3, 3, [[0, -1/(2*s), 0], [0, 0, 0], [0, 1/(2*s), 0]])
    k_dxx = ee.Kernel.fixed(3, 3, [[0, 0, 0], [1/(s*s), -2/(s*s), 1/(s*s)], [0, 0, 0]])
    k_dyy = ee.Kernel.fixed(3, 3, [[0, 1/(s*s), 0], [0, -2/(s*s), 0], [0, 1/(s*s), 0]])
    k_dxy = ee.Kernel.fixed(3, 3, [[1/(4*s*s), 0, -1/(4*s*s)], [0, 0, 0], [-1/(4*s*s), 0, 1/(4*s*s)]])
    return k_dx, k_dy, k_dxx, k_dyy, k_dxy


def build_gee_cube(region_geom, date_start: Optional[str] = None, date_end: Optional[str] = None, scale_m: int = 30):
    """Build multi-band Earth Engine image cube"""
    dem = ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM").mosaic().rename("elevation")
    proj = dem.projection()
    
    slope_deg = ee.Terrain.slope(dem).rename("slope_deg")
    slope_rad = slope_deg.multiply(np.pi / 180.0)
    
    merit = ee.Image("MERIT/Hydro/v1_0_1").select("upa")
    upa_m2 = merit.multiply(1e6)
    
    twi = upa_m2.add(1.0).divide(slope_rad.tan().add(1e-6)).log().rename("twi")
    
    k_dx, k_dy, k_dxx, k_dyy, k_dxy = _central_diff_kernels(scale_m)
    
    dzdx = dem.convolve(k_dx)
    dzdy = dem.convolve(k_dy)
    dxx = dem.convolve(k_dxx)
    dyy = dem.convolve(k_dyy)
    dxy = dem.convolve(k_dxy)
    
    p = dzdx.pow(2).add(dzdy.pow(2)).add(1e-12)
    
    horiz_curv = dxx.multiply(dzdy.pow(2)).subtract(dxy.multiply(dzdx).multiply(dzdy).multiply(2.0)).add(dyy.multiply(dzdx.pow(2)))
    horiz_curv = horiz_curv.divide(p.pow(1.5)).rename("horiz_curv")
    
    vert_curv = dxx.multiply(dzdx.pow(2)).add(dxy.multiply(dzdx).multiply(dzdy).multiply(2.0)).add(dyy.multiply(dzdy.pow(2)))
    vert_curv = vert_curv.multiply(-1.0).divide(p.multiply(p.add(1.0).pow(0.5))).rename("vert_curv")
    
    s1 = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(region_geom)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .select("VV")
    )
    if date_start and date_end:
        s1 = s1.filterDate(date_start, date_end)
    
    s1_vv = s1.median().rename("sar_vv")
    
    cube = ee.Image.cat([dem, twi, horiz_curv, vert_curv, s1_vv]).unmask(0)
    cube = cube.reproject(crs=proj, scale=scale_m)
    cube = cube.clip(region_geom)
    return cube


def fetch_geophysical_patch(
    lat: float,
    lon: float,
    patch_size_px: int = 64,
    date_start: Optional[str] = None,
    date_end: Optional[str] = None,
    scale_m: int = 30
) -> np.ndarray:
    """
    Fetch geophysical data patch from Google Earth Engine
    
    Returns:
        numpy array of shape (5, patch_size_px, patch_size_px)
        Bands: [elevation, twi, horiz_curv, vert_curv, sar_vv]
    """
    pt = ee.Geometry.Point([float(lon), float(lat)])
    half_size_m = (patch_size_px * scale_m) / 2.0
    roi = pt.buffer(half_size_m).bounds()
    
    cube = build_gee_cube(roi, date_start=date_start, date_end=date_end, scale_m=scale_m)
    rect = cube.sampleRectangle(region=roi, defaultValue=0).getInfo()
    
    if not rect or "properties" not in rect:
        return np.zeros((5, patch_size_px, patch_size_px), dtype=np.float32)
    
    bands = ["elevation", "twi", "horiz_curv", "vert_curv", "sar_vv"]
    arrays = []
    
    for b in bands:
        raw = rect["properties"].get(b, None)
        if raw is None:
            arrays.append(np.zeros((patch_size_px, patch_size_px), dtype=np.float32))
            continue
        
        arr = np.array(raw, dtype=np.float32)
        if arr.ndim != 2:
            arrays.append(np.zeros((patch_size_px, patch_size_px), dtype=np.float32))
            continue
        
        h, w = arr.shape
        if h >= patch_size_px and w >= patch_size_px:
            sh = max((h - patch_size_px) // 2, 0)
            sw = max((w - patch_size_px) // 2, 0)
            out = arr[sh:sh+patch_size_px, sw:sw+patch_size_px].astype(np.float32)
        else:
            out = np.zeros((patch_size_px, patch_size_px), dtype=np.float32)
            hh = min(h, patch_size_px)
            ww = min(w, patch_size_px)
            out[:hh, :ww] = arr[:hh, :ww].astype(np.float32)
        
        arrays.append(out)
    
    return np.stack(arrays, axis=0)


def fetch_sentinel2_rgb(
    lat: float,
    lon: float,
    patch_size_px: int = 64,
    scale_m: int = 30
) -> np.ndarray:
    """
    Fetch Sentinel-2 RGB image
    
    Returns:
        RGB image as numpy array (H, W, 3)
    """
    pt = ee.Geometry.Point([float(lon), float(lat)])
    half_size_m = (patch_size_px * scale_m) / 2.0
    roi = pt.buffer(half_size_m).bounds()
    
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(roi)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 10))
        .sort("system:time_start", False)
        .first()
    )
    
    if s2 is None:
        # Return gray image if no S2 available
        return np.full((patch_size_px, patch_size_px, 3), 128, dtype=np.uint8)
    
    img = s2.select(["B4", "B3", "B2"])
    data = img.sampleRectangle(region=roi, defaultValue=0).getInfo()
    
    if not data or "properties" not in data:
        return np.full((patch_size_px, patch_size_px, 3), 128, dtype=np.uint8)
    
    props = data.get("properties", {})
    if not all(k in props for k in ["B4", "B3", "B2"]):
        return np.full((patch_size_px, patch_size_px, 3), 128, dtype=np.uint8)
    
    r = np.array(props["B4"], dtype=np.float32)
    g = np.array(props["B3"], dtype=np.float32)
    b = np.array(props["B2"], dtype=np.float32)
    
    rgb = np.stack([r, g, b], axis=-1)
    rgb = np.clip(rgb / 3000.0 * 255.0, 0.0, 255.0).astype(np.uint8)
    
    # Ensure correct size
    h, w = rgb.shape[:2]
    if h != patch_size_px or w != patch_size_px:
        from PIL import Image
        img_pil = Image.fromarray(rgb)
        img_pil = img_pil.resize((patch_size_px, patch_size_px))
        rgb = np.array(img_pil)
    
    return rgb
