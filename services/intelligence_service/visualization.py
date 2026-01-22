"""Visualization helpers for sinkhole intelligence"""
import io
import base64
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from typing import Optional, Tuple

# Custom colormaps
SINKHOLE_CMAP = ListedColormap(['#2d3436', '#e74c3c'])  # Dark gray, Red


def create_overlay_figure(
    rgb_image: Optional[np.ndarray],
    prediction_mask: np.ndarray,
    confidence: float,
    lat: float,
    lon: float,
    sinkhole_id: str
) -> str:
    """
    Create overlay visualization figure
    
    Returns:
        Base64-encoded PNG image
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Panel 1: RGB Satellite
    if rgb_image is not None:
        axes[0].imshow(rgb_image)
        axes[0].set_title("Sentinel-2 RGB", fontsize=12, fontweight='bold')
    else:
        axes[0].text(0.5, 0.5, "No RGB Available", 
                    ha='center', va='center', fontsize=14)
        axes[0].set_title("Sentinel-2 RGB (N/A)", fontsize=12)
    axes[0].axis('off')
    
    # Panel 2: Prediction Mask
    axes[1].imshow(prediction_mask, cmap=SINKHOLE_CMAP, vmin=0, vmax=1)
    axes[1].set_title(f"Prediction (Conf: {confidence:.2f})", 
                     fontsize=12, fontweight='bold')
    axes[1].axis('off')
    
    # Panel 3: Overlay
    if rgb_image is not None:
        axes[2].imshow(rgb_image)
        # Overlay prediction with transparency
        mask_overlay = np.ma.masked_where(prediction_mask == 0, prediction_mask)
        axes[2].imshow(mask_overlay, cmap=SINKHOLE_CMAP, alpha=0.5, vmin=0, vmax=1)
        axes[2].set_title("Overlay", fontsize=12, fontweight='bold')
    else:
        axes[2].imshow(prediction_mask, cmap=SINKHOLE_CMAP, vmin=0, vmax=1)
        axes[2].set_title("Prediction Only", fontsize=12, fontweight='bold')
    axes[2].axis('off')
    
    # Overall title
    fig.suptitle(
        f"Sinkhole #{sinkhole_id} | Lat: {lat:.4f}°, Lon: {lon:.4f}°",
        fontsize=14,
        fontweight='bold'
    )
    
    plt.tight_layout()
    
    # Convert to base64
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    
    return img_base64


def create_feature_visualization(
    patch: np.ndarray,
    sinkhole_id: str,
    lat: float,
    lon: float
) -> str:
    """
    Visualize 5-band geophysical features
    
    Args:
        patch: (5, H, W) array [elevation, twi, horiz_curv, vert_curv, sar_vv]
    
    Returns:
        Base64-encoded PNG image
    """
    band_names = ["Elevation", "TWI", "Horiz Curvature", "Vert Curvature", "SAR VV"]
    
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    
    for i, (ax, name) in enumerate(zip(axes, band_names)):
        data = patch[i]
        
        # Robust percentile scaling for visualization
        vmin, vmax = np.percentile(data[data != 0], [2, 98]) if np.any(data != 0) else (0, 1)
        
        im = ax.imshow(data, cmap='terrain' if i == 0 else 'viridis', 
                      vmin=vmin, vmax=vmax)
        ax.set_title(name, fontsize=11, fontweight='bold')
        ax.axis('off')
        
        # Add colorbar
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    fig.suptitle(
        f"Geophysical Features | Sinkhole #{sinkhole_id} | ({lat:.4f}°, {lon:.4f}°)",
        fontsize=13,
        fontweight='bold'
    )
    
    plt.tight_layout()
    
    # Convert to base64
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    
    return img_base64


def mask_to_polygon_coords(mask: np.ndarray) -> list:
    """
    Extract polygon coordinates from binary mask
    
    Returns:
        List of (x, y) coordinates for GeoJSON polygon
    """
    # Find contours (simplified version)
    # In production, use cv2.findContours or shapely
    
    # For now, return bounding box of positive pixels
    rows, cols = np.where(mask > 0)
    
    if len(rows) == 0:
        return []
    
    min_row, max_row = rows.min(), rows.max()
    min_col, max_col = cols.min(), cols.max()
    
    # Return bbox corners (clockwise)
    h, w = mask.shape
    return [
        [min_col / w, min_row / h],
        [max_col / w, min_row / h],
        [max_col / w, max_row / h],
        [min_col / w, max_row / h],
        [min_col / w, min_row / h]  # Close polygon
    ]
