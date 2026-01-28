# services/gps_service.py

import pandas as pd
from sqlalchemy import create_engine
from math import radians, cos, sin, asin, sqrt
import folium
import os
from dotenv import load_dotenv

load_dotenv()

DB_URL = os.getenv("DATABASE_URL")
if not DB_URL:
    raise RuntimeError("DATABASE_URL is missing in .env")

# Create SQL Alchemy engine, it is the translator to geopandas

engine = create_engine(DB_URL, pool_pre_ping=True)

# Cache for hazard data (loaded once)
_df_hazards = None

def load_hazard_data():
    """Load hazard data from database"""
    global _df_hazards
    
    if _df_hazards is not None:
        return _df_hazards
    
    query = """
    SELECT
        point_id,
        point_lat,
        point_lon,
        point_hazard_type,
        region,
        regional_hazard,
        regional_severity,
        severity_code
    FROM hazard_points_joined
    ORDER BY point_id;
    """

    _df_hazards = pd.read_sql(query, engine)
    engine.dispose()
    return _df_hazards


def haversine(lon1, lat1, lon2, lat2):
    """Calculate distance between two points in km using Haversine formula"""
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    r = 6371  # Radius of Earth in km
    return c * r


def find_nearest_hazards(lat, lon, n=5):
    """Find n nearest hazards to given coordinates"""
    df_hazards = load_hazard_data()
    df = df_hazards.copy()
    
    df['distance_km'] = df.apply(
        lambda row: haversine(lon, lat, row['point_lon'], row['point_lat']),
        axis=1
    )
    return df.nsmallest(n, 'distance_km')


def search_hazards(lat, lon):
    """Search for nearest hazards and return results HTML + map HTML"""
    if lat is None or lon is None:
        return "❌ Please get your location first", ""

    nearest = find_nearest_hazards(lat, lon, 5)

    # Build results HTML
    results = f"""
    <div style="font-family: Arial, sans-serif;">
        <h3>📍 Your Location: {lat:.4f}, {lon:.4f}</h3>
        <h3>⚠️ 5 Nearest Hazards:</h3>
    """

    icons = {
        'quarry': '🏭', 
        'cave_entrance': '🕳️', 
        'cliff': '🏔️', 
        'dam': '🌊', 
        'sinkhole': '⭕'
    }
    colors = {
        'Low': '#2ecc71', 
        'Medium': '#f39c12', 
        'High': '#e74c3c'
    }

    for idx, (_, row) in enumerate(nearest.iterrows(), 1):
        icon = icons.get(row['point_hazard_type'], '⚠️')
        color = colors.get(row['regional_severity'], '#95a5a6')

        results += f"""
        <div style="background: #f8f9fa; border-left: 4px solid {color};
                    padding: 15px; margin: 10px 0; border-radius: 0 8px 8px 0;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span style="font-size: 24px;">{icon}</span>
                <span style="background: {color}; color: white; padding: 4px 12px;
                            border-radius: 12px; font-size: 12px;">{row['regional_severity']}</span>
            </div>
            <h4 style="margin: 10px 0 5px 0;">#{idx} {row['point_hazard_type'].replace('_', ' ').upper()}</h4>
            <p style="margin: 3px 0;"><b>Region:</b> {row['region']}</p>
            <p style="margin: 3px 0;"><b>Regional Hazard:</b> {row['regional_hazard']}</p>
            <p style="margin: 3px 0; font-size: 16px; color: #e67e22;">
                 <b>Distance: {row['distance_km']:.2f} km</b>
            </p>
            <p style="margin: 3px 0; font-size: 12px; color: #7f8c8d;">
                Coordinates: {row['point_lat']:.4f}, {row['point_lon']:.4f}
            </p>
        </div>
        """

    results += "</div>"

    # Create map
    m = folium.Map(location=[lat, lon], zoom_start=10)
    # Fit map to all points (user + hazards)
    locations = [[lat, lon]] + nearest[['point_lat','point_lon']].values.tolist()
    m.fit_bounds(locations)


    # User marker
    folium.Marker(
        [lat, lon],
        popup="📍 You are here",
        icon=folium.Icon(color='green', icon='user', prefix='fa')
    ).add_to(m)

    # Hazard markers
    hazard_colors = {
        'quarry': 'orange', 
        'cave_entrance': 'purple',
        'cliff': 'red', 
        'dam': 'blue', 
        'sinkhole': 'black'
    }

    for _, row in nearest.iterrows():
        folium.Marker(
            [row['point_lat'], row['point_lon']],
            popup=f"{row['point_hazard_type']}<br>{row['distance_km']:.2f} km",
            icon=folium.Icon(color=hazard_colors.get(row['point_hazard_type'], 'gray'))
        ).add_to(m)

        # Line to hazard
        folium.PolyLine(
            [[lat, lon], [row['point_lat'], row['point_lon']]],
            weight=2, color='red', opacity=0.5, dash_array='5'
        ).add_to(m)

    return results, m._repr_html_()


def update_location_status(lat, lon):
    """Update status message when coordinates change"""
    if lat and lon:
        return f"✅ **Location detected:** {lat:.4f}, {lon:.4f}"
    return "*Click the button above to get your location*"


def use_manual_coordinates(lat, lon):
    """Use manually entered coordinates"""
    return lat, lon, f"✅ **Using manual location:** {lat:.4f}, {lon:.4f}"