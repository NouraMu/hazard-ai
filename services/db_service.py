import psycopg2
import random
import pandas as pd
import numpy as np
import geopandas as gpd
from sqlalchemy import create_engine, text
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
import folium
from folium.plugins import MarkerCluster, HeatMap, MiniMap
from IPython.display import display, HTML
import requests, json
from math import radians, sin, cos, asin, sqrt

conn = psycopg2.connect(
    host="aws-1-ap-northeast-1.pooler.supabase.com",
    port=6543,
    dbname="postgres",
    user="postgres.hmyuktoemvzbgooypmdb",
    password="SpatialDataScience2025",
    sslmode="require"
)

cur = conn.cursor()
cur.execute("SELECT PostGIS_Version();")
print(cur.fetchone())

cur.close()
conn.close()


# Database connection string | Format: 'postgresql://user:password@host:port/database'
db_conn_url = 'postgresql://postgres.hmyuktoemvzbgooypmdb:SpatialDataScience2025@aws-1-ap-northeast-1.pooler.supabase.com:6543/postgres'

# Create SQL Alchemy engine, it is the translator to pandas
engine = create_engine(db_conn_url)

def get_hazard_points():
    gdf_hazard = gpd.read_postgis(
    "SELECT lat, lon, hazard_type, geom FROM hazard_points",
    engine,
    geom_col="geom"
)
    return gdf_hazard

def hazard_map():
    df = get_hazard_points()
    fig = px.scatter_mapbox(
        df,
        lat="lat",
        lon="lon",
        color="hazard_type",
        hover_name="hazard_type",
        zoom=5,
        height=500
    )
    fig.update_layout(mapbox_style="open-street-map")
    fig.update_layout(margin={"r":0,"t":0,"l":0,"b":0})
    return fig

def insert_detection(image_id, class_name, confidence, bbox, lat, lon):
    """
    Inserts a detection into the `detections` table
    """

    sql = """
    INSERT INTO detections (
        image_id, class_name, confidence, bbox, lat, lon, geom
    )
    VALUES (
        :image_id, :class_name, :confidence, :bbox, :lat, :lon,
        ST_SetSRID(ST_MakePoint(:lon, :lat), 4326)
    )
    """

    with engine.begin() as conn:
        conn.execute(text(sql), {
            "image_id": str(image_id),  # UUID as string
            "class_name": class_name,
            "confidence": confidence,
            "bbox": str(bbox),  # or JSON if using JSONB
            "lat": lat,
            "lon": lon
        })

# ---- Data retrieval function ----

def df_hazards():
    """
    Fetch hazard points from PostGIS
    """
    query = """
    SELECT
        point_id,
        point_lat,
        point_lon,
        point_hazard_type,
        region,
        regional_hazard,
        regional_severity,
        severity_code,
        regional_notes,
        region_center_lat,
        region_center_lon,
        distance_to_region_center_meters,
        point_geom
    FROM hazard_points_joined
    ORDER BY point_id;
    """

    gdf = gpd.read_postgis(
        query,
        engine,
        geom_col="point_geom"
    )

    return gdf

# ---- Viz calling function ----

def clustered_hazard_map():
    """
    Create an interactive clustered hazard map (Folium)
    Returns HTML for Gradio
    """

    # CALL the function
    df = df_hazards()

    hazard_config = {
        'quarry': {'icon': 'industry', 'color': 'orange', 'prefix': 'fa'},
        'cave_entrance': {'icon': 'archway', 'color': 'darkpurple', 'prefix': 'fa'},
        'cliff': {'icon': 'mountain', 'color': 'darkred', 'prefix': 'fa'},
        'dam': {'icon': 'water', 'color': 'blue', 'prefix': 'fa'},
        'sinkhole': {'icon': 'circle-notch', 'color': 'black', 'prefix': 'fa'}
    }

    center_lat = df['point_lat'].mean()
    center_lon = df['point_lon'].mean()

    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=6,
        tiles='CartoDB dark_matter'
    )

    # Create a cluster per hazard type
    for hazard_type, config in hazard_config.items():
        cluster = MarkerCluster(
            name=hazard_type.replace('_', ' ').title()
        )

        hazard_data = df[df['point_hazard_type'] == hazard_type]

        for _, row in hazard_data.iterrows():
            popup_html = f"""
            <div style="font-family: Arial; width: 220px;">
                <h4 style="color: {config['color']};">
                    {hazard_type.replace('_', ' ').title()}
                </h4>
                <hr>
                <b>Region:</b> {row['region']}<br>
                <b>Severity:</b> {row['regional_severity']}<br>
                <b>Regional Hazard:</b> {row['regional_hazard']}<br>
                <b>Distance to Center:</b> {row['distance_to_region_center_meters'] / 1000:.1f} km<br>
                <b>Point ID:</b> {row['point_id']}
            </div>
            """

            folium.Marker(
                location=[row['point_lat'], row['point_lon']],
                popup=folium.Popup(popup_html, max_width=250),
                icon=folium.Icon(
                    color=config['color'],
                    icon=config['icon'],
                    prefix=config['prefix']
                )
            ).add_to(cluster)

        cluster.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)

    return m._repr_html_()

# ---- Viz calling function ----

def heatmap_hazards():
    """
    Create a weighted hazard density heatmap (Folium) based on df_hazards()
    Returns HTML for Gradio
    """
    # Fetch data
    df = df_hazards()

    # Map center
    center_lat = df['point_lat'].mean()
    center_lon = df['point_lon'].mean()

    # Initialize map
    heat_map = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=6,
        tiles='CartoDB positron'
    )

    # Prepare heat data with severity weighting
    heat_data = [
        [row['point_lat'], row['point_lon'], row['severity_code'] if pd.notna(row['severity_code']) else 1]
        for _, row in df.iterrows()
    ]

    # Add heatmap layer
    HeatMap(
        heat_data,
        radius=15,
        blur=10,
        max_zoom=10,
        gradient={
            0.2: '#2ecc71',
            0.4: '#f1c40f',
            0.6: '#e67e22',
            0.8: '#e74c3c',
            1.0: '#8e44ad'
        }
    ).add_to(heat_map)

    # Add fixed title
    title_html = '''
    <div style="position: fixed;
                top: 10px; left: 50px; width: 300px;
                background-color: white; z-index:9999;
                padding: 10px; border-radius: 10px;
                box-shadow: 2px 2px 5px rgba(0,0,0,0.3);">
        <h4 style="margin: 0;">Hazard Density Heatmap</h4>
        <p style="margin: 5px 0 0 0; font-size: 12px;">Weighted by severity level</p>
    </div>
    '''
    heat_map.get_root().html.add_child(folium.Element(title_html))

    # Return HTML for Gradio
    return heat_map._repr_html_()


# ---- Viz calling function ----

def radar_hazard_risk():
    """
    Create a radar chart comparing top 5 regions by hazard metrics.
    Uses df_hazards() internally.
    Returns a Plotly figure for Gradio.
    """
    # Fetch data
    df = df_hazards()

    # Calculate risk metrics by region
    risk_metrics = df.groupby('region').agg({
        'point_id': 'count',
        'severity_code': 'mean',
        'distance_to_region_center_meters': 'mean'
    }).reset_index()

    risk_metrics.columns = ['region', 'hazard_count', 'avg_severity', 'avg_distance']

    # Calculate hazard diversity
    diversity = df.groupby('region')['point_hazard_type'].nunique().reset_index()
    diversity.columns = ['region', 'hazard_diversity']
    risk_metrics = risk_metrics.merge(diversity, on='region')

    # Normalize metrics for radar chart
    risk_metrics['norm_count'] = (risk_metrics['hazard_count'] - risk_metrics['hazard_count'].min()) / \
                                 (risk_metrics['hazard_count'].max() - risk_metrics['hazard_count'].min()) * 100
    risk_metrics['norm_severity'] = risk_metrics['avg_severity'] / risk_metrics['avg_severity'].max() * 100
    risk_metrics['norm_proximity'] = (1 - (risk_metrics['avg_distance'] - risk_metrics['avg_distance'].min()) / \
                                      (risk_metrics['avg_distance'].max() - risk_metrics['avg_distance'].min())) * 100
    risk_metrics['norm_diversity'] = risk_metrics['hazard_diversity'] / risk_metrics['hazard_diversity'].max() * 100

    # Top 5 regions by hazard count
    top_regions = risk_metrics.nlargest(5, 'hazard_count')

    # Radar chart categories
    categories = ['Hazard Count', 'Severity Level', 'Proximity Risk', 'Hazard Diversity']

    fig_radar = go.Figure()
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#9b59b6', '#f39c12']

    for i, (_, row) in enumerate(top_regions.iterrows()):
        values = [row['norm_count'], row['norm_severity'], row['norm_proximity'], row['norm_diversity']]
        values.append(values[0])  # Close the polygon

        fig_radar.add_trace(go.Scatterpolar(
            r=values,
            theta=categories + [categories[0]],
            fill='toself',
            name=row['region'],
            line_color=colors[i],
            opacity=0.7
        ))

    fig_radar.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                tickfont=dict(size=10)
            )
        ),
        showlegend=True,
        title=dict(
            text='Regional Risk Profile Comparison',
            font=dict(size=20)
        ),
        height=600,
        template='plotly_dark'
    )

    return fig_radar


# ---- Viz calling function ----

def sunburst_hazards():
    """
    Create a hierarchical sunburst chart of hazards by region, type, and severity.
    Returns a Plotly figure for Gradio.
    """
    df = df_hazards()

    sunburst_data = df.groupby(['region', 'point_hazard_type', 'regional_severity']).size().reset_index(name='count')

    fig_sunburst = px.sunburst(
        sunburst_data,
        path=['region', 'point_hazard_type', 'regional_severity'],
        values='count',
        color='count',
        color_continuous_scale='YlOrRd',
        title='Hierarchical Hazard Distribution Explorer'
    )

    fig_sunburst.update_layout(
        height=700,
        template='plotly_white'
    )

    fig_sunburst.update_traces(
        textinfo='label+percent entry',
        insidetextorientation='radial'
    )

    return fig_sunburst

# ---- Viz calling function ----

def scattermap_hazards():
    """
    Create a scatter_mapbox of hazards by type and severity.
    Returns a Plotly figure for Gradio.
    """
    df = df_hazards()

    fig_animated = px.scatter_mapbox(
        df,
        lat='point_lat',
        lon='point_lon',
        color='point_hazard_type',
        size='severity_code',
        hover_name='region',
        hover_data={
            'point_hazard_type': True,
            'regional_severity': True,
            'regional_hazard': True,
            'point_lat': ':.4f',
            'point_lon': ':.4f'
        },
        color_discrete_map={
            'quarry': '#e67e22',
            'cave_entrance': '#9b59b6',
            'cliff': '#c0392b',
            'dam': '#3498db',
            'sinkhole': '#2c3e50'
        },
        zoom=5,
        mapbox_style='carto-darkmatter',
        title='Spatial Distribution of Hazards by Type and Severity'
    )

    fig_animated.update_layout(
        height=700,
        legend=dict(
            title='Hazard Type',
            yanchor='top',
            y=0.99,
            xanchor='left',
            x=0.01,
            bgcolor='rgba(0,0,0,0.5)',
            font=dict(color='white')
        )
    )

    return fig_animated

# ---- Viz calling function ----

def treemap_hazards():
    """
    Create a treemap of hazards by region and type, colored by avg severity.
    Returns a Plotly figure for Gradio.
    """
    df = df_hazards()

    treemap_data = df.groupby(['region', 'point_hazard_type']).agg({
        'point_id': 'count',
        'severity_code': 'mean'
    }).reset_index()
    treemap_data.columns = ['region', 'hazard_type', 'count', 'avg_severity']

    fig_treemap = px.treemap(
        treemap_data,
        path=[px.Constant('Saudi Arabia'), 'region', 'hazard_type'],
        values='count',
        color='avg_severity',
        color_continuous_scale='RdYlGn_r',
        title='Hazard Distribution Treemap'
    )

    fig_treemap.update_layout(
        height=700,
        coloraxis_colorbar_title='Avg Severity'
    )

    fig_treemap.update_traces(
        textinfo='label+value+percent parent',
        hovertemplate='<b>%{label}</b><br>Count: %{value}<br>Avg Severity: %{color:.2f}<extra></extra>'
    )

    return fig_treemap


# ---- Viz calling function ----

def bar_hazards_top_regions():
    """
    Create animated horizontal bar chart of hazard types across top 10 regions.
    Returns a Plotly figure for Gradio.
    """
    df = df_hazards()

    anim_data = df.groupby(['region', 'point_hazard_type']).size().reset_index(name='count')

    # Top 10 regions
    top_10_regions = df['region'].value_counts().head(10).index.tolist()
    anim_data_filtered = anim_data[anim_data['region'].isin(top_10_regions)]

    fig_anim = px.bar(
        anim_data_filtered,
        x='count',
        y='region',
        color='point_hazard_type',
        orientation='h',
        animation_frame='point_hazard_type',
        color_discrete_map={
            'quarry': '#e67e22',
            'cave_entrance': '#9b59b6',
            'cliff': '#c0392b',
            'dam': '#3498db',
            'sinkhole': '#2c3e50'
        },
        title='Hazard Types Across Top Regions'
    )

    fig_anim.update_layout(
        height=600,
        xaxis_title='Number of Hazards',
        yaxis_title='Region',
        template='plotly_white'
    )

    return fig_anim



def bar_hazards_top_regions_gradio():
    df = df_hazards()
    anim_data = df.groupby(['region', 'point_hazard_type']).size().reset_index(name='count')
    
    top_10_regions = df['region'].value_counts().head(10).index.tolist()
    anim_data_filtered = anim_data[anim_data['region'].isin(top_10_regions)]
    
    hazard_types = anim_data_filtered['point_hazard_type'].unique()
    
    # Create initial figure
    fig = go.Figure()
    
    for hazard in hazard_types:
        data = anim_data_filtered[anim_data_filtered['point_hazard_type'] == hazard]
        fig.add_trace(go.Bar(
            x=data['count'],
            y=data['region'],
            orientation='h',
            name=hazard
        ))
    
    # Create slider steps
    steps = []
    for i, hazard in enumerate(hazard_types):
        step = dict(
            method="update",
            args=[{"visible": [j == i for j in range(len(hazard_types))]}],
            label=hazard
        )
        steps.append(step)
    
    sliders = [dict(
        active=0,
        steps=steps,
        x=0.1, y=-0.1,
        len=0.8
    )]
    
    fig.update_layout(
        sliders=sliders,
        height=600,
        xaxis_title='Number of Hazards',
        yaxis_title='Region',
        template='plotly_white',
        title='Hazard Types Across Top Regions'
    )
    
    return fig



def bar_hazards_top_regions_gradio_n():
    df = df_hazards()
    anim_data = df.groupby(['region', 'point_hazard_type']).size().reset_index(name='count')
    
    top_10_regions = df['region'].value_counts().head(10).index.tolist()
    anim_data_filtered = anim_data[anim_data['region'].isin(top_10_regions)]
    
    hazard_types = anim_data_filtered['point_hazard_type'].unique()
    
    # Refined colors for visibility
    hazard_colors = {
        'quarry': '#cfd7c7',          # Dark Ink
        'cave_entrance': '#40798c',   # Cerulean
        'cliff': '#70a9a1',           # Tropical Teal
        'dam': '#f08a5d',             # Coral / Orange
        'sinkhole': '#f6f1d1'         # Cornsilk
    }
    
    # Create figure
    fig = go.Figure()
    
    for hazard in hazard_types:
        data = anim_data_filtered[anim_data_filtered['point_hazard_type'] == hazard]
        fig.add_trace(go.Bar(
            x=data['count'],
            y=data['region'],
            orientation='h',
            name=hazard,
            marker_color=hazard_colors.get(hazard, '#7f7f7f'),
            marker_line_color='black',     # outline for light colors
            marker_line_width=1
        ))
    
    # Slider steps
    steps = []
    for i, hazard in enumerate(hazard_types):
        step = dict(
            method="update",
            args=[{"visible": [j == i for j in range(len(hazard_types))]}],
            label=hazard
        )
        steps.append(step)
    
    sliders = [dict(
        active=0,
        steps=steps,
        x=0.1, y=-0.1,
        len=0.8
    )]
    
    fig.update_layout(
        sliders=sliders,
        height=600,
        xaxis_title='Number of Hazards',
        yaxis_title='Region',
        template='plotly_white',
        title='Hazard Types Across Top Regions'
    )
    
    return fig

