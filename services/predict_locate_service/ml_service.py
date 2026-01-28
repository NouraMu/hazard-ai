import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from math import radians, cos, sin, asin, sqrt
import folium
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from dotenv import load_dotenv
import os

_df_hazards = None
_ml_model = None
_scaler = None
_le_hazard = None

load_dotenv()

DB_URL = os.getenv("DATABASE_URL")
if not DB_URL:
    raise RuntimeError("DATABASE_URL is missing in .env")

def load_hazard_data():
    """Load hazard data from database"""
    global _df_hazards

    if _df_hazards is not None:
        return _df_hazards
    
    

    # Create SQL Alchemy engine, it is the translator to geopandas

    engine = create_engine(DB_URL, pool_pre_ping=True)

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

# Load data
#print("Loading hazard data...")
#df_hazards = load_hazard_data()
#print(f"Loaded {len(df_hazards):,} hazard points")

def train_ml_model():
    """Train the hazard type prediction model"""
    global _ml_model, _scaler, _le_hazard

    if _ml_model is not None:
        return _ml_model, _scaler, _le_hazard

    df = load_hazard_data().copy()

    # Feature engineering
    saudi_center_lat, saudi_center_lon = 24.7, 45.0
    df['distance_from_center'] = np.sqrt(
        (df['point_lat'] - saudi_center_lat)**2 +
        (df['point_lon'] - saudi_center_lon)**2
    )
    df['coastal_distance'] = abs(df['point_lon'] - 39)
    df['gulf_distance'] = abs(df['point_lon'] - 50)

    # Encode target
    _le_hazard = LabelEncoder()
    df['hazard_target'] = _le_hazard.fit_transform(df['point_hazard_type'])

    # Features
    feature_cols = ['point_lat', 'point_lon', 'distance_from_center', 'coastal_distance', 'gulf_distance']
    X = df[feature_cols]
    y = df['hazard_target']

    # Split and scale
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    _scaler = StandardScaler()
    X_train_scaled = _scaler.fit_transform(X_train)
    X_test_scaled = _scaler.transform(X_test)

    # Train model (regularized)
    _ml_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        min_samples_split=20,
        min_samples_leaf=10,
        random_state=42
    )
    _ml_model.fit(X_train_scaled, y_train)

    # Evaluate
    accuracy = _ml_model.score(X_test_scaled, y_test)
    print(f"Model Accuracy: {accuracy:.2%}")

    return _ml_model, _scaler, _le_hazard

# Train model
#print("Training ML model:")
model, scaler, le_hazard = train_ml_model()

# Hazard Predictor Function

def predict_hazard_type(lat, lon):
    """Predict hazard type using ML model"""
    if lat is None or lon is None:
        return "Please get your location first", ""

    if not (17 <= lat <= 32) or not (34 <= lon <= 56):
        return "Coordinates outside Saudi Arabia range", ""

    # Get trained model
    model, scaler, le_hazard = train_ml_model()

    # Feature engineering
    saudi_center_lat, saudi_center_lon = 24.7, 45.0
    distance_from_center = np.sqrt((lat - saudi_center_lat)**2 + (lon - saudi_center_lon)**2)
    coastal_distance = abs(lon - 39)
    gulf_distance = abs(lon - 50)

    # Predict
    features = np.array([[lat, lon, distance_from_center, coastal_distance, gulf_distance]])
    features_scaled = scaler.transform(features)

    prediction = model.predict(features_scaled)[0]
    probabilities = model.predict_proba(features_scaled)[0]

    hazard_type = le_hazard.inverse_transform([prediction])[0]
    confidence = max(probabilities) * 100

    # Hazard info (without icons for display)
    hazard_info = {
        'quarry': {'risk': 'Falling rocks, unstable ground'},
        'cliff': {'risk': 'Falls, rockslides'},
        'dam': {'risk': 'Flooding downstream'},
        'cave_entrance': {'risk': 'Falls, getting lost'},
        'sinkhole': {'risk': 'Sudden ground collapse'}
    }

    info = hazard_info.get(hazard_type, {'risk': 'Unknown'})

    # Build results HTML with light mode
    results = f"""
    <div style="font-family: Arial, sans-serif; color: #333;">
        <h3 style="color: #2c3e50;">Your Location: {lat:.4f}, {lon:.4f}</h3>
        <h3 style="color: #2c3e50;">ML Prediction Result:</h3>

        <div style="background: linear-gradient(135deg, #f5f7fa 0%, #e8eef5 100%);
                    padding: 30px; border-radius: 15px; text-align: center; margin: 15px 0;
                    border: 2px solid #d0d7de;">
            <h2 style="color: #2c3e50; margin: 15px 0; font-size: 32px;">{hazard_type.replace('_', ' ').upper()}</h2>
            <div style="background: #ffffff; padding: 12px 25px; border-radius: 25px; display: inline-block;
                        border: 2px solid #3498db; box-shadow: 0 2px 8px rgba(0,0,0,0.1);">
                <span style="color: #e74c3c; font-size: 28px; font-weight: bold;">{confidence:.1f}%</span>
                <span style="color: #555; margin-left: 8px;">confidence</span>
            </div>
            <p style="color: #555; margin-top: 15px; font-weight: 500;">Risk: {info['risk']}</p>
        </div>

        <h4 style="color: #2c3e50;">All Probabilities:</h4>
    """

    for i, h_type in enumerate(le_hazard.classes_):
        prob = probabilities[i] * 100
        bar_width = int(prob * 2)

        results += f"""
        <div style="margin: 8px 0;">
            <span style="display: inline-block; width: 150px; color: #2c3e50; font-weight: 500;">{h_type.replace('_', ' ').title()}</span>
            <div style="display: inline-block; width: 200px; height: 20px; background: #e8eef5; border-radius: 10px; overflow: hidden; border: 1px solid #d0d7de;">
                <div style="width: {bar_width}px; height: 100%; background: linear-gradient(90deg, #3498db, #9b59b6);"></div>
            </div>
            <span style="margin-left: 10px; font-weight: bold; color: #2c3e50;">{prob:.1f}%</span>
        </div>
        """

    results += """
        <div style="margin-top: 20px; padding: 15px; background: #f8f9fa; border-radius: 10px; 
                    font-size: 12px; color: #555; border: 1px solid #dee2e6;">
            <b style="color: #2c3e50;">How this works:</b> This ML model analyzes geographic coordinates to predict
            what type of hazard is most likely at this location.
        </div>
    </div>
    """

    return results, ""