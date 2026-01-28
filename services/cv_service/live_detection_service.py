# services/cv_service/live_detection_service.py

import os
import uuid
import random
import numpy as np
import cv2
import pandas as pd
from ultralytics import YOLO
from services.db_service.db_service import insert_detection

# Resolve project root safely
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()

# Update the paths based on your directory structure
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "final_2class_best_model.pt")  # Correct model path
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "live_detections")  # Correct output directory

# --- CONFIG ---
# Try to load model safely
try:
    model = YOLO(MODEL_PATH) 
except:
    print("⚠️ Custom model not found, loading standard YOLO for testing...")
    model = YOLO("yolov8n.pt")

# --- BILINGUAL CONFIG ---
HAZARD_CLASSES = {
    "water hazard": {"en": "Water Hazard", "ar": "مخاطر مائية", "color": (255, 191, 0)}, # Cyan/Blue
    "landslide hazard": {"en": "Landslide Hazard", "ar": "مخاطر انهيارات", "color": (0, 0, 255)}, # Red
}

def random_riyadh_point():
    lat = random.uniform(24.55, 24.90)
    lon = random.uniform(46.50, 46.90)
    return lat, lon

def draw_overlay(image, class_name, conf, box):
    """Draws bounding box AND bilingual text directly on image"""
    x1, y1, x2, y2 = map(int, box)
    
    # Get details
    key = class_name.lower().strip()
    if key in HAZARD_CLASSES:
        details = HAZARD_CLASSES[key]
        text_en = f"{details['en']} {int(conf*100)}%"
        text_ar = details['ar']
        color = details['color']
    else:
        text_en = f"{class_name} {int(conf*100)}%"
        text_ar = ""
        color = (0, 255, 0) # Green for unknown

    # 1. Draw Box
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)

    # 2. Draw Text Background (so text is readable)
    cv2.rectangle(image, (x1, y1 - 45), (x2, y1), color, -1)
    
    # 3. Draw English
    cv2.putText(image, text_en, (x1 + 5, y1 - 25), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    # 4. Draw Arabic (Visual representation)
    if text_ar:
        cv2.putText(image, text_ar, (x1 + 5, y1 - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    return image

def run_live_detection_with_db(image_np):
    """Detects, saves to DB, and returns ANNOTATED IMAGE only"""
    image_id = uuid.uuid4()
    
    # Predict
    results = model.predict(source=image_np, conf=0.30, save=False, verbose=False)[0]
    
    # Copy image to draw on
    annotated_img = image_np.copy()
    
    if len(results.boxes) > 0:
        for box, cls, conf in zip(results.boxes.xyxy.cpu().numpy(),
                                  results.boxes.cls.cpu().numpy(),
                                  results.boxes.conf.cpu().numpy()):
            
            class_name = model.names[int(cls)]
            
            # DRAW IT
            annotated_img = draw_overlay(annotated_img, class_name, float(conf), box)
            
            # SAVE IT
            lat, lon = random_riyadh_point()
            insert_detection(
                image_id=image_id,
                class_name=class_name,
                confidence=float(conf),
                bbox=box.tolist(),
                lat=lat,
                lon=lon
            )
            
    return annotated_img

def predict_live_frame(frame):
    """
    Returns 1 ITEM (The Image)
    """
    if frame is None:
        return None
        
    try:
        return run_live_detection_with_db(frame)
    except Exception as e:
        print(f"Error: {e}")
        return frame # Return original if error