import os
import uuid
import random
from ultralytics import YOLO
import sys

from services.db_service import insert_detection

# Resolve project root safely
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__)) \
    if "__file__" in globals() else os.getcwd()

MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "wadi_water_finetune_best.pt")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "yolo_predictions")

model = YOLO(MODEL_PATH)


def random_riyadh_point():
    lat = random.uniform(24.55, 24.90)
    lon = random.uniform(46.50, 46.90)
    return lat, lon


def run_detection(image_np):
    """
    Runs YOLO on the image, inserts detections to DB,
    returns annotated image + text with class/confidence for Gradio.
    """

    image_id = uuid.uuid4()

    results = model.predict(
        source=image_np,
        conf=0.25,
        save=True,
        project=OUTPUT_DIR,
        name=str(image_id),
        exist_ok=True
    )

    r = results[0]

    detections_list = []

    for box, cls, conf in zip(r.boxes.xyxy.cpu().numpy(),
                              r.boxes.cls.cpu().numpy(),
                              r.boxes.conf.cpu().numpy()):
        class_name = model.names[int(cls)]
        conf_val = float(conf)
        lat, lon = random_riyadh_point()

        insert_detection(
            image_id=image_id,
            class_name=class_name,
            confidence=conf_val,
            bbox=box.tolist(),
            lat=lat,
            lon=lon
        )

        # add to list for displaying
        detections_list.append(f"{class_name}: {conf_val:.2f}")

    # Build a text summary
    detections_text = "\n".join(detections_list) if detections_list else "No detections"

    # Get the saved annotated image path
    saved_folder = r.save_dir
    image_files = [f for f in os.listdir(saved_folder) if f.lower().endswith((".jpg", ".png"))]
    if not image_files:
        raise FileNotFoundError("No annotated image found")
    saved_image_path = os.path.join(saved_folder, image_files[0])

    return saved_image_path, detections_text


import cv2
import numpy as np

def run_detection_no_boxes(image_np):
    """
    Runs YOLO, inserts detections into DB,
    returns image without boxes + detection text
    """
    image_id = uuid.uuid4()

    results = model.predict(
        source=image_np,
        conf=0.25,
        save=False,  # we will save manually later
    )

    r = results[0]

    detections_list = []

    for box, cls, conf in zip(r.boxes.xyxy.cpu().numpy(),
                              r.boxes.cls.cpu().numpy(),
                              r.boxes.conf.cpu().numpy()):
        class_name = model.names[int(cls)]
        conf_val = float(conf)
        lat, lon = random_riyadh_point()

        insert_detection(
            image_id=image_id,
            class_name=class_name,
            confidence=conf_val,
            bbox=box.tolist(),
            lat=lat,
            lon=lon
        )

        detections_list.append(f"{class_name}: {conf_val:.2f}")

    detections_text = "\n".join(detections_list) if detections_list else "No detections"

    # Get a "clean" image without boxes
    clean_image = r.plot(boxes=False)  # returns a NumPy array
    # optionally save the clean image
    saved_folder = os.path.join(OUTPUT_DIR, str(image_id))
    os.makedirs(saved_folder, exist_ok=True)
    clean_image_path = os.path.join(saved_folder, "clean_image.jpg")
    cv2.imwrite(clean_image_path, cv2.cvtColor(clean_image, cv2.COLOR_RGB2BGR))

    return clean_image_path, detections_text
    
# ----- with table output -----


import pandas as pd


def run_detection_with_table(image_np):
    """
    Runs YOLO, inserts detections into DB,
    returns annotated image + dataframe for Gradio
    """
    image_id = uuid.uuid4()

    # Run YOLO
    results = model.predict(
        source=image_np,
        conf=0.25,
        save=True,
        project=OUTPUT_DIR,
        name=str(image_id),
        exist_ok=True
    )
    r = results[0]

    # Prepare data for table
    table_data = []
    for box, cls, conf in zip(r.boxes.xyxy.cpu().numpy(),
                              r.boxes.cls.cpu().numpy(),
                              r.boxes.conf.cpu().numpy()):
        class_name = model.names[int(cls)]
        conf_val = float(conf)
        lat, lon = random_riyadh_point()

        # Insert into DB
        insert_detection(
            image_id=image_id,
            class_name=class_name,
            confidence=conf_val,
            bbox=box.tolist(),
            lat=lat,
            lon=lon
        )

        table_data.append({
            "Class": class_name,
            "Confidence": round(conf_val, 2),
            "Lat": round(lat, 5),
            "Lon": round(lon, 5)
        })

    df = pd.DataFrame(table_data) if table_data else pd.DataFrame(columns=["Class", "Confidence", "Lat", "Lon"])

    # Get annotated image path
    saved_folder = r.save_dir
    image_files = [f for f in os.listdir(saved_folder) if f.lower().endswith((".jpg", ".png"))]
    saved_image_path = os.path.join(saved_folder, image_files[0])

    return saved_image_path, df


# --- toggle ----

def run_detection_toggle_boxes(image_np, show_boxes=True):
    """
    Runs YOLO, inserts detections into DB,
    returns annotated image (with or without boxes) + detection table
    """
    image_id = uuid.uuid4()

    results = model.predict(
        source=image_np,
        conf=0.25,
        save=False  # we save manually after choosing boxes or not
    )
    r = results[0]

    # Save each detection to DB & build table
    table_data = []
    for box, cls, conf in zip(r.boxes.xyxy.cpu().numpy(),
                              r.boxes.cls.cpu().numpy(),
                              r.boxes.conf.cpu().numpy()):
        class_name = model.names[int(cls)]
        conf_val = float(conf)
        lat, lon = random_riyadh_point()

        insert_detection(
            image_id=image_id,
            class_name=class_name,
            confidence=conf_val,
            bbox=box.tolist(),
            lat=lat,
            lon=lon
        )

        table_data.append({
            "Class": class_name,
            "Confidence": round(conf_val, 2),
            "Lat": round(lat, 5),
            "Lon": round(lon, 5)
        })

    df = pd.DataFrame(table_data) if table_data else pd.DataFrame(columns=["Class", "Confidence", "Lat", "Lon"])

    # Annotated image
    annotated_img = r.plot(boxes=show_boxes)  # True = boxes, False = clean
    annotated_img = cv2.cvtColor(annotated_img, cv2.COLOR_RGB2BGR)

    # Save image to outputs folder
    saved_folder = os.path.join(OUTPUT_DIR, str(image_id))
    os.makedirs(saved_folder, exist_ok=True)
    img_path = os.path.join(saved_folder, "annotated.jpg")
    cv2.imwrite(img_path, annotated_img)

    return img_path, df
