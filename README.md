# Hathir (حاذر) – Spatial Hazard Intelligence Platform

Hathir (حاذر) is an intelligent geospatial hazard analysis system for Saudi Arabia that integrates spatial analytics, computer vision, and artificial intelligence to provide real-time risk awareness and decision support.

This project was developed as a capstone for the **Spatial Data Science Bootcamp at Tuwaiq Academy**.

---

## Features

- **Spatial Analysis & Interactive Maps**
  - Hazard clustering, heatmaps, treemaps, and regional risk analytics
- **GPS Hazard Locator**
  - Find nearby hazards or predict hazard types using ML
- **AI Assistant (LLM + RAG)**
  - Bilingual (Arabic / English) hazard intelligence assistant
- **Live Hazard Detection**
  - YOLOv8-powered real-time detection from webcam
- **Sinkhole Intelligence**
  - AI-based sinkhole detection with 3D terrain visualization

---

## Technologies Used

- Python
- Gradio
- Plotly & Folium
- Computer Vision (YOLOv8)
- LLMs & RAG
- Geospatial Analysis (GIS)
- Machine Learning

---

```text
hazard-capstone/
├── app.py
├── services/
│   ├── cv_service/
│   ├── llm_service/
│   ├── intelligence_service/
│   └── predict_locate_service/
├── assets/
├── requirements.txt
├── .gitignore
└── README.md
```
