---
title: hathir
app_file: app.py
sdk: gradio
sdk_version: 6.1.0
---
# Hathir (حاذر) – Spatial Hazard Intelligence Platform

Hathir (حاذر) is an intelligent geospatial hazard analysis system for Saudi Arabia that integrates spatial analytics, computer vision, and artificial intelligence to provide real-time risk awareness and decision support.

Developed by the Hathir Team as part of the **Spatial Data Science Bootcamp at Tuwaiq Academy**.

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

## Technologies & Tools

### Artificial Intelligence & Machine Learning
- Python
- Machine Learning
- Computer Vision (YOLOv8)
- Large Language Models (LLMs)
- Retrieval-Augmented Generation (RAG)
- OpenAI API

### Geospatial & Spatial Analytics
- PostGIS
- GeoPandas
- Google Earth Engine
- GIS & Spatial Analysis

### Data Visualization
- Plotly
- Folium
- Interactive Maps & Charts

### Databases & Backend
- Supabase (PostgreSQL + PostGIS)
- SQL
- Python

### Development & Research Environments
- Jupyter Notebook
- Google Colab
- Visual Studio Code

### Frontend & UI
- Gradio
- HTML
- CSS
- JavaScript

---

## Project Structure

```text
hazard-capstone/
├── app.py
├── services/
│   ├── cv_service/
│   ├── llm_service/
│   ├── db_service/
│   ├── intelligence_service/
│   └── predict_locate_service/
├── assets/
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Contributors
Hathir Team – Spatial Hazard Intelligence Platform

- **[Noura AlMugarry](https://www.linkedin.com/in/noura-al-mugarry)** — Backend Services Integration & Gradio Frontend
- **[Sara Alsubaie](https://www.linkedin.com/in/saraalsubaiecs)** — Database & Spatial Visualization
- **[Yazeed Almuhlaki](https://www.linkedin.com/in/yazeed-almuhlaki-0172a4360)** — Computer Vision
- **[Shadan Althomali](https://www.linkedin.com/in/shadan-althomali-8807bb211)** — LLM Agent & RAG

---
## License

This project is licensed under the MIT License.
