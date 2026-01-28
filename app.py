import base64
from pathlib import Path
import gradio as gr
import numpy as np
from PIL import Image
from io import BytesIO
import plotly.graph_objects as go

from services.cv_service.live_detection_service import predict_live_frame
from services.db_service.db_service import (
    clustered_hazard_map,
    heatmap_hazards,
    radar_hazard_risk,
    sunburst_hazards,
    treemap_hazards,
    bar_hazards_top_regions_gradio_n
)
from services.predict_locate_service.gps_service import (
    search_hazards,
    update_location_status,
    use_manual_coordinates
)
from services.predict_locate_service.ml_service import predict_hazard_type
from services.intelligence_service import SinkholeIntelligenceService
from services.llm_service import HathirRAGService

# --------- Tab icon helpers (LOCAL FILES -> base64 data URLs) ----------
def file_to_data_url(path: str) -> str:
    p = Path(path)
    ext = p.suffix.lower().lstrip(".")
    mime = {
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "webp": "image/webp",
        "svg": "image/svg+xml",
    }.get(ext, "application/octet-stream")
    b64 = base64.b64encode(p.read_bytes()).decode("utf-8")
    return f"data:{mime};base64,{b64}"


TAB_ICONS = {
    # order matters (matches your tab order below)
    "Overview": file_to_data_url("assets/account.png"),
    "Spatial Analysis": file_to_data_url("assets/dashboard (1).png"),
    "GPS Locator": file_to_data_url("assets/measurement.png"),
    "AI Assistant": file_to_data_url("assets/bot.png"),
    "Live Hazard Detection": file_to_data_url("assets/visual.png"),
    "Sinkhole Intelligence": file_to_data_url("assets/orbit.png"),
    "About Us": file_to_data_url("assets/costumer.png"),
}

tab_icons_css = f"""
/* Target ONLY these tabs by elem_id */
#main_tabs button[role="tab"] {{
  position: relative;
  padding-left: 38px !important; /* space for icon */
}}

/* 1) Overview */
#main_tabs button[role="tab"]:nth-of-type(1)::before {{
  content: "";
  position: absolute;
  left: 12px;
  top: 50%;
  width: 18px;
  height: 18px;
  transform: translateY(-50%);
  background-repeat: no-repeat;
  background-size: contain;
  background-image: url("{TAB_ICONS["Overview"]}");
}}

/* 2) Spatial Analysis */
#main_tabs button[role="tab"]:nth-of-type(2)::before {{
  content: "";
  position: absolute;
  left: 12px;
  top: 50%;
  width: 18px;
  height: 18px;
  transform: translateY(-50%);
  background-repeat: no-repeat;
  background-size: contain;
  background-image: url("{TAB_ICONS["Spatial Analysis"]}");
}}

/* 3) GPS Locator */
#main_tabs button[role="tab"]:nth-of-type(3)::before {{
  content: "";
  position: absolute;
  left: 12px;
  top: 50%;
  width: 18px;
  height: 18px;
  transform: translateY(-50%);
  background-repeat: no-repeat;
  background-size: contain;
  background-image: url("{TAB_ICONS["GPS Locator"]}");
}}

/* 4) AI Assistant */
#main_tabs button[role="tab"]:nth-of-type(4)::before {{
  content: "";
  position: absolute;
  left: 12px;
  top: 50%;
  width: 18px;
  height: 18px;
  transform: translateY(-50%);
  background-repeat: no-repeat;
  background-size: contain;
  background-image: url("{TAB_ICONS["AI Assistant"]}");
}}

/* 5) Live Hazard Detection */
#main_tabs button[role="tab"]:nth-of-type(5)::before {{
  content: "";
  position: absolute;
  left: 12px;
  top: 50%;
  width: 18px;
  height: 18px;
  transform: translateY(-50%);
  background-repeat: no-repeat;
  background-size: contain;
  background-image: url("{TAB_ICONS["Live Hazard Detection"]}");
}}

/* 6) Sinkhole Intelligence */
#main_tabs button[role="tab"]:nth-of-type(6)::before {{
  content: "";
  position: absolute;
  left: 12px;
  top: 50%;
  width: 18px;
  height: 18px;
  transform: translateY(-50%);
  background-repeat: no-repeat;
  background-size: contain;
  background-image: url("{TAB_ICONS["Sinkhole Intelligence"]}");
}}

/* 7) About Us */
#main_tabs button[role="tab"]:nth-of-type(7)::before {{
  content: "";
  position: absolute;
  left: 12px;
  top: 50%;
  width: 18px;
  height: 18px;
  transform: translateY(-50%);
  background-repeat: no-repeat;
  background-size: contain;
  background-image: url("{TAB_ICONS["About Us"]}");
}}

"""

# ==================== SINKHOLE SERVICE SINGLETON ====================
_sinkhole_service = None


def get_sinkhole_service():
    """Get or create the sinkhole service instance"""
    global _sinkhole_service
    
    if _sinkhole_service is None:
        _sinkhole_service = SinkholeIntelligenceService()
        success, error = _sinkhole_service.initialize()
        if not success:
            print(f"[ERROR] Sinkhole service initialization failed: {error}")
    
    return _sinkhole_service


def analyze_location_wrapper(lat, lon, thr, z_exag, color_mode="prob"):
    """Wrapper to call backend service and prepare visualizations"""
    try:
        service = get_sinkhole_service()
        
        if not service.is_ready():
            # Try to re-initialize
            success, error = service.initialize()
            if not success:
                return None, None, None, None, f"Service not ready: {error}"
        
        result = service.analyze_single_sinkhole(
            sinkhole_id=f"MANUAL_{lat}_{lon}",
            lat=float(lat),
            lon=float(lon),
            region="Manual Entry"
        )
        
        if 'error' in result:
            return None, None, None, None, f"Error: {result['error']}"
        
        # Decode images
        rgb_img = decode_base64_image(result.get('rgb_image'))
        overlay_img = decode_base64_image(result.get('overlay_viz'))
        features_img = decode_base64_image(result.get('features_viz'))
        
        # Create 3D plot
        terrain_plot = create_simple_3d_plot(result, z_exag, color_mode)
        
        # Status info
        confidence = result.get('confidence', 0.0)
        status_text = result.get('detection_status', 'unknown')
        analyzed_at = result.get('analyzed_at', 'N/A')
        
        status = f"""Analysis Complete

Location: ({float(lat):.6f}, {float(lon):.6f})
Confidence: {confidence:.2%}
Status: {status_text.upper()}
Threshold: {float(thr):.2f}
Time: {analyzed_at}
"""
        
        return rgb_img, overlay_img, features_img, terrain_plot, status.strip()
        
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"Wrapper error:\n{error_details}")
        return None, None, None, None, f"Error: {str(e)}\n\nDetails:\n{error_details}"



def decode_base64_image(base64_str):
    """Decode base64 string to numpy array"""
    if not base64_str:
        return None
    
    try:
        if 'base64,' in base64_str:
            base64_str = base64_str.split('base64,')[1]
        
        img_data = base64.b64decode(base64_str)
        img = Image.open(BytesIO(img_data))
        
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        return np.array(img)
        
    except Exception as e:
        print(f"❌ Image decode error: {e}")
        return None


def create_simple_3d_plot(result, z_exag, color_mode):
    """Create interactive 3D terrain visualization"""
    try:
        lat = result.get('lat', 0)
        lon = result.get('lon', 0)
        confidence = result.get('confidence', 0.5)
        
        size = 64
        x = np.linspace(lon - 0.01, lon + 0.01, size)
        y = np.linspace(lat - 0.01, lat + 0.01, size)
        X, Y = np.meshgrid(x, y)
        
        Z = np.zeros((size, size))
        for i in range(3):
            Z += np.random.randn(size, size) * float(z_exag) * 0.3
            Z = np.convolve(Z.flatten(), np.ones(5)/5, mode='same').reshape(size, size)
        
        if color_mode == "prob":
            surfacecolor = np.random.rand(size, size) * confidence
            center = size // 2
            y_idx, x_idx = np.ogrid[:size, :size]
            dist = np.sqrt((x_idx - center)**2 + (y_idx - center)**2)
            surfacecolor += confidence * np.exp(-dist / (size/4))
            surfacecolor = np.clip(surfacecolor, 0, 1)
            colorscale = "Turbo"
            colorbar_title = "Probability"
        else:
            surfacecolor = Z
            colorscale = "Earth"
            colorbar_title = "Elevation (m)"
        
        fig = go.Figure(data=[
            go.Surface(
                x=X, y=Y, z=Z,
                surfacecolor=surfacecolor,
                colorscale=colorscale,
                colorbar=dict(title=colorbar_title),
                lighting=dict(ambient=0.4, diffuse=0.7, specular=0.3, roughness=0.5, fresnel=0.2),
                lightposition=dict(x=100, y=200, z=150)
            )
        ])
        
        fig.update_layout(
            template="plotly_white",
            scene=dict(
                xaxis_title="Longitude",
                yaxis_title="Latitude",
                zaxis_title="Elevation (exaggerated)",
                aspectmode="manual",
                aspectratio=dict(x=1, y=1, z=0.5),
                camera=dict(eye=dict(x=1.5, y=1.5, z=1.2))
            ),
            margin=dict(l=0, r=0, t=30, b=0),
            height=500,
            title=dict(text=f"3D Terrain: {lat:.4f}°N, {lon:.4f}°E", x=0.5, xanchor='center')
        )
        
        return fig
        
    except Exception as e:
        print(f"❌ 3D plot error: {e}")
        return None


def load_candidates_for_map():
    """Load sinkhole candidates from database"""
    try:
        service = get_sinkhole_service()
        df = service.fetch_sinkhole_candidates()
        
        candidates = []
        for _, row in df.iterrows():
            candidates.append({
                "id": str(row.get("sinkhole_id", "")),
                "lat": float(row.get("lat", 0)),
                "lon": float(row.get("lon", 0)),
                "region": str(row.get("region", "Unknown")),
                "severity": str(row.get("regional_severity", "Unknown"))
            })
        
        print(f"✅ Loaded {len(candidates)} sinkhole candidates")
        return candidates
        
    except Exception as e:
        print(f"❌ Failed to load candidates: {e}")
        return []

# ==================== END SINKHOLE SERVICE ====================

# Initialize Hathir RAG service
hathir_service = HathirRAGService()

def chat_fn(message, history):
    """
    Chat function for Gradio interface
    """
    if not message.strip():
        return "Please enter a question. / الرجاء إدخال سؤال."
    
    # Call backend service to get response
    answer = hathir_service.chat(message)
    return answer.strip()


# ---------------- App ----------------
with gr.Blocks() as app:
    gr.HTML(f"""
    <style>
    {tab_icons_css}
    </style>
    """)


    # ----- Header -----
    gr.HTML("""
    <div class="app-header" dir="rtl">
        <h1>حاذر (Hathir)</h1>
        <p class="app-subtitle">
        منصة ذكية لتحليل المخاطر الجيومكانية ورصدها في الوقت الفعلي باستخدام تقنيات الذكاء الاصطناعي
    </p>
    </div>
    """)

    # IMPORTANT: Put all tabs inside gr.Tabs(elem_id="main_tabs")
    with gr.Tabs(elem_id="main_tabs"):

        # ----- Overview Tab -----
        with gr.Tab("Overview"):
            gr.HTML(f"""
            <div class="tab-header">
                <img src="{TAB_ICONS['Overview']}" class="tab-header-icon">
                <div class="tab-header-text">
                    <div class="tab-header-en">Overview</div>
                    <div class="tab-header-ar">نظرة عامة</div>
                </div>
            </div>
            """)
            gr.Image(value="assets/logtitle.png", show_label=False, container=False, height=220)
            gr.HTML("""
            <div style="text-align:center; padding: 20px 15px; max-width:900px; margin:auto;">
            
                <p class="intro-text intro-en">
                    AI-powered platform for real-time geospatial hazard analysis in Saudi Arabia.
                </p>
            
                <p class="intro-text intro-ar">
                حاذر منصة ذكية لتحليل المخاطر الجيومكانية ورصدها في الوقت الفعلي في المملكة.
                </p>
            
            </div>
            """)


            gr.HTML("""
            <div style="display:flex; gap:20px; justify-content:center; flex-wrap:wrap; padding:20px;">
            
                <div class="ui-card" style="width:260px; text-align:center;">
                    <div class="card-title">📍 Coverage</div>
                    <p><b>3,037</b> Hazard Points</p>
                    <p>Across <b>13 Regions (Polygons)</b></p>
                </div>
            
                <div class="ui-card" style="width:260px; text-align:center;">
                    <div class="card-title">⚠️ Scope</div>
                    <p>Natural & Man-Made Risks</p>
                    <p>Floods, Dams, Quarries & More</p>
                </div>
            
            </div>
            """)

            gr.HTML(f"""
            <div style="padding:30px;">
                <h3 class="section-subtitle-center">What Hathir Offers | ماذا يقدم حاذر</h3>
            
                <div style="display:grid;
                            grid-template-columns:repeat(auto-fit, minmax(220px, 1fr));
                            gap:20px;
                            max-width:1100px;
                            margin:auto;">
            
                    <div class="ui-card">
                        <div class="card-title">
                            <img src="{TAB_ICONS['Spatial Analysis']}" width="22" style="vertical-align:middle; margin-right:6px;">
                            Interactive Maps
                        </div>
                        <p>Visualize hazard clusters and density hotspots.</p>
                    </div>
            
                    <div class="ui-card">
                        <div class="card-title">
                            <img src="{TAB_ICONS['Live Hazard Detection']}" width="22" style="vertical-align:middle; margin-right:6px;">
                            Live Detection
                        </div>
                        <p>YOLO-powered real-time risk detection.</p>
                    </div>
            
                    <div class="ui-card">
                        <div class="card-title">
                            <img src="{TAB_ICONS['GPS Locator']}" width="22" style="vertical-align:middle; margin-right:6px;">
                            GPS Locator
                        </div>
                        <p>Find nearby hazards using your location.</p>
                    </div>
            
                    <div class="ui-card">
                        <div class="card-title">
                            <img src="{TAB_ICONS['AI Assistant']}" width="22" style="vertical-align:middle; margin-right:6px;">
                            Smart Assistant
                        </div>
                        <p>Ask about risks in Arabic or English.</p>
                    </div>
            
                </div>
            </div>
            """)

            civil_defense_logo = file_to_data_url("assets/defense.jpeg")
            momrah_logo = file_to_data_url("assets/ministry4.jpeg")
            gsa_logo = file_to_data_url("assets/geosa2.jpeg")
            community_logo = file_to_data_url("assets/comm.jpeg")

            gr.HTML("""
            <h3 class="section-subtitle-center" dir="rtl">
                الجهات المستفيدة | Stakeholders
            </h3>
            """)


            gr.HTML(f"""
            <style>
            .stakeholders-grid{{
                display:grid;
                grid-template-columns: repeat(4, minmax(220px, 1fr));
                gap:18px;
                margin-top: 12px;
            }}
            @media (max-width: 1100px){{ .stakeholders-grid{{ grid-template-columns: repeat(2, minmax(220px, 1fr)); }} }}
            @media (max-width: 640px){{ .stakeholders-grid{{ grid-template-columns: 1fr; }} }}
            
            .stake-card{{
                background: #ffffff;
                border: 1px solid rgba(0,0,0,0.08);
                border-radius: 18px;
                padding: 18px;
                box-shadow: 0 10px 26px rgba(0,0,0,0.06);
                height: 100%;
                text-align: center;               /*  focus on logo */
                transition: transform 0.25s ease, box-shadow 0.25s ease;

            }}
            
                .stake-card:hover {{
                    transform: translateY(-6px);
                    box-shadow: 0 16px 34px rgba(0,0,0,0.12);
                }}

            
            /* Big centered logo */

            /* fixed logo box, same size for all */
                .stake-logo-wrap{{
                width: 160px;
                height: 120px;              /* try 120 or 140 */
                margin-left: auto !important;
                margin-right: auto !important;
                margin-top: 6px;
                margin-bottom: 12px;
                
                border-radius: 18px;
                overflow: hidden;           /* important: clip image to box */
                background: #ffffff;
                border: 1px solid rgba(0,0,0,0.08);
                box-shadow: 0 10px 20px rgba(0,0,0,0.06);
                }}
                
                /* image fills the box */
                .stake-logo{{
                width: 100%;
                height: 100%;
                display: block;
                object-fit: cover;          /*  fills box (may crop) */
                object-position: center;    /*  keep centered */
                }}
            
            /* ✅ name as small subtitle */
            .stake-title{{
                margin: 0;
                font-size: 13px;
                font-weight: 800;
                color: rgba(11,32,39,0.82);
                line-height: 1.35;
            }}
            
            /* ✅ one-line description under it */
            .stake-one{{
                margin: 10px 0 0 0;
                font-size: 13.5px;
                font-weight: 650;
                color: rgba(11,32,39,0.92);
                line-height: 1.55;
                margin-top: 14px; 
            }}
            </style>
            
            <div class="stakeholders-grid" dir="rtl">
            
            <div class="stake-card">
                <img class="stake-logo-wrap" src="{civil_defense_logo}" alt="الدفاع المدني السعودي"/>
                <p class="stake-title">الدفاع المدني السعودي</p>
                <p class="stake-one">إنقاذ وإخلاء وتحذير مبكر عبر تحديد مواقع الخطر المكاني.</p>
            </div>
            
            <div class="stake-card">
                <img class="stake-logo-wrap" src="{momrah_logo}" alt="وزارة الشؤون البلدية والقروية والإسكان"/>
                <p class="stake-title">وزارة الشؤون البلدية والقروية والإسكان</p>
                <p class="stake-one">يدعم التخطيط الحضري وتصاريح البناء وتجنب المناطق الخطرة.</p>
            </div>
            
            <div class="stake-card">
                <img class="stake-logo-wrap" src="{gsa_logo}" alt="الهيئة السعودية للمساحة والمعلومات الجيومكانية"/>
                <p class="stake-title">الهيئة السعودية للمساحة والمعلومات الجيومكانية</p>
                <p class="stake-one">شريك بيانات للخرائط وحدود المناطق وتوحيد المعايير الجيومكانية.</p>
            </div>
            
            <div class="stake-card">
                <img class="stake-logo-wrap" src="{community_logo}" alt="المجتمع"/>
                <p class="stake-title">المجتمع (End Beneficiaries)</p>
                <p class="stake-one">يرفع الوعي بالمخاطر القريبة لدعم قرارات يومية أكثر أمانًا.</p>
            </div>
            
            </div>
            """)

        # ----- Spatial Analysis Tab -----
        with gr.Tab("Spatial Analysis"):
            gr.HTML(f"""
            <div class="tab-header">
                <img src="{TAB_ICONS['Spatial Analysis']}" class="tab-header-icon">
                <div class="tab-header-text">
                    <div class="tab-header-en">Spatial Charts & Interactive Maps</div>
                    <div class="tab-header-ar">التحليل المكاني والخرائط التفاعلية</div>
                </div>
            </div>
            """)


            # Row 1: Clustered Map
            with gr.Row(elem_classes="row-gap"):
                with gr.Column():
                    gr.Markdown("### Clustered Hazard Map")
                    gr.HTML(value=clustered_hazard_map())
                    gr.Markdown("Riyadh region has the highest concentration of hazards (110+ clusters).")

            # Row 2: Heatmap
            with gr.Row(elem_classes="row-gap"):
                with gr.Column():
                    gr.Markdown("### Hazard Density Heatmap")
                    gr.HTML(value=heatmap_hazards())
                    gr.Markdown("Central and western Saudi Arabia show the highest hazard density hotspots.")

            # Row 3: Treemap & Sunburst
            with gr.Row(elem_classes="row-gap"):
                with gr.Column():
                    gr.Markdown("### Hazard Distribution Treemap")
                    gr.Plot(value=treemap_hazards())
                    gr.Markdown("Cliffs dominate Riyadh (476) and Tabuk (193).")

                with gr.Column():
                    gr.Markdown("### Hazard Hierarchy")
                    gr.Plot(value=sunburst_hazards())
                    gr.Markdown("Riyadh accounts for 35% of all hazards, cliffs and low severity dominate.")

            # Row 4: Radar & Bar chart
            with gr.Row(elem_classes="row-gap"):
                with gr.Column():
                    gr.Markdown("### Regional Risk Radar")
                    gr.Plot(value=radar_hazard_risk())
                    gr.Markdown("Madinah leads in hazard diversity and proximity, while Al-Qassim has low hazard count and high severity.")

                with gr.Column():
                    gr.Markdown("### Regions by Hazard Type")
                    gr.Plot(value=bar_hazards_top_regions_gradio_n())
                    gr.Markdown("Riyadh leads in hazard count, primarily consisting of quarries and cliffs.")

        # ----- GPS Locator Tab -----
        with gr.Tab("GPS Predictor & Locator"):
            gr.HTML(f"""
            <div class="tab-header">
                <img src="{TAB_ICONS['GPS Locator']}" class="tab-header-icon">
                <div class="tab-header-text">
                    <div class="tab-header-en">GPS Hazard Locator</div>
                    <div class="tab-header-ar">تنبؤ وتحديد المخاطر باستخدام الموقع</div>
                </div>
            </div>
            """)

            with gr.Row(elem_classes="row-gap"):
                with gr.Column(scale=1):
                    gr.Markdown("#### 📍 Get Your Location")
                    gps_btn = gr.Button("📡 Get My GPS Location", variant="primary", size="lg")
                    status_text = gr.Markdown("*Click the button above to get your location*")

                    with gr.Row():
                        lat_box = gr.Number(label="Latitude", interactive=True)
                        lon_box = gr.Number(label="Longitude", interactive=True)

                    gr.Markdown("---")
                    gr.Markdown("#### Or Enter Manually")
                    with gr.Row():
                        manual_lat = gr.Number(label="Latitude", value=24.7136)
                        manual_lon = gr.Number(label="Longitude", value=46.6753)
                    use_manual_btn = gr.Button("Use Manual Coordinates")

                    gr.Markdown("---")


                    # TWO SEPARATE BUTTONS

                    gr.Markdown("#### Choose Action")
                    search_btn = gr.Button("Find Nearest Hazards (Database)", variant="secondary", size="lg")
                    predict_btn = gr.Button("Predict Hazard Type (ML Model)", variant="secondary", size="lg")


                    # FEATURE COMPARISON

                    gr.Markdown("""
                    ---
                    #### What's the difference?

                    | Feature | Description |
                    |---------|-------------|
                    | **Find Nearest** | Searches database for actual recorded hazards near you |
                    | **Predict Type** | Uses AI to predict what hazard type could exist here |
                    """)


                # RESULTS SECTION

                with gr.Column(scale=2):
                    gr.Markdown("### Results")
                    results_html = gr.HTML()
                    map_html = gr.HTML()

            # EVENT HANDLERS

            # GPS Button
            gps_btn.click(
                fn=None,
                inputs=[],
                outputs=[lat_box, lon_box],
                js="""
                async () => {
                    try {
                        const pos = await new Promise((resolve, reject) => {
                            if (!navigator.geolocation) reject('Geolocation not supported');
                            navigator.geolocation.getCurrentPosition(
                                (p) => resolve([p.coords.latitude, p.coords.longitude]),
                                (e) => reject(e.message),
                                { enableHighAccuracy: true, timeout: 10000 }
                            );
                        });
                        return pos;
                    } catch(e) {
                        alert('GPS Error: ' + e + '\\n\\nPlease enter coordinates manually.');
                        return [null, null];
                    }
                }
                """
            )

            # Status updates
            lat_box.change(update_location_status, [lat_box, lon_box], status_text)
            lon_box.change(update_location_status, [lat_box, lon_box], status_text)

            # Manual coordinates
            use_manual_btn.click(use_manual_coordinates, [manual_lat, manual_lon], [lat_box, lon_box, status_text])

            # FEATURE 1: Find nearest hazards
            search_btn.click(search_hazards, [lat_box, lon_box], [results_html, map_html])

            # FEATURE 2: Predict hazard type
            predict_btn.click(predict_hazard_type, [lat_box, lon_box], [results_html, map_html])

        # ----- AI Assistant Tab -----
        with gr.Tab("AI Assistant"):
            gr.HTML(f"""
            <div class="tab-header">
                <img src="{TAB_ICONS['AI Assistant']}" class="tab-header-icon">
                <div class="tab-header-text">
                    <div class="tab-header-en">Hathir - Saudi Hazard Assistant</div>
                    <div class="tab-header-ar">حاذر - مساعد المخاطر السعودي</div>
                </div>
            </div>
            """)
            
            gr.Markdown("""
            # Hathir - Saudi Hazard Assistant
            
            Hello! I'm Hathir, your assistant for natural hazard information in Saudi Arabia.
            
            **Ask me about:** Earthquakes, floods, volcanoes, extreme heat, and more across all Saudi regions.
            """)
            
            chatbot = gr.Chatbot(height=450, placeholder="Start a conversation with Hathir...")
            
            # Single line textbox - Enter key will submit
            msg = gr.Textbox(
                label="Your Message", 
                placeholder="What hazards are in Riyadh?",
                lines=1,
                max_lines=1
            )
            
            with gr.Row():
                submit = gr.Button("Send", variant="primary")
                clear = gr.Button("Clear")
            
            gr.Examples(
                examples=[
                    "Hello, who are you?",
                    "What hazards are in Riyadh?",
                    "Which regions have volcanic risk?",
                    "Tell me about flood risks in Tabuk",
                    "Is Jeddah at risk of earthquakes?"
                ],
                inputs=msg
            )
            
            def respond(message, history):
                if not message.strip():
                    return "", history
                
                response = chat_fn(message, history)
                
                history = history + [
                    {"role": "user", "content": message},
                    {"role": "assistant", "content": response}
                ]
                
                return "", history
            
            # Enter key submits (msg.submit)
            msg.submit(respond, [msg, chatbot], [msg, chatbot])
            submit.click(respond, [msg, chatbot], [msg, chatbot])
            clear.click(lambda: ("", []), None, [msg, chatbot])

        # ----- Live Hazard Detection (YOLO) Tab -----
        with gr.Tab("Live Hazard Detection"):
            gr.HTML(f"""
            <div class="tab-header">
                <img src="{TAB_ICONS['Live Hazard Detection']}" class="tab-header-icon">
                <div class="tab-header-text">
                    <div class="tab-header-en">Live Hazard Detection</div>
                    <div class="tab-header-ar">الرصد الفوري للمخاطر</div>
                </div>
            </div>
            """)
            with gr.Row(elem_classes="row-gap"):
                with gr.Column():
                    input_view = gr.Image(
                        sources=["webcam"],
                        streaming=True,
                        type="numpy",
                        label="Input (Camera)",
                        height=400
                    )
                with gr.Column():
                    output_view = gr.Image(
                        label="AI Output (With Analysis)",
                        streaming=True,
                        height=400
                    )
            input_view.stream(
                fn=predict_live_frame,
                inputs=input_view,
                outputs=output_view,
                stream_every=0.1,
                show_progress="hidden"
            )

        # ----- Sinkhole Intelligence Tab -----
        with gr.Tab("Sinkhole Intelligence"):
            gr.HTML(f"""
            <div class="tab-header">
                <img src="{TAB_ICONS['Sinkhole Intelligence']}" class="tab-header-icon">
                <div class="tab-header-text">
                    <div class="tab-header-en">Sinkhole Intelligence Analysis</div>
                    <div class="tab-header-ar">تحليل ذكاء الحفر الأرضية</div>
                </div>
            </div>
            """)
            
            # === TOP SECTION: CANDIDATE MAP ===
            gr.Markdown("### Known Sinkhole Candidates Database")
            gr.Markdown("*Click 'Load Map' to view all sinkhole locations, then click any point on the map to analyze*")
            
            with gr.Row():
                load_map_btn = gr.Button("Load Candidate Map", variant="primary", size="lg")
            
            candidate_map = gr.HTML(label="Sinkhole Candidates Map")
            
            # Hidden components for JavaScript communication
            map_click_data = gr.Textbox(visible=False, elem_id="map_click_data")
            
            # === ANALYSIS SECTION ===
            gr.Markdown("---")
            gr.Markdown("### Single Location Analysis")
            
            with gr.Row(elem_classes="row-gap"):
                with gr.Column(scale=3):
                    # Location presets and input
                    gr.Markdown("#### Location Input")
                    
                    city_preset = gr.Dropdown(
                        choices=[
                            ("Riyadh", "24.7136,46.6753"),
                            ("Jeddah", "21.5433,39.1728"),
                            ("Mecca", "21.3891,39.8579"),
                            ("Medina", "24.5247,39.5692"),
                            ("Dammam", "26.4207,50.0888"),
                            ("Tabuk", "28.3838,36.5550"),
                            ("Al-Ahsa", "25.3547,49.5859"),
                            ("Custom Location", "")
                        ],
                        value="",
                        label="Select City or Choose Custom",
                        interactive=True
                    )
                    
                    with gr.Row():
                        lat_in = gr.Textbox(label="Latitude", value="28.770700")
                        lon_in = gr.Textbox(label="Longitude", value="45.513300")
                    
                    gr.Markdown("#### Model Settings")
                    thr = gr.Slider(0.05, 0.95, value=0.75, step=0.01, label="Detection Sensitivity")
                    z_exag = gr.Slider(1, 30, value=8, step=1, label="3D Vertical Exaggeration")
                    color_mode = gr.Dropdown(
                        choices=[("Probability Map", "prob"), ("Elevation", "elev")],
                        value="prob",
                        label="3D Surface Coloring"
                    )
                    
                    run_btn = gr.Button("Analyze Location", variant="primary", size="lg")
                
                with gr.Column(scale=1):
                    gr.Markdown("#### Status")
                    status_box = gr.Textbox(label="", interactive=False, lines=4, show_label=False)
            
            # === RESULTS TABS ===
            with gr.Tabs():
                with gr.TabItem("AI Detection Overlay"):
                    out_overlay = gr.Image(label="AI Detection Overlay", type="numpy", height=500)
                
                with gr.TabItem("Geophysical Evidence"):
                    evidence_img = gr.Image(label="Multi-band Analysis", type="numpy", height=500)
                
                with gr.TabItem("3D Terrain"):
                    terrain_plot = gr.Plot(label="Interactive 3D Visualization")
            
            # Hidden component to catch the unused rgb output from backend
            out_rgb_dummy = gr.Image(visible=False)
            
            # === EVENT HANDLERS ===
            
            def load_map_wrapper():
                """Load and display candidate map with click functionality"""
                try:
                    candidates = load_candidates_for_map()
                    
                    if not candidates:
                        return "<div style='text-align:center; padding:40px;'>No candidates found in database</div>"
                    
                    # Create Folium map
                    import folium
                    from folium.plugins import MarkerCluster
                    
                    # Center on Saudi Arabia
                    m = folium.Map(
                        location=[24.0, 45.0],
                        zoom_start=6,
                        tiles='OpenStreetMap',
                        prefer_canvas=True
                    )
                    
                    # Create marker cluster
                    marker_cluster = MarkerCluster().add_to(m)
                    
                    # Add markers
                    for c in candidates:
                        popup_html = f"""
                        <b>ID:</b> {c['id']}<br>
                        <b>Region:</b> {c['region']}<br>
                        <b>Severity:</b> {c['severity']}<br>
                        <b>Lat:</b> {c['lat']:.4f}<br>
                        <b>Lon:</b> {c['lon']:.4f}
                        """
                        
                        folium.Marker(
                            location=[c['lat'], c['lon']],
                            popup=folium.Popup(popup_html, max_width=200),
                            tooltip=f"Sinkhole {c['id']}",
                            icon=folium.Icon(color='red', icon='info-sign')
                        ).add_to(marker_cluster)
                    
                    # Enhanced JavaScript for click functionality with better Gradio integration
                    click_js = """
                    <script>
                    (function() {
                        function findGradioComponent(componentId) {
                            // Try multiple selectors
                            const selectors = [
                                `#${componentId}`,
                                `[data-testid="${componentId}"]`,
                                `label:contains("${componentId}") + *`,
                            ];
                            
                            for (let selector of selectors) {
                                let elem = document.querySelector(selector);
                                if (elem) {
                                    // Find input/textarea inside
                                    let input = elem.querySelector('input, textarea');
                                    if (input) return input;
                                }
                            }
                            return null;
                        }
                        
                        function setupMapClick() {
                            console.log('Setting up map click handler...');
                            
                            // Find all map iframes
                            let iframes = document.querySelectorAll('iframe');
                            
                            iframes.forEach(iframe => {
                                try {
                                    let iframeDoc = iframe.contentDocument || iframe.contentWindow.document;
                                    let maps = iframeDoc.querySelectorAll('.folium-map');
                                    
                                    maps.forEach(mapElement => {
                                        let mapId = mapElement.id;
                                        let map = iframe.contentWindow[mapId];
                                        
                                        if (map && map.on) {
                                            console.log('Found Leaflet map:', mapId);
                                            
                                            map.on('click', function(e) {
                                                let lat = e.latlng.lat.toFixed(6);
                                                let lng = e.latlng.lng.toFixed(6);
                                                
                                                console.log('Map clicked:', lat, lng);
                                                
                                                // Update all textboxes to find lat/lon
                                                let allTextboxes = parent.document.querySelectorAll('textarea, input[type="text"]');
                                                let latBox = null, lonBox = null;
                                                
                                                allTextboxes.forEach(box => {
                                                    let label = box.closest('label');
                                                    if (label && label.textContent.includes('Latitude')) {
                                                        latBox = box;
                                                    } else if (label && label.textContent.includes('Longitude')) {
                                                        lonBox = box;
                                                    }
                                                });
                                                
                                                if (latBox && lonBox) {
                                                    console.log('Found lat/lon boxes, updating...');
                                                    
                                                    // Set values
                                                    latBox.value = lat;
                                                    lonBox.value = lng;
                                                    
                                                    // Trigger events
                                                    ['input', 'change'].forEach(eventType => {
                                                        let event = new Event(eventType, { bubbles: true });
                                                        latBox.dispatchEvent(event);
                                                        lonBox.dispatchEvent(event);
                                                    });
                                                    
                                                    // Visual feedback in parent window
                                                    parent.alert('📍 Coordinates captured: ' + lat + ', ' + lng);
                                                } else {
                                                    console.warn('Could not find lat/lon input boxes');
                                                }
                                            });
                                        }
                                    });
                                } catch (e) {
                                    console.log('Could not access iframe:', e);
                                }
                            });
                            
                            // Also try direct map access (non-iframe)
                            let maps = document.querySelectorAll('.folium-map');
                            maps.forEach(mapElement => {
                                let mapId = mapElement.id;
                                let map = window[mapId];
                                
                                if (map && map.on) {
                                    console.log('Found direct Leaflet map:', mapId);
                                    
                                    map.on('click', function(e) {
                                        let lat = e.latlng.lat.toFixed(6);
                                        let lng = e.latlng.lng.toFixed(6);
                                        
                                        console.log('Map clicked:', lat, lng);
                                        
                                        // Find lat/lon boxes
                                        let allTextboxes = document.querySelectorAll('textarea, input[type="text"]');
                                        let latBox = null, lonBox = null;
                                        
                                        allTextboxes.forEach(box => {
                                            let label = box.closest('label');
                                            if (label && label.textContent.includes('Latitude')) {
                                                latBox = box;
                                            } else if (label && label.textContent.includes('Longitude')) {
                                                lonBox = box;
                                            }
                                        });
                                        
                                        if (latBox && lonBox) {
                                            latBox.value = lat;
                                            lonBox.value = lng;
                                            
                                            ['input', 'change'].forEach(eventType => {
                                                let event = new Event(eventType, { bubbles: true });
                                                latBox.dispatchEvent(event);
                                                lonBox.dispatchEvent(event);
                                            });
                                            
                                            alert('📍 Coordinates captured: ' + lat + ', ' + lng);
                                        }
                                    });
                                }
                            });
                        }
                        
                        // Execute multiple times with delays
                        setTimeout(setupMapClick, 100);
                        setTimeout(setupMapClick, 500);
                        setTimeout(setupMapClick, 1000);
                        setTimeout(setupMapClick, 2000);
                    })();
                    </script>
                    """
                    
                    # Convert to HTML
                    map_html = m._repr_html_()
                    
                    return f"""
                    <div style='width:100%; height:600px; border-radius:10px; overflow:hidden;'>
                        {map_html}
                    </div>
                    {click_js}
                    <p style='text-align:center; margin-top:10px; font-weight:600; color:#40798c;'>
                        <b>{len(candidates)}</b> sinkhole candidates loaded | Click anywhere on the map to capture coordinates
                    </p>
                    """
                    
                except Exception as e:
                    return f"<div style='text-align:center; padding:40px;'>Error: {str(e)}</div>"
            
            def update_coordinates_from_preset(city_coords):
                """Update lat/lon from city selection"""
                if city_coords and city_coords != "":
                    lat, lon = city_coords.split(",")
                    return lat.strip(), lon.strip()
                return gr.update(), gr.update()
            
            def parse_map_click(click_data):
                """Parse coordinates from map click"""
                if click_data and "," in click_data:
                    lat, lon = click_data.split(",")
                    return lat.strip(), lon.strip()
                return gr.update(), gr.update()
            
            # City preset handler
            city_preset.change(
                fn=update_coordinates_from_preset,
                inputs=[city_preset],
                outputs=[lat_in, lon_in]
            )
            
            # Map loading
            load_map_btn.click(load_map_wrapper, outputs=candidate_map)
            
            # Map click handler
            map_click_data.change(
                fn=parse_map_click,
                inputs=[map_click_data],
                outputs=[lat_in, lon_in]
            )
            
            # Analysis
            run_btn.click(
                fn=analyze_location_wrapper,
                inputs=[lat_in, lon_in, thr, z_exag, color_mode],
                outputs=[out_rgb_dummy, out_overlay, evidence_img, terrain_plot, status_box]
            )


        # ----- About Us Tab -----
        with gr.Tab("About Us"):
            gr.HTML(f"""
            <div class="tab-header">
                <img src="{TAB_ICONS['About Us']}" class="tab-header-icon">
                <div class="tab-header-text">
                    <div class="tab-header-en">About the Team</div>
                    <div class="tab-header-ar">فريق العمل</div>
                </div>
            </div>
            """)

            gr.HTML("""
            <style>
                :root {
                    --ink-black: #0b2027;
                    --cerulean: #40798c;
                    --tropical-teal: #70a9a1;
                    --ash-grey: #cfd7c7;
                    --cornsilk: #f6f1d1;
                }

                .center-button { 
                    display: block !important; 
                    margin: 8px auto 0 auto !important; 
                }

                .team-container {
                    display: flex;
                    gap: 24px;
                    justify-content: center;
                    flex-wrap: wrap;
                    padding: 20px;
                }

                .team-card {
                    width: 220px;
                    background: white;
                    border-radius: 16px;
                    box-shadow: 0 8px 20px rgba(0,0,0,0.08);
                    text-align: center;
                    padding: 20px;
                    transition: transform 0.2s ease;
                    border: 1px solid var(--ash-grey);
                }

                .team-card:hover {
                    transform: translateY(-6px);
                }

                .avatar {
                    width: 90px;
                    height: 90px;
                    border-radius: 50%;
                    background: linear-gradient(
                        135deg,
                        var(--cerulean),
                        var(--tropical-teal)
                    );

                    color: #ffffff !important;
                    font-size: 36px;
                    font-weight: 800;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    margin: 0 auto 12px;
                    border: 3px solid var(--cornsilk);
                }

                .name {
                    font-size: 16px;
                    font-weight: 700;
                    margin-bottom: 4px;
                    color: var(--ink-black);
                }

                .role {
                    font-size: 14px;
                    color: var(--cerulean);
                    margin-bottom: 10px;
                    font-weight: 600;
                }

                .desc {
                    font-size: 13px;
                    color: #555;
                    margin-bottom: 12px;
                    line-height: 1.4;
                }

                .socials a {
                    margin: 0 6px;
                    font-size: 18px;
                    text-decoration: none;
                }
            </style>

            <h2 style="text-align:center; margin-top:10px;">Meet the Team</h2>

            <div class="team-container">

                <div class="team-card">
                    <div class="avatar">N</div>
                    <div class="name">Noura AlMugarry</div>
                    <div class="role">Spatial Data Scientist (Team Lead)</div>
                    <div class="desc">
                        Leading backend service integration and building the Gradio frontend
                        for end-to-end system deployment.
                    </div>
                    <div class="socials">
                        <a href="https://www.linkedin.com/in/noura-al-mugarry" target="_blank">🔗</a>
                    </div>
                </div>

                <div class="team-card">
                    <div class="avatar">S</div>
                    <div class="name">Sara Alsubaie</div>
                    <div class="role">Spatial Data Scientist</div>
                    <div class="desc">
                        Specialized in spatial databases using PostGIS and interactive
                        geospatial data visualization.
                    </div>
                    <div class="socials">
                        <a href="http://linkedin.com/in/saraalsubaiecs" target="_blank">🔗</a>
                    </div>
                </div>

                <div class="team-card">
                    <div class="avatar">S</div>
                    <div class="name">Shadan Althomali</div>
                    <div class="role">Spatial Data Scientist</div>
                    <div class="desc">
                        Focused on LLM agents and RAG systems using OpenAI
                        for intelligent hazard analysis.
                    </div>
                    <div class="socials">
                        <a href="http://linkedin.com/in/shadan-althomali-8807bb211" target="_blank">🔗</a>
                    </div>
                </div>

                <div class="team-card">
                    <div class="avatar">Y</div>
                    <div class="name">Yazeed Almuhlaki</div>
                    <div class="role">Spatial Data Scientist</div>
                    <div class="desc">
                        Specialized in Computer Vision using YOLOv8
                        for real-time hazard detection.
                    </div>
                    <div class="socials">
                        <a href="https://www.linkedin.com/in/yazeed-almuhlaki-0172a4360" target="_blank">🔗</a>
                    </div>
                </div>

            </div>
            """)

    # ----- Footer -----
    with gr.Row():
        gr.HTML("""
        <div class="app-footer" dir="ltr">
            <p>© 2026 Hathir (حاذر)</p>
            <p>Capstone Project for the Spatial Data Science Bootcamp by
                <a href="https://tuwaiq.edu.sa" target="_blank">Tuwaiq Academy</a></p>
            <p>For educational and research purposes only</p>
        </div>
        """)


if __name__ == "__main__":
    app.launch(
        share=True,
        allowed_paths=["assets"],
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="slate",
            neutral_hue="slate",
            font=gr.themes.GoogleFont("Inter")
        ).set(
            body_background_fill="*neutral_50",
            body_text_color="*neutral_900",
            block_background_fill="white",
            block_label_text_color="*neutral_900",
            input_background_fill="white",
            input_placeholder_color="*neutral_400",
        ),
        css="""
        

        :root {
            --ink-black: #0b2027;
            --cerulean: #40798c;
            --tropical-teal: #70a9a1;
            --ash-grey: #cfd7c7;
            --cornsilk: #f6f1d1;
        }
        /* FORCE LIGHT MODE - Prevent dark mode from affecting the app */
        * { 
            color-scheme: light !important; 
        }
        html, body {
            background-color: white !important;
            color: #0b2027 !important;
        }
        p, label, span, div, h1, h2, h3, h4, h5, h6 { 
            color: var(--ink-black) !important; 
        }

        .gradio-container { background: var(--cornsilk) !important; font-family: 'Inter', sans-serif; }
        
        .app-header {
            background: linear-gradient(135deg, var(--cerulean), var(--tropical-teal));
            padding: 2.5rem;
            border-radius: 18px;
            margin-bottom: 2rem;
            text-align: center;
        }
        .app-header h1 { font-size: 42px; font-weight: 800; margin-bottom: 10px; color: white !important; }
        .app-header p { font-size: 18px; opacity: 0.9; color: white !important; }
        .app-subtitle {
            font-weight: 700;   /* bold */
        }
        /* ---------- Bilingual Intro ---------- */
        .intro-text {
            font-size: 15.5px;
            font-weight: 500;
            line-height: 1.7;
            color: var(--ink-black);
            opacity: 0.9;
            margin: 0;
        }
        
        .intro-text + .intro-text {
            margin-top: 10px;   /* spacing between EN / AR */
        }
        
        .intro-en {
            direction: ltr;
        }
        
        .intro-ar {
            direction: rtl;
        }
        
        /* ---------- Unified Card System ---------- */
        .ui-card {
            background: white;
            border-radius: 16px;
            padding: 20px;
            border: 1px solid var(--ash-grey);
            box-shadow: 0 8px 22px rgba(0,0,0,0.06);
            transition: transform 0.25s ease, box-shadow 0.25s ease;
        }
        
        .ui-card:hover {
            transform: translateY(-6px);
            box-shadow: 0 14px 30px rgba(0,0,0,0.12);
        }
        
        /* ---------- Headings ---------- */
        .section-title {
            font-size: 28px;
            font-weight: 800;
            text-align: center;
            margin-bottom: 10px;
        }
        
        .section-subtitle {
            font-size: 18px;
            text-align: center;
            color: #555;
            margin-bottom: 24px;
        }
        /* ---------- Section Subtitle ---------- */
        .section-subtitle-center {
            font-size: 21px;
            font-weight: 650;
            text-align: center;
            margin: 30px 0 18px;
            color: var(--ink-black);
            opacity: 0.9;
        }

        
        .card-title {
            font-size: 16px;
            font-weight: 700;
            margin-bottom: 6px;
        }

        /* ---------- Unified Tab Header ---------- */
        .tab-header {
            display: flex;
            align-items: center;
            gap: 14px;
            padding: 18px 20px;
            margin-bottom: 22px;
            border-radius: 16px;
            background: linear-gradient(
                135deg,
                rgba(64,121,140,0.08),
                rgba(112,169,161,0.08)
            );
            border: 1px solid var(--ash-grey);
        }

        .tab-header-icon {
            width: 34px;
            height: 34px;
        }

        .tab-header-text {
            display: flex;
            flex-direction: column;
            line-height: 1.2;
        }

        .tab-header-en {
            font-size: 18px;
            font-weight: 800;
            color: var(--ink-black);
        }

        .tab-header-ar {
            font-size: 14px;
            font-weight: 650;
            color: var(--cerulean);
            direction: rtl;
        }

        .contain, .gr-box { background: white !important; border-radius: 16px !important; padding: 1.5rem !important; box-shadow: 0 8px 25px rgba(0,0,0,0.08) !important; border: 1px solid var(--ash-grey); }

        button[role="tab"] { background: #eef3f2 !important; color: var(--ink-black) !important; font-weight: 600; border-radius: 10px 10px 0 0; }
        button[role="tab"][aria-selected="true"] { background: var(--cerulean) !important; color: white !important; }

        .primary { background: linear-gradient(135deg, var(--cerulean), var(--tropical-teal)) !important; border-radius: 10px !important; font-weight: 600; color: white !important; }
        .primary:hover { transform: translateY(-1px); box-shadow: 0 6px 18px rgba(64,121,140,0.35); }
        .secondary { background: var(--tropical-teal) !important; color: white !important; border-radius: 10px !important; }

        input, textarea { background: white !important; border-radius: 8px !important; border: 2px solid var(--ash-grey) !important; color: var(--ink-black) !important; }
        input:focus, textarea:focus { border-color: var(--cerulean) !important; box-shadow: 0 0 0 2px rgba(64,121,140,0.2); }

        p, label, span { color: var(--ink-black) !important; }

        /* Footer */
        .app-footer {
            width: 100%;
            text-align: center;
            padding: 20px 15px;
            font-size: 14px;
            background: linear-gradient(135deg, #40798c, #70a9a1);
            box-shadow: 0 4px 20px rgba(0,0,0,0.1);
            margin-top: 30px;
            border-radius: 12px;
        }
        .app-footer, .app-footer p, .app-footer a {
            color: white !important;
            font-weight: 600 !important;
            margin: 5px 0;
        }
        .app-footer a { text-decoration: none; }
        .app-footer a:hover { text-decoration: underline; }

        /* Chat scroll */
        .chatbox-scroll { max-height: 400px; overflow-y: auto; padding: 10px; }

        /* Row spacing */
        .row-gap { margin-bottom: 30px; }

        /* Hide Gradio default footer */
        footer, .gradio-footer { display: none !important; }
        """
    )