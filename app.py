import streamlit as st
import cv2
import numpy as np
import os

# ─── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Agriculture | Crop & Weed Segmentation",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Global CSS / Animations ───────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@400;500;700&display=swap');

/* ── Reset & Root ── */
*, *::before, *::after { box-sizing: border-box; }

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Animated gradient background ── */
.stApp {
    background: linear-gradient(135deg, #020c06 0%, #041a0a 25%, #061e0d 50%, #031508 75%, #020c06 100%);
    background-size: 400% 400%;
    animation: bgShift 18s ease infinite;
    min-height: 100vh;
}
@keyframes bgShift {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

/* ── Floating leaf particles ── */
.particles { position: fixed; top: 0; left: 0; width: 100%; height: 100%; pointer-events: none; z-index: 0; overflow: hidden; }
.particle {
    position: absolute;
    width: 6px; height: 6px;
    border-radius: 50% 0 50% 0;
    background: rgba(52, 211, 153, 0.12);
    animation: floatUp linear infinite;
}
@keyframes floatUp {
    0%   { transform: translateY(110vh) rotate(0deg)   scale(1);   opacity: 0; }
    10%  { opacity: 1; }
    90%  { opacity: 0.6; }
    100% { transform: translateY(-10vh) rotate(720deg) scale(0.3); opacity: 0; }
}

/* ── Sidebar styling ── */
[data-testid="stSidebar"] {
    background: rgba(4, 24, 10, 0.85) !important;
    border-right: 1px solid rgba(52, 211, 153, 0.15) !important;
    backdrop-filter: blur(20px) !important;
}
[data-testid="stSidebar"] * { color: #d1fae5 !important; }
[data-testid="stSidebar"] .stSlider > div { color: #6ee7b7 !important; }

/* ── Hero section ── */
.hero-section {
    text-align: center;
    padding: 48px 24px 36px;
    animation: fadeInDown 0.9s ease both;
}
@keyframes fadeInDown {
    from { opacity: 0; transform: translateY(-30px); }
    to   { opacity: 1; transform: translateY(0); }
}
.hero-tag {
    display: inline-block;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.25em;
    text-transform: uppercase;
    color: #34d399;
    background: rgba(52, 211, 153, 0.1);
    border: 1px solid rgba(52, 211, 153, 0.3);
    border-radius: 999px;
    padding: 6px 18px;
    margin-bottom: 20px;
    animation: pulse-border 3s ease infinite;
}
@keyframes pulse-border {
    0%, 100% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.3); }
    50%       { box-shadow: 0 0 0 8px rgba(52, 211, 153, 0); }
}
.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(2rem, 5vw, 3.5rem);
    font-weight: 700;
    line-height: 1.1;
    color: #ffffff;
    margin: 0 0 16px;
    text-shadow: 0 0 60px rgba(52, 211, 153, 0.3);
}
.hero-title span {
    background: linear-gradient(135deg, #34d399, #059669, #10b981);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.hero-subtitle {
    font-size: 1.05rem;
    color: #6ee7b7;
    opacity: 0.8;
    max-width: 520px;
    margin: 0 auto 32px;
    line-height: 1.6;
}
.hero-status {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 0.85rem;
    color: #34d399;
    font-weight: 500;
}
.pulse-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    background: #34d399;
    box-shadow: 0 0 10px #34d399;
    animation: pulse-dot 2s ease infinite;
}
@keyframes pulse-dot {
    0%, 100% { transform: scale(1);   opacity: 1; }
    50%       { transform: scale(1.4); opacity: 0.6; }
}

/* ── Glass cards ── */
.glass-card {
    background: rgba(4, 30, 15, 0.55);
    border: 1px solid rgba(52, 211, 153, 0.18);
    border-radius: 20px;
    padding: 28px;
    backdrop-filter: blur(16px);
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4), 0 0 0 1px rgba(52, 211, 153, 0.05) inset;
    transition: all 0.35s cubic-bezier(0.4, 0, 0.2, 1);
    animation: slideUp 0.7s ease both;
}
.glass-card:hover {
    border-color: rgba(52, 211, 153, 0.4);
    box-shadow: 0 16px 48px rgba(0, 0, 0, 0.5), 0 0 24px rgba(52, 211, 153, 0.1);
    transform: translateY(-2px);
}
@keyframes slideUp {
    from { opacity: 0; transform: translateY(24px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* ── Section labels ── */
.section-label {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: #34d399;
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    gap: 8px;
}
.section-label::before {
    content: '';
    display: inline-block;
    width: 20px; height: 2px;
    background: linear-gradient(90deg, #34d399, transparent);
    border-radius: 2px;
}
.section-heading {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.3rem;
    font-weight: 700;
    color: #ecfdf5;
    margin: 0 0 20px;
}

/* ── Image containers ── */
.img-frame {
    border-radius: 14px;
    overflow: hidden;
    border: 1px solid rgba(52, 211, 153, 0.15);
    box-shadow: 0 4px 24px rgba(0,0,0,0.5);
    animation: fadeIn 0.6s ease both;
    transition: box-shadow 0.3s ease;
}
.img-frame:hover {
    box-shadow: 0 8px 32px rgba(52, 211, 153, 0.15);
}
@keyframes fadeIn {
    from { opacity: 0; }
    to   { opacity: 1; }
}
.img-label {
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #6ee7b7;
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    gap: 6px;
}
.badge {
    display: inline-block;
    font-size: 0.68rem;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 999px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
.badge-green { background: rgba(52,211,153,0.12); color: #34d399; border: 1px solid rgba(52,211,153,0.3); }
.badge-red   { background: rgba(239,68,68,0.12);  color: #f87171; border: 1px solid rgba(239,68,68,0.3); }

/* ── Pipeline tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: rgba(4, 24, 10, 0.6) !important;
    border-radius: 12px;
    padding: 6px;
    border: 1px solid rgba(52,211,153,0.12);
}
.stTabs [data-baseweb="tab"] {
    color: #6ee7b7 !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
    border-radius: 8px !important;
    padding: 8px 16px !important;
    transition: all 0.2s ease !important;
}
.stTabs [aria-selected="true"] {
    background: rgba(52, 211, 153, 0.15) !important;
    color: #34d399 !important;
    border-bottom: 2px solid #34d399 !important;
}

/* ── Statistical Report ── */
.report-box {
    font-family: 'Courier New', Courier, monospace;
    background: rgba(2, 12, 6, 0.8);
    border: 1px solid rgba(52, 211, 153, 0.2);
    border-radius: 12px;
    padding: 22px 26px;
    color: #34d399;
    font-size: 0.92rem;
    line-height: 1.9;
    overflow-x: auto;
    box-shadow: 0 0 24px rgba(52, 211, 153, 0.04) inset;
    animation: fadeIn 0.6s ease both;
}
.report-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: #34d399;
    margin-bottom: 16px;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* ── Dividers ── */
.green-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(52,211,153,0.3), transparent);
    margin: 32px 0;
    border: none;
}

/* ── Info box override ── */
[data-testid="stInfo"] {
    background: rgba(4, 30, 15, 0.6) !important;
    border-color: rgba(52, 211, 153, 0.3) !important;
    color: #6ee7b7 !important;
    border-radius: 12px !important;
}

/* ── Streamlit element cleanup ── */
[data-testid="stHeader"]        { background: transparent !important; }
footer                          { visibility: hidden !important; }
#MainMenu                       { visibility: hidden !important; }
.block-container                { padding-top: 0 !important; max-width: 1400px; }
</style>

<!-- Floating particles -->
<div class="particles">
  <div class="particle" style="left:5%;  animation-duration:14s; animation-delay:0s;   width:5px;  height:5px;  background:rgba(52,211,153,0.15);"></div>
  <div class="particle" style="left:12%; animation-duration:18s; animation-delay:2s;   width:8px;  height:8px;  background:rgba(16,185,129,0.10);"></div>
  <div class="particle" style="left:22%; animation-duration:11s; animation-delay:4s;   width:4px;  height:4px;  background:rgba(52,211,153,0.20);"></div>
  <div class="particle" style="left:35%; animation-duration:16s; animation-delay:1s;   width:6px;  height:6px;  background:rgba(5,150,105,0.12);"></div>
  <div class="particle" style="left:50%; animation-duration:13s; animation-delay:3s;   width:5px;  height:5px;  background:rgba(52,211,153,0.18);"></div>
  <div class="particle" style="left:63%; animation-duration:20s; animation-delay:6s;   width:9px;  height:9px;  background:rgba(16,185,129,0.08);"></div>
  <div class="particle" style="left:75%; animation-duration:15s; animation-delay:0.5s; width:4px;  height:4px;  background:rgba(52,211,153,0.22);"></div>
  <div class="particle" style="left:87%; animation-duration:12s; animation-delay:5s;   width:7px;  height:7px;  background:rgba(5,150,105,0.14);"></div>
  <div class="particle" style="left:93%; animation-duration:17s; animation-delay:2.5s; width:5px;  height:5px;  background:rgba(52,211,153,0.16);"></div>
</div>
""", unsafe_allow_html=True)

# ─── Hero Section ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-section">
  <div class="hero-tag">🌿 Computer Vision · Agriculture AI</div>
  <h1 class="hero-title">SMART AGRICULTURE<br><span>Crop & Weed Segmentation</span></h1>
  <p class="hero-subtitle">Intelligent field image analysis powered by computer vision</p>
  <div class="hero-status">
    <span class="pulse-dot"></span>
    System Ready · Awaiting Field Image
  </div>
</div>
""", unsafe_allow_html=True)

# ─── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.markdown("""
<div style="text-align:center; padding: 16px 0 8px;">
  <div style="font-family:'Space Grotesk',sans-serif; font-size:1.1rem; font-weight:700; color:#34d399; letter-spacing:0.05em;">
    🌱 AGRI·VISION
  </div>
  <div style="font-size:0.72rem; color:#6ee7b7; letter-spacing:0.15em; margin-top:4px; text-transform:uppercase;">
    Control Panel
  </div>
</div>
<hr style="border-color:rgba(52,211,153,0.15); margin: 12px 0;">
""", unsafe_allow_html=True)

st.sidebar.markdown('<p style="font-size:0.8rem; font-weight:600; letter-spacing:0.12em; text-transform:uppercase; color:#34d399; margin-bottom:4px;">📷 Field Image</p>', unsafe_allow_html=True)
uploaded_file = st.sidebar.file_uploader("Upload field image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

st.sidebar.markdown('<hr style="border-color:rgba(52,211,153,0.12); margin:16px 0;">', unsafe_allow_html=True)
st.sidebar.markdown('<p style="font-size:0.8rem; font-weight:600; letter-spacing:0.12em; text-transform:uppercase; color:#34d399; margin-bottom:8px;">🎛️ Detection Tuning</p>', unsafe_allow_html=True)

area_threshold = st.sidebar.slider("Area Threshold (Crop vs Weed)", min_value=50, max_value=5000, value=500, step=50)
exg_threshold  = st.sidebar.slider("ExG Index Threshold",           min_value=0,  max_value=100,  value=30,  step=5)

st.sidebar.markdown('<hr style="border-color:rgba(52,211,153,0.12); margin:16px 0;">', unsafe_allow_html=True)
st.sidebar.markdown('<p style="font-size:0.8rem; font-weight:600; letter-spacing:0.12em; text-transform:uppercase; color:#34d399; margin-bottom:8px;">🟢 HSV Green Range</p>', unsafe_allow_html=True)

hsv_h_min = st.sidebar.slider("Hue Min",  min_value=0, max_value=180, value=30)
hsv_h_max = st.sidebar.slider("Hue Max",  min_value=0, max_value=180, value=85)
hsv_s_min = st.sidebar.slider("Sat Min",  min_value=0, max_value=255, value=40)
hsv_s_max = st.sidebar.slider("Sat Max",  min_value=0, max_value=255, value=255)
hsv_v_min = st.sidebar.slider("Val Min",  min_value=0, max_value=255, value=40)
hsv_v_max = st.sidebar.slider("Val Max",  min_value=0, max_value=255, value=255)

st.sidebar.markdown('<hr style="border-color:rgba(52,211,153,0.12); margin:16px 0;">', unsafe_allow_html=True)
st.sidebar.markdown('<p style="font-size:0.8rem; font-weight:600; letter-spacing:0.12em; text-transform:uppercase; color:#34d399; margin-bottom:8px;">⚙️ Morphology</p>', unsafe_allow_html=True)

morph_open  = st.sidebar.slider("Opening Kernel Size", min_value=0, max_value=15, value=3,  step=2)
morph_close = st.sidebar.slider("Closing Kernel Size", min_value=0, max_value=25, value=7,  step=2)

# ─── Upload card (when no image) ───────────────────────────────────────────────
img = None
if uploaded_file is not None:
    file_bytes = np.frombuffer(uploaded_file.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
else:
    sample_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'sample_images', 'sample1.jpg')
    if os.path.exists(sample_path):
        img = cv2.imread(sample_path)
        st.markdown("""
<div style="background:rgba(52,211,153,0.06); border:1px solid rgba(52,211,153,0.25); border-radius:14px;
     padding:14px 20px; color:#6ee7b7; font-size:0.88rem; margin-bottom:24px; display:flex; align-items:center; gap:10px;">
  <span style="font-size:1.1rem;">🌾</span>
  Showing default sample image. Upload your own field image in the sidebar to begin analysis.
</div>
""", unsafe_allow_html=True)
    else:
        st.markdown("""
<div class="glass-card" style="text-align:center; padding:64px 32px; animation-delay:0.2s;">
  <div style="font-size:3rem; margin-bottom:16px;">📷</div>
  <div style="font-family:'Space Grotesk',sans-serif; font-size:1.4rem; font-weight:700; color:#ecfdf5; margin-bottom:10px;">
    Drop Your Field Image
  </div>
  <div style="color:#6ee7b7; font-size:0.95rem; opacity:0.8;">
    Upload an agricultural image via the sidebar to begin analysis
  </div>
</div>
""", unsafe_allow_html=True)

# ─── Image Processing Pipeline (UNCHANGED LOGIC) ──────────────────────────────
if img is not None:
    # 1. Preprocess: Resize if too large
    MAX_WIDTH = 1280
    h, w = img.shape[:2]
    if w > MAX_WIDTH:
        scale = MAX_WIDTH / w
        preprocessed = cv2.resize(img, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        preprocessed = img.copy()

    # Apply Gaussian Blur to reduce noise
    preprocessed_blurred = cv2.GaussianBlur(preprocessed, (5, 5), 0)

    # 2. Convert to HSV
    hsv_img = cv2.cvtColor(preprocessed_blurred, cv2.COLOR_BGR2HSV)

    # 3. Vegetation extraction: HSV thresholding
    lower_bound = np.array([hsv_h_min, hsv_s_min, hsv_v_min], dtype=np.uint8)
    upper_bound = np.array([hsv_h_max, hsv_s_max, hsv_v_max], dtype=np.uint8)
    hsv_mask = cv2.inRange(hsv_img, lower_bound, upper_bound)

    # 4. Vegetation extraction: Excess Green (ExG)
    b, g, r = cv2.split(preprocessed_blurred)
    # ExG = 2G - R - B
    # Convert to float to avoid overflow/underflow
    exg = 2.0 * g.astype(np.float32) - r.astype(np.float32) - b.astype(np.float32)
    exg_mask = np.zeros(exg.shape, dtype=np.uint8)
    exg_mask[exg > exg_threshold] = 255

    # Combine masks
    raw_mask = cv2.bitwise_and(hsv_mask, exg_mask)

    # 5. Morphology
    clean_mask = raw_mask.copy()
    if morph_open > 0:
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_open, morph_open))
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_OPEN, kernel_open)
    if morph_close > 0:
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_close, morph_close))
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, kernel_close)

    # 6. Segmentation (Contours)
    crop_mask = np.zeros(clean_mask.shape, dtype=np.uint8)
    weed_mask = np.zeros(clean_mask.shape, dtype=np.uint8)
    result_img = preprocessed.copy()

    contours, hierarchy = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    num_crops = 0
    num_weeds = 0

    for i, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        if area < 10:
            continue  # Ignore tiny noise

        if area > area_threshold:
            # Crop (Large Area)
            cv2.drawContours(crop_mask, [contour], -1, 255, thickness=cv2.FILLED)
            cv2.drawContours(result_img, [contour], -1, (255, 0, 0), 2)  # Blue for crop
            num_crops += 1
        else:
            # Weed (Small Area)
            cv2.drawContours(weed_mask, [contour], -1, 255, thickness=cv2.FILLED)
            # Draw bounding box for weed
            x, y, w_box, h_box = cv2.boundingRect(contour)
            cv2.rectangle(result_img, (x, y), (x + w_box, y + h_box), (0, 0, 255), 2)  # Red for weed
            num_weeds += 1

    # 7. Analyze Areas
    crop_area = int(cv2.countNonZero(crop_mask))
    weed_area = int(cv2.countNonZero(weed_mask))
    total_veg_area = crop_area + weed_area

    if total_veg_area > 0:
        crop_percentage = (crop_area / total_veg_area) * 100.0
        weed_percentage = (weed_area / total_veg_area) * 100.0
    else:
        crop_percentage = 0.0
        weed_percentage = 0.0

    # ── 8. Main Image Results ─────────────────────────────────────────────────
    st.markdown('<hr class="green-divider">', unsafe_allow_html=True)
    st.markdown("""
<div style="animation: slideUp 0.5s ease both;">
  <div class="section-label">Field Analysis</div>
  <div class="section-heading">Detection Results</div>
</div>
""", unsafe_allow_html=True)

    vis1, vis2 = st.columns(2, gap="large")
    with vis1:
        st.markdown('<div class="img-label">📷 Original Input <span class="badge badge-green" style="margin-left:8px;">Source</span></div>', unsafe_allow_html=True)
        st.markdown('<div class="img-frame">', unsafe_allow_html=True)
        st.image(cv2.cvtColor(preprocessed, cv2.COLOR_BGR2RGB), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with vis2:
        st.markdown('<div class="img-label">🎯 Weed Detection Overlay <span class="badge badge-red" style="margin-left:8px;">AI Output</span></div>', unsafe_allow_html=True)
        st.markdown('<div class="img-frame">', unsafe_allow_html=True)
        st.image(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ── 9. Pipeline Tabs ──────────────────────────────────────────────────────
    st.markdown('<hr class="green-divider">', unsafe_allow_html=True)
    st.markdown("""
<div style="animation: slideUp 0.6s ease both; animation-delay: 0.1s;">
  <div class="section-label">Processing Pipeline</div>
  <div class="section-heading">🔬 Intermediate Stages</div>
</div>
""", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "🌿 Clean Vegetation Mask",
        "🟦 Crop Mask (Only)",
        "🟥 Weed Mask (Only)",
        "⚗️ Raw Combined Mask"
    ])
    with tab1:
        st.image(clean_mask, caption="Clean Mask — After morphological Opening / Closing", use_container_width=True)
    with tab2:
        st.image(crop_mask,  caption="Crop Regions Mask — Area > Threshold", use_container_width=True)
    with tab3:
        st.image(weed_mask,  caption="Weed Regions Mask — Area ≤ Threshold", use_container_width=True)
    with tab4:
        st.image(raw_mask,   caption="Raw Green Mask — HSV ∩ ExG intersection", use_container_width=True)

    # ── 10. Statistical Report ────────────────────────────────────────────────
    st.markdown('<hr class="green-divider">', unsafe_allow_html=True)
    st.markdown("""
<div style="animation: slideUp 0.7s ease both; animation-delay: 0.15s;">
  <div class="section-label">Analytics</div>
  <div class="section-heading">📊 Statistical Report</div>
</div>
""", unsafe_allow_html=True)

    report_text = (
        f"Total Vegetation Area: {total_veg_area} px\n"
        f"Estimated Crop Area:   {crop_area} px\n"
        f"Estimated Weed Area:   {weed_area} px\n"
        f"Crop Percentage:       {crop_percentage:.2f} %\n"
        f"Weed Percentage:       {weed_percentage:.2f} %\n"
        f"Detected Crop Regions: {num_crops}\n"
        f"Detected Weed Regions: {num_weeds}"
    )

    st.markdown(f"""
<div class="glass-card" style="animation-delay:0.2s;">
  <div class="report-title">
    <span class="pulse-dot" style="width:6px;height:6px;"></span>
    STATISTICAL REPORT
  </div>
  <pre class="report-box">{report_text}</pre>
</div>
""", unsafe_allow_html=True)
