import streamlit as st
import cv2
import numpy as np
import os

# Page configuration
st.set_page_config(
    page_title="Crop & Weed Segmentation Dashboard",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for rich aesthetics and dark mode style
st.markdown("""
<style>
    .report-box {
        font-family: 'Courier New', Courier, monospace;
        background: #050811;
        border: 1px solid rgba(255,255,255,0.04);
        border-radius: 8px;
        padding: 20px;
        color: #00e676;
        font-size: 0.95rem;
        line-height: 1.6;
        overflow-x: auto;
    }
    .metric-card {
        background: rgba(30, 41, 59, 0.4);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        transition: all 0.3s ease;
    }
    .metric-card:hover {
        border-color: rgba(59, 130, 246, 0.3);
    }
    .metric-label {
        font-size: 0.85rem;
        color: #9ca3af;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 8px;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)

st.title("🌱 Smart Agriculture: Crop & Weed Segmentation")
st.markdown("Use the sidebar controls to tweak thresholds and filter options in real-time.")

# Sidebar Configuration
st.sidebar.header("📁 Upload & Parameters")

uploaded_file = st.sidebar.file_uploader("Upload field image", type=["jpg", "jpeg", "png"])

st.sidebar.markdown("---")
st.sidebar.subheader("🎛️ Detection Tuning")

area_threshold = st.sidebar.slider("Area Threshold (Crop vs Weed)", min_value=50, max_value=5000, value=500, step=50)
exg_threshold = st.sidebar.slider("ExG Index Threshold", min_value=0, max_value=100, value=30, step=5)

st.sidebar.subheader("🟢 HSV Green Range")
hsv_h_min = st.sidebar.slider("Hue Min", min_value=0, max_value=180, value=30)
hsv_h_max = st.sidebar.slider("Hue Max", min_value=0, max_value=180, value=85)
hsv_s_min = st.sidebar.slider("Sat Min", min_value=0, max_value=255, value=40)
hsv_s_max = st.sidebar.slider("Sat Max", min_value=0, max_value=255, value=255)
hsv_v_min = st.sidebar.slider("Val Min", min_value=0, max_value=255, value=40)
hsv_v_max = st.sidebar.slider("Val Max", min_value=0, max_value=255, value=255)

st.sidebar.subheader("⚙️ Morphology sizes")
morph_open = st.sidebar.slider("Opening Kernel Size", min_value=0, max_value=15, value=3, step=2)
morph_close = st.sidebar.slider("Closing Kernel Size", min_value=0, max_value=25, value=7, step=2)

# Load image
img = None
if uploaded_file is not None:
    file_bytes = np.frombuffer(uploaded_file.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
else:
    # Use default sample image if available
    sample_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'sample_images', 'sample1.jpg')
    if os.path.exists(sample_path):
        img = cv2.imread(sample_path)
        st.info("Showing default sample image. Upload your own image in the sidebar.")
    else:
        st.warning("Please upload an image to start.")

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

    # 8. Render Stats Grid
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Crops Detected</div><div class="metric-value" style="color:#60a5fa">{num_crops}</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Weeds Detected</div><div class="metric-value" style="color:#f87171">{num_weeds}</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Crop Area %</div><div class="metric-value" style="color:#eab308">{crop_percentage:.2f}%</div></div>', unsafe_allow_html=True)
    with col4:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Weed Area %</div><div class="metric-value" style="color:#ef4444">{weed_percentage:.2f}%</div></div>', unsafe_allow_html=True)

    st.markdown("---")

    # 9. Main Visualizations (Side by Side)
    vis1, vis2 = st.columns(2)
    with vis1:
        st.subheader("Original Input")
        st.image(cv2.cvtColor(preprocessed, cv2.COLOR_BGR2RGB), use_container_width=True)
    with vis2:
        st.subheader("Weed Detection Overlay Output")
        st.image(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB), use_container_width=True)

    # 10. Intermediate Pipeline Stage Tabs
    st.markdown("---")
    st.subheader("🔬 Intermediate Pipeline Stages")
    tab1, tab2, tab3, tab4 = st.tabs([
        "Clean Vegetation Mask",
        "Crop Mask (Only)",
        "Weed Mask (Only)",
        "Raw Combined Mask"
    ])
    with tab1:
        st.image(clean_mask, caption="Clean Mask (After morphological Opening/Closing)", use_container_width=True)
    with tab2:
        st.image(crop_mask, caption="Crop Regions Mask (Area > Threshold)", use_container_width=True)
    with tab3:
        st.image(weed_mask, caption="Weed Regions Mask (Area <= Threshold)", use_container_width=True)
    with tab4:
        st.image(raw_mask, caption="Raw Green Mask (HSV ∩ ExG)", use_container_width=True)

    # 11. Report Text
    st.markdown("---")
    with st.container(border=True):
        st.markdown('<div style="font-size: 0.95rem; font-weight: 700; color: #ffffff; letter-spacing: 0.05em; margin-bottom: 16px; text-transform: uppercase;">STATISTICAL REPORT</div>', unsafe_allow_html=True)
        report_text = f"Total Vegetation Area: {total_veg_area} px\n" \
                      f"Estimated Crop Area:   {crop_area} px\n" \
                      f"Estimated Weed Area:   {weed_area} px\n" \
                      f"Crop Percentage:       {crop_percentage:.2f} %\n" \
                      f"Weed Percentage:       {weed_percentage:.2f} %\n" \
                      f"Detected Crop Regions: {num_crops}\n" \
                      f"Detected Weed Regions: {num_weeds}"
        st.markdown(f'<pre class="report-box">{report_text}</pre>', unsafe_allow_html=True)
