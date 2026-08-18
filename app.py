import os
import base64
import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)

# Constants
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'temp_uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
TEMP_IMAGE_PATH = os.path.join(UPLOAD_FOLDER, 'temp_upload.jpg')

def get_base64_img(img):
    """Convert an OpenCV image to a base64 encoded string for HTML rendering."""
    if img is None:
        return ""
    _, buffer = cv2.imencode('.png', img)
    return base64.b64encode(buffer).decode('utf-8')

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/analyze', methods=['POST'])
def analyze():
    # 1. Retrieve parameters with defaults
    area_threshold = float(request.form.get('area_threshold', 500.0))
    exg_threshold = int(request.form.get('exg_threshold', 30))
    
    hsv_h_min = int(request.form.get('hsv_h_min', 30))
    hsv_s_min = int(request.form.get('hsv_s_min', 40))
    hsv_v_min = int(request.form.get('hsv_v_min', 40))
    
    hsv_h_max = int(request.form.get('hsv_h_max', 85))
    hsv_s_max = int(request.form.get('hsv_s_max', 255))
    hsv_v_max = int(request.form.get('hsv_v_max', 255))
    
    morph_open = int(request.form.get('morph_open', 3))
    morph_close = int(request.form.get('morph_close', 7))

    # 2. Check if a new file was uploaded
    file = request.files.get('image')
    if file:
        file.save(TEMP_IMAGE_PATH)
    elif not os.path.exists(TEMP_IMAGE_PATH):
        # If no file uploaded and no cached file exists, load a default sample if it exists
        sample_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'sample_images', 'sample1.jpg')
        if os.path.exists(sample_path):
            img = cv2.imread(sample_path)
            cv2.imwrite(TEMP_IMAGE_PATH, img)
        else:
            return jsonify({'error': 'No image uploaded and no default image found.'}), 400

    # 3. Load image from TEMP_IMAGE_PATH
    original_img = cv2.imread(TEMP_IMAGE_PATH)
    if original_img is None:
        return jsonify({'error': 'Failed to read image.'}), 400

    # 4. Preprocess: Resize if too large
    MAX_WIDTH = 1280
    h, w = original_img.shape[:2]
    if w > MAX_WIDTH:
        scale = MAX_WIDTH / w
        preprocessed = cv2.resize(original_img, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        preprocessed = original_img.copy()

    # Apply Gaussian Blur to reduce noise
    preprocessed_blurred = cv2.GaussianBlur(preprocessed, (5, 5), 0)

    # 5. Convert to HSV
    hsv_img = cv2.cvtColor(preprocessed_blurred, cv2.COLOR_BGR2HSV)

    # 6. Vegetation extraction: HSV thresholding
    lower_bound = np.array([hsv_h_min, hsv_s_min, hsv_v_min], dtype=np.uint8)
    upper_bound = np.array([hsv_h_max, hsv_s_max, hsv_v_max], dtype=np.uint8)
    hsv_mask = cv2.inRange(hsv_img, lower_bound, upper_bound)

    # 7. Vegetation extraction: Excess Green (ExG)
    b, g, r = cv2.split(preprocessed_blurred)
    # ExG = 2G - R - B
    # Avoid overflow/underflow by converting to float
    exg = 2.0 * g.astype(np.float32) - r.astype(np.float32) - b.astype(np.float32)
    exg_mask = np.zeros(exg.shape, dtype=np.uint8)
    exg_mask[exg > exg_threshold] = 255

    # Combine masks
    raw_mask = cv2.bitwise_and(hsv_mask, exg_mask)

    # 8. Morphology
    clean_mask = raw_mask.copy()
    if morph_open > 0:
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_open, morph_open))
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_OPEN, kernel_open)
    if morph_close > 0:
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_close, morph_close))
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, kernel_close)

    # 9. Segmentation (Contours)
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

    # 10. Analyze Areas
    crop_area = int(cv2.countNonZero(crop_mask))
    weed_area = int(cv2.countNonZero(weed_mask))
    total_veg_area = crop_area + weed_area

    if total_veg_area > 0:
        crop_percentage = (crop_area / total_veg_area) * 100.0
        weed_percentage = (weed_area / total_veg_area) * 100.0
    else:
        crop_percentage = 0.0
        weed_percentage = 0.0

    # 11. Generate report text
    report = f"Total Vegetation Area: {total_veg_area:,} px\n" \
             f"Estimated Crop Area:   {crop_area:,} px\n" \
             f"Estimated Weed Area:   {weed_area:,} px\n" \
             f"Crop Percentage:       {crop_percentage:.2f} %\n" \
             f"Weed Percentage:       {weed_percentage:.2f} %\n" \
             f"Detected Crop Regions: {num_crops}\n" \
             f"Detected Weed Regions: {num_weeds}"

    # Return results as base64 images and stats
    return jsonify({
        'crop_area': crop_area,
        'weed_area': weed_area,
        'total_veg_area': total_veg_area,
        'crop_percentage': round(crop_percentage, 2),
        'weed_percentage': round(weed_percentage, 2),
        'num_crops': num_crops,
        'num_weeds': num_weeds,
        'report': report,
        'img_original': get_base64_img(preprocessed),
        'img_raw_mask': get_base64_img(raw_mask),
        'img_clean_mask': get_base64_img(clean_mask),
        'img_crop_mask': get_base64_img(crop_mask),
        'img_weed_mask': get_base64_img(weed_mask),
        'img_result': get_base64_img(result_img),
    })


# HTML/CSS/JS frontend template embedded for convenience and self-contained structure
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Crop & Weed Segmentation Dashboard</title>
    <!-- Google Fonts -->
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-color: #0b0f19;
            --card-bg: rgba(20, 27, 45, 0.7);
            --border-color: rgba(255, 255, 255, 0.08);
            --accent-color: #3b82f6;
            --accent-hover: #2563eb;
            --text-primary: #f3f4f6;
            --text-secondary: #9ca3af;
            --success: #10b981;
            --danger: #ef4444;
            --glow-color: rgba(59, 130, 246, 0.15);
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }

        body {
            font-family: 'Outfit', sans-serif;
            background-color: var(--bg-color);
            color: var(--text-primary);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            overflow-x: hidden;
            background-image: 
                radial-gradient(at 0% 0%, rgba(30, 41, 59, 0.5) 0, transparent 50%),
                radial-gradient(at 50% 0%, rgba(15, 23, 42, 0.8) 0, transparent 50%),
                radial-gradient(at 100% 0%, rgba(17, 24, 39, 0.5) 0, transparent 50%);
        }

        header {
            padding: 20px 40px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid var(--border-color);
            background: rgba(11, 15, 25, 0.8);
            backdrop-filter: blur(12px);
            z-index: 10;
        }

        header h1 {
            font-size: 1.5rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            background: linear-gradient(135deg, #60a5fa, #3b82f6);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            display: flex;
            align-items: center;
            gap: 10px;
        }

        header h1::before {
            content: '';
            display: inline-block;
            width: 12px;
            height: 12px;
            border-radius: 50%;
            background-color: var(--success);
            box-shadow: 0 0 10px var(--success);
        }

        .container {
            display: grid;
            grid-template-columns: 350px 1fr;
            flex: 1;
            gap: 0;
        }

        /* Sidebar styling */
        .sidebar {
            background: rgba(15, 23, 42, 0.4);
            border-right: 1px solid var(--border-color);
            padding: 30px 24px;
            display: flex;
            flex-direction: column;
            gap: 24px;
            overflow-y: auto;
            max-height: calc(100vh - 73px);
        }

        .card {
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 20px;
            backdrop-filter: blur(8px);
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        }

        .card:hover {
            border-color: rgba(59, 130, 246, 0.3);
            box-shadow: 0 10px 30px -10px var(--glow-color);
        }

        .card-title {
            font-size: 0.95rem;
            font-weight: 600;
            color: var(--text-primary);
            margin-bottom: 16px;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        /* Dropzone */
        .dropzone-container {
            position: relative;
            width: 100%;
            height: 120px;
            border: 2px dashed rgba(255, 255, 255, 0.15);
            border-radius: 12px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            cursor: pointer;
            transition: all 0.2s ease;
            gap: 8px;
            overflow: hidden;
        }

        .dropzone-container:hover {
            border-color: var(--accent-color);
            background: rgba(59, 130, 246, 0.05);
        }

        .dropzone-container svg {
            width: 32px;
            height: 32px;
            color: var(--text-secondary);
            transition: color 0.2s ease;
        }

        .dropzone-container:hover svg {
            color: var(--accent-color);
        }

        .dropzone-text {
            font-size: 0.85rem;
            color: var(--text-secondary);
        }

        .dropzone-input {
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            opacity: 0;
            cursor: pointer;
        }

        /* Sliders */
        .control-group {
            display: flex;
            flex-direction: column;
            gap: 16px;
        }

        .slider-wrapper {
            display: flex;
            flex-direction: column;
            gap: 6px;
        }

        .slider-header {
            display: flex;
            justify-content: space-between;
            font-size: 0.85rem;
            color: var(--text-secondary);
        }

        .slider-header span.val {
            color: var(--accent-color);
            font-weight: 600;
        }

        input[type="range"] {
            -webkit-appearance: none;
            width: 100%;
            height: 6px;
            border-radius: 3px;
            background: rgba(255, 255, 255, 0.1);
            outline: none;
        }

        input[type="range"]::-webkit-slider-thumb {
            -webkit-appearance: none;
            appearance: none;
            width: 16px;
            height: 16px;
            border-radius: 50%;
            background: var(--accent-color);
            cursor: pointer;
            box-shadow: 0 0 8px var(--accent-color);
            transition: transform 0.1s ease;
        }

        input[type="range"]::-webkit-slider-thumb:hover {
            transform: scale(1.2);
        }

        /* Dashboard content */
        .dashboard-content {
            padding: 30px 40px;
            overflow-y: auto;
            max-height: calc(100vh - 73px);
            display: flex;
            flex-direction: column;
            gap: 30px;
        }

        /* Stats grid */
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 20px;
        }

        .stat-card {
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 20px;
            display: flex;
            flex-direction: column;
            gap: 8px;
            position: relative;
            overflow: hidden;
        }

        .stat-card::after {
            content: '';
            position: absolute;
            bottom: 0;
            left: 0;
            width: 100%;
            height: 3px;
            background: var(--accent-color);
            opacity: 0.3;
        }

        .stat-card.crops::after { background: var(--accent-color); opacity: 0.8; }
        .stat-card.weeds::after { background: var(--danger); opacity: 0.8; }
        .stat-card.total::after { background: var(--success); opacity: 0.8; }
        .stat-card.percentage::after { background: #eab308; opacity: 0.8; }

        .stat-label {
            font-size: 0.85rem;
            color: var(--text-secondary);
            font-weight: 500;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        .stat-val {
            font-size: 1.8rem;
            font-weight: 700;
            letter-spacing: -0.02em;
        }

        /* Visual Layout */
        .main-visualization {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 24px;
        }

        .visual-box {
            display: flex;
            flex-direction: column;
            gap: 12px;
        }

        .visual-title {
            font-size: 1rem;
            font-weight: 600;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .badge {
            font-size: 0.75rem;
            padding: 4px 10px;
            border-radius: 20px;
            font-weight: 600;
            text-transform: uppercase;
        }

        .badge-blue { background: rgba(59, 130, 246, 0.15); color: #60a5fa; border: 1px solid rgba(59, 130, 246, 0.3); }
        .badge-red { background: rgba(239, 68, 68, 0.15); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.3); }
        .badge-green { background: rgba(16, 185, 129, 0.15); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.3); }

        .image-container {
            width: 100%;
            aspect-ratio: 16/9;
            background: rgba(0, 0, 0, 0.3);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            overflow: hidden;
            display: flex;
            justify-content: center;
            align-items: center;
            position: relative;
        }

        .image-container img {
            max-width: 100%;
            max-height: 100%;
            object-fit: contain;
        }

        .placeholder-text {
            color: var(--text-secondary);
            font-size: 0.9rem;
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 8px;
        }

        /* Tabs / Carousel of pipeline stages */
        .pipeline-section {
            display: flex;
            flex-direction: column;
            gap: 16px;
        }

        .tabs-header {
            display: flex;
            gap: 8px;
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 8px;
        }

        .tab-btn {
            background: transparent;
            border: none;
            color: var(--text-secondary);
            padding: 8px 16px;
            font-family: inherit;
            font-size: 0.9rem;
            font-weight: 500;
            cursor: pointer;
            border-radius: 8px;
            transition: all 0.2s ease;
        }

        .tab-btn:hover {
            color: var(--text-primary);
            background: rgba(255, 255, 255, 0.04);
        }

        .tab-btn.active {
            color: var(--accent-color);
            background: rgba(59, 130, 246, 0.1);
            font-weight: 600;
        }

        /* Loading Spinner */
        .spinner {
            width: 40px;
            height: 40px;
            border: 3px solid rgba(255, 255, 255, 0.05);
            border-radius: 50%;
            border-top-color: var(--accent-color);
            animation: spin 1s linear infinite;
        }

        @keyframes spin {
            to { transform: rotate(360deg); }
        }

        /* Custom report format */
        pre.report-box {
            font-family: 'Courier New', Courier, monospace;
            background: rgba(0, 0, 0, 0.4);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 16px;
            color: #34d399;
            font-size: 0.9rem;
            line-height: 1.5;
            overflow-x: auto;
        }

        /* Responsive */
        @media (max-width: 1024px) {
            .container {
                grid-template-columns: 1fr;
            }
            .sidebar {
                max-height: none;
                border-right: none;
                border-bottom: 1px solid var(--border-color);
            }
            .dashboard-content {
                max-height: none;
            }
            .stats-grid {
                grid-template-columns: repeat(2, 1fr);
            }
        }

        @media (max-width: 640px) {
            .stats-grid {
                grid-template-columns: 1fr;
            }
            .main-visualization {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>

    <header>
        <h1>Smart Agriculture: Crop & Weed Segmentation</h1>
        <span class="badge badge-green">Real-time Analysis</span>
    </header>

    <div class="container">
        <!-- Left Sidebar: Controls -->
        <div class="sidebar">
            <div class="card">
                <div class="card-title">Upload Image</div>
                <div class="dropzone-container" id="dropzone">
                    <svg fill="none" stroke="currentColor" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
                        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12"></path>
                    </svg>
                    <span class="dropzone-text" id="upload-status">Drag & drop or click</span>
                    <input type="file" id="imageInput" class="dropzone-input" accept="image/*">
                </div>
            </div>

            <div class="card">
                <div class="card-title">Detection Parameters</div>
                <div class="control-group">
                    <div class="slider-wrapper">
                        <div class="slider-header">
                            <span>Area Threshold (Crop vs Weed)</span>
                            <span class="val" id="area-val">500</span>
                        </div>
                        <input type="range" id="area_threshold" min="50" max="5000" step="50" value="500">
                    </div>

                    <div class="slider-wrapper">
                        <div class="slider-header">
                            <span>ExG Index Threshold</span>
                            <span class="val" id="exg-val">30</span>
                        </div>
                        <input type="range" id="exg_threshold" min="0" max="100" step="5" value="30">
                    </div>

                    <div class="slider-wrapper">
                        <div class="slider-header">
                            <span>HSV Hue Lower Bound</span>
                            <span class="val" id="h-min-val">30</span>
                        </div>
                        <input type="range" id="hsv_h_min" min="0" max="180" value="30">
                    </div>

                    <div class="slider-wrapper">
                        <div class="slider-header">
                            <span>HSV Hue Upper Bound</span>
                            <span class="val" id="h-max-val">85</span>
                        </div>
                        <input type="range" id="hsv_h_max" min="0" max="180" value="85">
                    </div>

                    <div class="slider-wrapper">
                        <div class="slider-header">
                            <span>Morphological Opening Size</span>
                            <span class="val" id="morph-open-val">3</span>
                        </div>
                        <input type="range" id="morph_open" min="0" max="15" step="2" value="3">
                    </div>

                    <div class="slider-wrapper">
                        <div class="slider-header">
                            <span>Morphological Closing Size</span>
                            <span class="val" id="morph-close-val">7</span>
                        </div>
                        <input type="range" id="morph_close" min="0" max="25" step="2" value="7">
                    </div>
                </div>
            </div>
        </div>

        <!-- Right Content: Live dashboard -->
        <div class="dashboard-content">
            <!-- Stats -->
            <div class="stats-grid">
                <div class="stat-card crops">
                    <span class="stat-label">Crops Detected</span>
                    <span class="stat-val" id="crop-count">-</span>
                </div>
                <div class="stat-card weeds">
                    <span class="stat-label">Weeds Detected</span>
                    <span class="stat-val" id="weed-count">-</span>
                </div>
                <div class="stat-card total">
                    <span class="stat-label">Weed Area %</span>
                    <span class="stat-val" id="weed-pct">-</span>
                </div>
                <div class="stat-card percentage">
                    <span class="stat-label">Crop Area %</span>
                    <span class="stat-val" id="crop-pct">-</span>
                </div>
            </div>

            <!-- Visualization Main -->
            <div class="main-visualization">
                <div class="visual-box">
                    <div class="visual-title">
                        <span>Original Input Image</span>
                        <span class="badge badge-blue">Source</span>
                    </div>
                    <div class="image-container" id="container-original">
                        <div class="placeholder-text">
                            <svg width="24" height="24" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z"></path>
                            </svg>
                            Upload an image to start detection
                        </div>
                    </div>
                </div>

                <div class="visual-box">
                    <div class="visual-title">
                        <span>Weed Detection & Segmentation Result</span>
                        <span class="badge badge-red">AI Output</span>
                    </div>
                    <div class="image-container" id="container-result">
                        <div class="placeholder-text">
                            <svg width="24" height="24" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 5H7a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2V7a2 2 0 00-2-2h-2M9 5a2 2 0 002 2h2a2 2 0 002-2M9 5a2 2 0 002 2h2a2 2 0 002-2M9 5a2 2 0 012-2h2a2 2 0 012 2m-3 7h3m-3 4h3m-6-4h.01M9 16h.01"></path>
                            </svg>
                            Result will be displayed here
                        </div>
                    </div>
                </div>
            </div>

            <!-- Pipeline Analysis -->
            <div class="pipeline-section">
                <div class="tabs-header">
                    <button class="tab-btn active" data-target="img_result">Overlay Output</button>
                    <button class="tab-btn" data-target="img_clean_mask">Vegetation Mask</button>
                    <button class="tab-btn" data-target="img_crop_mask">Crop Mask Only (Blue)</button>
                    <button class="tab-btn" data-target="img_weed_mask">Weed Mask Only (Red)</button>
                    <button class="tab-btn" data-target="img_raw_mask">Raw Combined Mask</button>
                </div>
                <div class="image-container" id="pipeline-image-container" style="aspect-ratio: 21/9; height: 350px;">
                    <div class="placeholder-text">Select an image to see intermediate pipeline stages</div>
                </div>
            </div>

            <!-- Statistical Report -->
            <div class="card">
                <div class="card-title">Statistical Report</div>
                <pre class="report-box" id="report-text">Upload an image to generate reports.</pre>
            </div>
        </div>
    </div>

    <script>
        const imageInput = document.getElementById('imageInput');
        const dropzone = document.getElementById('dropzone');
        const uploadStatus = document.getElementById('upload-status');
        
        // Slider inputs
        const sliders = [
            'area_threshold', 'exg_threshold', 
            'hsv_h_min', 'hsv_h_max', 
            'morph_open', 'morph_close'
        ];
        
        // Active images dictionary
        let activeImages = {};
        let activeTab = 'img_result';

        // Setup slider values display and change events
        sliders.forEach(sliderId => {
            const slider = document.getElementById(sliderId);
            const valDisplay = document.getElementById(sliderId.replace('_threshold', '').replace('hsv_', '').replace('_', '-') + '-val');
            
            slider.addEventListener('input', () => {
                if (valDisplay) valDisplay.textContent = slider.value;
            });

            slider.addEventListener('change', () => {
                // Run analysis again when slider values are set
                triggerAnalysis(false);
            });
        });

        // Tab switches
        document.querySelectorAll('.tab-btn').forEach(btn => {
            btn.addEventListener('click', (e) => {
                document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
                btn.classList.add('active');
                activeTab = btn.dataset.target;
                updatePipelineView();
            });
        });

        // Upload and dropzone triggers
        dropzone.addEventListener('click', () => imageInput.click());
        
        imageInput.addEventListener('change', () => {
            if (imageInput.files.length > 0) {
                uploadStatus.textContent = imageInput.files[0].name;
                triggerAnalysis(true);
            }
        });

        // Drag and drop events
        dropzone.addEventListener('dragover', (e) => {
            e.preventDefault();
            dropzone.style.borderColor = 'var(--accent-color)';
            dropzone.style.background = 'rgba(59, 130, 246, 0.05)';
        });

        dropzone.addEventListener('dragleave', () => {
            dropzone.style.borderColor = 'rgba(255, 255, 255, 0.15)';
            dropzone.style.background = 'transparent';
        });

        dropzone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropzone.style.borderColor = 'rgba(255, 255, 255, 0.15)';
            dropzone.style.background = 'transparent';
            
            if (e.dataTransfer.files.length > 0) {
                imageInput.files = e.dataTransfer.files;
                uploadStatus.textContent = imageInput.files[0].name;
                triggerAnalysis(true);
            }
        });

        function updatePipelineView() {
            const container = document.getElementById('pipeline-image-container');
            if (activeImages[activeTab]) {
                container.innerHTML = `<img src="data:image/png;base64,${activeImages[activeTab]}" alt="Pipeline Stage">`;
            }
        }

        function triggerAnalysis(hasNewFile) {
            // Check if there is a file uploaded or if we are tuning parameters for an existing file
            if (!imageInput.files.length && !activeImages.img_original) {
                return;
            }

            // Show loading
            const containerOriginal = document.getElementById('container-original');
            const containerResult = document.getElementById('container-result');
            const pipelineContainer = document.getElementById('pipeline-image-container');
            
            // Only clear visual views on first load
            if (hasNewFile) {
                containerOriginal.innerHTML = '<div class="spinner"></div>';
                containerResult.innerHTML = '<div class="spinner"></div>';
                pipelineContainer.innerHTML = '<div class="spinner"></div>';
            }

            const formData = new FormData();
            if (hasNewFile && imageInput.files.length > 0) {
                formData.append('image', imageInput.files[0]);
            }

            // Append all slider values
            sliders.forEach(sliderId => {
                formData.append(sliderId, document.getElementById(sliderId).value);
            });

            fetch('/analyze', {
                method: 'POST',
                body: formData
            })
            .then(res => res.json())
            .then(data => {
                if (data.error) {
                    alert(data.error);
                    return;
                }

                // Cache active images
                activeImages = {
                    'img_original': data.img_original,
                    'img_raw_mask': data.img_raw_mask,
                    'img_clean_mask': data.img_clean_mask,
                    'img_crop_mask': data.img_crop_mask,
                    'img_weed_mask': data.img_weed_mask,
                    'img_result': data.img_result
                };

                // Update Stats
                document.getElementById('crop-count').textContent = data.num_crops;
                document.getElementById('weed-count').textContent = data.num_weeds;
                document.getElementById('weed-pct').textContent = data.weed_percentage + '%';
                document.getElementById('crop-pct').textContent = data.crop_percentage + '%';

                // Update original image view
                containerOriginal.innerHTML = `<img src="data:image/png;base64,${data.img_original}" alt="Original Input">`;
                
                // Update output overlay view
                containerResult.innerHTML = `<img src="data:image/png;base64,${data.img_result}" alt="Analysis Output">`;
                
                // Update intermediate pipeline view
                updatePipelineView();

                // Update report
                document.getElementById('report-text').textContent = data.report;
            })
            .catch(err => {
                console.error(err);
                if (hasNewFile) {
                    containerOriginal.innerHTML = '<div class="placeholder-text">Error loading image</div>';
                    containerResult.innerHTML = '<div class="placeholder-text">Error processing image</div>';
                }
            });
        }
    </script>
</body>
</html>
"""

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=True)
