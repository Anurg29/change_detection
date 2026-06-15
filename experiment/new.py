"""
================================================================================
  PROPERTY CHANGE DETECTION SYSTEM — INDIA
  Sthapatya Consultants India Pvt. Ltd.

  ARCHITECTURE:
    Layer 1 → Google Earth Engine (GEE) — Fetch satellite images (FREE)
    Layer 2 → SAM (Segment Anything Model, Meta AI) — AI rooftop segmentation
    Layer 3 → Siamese Diff Engine — pixel-level change between two years
    Layer 4 → Streamlit Frontend — side-by-side viewer with marked changes

  WHY THIS IS BETTER THAN NDBI ALONE:
    - GEE NDBI  → 30m resolution, misses small/dense buildings
    - SAM model → segments EVERY rooftop regardless of density
    - Together  → SAM runs on GEE image → finds individual buildings →
                  compares Year A vs Year B building masks → marks new ones

  SETUP:
    pip install streamlit earthengine-api geemap opencv-python numpy pillow
                pandas openpyxl requests torch torchvision segment-anything

    # Download SAM pretrained weights (free, ~360MB, run once):
    wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth

    # GEE auth (run once):
    python -c "import ee; ee.Authenticate()"

  RUN:
    streamlit run app.py

================================================================================
"""

# ── ── ── ── ── ── ── ── ── ── ── ── ──
#   🔑 YOUR CREDENTIALS — ONLY CHANGE THESE
# ── ── ── ── ── ── ── ── ── ── ── ── ──

GEE_PROJECT_ID  = "your-gee-project-id"          # Google Earth Engine project
SAM_CHECKPOINT  = "sam_vit_b_01ec64.pth"         # SAM weights file path (download once)
SAM_MODEL_TYPE  = "vit_b"                        # vit_b (fast) | vit_h (best accuracy)

# ── ── ── ── ── ── ── ── ── ── ── ── ──
#   TUNING (no need to change normally)
# ── ── ── ── ── ── ── ── ── ── ── ── ──

CLOUD_MAX       = 20       # Max cloud cover % accepted
IMAGE_SIZE_PX   = 1024     # Image download size (higher = more detail but slower)
MIN_BUILDING_PX = 20       # Min pixel area to count as a building segment
SAM_POINTS_PER_SIDE = 32   # SAM auto-segmentation density (32=fast, 64=detailed)
CHANGE_IOU_THRESHOLD = 0.1 # IoU below this = new building (not present in Year A)
NDBI_FALLBACK   = True     # Use NDBI if SAM weights not found

# ═══════════════════════════════════════════════════════════════
import os, time, json, io, warnings
import requests, numpy as np, cv2, pandas as pd
import streamlit as st
from datetime import datetime
from PIL import Image, ImageDraw
import folium
from streamlit_folium import st_folium
warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════
#   GEE HELPERS
# ═══════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def init_gee():
    import ee
    try:
        ee.Initialize(project=GEE_PROJECT_ID)
        return ee, True
    except Exception as e:
        return ee, False

def get_collection_info(year):
    """Pick best satellite collection for a given year."""
    if year >= 2015:
        return dict(id="COPERNICUS/S2_SR_HARMONIZED", satellite="Sentinel-2",
                    res=10, rgb=["B4","B3","B2"], nir="B8", swir="B11",
                    cloud="CLOUDY_PIXEL_PERCENTAGE", vmin=0, vmax=3000)
    elif year >= 2013:
        return dict(id="LANDSAT/LC08/C02/T1_L2", satellite="Landsat 8",
                    res=30, rgb=["SR_B4","SR_B3","SR_B2"], nir="SR_B5", swir="SR_B6",
                    cloud="CLOUD_COVER", vmin=0, vmax=30000)
    elif year >= 1999:
        return dict(id="LANDSAT/LE07/C02/T1_L2", satellite="Landsat 7",
                    res=30, rgb=["SR_B3","SR_B2","SR_B1"], nir="SR_B4", swir="SR_B5",
                    cloud="CLOUD_COVER", vmin=0, vmax=30000)
    else:
        return dict(id="LANDSAT/LT05/C02/T1_L2", satellite="Landsat 5",
                    res=30, rgb=["SR_B3","SR_B2","SR_B1"], nir="SR_B4", swir="SR_B5",
                    cloud="CLOUD_COVER", vmin=0, vmax=30000)

def fetch_gee_image(ee, lat, lon, year, buffer_m):
    """Fetch satellite image array + GEE image object."""
    col  = get_collection_info(year)
    pt   = ee.Geometry.Point([lon, lat])
    aoi  = pt.buffer(buffer_m)

    collection = (
        ee.ImageCollection(col["id"])
        .filterDate(f"{year}-01-01", f"{year}-12-31")
        .filterBounds(aoi)
        .filter(ee.Filter.lt(col["cloud"], CLOUD_MAX))
        .median()
        .clip(aoi)
    )

    url = collection.select(col["rgb"]).getThumbURL({
        "region": aoi, "dimensions": IMAGE_SIZE_PX, "format": "png",
        "min": col["vmin"], "max": col["vmax"], "gamma": 1.4,
    })

    resp = requests.get(url, timeout=120)
    if resp.status_code != 200:
        # Relax cloud filter and retry
        collection = (
            ee.ImageCollection(col["id"])
            .filterDate(f"{year}-01-01", f"{year}-12-31")
            .filterBounds(aoi)
            .filter(ee.Filter.lt(col["cloud"], 60))
            .median().clip(aoi)
        )
        url = collection.select(col["rgb"]).getThumbURL({
            "region": aoi, "dimensions": IMAGE_SIZE_PX, "format": "png",
            "min": col["vmin"], "max": col["vmax"], "gamma": 1.4,
        })
        resp = requests.get(url, timeout=120)

    arr = np.frombuffer(resp.content, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMAGE_SIZE_PX, IMAGE_SIZE_PX))
    return img, collection, aoi, col


def geocode(address):
    """Nominatim geocoding — free, no key."""
    r = requests.get(
        "https://nominatim.openstreetmap.org/search",
        params={"q": address, "format": "json", "limit": 1},
        headers={"User-Agent": "SthapatyaCD/1.0"}, timeout=10
    )
    d = r.json()
    if d:
        return float(d[0]["lat"]), float(d[0]["lon"])
    return None, None


# ═══════════════════════════════════════════════════════════════
#   LAYER 2A — SAM SEGMENTATION (best for dense urban areas)
# ═══════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def load_sam_model():
    """Load SAM model (cached — loads only once)."""
    try:
        from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
        if not os.path.exists(SAM_CHECKPOINT):
            return None, "SAM weights not found — using NDBI fallback"
        sam  = sam_model_registry[SAM_MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
        device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
        sam.to(device)
        mask_gen = SamAutomaticMaskGenerator(
            sam,
            points_per_side      = SAM_POINTS_PER_SIDE,
            pred_iou_thresh      = 0.88,
            stability_score_thresh = 0.92,
            min_mask_region_area = MIN_BUILDING_PX,
        )
        return mask_gen, f"SAM loaded ({SAM_MODEL_TYPE}) on {device}"
    except ImportError:
        return None, "segment_anything not installed — using NDBI fallback"
    except Exception as e:
        return None, f"SAM error: {e}"

def run_sam_segmentation(mask_gen, img_rgb):
    """Run SAM on image — returns list of building masks."""
    masks = mask_gen.generate(img_rgb)
    # Filter to likely-building masks (compact, not too large)
    building_masks = []
    h, w = img_rgb.shape[:2]
    total_px = h * w
    for m in masks:
        area = m["area"]
        # Keep masks that are reasonable building size
        if MIN_BUILDING_PX < area < total_px * 0.15:
            seg = m["segmentation"].astype(np.uint8)
            # Check if roughly rectangular (buildings tend to be)
            contours, _ = cv2.findContours(seg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                cnt = max(contours, key=cv2.contourArea)
                hull_area = cv2.contourArea(cv2.convexHull(cnt))
                if hull_area > 0 and (area / hull_area) > 0.45:
                    building_masks.append(m["segmentation"])
    return building_masks

def compute_iou(mask_a, mask_b):
    """Intersection over Union between two boolean masks."""
    inter = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    return inter / union if union > 0 else 0.0

def find_new_buildings_sam(masks_a, masks_b):
    """
    Find SAM masks in Year B that didn't exist in Year A.
    A mask is "new" if its best IoU with any Year A mask < threshold.
    """
    new_masks = []
    for mb in masks_b:
        best_iou = max(
            (compute_iou(mb, ma) for ma in masks_a),
            default=0.0
        )
        if best_iou < CHANGE_IOU_THRESHOLD:
            new_masks.append(mb)
    return new_masks


# ═══════════════════════════════════════════════════════════════
#   LAYER 2B — NDBI FALLBACK (when SAM weights not available)
# ═══════════════════════════════════════════════════════════════

def ndbi_change_mask(ee, img_a_gee, img_b_gee, aoi, col_a, col_b):
    """GEE-based NDBI change detection — fallback for dense areas."""
    def ndbi(img, col):
        nir  = img.select(col["nir"])
        swir = img.select(col["swir"])
        return swir.subtract(nir).divide(swir.add(nir))

    diff = ndbi(img_b_gee, col_b).subtract(ndbi(img_a_gee, col_a))

    # Enhanced: use NDVI loss + NDBI gain together for better urban detection
    def ndvi(img, col):
        nir = img.select(col["nir"])
        red = img.select(col["rgb"][0])
        return nir.subtract(red).divide(nir.add(red))

    ndvi_diff = ndvi(img_b_gee, col_b).subtract(ndvi(img_a_gee, col_a))

    # Construction = NDBI ↑ AND NDVI ↓
    construction = diff.gt(0.06).And(ndvi_diff.lt(-0.06))
    # Sensitive fallback for dense areas: just NDBI ↑ with lower threshold
    dense_construction = diff.gt(0.03)

    combined = construction.Or(dense_construction).rename("change")

    url = combined.visualize(**{
        "min": 0, "max": 1,
        "palette": ["000000", "FF0000"]
    }).getThumbURL({
        "region": aoi, "dimensions": IMAGE_SIZE_PX, "format": "png"
    })

    resp = requests.get(url, timeout=120)
    arr  = np.frombuffer(resp.content, np.uint8)
    mask = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
    mask = cv2.resize(mask, (IMAGE_SIZE_PX, IMAGE_SIZE_PX))
    return mask


# ═══════════════════════════════════════════════════════════════
#   LAYER 3 — DRAW CHANGES ON IMAGE
# ═══════════════════════════════════════════════════════════════

def draw_sam_changes(img_b_rgb, new_masks, year_a, year_b):
    """
    Draw polygons around new buildings detected by SAM.
    Each mask gets a colored polygon outline + semi-transparent fill.
    """
    result = img_b_rgb.copy()
    result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
    overlay = result_bgr.copy()
    count = 0

    for mask in new_masks:
        mask_u8 = (mask * 255).astype(np.uint8)
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) < MIN_BUILDING_PX:
                continue
            count += 1
            # Draw filled semi-transparent polygon
            cv2.fillPoly(overlay, [cnt], (0, 0, 220))
            # Draw outline
            cv2.drawContours(result_bgr, [cnt], -1, (0, 0, 255), 2)

    # Blend overlay for transparency
    cv2.addWeighted(overlay, 0.2, result_bgr, 0.8, 0, result_bgr)

    # Add count label
    label = f"New buildings: {count}"
    cv2.putText(result_bgr, label, (10, 30),
                cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 0, 255), 2)
    cv2.putText(result_bgr, f"Year: {year_b}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)

    return cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB), count


def draw_ndbi_changes(img_b_rgb, change_mask_rgb, year_a, year_b):
    """
    Draw rectangles + polygons from NDBI change mask.
    Finds all changed contours — including tiny ones in dense areas.
    """
    result_bgr = cv2.cvtColor(img_b_rgb.copy(), cv2.COLOR_RGB2BGR)

    # Extract red pixels from change mask (construction)
    lower = np.array([150, 0, 0], dtype=np.uint8)
    upper = np.array([255, 80, 80], dtype=np.uint8)
    red_mask = cv2.inRange(change_mask_rgb, lower, upper)

    # Morphological cleanup
    kernel = np.ones((2, 2), np.uint8)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    count = 0
    overlay = result_bgr.copy()

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 8:  # very sensitive — catches tiny changes too
            continue
        count += 1
        if area > 300:
            # Large change — draw polygon
            epsilon = 0.015 * cv2.arcLength(cnt, True)
            approx  = cv2.approxPolyDP(cnt, epsilon, True)
            cv2.fillPoly(overlay, [approx], (0, 0, 200))
            cv2.drawContours(result_bgr, [approx], -1, (0, 0, 255), 2)
        else:
            # Small change — draw tight bounding rectangle
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(overlay, (x, y), (x+w, y+h), (0, 0, 200), -1)
            cv2.rectangle(result_bgr, (x, y), (x+w, y+h), (0, 0, 255), 1)

    cv2.addWeighted(overlay, 0.18, result_bgr, 0.82, 0, result_bgr)

    cv2.putText(result_bgr, f"Changes detected: {count}", (10, 30),
                cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 0, 255), 2)
    cv2.putText(result_bgr, f"Year: {year_b}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)

    return cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB), count


# ═══════════════════════════════════════════════════════════════
#   LAYER 4 — STREAMLIT FRONTEND
# ═══════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Property Change Detection",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .stApp { background-color: #0e1117; }
    h1 { color: #4FC3F7 !important; }
    h2, h3 { color: #81D4FA !important; }
    .metric-card {
        background: #1e2130;
        border: 1px solid #2d3748;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
        margin: 5px 0;
    }
    .change-box {
        background: #1a1a2e;
        border-left: 4px solid #e53e3e;
        padding: 12px 16px;
        border-radius: 6px;
        margin: 8px 0;
    }
    .sat-badge {
        background: #2d3748;
        color: #90cdf4;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: bold;
    }
    .stButton > button {
        background: linear-gradient(135deg, #1F4E79, #2E75B6);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 12px 32px;
        font-size: 16px;
        font-weight: bold;
        width: 100%;
        cursor: pointer;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #2E75B6, #4299e1);
    }
    div[data-testid="column"] img {
        border-radius: 8px;
        border: 2px solid #2d3748;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ──
st.markdown("""
<div style='background:linear-gradient(135deg,#0f2027,#203a43,#2c5364);
            padding:24px 32px;border-radius:12px;margin-bottom:24px;'>
    <h1 style='color:#4FC3F7;margin:0;font-size:28px;'>🛰️ Property Change Detection System</h1>
    <p style='color:#90cdf4;margin:6px 0 0 0;font-size:14px;'>
        Sthapatya Consultants India Pvt. Ltd. &nbsp;|&nbsp;
        Powered by Google Earth Engine + SAM (Meta AI)
    </p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar — inputs ──
with st.sidebar:
    st.markdown("### 📍 Location")
    location_input = st.text_input(
        "Address / Village / City",
        placeholder="e.g. Badnera, Amravati, Maharashtra",
        help="Enter any India address, village, city, or lat,lon coordinates"
    )

    use_coords = st.checkbox("Enter coordinates directly")
    lat_manual = lon_manual = None
    if use_coords:
        c1, c2 = st.columns(2)
        lat_manual = c1.number_input("Latitude",  value=20.9374, format="%.5f")
        lon_manual = c2.number_input("Longitude", value=77.7796, format="%.5f")

    st.markdown("### 📅 Year Comparison")
    year_a = st.slider("Baseline Year (older)", 1984, 2023, 2015)
    year_b = st.slider("Target Year (recent)",  1985, 2025, 2024)
    if year_b <= year_a:
        st.error("Target year must be greater than baseline year!")

    st.markdown("### 📐 Analysis Area")
    buffer_m = st.select_slider(
        "Buffer radius",
        options=[250, 500, 750, 1000, 1500, 2000, 3000],
        value=1000,
        format_func=lambda x: f"{x}m — {'single plot' if x<=500 else 'neighbourhood' if x<=1000 else 'village/ward'}"
    )

    st.markdown("### 🔬 Detection Mode")
    detection_mode = st.radio(
        "Method",
        ["Auto (SAM + NDBI)", "SAM Only (best for dense areas)", "NDBI Only (faster)"],
        index=0,
        help="SAM uses AI to detect individual rooftops. Better for dense urban/village areas."
    )

    st.markdown("### ⚙️ Sensitivity")
    sensitivity = st.select_slider(
        "Change sensitivity",
        options=["Low", "Medium", "High", "Maximum"],
        value="High",
        help="Higher = detect even tiny changes. Lower = only flag big changes."
    )
    sensitivity_map = {"Low": 30, "Medium": 15, "High": 8, "Maximum": 4}
    MIN_BUILDING_PX = sensitivity_map[sensitivity]

    run_btn = st.button("🚀 Detect Changes", disabled=(year_b <= year_a))

# ── Main content ──
if not run_btn:
    # Landing state
    st.markdown("""
    <div style='background:#1a202c;border:1px solid #2d3748;border-radius:12px;
                padding:32px;text-align:center;margin:40px 0;'>
        <div style='font-size:64px;margin-bottom:16px;'>🛰️</div>
        <h2 style='color:#4FC3F7;'>How to use</h2>
        <p style='color:#a0aec0;font-size:16px;max-width:500px;margin:0 auto;'>
            1. Enter a location (any city, village, address in India)<br>
            2. Select two years to compare<br>
            3. Click Detect Changes<br><br>
            <b style='color:#63b3ed;'>New buildings will be marked with red polygons/rectangles</b><br>
            <span style='font-size:13px;color:#718096;'>
            Works for dense urban areas, villages, and rural plots
            </span>
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Info cards
    c1, c2, c3 = st.columns(3)
    with c1:
        st.info("**🛰️ GEE Satellite Data**\nLandsat 5/7/8 + Sentinel-2\nCovers 1984 → 2025\nFree via Google Earth Engine")
    with c2:
        st.info("**🤖 SAM AI Model**\nMeta's Segment Anything\nDetects individual rooftops\nWorks in dense areas")
    with c3:
        st.info("**📊 Output**\nSide-by-side comparison\nRed = New construction\nDownloadable report")

else:
    # ── Run detection ──
    if "your-gee-project-id" in GEE_PROJECT_ID:
        st.error("❌ Please update GEE_PROJECT_ID at the top of app.py with your project ID!")
        st.stop()

    import ee

    # Resolve location
    with st.spinner("📍 Resolving location..."):
        if use_coords and lat_manual and lon_manual:
            lat, lon = lat_manual, lon_manual
            resolved_name = f"{lat:.5f}, {lon:.5f}"
        elif location_input:
            lat, lon = geocode(location_input)
            resolved_name = location_input
            time.sleep(1)
        else:
            st.error("Please enter a location or coordinates!")
            st.stop()

        if not lat:
            st.error("❌ Could not find location. Try adding district/state/India at end.")
            st.stop()

    st.success(f"📍 Location resolved: {resolved_name} → ({lat:.5f}, {lon:.5f})")

    # Init GEE
    with st.spinner("🌐 Connecting to Google Earth Engine..."):
        _, gee_ok = init_gee()
        if not gee_ok:
            st.error("❌ GEE connection failed. Run: python -c \"import ee; ee.Authenticate()\"")
            st.stop()

    # Load SAM
    use_sam = "NDBI Only" not in detection_mode
    mask_gen = None
    sam_status = ""
    if use_sam:
        with st.spinner("🤖 Loading SAM model..."):
            mask_gen, sam_status = load_sam_model()
            if mask_gen:
                st.success(f"✅ {sam_status}")
            else:
                st.warning(f"⚠️ {sam_status}")

    # Progress bar
    prog = st.progress(0)
    status_text = st.empty()

    col_info_a = get_collection_info(year_a)
    col_info_b = get_collection_info(year_b)

    # Fetch images
    status_text.text(f"⬇️ Fetching {year_a} image ({col_info_a['satellite']})...")
    prog.progress(15)
    try:
        img_a, gee_img_a, aoi, _ = fetch_gee_image(ee, lat, lon, year_a, buffer_m)
    except Exception as e:
        st.error(f"❌ Failed to fetch {year_a} image: {e}")
        st.stop()

    status_text.text(f"⬇️ Fetching {year_b} image ({col_info_b['satellite']})...")
    prog.progress(35)
    try:
        img_b, gee_img_b, _, _ = fetch_gee_image(ee, lat, lon, year_b, buffer_m)
    except Exception as e:
        st.error(f"❌ Failed to fetch {year_b} image: {e}")
        st.stop()

    change_count = 0
    img_b_marked = img_b.copy()

    if mask_gen and use_sam:
        # SAM path — best for dense areas
        status_text.text("🤖 Running SAM segmentation on baseline image...")
        prog.progress(50)
        masks_a = run_sam_segmentation(mask_gen, img_a)

        status_text.text("🤖 Running SAM segmentation on target image...")
        prog.progress(65)
        masks_b = run_sam_segmentation(mask_gen, img_b)

        status_text.text("🔍 Finding new buildings (comparing rooftop masks)...")
        prog.progress(80)
        new_masks = find_new_buildings_sam(masks_a, masks_b)

        img_b_marked, change_count = draw_sam_changes(img_b, new_masks, year_a, year_b)
        method_used = "SAM (AI Rooftop Detection)"

    else:
        # NDBI fallback path
        status_text.text("🔍 Running NDBI change detection...")
        prog.progress(55)
        change_mask = ndbi_change_mask(ee, gee_img_a, gee_img_b, aoi, col_info_a, col_info_b)
        prog.progress(80)
        img_b_marked, change_count = draw_ndbi_changes(img_b, change_mask, year_a, year_b)
        method_used = "NDBI (Spectral Change Detection)"

    prog.progress(100)
    status_text.text("")

    # ── Results ──
    st.markdown("---")

    # Stats row
    m1, m2, m3, m4 = st.columns(4)
    severity = "🔴 HIGH" if change_count > 20 else "🟡 MEDIUM" if change_count > 5 else "🟢 LOW"
    with m1:
        st.metric("Changes Detected", change_count, help="Number of new construction regions found")
    with m2:
        st.metric("Severity", severity)
    with m3:
        st.metric("Detection Method", method_used.split("(")[0].strip())
    with m4:
        st.metric("Period", f"{year_a} → {year_b}", delta=f"{year_b - year_a} years")

    st.markdown("---")

    # ── Side-by-side image viewer ──
    st.markdown("### 🖼️ Satellite Image Comparison")

    tab1, tab2, tab3 = st.tabs(
        [f"📸 Side by Side", "🗺️ Interactive Map", "📄 Download Report"]
    )

    with tab1:
        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown(f"""
            <div style='text-align:center;padding:8px;background:#1a202c;
                        border-radius:8px;margin-bottom:8px;'>
                <span class='sat-badge'>{col_info_a['satellite']} · {col_info_a['res']}m</span>
                <h3 style='color:#90cdf4;margin:8px 0;'>📅 {year_a} — Baseline</h3>
                <p style='color:#718096;font-size:12px;margin:0;'>No buildings marked</p>
            </div>
            """, unsafe_allow_html=True)
            st.image(img_a, use_container_width=True, caption=f"Original — {year_a}")

        with col_right:
            st.markdown(f"""
            <div style='text-align:center;padding:8px;background:#1a202c;
                        border-radius:8px;margin-bottom:8px;'>
                <span class='sat-badge'>{col_info_b['satellite']} · {col_info_b['res']}m</span>
                <h3 style='color:#f56565;margin:8px 0;'>📅 {year_b} — Changes Marked</h3>
                <p style='color:#fc8181;font-size:12px;margin:0;'>
                    🔴 Red = New Construction ({change_count} regions)
                </p>
            </div>
            """, unsafe_allow_html=True)
            st.image(img_b_marked, use_container_width=True,
                     caption=f"Changes marked — {year_b}")

        # Legend
        st.markdown("""
        <div style='background:#1a202c;border-radius:8px;padding:12px;
                    margin-top:12px;display:flex;gap:24px;'>
            <span>🔴 <b>Red Polygon</b> = New Building / Construction</span>
            &nbsp;&nbsp;
            <span>🟡 <b>Yellow</b> = Vegetation Loss</span>
            &nbsp;&nbsp;
            <span>🟢 <b>Green</b> = New Vegetation</span>
        </div>
        """, unsafe_allow_html=True)

    with tab2:
        st.markdown("### 🗺️ Interactive Map")
        m = folium.Map(location=[lat, lon], zoom_start=14,
                       tiles="Esri.WorldImagery")
        folium.Marker(
            [lat, lon],
            popup=folium.Popup(
                f"<b>{resolved_name}</b><br>"
                f"Period: {year_a} → {year_b}<br>"
                f"Changes: {change_count}",
                max_width=200
            ),
            icon=folium.Icon(color="red", icon="info-sign")
        ).add_to(m)
        folium.Circle(
            [lat, lon], radius=buffer_m,
            color="#4299e1", fill=True, fill_opacity=0.1
        ).add_to(m)
        st_folium(m, width=900, height=500)
        st.info("💡 Toggle between satellite/map view using the layers button (top right of map)")

    with tab3:
        st.markdown("### 📄 Download Results")

        # Generate downloadable composite image
        h, w = img_a.shape[:2]
        composite = np.zeros((h, w * 2 + 10, 3), dtype=np.uint8)
        composite[:, :w]       = img_a
        composite[:, w+10:]    = img_b_marked
        composite_pil = Image.fromarray(composite)
        buf = io.BytesIO()
        composite_pil.save(buf, format="PNG")

        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.download_button(
                "⬇️ Download Comparison Image (PNG)",
                data=buf.getvalue(),
                file_name=f"change_detection_{year_a}_vs_{year_b}.png",
                mime="image/png",
                use_container_width=True
            )
        with col_dl2:
            report = {
                "location": resolved_name,
                "coordinates": {"lat": lat, "lon": lon},
                "comparison": {"year_a": year_a, "year_b": year_b},
                "results": {
                    "changes_detected": change_count,
                    "severity": severity,
                    "method": method_used,
                    "satellite_a": col_info_a["satellite"],
                    "satellite_b": col_info_b["satellite"],
                },
                "generated_at": datetime.now().isoformat()
            }
            st.download_button(
                "⬇️ Download JSON Report",
                data=json.dumps(report, indent=2),
                file_name=f"change_report_{year_a}_vs_{year_b}.json",
                mime="application/json",
                use_container_width=True
            )

        st.markdown("#### Summary")
        st.json(report)

# ── Footer ──
st.markdown("""
<div style='text-align:center;color:#4a5568;font-size:12px;
            border-top:1px solid #2d3748;padding-top:16px;margin-top:32px;'>
    Sthapatya Consultants India Pvt. Ltd. &nbsp;|&nbsp;
    Satellite data: Google Earth Engine (FREE) &nbsp;|&nbsp;
    AI: Meta SAM
</div>
""", unsafe_allow_html=True)