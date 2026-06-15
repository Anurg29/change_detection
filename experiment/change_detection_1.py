"""
================================================================================
  PROPERTY CHANGE DETECTION SYSTEM — INDIA
  Sthapatya Consultants India Pvt. Ltd.

  WHAT THIS DOES:
    → User enters any two years + any location (city/village/address)
    → Fetches satellite images for both years (FREE via Google Earth Engine)
    → Compares images pixel by pixel
    → Marks EVERY change (big or small) with:
        🔴 Red Rectangle/Polygon   = New Building / Construction
        🟡 Yellow Rectangle        = Vegetation Loss / Land cleared
        🟢 Green Rectangle         = New Vegetation
    → Saves comparison image + interactive HTML map + Excel report

  SETUP (run once):
    pip install earthengine-api geemap folium opencv-python numpy pillow pandas openpyxl

  GEE FIRST TIME AUTH (run once in terminal):
    python -c "import ee; ee.Authenticate()"

  THEN RUN THIS SCRIPT:
    python final_change_detection.py
================================================================================
"""

# ── ── ── ── ── ── ── ── ── ── ── ── ──
#   🔑 YOUR GOOGLE EARTH ENGINE CREDENTIALS
#   Get free at: https://earthengine.google.com/
#   Steps: Sign in with Google → Register project → Copy project ID below
# ── ── ── ── ── ── ── ── ── ── ── ── ──

import os as _os, re as _re
def _load_env(path=".env"):
    env = {}
    try:
        with open(path) as _f:
            for line in _f:
                m = _re.match(r'^\s*([A-Z_]+)\s*=\s*"?([^"\n]+)"?\s*$', line)
                if m:
                    env[m.group(1)] = m.group(2).strip()
    except FileNotFoundError:
        pass
    return env
_env = _load_env()
GEE_PROJECT_ID = _env.get("GEE_PROJECT_ID", "")

# ── ── ── ── ── ── ── ── ── ── ── ── ──
#   SENSITIVITY SETTINGS
#   Lower = detect even tiny changes
#   Higher = only flag big changes
# ── ── ── ── ── ── ── ── ── ── ── ── ──

NDVI_CHANGE_THRESHOLD = 0.08   # Lower = more sensitive (detects small vegetation loss)
NDBI_CHANGE_THRESHOLD = 0.06   # Lower = more sensitive (detects small construction)
MIN_CONTOUR_AREA_PX   = 15     # Minimum pixel area to draw a rectangle (lower = catches tiny changes)
CLOUD_COVER_MAX       = 25     # Maximum cloud cover % to accept image
IMAGE_EXPORT_SIZE     = 800    # Output image size in pixels (higher = more detail)

# ════════════════════════════════════════════════════════════════
#   IMPORTS
# ════════════════════════════════════════════════════════════════

import ee
import geemap
import folium
import numpy as np
import cv2
import os
import json
import time
import requests
import warnings
warnings.filterwarnings("ignore")

from datetime import datetime
from PIL import Image, ImageDraw, ImageFont
import pandas as pd
from openpyxl.styles import PatternFill, Font, Alignment
from openpyxl.utils import get_column_letter

OUTPUT_DIR = "change_detection_output"
for d in [OUTPUT_DIR, f"{OUTPUT_DIR}/images", f"{OUTPUT_DIR}/maps", f"{OUTPUT_DIR}/reports"]:
    os.makedirs(d, exist_ok=True)


# ════════════════════════════════════════════════════════════════
#   STEP 1 — INITIALIZE GEE
# ════════════════════════════════════════════════════════════════

def init_gee():
    if "your-gee-project-id" in GEE_PROJECT_ID:
        print("\n❌ ERROR: Replace GEE_PROJECT_ID at top of script with your project ID!")
        print("   Steps: https://earthengine.google.com/ → Register → Copy project ID\n")
        exit(1)
    try:
        ee.Initialize(project=GEE_PROJECT_ID)
        print("✅ Google Earth Engine connected\n")
    except Exception as e:
        print(f"❌ GEE Init failed: {e}")
        print("   Run this once: python -c \"import ee; ee.Authenticate()\"")
        exit(1)


# ════════════════════════════════════════════════════════════════
#   STEP 2 — USER INPUT
# ════════════════════════════════════════════════════════════════

def get_user_input():
    """Interactive prompt — user enters location and two years."""

    print("=" * 65)
    print("   PROPERTY CHANGE DETECTION — Enter Details")
    print("=" * 65)

    # Location
    print("\n📍 LOCATION")
    print("   Enter address / village / city name")
    print("   Examples:")
    print("     Badnera, Amravati, Maharashtra, India")
    print("     Nandgaon Peth, Amravati, Maharashtra")
    print("     Survey No. 45, Daryapur, Amravati")
    print("     OR enter coordinates directly (lat,lon) e.g: 20.9374,77.7796\n")

    location_input = input("   Location: ").strip()

    # Check if user entered coordinates directly
    lat, lon = None, None
    if "," in location_input:
        parts = location_input.split(",")
        try:
            # Try parsing as lat,lon
            if len(parts) == 2:
                lat_try = float(parts[0].strip())
                lon_try = float(parts[1].strip())
                if -90 <= lat_try <= 90 and -180 <= lon_try <= 180:
                    lat, lon = lat_try, lon_try
                    print(f"   ✅ Using coordinates: lat={lat}, lon={lon}")
        except ValueError:
            pass  # Not coordinates — treat as address

    if lat is None:
        # Geocode address
        print("   🔍 Looking up location...")
        lat, lon = geocode_address(location_input)
        if not lat:
            print("   ❌ Could not find location. Try adding district/state/India at end.")
            exit(1)
        print(f"   ✅ Found: lat={lat:.5f}, lon={lon:.5f}")

    # Years
    print("\n📅 YEARS TO COMPARE")
    current_year = datetime.now().year

    while True:
        try:
            year_a = int(input("   Baseline year (older) [e.g. 2000, 2010, 2015]: ").strip())
            if year_a < 1984 or year_a > current_year:
                print(f"   ⚠️  Year must be between 1984 and {current_year}")
                continue
            break
        except ValueError:
            print("   ⚠️  Please enter a valid year (e.g. 2010)")

    while True:
        try:
            year_b = int(input(f"   Target year (recent)  [e.g. 2024, {current_year}]: ").strip())
            if year_b < 1984 or year_b > current_year:
                print(f"   ⚠️  Year must be between 1984 and {current_year}")
                continue
            if year_b <= year_a:
                print(f"   ⚠️  Target year must be greater than baseline year ({year_a})")
                continue
            break
        except ValueError:
            print("   ⚠️  Please enter a valid year")

    # Buffer
    print("\n📐 AREA SIZE")
    print("   How large an area around the point to analyze?")
    print("   500m  = single plot / small property")
    print("   1000m = neighbourhood / ward")
    print("   2000m = large area / village")
    buffer_input = input("   Buffer in meters [default: 1000]: ").strip()
    try:
        buffer_m = int(buffer_input) if buffer_input else 1000
    except ValueError:
        buffer_m = 1000

    # Plot ID / name
    plot_name = input("\n🏷️  Plot name / ID [optional, press Enter to skip]: ").strip()
    plot_name = plot_name if plot_name else f"PLT_{year_a}_vs_{year_b}"

    print(f"\n{'─'*65}")
    print(f"   📌 Location  : {location_input}")
    print(f"   📍 Coordinates: {lat:.5f}, {lon:.5f}")
    print(f"   📅 Comparing  : {year_a} → {year_b}")
    print(f"   📐 Buffer     : {buffer_m}m radius")
    print(f"   🏷️  Plot ID    : {plot_name}")
    print(f"{'─'*65}\n")

    confirm = input("   ✅ Proceed? (y/n): ").strip().lower()
    if confirm != "y":
        print("   Cancelled.")
        exit(0)

    return {
        "location"  : location_input,
        "lat"       : lat,
        "lon"       : lon,
        "year_a"    : year_a,
        "year_b"    : year_b,
        "buffer_m"  : buffer_m,
        "plot_name" : plot_name,
    }


# ════════════════════════════════════════════════════════════════
#   STEP 3 — GEOCODING (Address → Coordinates)
# ════════════════════════════════════════════════════════════════

def geocode_address(address):
    """Free Nominatim geocoding — no API key needed."""
    url     = "https://nominatim.openstreetmap.org/search"
    params  = {"q": address, "format": "json", "limit": 1}
    headers = {"User-Agent": "SthapatyaChangeDetection/1.0"}
    try:
        r    = requests.get(url, params=params, headers=headers, timeout=15)
        data = r.json()
        if data:
            return float(data[0]["lat"]), float(data[0]["lon"])
        return None, None
    except Exception as e:
        print(f"   ❌ Geocode error: {e}")
        return None, None


# ════════════════════════════════════════════════════════════════
#   STEP 4 — SELECT BEST SATELLITE COLLECTION FOR YEAR
# ════════════════════════════════════════════════════════════════

def get_collection_for_year(year):
    """
    Returns the best available satellite collection for a given year.
    
    Timeline:
      1984–1999 : Landsat 5 (30m)
      1999–2013 : Landsat 7 (30m)  ← some scan line errors after 2003
      2013–now  : Landsat 8/9 (15–30m)
      2015–now  : Sentinel-2 (10m) ← BEST resolution, use when available
    """
    if year >= 2015:
        return {
            "id"        : "COPERNICUS/S2_SR_HARMONIZED",
            "satellite" : "Sentinel-2",
            "resolution": 10,
            "rgb_bands" : ["B4", "B3", "B2"],
            "nir_band"  : "B8",
            "swir_band" : "B11",
            "cloud_prop": "CLOUDY_PIXEL_PERCENTAGE",
            "type"      : "sentinel",
        }
    elif year >= 2013:
        return {
            "id"        : "LANDSAT/LC08/C02/T1_L2",
            "satellite" : "Landsat 8",
            "resolution": 30,
            "rgb_bands" : ["SR_B4", "SR_B3", "SR_B2"],
            "nir_band"  : "SR_B5",
            "swir_band" : "SR_B6",
            "cloud_prop": "CLOUD_COVER",
            "type"      : "landsat8",
        }
    elif year >= 1999:
        return {
            "id"        : "LANDSAT/LE07/C02/T1_L2",
            "satellite" : "Landsat 7",
            "resolution": 30,
            "rgb_bands" : ["SR_B3", "SR_B2", "SR_B1"],
            "nir_band"  : "SR_B4",
            "swir_band" : "SR_B5",
            "cloud_prop": "CLOUD_COVER",
            "type"      : "landsat7",
        }
    else:
        return {
            "id"        : "LANDSAT/LT05/C02/T1_L2",
            "satellite" : "Landsat 5",
            "resolution": 30,
            "rgb_bands" : ["SR_B3", "SR_B2", "SR_B1"],
            "nir_band"  : "SR_B4",
            "swir_band" : "SR_B5",
            "cloud_prop": "CLOUD_COVER",
            "type"      : "landsat5",
        }


# ════════════════════════════════════════════════════════════════
#   STEP 5 — FETCH SATELLITE IMAGE
# ════════════════════════════════════════════════════════════════

def fetch_image(lat, lon, year, buffer_m):
    """Fetch best available satellite image for year and location."""
    col_info = get_collection_for_year(year)
    point    = ee.Geometry.Point([lon, lat])
    aoi      = point.buffer(buffer_m)

    print(f"   🛰️  {year} → Using {col_info['satellite']} ({col_info['resolution']}m resolution)")

    collection = (
        ee.ImageCollection(col_info["id"])
        .filterDate(f"{year}-01-01", f"{year}-12-31")
        .filterBounds(aoi)
        .filter(ee.Filter.lt(col_info["cloud_prop"], CLOUD_COVER_MAX))
    )

    count = collection.size().getInfo()
    print(f"   📅 {count} images found for {year} (cloud < {CLOUD_COVER_MAX}%)")

    # If no images, relax cloud filter
    if count == 0:
        print(f"   ⚠️  Relaxing cloud filter to 50%...")
        collection = (
            ee.ImageCollection(col_info["id"])
            .filterDate(f"{year}-01-01", f"{year}-12-31")
            .filterBounds(aoi)
            .filter(ee.Filter.lt(col_info["cloud_prop"], 50))
        )
        count = collection.size().getInfo()
        if count == 0:
            print(f"   ❌ No images found for {year}. Try a different year.")
            return None, None, col_info

    # Use median composite for cleaner, cloud-free result
    image = collection.median().clip(aoi)
    return image, aoi, col_info


# ════════════════════════════════════════════════════════════════
#   STEP 6 — COMPUTE NDVI & NDBI
# ════════════════════════════════════════════════════════════════

def compute_indices(image, col_info):
    """Calculate NDVI and NDBI for an image."""
    nir  = image.select(col_info["nir_band"])
    swir = image.select(col_info["swir_band"])

    # NDBI = (SWIR - NIR) / (SWIR + NIR) → positive = built-up
    ndbi = swir.subtract(nir).divide(swir.add(nir)).rename("NDBI")

    # NDVI needs red band
    if col_info["type"] == "sentinel":
        red = image.select("B4")
    elif col_info["type"] == "landsat8":
        red = image.select("SR_B4")
    else:
        red = image.select("SR_B3")

    # NDVI = (NIR - Red) / (NIR + Red) → positive = vegetation
    ndvi = nir.subtract(red).divide(nir.add(red)).rename("NDVI")

    return ndvi, ndbi


# ════════════════════════════════════════════════════════════════
#   STEP 7 — DETECT CHANGES & CLASSIFY
# ════════════════════════════════════════════════════════════════

def detect_changes(image_a, image_b, aoi, col_a, col_b):
    """
    Compare two images — classify every pixel as:
      1 = New Construction (NDBI ↑ + NDVI ↓)
      2 = Vegetation Loss  (NDVI ↓ only)
      3 = Vegetation Gain  (NDVI ↑)
      0 = No Change
    """
    ndvi_a, ndbi_a = compute_indices(image_a, col_a)
    ndvi_b, ndbi_b = compute_indices(image_b, col_b)

    ndvi_diff = ndvi_b.subtract(ndvi_a).rename("NDVI_DIFF")
    ndbi_diff = ndbi_b.subtract(ndbi_a).rename("NDBI_DIFF")

    # New construction: NDBI went up AND NDVI went down
    new_construction = (
        ndbi_diff.gt(NDBI_CHANGE_THRESHOLD)
        .And(ndvi_diff.lt(-NDVI_CHANGE_THRESHOLD))
        .rename("new_construction")
    )

    # Vegetation loss (no construction signal)
    veg_loss = (
        ndvi_diff.lt(-NDVI_CHANGE_THRESHOLD)
        .And(ndbi_diff.lte(NDBI_CHANGE_THRESHOLD))
        .rename("veg_loss")
    )

    # Vegetation gain
    veg_gain = (
        ndvi_diff.gt(NDVI_CHANGE_THRESHOLD)
        .rename("veg_gain")
    )

    # Classified map: 1=construction, 2=veg_loss, 3=veg_gain, 0=no change
    change_map = (
        new_construction.multiply(1)
        .add(veg_loss.multiply(2))
        .add(veg_gain.multiply(3))
        .rename("change_class")
    )

    # Area statistics (hectares)
    pixel_area = ee.Image.pixelArea().divide(10000)

    def get_area(mask):
        try:
            return pixel_area.updateMask(mask).reduceRegion(
                reducer=ee.Reducer.sum(), geometry=aoi,
                scale=30, maxPixels=1e10
            ).getInfo().get("area", 0) or 0
        except:
            return 0

    stats = {
        "new_construction_ha": round(get_area(new_construction), 3),
        "vegetation_loss_ha" : round(get_area(veg_loss), 3),
        "vegetation_gain_ha" : round(get_area(veg_gain), 3),
    }

    print(f"   🔴 New Construction : {stats['new_construction_ha']} ha")
    print(f"   🟡 Vegetation Loss  : {stats['vegetation_loss_ha']} ha")
    print(f"   🟢 Vegetation Gain  : {stats['vegetation_gain_ha']} ha")

    return change_map, ndvi_diff, ndbi_diff, stats


# ════════════════════════════════════════════════════════════════
#   STEP 8 — DOWNLOAD IMAGE AS NUMPY ARRAY
# ════════════════════════════════════════════════════════════════

def download_as_array(image, col_info, aoi, size_px=IMAGE_EXPORT_SIZE):
    """Download GEE image as numpy array via thumbnail URL."""
    try:
        rgb_image = image.select(col_info["rgb_bands"])
        url = rgb_image.getThumbURL({
            "region"    : aoi,
            "dimensions": size_px,
            "format"    : "png",
            "min"       : 0,
            "max"       : 3000 if col_info["type"] == "sentinel" else 30000,
            "gamma"     : 1.4,
        })
        resp = requests.get(url, timeout=120)
        if resp.status_code == 200:
            arr = np.frombuffer(resp.content, np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (size_px, size_px))
            return img
        else:
            print(f"   ⚠️  Image download failed: HTTP {resp.status_code}")
            return None
    except Exception as e:
        print(f"   ❌ Download error: {e}")
        return None


def download_change_mask(change_map, aoi, size_px=IMAGE_EXPORT_SIZE):
    """Download change classification map as array."""
    try:
        url = change_map.getThumbURL({
            "region"    : aoi,
            "dimensions": size_px,
            "format"    : "png",
            "min"       : 0,
            "max"       : 3,
            "palette"   : ["CCCCCC", "FF0000", "FFA500", "00AA00"],
        })
        resp = requests.get(url, timeout=120)
        if resp.status_code == 200:
            arr = np.frombuffer(resp.content, np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (size_px, size_px))
            return img
        return None
    except Exception as e:
        print(f"   ❌ Change mask download error: {e}")
        return None


# ════════════════════════════════════════════════════════════════
#   STEP 9 — MARK CHANGES WITH RECTANGLES / POLYGONS
#   This is the KEY function — finds every changed region and
#   draws bounding boxes/contours on the target image
# ════════════════════════════════════════════════════════════════

def mark_changes_on_image(rgb_a, rgb_b, change_mask_rgb, year_a, year_b, plot_name, stats):
    """
    Detect changed regions in the change_mask and draw:
      🔴 Red rectangle   = New Construction
      🟡 Yellow rectangle = Vegetation Loss
      🟢 Green rectangle  = Vegetation Gain
    
    Uses contour detection to find every changed region,
    no matter how small (controlled by MIN_CONTOUR_AREA_PX).
    """

    # ── Convert change mask to class-specific binary masks ──
    # Red pixels (~FF0000)   = construction (class 1)
    # Orange pixels (~FFA500) = veg loss (class 2)
    # Green pixels (~00AA00)  = veg gain (class 3)

    def extract_class_mask(mask_rgb, target_color_rgb, tolerance=40):
        """Extract binary mask for a specific color in the change map."""
        lower = np.array([max(0, c - tolerance) for c in target_color_rgb], dtype=np.uint8)
        upper = np.array([min(255, c + tolerance) for c in target_color_rgb], dtype=np.uint8)
        return cv2.inRange(mask_rgb, lower, upper)

    mask_construction = extract_class_mask(change_mask_rgb, [255, 0,   0  ])   # Red
    mask_veg_loss     = extract_class_mask(change_mask_rgb, [255, 165, 0  ])   # Orange
    mask_veg_gain     = extract_class_mask(change_mask_rgb, [0,   170, 0  ])   # Green

    # ── Apply morphological operations to reduce noise ──
    kernel = np.ones((3, 3), np.uint8)
    mask_construction = cv2.morphologyEx(mask_construction, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask_veg_loss     = cv2.morphologyEx(mask_veg_loss,     cv2.MORPH_CLOSE, kernel, iterations=2)
    mask_veg_gain     = cv2.morphologyEx(mask_veg_gain,     cv2.MORPH_CLOSE, kernel, iterations=2)

    # ── Work on a copy of Year B image ──
    marked = rgb_b.copy()
    marked_bgr = cv2.cvtColor(marked, cv2.COLOR_RGB2BGR)

    change_counts = {"construction": 0, "veg_loss": 0, "veg_gain": 0}

    def draw_contours_on_image(img, mask, color_bgr, label, change_key,
                                min_area=MIN_CONTOUR_AREA_PX, use_polygon=False):
        """
        Find contours in mask and draw rectangles or polygons on img.
        use_polygon=True draws exact polygon shape of change.
        use_polygon=False draws tight bounding rectangle (faster, cleaner).
        """
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        count = 0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            count += 1

            if use_polygon and area > 200:
                # Draw exact polygon outline for larger changes
                epsilon = 0.02 * cv2.arcLength(cnt, True)
                approx  = cv2.approxPolyDP(cnt, epsilon, True)
                cv2.drawContours(img, [approx], -1, color_bgr, 2)
                # Fill with semi-transparent color
                overlay = img.copy()
                cv2.fillPoly(overlay, [approx], color_bgr)
                cv2.addWeighted(overlay, 0.15, img, 0.85, 0, img)
            else:
                # Draw bounding rectangle for small changes
                x, y, w, h = cv2.boundingRect(cnt)
                cv2.rectangle(img, (x, y), (x + w, y + h), color_bgr, 2)
                # Fill small rectangle semi-transparently
                overlay = img.copy()
                cv2.rectangle(overlay, (x, y), (x + w, y + h), color_bgr, -1)
                cv2.addWeighted(overlay, 0.12, img, 0.88, 0, img)

            change_counts[change_key] += 1
        return count

    # ── Draw all change types ──
    n_const    = draw_contours_on_image(marked_bgr, mask_construction,
                                        (0, 0, 255),    "New Construction", "construction",
                                        use_polygon=True)
    n_veg_loss = draw_contours_on_image(marked_bgr, mask_veg_loss,
                                        (0, 165, 255),  "Vegetation Loss",  "veg_loss",
                                        use_polygon=False)
    n_veg_gain = draw_contours_on_image(marked_bgr, mask_veg_gain,
                                        (0, 200, 0),    "Vegetation Gain",  "veg_gain",
                                        use_polygon=False)

    print(f"   🔴 Construction regions marked : {n_const}")
    print(f"   🟡 Vegetation loss regions     : {n_veg_loss}")
    print(f"   🟢 Vegetation gain regions     : {n_veg_gain}")

    # ── Compose final 3-panel comparison image ──
    # Panel: [Year A (baseline)] | [Year B with markings] | [Change Map]
    H, W = marked_bgr.shape[:2]
    GAP   = 15
    HDR_H = 70
    LGD_H = 50
    total_w = W * 3 + GAP * 2
    total_h = H + HDR_H + LGD_H

    canvas = np.full((total_h, total_w, 3), (25, 25, 45), dtype=np.uint8)

    # Paste Year A
    img_a_bgr = cv2.cvtColor(rgb_a, cv2.COLOR_RGB2BGR)
    img_a_bgr = cv2.resize(img_a_bgr, (W, H))
    canvas[HDR_H:HDR_H+H, 0:W] = img_a_bgr

    # Paste Year B with markings
    canvas[HDR_H:HDR_H+H, W+GAP:W*2+GAP] = marked_bgr

    # Paste change map
    cm_bgr = cv2.cvtColor(change_mask_rgb, cv2.COLOR_RGB2BGR)
    cm_bgr = cv2.resize(cm_bgr, (W, H))
    canvas[HDR_H:HDR_H+H, W*2+GAP*2:W*3+GAP*2] = cm_bgr

    # ── Header ──
    font      = cv2.FONT_HERSHEY_SIMPLEX
    font_bold = cv2.FONT_HERSHEY_DUPLEX

    cv2.rectangle(canvas, (0, 0), (total_w, HDR_H-5), (20, 20, 50), -1)
    cv2.putText(canvas,
                f"CHANGE DETECTION: {plot_name}  |  {year_a} vs {year_b}",
                (10, 25), font_bold, 0.7, (255, 220, 80), 2)
    cv2.putText(canvas,
                f"Construction: {stats['new_construction_ha']}ha  |  "
                f"Veg Loss: {stats['vegetation_loss_ha']}ha  |  "
                f"Veg Gain: {stats['vegetation_gain_ha']}ha  |  "
                f"Sensitivity: NDBI>{NDBI_CHANGE_THRESHOLD} NDVI>{NDVI_CHANGE_THRESHOLD}",
                (10, 52), font, 0.5, (180, 180, 180), 1)

    # ── Column labels ──
    label_y = HDR_H + H + 25
    for x_pos, label in [
        (W // 2,       f"Baseline {year_a}"),
        (W + GAP + W // 2, f"Changes Marked ({year_b})"),
        (W*2 + GAP*2 + W // 2, "Change Classification Map"),
    ]:
        text_size = cv2.getTextSize(label, font, 0.55, 1)[0]
        cv2.putText(canvas, label, (x_pos - text_size[0]//2, label_y),
                    font, 0.55, (220, 220, 220), 1)

    # ── Legend ──
    legend_items = [
        ((0, 0, 200),   "New Building / Construction"),
        ((0, 140, 255), "Vegetation Loss / Land Cleared"),
        ((0, 180, 0),   "New Vegetation Growth"),
        ((120, 120, 120), "No Change"),
    ]
    lx = 20
    for color, text in legend_items:
        cv2.rectangle(canvas, (lx, label_y + 12), (lx + 18, label_y + 28), color, -1)
        cv2.putText(canvas, text, (lx + 24, label_y + 25), font, 0.45, (200, 200, 200), 1)
        lx += 250

    # ── Save ──
    timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path   = f"{OUTPUT_DIR}/images/{plot_name}_{year_a}_vs_{year_b}_{timestamp}.png"
    cv2.imwrite(out_path, canvas)
    print(f"   🖼️  Comparison image saved: {out_path}")
    return out_path, canvas


# ════════════════════════════════════════════════════════════════
#   STEP 10 — INTERACTIVE HTML MAP (Folium + GEE layers)
# ════════════════════════════════════════════════════════════════

def build_map(lat, lon, image_a, image_b, change_map, col_a, col_b,
              year_a, year_b, stats, plot_name):
    """Build interactive folium map with toggleable layers."""
    try:
        m = geemap.Map(center=[lat, lon], zoom=14)

        vis_a = {
            "bands": col_a["rgb_bands"],
            "min": 0, "max": 3000 if col_a["type"] == "sentinel" else 30000, "gamma": 1.4
        }
        vis_b = {
            "bands": col_b["rgb_bands"],
            "min": 0, "max": 3000 if col_b["type"] == "sentinel" else 30000, "gamma": 1.4
        }
        vis_change = {
            "min": 0, "max": 3,
            "palette": ["CCCCCC", "FF0000", "FFA500", "00AA00"]
        }

        m.addLayer(image_a,    vis_a,      f"📅 Baseline {year_a} ({col_a['satellite']})")
        m.addLayer(image_b,    vis_b,      f"📅 Current {year_b} ({col_b['satellite']})")
        m.addLayer(change_map, vis_change, "🔍 Change Detection Layer")
        m.addLayerControl()

        m.add_legend(
            title="Change Type",
            legend_dict={
                "No Change"           : "#CCCCCC",
                "New Construction"    : "#FF0000",
                "Vegetation Loss"     : "#FFA500",
                "Vegetation Gain"     : "#00AA00",
            }
        )

        popup_html = f"""
        <div style='font-family:Arial;padding:12px;min-width:240px;'>
          <b style='color:#1F4E79;font-size:14px;'>📊 Change Summary</b><br><br>
          <b>Plot:</b> {plot_name}<br>
          <b>Period:</b> {year_a} → {year_b}<br><br>
          🔴 <b>New Construction:</b> {stats['new_construction_ha']} ha<br>
          🟡 <b>Vegetation Loss:</b>  {stats['vegetation_loss_ha']} ha<br>
          🟢 <b>Vegetation Gain:</b>  {stats['vegetation_gain_ha']} ha<br><br>
          <small style='color:#888;'>
            Baseline: {col_a['satellite']} ({col_a['resolution']}m)<br>
            Current:  {col_b['satellite']} ({col_b['resolution']}m)
          </small>
        </div>
        """
        folium.Marker(
            [lat, lon],
            popup=folium.Popup(popup_html, max_width=300),
            icon=folium.Icon(color="red", icon="info-sign")
        ).add_to(m)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        map_path  = f"{OUTPUT_DIR}/maps/{plot_name}_{year_a}_vs_{year_b}_{timestamp}.html"
        m.to_html(map_path)
        print(f"   🗺️  Interactive map saved: {map_path}")
        return map_path

    except Exception as e:
        print(f"   ⚠️  Map generation error: {e}")
        return None


# ════════════════════════════════════════════════════════════════
#   STEP 11 — EXCEL REPORT
# ════════════════════════════════════════════════════════════════

def save_excel_report(info, stats, img_path, map_path):
    """Save structured Excel report with color coding."""
    severity = (
        "HIGH"   if stats["new_construction_ha"] > 5 else
        "MEDIUM" if stats["new_construction_ha"] > 0.5 else
        "LOW"
    )

    row = {
        "Plot ID / Name"       : info["plot_name"],
        "Location"             : info["location"],
        "Latitude"             : info["lat"],
        "Longitude"            : info["lon"],
        "Baseline Year"        : info["year_a"],
        "Target Year"          : info["year_b"],
        "New Construction (ha)": stats["new_construction_ha"],
        "Vegetation Loss (ha)" : stats["vegetation_loss_ha"],
        "Vegetation Gain (ha)" : stats["vegetation_gain_ha"],
        "Severity"             : severity,
        "Comparison Image"     : img_path or "N/A",
        "Interactive Map"      : map_path or "N/A",
        "Processed At"         : datetime.now().strftime("%Y-%m-%d %H:%M"),
    }

    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = f"{OUTPUT_DIR}/reports/change_report_{info['plot_name']}_{timestamp}.xlsx"

    df = pd.DataFrame([row])
    with pd.ExcelWriter(report_path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Change Report")
        ws   = writer.sheets["Change Report"]
        hfil = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
        for cell in ws[1]:
            cell.fill = hfil
            cell.font = Font(color="FFFFFF", bold=True)
            cell.alignment = Alignment(horizontal="center", wrap_text=True)
        row_fill = PatternFill(
            start_color="FFD7D7" if severity == "HIGH" else
            "FFF3CD" if severity == "MEDIUM" else "D4EDDA",
            end_color="FFD7D7" if severity == "HIGH" else
            "FFF3CD" if severity == "MEDIUM" else "D4EDDA",
            fill_type="solid"
        )
        for cell in ws[2]:
            cell.fill = row_fill
        for i, w in enumerate([20, 35, 12, 12, 14, 12, 22, 22, 22, 12, 40, 40, 20], 1):
            ws.column_dimensions[get_column_letter(i)].width = w
        ws.row_dimensions[1].height = 28

    print(f"   📄 Excel report saved: {report_path}")
    return report_path


# ════════════════════════════════════════════════════════════════
#   MAIN PIPELINE
# ════════════════════════════════════════════════════════════════

def main():
    print("\n" + "═" * 65)
    print("   PROPERTY CHANGE DETECTION SYSTEM")
    print("   Sthapatya Consultants India Pvt. Ltd.")
    print("═" * 65 + "\n")

    # 1. Init GEE
    init_gee()

    # 2. Get user input
    info = get_user_input()

    lat      = info["lat"]
    lon      = info["lon"]
    year_a   = info["year_a"]
    year_b   = info["year_b"]
    buffer_m = info["buffer_m"]
    plot_name = info["plot_name"].replace(" ", "_")

    print(f"\n{'─'*65}")
    print(f"   🚀 Starting analysis...")
    print(f"{'─'*65}\n")

    # 3. Fetch images
    print(f"📡 STEP 1/5 — Fetching satellite image for {year_a}...")
    image_a, aoi, col_a = fetch_image(lat, lon, year_a, buffer_m)
    if image_a is None:
        print("❌ Could not fetch baseline image. Exiting.")
        return

    print(f"\n📡 STEP 2/5 — Fetching satellite image for {year_b}...")
    image_b, _, col_b = fetch_image(lat, lon, year_b, buffer_m)
    if image_b is None:
        print("❌ Could not fetch target image. Exiting.")
        return

    # 4. Detect changes
    print(f"\n🔍 STEP 3/5 — Detecting changes ({year_a} → {year_b})...")
    change_map, ndvi_diff, ndbi_diff, stats = detect_changes(image_a, image_b, aoi, col_a, col_b)

    # 5. Download as arrays for visual marking
    print(f"\n⬇️  STEP 4/5 — Downloading images for visual marking...")
    print(f"   Downloading {year_a} image...")
    rgb_a = download_as_array(image_a, col_a, aoi)
    print(f"   Downloading {year_b} image...")
    rgb_b = download_as_array(image_b, col_b, aoi)
    print(f"   Downloading change classification map...")
    change_mask = download_change_mask(change_map, aoi)

    img_path = None
    if rgb_a is not None and rgb_b is not None and change_mask is not None:
        print(f"\n🖼️  Marking changes with rectangles/polygons...")
        img_path, _ = mark_changes_on_image(
            rgb_a, rgb_b, change_mask, year_a, year_b, plot_name, stats
        )
    else:
        print("   ⚠️  Could not download images for visual comparison")

    # 6. Build interactive map + report
    print(f"\n🗺️  STEP 5/5 — Building interactive map & report...")
    map_path = build_map(lat, lon, image_a, image_b, change_map,
                         col_a, col_b, year_a, year_b, stats, plot_name)
    report_path = save_excel_report(info, stats, img_path, map_path)

    # ── Final Summary ──
    print(f"\n{'═'*65}")
    print(f"   ✅ ANALYSIS COMPLETE")
    print(f"{'═'*65}")
    print(f"   📌 Location    : {info['location']}")
    print(f"   📅 Period      : {year_a} → {year_b}")
    print(f"   🔴 New Construction : {stats['new_construction_ha']} hectares")
    print(f"   🟡 Vegetation Loss  : {stats['vegetation_loss_ha']} hectares")
    print(f"   🟢 Vegetation Gain  : {stats['vegetation_gain_ha']} hectares")
    print(f"\n   📁 Outputs:")
    if img_path:
        print(f"   🖼️  Comparison image : {img_path}")
    if map_path:
        print(f"   🗺️  Interactive map  : {map_path}")
    print(f"   📄 Excel report     : {report_path}")
    print(f"{'═'*65}\n")


if __name__ == "__main__":
    main()