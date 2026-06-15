"""
============================================================
  PROPERTY CHANGE DETECTION SYSTEM — INDIA
  Satellite Image Comparison: 2010/2015 vs 2024/2025
  
  Tech Stack:
    - Google Earth Engine (GEE) Python API
    - Landsat 7/8 for historical (2010, 2015)
    - Sentinel-2 for recent (2024/2025)
    - OpenCV for image comparison
    - Folium for interactive map output
============================================================

SETUP INSTRUCTIONS:
  pip install earthengine-api geemap folium opencv-python numpy requests

  First time authentication:
  >> import ee
  >> ee.Authenticate()   # Opens browser login
  >> ee.Initialize(project='your-gee-project-id')
"""

import ee
import geemap
import folium
import numpy as np
import cv2
import os
import json
from datetime import datetime


# ============================================================
# STEP 1 — INITIALIZE GOOGLE EARTH ENGINE
# ============================================================

def initialize_gee(project_id: str):
    """
    Initialize Google Earth Engine.
    Run ee.Authenticate() once to get credentials.
    """
    try:
        ee.Initialize(project=project_id)
        print("✅ Google Earth Engine initialized successfully")
    except Exception as e:
        print(f"❌ GEE Init failed: {e}")
        print("👉 Run: import ee; ee.Authenticate()")
        raise


# ============================================================
# STEP 2 — FETCH HISTORICAL IMAGE (2010 or 2015)
# ============================================================

def get_historical_image(lon: float, lat: float, year: int, buffer_km: float = 2.0):
    """
    Fetch historical Landsat satellite image for given location & year.
    
    Args:
        lon: Longitude (e.g., 73.8278 for Panaji, Goa)
        lat: Latitude  (e.g., 15.4909 for Panaji, Goa)
        year: 2010 or 2015
        buffer_km: Area size around the point (default 2km radius)
    
    Returns:
        ee.Image clipped to area of interest
    """
    # Define area of interest
    point = ee.Geometry.Point([lon, lat])
    aoi = point.buffer(buffer_km * 1000)  # buffer in meters

    # Select Landsat collection based on year
    if year <= 2012:
        collection_id = 'LANDSAT/LE07/C02/T1_L2'   # Landsat 7
    else:
        collection_id = 'LANDSAT/LC08/C02/T2_L2'    # Landsat 8

    date_start = f'{year}-01-01'
    date_end   = f'{year}-12-31'

    image = (
        ee.ImageCollection(collection_id)
        .filterDate(date_start, date_end)
        .filterBounds(aoi)
        .filter(ee.Filter.lt('CLOUD_COVER', 20))   # Max 20% cloud
        .median()                                   # Median composite
        .clip(aoi)
    )

    print(f"✅ Historical image fetched: {year} (Landsat)")
    return image, aoi


# ============================================================
# STEP 3 — FETCH CURRENT IMAGE (2024 or 2025)
# ============================================================

def get_current_image(lon: float, lat: float, buffer_km: float = 2.0):
    """
    Fetch latest available Sentinel-2 image (2024/2025).
    
    Sentinel-2 has 10m resolution — much better than Landsat (30m).
    Latest data on GEE: typically 2-4 weeks behind current date.
    """
    point = ee.Geometry.Point([lon, lat])
    aoi = point.buffer(buffer_km * 1000)

    image = (
        ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
        .filterDate('2024-01-01', '2025-06-01')
        .filterBounds(aoi)
        .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20))
        .sort('system:time_start', False)           # Latest first
        .first()                                    # Take most recent
        .clip(aoi)
    )

    print("✅ Current image fetched: 2024/2025 (Sentinel-2)")
    return image, aoi


# ============================================================
# STEP 4 — DETECT CHANGES (NDVI + NDBI Analysis)
# ============================================================

def calculate_ndvi(image, satellite='sentinel'):
    """
    NDVI = (NIR - Red) / (NIR + Red)
    High NDVI  → Vegetation / Forest / Agriculture
    Low NDVI   → Urban / Barren / Construction
    """
    if satellite == 'sentinel':
        nir = image.select('B8')
        red = image.select('B4')
    else:  # landsat
        nir = image.select('SR_B4') if 'LE07' in str(satellite) else image.select('SR_B5')
        red = image.select('SR_B3') if 'LE07' in str(satellite) else image.select('SR_B4')

    ndvi = nir.subtract(red).divide(nir.add(red)).rename('NDVI')
    return ndvi


def calculate_ndbi(image, satellite='sentinel'):
    """
    NDBI = (SWIR - NIR) / (SWIR + NIR)
    High NDBI → Built-up area / Construction / Urban
    Low NDBI  → Vegetation / Water
    """
    if satellite == 'sentinel':
        swir = image.select('B11')
        nir  = image.select('B8')
    else:  # landsat 8
        swir = image.select('SR_B6')
        nir  = image.select('SR_B5')

    ndbi = swir.subtract(nir).divide(swir.add(nir)).rename('NDBI')
    return ndbi


def detect_changes(image_old, image_new, aoi):
    """
    Compare NDVI and NDBI between two years.
    
    Returns:
        change_map: ee.Image with classified changes
        stats: dict with change statistics
    """
    ndvi_old = calculate_ndvi(image_old, 'landsat')
    ndvi_new = calculate_ndvi(image_new, 'sentinel')
    ndbi_old = calculate_ndbi(image_old, 'landsat')
    ndbi_new = calculate_ndbi(image_new, 'sentinel')

    # NDVI difference: negative = vegetation lost (construction)
    ndvi_diff = ndvi_new.subtract(ndvi_old).rename('NDVI_DIFF')
    # NDBI difference: positive = new built-up area
    ndbi_diff = ndbi_new.subtract(ndbi_old).rename('NDBI_DIFF')

    # ---- CLASSIFY CHANGES ----
    # 🔴 New Construction  : NDVI dropped + NDBI increased
    new_construction = (
        ndvi_diff.lt(-0.15)
        .And(ndbi_diff.gt(0.10))
        .rename('new_construction')
    )

    # 🟡 Vegetation Loss   : NDVI dropped (deforestation, agriculture lost)
    vegetation_loss = (
        ndvi_diff.lt(-0.15)
        .And(ndbi_diff.lt(0.10))
        .rename('vegetation_loss')
    )

    # 🟢 Vegetation Gain   : NDVI increased (reforestation, new crops)
    vegetation_gain = (
        ndvi_diff.gt(0.15)
        .rename('vegetation_gain')
    )

    # 🔵 No significant change
    no_change = (
        ndvi_diff.abs().lt(0.15)
        .And(ndbi_diff.abs().lt(0.10))
        .rename('no_change')
    )

    # Combine into one classified image (1=construction, 2=veg_loss, 3=veg_gain, 0=no_change)
    change_map = (
        new_construction.multiply(1)
        .add(vegetation_loss.multiply(2))
        .add(vegetation_gain.multiply(3))
        .rename('change_class')
    )

    # Calculate area statistics (in hectares)
    pixel_area = ee.Image.pixelArea().divide(10000)  # sq meters → hectares

    construction_area = pixel_area.updateMask(new_construction).reduceRegion(
        reducer=ee.Reducer.sum(), geometry=aoi, scale=30, maxPixels=1e9
    ).get('area')

    veg_loss_area = pixel_area.updateMask(vegetation_loss).reduceRegion(
        reducer=ee.Reducer.sum(), geometry=aoi, scale=30, maxPixels=1e9
    ).get('area')

    stats = {
        'new_construction_ha': construction_area.getInfo(),
        'vegetation_loss_ha': veg_loss_area.getInfo(),
    }

    print("✅ Change detection complete")
    print(f"   🔴 New Construction : {stats['new_construction_ha']:.2f} hectares")
    print(f"   🟡 Vegetation Loss  : {stats['vegetation_loss_ha']:.2f} hectares")

    return change_map, ndvi_diff, stats


# ============================================================
# STEP 5 — EXPORT IMAGES FOR SIDE-BY-SIDE COMPARISON
# ============================================================

def export_comparison_images(image_old, image_new, aoi, output_dir='./output'):
    """
    Export both images as GeoTIFF or PNG for visual comparison.
    Uses geemap to download tiles directly.
    """
    os.makedirs(output_dir, exist_ok=True)

    # RGB visualization parameters
    vis_landsat = {
        'bands': ['SR_B4', 'SR_B3', 'SR_B2'],  # Landsat 8 RGB
        'min': 0, 'max': 30000, 'gamma': 1.4
    }
    vis_sentinel = {
        'bands': ['B4', 'B3', 'B2'],            # Sentinel-2 RGB
        'min': 0, 'max': 3000, 'gamma': 1.4
    }

    # Download using geemap
    geemap.ee_export_image(
        image_old.visualize(**vis_landsat),
        filename=os.path.join(output_dir, 'image_historical.tif'),
        scale=30,
        region=aoi
    )

    geemap.ee_export_image(
        image_new.visualize(**vis_sentinel),
        filename=os.path.join(output_dir, 'image_current.tif'),
        scale=10,
        region=aoi
    )

    print(f"✅ Images exported to: {output_dir}/")


# ============================================================
# STEP 6 — BUILD INTERACTIVE MAP (Folium)
# ============================================================

def build_interactive_map(lon: float, lat: float,
                           image_old, image_new,
                           change_map, stats: dict,
                           historical_year: int,
                           output_html: str = './output/comparison_map.html'):
    """
    Build interactive Folium map with:
    - Layer 1: Historical image (2010/2015)
    - Layer 2: Current image (2024/2025)
    - Layer 3: Change detection overlay
    - Layer control to toggle between years
    """
    os.makedirs(os.path.dirname(output_html), exist_ok=True)

    # Create base map centered on location
    m = geemap.Map(center=[lat, lon], zoom=14)

    # Visualization parameters
    vis_landsat  = {'bands': ['SR_B4', 'SR_B3', 'SR_B2'], 'min': 0, 'max': 30000, 'gamma': 1.4}
    vis_sentinel = {'bands': ['B4', 'B3', 'B2'],           'min': 0, 'max': 3000,  'gamma': 1.4}
    vis_change   = {
        'min': 0, 'max': 3,
        'palette': [
            '#CCCCCC',  # 0 = No change (grey)
            '#FF0000',  # 1 = New construction (red)
            '#FFA500',  # 2 = Vegetation loss (orange)
            '#00AA00',  # 3 = Vegetation gain (green)
        ]
    }

    # Add layers
    m.addLayer(image_old,   vis_landsat,  f'Historical {historical_year} (Landsat)')
    m.addLayer(image_new,   vis_sentinel, 'Current 2024/2025 (Sentinel-2)')
    m.addLayer(change_map,  vis_change,   'Change Detection')

    # Add layer control
    m.addLayerControl()

    # Add legend
    legend_dict = {
        'No Change':          '#CCCCCC',
        'New Construction':   '#FF0000',
        'Vegetation Loss':    '#FFA500',
        'Vegetation Gain':    '#00AA00',
    }
    m.add_legend(title='Land Change Type', legend_dict=legend_dict)

    # Add stats popup at center point
    stats_html = f"""
    <div style='font-family:Arial; padding:10px; background:white; border-radius:5px;'>
      <b>📊 Change Summary</b><br>
      Year Range: {historical_year} → 2024/2025<br>
      🔴 New Construction: <b>{stats.get('new_construction_ha', 0):.2f} ha</b><br>
      🟡 Vegetation Loss:  <b>{stats.get('vegetation_loss_ha', 0):.2f} ha</b><br>
    </div>
    """
    folium.Marker(
        [lat, lon],
        popup=folium.Popup(stats_html, max_width=300),
        icon=folium.Icon(color='red', icon='info-sign')
    ).add_to(m)

    # Save to HTML
    m.to_html(output_html)
    print(f"✅ Interactive map saved: {output_html}")
    return m


# ============================================================
# STEP 7 — GENERATE REPORT (JSON + Summary)
# ============================================================

def generate_report(lon: float, lat: float,
                    historical_year: int,
                    stats: dict,
                    output_path: str = './output/change_report.json'):
    """
    Save a structured change detection report as JSON.
    """
    report = {
        "report_generated": datetime.now().isoformat(),
        "location": {"longitude": lon, "latitude": lat},
        "comparison": {
            "historical_year": historical_year,
            "current_year": "2024/2025",
            "data_sources": {
                "historical": "Landsat 7/8 (Google Earth Engine)",
                "current":    "Sentinel-2 (Google Earth Engine)"
            }
        },
        "changes_detected": {
            "new_construction_hectares": round(stats.get('new_construction_ha', 0), 4),
            "vegetation_loss_hectares":  round(stats.get('vegetation_loss_ha', 0), 4),
        },
        "severity": (
            "HIGH"   if stats.get('new_construction_ha', 0) > 5 else
            "MEDIUM" if stats.get('new_construction_ha', 0) > 1 else
            "LOW"
        )
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(report, f, indent=2)

    print(f"✅ Report saved: {output_path}")
    return report


# ============================================================
# MAIN — RUN FULL PIPELINE
# ============================================================

def run_comparison(
    lon: float,
    lat: float,
    historical_year: int = 2015,
    buffer_km: float = 2.0,
    gee_project: str = 'your-gee-project-id'
):
    """
    Full pipeline: fetch → compare → map → report
    
    Example usage:
        run_comparison(
            lon=73.8278,
            lat=15.4909,
            historical_year=2015,
            buffer_km=2.0,
            gee_project='my-gee-project'
        )
    """
    print("=" * 60)
    print(f"  PROPERTY CHANGE DETECTION")
    print(f"  Location : ({lat}, {lon})")
    print(f"  Comparing: {historical_year} vs 2024/2025")
    print(f"  Area     : {buffer_km}km radius")
    print("=" * 60)

    # 1. Init GEE
    initialize_gee(gee_project)

    # 2. Fetch images
    image_old, aoi = get_historical_image(lon, lat, historical_year, buffer_km)
    image_new, _   = get_current_image(lon, lat, buffer_km)

    # 3. Detect changes
    change_map, ndvi_diff, stats = detect_changes(image_old, image_new, aoi)

    # 4. Export images
    export_comparison_images(image_old, image_new, aoi)

    # 5. Build map
    build_interactive_map(lon, lat, image_old, image_new, change_map, stats, historical_year)

    # 6. Generate report
    report = generate_report(lon, lat, historical_year, stats)

    print("\n" + "=" * 60)
    print("  ✅ PIPELINE COMPLETE")
    print(f"  📄 Report   : ./output/change_report.json")
    print(f"  🗺️  Map      : ./output/comparison_map.html")
    print(f"  🖼️  Images   : ./output/image_historical.tif")
    print(f"                ./output/image_current.tif")
    print("=" * 60)

    return report


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == '__main__':

    # ---- CHANGE THESE VALUES ----
    LONGITUDE       = 73.8278      # Example: Panaji, Goa
    LATITUDE        = 15.4909
    HISTORICAL_YEAR = 2015         # 2010 or 2015
    BUFFER_KM       = 2.0          # Area radius in km
    GEE_PROJECT_ID  = 'your-gee-project-id'   # Your GEE project
    # -----------------------------

    run_comparison(
        lon=LONGITUDE,
        lat=LATITUDE,
        historical_year=HISTORICAL_YEAR,
        buffer_km=BUFFER_KM,
        gee_project=GEE_PROJECT_ID
    )