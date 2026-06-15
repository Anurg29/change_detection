# 🛰️ Property Change Detection System — India

> AI-powered property and land-use change detection using high-resolution aerial imagery and Meta's Segment Anything Model (SAM).  
> Built for **Sthapatya Consultants India Pvt. Ltd.**

---

## 📌 What This Does

Given any location in India and two years, this system:

1. **Fetches high-resolution imagery** for both years (ESRI Wayback / Google Earth Engine)
2. **Segments every rooftop** using Meta's SAM AI model
3. **Compares Year A vs Year B** — finds all newly constructed structures
4. **Marks changes** with red polygons/rectangles on the target image
5. **Outputs** a side-by-side comparison image, an interactive map, and a downloadable JSON report

---

## 🚨 Core Problem Solved

Previous systems used **Google Earth Engine (GEE) satellite data** which has poor resolution in dense areas:

| Data Source | Resolution | Dense Area (Slums/Chawls) |
|---|---|---|
| Landsat (GEE) | 30m/pixel | ❌ Buildings invisible |
| Sentinel-2 (GEE) | 10m/pixel | ❌ Misses small structures |
| **ESRI Tiles (this system)** | **0.3–0.6m/pixel** | **✅ Every building visible** |

**Fix:** Replace GEE satellite images with free **ESRI World Imagery Tiles** (30× better resolution) for dense area detection.

---

## 🏗️ Architecture

```
User Input: Location + Year A + Year B
            │
            ▼
┌───────────────────────────────────────┐
│  LAYER 1 — Image Fetching             │
│  ┌─────────────────┐ ┌─────────────┐  │
│  │ ESRI Wayback    │ │ GEE (Landsat│  │
│  │ 0.3–0.6m/px     │ │ /Sentinel)  │  │
│  │ Dense Areas ✅  │ │ Rural Areas │  │
│  └─────────────────┘ └─────────────┘  │
└───────────────────────────────────────┘
            │
            ▼
┌───────────────────────────────────────┐
│  LAYER 2 — AI Segmentation            │
│  Meta SAM (Segment Anything Model)    │
│  Detects individual rooftop shapes    │
└───────────────────────────────────────┘
            │
            ▼
┌───────────────────────────────────────┐
│  LAYER 3 — Change Detection           │
│  IoU comparison: Year A vs Year B     │
│  New building = IoU < 0.1 threshold   │
└───────────────────────────────────────┘
            │
            ▼
┌───────────────────────────────────────┐
│  LAYER 4 — Streamlit Web App          │
│  Side-by-side viewer + Map + Report   │
└───────────────────────────────────────┘
```

---

## 🎯 Detection Modes & Accuracy

| Mode | Data Source | Resolution | Dense Area Accuracy |
|---|---|---|---|
| 🏙️ **Dense Area — ESRI + SAM** | ESRI Wayback | 0.3–0.6m | **70–85%** |
| Auto (GEE + SAM) | GEE Satellite | 10–30m | 55–65% |
| GEE + NDBI Only | GEE Satellite | 10–30m | 35–50% |

> For slums, chawls, and dense urban areas — always use **Dense Area mode**.

---

## 📁 Project Structure

```
change_detection/
├── updated/
│   └── updates_code.py          ← MAIN FILE — run this
├── experiment/
│   ├── change_detection.py      ← Old version (GEE + NDBI only)
│   ├── change_detection_1.py    ← Old version v2 (GEE + SAM)
│   └── new.py                   ← Old version v3
├── .gitignore
└── README.md
```

> ⚠️ `sam_vit_b_01ec64.pth` (357MB SAM weights) is **not included** in this repo.  
> Download separately — see Setup Step 4 below.

---

## ⚙️ Setup — New System

### Step 1 — Clone the repository
```bash
git clone https://github.com/Anurg29/change_detection.git
cd change_detection
```

### Step 2 — Install Python packages
```bash
pip install streamlit earthengine-api geemap opencv-python numpy pillow \
            pandas openpyxl requests torch torchvision streamlit-folium folium
```

### Step 3 — Install SAM (Meta AI — not on PyPI)
```bash
pip install git+https://github.com/facebookresearch/segment-anything.git
```

### Step 4 — Download SAM model weights (~357MB, one time only)

**Mac / Linux:**
```bash
cd updated/
curl -L -o sam_vit_b_01ec64.pth \
  https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
```

**Windows (PowerShell):**
```powershell
cd updated\
Invoke-WebRequest -Uri "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth" `
  -OutFile "sam_vit_b_01ec64.pth"
```

### Step 5 — Update SAM path in code
Open `updated/updates_code.py` and update **line 47**:

```python
# Mac/Linux:
SAM_CHECKPOINT = "/full/path/to/change_detection/updated/sam_vit_b_01ec64.pth"

# Windows:
SAM_CHECKPOINT = "C:/Users/username/change_detection/updated/sam_vit_b_01ec64.pth"
```

### Step 6 — Run the app
```bash
cd updated/
python3 -m streamlit run updates_code.py
```

Open browser: **http://localhost:8501**

---

## 🌐 Google Earth Engine Setup (Optional)

Only required for **GEE modes** (not needed for Dense Area / ESRI mode).

```bash
# Authenticate (opens browser — sign in with Google account)
python3 -c "import ee; ee.Authenticate()"
```

Then update `GEE_PROJECT_ID` on line 46 of `updates_code.py`:
```python
GEE_PROJECT_ID = "your-gee-project-id"
```

> Get a free GEE project at: https://earthengine.google.com/

---

## 🖥️ How to Use the App

1. Open **http://localhost:8501**
2. **Location** → Enter any address, city, village (e.g. `Badnera, Amravati, Maharashtra`)
3. **Detection Mode** → Select `🏙️ Dense Area — ESRI Tiles + SAM` for slums/chawls
4. **Baseline Year** → Older year (e.g. `2018`)
5. **Target Year** → Recent year (e.g. `2023`)
6. **Buffer** → Area radius: `500m` = single plot, `1000m` = neighbourhood
7. **ESRI Tile Zoom** → `18` recommended (~0.6m/pixel)
8. Click **🚀 Detect Changes**

### Output

| Panel | Description |
|---|---|
| Left image | Original baseline (Year A) — no markings |
| Right image | Target (Year B) — 🔴 red polygons = new construction |
| Tab: Interactive Map | Folium map centered on location |
| Tab: Download Report | PNG comparison image + JSON report |

---

## 🔑 Key Configuration (updates_code.py)

| Variable | Default | Description |
|---|---|---|
| `GEE_PROJECT_ID` | `""` | Your Google Earth Engine project ID |
| `SAM_CHECKPOINT` | (path) | Full path to `sam_vit_b_01ec64.pth` |
| `SAM_MODEL_TYPE` | `vit_b` | SAM variant: `vit_b` (fast) or `vit_h` (best) |
| `IMAGE_SIZE_PX` | `1024` | Output image resolution |
| `MIN_BUILDING_PX` | `20` | Minimum area (pixels) to count as a building |
| `CHANGE_IOU_THRESHOLD` | `0.1` | IoU below this = new building detected |

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `streamlit` | Web application frontend |
| `segment-anything` | Meta SAM AI model |
| `torch` / `torchvision` | PyTorch (SAM runtime) |
| `earthengine-api` | Google Earth Engine API |
| `geemap` | GEE + interactive maps |
| `opencv-python` | Image processing |
| `folium` / `streamlit-folium` | Interactive Leaflet maps |
| `numpy` | Array operations |
| `requests` | ESRI tile HTTP fetching |
| `pillow` | Image save/export |

---

## 🚀 Quick Start (Copy-Paste)

```bash
# 1. Clone
git clone https://github.com/Anurg29/change_detection.git
cd change_detection

# 2. Install packages
pip install streamlit earthengine-api geemap opencv-python numpy pillow \
            pandas openpyxl requests torch torchvision streamlit-folium folium
pip install git+https://github.com/facebookresearch/segment-anything.git

# 3. Download SAM weights
cd updated
curl -L -o sam_vit_b_01ec64.pth \
  https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth

# 4. Run
python3 -m streamlit run updates_code.py
```

---

## 👥 Team

**Sthapatya Consultants India Pvt. Ltd.**  
Property & Land Survey — Amravati, Maharashtra, India

---

## 📄 License

Internal use only — Sthapatya Consultants India Pvt. Ltd.
