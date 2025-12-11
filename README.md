## MDT Footprint Prediction – Server & Frontend

This directory contains:
- **FastAPI backend** (`app.py`) that exposes the `/predict-footprint` endpoint.
- **Leaflet/Tailwind frontend** (`index.html`) that visualizes predicted geohash coverage.

### 1. Install dependencies (backend)

From this `server` folder:

```bash
pip install -r requirements.txt
```

If you don't have a `requirements.txt`, install at least:

```bash
pip install fastapi uvicorn torch pandas numpy geohash2 pyproj shapely rasterio scipy tqdm geopandas
```

### 2. Run the backend API

```bash
cd /server   # or this folder’s path
uvicorn app:app --reload --host 0.0.0.0 --port 8082
```

The frontend is configured to call:

```text
http://localhost:8082/predict-footprint
```

### 3. Open the frontend

1. Open `index.html` directly in your browser (double-click or `Open With > Browser`).
2. Wait for the map and sample cells to load.
3. Click **Test Connection** in the header to verify the backend is reachable.

### 4. Generate coverage

1. Click a cell marker on the map to populate the form on the right.
2. Adjust:
   - **Antenna Height**
   - **Azimuth**
   - **Tilt**
   - **Downlink Frequency** (525 / 1650 / 3750 MHz)
3. Click **Generate Geohash Coverage**.
4. Colored geohash boxes will appear on the map with popups showing RSRP/RSRQ.

### 5. Notes

- Ensure the `env_datasets` and `scalers` folders remain alongside `app.py` as expected.
- If you change the backend port, update `API_BASE` near the top of `index.html`.