from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
import pandas as pd
import numpy as np
import math
import geohash2
import pickle
import os
from pyproj import Proj, Transformer
import torch.nn.functional as F
import torch.nn as nn
from shapely.geometry import Point, Polygon
import rasterio
from rasterio.transform import rowcol
from scipy.spatial import cKDTree
from tqdm import tqdm
import geopandas as gpd

features = [
    'EARFCN_DL',
    'antenna_height',
    'azimuth',
    'tilt',
    'building_count',
    'total_road_length',
    'elevation',
    'NDVI',
    'population_density'
]

positional_encoding = ['x', 'y']

target = ['RSRP', 'RSRQ']

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.qkv_proj = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, S, D = x.shape
        qkv = self.qkv_proj(x).reshape(B, S, self.num_heads, 3 * self.d_k).transpose(1, 2)
        Q, K, V = qkv.chunk(3, dim=-1)
        scores = Q @ K.transpose(-2, -1) / np.sqrt(self.d_k)
        attn = F.softmax(scores, dim=-1)
        context = attn @ V
        context = context.transpose(1, 2).reshape(B, S, D)
        return self.out_proj(context)

class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.5):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.norm1(x + self.dropout(self.attn(x)))
        return self.norm2(x + self.dropout(self.ff(x)))

class SpatialCNNEncoder(nn.Module):
    def __init__(self, in_channels, hidden_channels=64, out_channels=64, kernel_size=3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1, groups=1),
            nn.ReLU(),
            nn.Conv1d(out_channels, out_channels, kernel_size=1),
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.encoder(x)
        return x.transpose(1, 2)

class CNNTransformerModel(nn.Module):
    def __init__(self, input_dim, output_dim,
                 d_model=64, num_heads=4, num_layers=6, d_ff=256):
        super().__init__()

        self.cnn_encoder = SpatialCNNEncoder(
            in_channels=input_dim,
            hidden_channels=64,
            out_channels=d_model
        )
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_proj = nn.Linear(2, d_model)
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff)
            for _ in range(num_layers)
        ])
        self.output_layer = nn.Linear(d_model, output_dim)

    def forward(self, x, pos):
        x = 0.7 * self.cnn_encoder(x) + 0.3 * self.input_proj(x)
        x = x + self.pos_proj(pos)
        for layer in self.layers:
            x = layer(x)

        return self.output_layer(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

inf_model = CNNTransformerModel(
    input_dim=len(features),
    output_dim=len(target),
    d_model=64,
    num_heads=4,
    num_layers=6,
    d_ff=256
).to(device)

best_model = torch.load(
    "./1209v1/best_model.pt",
    map_location=device
)

inf_model.load_state_dict(best_model["model_state_dict"])
inf_model.eval()

app = FastAPI(title="MDT Footprint Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def latlon_to_cartesian(df, site_lat, site_lon, lat_col, lon_col):
    """
    Convert lat/lon positions to Cartesian x, y relative to site location.
    """
    # Define a local projection centered at the site
    proj = Proj(proj='aeqd', lat_0=site_lat, lon_0=site_lon, datum='WGS84')
    transformer = Transformer.from_proj("epsg:4326", proj, always_xy=True)

    # Apply transformation
    xs, ys = transformer.transform(df[lon_col].values, df[lat_col].values)

    df['x'] = xs
    df['y'] = ys
    return df

def max_range(earfcn_dl, antenna_height):
    if earfcn_dl == 525:
        base_range = 5000
    elif earfcn_dl == 1650:
        base_range = 3000
    else:
        base_range = 1500
    return base_range + (antenna_height * 10)

def mirror_azimuth(az):
    az = az % 360
    if az <= 90:
        return az
    elif az <= 180:
        return 180 - az
    elif az <= 270:
        return az - 180
    else:
        return 360 - az

def create_sector_polygon(lat, lon, azimuth, radius_m, beamwidth=65, num_points=100):
    az_rad = math.radians(azimuth)
    half_bw = math.radians(beamwidth / 2)
    R = 6371000

    lats, lons = [], []
    for theta in np.linspace(az_rad - half_bw, az_rad + half_bw, num_points):
        d = radius_m
        lat2 = math.degrees(math.asin(
            math.sin(math.radians(lat)) * math.cos(d / R) +
            math.cos(math.radians(lat)) * math.sin(d / R) * math.cos(theta)
        ))

        lon2 = lon + math.degrees(math.atan2(
            math.sin(theta) * math.sin(d / R) * math.cos(math.radians(lat)),
            math.cos(d / R) - math.sin(math.radians(lat)) * math.sin(math.radians(lat2))
        ))

        lats.append(lat2)
        lons.append(lon2)

    points = [(lat, lon)] + list(zip(lats, lons)) + [(lat, lon)]
    return Polygon([(p[1], p[0]) for p in points])

def polygon_to_geohash8(polygon, precision=8, step_m=50):
    minx, miny, maxx, maxy = polygon.bounds

    lats = np.arange(miny, maxy, step_m / 111320)
    lons = np.arange(minx, maxx,
                     step_m / (111320 * math.cos(math.radians((miny + maxy) / 2))))

    geohashes = set()
    for lat in lats:
        for lon in lons:
            if polygon.contains(Point(lon, lat)):
                geohashes.add(geohash2.encode(lat, lon, precision))

    return list(geohashes)

def prepare_prediction_tensor(df, seq_len, feature_cols, pos_cols):
    N = (len(df) // seq_len) * seq_len
    if N == 0:
        raise ValueError("Not enough rows in prediction_df_processed for one full sequence.")

    df = df.iloc[:N]
    num_seq = N // seq_len

    X_tensor = torch.tensor(df[feature_cols].values, dtype=torch.float32).view(num_seq, seq_len, -1)
    pos_tensor = torch.tensor(df[pos_cols].values, dtype=torch.float32).view(num_seq, seq_len, -1)
    return X_tensor, pos_tensor

def enrich_with_environmental_features(prediction_df,
                                       building_data_file,
                                       road_data_file,
                                       elevation_raster_file,
                                       ndvi_files,
                                       population_file):
    """
    Enrich prediction_df with building_count, total_road_length,
    elevation, NDVI, and population_density features.

    Args:
        prediction_df (pd.DataFrame): must contain 'Geohash'
        building_data_file (str): path to OSM buildings shapefile
        road_data_file (str): path to OSM roads shapefile
        elevation_raster_file (str): path to elevation .tif
        ndvi_files (list): list of NDVI raster .tif files
        population_file (str): path to population density CSV

    Returns:
        pd.DataFrame: enriched prediction_df
    """
    tqdm.pandas()

    # --- Buildings ---
    building_data = gpd.read_file(building_data_file)
    if building_data.crs is None:
        building_data = building_data.set_crs("EPSG:4326")
    building_data = building_data.to_crs("EPSG:4326")
    building_data["Centroid"] = building_data.geometry.centroid
    building_data['Geohash'] = building_data["Centroid"].progress_apply(
        lambda pt: geohash2.encode(pt.y, pt.x, precision=8))
    building_counts = building_data.groupby('Geohash').size().reset_index(name='building_count')
    prediction_df = prediction_df.merge(building_counts, on='Geohash', how='left')
    prediction_df['building_count'] = prediction_df['building_count'].fillna(0).astype(int)

    # --- Roads ---
    road_data = gpd.read_file(road_data_file)
    road_data = road_data.set_crs("EPSG:4326", allow_override=True).to_crs("EPSG:5234")
    road_data['length_m'] = road_data.geometry.length
    road_data['centroid'] = road_data.geometry.centroid
    centroids_geo = gpd.GeoSeries(road_data["centroid"], crs="EPSG:5234").to_crs("EPSG:4326")
    road_data["Geohash"] = centroids_geo.apply(lambda pt: geohash2.encode(pt.y, pt.x, precision=8))
    road_grouped = road_data.groupby("Geohash").agg(total_road_length=("length_m", "sum")).reset_index()
    prediction_df = prediction_df.merge(road_grouped, on="Geohash", how="left")
    prediction_df['total_road_length'] = prediction_df['total_road_length'].fillna(0).astype(int)

    # --- Elevation ---
    def geohash_to_latlon_center(gh):
        lat, lon, _, _ = geohash2.decode_exactly(gh)
        return lat, lon
    prediction_df['lat'], prediction_df['lon'] = zip(*prediction_df['Geohash'].map(geohash_to_latlon_center))

    def get_raster_value(raster, lon, lat):
        try:
            coords = [(lon, lat)]
            for val in raster.sample(coords):
                return val[0] if val[0] != raster.nodata else np.nan
        except:
            return np.nan

    with rasterio.open(elevation_raster_file) as elev_src:
        prediction_df['elevation'] = prediction_df.progress_apply(
            lambda row: get_raster_value(elev_src, row['lon'], row['lat']), axis=1
        )

    # --- NDVI ---
    rasters = []
    for file in ndvi_files:
        src = rasterio.open(file)
        data = src.read(1).astype(np.float32) / 65535.0
        rasters.append((src, data))

    def get_ndvi(lat, lon):
        for src, ndvi_data in rasters:
            try:
                row, col = rowcol(src.transform, lon, lat)
                if (0 <= row < ndvi_data.shape[0]) and (0 <= col < ndvi_data.shape[1]):
                    return float(ndvi_data[row, col])
            except:
                continue
        return np.nan

    prediction_df["NDVI"] = prediction_df.progress_apply(
        lambda row: get_ndvi(row["lat"], row["lon"]), axis=1
    )

    # --- Population density ---
    df_pop = pd.read_csv(population_file)
    gdf = gpd.GeoDataFrame(prediction_df,
                           geometry=gpd.points_from_xy(prediction_df.lon, prediction_df.lat),
                           crs="EPSG:4326").to_crs("EPSG:5234")
    gdf_pop = gpd.GeoDataFrame(df_pop,
                               geometry=gpd.points_from_xy(df_pop.X, df_pop.Y),
                               crs="EPSG:4326").to_crs("EPSG:5234")
    points = np.array(list(zip(gdf.geometry.x, gdf.geometry.y)))
    pop_points = np.array(list(zip(gdf_pop.geometry.x, gdf_pop.geometry.y)))
    population_tree = cKDTree(pop_points)
    distances, indices = population_tree.query(points, distance_upper_bound=1000)

    prediction_df['population_density'] = [gdf_pop.iloc[i]['Z'] if i < len(gdf_pop) else 0
                                           for i in tqdm(indices)]

    # --- Cleanup ---
    return prediction_df.drop(columns=['lat', 'lon'], errors='ignore')

def add_geohash_centroids(prediction_df, geohash_col="Geohash"):
    """
    Adds centroid latitude and longitude of geohashes in prediction_df.

    Args:
        prediction_df (pd.DataFrame): must contain a 'Geohash' column
        geohash_col (str): name of the column with geohash strings (default: "Geohash")

    Returns:
        pd.DataFrame: with two new columns 'lat' and 'lon'
    """
    def geohash_to_latlon_center(gh):
        lat, lon, _, _ = geohash2.decode_exactly(gh)
        return lat, lon

    prediction_df = prediction_df.copy()
    prediction_df['lat'], prediction_df['lon'] = zip(*prediction_df[geohash_col].map(geohash_to_latlon_center))
    return prediction_df

def latlon_center_to_geohash(lat, lon, precision=8):
    return geohash2.encode(lat, lon, precision)

class FootprintRequest(BaseModel):
    cell_id: str
    site_latitude: float
    site_longitude: float
    azimuth: int
    tilt: int
    antenna_height: int
    EARFCN_DL: int

@app.post("/predict-footprint")
def predict_footprint(req: FootprintRequest):
    
    r_max = max_range(req.EARFCN_DL, req.antenna_height)
    poly = create_sector_polygon(
        req.site_latitude,
        req.site_longitude,
        req.azimuth,
        r_max
    )

    geohashes = polygon_to_geohash8(poly)
    if len(geohashes) == 0:
        return {"cell_id": req.cell_id, "points": []}

    df = pd.DataFrame({
        "Geohash": geohashes,
        "Cell_ID": req.cell_id,
        "Site_latitude": req.site_latitude,
        "Site_longitude": req.site_longitude,
        "azimuth": req.azimuth,
        "tilt": req.tilt,
        "antenna_height": req.antenna_height,
        "EARFCN_DL": req.EARFCN_DL
    })

    df = enrich_with_environmental_features(
        df,
        building_data_file="./env_datasets/gis_osm_buildings_a_free_1.shp",
        road_data_file="./env_datasets/gis_osm_roads_free_1.shp",
        elevation_raster_file="./env_datasets/elevation.tif",
        ndvi_files=[
            "./env_datasets/ndvi_west.tiff",
            "./env_datasets/ndvi_east.tiff"
        ],
        population_file="./env_datasets/population_density.csv"
    )

    df = add_geohash_centroids(df)

    df = latlon_to_cartesian(
        df,
        req.site_latitude,
        req.site_longitude,
        lat_col="lat",
        lon_col="lon"
    )

    df["angle_deg"] = np.degrees(np.arctan2(df["y"], df["x"])) % 360
    df["folded_angle"] = df["angle_deg"].progress_apply(mirror_azimuth)
    df["rotation_angle_deg"] = -(df["angle_deg"] - df["folded_angle"])
    df["rotation_angle_rad"] = np.deg2rad(df["rotation_angle_deg"])

    cos_a = np.cos(df["rotation_angle_rad"])
    sin_a = np.sin(df["rotation_angle_rad"])
    x_new = df["x"] * cos_a - df["y"] * sin_a
    y_new = df["x"] * sin_a + df["y"] * cos_a

    df["x"] = x_new
    df["y"] = y_new

    df = df.drop(columns=[
        "angle_deg",
        "folded_angle",
        "rotation_angle_deg",
        "rotation_angle_rad"
    ])

    scaler_dir = "./scalers/"
    with open(os.path.join(scaler_dir, 'feature_scalers.pkl'), 'rb') as f:
        feature_scalers = pickle.load(f)
    print("Feature scalers loaded successfully.")
    with open(os.path.join(scaler_dir, 'target_scalers.pkl'), 'rb') as f:
        target_scalers = pickle.load(f)
    print("Target scalers loaded successfully.")

    for col in features:
        df[col] = feature_scalers[col].transform(df[[col]])

    try:
        X_pred, pos_pred = prepare_prediction_tensor(
            df,
            seq_len=256,
            feature_cols=features,
            pos_cols=["x", "y"]
        )
    except ValueError:
        return {"cell_id": req.cell_id, "points": []}

    with torch.no_grad():
        X_pred, pos_pred = X_pred.to(device), pos_pred.to(device)
        preds = inf_model(X_pred, pos_pred).cpu().numpy()

    preds_flat = preds.reshape(-1, preds.shape[-1])
    preds_df = pd.DataFrame(preds_flat, columns=target)

    for col in target:
        preds_df[col] = target_scalers[col].inverse_transform(preds_df[[col]])

    df = df.iloc[:len(preds_df)].copy()
    df[["RSRP", "RSRQ"]] = preds_df[["RSRP", "RSRQ"]]

    for col in features:
        df[col] = feature_scalers[col].inverse_transform(df[[col]])

    response = [
        {
            "lat": float(row["lat"]),
            "lng": float(row["lon"]),
            "Geohash": latlon_center_to_geohash(float(row["lat"]), float(row["lon"])),
            "rsrp": float(row["RSRP"]),
            "rsrq": float(row["RSRQ"])
        }
        for _, row in df.iterrows()
    ]

    return {
        "cell_id": req.cell_id,
        "points": response
    }