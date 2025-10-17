# find_nearby_crashes.py
# Pull crashes within 1000 m of specified detector sites.
# Rainer’s project path assumed to be the current working dir.

import os
import glob
import math
import pandas as pd
import numpy as np
from pyproj import Transformer

# --- 1) Detector list (WGS84 lat/lon) ---
detectors = pd.DataFrame([
    {"Detector":"54SB","Latitude":-27.485108,"Longitude":153.031780},
    {"Detector":"59SB","Latitude":-27.493554,"Longitude":153.036196},
    {"Detector":"64SB","Latitude":-27.497676,"Longitude":153.039293},
    {"Detector":"66SB","Latitude":-27.501662,"Longitude":153.039764},
    {"Detector":"68SB","Latitude":-27.505775,"Longitude":153.039005},
    {"Detector":"69SB","Latitude":-27.5087478,"Longitude":153.038873},
    {"Detector":"71SB","Latitude":-27.511408,"Longitude":153.040146},
    {"Detector":"74SB","Latitude":-27.515036,"Longitude":153.044729},
    {"Detector":"76SB","Latitude":-27.517872,"Longitude":153.049957},
    {"Detector":"78SB","Latitude":-27.521430,"Longitude":153.053147},
    {"Detector":"80SB","Latitude":-27.523928,"Longitude":153.055108},
    {"Detector":"81SB","Latitude":-27.530185,"Longitude":153.057382},
])

# --- 2) Paths ---
PROJECT_DIR = os.path.abspath(os.getcwd())  # run from your project root
CRASH_DIR = os.path.join(PROJECT_DIR, "data_raw", "crashes")
OUT_DIR = os.path.join(PROJECT_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_CSV = os.path.join(OUT_DIR, "crashes_within_1km_of_detectors.csv")

# --- 3) Read all Excel crash files ---
files = sorted(glob.glob(os.path.join(CRASH_DIR, "*.xlsx")) + glob.glob(os.path.join(CRASH_DIR, "*.xls")))
if not files:
    raise FileNotFoundError(f"No Excel files found in {CRASH_DIR}")

dfs = []
for f in files:
    df = pd.read_excel(f, dtype="object")  # read as object, we’ll coerce numerics below
    df["__source_file"] = os.path.basename(f)
    dfs.append(df)

crashes = pd.concat(dfs, ignore_index=True)

# --- 4) Standardise coordinate columns (prefer Latitude/Longitude; else Y/X) ---
cols = {c.lower(): c for c in crashes.columns}

def coerce_numeric(series):
    return pd.to_numeric(series, errors="coerce")

if "latitude" in cols and "longitude" in cols:
    lat_col = cols["latitude"]
    lon_col = cols["longitude"]
else:
    # Use the final X/Y columns you mentioned (X=Longitude, Y=Latitude)
    # If duplicates exist, this picks the last occurrence automatically via dict above.
    if "x" not in cols or "y" not in cols:
        raise KeyError("Couldn't find Latitude/Longitude or X/Y columns in crash data.")
    lon_col = cols["x"]
    lat_col = cols["y"]

crashes["_lat"] = coerce_numeric(crashes[lat_col])
crashes["_lon"] = coerce_numeric(crashes[lon_col])

# Filter out impossible coordinates
crashes = crashes[(crashes["_lat"].between(-90, 90)) & (crashes["_lon"].between(-180, 180))].copy()

# --- 5) Project to metres (UTM Zone 56S: EPSG:32756) for accurate Euclidean distances ---
# Source CRS: WGS84 (EPSG:4326) with lon/lat order; set always_xy=True to use lon,lat
to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32756", always_xy=True)

# Crash points -> UTM
cx, cy = to_utm.transform(crashes["_lon"].to_numpy(), crashes["_lat"].to_numpy())
crashes["_x_m"] = cx
crashes["_y_m"] = cy

# Detector points -> UTM
dx, dy = to_utm.transform(detectors["Longitude"].to_numpy(), detectors["Latitude"].to_numpy())
detectors["_x_m"] = dx
detectors["_y_m"] = dy

# --- 6) Compute nearest detector + distance (vectorised) ---
# crashes: (N,2), detectors: (M,2)
C = np.column_stack([crashes["_x_m"].to_numpy(), crashes["_y_m"].to_numpy()])
D = np.column_stack([detectors["_x_m"].to_numpy(), detectors["_y_m"].to_numpy()])

# Squared distances to each detector
# (x - xd)^2 + (y - yd)^2 for all detector sites
diff_x = C[:, [0]] - D[None, :, 0]   # shape (N, M)
diff_y = C[:, [1]] - D[None, :, 1]   # shape (N, M)
dist2 = diff_x**2 + diff_y**2
min_idx = dist2.argmin(axis=1)
min_dist_m = np.sqrt(dist2[np.arange(dist2.shape[0]), min_idx])

crashes["nearest_detector"] = detectors["Detector"].to_numpy()[min_idx]
crashes["distance_m"] = min_dist_m

# --- 7) Keep only crashes within 1000 m of any detector ---
nearby = crashes[crashes["distance_m"] <= 1000].copy()

# Optional: keep a lean set of columns + original source
preferred_cols = [
    "nearest_detector", "distance_m",
    lat_col, lon_col,
    "__source_file"
]
# Keep also the original columns if you want – here we just put preferred first
final_cols = preferred_cols + [c for c in crashes.columns if c not in preferred_cols]
nearby = nearby[final_cols]

# --- 8) Save ---
nearby.to_csv(OUT_CSV, index=False)

print(f"Loaded {len(crashes)} crashes from {len(files)} files.")
print(f"Found {len(nearby)} crashes within 1,000 m of the provided detectors.")
print(f"Saved: {OUT_CSV}")
