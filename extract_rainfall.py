import xarray as xr
import pandas as pd
from pyproj import Transformer
import os

# -----------------------------
# CONFIGURATION
# -----------------------------

# Detector locations
detectors = {
    "54SB": (-27.485108, 153.03178),
    "59SB": (-27.493554, 153.036196),
    "64SB": (-27.497676, 153.039293),
    "66SB": (-27.501662, 153.039764),
    "68SB": (-27.505775, 153.039005),
    "69SB": (-27.5087478, 153.038873),
    "71SB": (-27.511408, 153.040146),
    "74SB": (-27.515036, 153.044729),
    "76SB": (-27.517872, 153.049957),
    "78SB": (-27.52143, 153.053147),
    "80SB": (-27.523928, 153.055108),
    "81SB": (-27.530185, 153.057382),
}

input_folder = "data_raw"
output_file = "outputs/all_rainfall_timeseries.csv"

# Transformer: Lat/Lon (EPSG:4326) → Albers Equal Area (EPSG:3577)
transformer = Transformer.from_crs("EPSG:4326", "EPSG:3577", always_xy=True)

# -----------------------------
# FUNCTION TO PROCESS ONE FILE
# -----------------------------
def process_nc_file(nc_file, detectors):
    ds = xr.open_dataset(nc_file)

    # Extract precipitation
    rain = ds["precipitation"]

    # Convert UTC → Brisbane and drop timezone
    times = pd.to_datetime(rain.time.values).tz_localize("UTC").tz_convert("Australia/Brisbane")
    times = times.tz_localize(None)  # naive datetime in Brisbane local time

    # Prepare dataframe
    df = pd.DataFrame({"Time": times})

    # Check grid units
    x_units = ds["x"].attrs.get("units", "km").lower()
    y_units = ds["y"].attrs.get("units", "km").lower()
    scale_factor = 1000.0 if "km" in x_units or "km" in y_units else 1.0

    # Extract rainfall for each detector
    for det, (lat, lon) in detectors.items():
        # Convert detector lat/lon → Albers x,y in meters
        x_m, y_m = transformer.transform(lon, lat)

        # Scale to match grid units
        x_grid = x_m / scale_factor
        y_grid = y_m / scale_factor

        # Find nearest grid cell
        ix = (abs(ds["x"].values - x_grid)).argmin()
        iy = (abs(ds["y"].values - y_grid)).argmin()

        # Extract time series
        ts = rain[:, iy, ix].values
        df[det] = ts

        # -----------------------------
        # DIAGNOSTIC: Check for all-zero values
        # -----------------------------
        if (ts == 0).all():
            print(f"⚠️  Detector {det} has all-zero precipitation values in {os.path.basename(nc_file)}")

    # Add filename/date for tracking
    df["SourceFile"] = os.path.basename(nc_file)
    return df


# -----------------------------
# MAIN LOOP (all files → one CSV)
# -----------------------------
all_files = sorted([os.path.join(input_folder, f) for f in os.listdir(input_folder) if f.endswith(".nc")])

all_dfs = []
for file in all_files:
    print(f"Processing {file} ...")
    df = process_nc_file(file, detectors)
    all_dfs.append(df)

# Merge into one big dataframe
final_df = pd.concat(all_dfs, ignore_index=True)

# Save as single CSV
os.makedirs(os.path.dirname(output_file), exist_ok=True)
final_df.to_csv(output_file, index=False)
print(f"\n✅ Saved merged rainfall time series: {output_file}")
