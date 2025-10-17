import os
import pandas as pd

# -------------------------------
# CONFIGURATION
# -------------------------------
traffic_root = "traffic_data"
rainfall_file = "outputs/all_rainfall_timeseries.csv"
output_file = "outputs/merged_traffic_rainfall.csv"

# Only include detectors we have data for
all_detectors = ["54SB","59SB","64SB","66SB","68SB","69SB","74SB","76SB","78SB","80SB","81SB"]

# -------------------------------
# FUNCTION: Load and aggregate traffic data
# -------------------------------
def load_traffic(detector_folder, detector_name):
    print(f"📊 Processing {detector_name} ...")
    all_files = sorted([
        os.path.join(detector_folder, f)
        for f in os.listdir(detector_folder)
        if f.endswith(".csv")
    ])

    dfs = []
    for file in all_files:
        df = pd.read_csv(file)
        df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
        df = df.dropna(subset=["Time"])

        # Convert to 15-min intervals
        df = df.set_index("Time").resample("15T").mean().reset_index()
        dfs.append(df)

    # Combine all days
    if not dfs:
        print(f"⚠️ No data found for {detector_name}")
        return None

    det_df = pd.concat(dfs, ignore_index=True)
    det_df["Detector"] = detector_name
    return det_df

# -------------------------------
# FUNCTION: Merge rainfall + traffic
# -------------------------------
def merge_traffic_with_rainfall():
    # Load rainfall dataset
    rain = pd.read_csv(rainfall_file)
    rain["Time"] = pd.to_datetime(rain["Time"])

    # Build traffic dataframe for all detectors
    traffic_dfs = []
    for det in all_detectors:
        det_folder = os.path.join(traffic_root, det)
        if not os.path.exists(det_folder):
            print(f"⚠️ Missing folder for {det}, skipping.")
            continue
        df = load_traffic(det_folder, det)
        if df is not None:
            traffic_dfs.append(df)

    traffic_all = pd.concat(traffic_dfs, ignore_index=True)
    print(f"✅ Combined traffic data shape: {traffic_all.shape}")

    # Merge rainfall and traffic by time and detector
    merged = []
    for det in all_detectors:
        if det not in rain.columns:
            print(f"⚠️ {det} not found in rainfall CSV, skipping merge for this detector.")
            continue

        sub_traffic = traffic_all[traffic_all["Detector"] == det]
        merged_df = pd.merge_asof(
            sub_traffic.sort_values("Time"),
            rain[["Time", det]].sort_values("Time"),
            on="Time",
            direction="nearest"
        )
        merged_df.rename(columns={det: "Rainfall_mm"}, inplace=True)
        merged.append(merged_df)

    final_df = pd.concat(merged, ignore_index=True)

    # Save output
    final_df.to_csv(output_file, index=False)
    print(f"\n✅ Merged rainfall + traffic saved to: {output_file}")

    # Sanity check
    print("\n🔎 Quick check:")
    print(final_df.groupby("Detector")["Rainfall_mm"].describe())

# -------------------------------
# RUN SCRIPT
# -------------------------------
if __name__ == "__main__":
    merge_traffic_with_rainfall()
