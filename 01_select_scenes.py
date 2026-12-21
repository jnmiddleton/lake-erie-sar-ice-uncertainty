"""
Step 2: find Sentinel-1 scenes over Lake Erie and keep the partly frozen dates.

What this script does, in order:
  1. Asks the Copernicus catalogue which Sentinel-1 images cover Lake Erie
     in each winter you chose (it only lists them, nothing big is downloaded).
  2. Downloads GLERL's daily ice concentration maps for the same winters.
  3. Works out the average ice cover of the lake on each day.
  4. Keeps only images taken on days when the lake was partly frozen.
  5. Saves two lists: every scene found, and the shortlist to download.

Output:
  data/scenes.csv                 all scenes found (for your records)
  data/scenes_selected.csv        shortlist to download in Step 3
  data/raw/labels/erie_<year>.nc  GLERL ice labels (reused in Step 6)
"""

# ---------- Libraries ----------
import os                    # file and folder handling
import urllib.request        # simple file downloads from a URL
import numpy as np           # numerical arrays and maths
import pandas as pd          # tables (like a spreadsheet in Python)
import requests              # talking to web services (the Copernicus catalogue)
import xarray as xr          # reading gridded NetCDF data (the ice maps)
from shapely.geometry import shape, box   # working with map shapes (footprints)


# ---------------- Settings: change these ----------------
# The winters to study. Each entry is: year: (first date, last date).
# Pick these from the Lake Erie maximum ice cover plot on the GLERL website.
WINTERS = {
    2019: ("2019-01-15", "2019-03-31"),
    2025: ("2025-01-15", "2025-03-31"),
}

# A scene must cover at least this share of the lake's bounding box.
# 0.3 = 30%. Scenes that only clip the edge of the lake are dropped.
MIN_OVERLAP = 0.3

# Keep only days when the average ice cover of the lake is in this range (%).
# Days that are fully open water (0%) or fully frozen (100%) teach the model
# little, because there is no ice edge or mixed area to learn from.
ICE_RANGE = (10, 90)

# Maximum number of scenes to keep per winter. If more qualify, the script
# keeps an evenly spread selection across the season.
MAX_PER_WINTER = 25
# ---------------------------------------------------------


# A rectangle around Lake Erie in longitude/latitude:
# box(west, south, east, north)
LAKE = box(-83.6, 41.3, -78.8, 43.0)

# Web addresses of the two data services:
# - the Copernicus Data Space catalogue (to search Sentinel-1 scenes)
# - GLERL's ERDDAP server (to download ice concentration maps as NetCDF)
CATALOGUE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
ERDDAP = "https://apps.glerl.noaa.gov/erddap/griddap/GL_Ice_Concentration_GCS.nc"

# Make sure the folder for the label files exists (no error if it already does).
os.makedirs("data/raw/labels", exist_ok=True)


def search_scenes(start, end):
    """List Sentinel-1 IW GRDH scenes over the lake between two dates."""
    # Build the search filter in the catalogue's query language (OData).
    # Each line adds one condition, and all of them must be true:
    flt = ("Collection/Name eq 'SENTINEL-1' "                 # Sentinel-1 only
           "and contains(Name,'IW_GRDH') "                    # IW mode, GRD high-res
           "and not contains(Name,'_COG') "                   # skip duplicate COG copies
           f"and OData.CSC.Intersects(area=geography'SRID=4326;{LAKE.wkt}') "  # overlaps lake
           f"and ContentDate/Start gt {start}T00:00:00.000Z "  # taken after start date
           f"and ContentDate/Start lt {end}T23:59:59.000Z")    # and before end date

    # Send the search. $orderby sorts by date; $top allows up to 1000 results.
    r = requests.get(CATALOGUE, params={"$filter": flt,
                                        "$orderby": "ContentDate/Start asc",
                                        "$top": 1000}, timeout=60)
    r.raise_for_status()      # stop with a clear error if the request failed

    # Turn the answer (JSON) into a table with one row per scene.
    rows = []
    for p in r.json()["value"]:
        footprint = shape(p["GeoFootprint"])   # the area the scene covers
        rows.append({
            "id": p["Id"],                      # catalogue ID, needed to download
            "name": p["Name"],                  # product name (contains the date/time)
            "start": p["ContentDate"]["Start"], # acquisition time (UTC)
            # Share of the lake box that this scene covers (0 to 1):
            "overlap": footprint.intersection(LAKE).area / LAKE.area,
        })
    return pd.DataFrame(rows)


def download_labels(year, start, end):
    """Download GLERL daily ice concentration for one winter (skips if present)."""
    out = f"data/raw/labels/erie_{year}.nc"
    if os.path.exists(out):   # already downloaded on an earlier run: reuse it
        return out

    # ERDDAP selects data with [start:step:end] for each dimension:
    # time, then latitude, then longitude. The latitude axis may be stored
    # south-to-north or north-to-south, and ERDDAP refuses the wrong order,
    # so the script simply tries both.
    for lat in ("[(41.3):1:(43.0)]", "[(43.0):1:(41.3)]"):
        q = f"?ice_concentration[({start}):1:({end})]{lat}[(-83.6):1:(-78.8)]"
        try:
            urllib.request.urlretrieve(ERDDAP + q, out)
            return out
        except Exception as e:
            last_error = e    # remember the error and try the other order
    raise RuntimeError(f"Label download failed for {year}: {last_error}")


def lake_mean_ice(label_file):
    """Daily lake-mean ice concentration (%), ignoring land and missing cells."""
    ice = xr.open_dataset(label_file)["ice_concentration"]
    # Keep only valid values (0–100%). Land and missing cells become NaN,
    # and NaN cells are ignored when taking the mean.
    ice = ice.where((ice >= 0) & (ice <= 100))
    # Average over the whole map for each day -> one number per day.
    daily = ice.mean(["latitude", "longitude"]).to_series()
    # Use plain dates (no time of day) so they can be matched to scene dates.
    daily.index = pd.to_datetime(daily.index).date
    return daily


def spread_evenly(d, n):
    """Keep at most n rows, spread evenly in time."""
    if len(d) <= n:
        return d
    # Pick n positions evenly spaced from the first row to the last.
    idx = np.linspace(0, len(d) - 1, n).round().astype(int)
    return d.iloc[idx]


# ---------- Main part: run the steps for each winter ----------
all_scenes, selected = [], []
for year, (start, end) in WINTERS.items():
    print(f"\n=== Winter {year} ===")

    # 1. Search the catalogue and drop scenes that barely touch the lake.
    scenes = search_scenes(start, end).assign(winter=year)
    scenes = scenes[scenes.overlap > MIN_OVERLAP].copy()
    scenes["date"] = pd.to_datetime(scenes.start).dt.date
    print(f"Scenes found over the lake: {len(scenes)}")

    # 2–3. Download the labels and get the lake's average ice cover per day,
    #      then attach that number to each scene by its date.
    daily = lake_mean_ice(download_labels(year, start, end))
    scenes["lake_mean_ice"] = scenes.date.map(daily)

    # 4. Keep partly frozen days, sorted by time, capped at MAX_PER_WINTER.
    mixed = scenes[scenes.lake_mean_ice.between(*ICE_RANGE)].sort_values("start")
    mixed = spread_evenly(mixed, MAX_PER_WINTER)
    print(f"Partly frozen scenes kept: {len(mixed)}")

    all_scenes.append(scenes)
    selected.append(mixed)

# 5. Combine the winters into one table each and save them as CSV files.
all_scenes = pd.concat(all_scenes, ignore_index=True)
selected = pd.concat(selected, ignore_index=True)
all_scenes.to_csv("data/scenes.csv", index=False)
selected.to_csv("data/scenes_selected.csv", index=False)

# Print a short summary so you can check the numbers.
print("\nShortlist per winter:")
print(selected.groupby("winter").size())
print("\nSaved data/scenes.csv and data/scenes_selected.csv")