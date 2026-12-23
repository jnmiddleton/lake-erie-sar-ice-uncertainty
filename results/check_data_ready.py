"""
Full data check before Step 6 (building patches).

Part A  Labels and ERA5 per winter:
        dates, value ranges, lake-mean ice, ERA5 variables, temperature and wind
        ranges, label coverage of every scene date, and a label map per winter.
Part B  Every selected scene has a processed GeoTIFF from SNAP.
Part C  Each GeoTIFF: 3 bands, EPSG:32617, 80 m pixels, sensible VV/VH/angle
        values, SAR coverage of the lake, label and ERA5 for that time.
Part D  Preview of how many 256 x 256 patches Step 6 will produce.
Part E  Quick-look image per scene (radar + label outline) to check alignment.

Output:
  results/check_labels_<year>.png  label map for the first scene date of each winter
  results/qa/<scene>.png           quick-look image per scene
  results/step6_readiness.csv      one row per scene with all numbers
  A final READY / NOT READY message with a list of problems.
"""
import glob
import os
import re
import shutil

import matplotlib
matplotlib.use("Agg")                    # save images to files, don't open windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rioxarray                         # noqa: F401  (adds .rio to xarray)
import xarray as xr
from rasterio.enums import Resampling

WINTERS = [2019, 2025]
P = 256                                  # patch size used in Step 6
os.makedirs("results/qa", exist_ok=True)

problems = []
def problem(msg):
    """Remember a problem and print it straight away."""
    problems.append(msg)
    print("  PROBLEM:", msg)


# Shortlist of scenes from Step 2. Times are stored in UTC: remove the time zone
# so they can be compared with the label and ERA5 times.
sel = pd.read_csv("data/scenes_selected.csv")
sel["time"] = pd.to_datetime(sel.start).dt.tz_convert(None)
sel["base"] = sel.name.str.replace(".SAFE", "", regex=False)


# ---------------------------------------------------------------
# A. Labels and ERA5 per winter
# ---------------------------------------------------------------
labels, era5 = {}, {}
for year in WINTERS:
    print(f"\n========== A. Winter {year}: labels and ERA5 ==========")

    # ---- GLERL ice labels ----
    lab = xr.open_dataset(f"data/raw/labels/erie_{year}.nc")["ice_concentration"]
    lab = lab.where((lab >= 0) & (lab <= 100))            # keep valid 0-100 % only
    labels[year] = lab
    daily = lab.mean(["latitude", "longitude"])
    print("LABELS")
    print("  dimensions:", dict(lab.sizes))
    print("  dates:", str(lab.time.values[0])[:10], "to", str(lab.time.values[-1])[:10])
    print(f"  values: {float(lab.min()):.0f} to {float(lab.max()):.0f} %  (expect 0 to 100)")
    print(f"  lake-mean ice: max {float(daily.max()):.0f} %  (expect clearly above 0)")
    if float(lab.max()) < 50:
        problem(f"{year}: labels never exceed 50 % ice - is this the right winter?")

    # ---- ERA5 ----
    era = xr.open_dataset(f"data/raw/era5/erie_{year}.nc")
    if "valid_time" not in era.dims and "time" in era.dims:
        era = era.rename(time="valid_time")               # same name as Step 6 uses
    era5[year] = era
    print("ERA5")
    print("  variables:", list(era.data_vars))
    print("  times:", str(era.valid_time.values[0])[:16], "to", str(era.valid_time.values[-1])[:16])
    for v in ["u10", "v10", "t2m"]:
        if v not in era:
            problem(f"{year}: ERA5 variable {v} missing")
    if all(v in era for v in ["u10", "v10", "t2m"]):
        t2m = era["t2m"] - 273.15                          # Kelvin -> degrees C
        wind = np.hypot(era["u10"], era["v10"])            # wind speed from u and v
        print(f"  2 m temperature: {float(t2m.min()):.0f} to {float(t2m.max()):.0f} C  (expect about -30 to +15 in Jan-Mar)")
        print(f"  10 m wind: {float(wind.min()):.1f} to {float(wind.max()):.1f} m/s  (expect about 0 to 25)")

    # ---- Does every selected scene date have a label? ----
    scenes = sel[sel.winter == year]
    label_dates = set(pd.to_datetime(lab.time.values).date)
    missing = [d for d in scenes.time.dt.date if d not in label_dates]
    print("SCENE DATES WITHOUT A LABEL:", missing if missing else "none  (good)")
    for d in missing:
        problem(f"{year}: no label for scene date {d}")

    # ---- Label map for the first scene date of this winter ----
    if len(scenes):
        first = scenes.time.min().normalize()
        lab.sel(time=first, method="nearest").plot(cmap="Blues_r", vmin=0, vmax=100)
        plt.title(f"GLERL ice concentration, {first.date()}")
        plt.savefig(f"results/check_labels_{year}.png", dpi=150)
        plt.close()
        print(f"  map saved: results/check_labels_{year}.png")


# ---------------------------------------------------------------
# B. Does every selected scene have a GeoTIFF?
# ---------------------------------------------------------------
print("\n========== B. Selected scenes vs processed files ==========")
selected = set(sel.base)
tifs = {os.path.basename(f)[:-4] for f in glob.glob("data/processed/s1/*.tif")}
print(f"  selected scenes: {len(selected)}   processed GeoTIFFs: {len(tifs)}")
for name in sorted(selected - tifs):
    problem(f"no GeoTIFF for {name} (SNAP not run or failed)")
for name in sorted(tifs - selected):
    print("  note: extra GeoTIFF not in the shortlist:", name)


# ---------------------------------------------------------------
# C, D, E. Check each GeoTIFF
# ---------------------------------------------------------------
print("\n========== C. Checking each GeoTIFF ==========")
rows = []
for name in sorted(tifs & selected):
    path = f"data/processed/s1/{name}.tif"
    short = name[17:32]                                    # e.g. 20190122T232408
    print(f"\n  {short}")
    row = {"scene": name, "size_MB": round(os.path.getsize(path) / 1e6, 1)}

    # Time and winter from the file name (UTC, no time zone attached)
    t = pd.to_datetime(re.search(r"_(\d{8}T\d{6})_", name).group(1))
    year = t.year
    row["time"] = t
    if year not in labels:
        problem(f"{short}: winter {year} is not in WINTERS")
        continue

    # --- Open the GeoTIFF and check its structure ---
    da = rioxarray.open_rasterio(path, masked=True).astype("float32")
    if da.sizes["band"] != 3:
        problem(f"{short}: {da.sizes['band']} bands instead of 3")
        continue
    epsg = da.rio.crs.to_epsg() if da.rio.crs else None
    res = tuple(round(abs(r)) for r in da.rio.resolution())
    row.update(epsg=epsg, pixel_m=res[0], height=da.sizes["y"], width=da.sizes["x"])
    if epsg != 32617:
        problem(f"{short}: projection is EPSG:{epsg}, expected 32617")
    if res != (80, 80):
        problem(f"{short}: pixel size {res} m, expected 80 x 80")
    vv, vh, inc = da[0], da[1], da[2]
    inc = inc.where(inc > 0)                               # 0 outside the swath = no data

    # --- Label for this date, regridded onto the SAR grid (as in Step 6) ---
    try:
        lab_day = labels[year].sel(time=t.normalize() + pd.Timedelta("12h"),
                                   method="nearest", tolerance=pd.Timedelta("1D"))
    except KeyError:
        problem(f"{short}: no label within 1 day of the acquisition")
        continue
    lab_day = (lab_day.rename(longitude="x", latitude="y")
                      .rio.write_crs("EPSG:4326").rio.write_nodata(np.nan))
    lab_r = lab_day.rio.reproject_match(vv, resampling=Resampling.nearest)
    lake = np.isfinite(lab_r.values)                       # lake pixels on the SAR grid
    sar_ok = np.isfinite(vv.values) & np.isfinite(vh.values) & np.isfinite(inc.values)

    row["lake_pixels"] = int(lake.sum())
    if not lake.any():
        problem(f"{short}: label does not overlap the image (projection/alignment problem)")
        continue
    row["sar_coverage_of_lake"] = round(float(sar_ok[lake].mean()), 2)
    if row["sar_coverage_of_lake"] < 0.3:
        print("  note: image covers less than 30 % of the lake (fine, just fewer patches)")

    # --- Value checks over the lake (valid pixels inside the swath only) ---
    both = lake & sar_ok
    if not both.any():
        problem(f"{short}: no valid SAR pixels over the lake")
        continue
    vv_med = float(np.median(vv.values[both]))
    vh_med = float(np.median(vh.values[both]))
    inc_vals = inc.values[both]                            # angles over valid lake pixels
    inc_min, inc_max = float(inc_vals.min()), float(inc_vals.max())
    row.update(VV_median_dB=round(vv_med, 1), VH_median_dB=round(vh_med, 1),
               inc_min=round(inc_min, 1), inc_max=round(inc_max, 1),
               lake_mean_ice=round(float(np.nanmean(lab_r.values[lake])), 1))
    if not -35 < vv_med < 5:
        problem(f"{short}: VV median {vv_med:.1f} dB is outside -35 to 5 (not in dB? bands swapped?)")
    if vh_med >= vv_med:
        problem(f"{short}: VH is not lower than VV - band order may be wrong")
    if not (25 < inc_min and inc_max < 50):
        problem(f"{short}: band 3 ({inc_min:.0f}-{inc_max:.0f}) does not look like an incidence angle")

    # --- ERA5 at the acquisition hour, lake centre ---
    try:
        e = era5[year].sel(valid_time=t.round("h"), method="nearest",
                           tolerance=pd.Timedelta("1h"))
        e = e.interp(longitude=-81.2, latitude=42.2)
        row["wind_ms"] = round(float(np.hypot(e.u10, e.v10)), 1)
        row["t2m_C"] = round(float(e.t2m) - 273.15, 1)
    except KeyError:
        problem(f"{short}: no ERA5 data within 1 hour of the acquisition")

    # --- D. Patch preview (same rule as Step 6: >= 50 % usable lake) ---
    ny, nx = (both.shape[0] // P) * P, (both.shape[1] // P) * P
    blocks = both[:ny, :nx].reshape(ny // P, P, nx // P, P).mean(axis=(1, 3))
    row["patches_preview"] = int((blocks >= 0.5).sum())
    print(f"  VV {vv_med:.1f} dB, VH {vh_med:.1f} dB, angle {inc_min:.0f}-{inc_max:.0f} deg, "
          f"lake ice {row['lake_mean_ice']} %, patches ~{row['patches_preview']}")

    # --- E. Quick-look image: radar with label outline, and the label ---
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].imshow(vv.values, cmap="gray", vmin=-30, vmax=0)
    ax[0].contour(lake, levels=[0.5], colors="cyan", linewidths=0.5)   # lake outline from labels
    ax[0].set_title(f"VV (dB) + label lake outline, {t:%Y-%m-%d}")
    im = ax[1].imshow(lab_r.values, cmap="Blues_r", vmin=0, vmax=100)
    ax[1].set_title("GLERL ice concentration (%) on SAR grid")
    fig.colorbar(im, ax=ax[1], shrink=0.8)
    for a in ax:
        a.set_axis_off()
    fig.tight_layout()
    fig.savefig(f"results/qa/{short}.png", dpi=100)
    plt.close(fig)

    rows.append(row)


# ---------------------------------------------------------------
# Summary
# ---------------------------------------------------------------
table = pd.DataFrame(rows)
table.to_csv("results/step6_readiness.csv", index=False)
print("\n========== Summary per winter ==========")
if len(table):
    table["winter"] = pd.to_datetime(table.time).dt.year
    print(table.groupby("winter").agg(scenes=("scene", "size"),
                                       patches_preview=("patches_preview", "sum"),
                                       mean_lake_ice=("lake_mean_ice", "mean")).round(1))
    for year, n in table.groupby("winter").patches_preview.sum().items():
        if n < 150:
            print(f"  note: winter {year} gives only ~{n} patches - consider adding scenes")

free_gb = shutil.disk_usage(".").free / 1e9
print(f"\nFree disk space: {free_gb:.0f} GB (Step 6 needs roughly 1-3 GB for patches)")

print("\n" + ("READY for Step 6" if not problems else f"NOT READY - {len(problems)} problem(s):"))
for p in problems:
    print("  -", p)
print("Check the images in results/qa/: the cyan lake outline should sit on the lake shore.")