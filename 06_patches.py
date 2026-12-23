import os, re, numpy as np, pandas as pd, xarray as xr, rioxarray
from rasterio.enums import Resampling
from scipy.ndimage import distance_transform_edt
from pyproj import Transformer

P = 256                                  # patch size in pixels (80 m each)
to_ll = Transformer.from_crs("EPSG:32617", "EPSG:4326", always_xy=True)
os.makedirs("data/patches", exist_ok=True)
rows = []

for tif in sorted(os.listdir("data/processed/s1")):
    name = tif.replace(".tif", "")
    t = pd.to_datetime(re.search(r"_(\d{8}T\d{6})_", name).group(1))
    winter = t.year

    # SAR from SNAP: already 80 m and in dB (bands VV_dB, VH_dB, inc_angle)
    s1 = rioxarray.open_rasterio(f"data/processed/s1/{tif}").astype("float32")
    vv_db, vh_db, inc = s1[0], s1[1], s1[2]

    # Label for the same day, regridded onto the SAR grid
    lab = xr.open_dataset(f"data/raw/labels/erie_{winter}.nc")["ice_concentration"]
    lab = lab.sel(time=t.normalize() + pd.Timedelta("12h"), method="nearest")
    lab = (lab.rename(longitude="x", latitude="y")
              .rio.write_crs("EPSG:4326").rio.write_nodata(np.nan))
    lab = lab.rio.reproject_match(vv_db, resampling=Resampling.nearest)

    lake = np.isfinite(lab.values) & (lab.values >= 0)
    dist_km = distance_transform_edt(lake) * 0.08

    # ERA5 at the nearest hour
    era = xr.open_dataset(f"data/raw/era5/erie_{winter}.nc")
    era = era.sel(valid_time=t.round("h"), method="nearest")

    ny, nx = vv_db.shape
    for i in range(0, ny - P + 1, P):
        for j in range(0, nx - P + 1, P):
            sl = (slice(i, i + P), slice(j, j + P))
            x = np.stack([vv_db.values[sl], vh_db.values[sl], inc.values[sl]])
            m = lake[sl] & np.isfinite(x).all(0)
            if m.mean() < 0.5:
                continue
            y = np.nan_to_num(lab.values[sl] / 100.0)
            fn = f"{name}_{i}_{j}.npz"
            np.savez_compressed(f"data/patches/{fn}", x=np.nan_to_num(x), y=y,
                                m=m, dist=dist_km[sl])

            cx, cy = float(vv_db.x[j + P // 2]), float(vv_db.y[i + P // 2])
            lon, lat = to_ll.transform(cx, cy)
            e = era.interp(longitude=lon, latitude=lat)
            rows.append({"file": fn, "scene": name, "time": t, "winter": winter,
                         "wind": float(np.hypot(e.u10, e.v10)),
                         "t2m_c": float(e.t2m) - 273.15,
                         "mean_ice": float(y[m].mean()), "lake_frac": float(m.mean())})

pd.DataFrame(rows).to_csv("data/patches/metadata.csv", index=False)