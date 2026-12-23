import cdsapi
c = cdsapi.Client()
for year in [2019, 2025]:
    c.retrieve("reanalysis-era5-single-levels", {
        "product_type": ["reanalysis"],
        "variable": ["10m_u_component_of_wind", "10m_v_component_of_wind",
                     "2m_temperature"],
        "year": [str(year)],
        "month": ["01", "02", "03", "04"],
        "day": [f"{d:02d}" for d in range(1, 32)],
        "time": [f"{h:02d}:00" for h in range(24)],
        "area": [43.0, -83.6, 41.3, -78.8],      # N, W, S, E
        "data_format": "netcdf",
        "download_format": "unarchived",
    }, f"data/raw/era5/erie_{year}.nc")