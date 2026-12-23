import os, urllib.request
BASE = "https://apps.glerl.noaa.gov/erddap/griddap/GL_Ice_Concentration_GCS.nc"
os.makedirs("data/raw/labels", exist_ok=True)

for year in [2019, 2025]:          
    q = (f"?ice_concentration[({year}-01-01):1:({year}-04-15)]"
         "[(41.3):1:(43.0)][(-83.6):1:(-78.8)]")
    urllib.request.urlretrieve(BASE + q, f"data/raw/labels/erie_{year}.nc")