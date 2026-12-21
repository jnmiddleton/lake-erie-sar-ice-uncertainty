"""
Step 3: download the shortlisted Sentinel-1 scenes from Copernicus Data Space.

What this script does, in order:
  1. Reads the shortlist made in Step 2 (data/scenes_selected.csv).
  2. For each scene, logs in to Copernicus Data Space to get a short-lived
     access token (a temporary pass that proves you are logged in).
  3. Downloads the scene as a .zip file into data/raw/s1/.
  4. Skips scenes that are already downloaded, so you can stop and rerun it.

Before running, set your login in the same terminal:
  export CDSE_USER="you@example.com"     (Windows PowerShell: $env:CDSE_USER="...")
  export CDSE_PASS="your-password"       (Windows PowerShell: $env:CDSE_PASS="...")

Each scene is about 1-1.7 GB, so this can take hours: run it overnight.
"""

# ---------- Libraries ----------
import os                  # file handling and reading environment variables
import requests            # talking to web services (login and download)
import pandas as pd        # reading the shortlist table
from tqdm import tqdm      # progress bar, so you can see the download moving

# Web address where Copernicus Data Space hands out access tokens.
TOKEN_URL = ("https://identity.dataspace.copernicus.eu/auth/realms/CDSE/"
             "protocol/openid-connect/token")


def get_token():
    """Log in with your username and password and return an access token."""
    # Send your login to the token service. Your username and password are
    # read from environment variables, so they never appear in this file.
    # "cdse-public" is the standard client ID that Copernicus provides for scripts.
    r = requests.post(TOKEN_URL, data={
        "client_id": "cdse-public",
        "grant_type": "password",
        "username": os.environ["CDSE_USER"],
        "password": os.environ["CDSE_PASS"]})
    # Stop with a clear error if the login failed (e.g. wrong password,
    # or the environment variables were not set in this terminal).
    r.raise_for_status()
    # The answer is JSON; the token is under "access_token".
    return r.json()["access_token"]


# Read the shortlist from Step 2: one row per scene, with its catalogue "id"
# (needed for the download) and its "name" (used for the file name).
scenes = pd.read_csv("data/scenes_selected.csv")

# Make sure the download folder exists (no error if it already does).
os.makedirs("data/raw/s1", exist_ok=True)

# Go through the shortlist one scene at a time.
for _, s in scenes.iterrows():
    # File name for this scene, e.g. data/raw/s1/S1A_IW_GRDH_1SDV_2019...zip
    # (the catalogue name ends in .SAFE, which is dropped here).
    out = f"data/raw/s1/{s['name'].replace('.SAFE', '')}.zip"

    # Already downloaded on an earlier run? Skip it.
    if os.path.exists(out):
        continue

    # Get a fresh token for every scene, because tokens expire after about
    # 10 minutes and one large download can take longer than that.
    token = get_token()

    # Download address for this scene, built from its catalogue ID.
    url = f"https://zipper.dataspace.copernicus.eu/odata/v1/Products({s['id']})/$value"

    # Ask for the file, showing the token as proof of login ("Bearer" token).
    # stream=True downloads the file piece by piece instead of loading
    # gigabytes into memory at once.
    with requests.get(url, headers={"Authorization": f"Bearer {token}"},
                      stream=True) as r:
        r.raise_for_status()     # stop with a clear error if the download failed

        # Write to a temporary ".part" file first. If the download is cut off,
        # the unfinished file keeps the .part ending and is not mistaken for a
        # complete scene on the next run.
        with open(out + ".part", "wb") as f:
            # Write the file in 1 MB pieces (1 << 20 bytes = 1,048,576 bytes),
            # with a progress bar labelled by the first 40 characters of the name.
            for chunk in tqdm(r.iter_content(1 << 20), desc=s["name"][:40]):
                f.write(chunk)

    # Download finished: rename .part to .zip so it counts as complete.
    os.rename(out + ".part", out)