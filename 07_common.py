import numpy as np, pandas as pd
TEST_WINTER = 2025                      # held out completely

def load_meta():
    meta = pd.read_csv("data/patches/metadata.csv", parse_dates=["time"])
    meta["split"] = "train"
    meta.loc[meta.winter == TEST_WINTER, "split"] = "test"
    # last 20% of dates in each training winter -> validation
    for w in meta.loc[meta.split == "train", "winter"].unique():
        dates = np.sort(meta.loc[meta.winter == w, "time"].dt.date.unique())
        cut = dates[int(len(dates) * 0.8)]
        meta.loc[(meta.winter == w) & (meta.time.dt.date >= cut), "split"] = "val"
    return meta

def load_patch(fn):
    d = np.load(f"data/patches/{fn}")
    return d["x"], d["y"], d["m"], d["dist"]