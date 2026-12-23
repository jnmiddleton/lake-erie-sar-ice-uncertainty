import numpy as np, joblib
from scipy.ndimage import uniform_filter
from sklearn.ensemble import RandomForestRegressor
import importlib
common = importlib.import_module("07_common")        
load_meta, load_patch = common.load_meta, common.load_patch

def features(x):
    vv, vh, inc = x
    f = [vv, vh, vh - vv, inc]
    for b in (vv, vh):
        mu = uniform_filter(b, 7); sq = uniform_filter(b ** 2, 7)
        f += [mu, np.sqrt(np.maximum(sq - mu ** 2, 0))]
    return np.stack(f, -1)                      # H x W x 8

def sample(split, n_per_patch=200, rng=np.random.default_rng(0)):
    X, Y = [], []
    for fn in meta.loc[meta.split == split, "file"]:
        x, y, m, _ = load_patch(fn)
        F = features(x)[m]; t = y[m]
        k = rng.choice(len(t), min(n_per_patch, len(t)), replace=False)
        X.append(F[k]); Y.append(t[k])
    return np.concatenate(X), np.concatenate(Y)

meta = load_meta()
Xtr, ytr = sample("train")
rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=0)
rf.fit(Xtr, ytr)
joblib.dump(rf, "results/rf.joblib")

Xte, yte = sample("test")
rmse = np.sqrt(np.mean((rf.predict(Xte) - yte) ** 2))
print(f"RF test RMSE: {rmse * 100:.1f} percentage points")