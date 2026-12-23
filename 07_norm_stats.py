import json, numpy as np
import importlib
common = importlib.import_module("07_common")  
load_meta, load_patch = common.load_meta, common.load_patch
meta = load_meta()
vals = [[], [], []]
for fn in meta.loc[meta.split == "train", "file"].sample(300, random_state=0):
    x, _, m, _ = load_patch(fn)
    for c in range(3): vals[c].append(x[c][m])
stats = {"mean": [float(np.concatenate(v).mean()) for v in vals],
         "std": [float(np.concatenate(v).std()) for v in vals]}
json.dump(stats, open("results/norm.json", "w"))