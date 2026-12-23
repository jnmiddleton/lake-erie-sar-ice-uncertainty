import json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset

class Block(nn.Module):
    def __init__(self, i, o, p):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
            nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
            nn.Dropout2d(p))
    def forward(self, x): return self.net(x)

class UNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, c=(32, 64, 128, 256), p=0.0):
        super().__init__()
        self.e1, self.e2 = Block(in_ch, c[0], p), Block(c[0], c[1], p)
        self.e3, self.e4 = Block(c[1], c[2], p), Block(c[2], c[3], p)
        self.u3 = nn.ConvTranspose2d(c[3], c[2], 2, 2); self.d3 = Block(2 * c[2], c[2], p)
        self.u2 = nn.ConvTranspose2d(c[2], c[1], 2, 2); self.d2 = Block(2 * c[1], c[1], p)
        self.u1 = nn.ConvTranspose2d(c[1], c[0], 2, 2); self.d1 = Block(2 * c[0], c[0], p)
        self.head = nn.Conv2d(c[0], out_ch, 1)
    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2)); e4 = self.e4(F.max_pool2d(e3, 2))
        d3 = self.d3(torch.cat([self.u3(e4), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.head(d1)

def split_out(out):
    mu = torch.sigmoid(out[:, 0])
    logv = out[:, 1].clamp(-9, 0) if out.shape[1] == 2 else None
    return mu, logv

def masked_mse(mu, y, m):
    return ((mu - y) ** 2 * m).sum() / m.sum()

def gaussian_nll(mu, logv, y, m):
    return (0.5 * (logv + (y - mu) ** 2 / logv.exp()) * m).sum() / m.sum()

class Patches(Dataset):
    def __init__(self, files, stats, aug=False):
        self.files, self.aug = list(files), aug
        self.mean = np.array(stats["mean"], "float32")[:, None, None]
        self.std = np.array(stats["std"], "float32")[:, None, None]
    def __len__(self): return len(self.files)
    def __getitem__(self, k):
        d = np.load(f"data/patches/{self.files[k]}")
        x = (d["x"] - self.mean) / self.std
        y, m = d["y"].astype("float32"), d["m"].astype("float32")
        if self.aug:                      # random flips and 90-degree rotations
            r = np.random.randint(4)
            x, y, m = np.rot90(x, r, (1, 2)), np.rot90(y, r), np.rot90(m, r)
            if np.random.rand() < 0.5:
                x, y, m = x[:, :, ::-1], y[:, ::-1], m[:, ::-1]
        return (torch.from_numpy(x.copy()).float(), torch.from_numpy(y.copy()),
                torch.from_numpy(m.copy()))