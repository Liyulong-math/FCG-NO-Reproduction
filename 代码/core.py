"""二维 Poisson 算子、训练对及实傅里叶谱网络。N 为单向内点数。"""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.fft import dstn
from scipy.sparse import diags, kronsum

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "数据"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def mat(x):
    y = F.pad(x, (1, 1, 1, 1))
    return 4*x - (y[..., :-2, 1:-1] + y[..., 2:, 1:-1] +
                  y[..., 1:-1, :-2] + y[..., 1:-1, 2:])


def matrix(n):
    t = diags([-1., 2., -1.], [-1, 0, 1], shape=(n, n))
    return kronsum(t, t, format="csr")


def systems(n, count, seed):
    rng = np.random.default_rng(seed)
    k = np.arange(5)
    e = np.exp(2j*np.pi*np.outer(np.arange(1, n+1)/(n+1), k))
    coeff = rng.normal(size=(2, count, 5, 5))
    c = (coeff[0] + 1j*coeff[1]) / np.sqrt(2) / (1+k[:, None]+k)**2
    b = (e @ c @ e.T).real/(n+1)**2
    x = rng.normal(size=b.shape)
    return tuple(torch.as_tensor(a, dtype=torch.float64, device=DEVICE) for a in (b, x))


def inverse(v):
    # DST-I 只在样本制作和核验中使用；测试求解器不调用。
    n = v.shape[-1]
    d = 4*np.sin(np.pi*np.arange(1, n+1)/(2*(n+1)))**2
    def dst(z):
        return dstn(z, type=1, axes=(-2, -1), norm='ortho')
    return dst(dst(v)/(d[:, None]+d))


def dot(x, y):
    return (x*y).sum((-2, -1), keepdim=True)


@torch.no_grad()
def pairs(n, count, length=100):
    b, x = systems(n, count, 2)
    r = b - mat(x)
    p = r
    bank = torch.empty((length, count, n, n), dtype=torch.float32)
    for j in range(length):
        rr = dot(r, r)
        bank[j].copy_(r/rr.sqrt())
        s = mat(p)
        r = r - (rr/dot(p, s))*s
        p = r + (dot(r, r)/rr)*p
    r = bank.flatten(0, 1)
    e = torch.empty_like(r)
    for lo in range(0, len(r), 128):
        sl = slice(lo, lo+128)
        e[sl] = torch.from_numpy(inverse(r[sl].double().numpy()))
    return r, e


def basis(n):
    x = torch.arange(n, dtype=torch.float64)*(2*np.pi/n)
    cols = [torch.ones_like(x)]
    for j in range(1, 10):
        cols.extend([(j*x).cos(), (j*x).sin()])
    cols.append((10*x).sin())
    s = torch.stack(cols, 1)
    return s.float(), (s.T/s.square().sum(0)[:, None]).float()


class SNO(nn.Module):
    def __init__(self, n, width=32):
        super().__init__()
        self.n = n
        s, a = basis(n)
        self.register_buffer("s", s, persistent=False)
        self.register_buffer("a", a, persistent=False)
        self.lift = nn.Conv2d(1, width, 1)
        self.back = nn.Conv2d(width, 1, 1)
        self.local = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(4))
        self.spec = nn.ModuleList(nn.Sequential(*[
            nn.Conv2d(width, width, 3, padding=1) for _ in range(3)]) for _ in range(4))
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.zeros_(layer.bias)

    def forward(self, r):
        x = self.lift(self.n*r[:, None])
        for i, (local, spec) in enumerate(zip(self.local, self.spec)):
            c = self.a @ x @ self.a.T
            x = local(x) + self.s @ spec(c) @ self.s.T
            if i < 3:
                x = F.gelu(x, approximate="tanh")
        return self.back(x)[:, 0]/self.n


def objective(err, target, loss):
    if loss == "l2":
        return dot(err, err).mean()
    return (dot(err, mat(err))/dot(target, mat(target))).clamp_min(1e-22).sqrt().mean()
