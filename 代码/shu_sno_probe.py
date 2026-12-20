"""在 GPU 上测量原训练循环的单批耗时。用与实验一相同的初值和训练批次，不保存试跑权重。"""
import os
import sys
from pathlib import Path
from time import perf_counter
from statistics import median
import json

if "--prepare" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(2)
N = 32
WIDTH = 32
BATCH = 32
BLOCKS = 8


class Probe(nn.Module):
    """仅保留 PaperSNO 训练所用的层，参数名与检查点完全对应。"""

    def __init__(self, analysis, synthesis):
        super().__init__()
        self.register_buffer("a", analysis, persistent=False)
        self.register_buffer("s", synthesis, persistent=False)
        self.lift = nn.Conv2d(1, WIDTH, 1)
        self.back = nn.Conv2d(WIDTH, 1, 1)
        self.local = nn.ModuleList(nn.Conv2d(WIDTH, WIDTH, 1) for _ in range(4))
        self.spec = nn.ModuleList(nn.Sequential(*[
            nn.Conv2d(WIDTH, WIDTH, 3, padding=1) for _ in range(3)]) for _ in range(4))

    def forward(self, r):
        x = self.lift(r[:, None])
        for i, (local, layers) in enumerate(zip(self.local, self.spec)):
            c = self.a @ x @ self.a.T
            for layer in (layers[0], layers[1]):
                c = F.gelu(layer(c), approximate="tanh")
            x = local(x) + self.s @ layers[2](c) @ self.s.T
            if i < 3:
                x = F.gelu(x, approximate="tanh")
        return self.back(x)[:, 0]


def mat(x):
    y = F.pad(x, (1, 1, 1, 1))
    return 4*x - (y[..., :-2, 1:-1] + y[..., 2:, 1:-1] +
                  y[..., 1:-1, :-2] + y[..., 1:-1, 2:])


def step(net, opt, pair, kind, device, operator=mat):
    opt.zero_grad(set_to_none=True)
    if isinstance(pair, tuple):
        rhs, target = pair
    else:
        rhs = pair[:, 0].contiguous().to(device)
        target = pair[:, 1].contiguous().to(device)
    diff = net(rhs) - target
    if kind == "L2":
        norm = torch.linalg.vector_norm
        loss = (norm(diff, dim=(1, 2)) / norm(target, dim=(1, 2))).mean()
    else:
        loss = ((diff*operator(diff)).sum((1, 2)) /
                (target*operator(target)).sum((1, 2))).sqrt().mean()
    loss.backward()
    opt.step()
    return loss.detach()


def setup(pack, device, net=None):
    if net is None:
        net = Probe(pack["a"], pack["s"])
    net = net.to(device=device, dtype=torch.float64)
    net.load_state_dict(pack["model"], strict=True)
    opt = torch.optim.AdamW(net.parameters(), lr=pack["lr"], weight_decay=0.01,
                            foreach=True, fused=False)
    from copy import deepcopy
    opt.load_state_dict(deepcopy(pack["optimizer"]))
    opt.param_groups[0]["lr"] = pack["lr"]
    assert all(p.dtype == torch.float64 for p in net.parameters())
    assert all(t["exp_avg"].dtype == torch.float64 for t in opt.state.values())
    return net, opt


def fingerprint(loss, net):
    # 每层梯度及参数的范数和固定位置取样，便于核验跨平台首步更新。
    ans = [loss.view(1)]
    for param in net.parameters():
        for item in (param.grad, param.detach()):
            v = item.reshape(-1)
            ans.extend([v.norm().view(1), v[::max(1, v.numel()//64)]])
    return torch.cat(ans).cpu()


def prepare():
    from run_author_cuda import OUTPUT, paper, np, PaperSNO, mat as actual_mat
    dest = OUTPUT / "test1217"
    dest.mkdir(exist_ok=True)
    out = dest / "batches32.pt"
    if out.exists():
        raise FileExistsError(out)
    from author_training_sets import krylov_pairs
    from run_author_cuda import jax_layers, weights
    import hashlib
    key = paper.random.PRNGKey
    A, f = paper.dataset(N, N, key(2))
    x, y = krylov_pairs(N, N, A, f)
    model, spec = paper.get_SNO(key(40), paper.jnp.zeros((1, N, N)), N)
    ids = paper.jnp.linspace(0, N*100-1, N*100, dtype=paper.jnp.int64)
    digest = hashlib.sha256()
    for epoch in range(150):
        indices = np.asarray(paper.random.choice(key(epoch), ids, shape=(100, BATCH)))
        if epoch == 0:
            draw = indices[:BLOCKS].copy()
        digest.update(indices.tobytes())
    previous = json.loads((OUTPUT / "CUDA_N32/config.json").read_text(encoding="utf8"))
    assert previous["batch_indices_sha256"] == digest.hexdigest()
    pairs = torch.from_numpy(np.stack((x[draw],y[draw].reshape(x[draw].shape)),axis=2))
    assert pairs.dtype == torch.float64 and torch.isfinite(pairs).all()
    initial = PaperSNO(N, WIDTH, nonlinear=True).double()
    with torch.no_grad():
        for p, val in zip(initial.parameters(), weights(jax_layers(model["model"])), strict=True):
            p.copy_(torch.tensor(np.asarray(val)).reshape_as(p))
    opt = torch.optim.AdamW(initial.parameters(), lr=5e-4, weight_decay=0.01,
                            foreach=True, fused=False)
    pack = dict(a=torch.tensor(np.asarray(spec["analysis"][0])),
                s=torch.tensor(np.asarray(spec["synthesis"][0])),
                model=initial.state_dict(), optimizer=opt.state_dict(), pairs=pairs,
                lr=5e-4, epoch=0, reference={}, draw_hash=digest.hexdigest())
    for kind in ("Notay", "L2"):
        model = PaperSNO(N, WIDTH, nonlinear=True).double()
        model.a, model.s = pack["a"], pack["s"]
        model, opt = setup(pack, "cpu", model)
        original = step(model, opt, pairs[0], kind, "cpu", actual_mat)
        ref = fingerprint(original, model)
        pack["reference"][kind] = ref
        net, opt = setup(pack, "cpu")
        result = step(net, opt, pairs[0], kind, "cpu")
        torch.testing.assert_close(fingerprint(result, net), ref, rtol=1e-12, atol=1e-14)
        print("核验首批", kind, float(original), "抽样序列", digest.hexdigest(), flush=True)
    torch.save(pack, out)
    print(out, out.stat().st_size, flush=True)


def run(kind, index):
    torch.cuda.set_device(index)
    device = torch.device("cuda", index)
    props = torch.cuda.get_device_properties(device)
    assert "4090" in props.name
    pack = torch.load(Path(__file__).resolve().parents[1]/"data"/"batches32.pt",
                      map_location="cpu", weights_only=True)
    net, opt = setup(pack, device)
    pairs = pack["pairs"]
    pairs = pairs.to(device)
    data = pairs.flatten(0,1)
    ix = torch.arange(BATCH * BLOCKS, device=device).view(BLOCKS, BATCH)
    xs, ys = data[:, 0].contiguous(), data[:, 1].contiguous()
    first = step(net, opt, pairs[0], kind, device)
    current = fingerprint(first, net)
    ref = pack["reference"][kind]
    gap = float((current-ref).norm()/ref.norm())
    loss_gap = float(abs(current[0]-ref[0])/abs(ref[0]))
    assert gap < 1e-9 and loss_gap < 1e-10, (gap, loss_gap)
    print(kind, "首步核验", loss_gap, gap, flush=True)
    for batch in pairs[1:]:
        step(net, opt, batch, kind, device)
    torch.cuda.synchronize()
    per_step = []
    count = 100
    for i in range(3):
        buf = torch.empty(count, device=device, dtype=torch.float64)
        torch.cuda.synchronize()
        begin = perf_counter()
        for j in range(count):
            buf[j] = step(net, opt, (xs[ix[j % BLOCKS]], ys[ix[j % BLOCKS]]), kind, device)
        torch.cuda.synchronize()
        per_step.append((perf_counter()-begin)/count)
        assert torch.isfinite(buf).all()
        print(kind, i+1, "秒/更新", per_step[-1], flush=True)
    print(json.dumps(dict(kind=kind, job=os.environ.get("SLURM_JOB_ID"), gpu=props.name,
          device=index, torch=torch.__version__, cuda=torch.version.cuda, precision="FP64",
          epoch=pack["epoch"], lr=pack["lr"], first_loss=float(first), rel_loss=loss_gap,
          rel_check=gap, grid=N, width=WIDTH, batch=BATCH, warmup=BLOCKS, count=count,
          seconds=per_step, median_s=median(per_step), peak_MiB=torch.cuda.max_memory_allocated()/2**20)),
          flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--prepare":
        prepare()
    else:
        run(sys.argv[1], int(sys.argv[2]))

