"""重放作者的固定网格 Poisson 测试，比较 CUDA 递推、直接残差和原程序。"""

import argparse
import json
import numpy as np
from run_author_cuda import OUTPUT, paper, torch, PaperSNO, gpu


def first(curve, tol):
    below = curve <= tol
    return np.where(below.any(-1), below.argmax(-1), -1)


def inner(x, y):
    return (x * y).sum(dim=1, keepdim=True)


@torch.no_grad()
def replay(model, apply, rhs, x, grid, nsteps, memory=20):
    # 顺序对应 pipeline_poisson_fixed_grid_SNO.py 的 FCG，保留两处历史清空规则。
    r = rhs - apply(x)
    norm0 = torch.linalg.vector_norm(r, dim=1)
    track, direct = [norm0], [norm0]
    history = []
    for i in range(nsteps):
        norm = track[-1][:, None]
        u = model((r / norm).reshape(-1, grid, grid)).flatten(1) * norm
        p = u
        for old_p, old_s in history:
            alpha = -inner(old_s, u) / (inner(old_s, old_p) + 1e-30)
            p = p + alpha * old_p
        s = apply(p)
        beta = inner(p, r) / (inner(s, p) + 1e-30)
        x = x + beta * p
        r = r - beta * s
        track.append(torch.linalg.vector_norm(r, dim=1))
        direct.append(torch.linalg.vector_norm(rhs - apply(x), dim=1))
        if i % (memory + 1) in (0, memory):
            history.clear()
        history.append((p, s))
    return [(torch.stack(arr, dim=1) / norm0[:, None]).cpu().numpy()
            for arr in (track, direct)]


def run(grid):
    torch.set_default_dtype(torch.float64)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(2)
    dest = OUTPUT / f"CUDA_N{grid}"
    archive = dest / f"SNO_FCG_{grid}_1_100_20_data.npz"
    result = dest / "cuda_replay.npz"
    if result.exists():
        raise FileExistsError(result)
    saved = torch.load(dest / "checkpoint.pt", map_location="cpu", weights_only=True)
    n, width, batch, epochs, repeats, lr = saved["config"]
    assert (n, epochs, repeats, lr) == (grid, 150, 100, 5e-4)
    assert saved["history"].shape == (epochs, n * repeats // batch)
    assert all(v.dtype == torch.float64 for v in saved["net"].values())
    with np.load(archive, allow_pickle=False) as ref:
        np.testing.assert_array_equal(ref["history"], saved["history"].numpy())
        r = ref["R_model"]
        assert r.dtype == np.float64 and r.shape == (20, n*n, min(int(2.5*n), 400) + 1)
        original = np.stack([np.linalg.norm(v, axis=0) for v in r])
        original /= original[:, :1]
        r0_ref = r[:, :, 0].copy()
        del r
    net = PaperSNO(n, width, nonlinear=True).to("cuda", dtype=torch.float64)
    net.load_state_dict(saved["net"])
    net.eval()
    key = paper.random.PRNGKey
    _, spec = paper.get_SNO(key(40), paper.jnp.zeros((1, n, n)), n)
    net.a, net.s = gpu(spec["analysis"][0]), gpu(spec["synthesis"][0])
    A, f = paper.dataset(n, 20, key(12))
    # Poisson 系数为常数，直接使用作者矩阵的坐标和值，不重新选择缩放。
    assert np.all(np.asarray(A.data) == np.asarray(A.data[0]))
    assert np.all(np.asarray(A.indices) == np.asarray(A.indices[0]))
    indices = torch.tensor(np.asarray(A.indices[0]).T, dtype=torch.long, device="cuda")
    a = torch.sparse_coo_tensor(indices, gpu(A.data[0]), (n*n, n*n)).coalesce()
    def apply(x):
        return torch.sparse.mm(a, x.T.contiguous()).T.contiguous()

    runs = []
    for j in range(5):
        rhs = gpu(f[j*4:(j+1)*4])
        x = gpu(paper.random.normal(key(j), (4, n*n)))
        np.testing.assert_allclose((rhs - apply(x)).cpu().numpy(), r0_ref[j*4:(j+1)*4],
                                   rtol=1e-13, atol=1e-13)
        runs.append(replay(net, apply, rhs, x, n, original.shape[1] - 1))
    rec, direct = [np.concatenate(a) for a in zip(*runs)]
    assert all(np.isfinite(x).all() for x in (original, rec, direct))
    print("设备", torch.cuda.get_device_name(), "精度", a.dtype)
    print("最大残差绝对差 CUDA递推/原程序, CUDA直接/递推",
          np.max(np.abs(rec - original)), np.max(np.abs(direct - rec)))
    summary = {}
    for tol in (1e-3, 1e-6, 1e-12):
        values = {}
        for name, data in (("作者原程序", original), ("CUDA递推", rec), ("CUDA直接", direct)):
            values[name] = dict(first=first(data, tol).tolist(),
                                curve=int(first(data.mean(0), tol)))
        summary[str(tol)] = values
        print(tol, values)
    np.savez(result, original=original, rec=rec, direct=direct)
    (dest / "first_steps.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                          encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", type=int, choices=(32, 64, 128), required=True)
    run(parser.parse_args().grid)
