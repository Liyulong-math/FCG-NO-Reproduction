"""Poisson 表 1/2/3/5：相同的 20 个问题，双精度迭代、直接残差与同步计时。"""
import argparse
from datetime import datetime
import json
from time import perf_counter
import subprocess
from pathlib import Path

from run_author_cuda import paper, torch, np, OUTPUT, PaperSNO, gpu, mat, check_supply
from check_author_cuda import first, inner


def setting():
    check_supply()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    assert paper.config.x64_enabled and torch.cuda.is_available()
    print(torch.cuda.get_device_name(), torch.__version__, torch.get_default_dtype(), flush=True)


def conditions():
    fields = "temperature.gpu,clocks.sm,clocks_event_reasons.sw_thermal_slowdown"
    return subprocess.check_output(["nvidia-smi", "--query-gpu=" + fields,
                                    "--format=csv,noheader"], text=True).strip()


def systems(n):
    key = paper.random.PRNGKey
    A, f = paper.dataset(n, 20, key(12))
    rhs = gpu(f)
    x = torch.cat([gpu(paper.random.normal(key(j), (4, n*n))) for j in range(5)])
    scale = ((n + 1) / n)**2

    def apply(z):
        return scale * mat(z.view(-1, n, n)).flatten(1)

    # 全批核对，避免在转为矩阵自由计算时改变作者的缩放。
    expected = paper.jsparse.bcoo_dot_general(A, paper.jnp.asarray(x.cpu().numpy()),
                                              dimension_numbers=((2, 1), (0, 0)))
    np.testing.assert_allclose(apply(x).cpu().numpy(), np.asarray(expected), rtol=1e-13, atol=1e-13)
    return rhs, x, apply


def load_net(folder, n):
    saved = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
    grid, width, batch, epochs, repeats, lr = saved["config"]
    assert (width, batch, epochs, repeats, lr) == (
        80 if grid == 128 else 32, 8 if grid == 128 else 32, 150, 100, 5e-4)
    assert saved["history"].shape == (epochs, saved.get("samples", grid)*100//batch)
    assert all(t.dtype == torch.float64 and torch.isfinite(t).all() for t in saved["net"].values())
    net = PaperSNO(n, width, nonlinear=True).cuda().double().eval()
    net.load_state_dict(saved["net"])
    for key, role in [("a", "analysis"), ("s", "synthesis")]:
        basis = paper.utilities.get_operators(role, polynomials=["Real_Fourier"]*2,
            parameters=[[.1, .1]]*2, grids=(n,n), M_keep=[20,20], N_points=(n,n))
        setattr(net, key, gpu(basis[0]))

    def call(r):
        scale = torch.linalg.vector_norm(r, dim=1, keepdim=True)
        v = (r / scale).reshape(-1, n, n)
        z = torch.cat([net(t) for t in v.split(4)])
        return z.flatten(1) * scale
    return call


def norm(v):
    return torch.linalg.vector_norm(v, dim=1)


@torch.no_grad()
def solve(args, method, precondition, tol, limit, track=False):
    b, x, apply = args
    r = b - apply(x)
    norm0 = norm(r)
    flexible = method not in ("CG", "Jacobi4", "GS1", "GS4")
    if flexible:
        P = r.new_empty((len(r), 20, r.shape[1]))
        H = torch.empty_like(P)
        used = 0
    if track:
        rec = [norm0 / norm0]
        direct = rec.copy()
    for i in range(limit):
        z = precondition(r) if precondition is not None else r
        if flexible:
            # H_j = A p_j / (p_j^T A p_j + eps)，与作者逐项正交化同式。
            p = z
            if used:
                factors = torch.bmm(H[:, :used], z.unsqueeze(2))
                p = z - torch.bmm(factors.mT, P[:, :used]).squeeze(1)
            ap = apply(p)
            den = inner(p, ap) + 1e-30
            alpha = inner(p, r) / den
            if i % 21 in (20, 0):
                used = 0
            P[:, used] = p
            H[:, used] = ap / den
            used += 1
        else:
            rz = inner(r, z)
            p = z if not i else z + (rz / old) * p
            old = rz
            ap = apply(p)
            alpha = rz / inner(p, ap)
        x = x + alpha * p
        r = r - alpha * ap
        rel = norm(r) / norm0
        if track:
            rec.append(rel)
            direct.append(norm(b - apply(x)) / norm0)
            if rel.max().item() <= tol:
                break
        elif rel.mean().item() <= tol:
            break
    if track:
        return [torch.stack(v, dim=1).cpu().numpy() for v in (rec, direct)]
    return x, i+1


def summarize(rec, direct, tols):
    if not all(np.isfinite(a).all() for a in (rec, direct)):
        raise FloatingPointError("求解残差非有限")
    return {str(t):dict(curve=int(first(rec.mean(0), t)), first=first(rec,t).tolist(),
                        direct_curve=int(first(direct.mean(0), t)), direct=first(direct,t).tolist(),
                        max_gap=float(np.max(np.abs(rec-direct)))) for t in tols}


def measure(args, methods, rows, repeats):
    info = {}
    rng = np.random.default_rng(12)
    b, x0, apply = args
    initial = norm(b-apply(x0))
    for method in methods:
        for tol, row in rows[method].items():
            if row["curve"] > 0:
                info[(method, tol)] = []
    for rep in range(-2, repeats):
        check_supply()
        for idx in rng.permutation(len(info)):
            method, tol = list(info)[idx]
            row = rows[method][tol]
            torch.cuda.synchronize()
            begin = perf_counter()
            x, steps = solve(args, method, methods[method], float(tol), row["curve"]+1)
            torch.cuda.synchronize()
            elapsed = (perf_counter()-begin)*1000
            assert steps == row["curve"], (method,tol,steps)
            actual = (norm(b-apply(x)) / initial).mean().item()
            row["direct_at_stop"] = actual
            if rep >= 0:
                info[method, tol].append(elapsed)
        print("计时轮次", rep+1, flush=True)
    for (method,tol), values in info.items():
        rows[method][tol].update(ms=values, median_ms=float(np.median(values)))


def run(n, folder, label, repeats, limit):
    setting()
    path = folder / f"solve_N{n}.json"
    if path.exists():
        raise FileExistsError(path)
    args = systems(n)
    methods = {label:load_net(folder,n)}
    if label == "SNO":
        methods.update({"CG": None, "FCG-I": None})
    tols = (1e-3, 1e-6, 1e-12)
    report = dict(test_grid=n, test_seed=12, count=20, dtype="float64", history=20,
                  device=torch.cuda.get_device_name(), torch=str(torch.__version__), warmup=2,
                  repeats=repeats, start=datetime.now().isoformat(), start_gpu=conditions(), rows={})
    traces = {}
    for name, fn in methods.items():
        kmax = limit if name == label else 8*n
        rec, direct = solve(args,name,fn,min(tols),kmax,track=True)
        traces[name+"_rec"], traces[name+"_direct"] = rec, direct
        rows = summarize(rec,direct,tols)
        print(name, "首次过线、逐例范围、直接残差首达",
              [(v["curve"],min(v["first"]),max(v["first"]),v["direct_curve"])
               for v in rows.values()], flush=True)
        report["rows"][name] = rows
        ref = folder / "cuda_replay.npz"
        if name == "SNO" and ref.exists():
            with np.load(ref) as archive:
                for tol in tols:
                    assert np.array_equal(first(archive["original"],tol),first(rec,tol))
    if repeats:
        measure(args,methods,report["rows"],repeats)
    for name,rows in report["rows"].items():
        print(name, [round(r.get("median_ms",0),3) for r in rows.values()])
    report.update(end=datetime.now().isoformat(), end_gpu=conditions(),
                  peak_mib=torch.cuda.max_memory_allocated()/2**20)
    np.savez(path.with_suffix(".npz"), **traces)
    path.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--grid",type=int,required=True)
    p.add_argument("--source",type=int)
    p.add_argument("--label",choices=("SNO","L2","Transfer","Random"),default="SNO")
    p.add_argument("--repeats",type=int,default=7)
    a = p.parse_args()
    model_grid = a.source or a.grid
    name = f"CUDA_N{model_grid}" + ("" if a.label == "SNO" else "_" + a.label)
    run(a.grid,OUTPUT / name,a.label,a.repeats,300 if a.label == "Transfer" else 2*a.grid)
