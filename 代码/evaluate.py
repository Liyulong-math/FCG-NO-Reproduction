"""固定测试集比较预条件器。求解和验收均用双精度，网络推理用单精度。"""
import json
import time
import numpy as np
import torch
from scipy.sparse import tril, triu
from scipy.sparse.linalg import spsolve_triangular
from core import DEVICE, DATA, SNO, mat, matrix, systems, dot, inverse

TOL = 1e-6
REPEATS = 5


def load_model(n, source, loss, suffix):
    net = SNO(n)
    state = torch.load(DATA/f"{loss}_{source}{suffix}.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(state)
    return net.to(DEVICE).eval()


def smoother(a):
    lower = tril(a, format="csr")
    upper = triu(a, format="csc")

    def apply(r, sweeps=4):
        b = r.flatten(1).numpy().T
        z = np.zeros_like(b)
        for _ in range(sweeps):
            for triangular, forward in [(lower, True), (upper, False)]:
                z += spsolve_triangular(triangular, b-a@z, lower=forward)
        return torch.from_numpy(z.T).reshape_as(r)
    return apply


@torch.inference_mode()
def solve(b, x0, kind, net=None, q=1, gs=None, record=False, sweeps=1, omega=1.0,
          tol=TOL, reference=None, limit=None, observe_direction=None):
    count, n, _ = b.shape
    x = x0.clone()
    r = b - mat(x)
    scale = dot(r, r).sqrt()
    if reference is not None:
        refnorm = dot(reference, reference).sqrt()
    active = torch.ones_like(scale, dtype=torch.bool)
    iters = torch.zeros_like(scale, dtype=torch.long)
    curves = []
    used = calls = 0
    if net is not None:
        P = b.new_empty((count, 20, n*n))
        S = torch.empty_like(P)
    for k in range(4*n if limit is None else limit):
        if net is not None:
            if k % q == 0:
                norm = dot(r, r).sqrt().clamp_min(1e-30)
                if kind=='ilu':
                    z = net(r)
                else:
                    z = net((r/norm).float()).double()*norm
                calls += 1
            else:
                z = r/4
                if sweeps > 1:
                    # 由零初值做加权 Jacobi，第一步不需额外应用五点模板。
                    z = omega*z
                    for _ in range(1, sweeps):
                        z = z + (omega/4)*(r-mat(z))
            # 每行保存 p_j 和 A p_j / (p_j^T A p_j)。
            p = z
            if used:
                w = torch.bmm(S[:, :used], z.reshape(count, -1, 1))
                p = z - torch.bmm(w.mT, P[:, :used]).reshape_as(r)
            if observe_direction is not None:
                observe_direction(k,r,p,P[:, :used],S[:, :used])
        else:
            if kind == 'jacobi':
                z = r/4
                if omega != 1.:
                    z = omega*z
                for _ in range(3):
                    z = z + (omega/4)*(r-mat(z))
            elif kind == 'sgs':
                z = gs(r)
            else:
                z = r
            rz = dot(r, z)
            p = z if k == 0 else z + (rz/old)*p
            old = rz.clamp_min(1e-80)
        s = mat(p)
        den = dot(p, s).clamp_min(1e-80)
        if net is not None:
            # 与作者程序一致：在两个相邻的周期边界更新方向表。
            if k % 21 in (0, 20):
                used = 0
            P[:, used] = p.flatten(1)
            S[:, used] = (s/den).flatten(1)
            used += 1
        step = torch.where(active, dot(p if net is not None else z, r)/den, 0.)
        x += step*p
        # 首步 CG 的方向与残差共用张量，不可原位改写。
        r = r - step*s
        iters += active
        true = b - mat(x)
        rel = dot(true, true).sqrt()/scale
        if record:
            curves.append(rel.flatten())
        # 指定参考解只用于等精度诊断，不影响方向与更新。
        if reference is not None:
            diff = x-reference
            rel = dot(diff, diff).sqrt()/refnorm
        active = active & (rel > tol)
        if not active.any().item():
            break
    return x, iters.flatten(), k+1, calls, curves


def measure(n, b, x0, a, kind, source=0, q=1, suffix='', verify=False):
    net = load_model(n, source, kind, suffix) if source else None
    gs = smoother(a) if kind == "sgs" else None
    if gs:
        b, x0 = b.cpu(), x0.cpu()
    def sync():
        if b.is_cuda:
            torch.cuda.synchronize()
    def run(record):
        return solve(b, x0, kind, net, q, gs, record)
    if b.is_cuda:
        torch.cuda.reset_peak_memory_stats()
    x, steps, length, calls, curves = run(True)
    sync()
    times = []
    if not gs:
        for _ in range(REPEATS):
            sync()
            start = time.perf_counter()
            ans = run(False)
            sync()
            times.append(1000*(time.perf_counter()-start))
            assert torch.equal(ans[1], steps)
            del ans
    def flat(y):
        return y.cpu().numpy().reshape(len(y), -1).T
    rho = np.linalg.norm(flat(b)-a@flat(x), axis=0)/np.linalg.norm(flat(b)-a@flat(x0), axis=0)
    assert np.isfinite(rho).all()
    history = torch.stack(curves).cpu().numpy()
    assert np.max(np.abs(history[-1]-rho)) < 1.e-12
    result = dict(n=n, method=kind, source=source, q=q, suffix=suffix, iterations=steps.tolist(),
                  last=length, calls=calls, residual=rho.tolist(), elapsed_ms=times,
                  converged=int((rho <= TOL).sum()), trajectory=history.tolist(),
                  peak_MiB=torch.cuda.max_memory_allocated()/2**20 if b.is_cuda else None)
    print(n, kind, source, q, '平均步数/全批步数', np.mean(result['iterations']), length,
          '调用', calls, '毫秒', round(np.median(times),2) if times else '-',
          '最大相对残差', '%.3g'%rho.max(), '达标数', result['converged'], flush=True)
    if verify:
        ref = inverse(b.cpu().numpy())
        truth = ref.reshape(len(ref), -1).T
        assert np.max(np.abs(a@truth-flat(b))) < 1e-12
        result["solution_error"] = (np.linalg.norm(flat(x)-truth, axis=0) /
                                    np.linalg.norm(truth, axis=0)).tolist()
        result["rhs_residual"] = (np.linalg.norm(flat(b)-a@flat(x), axis=0) /
                                  np.linalg.norm(flat(b), axis=0)).tolist()
        if q == 16:
            filename = 'field.npz' if torch.count_nonzero(x0) else 'zero_field.npz'
            np.savez_compressed(DATA/filename, f=b[0].cpu().numpy()*(n+1)**2,
                                reference=ref[0], solution=x[0].cpu().numpy())
    return result


if __name__ == '__main__':
    torch.set_num_threads(2)
    for n in [32, 64, 128]:
        b, x0 = systems(n, 20, 12)
        a = matrix(n)
        rows = []
        for name in ['cg', 'jacobi', 'sgs']:
            rows.append(measure(n, b, x0, a, name))
        for q in [1, 2, 4, 8, 16]:
            rows.append(measure(n, b, x0, a, 'notay', n, q))
        if n == 32:
            rows.append(measure(n, b, x0, a, 'l2', n))
        else:
            rows.append(measure(n, b, x0, a, 'notay', n//2))
        (DATA/f'test_{n}.json').write_text(json.dumps(rows, indent=1), encoding='utf-8')
