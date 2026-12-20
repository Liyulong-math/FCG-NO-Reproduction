"""以原作者 JAX FCG 在 CPU 上测量 20 例求解时间。权重由本机双精度训练得到。"""
import argparse
import hashlib
import json
from statistics import median
from time import perf_counter
from datetime import datetime
import os
from pathlib import Path
from run_author_jax_cpu import ON_CLUSTER
import scipy.sparse as sp
from run_author_jax_cpu import OUTPUT, paper, jax, np, SOURCE


def id_trace(n, cap=None):
    """仅保留作者 Id 分支的两种相对残差曲线，不在磁盘保留全部迭代向量。"""
    assert jax.default_backend()=="cpu" and paper.config.x64_enabled
    old=OUTPUT/(f"JAX_N{n}_SNO" if ON_CLUSTER and n==128 else f"CUDA_N{n}")/"author_JAX_CPU_Id.npz"
    path=old if cap is None else old.with_name(f"author_JAX_CPU_Id_cap{cap}.npz")
    if path.exists() or (OUTPUT / f"Id_FCG_{n}_1_100_20_data.npz").exists():
        raise FileExistsError("已有原作者基线输出")
    steps=min(n*4,400) if cap is None else cap
    if cap is not None:
        assert n==128 and cap>400 and old.exists()
    A,b=paper.dataset(n,20,paper.random.PRNGKey(12))
    assert A.dtype==b.dtype==np.float64
    assert np.all(np.asarray(A.data)==np.asarray(A.data[0]))
    assert np.all(np.asarray(A.indices)==np.asarray(A.indices[0]))
    mat=sp.coo_matrix((np.asarray(A.data[0]),tuple(np.asarray(A.indices[0]).T)),
                      shape=(n*n,n*n)).tocsr()
    hist,actual=[],[]
    for j in range(5):
        sl=slice(4*j,4*j+4)
        _,r,x,_=paper.FCG(A[sl],b[sl],model=lambda v:v,N_iter=steps,m_max=20,
                          optimization_specification={"res_func":paper.res_func},
                          count_values=False,j=j)
        norms=np.linalg.norm(np.asarray(r),axis=1)
        true=np.empty_like(norms)
        for m in range(4):
            sol=np.asarray(x[m])
            f=np.asarray(b[4*j+m])[:,None]
            for i in range(0,steps+1,16):
                col=slice(i,i+16)
                true[m,col]=np.linalg.norm(f-mat@sol[:,col],axis=0)
            del sol
        hist.append(norms/norms[:,:1])
        actual.append(true/norms[:,:1])
        print(n,"Id",j+1,"/5",np.max(abs(actual[-1]-hist[-1])),flush=True)
        del r,x
    rec,direct=map(np.concatenate,(hist,actual))
    assert np.isfinite(rec).all() and np.isfinite(direct).all()
    for tol in (1e-3,1e-6,1e-12):
        print(tol,int(first(rec.mean(0),tol)),int(first(direct.mean(0),tol)),flush=True)
    if cap is not None:
        with np.load(old,allow_pickle=False) as baseline:
            for key,data in (("rec",rec),("direct",direct)):
                gap=abs(baseline[key]-data[:,:401]).max()
                print("前400步最大绝对偏差",key,gap)
                np.testing.assert_allclose(data[:,:401],baseline[key],rtol=1e-8,atol=2e-14)
    np.savez(path,rec=rec,direct=direct)


def first(a, tol):
    hit = a <= tol
    return np.where(hit.any(-1), hit.argmax(-1), -1)


def test(n, tol, repeats, tag, count_values, cap=None, native=False):
    assert paper.config.x64_enabled and jax.default_backend() == "cpu"
    assert paper.FCG.__code__.co_filename == str(SOURCE)
    classical = OUTPUT / f"CUDA_N{n}"
    if native:
        assert n==128
        if not ON_CLUSTER:
            from 核验同网格JAX import check
            check("SNO")
    root = OUTPUT/"JAX_N128_SNO" if native else classical
    if ON_CLUSTER:
        assert native==(n==128)
        classical=root
    suffix = "_with_notay" if count_values else ""
    if cap is not None:
        assert n==128 and tol==1e-12 and cap>400
        suffix += f"_cap{cap}"
    path = root / f"author_JAX_CPU_{tag}_{tol:g}{suffix}.json"
    if path.exists():
        raise FileExistsError(path)
    if ON_CLUSTER:
        cpu=next(v.split(":",1)[1].strip() for v in Path("/proc/cpuinfo").read_text().splitlines() if v.startswith("model name"))
        print("Slurm",os.environ["SLURM_JOB_ID"],"可用 CPU 数",len(os.sched_getaffinity(0)))
    else:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            cpu = winreg.QueryValueEx(k,"ProcessorNameString")[0]
    cfg = json.loads((root/"config.json").read_text(encoding="utf8"))
    assert cfg["precision"] == "float64" and cfg["epochs"] == 150 and cfg["grid"] == n
    print(cpu, "原版", paper.FCG.__name__, "JAX", jax.__version__, n, tol, "逐步计算损失",count_values, flush=True)
    name = f"SNO_FCG_{n}_1_100_20"
    with (root / (name + "_model")).open("rb") as f:
        net = paper.cloudpickle.load(f)
    assert all(x.dtype == np.float64 for x in jax.tree_util.tree_leaves(net) if hasattr(x,"dtype"))
    model_hash=hashlib.sha256((root/(name+"_model")).read_bytes()).hexdigest()
    if native:
        curves=json.loads((root/"author_JAX_CPU_SNO.json").read_text(encoding="utf8"))
        assert curves["weights_sha256"]==model_hash and curves["native_sha256"]==cfg["weights_sha256"]
        assert curves["source_sha256"]==hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    models = {"Id": lambda r:r, "SNO":net}
    A, b = paper.dataset(n, 20, paper.random.PRNGKey(12))
    assert A.dtype == b.dtype == np.float64
    parts = [(A[4*j:4*j+4], b[4*j:4*j+4]) for j in range(5)]
    assert np.all(np.asarray(A.data) == np.asarray(A.data[0]))
    assert np.all(np.asarray(A.indices) == np.asarray(A.indices[0]))
    mat = sp.coo_matrix((np.asarray(A.data[0]), tuple(np.asarray(A.indices[0]).T)),
                        shape=(n*n,n*n)).tocsr()
    spec = {"res_func":paper.res_func}
    for role in ("analysis","synthesis"):
        spec[role] = paper.utilities.get_operators(role,polynomials=["Real_Fourier"]*2,
            parameters=[[.1,.1]]*2,grids=(n,n),M_keep=[20,20],N_points=(n,n))
    jax.block_until_ready((parts,spec["analysis"],spec["synthesis"],net))

    def run(method, steps, verify):
        traces, real, seconds = [], [], 0.
        for j, (a,f) in enumerate(parts):
            start = perf_counter()
            out = paper.FCG(a, f, model=models[method], N_iter=steps, m_max=20,
                            optimization_specification=spec, count_values=count_values, j=j)
            jax.block_until_ready(out)
            seconds += perf_counter()-start
            _, r, x, values = out
            if count_values:
                assert len(values)==steps and np.isfinite(np.asarray(values)).all()
            if verify:
                norms = np.linalg.norm(np.asarray(r),axis=1)
                traces.append(norms / norms[:, :1])
                if ON_CLUSTER and native and tol==1.e-3:
                    # 同机预热独立逐步回代。核对不计入正式计时。
                    xx=np.asarray(x)
                    direct=np.column_stack([np.linalg.norm(np.asarray(f)-(mat@xx[:,:,k].T).T,axis=1)
                                            for k in range(steps+1)])/norms[:,:1]
                    np.testing.assert_allclose(direct,traces[-1],rtol=1.e-7,atol=2.e-14)
                    np.testing.assert_array_equal(direct<=tol,traces[-1]<=tol)
            last = np.asarray(x[:,:,-1])
            real.append(np.linalg.norm(np.asarray(f)-(mat@last.T).T,axis=1) /
                        np.linalg.norm(np.asarray(r[:,:,0]),axis=1))
            del out, r, x
        return seconds, np.concatenate(real), np.concatenate(traces) if verify else None

    report = dict(cpu=cpu, jax=jax.__version__, grid=n, dtype="float64", test_seed=12,
                  start=datetime.now().isoformat(), count=20, batch=4, m_max=20,
                  tol=tol, repeats=repeats, warmup=1, tag=tag, count_values=count_values,
                  id_cap=min(4*n,400) if cap is None else cap,
                  source_sha256=cfg["source_sha256"], weights_sha256=model_hash,
                  trained_with="JAX" if native else "PyTorch", rows={})
    if ON_CLUSTER:
        report.update(slurm=os.environ["SLURM_JOB_ID"],cpu_ids=sorted(os.sched_getaffinity(0)),node=os.environ["SLURMD_NODENAME"])
    rows = report["rows"]
    for method, archive in (("SNO",root/(name+"_data.npz")), ("Id",OUTPUT/f"Id_FCG_{n}_1_100_20_data.npz")):
        truth=None
        cache=(classical if method=="Id" else root)/f"author_JAX_CPU_{method}.npz"
        if method=="Id" and cap is not None:
            cache=classical/f"author_JAX_CPU_Id_cap{cap}.npz"
            if not cache.exists():
                raise FileNotFoundError(cache)
        if cache.exists():
            with np.load(cache,allow_pickle=False) as saved:
                trace=saved["rec"]
                truth=saved["direct"]
        elif archive.is_file():
            with np.load(archive,allow_pickle=False) as f:
                residual = f["R_model"]
                assert residual.dtype == np.float64 and residual.shape[:2] == (20,n*n)
                trace = np.stack([np.linalg.norm(r,axis=0) for r in residual])
                trace /= trace[:,:1]
                del residual
        else:
            steps = min(4*n,400) if method=="Id" else min(int(2.5*n),400)
            _,_,trace = run(method, steps, True)
        recursive_step=int(first(trace.mean(0),tol))
        if recursive_step<1:
            raise RuntimeError(f"{method} 到第 {trace.shape[1]-1} 步仍未达到 {tol}")
        curve=recursive_step
        direct_step=None
        if truth is not None:
            direct_step=int(first(truth.mean(0),tol))
            curve=int(first(np.maximum(trace.mean(0),truth.mean(0)),tol))
            if curve<1:
                raise RuntimeError(f"{method} 重算残差未达标")
        print(method, "递推首达",recursive_step, "计时步数",curve,flush=True)
        _, actual, rec = run(method,curve,True)
        compare=trace[:,:curve+1]
        assert first(rec.mean(0),tol)==recursive_step
        assert actual.mean() <= tol, (actual.mean(),tol)
        if ON_CLUSTER and native and tol==1.e-3:
            # 记录跨节点差值及每步判定；数值一致性由同机预热的直接回代检查。
            assert truth is not None and int(first(truth.mean(0),tol))==curve
            gap=float(np.max(np.abs(rec-compare)))
            err=float(np.max(np.abs(actual-truth[:,curve])))
            report.setdefault("cross_cpu",{})[method]=dict(max_rec_gap=gap,max_direct_gap=err,
                previous=float(rec.mean(0)[:-1].min()),current=float(rec.mean(0)[-1]))
            print(method,"跨节点逐例轨迹及末步回代最大绝对差",gap,err,flush=True)
            np.testing.assert_array_equal(rec<=tol,compare<=tol)
            np.testing.assert_array_equal(actual<=tol,truth[:,curve]<=tol)
            assert np.isfinite(gap) and np.isfinite(err)
            report["cross_cpu"][method]["same_node_direct_check"]=True
        else:
            np.testing.assert_allclose(rec,compare,rtol=1e-7,atol=2e-14)
            if truth is not None:
                np.testing.assert_allclose(actual,truth[:,curve],rtol=1e-8,atol=1e-16)
        rows[method]=dict(curve=curve,first=first(trace,tol).tolist(),recursive_step=recursive_step,
            direct_step=direct_step, direct_at_stop=actual.tolist(),previous=float(rec[:,recursive_step-1].mean()),
            recursive_mean=float(rec[:,-1].mean()),direct_mean=float(actual.mean()),seconds=[])
        print(method,curve,"直接残差均值",actual.mean(),flush=True)
    for i in range(repeats):
        for method in (("Id","SNO") if i%2==0 else ("SNO","Id")):
            row=rows[method]
            sec, residual,_=run(method,row["curve"],False)
            np.testing.assert_allclose(residual,row["direct_at_stop"],rtol=1e-7,atol=2e-14)
            row["seconds"].append(sec)
        print(i+1, "Id / SNO 秒", *(round(rows[k]["seconds"][-1],4) for k in ("Id","SNO")),flush=True)
    for row in rows.values():
        row["median_s"]=median(row["seconds"])
    report["saved_percent"]=100*(1-rows["SNO"]["median_s"]/rows["Id"]["median_s"])
    report["end"]=datetime.now().isoformat()
    print(n,"中位秒",rows["Id"]["median_s"],rows["SNO"]["median_s"],"节时百分比",report["saved_percent"])
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--grid",type=int,required=True,choices=(32,64,128))
    p.add_argument("--tol",type=float,default=1e-6)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--tag",choices=("gpu_training","idle"),default="gpu_training")
    p.add_argument("--count-values",action="store_true")
    p.add_argument("--id-trace",action="store_true")
    p.add_argument("--id-cap",type=int)
    p.add_argument("--native",action="store_true",help="使用固定网格 128 的原生 JAX 最终权重")
    a=p.parse_args()
    if a.id_trace:
        id_trace(a.grid,a.id_cap)
    else:
        test(a.grid,a.tol,a.repeats,a.tag,a.count_values,a.id_cap,a.native)
