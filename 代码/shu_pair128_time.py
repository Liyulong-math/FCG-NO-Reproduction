"""表 2 的补充配置。原版 FCG，计入逐步 Notay 评价，回代在计时区间外。"""
import json
import os
from statistics import median
from time import perf_counter
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from run_author_jax_cpu import ON_CLUSTER, OUTPUT, SOURCE, paper, jax
from shu_cpu_test import prepare, sha
from author_jax_curves import verify_poisson
from author_jax_timing import first

N = 128
D = OUTPUT / "scale_diag"


def reference(tol, weight, cfg):
    result = {}
    for method in ("SNO", "Id"):
        if method == "SNO":
            parts = {"rec":[], "direct":[]}
            for j in range(5):
                with np.load(D / f"transfer_same128_{j}.npz") as z:
                    tag = json.loads(z["meta"].item())
                    assert tag["weight"] == weight and tag["training"] == cfg
                    assert tag["source"] == sha(SOURCE) and tag["seed"] == 12 and tag["batch"] == j
                    for k in parts:
                        assert z[k].shape == (4,257)
                        parts[k].append(z[k])
            # 首达按全部 20 例的两条均值曲线计算。
            curves = {k:np.vstack(v) for k,v in parts.items()}
        else:
            suffix = "_cap640" if tol==1.e-12 else ""
            with np.load(OUTPUT / "JAX_N128_SNO" / f"author_JAX_CPU_Id{suffix}.npz") as z:
                curves = {k:z[k] for k in ("rec","direct")}
        assert all(len(y)==20 for y in curves.values())
        k = int(first(np.maximum(*(y.mean(0) for y in curves.values())),tol))
        assert k > 0
        result[method] = (k, curves["direct"][:,:k+1])
    return result


def run():
    assert ON_CLUSTER and jax.default_backend()=="cpu" and jax.config.x64_enabled
    assert jax.__version__=="0.4.35" and Path(paper.FCG.__code__.co_filename).resolve()==SOURCE
    assert len(os.sched_getaffinity(0))==8 and os.uname().nodename==os.environ["FCG_TIMING_NODE"]
    tol = (1.e-3,1.e-6,1.e-12)[int(os.environ["SLURM_ARRAY_TASK_ID"])]
    cpu = next(s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
               if s.startswith("model name"))
    assert "8573C" in cpu
    dest = D / f"pair128_{tol:g}_with_notay.json"
    assert not dest.exists()
    src = prepare(N,"Transfer")
    cfg = json.loads((src/"config.json").read_text())
    path = src / "Transfer_N128_model"
    model = paper.cloudpickle.loads(path.read_bytes())
    wt = sha(path)
    ref = reference(tol,wt,cfg)
    A,b = paper.dataset(N,20,paper.random.PRNGKey(12))
    assert A.dtype==b.dtype==np.float64
    mat = coo_matrix((np.asarray(A.data[0]), tuple(np.asarray(A.indices[0]).T)),
                     shape=(N*N,N*N)).tocsr()
    verify_poisson(mat,N)
    assert np.all(np.asarray(A.indices)==np.asarray(A.indices[0]))
    assert np.all(np.asarray(A.data)==np.asarray(A.data[0]))
    _,spec = paper.get_SNO(paper.random.PRNGKey(40),paper.jnp.zeros((1,N,N)),N)
    parts = [(A[k:k+4],b[k:k+4]) for k in range(0,20,4)]
    jax.block_until_ready((parts,spec["analysis"],spec["synthesis"],model))
    info = dict(cpu=cpu,node=os.uname().nodename,slurm=os.environ["SLURM_JOB_ID"],
                cpu_ids=sorted(os.sched_getaffinity(0)),precision="float64",jax=jax.__version__,
                train_config=cfg,weights_sha256=wt,source_sha256=sha(SOURCE),test_seed=12,
                grid=N,count=20,batch=4,m_max=20,tol=tol,warmup=1,repeats=3,
                count_values=True,rows={m:dict(steps=k,seconds=[],actual=[]) for m,(k,_) in ref.items()})
    print("容差和步数",tol,info["rows"],flush=True)
    for run_id in range(4):
        for name in (("SNO","Id") if run_id%2==0 else ("Id","SNO")):
            steps,expected = ref[name]
            fn = model if name=="SNO" else lambda v:v
            total,checks = 0.,[]
            for j,(a,rhs) in enumerate(parts):
                t=perf_counter()
                out=paper.FCG(a,rhs,model=fn,N_iter=steps,m_max=20,
                              optimization_specification=spec,count_values=True,j=j)
                jax.block_until_ready(out)
                total+=perf_counter()-t
                _,r,x,values=out
                assert len(values)==steps and np.isfinite(np.asarray(values)).all()
                assert x.dtype==r.dtype==np.float64
                r0=np.linalg.norm(np.asarray(r[:,:,0]),axis=1)
                f=np.asarray(rhs)
                if run_id==0:
                    # 预热逐步检查本节点的实际首达步；正式三次计时只回代末步。
                    xx=np.asarray(x)
                    direct=np.column_stack([np.linalg.norm(f-(mat@xx[:,:,i].T).T,axis=1)
                                            for i in range(steps+1)])/r0[:,None]
                    rec=np.linalg.norm(np.asarray(r),axis=1)/r0[:,None]
                    assert np.max(abs(direct-rec))<1.e-10
                    checks.append((direct,rec))
                    del xx
                else:
                    checks.append(np.linalg.norm(f-(mat@np.asarray(x[:,:,-1]).T).T,axis=1)/r0)
                del r,x,out,values
                print(run_id,name,j+1,round(total,4),flush=True)
            row=info["rows"][name]
            if run_id==0:
                direct,rec=[np.vstack(z) for z in zip(*checks)]
                got=int(first(np.maximum(direct.mean(0),rec.mean(0)),tol))
                assert got==steps,(got,steps,direct.mean(0)[-2:],rec.mean(0)[-2:])
                row.update(warm_seconds=total,previous=float(direct[:,-2].mean()),
                           warm_direct=direct[:,-1].tolist(),gap=float(np.max(abs(direct-expected))))
            else:
                true=np.concatenate(checks)
                assert true.mean()<=tol and np.isfinite(true).all()
                np.testing.assert_allclose(true,row["warm_direct"],rtol=1e-7,atol=2e-14)
                row["seconds"].append(total)
                row["actual"].append(float(true.mean()))
            print(run_id,name,steps,total,row.get("actual"),flush=True)
    for row in info["rows"].values():
        row["median_s"]=median(row["seconds"])
    info["saved_percent"]=100*(1-info["rows"]["SNO"]["median_s"]/info["rows"]["Id"]["median_s"])
    with dest.open("x") as f:
        json.dump(info,f,indent=2,allow_nan=False)
    print("节时率",info["saved_percent"],flush=True)


if __name__=="__main__":
    run()
