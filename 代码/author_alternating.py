"""冻结 SNO 权重，在原 FCG 的候选方向生成处交替使用网络和加权 Jacobi。"""
import argparse
import json
import hashlib
from statistics import median
from time import perf_counter
from datetime import datetime
from scipy.sparse import coo_matrix
from run_author_jax_cpu import OUTPUT, SOURCE, np, jax, paper
from author_jax_timing import first, ON_CLUSTER
import os


def test(n, q, repeats, native=False):
    assert jax.default_backend()=="cpu" and paper.config.x64_enabled
    assert paper.FCG.__code__.co_filename==str(SOURCE)
    if native:
        assert n==128
        if not ON_CLUSTER:
            from 核验同网格JAX import check
            check("SNO")
    root=OUTPUT/"JAX_N128_SNO" if native else OUTPUT/f"CUDA_N{n}"
    path=root/f"alt_JAX_CPU_q{q}.json"
    if path.exists():
        raise FileExistsError(path)
    weights=root/f"SNO_FCG_{n}_1_100_20_model"
    net=paper.cloudpickle.loads(weights.read_bytes())
    assert all(a.dtype==np.float64 for a in jax.tree_util.tree_leaves(net) if hasattr(a,"dtype"))
    _,spec=paper.get_SNO(paper.random.PRNGKey(40),paper.jnp.zeros((1,n,n)),n)
    A,b=paper.dataset(n,20,paper.random.PRNGKey(12))
    parts=[(A[j*4:j*4+4],b[j*4:j*4+4]) for j in range(5)]
    assert np.all(np.asarray(A.data)==np.asarray(A.data[0]))
    assert np.all(np.asarray(A.indices)==np.asarray(A.indices[0]))
    a=coo_matrix((np.asarray(A.data[0]),tuple(np.asarray(A.indices[0]).T)),
                 shape=(n*n,n*n)).tocsr()
    d=float(a.diagonal()[0])
    assert np.all(a.diagonal()==d)
    op=A[0]
    tol=1e-6
    # 只复用表 2 的停止步数和直接残差；本表三种策略均在同一批次独立计时。
    ref_name="author_JAX_CPU_gpu_training_1e-06"+("_with_notay" if native or ON_CLUSTER else "")+".json"
    ref=json.loads((root/ref_name).read_text(encoding="utf8"))
    if native:
        assert ref["weights_sha256"]==hashlib.sha256(weights.read_bytes()).hexdigest()
        assert ref["source_sha256"]==hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        assert ref["test_seed"]==12 and ref["grid"]==n and ref["tol"]==tol
    baseline=ref["rows"]["SNO"]
    methods={"SNO":(1,0,0.),"J1":(q,1,1.),"WJ4":(q,4,.8)}
    start=datetime.now().isoformat()

    class Switch:
        # 原函数每次外迭代恰好做一次 vmap(model)，每个四例批次从第 0 步开始。
        def __init__(self, name):
            self.interval,self.sweeps,self.w=methods[name]
            self.step=self.calls=0

        def __call__(self, v, analysis, synthesis):
            k=self.step
            self.step+=1
            if k%self.interval==0:
                self.calls+=1
                return net(v,analysis,synthesis)
            r=v.reshape(-1)
            y=(self.w/d)*r
            for _ in range(self.sweeps-1):
                y=y+(self.w/d)*(r-op@y)
            return y.reshape(v.shape)

    def run(name,steps,verify):
        secs=0.
        traj,actual,counts=[],[],[]
        for j,(mat,rhs) in enumerate(parts):
            fn=net if name=="SNO" else Switch(name)
            jax.block_until_ready((mat,rhs,net))
            begin=perf_counter()
            out=paper.FCG(mat,rhs,model=fn,N_iter=steps,m_max=20,
                          optimization_specification=spec,count_values=False,j=j)
            jax.block_until_ready(out)
            secs+=perf_counter()-begin
            if name!="SNO":
                assert fn.step==steps and fn.calls==(steps+q-1)//q
            counts.append(steps if name=="SNO" else fn.calls)
            _,r,x,_=out
            r0=np.linalg.norm(np.asarray(r[:,:,0]),axis=1)
            if verify:
                traj.append(np.linalg.norm(np.asarray(r),axis=1)/r0[:,None])
            err=np.asarray(rhs)-(a@np.asarray(x[:,:,-1]).T).T
            actual.append(np.linalg.norm(err,axis=1)/r0)
            del out,x,r
        assert len(set(counts))==1
        return secs,counts[0],np.concatenate(actual),np.concatenate(traj) if verify else None

    rows={}
    curves={}
    for name,(interval,sweeps,w) in methods.items():
        steps=baseline["curve"]
        if name!="SNO":
            cap=min(steps*3,2*n)
            _,_,_,r=run(name,cap,True)
            steps=int(first(r.mean(0),tol))
            if steps<1 and cap<2*n:
                _,_,_,r=run(name,2*n,True)
                steps=int(first(r.mean(0),tol))
        if steps<=0:
            raise RuntimeError(f"{name} 未在 {2*n} 步内达标")
        _,calls,direct,rec=run(name,steps,True)
        assert first(rec.mean(0),tol)==steps and direct.mean()<=tol
        if name=="SNO":
            np.testing.assert_allclose(direct,baseline["direct_at_stop"],rtol=1e-8,atol=1e-14)
        else:
            np.testing.assert_allclose(rec,r[:,:steps+1],rtol=1e-9,atol=1e-14)
        curves[name]=rec
        rows[name]=dict(interval=interval,sweeps=sweeps,omega=w,steps=steps,calls=calls,
            preconditioner_matvecs=(steps-calls)*max(sweeps-1,0),direct=direct.tolist(),
            direct_mean=float(direct.mean()),seconds=[])
        print(n,name,"步数",steps,"网络",calls,"重算残差",direct.mean(),flush=True)
    for i in range(repeats):
        keys=list(methods)
        for name in keys[i%len(keys):]+keys[:i%len(keys)]:
            row=rows[name]
            sec,calls,err,_=run(name,row["steps"],False)
            assert calls==row["calls"]
            np.testing.assert_allclose(err,row["direct"],rtol=1e-8,atol=1e-14)
            row["seconds"].append(sec)
        print(i+1,"轮", [round(v["seconds"][-1],4) for v in rows.values()],flush=True)
    for name,row in rows.items():
        row["median_s"]=median(row["seconds"])
        row["speedup"]=rows["SNO"]["median_s"]/row["median_s"]
    report=dict(grid=n,test_seed=12,count=20,batch=4,tol=tol,history=20,precision="float64",
        device=ref["cpu"],jax=jax.__version__,weights=hashlib.sha256(weights.read_bytes()).hexdigest(),
        source=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),count_values=False,repeats=repeats,
        warmup=1,start=start,end=datetime.now().isoformat(),rows=rows)
    if ON_CLUSTER:
        report.update(slurm=os.environ["SLURM_JOB_ID"],cpu_ids=sorted(os.sched_getaffinity(0)),node=os.environ["SLURMD_NODENAME"])
        assert (report["node"],len(report["cpu_ids"]))==(ref["node"],len(ref["cpu_ids"]))
    np.savez(path.with_suffix(".npz"),**curves)
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    print({k:(v["steps"],v["calls"],v["median_s"],v["speedup"]) for k,v in rows.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--grid",type=int,required=True,choices=(32,64,128))
    p.add_argument("--q",type=int,default=2,choices=(2,4,8,16))
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--native",action="store_true",help="沿用表 2 的 128 原生 JAX 权重和残差")
    args=p.parse_args()
    test(args.grid,args.q,args.repeats,args.native)
