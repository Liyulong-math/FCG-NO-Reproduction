"""表 5 的 128² 试验：保留未达标的轨迹，只对实际收敛的配置计时。"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from scipy.sparse import coo_matrix
from shu_cpu_test import prepare, sha, SOURCE, jax, paper
from author_jax_timing import first


def run_case(task):
    n=128
    q=2
    tol=1.e-6
    root=prepare(n,"SNO")
    cpu=next(v.split(":",1)[1].strip() for v in Path("/proc/cpuinfo").read_text().splitlines() if v.startswith("model name"))
    weights=root/"SNO_FCG_128_1_100_20_model"
    net=paper.cloudpickle.loads(weights.read_bytes())
    _,spec=paper.get_SNO(paper.random.PRNGKey(40),paper.jnp.zeros((1,n,n)),n)
    A,b=paper.dataset(n,20,paper.random.PRNGKey(12))
    parts=[(A[j*4:j*4+4],b[j*4:j*4+4]) for j in range(5)]
    assert np.all(np.asarray(A.data)==np.asarray(A.data[0]))
    assert np.all(np.asarray(A.indices)==np.asarray(A.indices[0]))
    a=coo_matrix((np.asarray(A.data[0]),tuple(np.asarray(A.indices[0]).T)),shape=(n*n,n*n)).tocsr()
    d=float(a.diagonal()[0])
    assert np.all(a.diagonal()==d) and d==4*((n+1)/n)**2
    op=A[0]
    methods={"SNO":(1,0,0.),"J1":(q,1,1.),"WJ4":(q,4,.8)}
    start=datetime.now().isoformat()
    print(task,cpu,os.sched_getaffinity(0),flush=True)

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
            if task=="check_all":
                # 分别回代每个方程的每一步，不改变计时分支。
                z=np.asarray(x)
                checks=[np.linalg.norm(np.asarray(rhs)-(a@z[:,:,u].T).T,axis=1)/r0 for u in range(steps+1)]
                actual.append(np.stack(checks,axis=1))
            else:
                actual.append(np.linalg.norm(err,axis=1)/r0)
            del out,x,r
        assert len(set(counts))==1
        return secs,counts[0],np.concatenate(actual),np.concatenate(traj) if verify else None


    def file(name):
        return root/("alt128_"+name+".npz")

    if task=="check_all":
        dest=root/"alt128_check_all.npz"
        if dest.exists():
            raise FileExistsError(dest)
        arrays={}
        for name in ("WJ4","J1"):
            with np.load(file(name)) as z:
                assert z["weights"].item()==sha(weights) and z["source"].item()==sha(SOURCE)
                ref=z["rec"]
            k=int(first(ref.max(0),tol))
            assert k>0
            _,calls,direct,rec=run(name,k,True)
            assert rec.shape==direct.shape==(20,k+1) and calls==(k+1)//2
            np.testing.assert_allclose(rec,ref[:,:k+1],atol=1e-14,rtol=1.e-9)
            assert first(direct.max(0),tol)==k
            print(name,k,"前步及本步的最大相对残差",direct.max(0)[-2:],flush=True)
            arrays[name]=direct
        with dest.open("xb") as fp:
            np.savez(fp,weights=sha(weights),source=sha(SOURCE),job=os.environ["SLURM_JOB_ID"],**arrays)
        return

    if task in ("WJ4","J1"):
        path=file(task)
        if path.exists():
            raise FileExistsError(path)
        for limit in (48,128,256):
            _,_,at_end,r=run(task,limit,True)
            assert np.isfinite(r).all()
            k=int(first(r.mean(0),tol))
            print(task,limit,k,r.mean(0).min(),at_end.mean(),flush=True)
            if k>0:
                _,calls,stop,rc=run(task,k,True)
                np.testing.assert_allclose(rc,r[:,:k+1],atol=1.e-14,rtol=1.e-9)
                assert stop.mean()<=tol and calls==(k+1)//2
                break
        if k<0:
            stop=at_end
        with path.open("xb") as fp:
            np.savez(fp,weights=sha(weights),source=sha(SOURCE),rec=r,steps=k,direct=stop,job=os.environ["SLURM_JOB_ID"])
        print(task,"核验完成",k,stop.mean(),flush=True)
        return

    assert task=="times" and len(os.sched_getaffinity(0))==8 and "8573C" in cpu
    out=root/"alt_JAX_CPU_q2.json"
    assert not out.exists()
    curves={}
    rows={}
    ok=[]
    for name,(interval,sweeps,w) in methods.items():
        if name=="SNO":
            cfg=json.loads((root/"author_JAX_CPU_SNO.json").read_text())
            assert cfg["weights_sha256"]==sha(weights) and cfg["source_sha256"]==sha(SOURCE)
            with np.load(root/"author_JAX_CPU_SNO.npz") as z:
                r=z["rec"]
                k=int(first(r.mean(0),tol))
                stop=z["direct"][:,k]
        else:
            with np.load(file(name)) as z:
                assert z["weights"].item()==sha(weights) and z["source"].item()==sha(SOURCE)
                r=z["rec"]
                k=int(z["steps"])
                stop=z["direct"]
        assert r.shape[0]==20 and int(first(r.mean(0),tol))==k
        if k>0:
            _,calls,direct,rc=run(name,k,True)
            np.testing.assert_allclose(rc,r[:,:k+1],atol=2e-14,rtol=1e-7)
            assert direct.mean()<=tol and first(rc.mean(0),tol)==k
            np.testing.assert_allclose(direct,stop,rtol=1.e-7,atol=2.e-14)
            ok.append(name)
        else:
            assert r.shape==(20,257) and r.mean(0).min()>tol
            calls=256//interval
            direct=stop
            rc=r
        curves[name]=rc
        rows[name]=dict(interval=interval,sweeps=sweeps,omega=w,steps=k,calls=calls,
            preconditioner_matvecs=(rc.shape[1]-1-calls)*max(sweeps-1,0),
            direct=direct.tolist(),direct_mean=float(direct.mean()),seconds=[])
        print(name,k,calls,direct.mean(),flush=True)
    for i in range(3):
        for name in ok[i%len(ok):]+ok[:i%len(ok)] if ok else []:
            row=rows[name]
            sec,calls,err,_=run(name,row["steps"],False)
            assert calls==row["calls"]
            np.testing.assert_allclose(err,row["direct"],rtol=1e-8,atol=1e-14)
            row["seconds"].append(sec)
        print(i+1,"轮",[round(rows[k]["seconds"][-1],4) for k in ok],flush=True)
    for name,row in rows.items():
        row["median_s"]=median(row["seconds"]) if name in ok else None
        row["speedup"]=rows["SNO"]["median_s"]/row["median_s"] if name in ok and "SNO" in ok else None
    report=dict(grid=n,test_seed=12,count=20,batch=4,tol=tol,history=20,precision="float64",
        device=cpu,jax=jax.__version__,weights=sha(weights),source=sha(SOURCE),count_values=False,
        repeats=3,warmup=1,start=start,end=datetime.now().isoformat(),rows=rows,
        slurm=os.environ["SLURM_JOB_ID"],cpu_ids=sorted(os.sched_getaffinity(0)),node=os.environ["SLURMD_NODENAME"])
    np.savez(out.with_suffix(".npz"),**curves)
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    print("计时核验完成",[(k,v["steps"],v["median_s"]) for k,v in rows.items()])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=["J1","WJ4","times","check_all"])
    run_case(p.parse_args().task)
