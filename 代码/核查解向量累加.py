"""只读作者 FCG 的每步修正量，比较顺序累加和双精度补偿累加后的真实残差。"""
import argparse
import hashlib
import json
import sys
from types import FunctionType
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix

from author_jax_curves import batched_poisson, verify_poisson
from run_author_jax_cpu import OUTPUT, jax, SOURCE
from pipelines import pipeline_poisson_diff_grids_SNO as api


class Observe:
    """仅旁路读取 beta*P；作者的 X、R、P、步长和返回值均不改变。"""
    def __init__(self, mat, rhs):
        self.mat=mat
        self.rhs=np.asarray(rhs)
        self.norms=[]
        self.correction=0.

    def __getattr__(self, name):
        return getattr(api.jnp,name)

    def einsum(self, expr, *args, **kw):
        v=api.jnp.einsum(expr,*args,**kw)
        if expr!="b, bj->bj":
            return v
        env=sys._getframe(1).f_locals
        if args[0] is not env.get("beta") or args[1] is not env["P"]:
            return v
        assert len(self.norms)==env["idx"]
        if not self.norms:
            self.total=np.asarray(env["X"][:,:,0])
        y=np.asarray(v)-self.correction
        new=self.total+y
        self.correction=(new-self.total)-y
        self.total=new
        self.norms.append(np.linalg.norm(self.rhs-(self.mat@new.T).T,axis=1))
        return v


def check(grid,backend,nb):
    assert jax.default_backend()=="cpu" and api.config.x64_enabled
    root=OUTPUT/f"{backend}_N{grid}_Transfer_lr001"
    name="author_JAX_CPU_Transfer_N256"
    meta=json.loads((root/(name+".json")).read_text(encoding="utf8"))
    src=SOURCE.with_name("pipeline_poisson_diff_grids_SNO.py")
    assert Path(api.FCG.__code__.co_filename).resolve()==src
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest(src)==meta["source_sha256"]=="7ed321fe419b0ed18b0ec6c5f6ff05b055df63966e6fc78c626e0e0c5c97032e"
    assert [meta[k] for k in ("train_grid","test_grid","count","test_seed","batch","max_steps","m_max","dtype")]==[grid,256,20,12,4,300,20,"float64"]
    model=root/f"Transfer_N{grid}_model"
    assert meta["weights_sha256"]==digest(model)
    net=api.cloudpickle.loads(model.read_bytes())
    a,s=api.anal_synth(256)
    A,b=batched_poisson(api,256,20,api.random.PRNGKey(12))
    assert A.dtype==b.dtype==np.float64
    mat=coo_matrix((np.asarray(A.data[0]),tuple(np.asarray(A.indices[0]).T)),shape=(65536,65536)).tocsr()
    verify_poisson(mat,256)
    with np.load(root/(name+".npz")) as old:
        rec=old["rec"]
        direct=old["direct"]
    blocks=[]
    stamp=json.dumps(meta,sort_keys=True)
    for j in range(nb):
        out=root/f"补偿累加复核_{j}.npz"
        sl=slice(j*4,j*4+4)
        if not out.exists():
            obs=Observe(mat,b[sl])
            fn=api.FCG
            run=FunctionType(fn.__code__,dict(fn.__globals__,jnp=obs),fn.__name__,fn.__defaults__,fn.__closure__)
            part=run(A[sl],b[sl],net,300,20,{"res_func":api.res_func},analysis=a,synthesis=s,count_values=False,j=j)
            jax.block_until_ready(part)
            _,R,X,_=part
            assert len(obs.norms)==300 and np.asarray(obs.norms).dtype==np.float64
            d=np.empty_like(direct[sl])
            r=np.empty_like(rec[sl])
            for m in range(4):
                f=np.asarray(b[4*j+m])[:,None]
                for start in range(0,301,8):
                    k=slice(start,start+8)
                    d[m,k]=np.linalg.norm(f-mat@np.asarray(X)[m,:,k],axis=0)
                    r[m,k]=np.linalg.norm(np.asarray(R)[m,:,k],axis=0)
            c=np.column_stack((d[:,0],np.asarray(obs.norms).T))/r[:,:1]
            d/=r[:,:1]
            r/=r[:,:1]
            # 要求每个样本的全部 301 个点与原作者运行记录逐位相同。
            np.testing.assert_array_equal(rec[sl],r)
            np.testing.assert_array_equal(direct[sl],d)
            assert np.isfinite(c).all()
            del X,R,part,run,obs
            with out.open("xb") as f:
                np.savez(f,stamp=stamp,batch=j,rec=r,direct=d,comp=c)
        with np.load(out) as z:
            assert z["stamp"].item()==stamp and z["batch"].item()==j
            np.testing.assert_array_equal(rec[sl],z["rec"])
            np.testing.assert_array_equal(direct[sl],z["direct"])
            blocks.append(z["comp"])
        print(j+1,"批，原轨迹相同；末步重算/补偿",direct[sl,-1].mean(),blocks[-1][:,-1].mean(),flush=True)
    for key,rr in [("递推",rec[:4*nb]),("直接",direct[:4*nb]),("补偿",np.concatenate(blocks))]:
        z=rr.mean(0)
        h=[int(k[0]) if k.size else None for k in [np.flatnonzero(z<=tol) for tol in [1e-3,1e-6,1e-12]]]
        print(len(rr),key,h,"最低值",z.min(),"第218步",z[218],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--grid",type=int,choices=(64,128),required=True)
    p.add_argument("--backend",choices=("CUDA","JAX"),required=True)
    p.add_argument("--batches",type=int,choices=range(1,6),default=5)
    args=p.parse_args()
    check(args.grid,args.backend,args.batches)
