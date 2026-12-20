"""Poisson 表 1。使用作者 FCG，以式 (15)、(16) 与 SuperLU 构造传统预条件。"""
import argparse
import json
import scipy
from scipy.sparse import coo_matrix, tril, triu
from scipy.sparse.linalg import spilu, spsolve_triangular

from author_jax_timing import first
from run_author_jax_cpu import OUTPUT, SOURCE, jax, np, paper


def operator(a, name, count, info):
    diag = a.diagonal()[:,None]
    if name == "GS":
        factors = ((tril(a,format="csr"), True), (triu(a,format="csr"), False))
    if name == "ILU":
        lu = spilu(a.tocsc(), fill_factor=count, drop_tol=1e-4, permc_spec="COLAMD")
        info.update(ilu_nnz=lu.L.nnz+lu.U.nnz, drop_tol=1e-4, ordering="COLAMD")

    def apply(batch):
        f = np.asarray(batch).T
        assert f.ndim==2 and f.dtype==np.float64
        if name == "ILU":
            return lu.solve(f).T.copy()
        y = np.zeros_like(f)
        for _ in range(count):
            if name == "Jacobi":
                y += (f-a@y)/diag
            else:
                for factor, lower in factors:
                    y += spsolve_triangular(factor, f-a@y, lower=lower)
        return y.T.copy()

    # 在作者的 vmap 内把 4 个独立右端项交给同一矩阵的 SciPy 稀疏运算。
    def model(r):
        return jax.pure_callback(apply,jax.ShapeDtypeStruct(r.shape,r.dtype),r,
                                 vmap_method="legacy_vectorized")
    return model


def check(n):
    assert paper.config.x64_enabled and jax.default_backend()=="cpu"
    assert paper.FCG.__code__.co_filename==str(SOURCE)
    path = OUTPUT / f"CUDA_N{n}"
    A,b=paper.dataset(n,20,paper.random.PRNGKey(12))
    assert A.dtype==b.dtype==np.float64
    assert np.all(np.asarray(A.data)==np.asarray(A.data[0]))
    assert np.all(np.asarray(A.indices)==np.asarray(A.indices[0]))
    a=coo_matrix((np.asarray(A.data[0]),tuple(np.asarray(A.indices[0]).T)),
                 shape=(n*n,n*n)).tocsr()
    print(n,"CPU",jax.__version__,"SciPy",scipy.__version__,"矩阵",a.shape,"非零元",a.nnz)
    limit=min(4*n,400)
    for name,count in (("Jacobi",4),("GS",1),("GS",4),("ILU",1),("ILU",8)):
        method = name+str(count)
        out = path / f"author_JAX_CPU_{method}.json"
        if out.exists():
            print("已有记录",out.name)
            continue
        info=dict(test_grid=n,method=method,nnz=a.nnz,count=20,batch=4,test_seed=12,
                  m_max=20,jax=jax.__version__,scipy=scipy.__version__,dtype="float64",
                  steps_limit=limit,device="cpu",tol=1e-6)
        model=operator(a,name,count,info)
        traces, truths=[],[]
        for j in range(5):
            sl=slice(4*j,4*j+4)
            _,res,sol,_=paper.FCG(A[sl],b[sl],model=model,N_iter=limit,m_max=20,
                                  optimization_specification={"res_func":paper.res_func},
                                  count_values=False,j=j)
            rec=np.linalg.norm(np.asarray(res),axis=1)
            direct=np.empty_like(rec)
            for m,x in enumerate(np.asarray(sol)):
                f=np.asarray(b[4*j+m])[:,None]
                for k in range(0,limit+1,16):
                    col=slice(k,k+16)
                    direct[m,col]=np.linalg.norm(f-a@x[:,col],axis=0)
            traces.append(rec/rec[:,:1])
            truths.append(direct/rec[:,:1])
            del res,sol,x
        r,d=map(np.concatenate,(traces,truths))
        assert np.isfinite(r).all() and np.isfinite(d).all()
        i=int(first(r.mean(0),1e-6))
        assert i>0 and int(first(d.mean(0),1e-6))==i
        assert np.max(first(d,1e-6))<=limit and np.min(first(d,1e-6))>0
        info.update(curve=i,first=first(r,1e-6).tolist(),direct_first=first(d,1e-6).tolist(),
                    direct_mean=float(d[:,i].mean()),max_gap=float(np.max(abs(d-r))))
        print(n,method,i,info["direct_mean"],info["max_gap"],info.get("ilu_nnz",""),flush=True)
        np.savez(out.with_suffix(".npz"),rec=r,direct=d)
        out.write_text(json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--grid",type=int,choices=(32,64,128),required=True)
    check(p.parse_args().grid)
