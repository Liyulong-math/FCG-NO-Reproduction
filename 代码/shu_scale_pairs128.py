"""表3的尺度核验：在与作者相同的128个方程上，以 g 为物理初值生成训练对。"""
import json
import os
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from shu_jax_fixed128 import api, jax, ROOT, REPO, SOURCE, PAIRS, sha, N

D = ROOT / "scale_diag"
PARTS = 8
BASE = ROOT / "Krylov_N128_samples128.npy"


def check(A, r, e):
    defect = np.linalg.norm((A @ e.T).T - r, axis=1)
    return float(np.max(defect)), float(np.max(abs(np.linalg.norm(r, axis=1)-1)))


def part(j):
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    assert jax.__version__ == "0.4.35" and 0 <= j < PARTS
    src = REPO / "pipelines/pipeline_poisson_fixed_grid_SNO.py"
    assert sha(src) == SOURCE
    dst = D / f"phys_pairs_{j}.npy"
    assert not dst.exists()
    old = np.load(BASE,mmap_mode="r",allow_pickle=False)
    assert old.shape == (12800,2,N*N) and old.dtype == np.float64
    key = api.random.PRNGKey
    A,f = api.dataset(N,N,key(2))
    assert A.dtype == f.dtype == np.float64
    mat = coo_matrix((np.asarray(A.data[0]),tuple(np.asarray(A.indices[0]).T)),
                     shape=(N*N,N*N)).tocsr()
    assert mat.nnz==81408 and np.all(mat.diagonal()==4*((N+1)/N)**2)
    tmp = dst.with_suffix(".partial")
    out = np.lib.format.open_memmap(tmp,mode="w+",shape=(1600,2,N*N),dtype=np.float64)
    errors = np.zeros(5)
    for i in range(8):
        t = j*8+i
        sl = slice(2*t,2*t+2)
        a,b = A[sl], f[sl]
        g = api.random.normal(key(t),(2,N*N))
        bg = api.jsparse.bcoo_dot_general(a,g,dimension_numbers=((2,1),(0,0)))
        # 与原训练集核查随机向量、右端、配对位置及精确解。
        orig_r = b-bg
        orig_mag = api.jnp.linalg.norm(orig_r,axis=1)[:,None]
        exact = api.get_exact_solution(a,b,grid=N,N_samples=2).reshape(2,N*N)
        pos = np.array([200*t,200*t+100])
        dr = np.max(abs(old[pos,0]-np.asarray(orig_r/orig_mag)))
        de = np.max(abs(old[pos,1]-np.asarray((exact-g)/orig_mag)))
        assert dr<1.e-11 and de<1.e-9,(t,dr,de)
        # B=A_h/N^2。固定 B 和随机向量 g，取 B u=f/N^2 即物理初值 u0=g。
        _,R,X,_ = api.FCG(a,b/(N*N),model=lambda r:r,N_iter=99,m_max=20,
                          optimization_specification={"res_func":api.res_func},count_values=False,j=t)
        np.testing.assert_array_equal(X[:,:,0],g)
        np.testing.assert_allclose(R[:,:,0],b/(N*N)-bg,atol=1e-13,rtol=1e-13)
        r = R.transpose(0,2,1).reshape(200,N,N)
        norm = api.jnp.linalg.norm(r,axis=(1,2))
        e = (exact[:,:,None]/(N*N)-X).transpose(0,2,1).reshape(200,N,N)
        z = out[i*200:(i+1)*200]
        z[:,0] = np.asarray(api.jnp.einsum("bij,b->bij",r,1/norm)).reshape(200,-1)
        z[:,1] = np.asarray(api.jnp.einsum("bij,b->bij",e,1/norm)).reshape(200,-1)
        assert np.isfinite(z).all()
        err,unit=check(mat,z[:,0],z[:,1])
        oldblock=old[200*t:200*(t+1)]
        baseerr,_=check(mat,oldblock[:,0],oldblock[:,1])
        errors=np.maximum(errors,[dr,de,err,unit,baseerr])
        print("batch",t,"errors",errors,flush=True)
    assert errors[2]<1.e-8 and errors[3]<1.e-12 and errors[4]<1.e-8, errors
    out.flush()
    del out
    tmp.rename(dst)
    info=dict(part=j,sha=sha(dst),errors=errors.tolist(),code=sha(Path(__file__)),
              job=os.environ["SLURM_JOB_ID"],source=SOURCE)
    dst.with_suffix(".json").write_text(json.dumps(info,indent=2))


def join():
    assert sha(BASE)==PAIRS
    dst=D/"Krylov_phys128.npy"
    assert not dst.exists()
    tmp=dst.with_suffix(".partial")
    out=np.lib.format.open_memmap(tmp,mode="w+",shape=(12800,2,N*N),dtype=np.float64)
    records=[]
    for j in range(PARTS):
        partfile=D/f"phys_pairs_{j}.npy"
        record=json.loads(partfile.with_suffix(".json").read_text())
        assert record["sha"]==sha(partfile) and record["part"]==j
        assert record["code"]==sha(Path(__file__)) and record["source"]==SOURCE
        out[j*1600:(j+1)*1600]=np.load(partfile,mmap_mode="r",allow_pickle=False)
        records.append(record)
    out.flush()
    del out
    tmp.rename(dst)
    info=dict(parts=records,sha=sha(dst),base=PAIRS,shape=[12800,2,N*N],
              metric=["initial_r","initial_e","Be-r","unit_r","original_Be-r"],
              errors=np.max([v["errors"] for v in records],axis=0).tolist())
    dst.with_suffix(".json").write_text(json.dumps(info,indent=2))
    print(info["sha"],info["errors"])


if __name__=="__main__":
    if "SLURM_ARRAY_TASK_ID" in os.environ:
        part(int(os.environ["SLURM_ARRAY_TASK_ID"]))
    else:
        join()
