"""同网格与跨网格训练集。按作者的两个方程一批生成，分片存入一个双精度数组。"""
import argparse
import gc
import shutil
from run_author_cuda import np, paper, OUTPUT, train_cuda
from author_solve_cuda import setting


def krylov_pairs(n, samples, A, f):
    cache = OUTPUT / f"Krylov_N{n}_samples{samples}.npy"
    shape = (samples * 100, 2, n*n)
    if not cache.exists():
        if shutil.disk_usage(OUTPUT).free < np.prod(shape)*8 + 3*1024**3:
            raise OSError("训练对存储空间不足，保留已有结果")
        part = cache.with_suffix(".partial")
        if part.exists():
            raise FileExistsError(f"需核对未完成的训练数据 {part}")
        z = np.lib.format.open_memmap(part, mode="w+", shape=shape, dtype=np.float64)
        opt = {"res_func":paper.res_func}
        jnp = paper.jnp
        for j in range(samples//2):
            sl = slice(2*j,2*j+2)
            block = slice(200*j,200*j+200)
            _, R, X, _ = paper.FCG(A[sl], f[sl], model=lambda r:r, N_iter=99,
                                    m_max=20, optimization_specification=opt, count_values=False,j=j)
            exact = paper.get_exact_solution(A[sl], f[sl], grid=n,N_samples=2).reshape(2,n*n,1)
            residual = R.transpose(0,2,1).reshape(200,n,n)
            mag = jnp.linalg.norm(residual,axis=(1,2))
            error = (jnp.repeat(exact, 100, axis=2)-X).transpose(0,2,1).reshape(200,n,n)
            z[block,0] = np.asarray(jnp.einsum("bij,b->bij",residual,1/mag)).reshape(200,-1)
            z[block,1] = np.asarray(jnp.einsum("bij,b->bij",error,1/mag)).reshape(200,-1)
            if not np.isfinite(z[block]).all():
                raise FloatingPointError(f"第 {j} 批包含非有限样本")
            if j%4 == 0 or j+1 == samples//2:
                print("已生成",j+1,"/",samples//2,flush=True)
        z.flush()
        del z
        part.rename(cache)
    z = np.load(cache,mmap_mode="r",allow_pickle=False)
    assert z.shape == shape and z.dtype == np.float64
    return z[:,0].reshape(-1,n,n),z[:,1]


def run(grid, label):
    setting()
    samples = 100 if label=="Transfer" else grid
    dest = OUTPUT / (f"CUDA_N{grid}" + ("" if label=="SNO" else "_" + label))
    dest.mkdir(exist_ok=True)
    if (dest/"config.json").exists():
        raise FileExistsError("已有训练记录")
    print("训练",label,grid,samples,flush=True)
    key = paper.random.PRNGKey
    A,f = paper.dataset(grid,samples,key(2))
    x,y = krylov_pairs(grid,samples,A,f)
    del f
    paper.clear_caches()
    gc.collect()
    box,spec = paper.get_SNO(key(40),paper.jnp.asarray(x[0][None]),grid)
    trained,history = train_cuda(box["model"],A,x,y,spec,100,dest,label)
    assert len(history)==150
    print("已完成全部更新",label,grid,len(history)*len(history[0]),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--grid",type=int,choices=(32,64,128),required=True)
    p.add_argument("--label",choices=("SNO","L2","Transfer"),required=True)
    a = p.parse_args()
    run(a.grid, a.label)
