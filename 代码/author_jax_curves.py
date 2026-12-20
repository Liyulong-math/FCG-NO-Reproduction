"""表 3、5：原版 JAX FCG 的残差轨迹。逐批重算 b-Ax，不改作者更新式。"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from scipy.sparse import coo_matrix, diags, kronsum

from author_jax_timing import first
from run_author_jax_cpu import OUTPUT, SOURCE, paper, jax, np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def batched_poisson(api,grid,count,key):
    # Windows 下 NumPy 的 int32 累乘在 65536^2 处溢出。
    # FD_2D 已给出二维稀疏矩阵，直接增添批次维，不展平矩阵索引。
    data,indices,rhs=[],[],[]
    for k in api.random.split(key,count):
        b,a=api.FD_2D(grid,[lambda x,y:1,api.get_functions(k)])
        assert a.shape==(grid**2,grid**2) and a.n_batch==0
        data.append(a.data)
        indices.append(a.indices)
        rhs.append(b)
    A=api.jsparse.BCOO((api.jnp.stack(data),api.jnp.stack(indices)),
                        shape=(count,grid**2,grid**2))
    return A,api.jnp.stack(rhs)


def verify_poisson(mat,n):
    # 作者用 (n+1)^2/n^2 归一化；独立按两方向的 Kronecker 和核对边界与行列编号。
    d = diags([-1.,2.,-1.],[-1,0,1],shape=(n,n),format="csr")
    expected = kronsum(d,d,format="csr") * ((n+1)/n)**2
    mat.sort_indices()
    expected.sort_indices()
    np.testing.assert_array_equal(mat.indptr,expected.indptr)
    np.testing.assert_array_equal(mat.indices,expected.indices)
    np.testing.assert_allclose(mat.data,expected.data,rtol=2e-14,atol=0)
    print("五点算子逐项核对通过",n,mat.nnz,flush=True)


def batch_curves(api, model, args, A, rhs, mat, j, steps, observe=False):
    sl=slice(j*4,j*4+4)
    a,b=A[sl],rhs[sl]
    jax.block_until_ready((a,b))
    solver=api.FCG
    if observe:
        # 仅在迁移实验中另算双精度补偿和，不用于计时或方向更新。
        from types import FunctionType
        from 核查解向量累加 import Observe
        obs=Observe(mat,b)
        fn=solver
        solver=FunctionType(fn.__code__,dict(fn.__globals__,jnp=obs),fn.__name__,fn.__defaults__,fn.__closure__)
    t=perf_counter()
    out=solver(a,b,model=model,N_iter=steps,m_max=20,count_values=False,j=j,**args)
    jax.block_until_ready(out)
    seconds=perf_counter()-t
    _,rr,xx,_=out
    assert rr.dtype==xx.dtype==np.float64
    rec=np.empty((4,steps+1),dtype=np.float64)
    direct=np.empty_like(rec)
    for m in range(4):
        r=np.asarray(rr)[m]
        x=np.asarray(xx)[m]
        f=np.asarray(b)[m,:,None]
        for k in range(0,steps+1,8):
            col=slice(k,k+8)
            rec[m,col]=np.linalg.norm(r[:,col],axis=0)
            direct[m,col]=np.linalg.norm(f-mat@x[:,col],axis=0)
    np.testing.assert_allclose(rec[:,0],direct[:,0],rtol=1e-12,atol=0)
    extra={}
    if observe:
        assert len(obs.norms)==steps
        comp=np.column_stack((direct[:,0],np.asarray(obs.norms).T))/rec[:,:1]
        assert comp.shape==direct.shape and comp.dtype==np.float64 and np.isfinite(comp).all()
        extra["comp"]=comp
    return rec/rec[:,:1],direct/rec[:,:1],seconds,extra


def evaluate(n, target, label, code_default=False, native=False, batch_index=None):
    assert paper.config.x64_enabled and jax.default_backend()=="cpu"
    root=OUTPUT/(f"CUDA_N{n}" if label=="SNO" else f"CUDA_N{n}_{label}")
    if code_default:
        assert n in (32,64,128) and label == "Transfer"
        root = OUTPUT/f"CUDA_N{n}_Transfer_lr001"
    fixed_native=native and not code_default
    if fixed_native:
        assert n==target==128 and label in ("SNO","L2")
        root=OUTPUT/f"JAX_N128_{label}"
    elif native:
        assert n in (32,64,128) and label=="Transfer"
        root=OUTPUT/f"JAX_N{n}_Transfer_lr001"
    cfg=json.loads((root/"config.json").read_text(encoding="utf8"))
    assert cfg["epochs"]==150 and cfg["precision"]=="float64" and cfg["grid"]==n
    if native:
        if fixed_native:
            assert cfg["source_sha256"]==digest(SOURCE)
            assert cfg["actual_sha256"]==cfg["batch_indices_sha256"] and cfg["steps"]==240000
        else:
            assert cfg["source_sha256"]=="7ed321fe419b0ed18b0ec6c5f6ff05b055df63966e6fc78c626e0e0c5c97032e"
        assert digest(root/"weights.npz")==cfg["weights_sha256"]
    else:
        assert bool(cfg.get("diagnostic"))==code_default
    assert cfg["lr"]==(1e-3 if code_default else 5e-4) and cfg.get("label","SNO")==label
    assert cfg.get("samples",n)==(100 if label=="Transfer" else n)
    assert cfg["width"]==(80 if n==128 and not code_default else 32)
    assert cfg["batch"]==(8 if n==128 else 32)
    if label=="L2":
        base=OUTPUT/("JAX_N128_SNO" if fixed_native else f"CUDA_N{n}")/"config.json"
        if fixed_native:
            assert base.is_file() and cfg["pairs_file_sha256"]==json.loads(base.read_text())["pairs_file_sha256"]
        if base.is_file():
            assert cfg["batch_indices_sha256"]==json.loads(base.read_text(encoding="utf8"))["batch_indices_sha256"]
        else:
            # 同一训练序列允许先测试已完成的网络。发表格之前另查两组完整抽样哈希。
            assert n==128 and cfg["matched_notay_epochs"]>=82
            pack=OUTPUT/"test1217"/"L2128.pt"
            assert digest(pack)==cfg["input_sha256"]
            draws=hashlib.sha256()
            ids=paper.jnp.linspace(0,12799,12800,dtype=paper.jnp.int64)
            for i in range(150):
                idx=paper.random.choice(paper.random.PRNGKey(i),ids,shape=(1600,8))
                draws.update(np.asarray(idx).tobytes())
            assert draws.hexdigest()==cfg["batch_indices_sha256"]
    model_path=root/(f"SNO_FCG_{n}_1_100_20_model" if label=="SNO" else f"{label}_N{n}_model")
    with model_path.open("rb") as f:
        model=paper.cloudpickle.load(f)
    assert all(x.dtype==np.float64 for x in jax.tree_util.tree_leaves(model) if hasattr(x,"dtype"))
    if label=="Transfer":
        assert (n,target) in ((32,64),(32,128),(64,128),(64,256),(128,256))
        source=SOURCE.with_name("pipeline_poisson_diff_grids_SNO.py")
        assert digest(source)=="7ed321fe419b0ed18b0ec6c5f6ff05b055df63966e6fc78c626e0e0c5c97032e"
        from pipelines import pipeline_poisson_diff_grids_SNO as api
        a,s=api.anal_synth(target)
        args=dict(analysis=a,synthesis=s,optimization_specification={"res_func":api.res_func})
        steps=300
    else:
        assert n==target
        source,api=SOURCE,paper
        _,spec=paper.get_SNO(paper.random.PRNGKey(40),paper.jnp.zeros((1,n,n)),n)
        args=dict(optimization_specification=spec)
        steps=2*n
    assert Path(api.FCG.__code__.co_filename).resolve()==source.resolve()
    name="author_JAX_CPU_"+label+(f"_N{target}" if label=="Transfer" else "")
    path=root/(name+".json")
    if path.exists():
        raise FileExistsError(path)
    desc=dict(method=label,train_grid=n,test_grid=target,count=20,batch=4,test_seed=12,
              max_steps=steps,m_max=20,device="cpu",dtype="float64",jax=jax.__version__,
              source_sha256=digest(source),weights_sha256=digest(model_path))
    observe=native and label=="Transfer"
    if observe:
        desc["output_check"]="Kahan"
    if code_default:
        desc.update(lr=cfg["lr"],diagnostic=not native)
    if native:
        desc.update(backend="jax",native_sha256=cfg["weights_sha256"])
    print(desc,flush=True)
    key=api.random.PRNGKey(12)
    A,b=batched_poisson(api,target,20,key) if target==256 else api.dataset(target,20,key)
    assert A.dtype==b.dtype==np.float64
    assert np.all(np.asarray(A.data)==np.asarray(A.data[0]))
    assert np.all(np.asarray(A.indices)==np.asarray(A.indices[0]))
    mat=coo_matrix((np.asarray(A.data[0]),tuple(np.asarray(A.indices[0]).T)),
                   shape=(target*target,target*target)).tocsr()
    verify_poisson(mat,target)
    traces,truths=[],[]
    stamp=json.dumps(desc,sort_keys=True)
    if batch_index is not None:
        assert observe and batch_index in range(5)
    for j in range(5) if batch_index is None else (batch_index,):
        saved=root/f"{name}_batch{j}.npz"
        if saved.exists():
            with np.load(saved,allow_pickle=False) as f:
                assert f["stamp"].item()==stamp
                rec,direct=f["rec"],f["direct"]
        else:
            rec,direct,seconds,extra=batch_curves(api,model,args,A,b,mat,j,steps,observe)
            if not np.isfinite(rec).all() or not np.isfinite(direct).all():
                raise FloatingPointError((target,j))
            tmp=saved.with_suffix(".npz.partial")
            with tmp.open("wb") as f:
                np.savez(f,stamp=stamp,rec=rec,direct=direct,elapsed_s=seconds,**extra)
            tmp.replace(saved)
        traces.append(rec)
        truths.append(direct)
        print(j+1,"/ 5 批，重算最大绝对偏差",np.max(abs(rec-direct)),flush=True)
    if batch_index is not None:
        return
    rec,direct=np.concatenate(traces),np.concatenate(truths)
    assert rec.shape==direct.shape==(20,steps+1)
    desc["results"]={}
    for tol in (1e-3,1e-6,1e-12):
        k=int(first(rec.mean(0),tol))
        h=int(first(direct.mean(0),tol))
        print(n,target,label,tol,k,h)
        desc["results"][str(tol)]=dict(curve=k,direct_curve=h,first=first(rec,tol).tolist(),
            direct=first(direct,tol).tolist(),last_direct=float(direct.mean(0)[-1]),
            direct_at_stop=float(direct[:,k].mean()) if k>=0 else None)
    np.savez(path.with_suffix(".npz"),rec=rec,direct=direct)
    path.write_text(json.dumps(desc,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--grid",type=int,required=True,choices=(32,64,128))
    p.add_argument("--target",type=int,choices=(32,64,128,256))
    p.add_argument("--label",choices=("SNO","L2","Transfer"),default="SNO")
    p.add_argument("--code-default",action="store_true",help="只运行作者跨网格脚本默认学习率的迁移组")
    p.add_argument("--native",action="store_true",help="核验 JAX 训练的 128² 同网格或三个跨网格模型")
    opt=p.parse_args()
    evaluate(opt.grid,opt.target or opt.grid,opt.label,opt.code_default,opt.native)
