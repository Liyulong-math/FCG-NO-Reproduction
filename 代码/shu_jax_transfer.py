"""表 4：沿用 64² 原生 JAX 训练过程，按同一配置补齐 32²、128² 两个训练网格。"""
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent / "data"
REPO = CODE / "fcg5ffafaf"
sys.path.insert(0, str(REPO))
import numpy as np
import jax
from pipelines import pipeline_poisson_diff_grids_SNO as api


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4*1024**2),b""):
            h.update(block)
    return h.hexdigest()


def parameters(model):
    layers = [*model.encoder.convolutions,*model.decoder.convolutions,*model.conv,
              *(layer for block in model.processor for layer in block.convolutions)]
    return [p for layer in layers for p in (layer.weight,layer.bias)]


def run(n):
    batch=32 if n==32 else 8
    per=10000//batch
    src=REPO/"pipelines"/"pipeline_poisson_diff_grids_SNO.py"
    assert Path(api.train_model.__code__.co_filename).resolve()==src
    assert sha(src)=="7ed321fe419b0ed18b0ec6c5f6ff05b055df63966e6fc78c626e0e0c5c97032e"
    assert jax.config.x64_enabled and jax.__version__=="0.4.35"
    print(jax.__version__,jax.devices(),flush=True)
    assert jax.default_backend()=="gpu" and len(jax.devices())==1
    assert "4090" in jax.devices()[0].device_kind
    base=json.loads((ROOT/f"CUDA_N{n}_Transfer_lr001"/"config.json").read_text())
    assert base["slurm"]==os.environ[f"FCG_INPUT_JOB_{n}"] and base["epochs"]==150
    assert [base[k] for k in ("grid","width","batch","samples","lr","weight_decay","precision","train_seed","test_seed","model_seed")]==[n,32,batch,100,.001,.01,"float64",2,12,40]
    z=np.load(ROOT/f"Krylov_N{n}_samples100.npy",mmap_mode="r",allow_pickle=False)
    assert z.shape==(10000,2,n*n) and z.dtype==np.float64
    assert hashlib.sha256(z).hexdigest()==base["pairs_sha256"]
    dst=ROOT/f"JAX_N{n}_Transfer_lr001"
    if dst.exists():
        raise FileExistsError(dst)
    key=api.random.PRNGKey
    with jax.default_device(jax.devices("cpu")[0]):
        # 固定模型和谱基。Linux 的原生 choice 以 int64 生成下标，另核对实际批次。
        cfg,spec=api.get_SNO(key(40),api.jnp.zeros((1,n,n)),n)
        assert (spec["N_epochs"],spec["learning_rate"],spec["batch_size"])==(150,.001,batch)
        # 三个迁移网络的宽度均为 32，初值应逐位相同；谱基依训练网格重建。
        with np.load(ROOT/"init64.npz",allow_pickle=False) as expected:
            for i,x in enumerate(parameters(cfg["model"])):
                np.testing.assert_array_equal(x,expected[f"p{i}"].reshape(x.shape))
        for a,s in zip(spec["analysis"],spec["synthesis"],strict=True):
            np.testing.assert_allclose(np.asarray(a)@np.asarray(s),np.eye(20),atol=1e-12)
        h=hashlib.sha256()
        prefixes=[]
        ids=api.jnp.linspace(0,9999,10000,dtype=api.jnp.int64)
        for i in range(150):
            idx=api.random.choice(key(i),ids,shape=(per,batch))
            h.update(np.asarray(idx).tobytes())
            prefixes.append(h.hexdigest())
        if n==32:
            assert h.hexdigest()=="187069d5776db394f7c0ca9476ae68dabfc229804a0c001725f7fec642fab413"
        A,_=api.dataset(n,100,key(2))
    gpu=jax.devices("gpu")[0]
    model=jax.device_put(cfg["model"],gpu)
    A=jax.device_put(A,gpu)
    # 原作者的 make_step 闭包持有原列表，原位替换才能让它使用同一份 GPU 谱基。
    for name in ("analysis","synthesis"):
        spec[name][:]=jax.device_put(spec[name],gpu)
        assert all(x.device==gpu for x in spec[name])
    x=jax.device_put(np.ascontiguousarray(z[:,0].reshape(-1,n,n)),gpu)
    e=jax.device_put(np.ascontiguousarray(z[:,1]),gpu)
    assert x.dtype==e.dtype==A.dtype==np.float64
    assert all(p.dtype==np.float64 for p in parameters(model))
    print("初值、谱基、训练样本与批次核对通过",flush=True)
    dst.mkdir()
    start=perf_counter()
    # 记录每轮统计，原函数仍执行全部更新。
    epoch=api.train_on_epoch
    # 读取作者训练循环实际交给 scan 的索引，保留原数组和更新函数。
    scan=api.scan
    observed=hashlib.sha256()
    def checked_scan(fn,carry,indices):
        assert indices.shape==(per,batch) and indices.dtype==np.int64
        observed.update(np.asarray(indices).tobytes())
        assert observed.hexdigest()==prefixes[measured.completed],measured.completed
        return scan(fn,carry,indices)
    def measured(*args,**kwargs):
        t=perf_counter()
        result=epoch(*args,**kwargs)
        loss=np.asarray(result[0])
        assert loss.shape==(per,) and loss.dtype==np.float64 and np.isfinite(loss).all()
        i=measured.completed
        line=f"{i+1},{loss.mean():.15g},{perf_counter()-t:.5f},{.001*.5**(i//50)}"
        measured.completed+=1
        print(line,file=log,flush=True)
        if i<3 or (i+1)%10==0:
            print(line,flush=True)
        return result
    measured.completed=0
    with (dst/"epochs.csv").open("x") as log:
        print("epoch,loss,seconds,lr",file=log,flush=True)
        api.train_on_epoch=measured
        api.scan=checked_scan
        try:
            trained,history=api.train_model(model,A,x,e,spec,100)
        finally:
            api.scan=scan
            api.train_on_epoch=epoch
    assert observed.hexdigest()==h.hexdigest()
    assert len(history)==measured.completed==150
    params={f"p{i}":np.asarray(v) for i,v in enumerate(parameters(trained))}
    assert len(params)==36 and all(v.dtype==np.float64 and np.isfinite(v).all() for v in params.values())
    np.savez(dst/"weights.npz",**params)
    np.save(dst/"history.npy",np.asarray(history))
    keep=("grid","width","batch","samples","epochs","lr","weight_decay","precision","label",
          "train_seed","model_seed","test_seed","pairs_sha256")
    record={k:base[k] for k in keep}
    record.update(batch_indices_sha256=h.hexdigest(),observed_indices_sha256=observed.hexdigest(),
                  sampler="JAX 0.4.35 Linux native choice",
                  device=gpu.device_kind,jax=jax.__version__,source_sha256=sha(src),
                  trainer=sha(Path(__file__)),slurm=os.environ["SLURM_JOB_ID"],
                  wall_s=perf_counter()-start,weights_sha256=sha(dst/"weights.npz"),
                  history_sha256=sha(dst/"history.npy"),initial_sha256=sha(ROOT/"init64.npz"))
    (dst/"config.json").write_text(json.dumps(record,indent=2))
    print("作者训练完成",record["wall_s"],record["weights_sha256"],flush=True)


if __name__=="__main__":
    n=int(sys.argv[1])
    assert n in (32,128)
    run(n)
