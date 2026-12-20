"""表3单因素复核，来源 shu_jax_fixed128.py；训练循环仍为作者原版 train_model。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import jax
import numpy as np

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent / "data"
REPO = CODE / "fcg5ffafaf"
sys.path.insert(0, str(REPO))
from pipelines import pipeline_poisson_fixed_grid_SNO as api

SOURCE = "711a1114ec1ae19b3c1900f83b81af53eb48efdd9efecf273a3a18166a20de9e"
PAIRS = "d11d609bf6882d2ab36b1bb512b1bd68b45ec84c5d8931f728406e8790268cc4"
INIT = "78ae4b64d3fc60fa6e7d9ddb5f2e13215c6c48318b85f4d9c349e7d61db8f75b"
DRAWS = "23ccdfd413516a9727bfe5ca137b9bc678a76f6fd08b7eff82c0ffdce26a1a5d"
N, BATCH, EPOCHS, UPDATES = 128, 8, 150, 1600
FIRST = [6846,2655,12561,2113,2857,3891,8203,11126]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(4*1024**2), b""):
            h.update(buf)
    return h.hexdigest()


def atomic(path, data):
    tmp = path.with_suffix(".partial")
    if path.suffix == ".json":
        tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")
    else:
        with tmp.open("wb") as f:
            np.savez(f,**data)
    tmp.replace(path)


def params(model):
    layers = [*model.encoder.convolutions,*model.decoder.convolutions,*model.conv,
              *(layer for block in model.processor for layer in block.convolutions)]
    return [p for layer in layers for p in (layer.weight,layer.bias)]


def output(model,x,a,s):
    return api.vmap(model,in_axes=(0,None,None))(x[:,None],a,s)[:,0].reshape(len(x),-1)


def relative_l2(model,A,x,error,analysis,synthesis):
    # 论文式(12)，不是代码注释中的未归一化均方损失。
    norm = api.jnp.linalg.norm
    diff = output(model,x,analysis,synthesis)-error
    return api.jnp.mean(norm(diff,axis=1)/norm(error,axis=1))


def squared_l2(model,A,x,error,analysis,synthesis):
    # 作者 pipeline_poisson_fixed_grid_SNO.py 第205至209行的目标。
    # 同固定网格训练入口以 vmap 处理一批，损失先逐例平方，再取算术平均。
    diff = output(model,x,analysis,synthesis)-error
    return api.jnp.mean(api.jnp.linalg.norm(diff,axis=1)**2)


def reference(label,model,z,spec):
    # 用相同初值与首批输入，逐项求五点差分二次型，不调用训练损失。
    vx = np.asarray(z[FIRST,0]).reshape(BATCH,N,N)
    y = np.asarray(z[FIRST,1]).reshape(BATCH,N,N)
    out = np.asarray(output(model,api.jnp.asarray(vx),spec["analysis"],spec["synthesis"]))
    diff = out.reshape(y.shape)-y
    def sq(v):
        if label in ("physical","squared"):
            return np.sum(v*v,axis=(1,2))
        return sum((np.diff(v,axis=j,prepend=0.,append=0.)**2).sum((1,2)) for j in (1,2))
    if label=="squared":
        return float(sq(diff).mean())
    return float(np.sqrt(sq(diff)/sq(y)).mean())


def prepare(label):
    src = REPO/"pipelines"/"pipeline_poisson_fixed_grid_SNO.py"
    assert Path(api.train_model.__code__.co_filename).resolve()==src and sha(src)==SOURCE
    assert jax.config.x64_enabled and jax.__version__=="0.4.35"
    assert jax.default_backend()=="gpu" and len(jax.devices())==1
    gpu = jax.devices()[0]
    assert "4090" in gpu.device_kind
    path = ROOT/"Krylov_N128_samples128.npy"
    if label=="physical":
        path = ROOT/"scale_diag"/"Krylov_phys128.npy"
        info=json.loads(path.with_suffix(".json").read_text())
        assert info["base"]==PAIRS and info["errors"][2]<1.e-8
        pair_hash=info["sha"]
    else:
        assert label=="squared"
        pair_hash=PAIRS
    assert sha(path)==pair_hash
    z = np.load(path,mmap_mode="r",allow_pickle=False)
    assert z.shape==(12800,2,N*N) and z.dtype==np.float64
    with jax.default_device(jax.devices("cpu")[0]):
        key = api.random.PRNGKey
        box,spec = api.get_SNO(key(40),api.jnp.zeros((1,N,N)),N)
        assert (spec["batch_size"],spec["learning_rate"],spec["N_epochs"])==(8,.0005,150)
        p = params(box["model"])
        assert len(p)==36 and all(x.dtype==np.float64 for x in p)
        assert sum(x.size for x in p)==718321
        assert hashlib.sha256(b"".join(np.asarray(x).tobytes() for x in p)).hexdigest()==INIT
        first = reference(label,box["model"],z,spec)
        ids = api.jnp.linspace(0,12799,12800,dtype=api.jnp.int64)
        draws = np.stack([np.asarray(api.random.choice(key(i),ids,(UPDATES,BATCH)))
                          for i in range(EPOCHS)])
        assert draws[0,0].tolist()==FIRST and hashlib.sha256(draws).hexdigest()==DRAWS
        A,_ = api.dataset(N,N,key(2))
    model = jax.device_put(box["model"],gpu)
    for k in ("analysis","synthesis"):
        spec[k][:] = jax.device_put(spec[k],gpu)
    A = jax.device_put(A,gpu)
    x = jax.device_put(np.ascontiguousarray(z[:,0].reshape(-1,N,N)),gpu)
    e = jax.device_put(np.ascontiguousarray(z[:,1]),gpu)
    assert x.dtype==e.dtype==A.dtype==np.float64
    objective=relative_l2 if label=="physical" else squared_l2
    api.compute_loss_and_grads=api.eqx.filter_value_and_grad(objective)
    print("输入已核对",label,gpu.device_kind,"首批独立损失",first,flush=True)
    return model,A,x,e,spec,draws,first,pair_hash

def run(label,resume):
    model,A,x,e,spec,draws,first,pair_hash=prepare(label)
    folder=ROOT/"scale_diag"/f"L2_80_{label}"
    folder.mkdir(exist_ok=resume)
    ck=folder/"state.npz"
    assert not (folder/"config.json").exists()
    tag=dict(grid=N,width=80,batch=BATCH,lr=.0005,weight_decay=.01,precision="float64",
             samples=128,epochs=EPOCHS,label=label,model_seed=40,train_seed=2,test_seed=12,
             device=jax.devices()[0].device_kind,jax=jax.__version__,source_sha256=SOURCE,
             pairs_file_sha256=pair_hash,initial_sha256=INIT,batch_indices_sha256=DRAWS,
             initial_scale="g" if label=="physical" else "g/N^2",
             objective="relative_l2" if label=="physical" else "squared_l2",
             trainer=sha(Path(__file__)),slurm=os.environ["SLURM_JOB_ID"])
    baseline=json.loads((ROOT/"JAX_N128_L2/config.json").read_text())
    for k in ("grid","width","batch","lr","weight_decay","precision","samples","epochs","model_seed",
              "train_seed","test_seed","jax","source_sha256","initial_sha256","batch_indices_sha256"):
        assert tag[k]==baseline[k], k
    assert (tag["pairs_file_sha256"]==baseline["pairs_file_sha256"])==(label=="squared")
    print("已核对原配置",tag,flush=True)
    prev=0
    log=[]
    hist=[]
    if resume:
        with np.load(ck,allow_pickle=False) as saved:
            cfg=json.loads(saved["config"].item())
            assert all(cfg[k]==v for k,v in tag.items() if k!="slurm")
            log=saved["log"].tolist()
            hist=list(saved["history"])
            prev=len(hist)
            assert 0<prev<=EPOCHS and len(log)==prev
            assert saved["prefix"].item()==hashlib.sha256(draws[:prev]).hexdigest()
            model=api.eqx.tree_at(params,model,replace=[api.jnp.asarray(saved[f"p{i}"]) for i in range(36)])
            memory=[api.jnp.asarray(saved[f"o{i}"]) for i in range(int(saved["count"]))]
        print("从已验证完整轮续训",prev,flush=True)
    original,scan=api.train_on_epoch,api.scan
    observed=hashlib.sha256()
    def inspect(fn,carry,indices):
        actual=np.asarray(indices)
        assert actual.dtype==np.int64
        np.testing.assert_array_equal(actual,draws[measured.i])
        observed.update(actual.tobytes())
        return scan(fn,carry,indices)

    def measured(key,batch,matrix,net,inputs,errors,opt,step,repeats):
        i=measured.i
        assert batch==BATCH and repeats==100
        np.testing.assert_array_equal(np.asarray(key),np.array([0,i],dtype=np.uint32))
        if i<prev:
            # 已完成部分仅回填历史；首次恢复 AdamW 的双矩和更新计数。
            if i==0:
                tree=jax.tree_util.tree_structure(opt)
                opt=jax.tree_util.tree_unflatten(tree,memory)
            observed.update(draws[i].tobytes())
            measured.i+=1
            return api.jnp.asarray(hist[i]),net,opt
        t=time.perf_counter()
        loss,net,opt=original(key,batch,matrix,net,inputs,errors,opt,step,repeats)
        v=np.asarray(loss)
        seconds=time.perf_counter()-t
        assert v.shape==(UPDATES,) and v.dtype==np.float64 and np.isfinite(v).all()
        if i==0:
            np.testing.assert_allclose(v[0],first,rtol=1e-10,atol=1e-14)
        p={f"p{j}":np.asarray(a) for j,a in enumerate(params(net))}
        states=[np.asarray(a) for a in jax.tree_util.tree_leaves(opt)]
        counters=[int(a) for a in states if a.ndim==0 and a.dtype.kind in "iu"]
        assert counters and all(c==(i+1)*UPDATES for c in counters)
        moments=[a for a in states if a.dtype.kind=="f"]
        assert len(moments)==72 and len(p)==36
        assert all(a.dtype==np.float64 and np.isfinite(a).all() for a in [*p.values(),*moments])
        hist.append(v)
        row=[i+1,float(v.mean()),seconds,.0005*.5**(i//50)]
        log.append(row)
        atomic(ck,dict(**p,**{f"o{j}":a for j,a in enumerate(states)},count=len(states),
                       config=json.dumps(tag),history=np.asarray(hist),log=np.asarray(log),
                       prefix=observed.hexdigest()))
        print(f"{i+1},{row[1]:.15g},{seconds:.5f},{row[3]}",file=fp,flush=True)
        if i==0:
            info=dict(**tag,loss=float(v[0]),reference=first,counters=counters,
                      actual_first_sha256=observed.hexdigest(),seconds=seconds)
            atomic(folder/"first.json",info)
            print("首轮通过",info,flush=True)
        measured.i+=1
        return loss,net,opt

    measured.i=0
    with (folder/"epochs.csv").open("w" if resume else "x") as fp:
        print("epoch,loss,seconds,lr",file=fp,flush=True)
        for k,y,t,lr in log:
            print(f"{int(k)},{y:.15g},{t:.5f},{lr}",file=fp,flush=True)
        api.scan,api.train_on_epoch=inspect,measured
        try:
            trained,history=api.train_model(model,A,x,e,spec,100)
        finally:
            api.scan,api.train_on_epoch=scan,original
    assert observed.hexdigest()==DRAWS and measured.i==len(history)==EPOCHS
    np.testing.assert_array_equal(np.asarray(history),np.asarray(hist))
    result={f"p{i}":np.asarray(v) for i,v in enumerate(params(trained))}
    atomic(folder/"weights.npz",result)
    atomic(folder/"history.npz",dict(loss=np.asarray(hist)))
    tag.update(actual_sha256=observed.hexdigest(),weights_sha256=sha(folder/"weights.npz"),
               history_sha256=sha(folder/"history.npz"),steps=EPOCHS*UPDATES)
    atomic(folder/"config.json",tag)
    print("已完成",tag,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("label",choices=("physical","squared"))
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    run(args.label,args.resume)
