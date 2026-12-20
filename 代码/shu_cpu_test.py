"""作者 JAX 双精度 FCG，按表项分别复查残差或计时。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from run_author_jax_cpu import ON_CLUSTER, OUTPUT, SOURCE, jax, paper
from author_jax_curves import evaluate
from author_jax_timing import id_trace, test
from author_alternating import test as alternate

OLD={32:"b574f05c178c7ed27f3c0a3919da5d206f569a30db0211d55fb7358473df0336",
     64:"95e52228163419aa68514cda54301aecebb1a01dcceca89dd9f3fc991c19c38b"}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare(n,label):
    transfer=label=="Transfer"
    if transfer:
        from pipelines import pipeline_poisson_diff_grids_SNO as api
        src=SOURCE.with_name("pipeline_poisson_diff_grids_SNO.py")
        path=OUTPUT/f"JAX_N{n}_Transfer_lr001"
    else:
        api,src=paper,SOURCE
        path=OUTPUT/(f"JAX_N128_{label}" if n==128 else f"CUDA_N{n}")
    netfile=path/(f"SNO_FCG_{n}_1_100_20_model" if label=="SNO" else f"{label}_N{n}_model")
    cfg=json.loads((path/"config.json").read_text())
    assert cfg["source_sha256"]==sha(src)
    assert cfg["precision"]=="float64" and cfg["grid"]==n and cfg["epochs"]==150
    assert [cfg[k] for k in ("model_seed","train_seed","test_seed")]==[40,2,12]
    assert cfg["lr"]==(.001 if transfer else .0005) and cfg["weight_decay"]==.01
    assert cfg["batch"]==(8 if n==128 else 32)
    assert cfg["width"]==(80 if n==128 and not transfer else 32)
    if not transfer and n<128:
        assert label=="SNO" and sha(netfile)==OLD[n]
    else:
        assert cfg["label"]==label and cfg["samples"]==(100 if transfer else n)
        assert cfg["weights_sha256"]==sha(path/"weights.npz")
        assert cfg["batch_indices_sha256"]==cfg["observed_indices_sha256" if transfer else "actual_sha256"]
        hp=path/("history.npy" if transfer else "history.npz")
        assert cfg["history_sha256"]==sha(hp)
        if transfer:
            loss=np.load(hp,allow_pickle=False)
        else:
            with np.load(hp,allow_pickle=False) as recorded:
                loss=recorded["loss"]
        assert loss.dtype==np.float64 and np.isfinite(loss).all()
        assert loss.shape==(150,cfg["samples"]*100//cfg["batch"])
        trace=np.loadtxt(path/"epochs.csv",delimiter=",",skiprows=1)
        np.testing.assert_array_equal(trace[:,0],np.arange(1,151))
        np.testing.assert_allclose(trace[:,1],loss.mean(1),rtol=1e-13)
        np.testing.assert_array_equal(trace[:,3],cfg["lr"]*.5**(np.arange(150)//50))
        def leaves(m):
            layers=[*m.encoder.convolutions,*m.decoder.convolutions,*m.conv,
                    *(lay for block in m.processor for lay in block.convolutions)]
            return [p for layer in layers for p in (layer.weight,layer.bias)]
        box,_=api.get_SNO(api.random.PRNGKey(40),api.jnp.zeros((1,n,n)),n)
        with np.load(path/"weights.npz",allow_pickle=False) as pack:
            v=[pack[f"p{i}"] for i in range(36)]
        for x,y in zip(leaves(box["model"]),v,strict=True):
            assert x.shape==y.shape and x.dtype==y.dtype==np.float64 and np.isfinite(y).all()
        model=api.eqx.tree_at(leaves,box["model"],replace=[api.jnp.asarray(y) for y in v])
        if not netfile.exists():
            with netfile.open("xb") as fp:
                api.cloudpickle.dump(model,fp)
        restored=api.cloudpickle.loads(netfile.read_bytes())
        for x,y in zip(leaves(restored),v,strict=True):
            assert np.asarray(x).tobytes()==y.tobytes()
    print("已核对",label,n,sha(netfile),flush=True)
    return path


def run(n,label,phase):
    assert ON_CLUSTER and jax.default_backend()=="cpu" and paper.config.x64_enabled
    assert jax.__version__=="0.4.35"
    cpu=next(s for s in Path("/proc/cpuinfo").read_text().splitlines() if s.startswith("model name"))
    print(os.environ["SLURM_JOB_ID"],cpu,os.sched_getaffinity(0),phase,n,label,flush=True)
    path=prepare(n,label)
    if phase in ("curves","full"):
        targets={32:[64,128],64:[128,256],128:[256]}[n] if label=="Transfer" else [n]
        for dst in targets:
            name="author_JAX_CPU_"+label+(f"_N{dst}" if label=="Transfer" else "")
            if not (path/(name+".json")).exists():
                evaluate(n,dst,label,label=="Transfer",label=="Transfer" or n==128)
        if label=="SNO":
            if not (path/"author_JAX_CPU_Id.npz").exists():
                id_trace(n)
            if n==128 and not (path/"author_JAX_CPU_Id_cap640.npz").exists():
                id_trace(n,640)
    if phase in ("timing","full","alt"):
        assert label=="SNO" and len(os.sched_getaffinity(0))==8
        if phase!="alt":
            for tol in (1.e-6,1.e-3,1.e-12):
                cap=640 if n==128 and tol==1.e-12 else None
                suffix="_cap640" if cap else ""
                dest=path/f"author_JAX_CPU_gpu_training_{tol:g}_with_notay{suffix}.json"
                if not dest.exists():
                    test(n,tol,3,"gpu_training",True,cap,n==128)
        if not (path/"alt_JAX_CPU_q2.json").exists():
            alternate(n,2,3,n==128)
    print("结束",n,label,phase,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("grid",type=int,choices=[32,64,128])
    p.add_argument("label",choices=["SNO","L2","Transfer"])
    p.add_argument("phase",choices=["curves","full","timing","alt"])
    a=p.parse_args()
    run(a.grid,a.label,a.phase)
