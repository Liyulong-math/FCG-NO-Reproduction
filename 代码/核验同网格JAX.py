"""核对 128² 双精度配对训练、模型转换和作者 FCG 的逐步残差。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "数据" / "Poisson" / "原作者JAX"
OUT = ROOT / "test1217"
DRAW = "23ccdfd413516a9727bfe5ca137b9bc678a76f6fd08b7eff82c0ffdce26a1a5d"
FIRST = "55dd61610b2e1314d96ba23080bca3939d34ae2710018c5236d01491eedb6894"
N = 128


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4*1024**2),b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def model_file(label):
    base = ROOT / f"JAX_N128_{label}"
    return base / ("SNO_FCG_128_1_100_20_model" if label=="SNO" else "L2_N128_model")


def check(label):
    base = model_file(label).parent
    cfg = read(base/"config.json")
    first = read(base/"first.json")
    old = read(ROOT/"CUDA_N128"/"config.json")
    assert cfg["label"]==label and cfg["actual_sha256"]==cfg["batch_indices_sha256"]==DRAW
    assert cfg["trainer"]==sha(Path(__file__).with_name("shu_jax_fixed128.py"))
    assert cfg["steps"]==240000 and cfg["epochs"]==150
    assert "4090" in cfg["device"] and cfg["jax"]=="0.4.35"
    for key in ("grid","width","batch","lr","weight_decay","samples","precision","model_seed",
                "test_seed","train_seed","pairs_file_sha256","source_sha256"):
        assert cfg[key]==old[key]==first[key],key
    assert cfg["initial_sha256"]==first["initial_sha256"]=="78ae4b64d3fc60fa6e7d9ddb5f2e13215c6c48318b85f4d9c349e7d61db8f75b"
    assert first["actual_first_sha256"]==FIRST and first["label"]==label
    assert first["counters"]==[1600,1600]
    assert cfg["weights_sha256"]==sha(base/"weights.npz")
    assert cfg["history_sha256"]==sha(base/"history.npz")
    with np.load(base/"history.npz",allow_pickle=False) as raw:
        y=raw["loss"]
    assert y.shape==(150,1600) and y.dtype==np.float64 and np.isfinite(y).all()
    assert y[0,0]==first["loss"]
    np.testing.assert_allclose(y[0,0],first["reference"],rtol=1e-10)
    log=np.loadtxt(base/"epochs.csv",delimiter=",",skiprows=1)
    assert log.shape==(150,4) and np.isfinite(log).all() and (log[:,2]>0).all()
    np.testing.assert_array_equal(log[:,0],np.arange(1,151))
    np.testing.assert_allclose(log[:,1],y.mean(1),rtol=1e-13)
    np.testing.assert_array_equal(log[:,3],.0005*.5**(np.arange(150)//50))
    print(label,"轮数、累计更新、末轮损失、累计训练秒",len(y),y.size,y[-1].mean(),log[:,2].sum())
    return cfg


def restore(label):
    from run_author_cuda import paper,weights,jax_layers,SOURCE
    cfg=check(label)
    assert sha(SOURCE)==cfg["source_sha256"] and paper.config.x64_enabled
    target=model_file(label)
    with np.load(target.parent/"weights.npz",allow_pickle=False) as pack:
        assert len(pack.files)==36
        a=[pack[f"p{i}"] for i in range(36)]
    assert sum(x.size for x in a)==718321
    model=paper.get_SNO(paper.random.PRNGKey(40),paper.jnp.zeros((1,N,N)),N)[0]["model"]
    leaves=lambda m:weights(jax_layers(m))
    for q,p in zip(a,leaves(model),strict=True):
        assert p.shape==q.shape and q.dtype==np.float64 and np.isfinite(q).all()
    model=paper.eqx.tree_at(leaves,model,replace=[paper.jnp.asarray(q) for q in a])
    if not target.exists():
        with target.open("xb") as f:
            paper.cloudpickle.dump(model,f)
    with target.open("rb") as f:
        restored=paper.cloudpickle.load(f)
    for q,p in zip(a,leaves(restored),strict=True):
        assert q.tobytes()==np.asarray(p).tobytes()
    print("全部36个参数张量逐位一致",sha(target))

def audit():
    from author_compare import TABLE3,TOLS
    header=["损失","容差","原文步数","递推首达","重算首达","前一步残差","达标残差",
            "最低平均残差","达到容差的个例数","网络哈希"]
    rows=[]
    for i,label in enumerate(("SNO","L2")):
        cfg=check(label)
        folder=model_file(label).parent
        name=f"author_JAX_CPU_{label}"
        meta=read(folder/(name+".json"))
        assert meta["backend"]=="jax" and meta["source_sha256"]==cfg["source_sha256"]
        assert meta["native_sha256"]==cfg["weights_sha256"] and meta["method"]==label
        assert meta["weights_sha256"]==sha(model_file(label))
        assert [meta[k] for k in ("train_grid","test_grid","test_seed","count","batch","device",
                                   "max_steps","m_max","dtype")]==[N,N,12,20,4,"cpu",256,20,"float64"]
        with np.load(folder/(name+".npz")) as f:
            r,d=f["rec"],f["direct"]
        for j in range(5):
            with np.load(folder/f"{name}_batch{j}.npz") as batch:
                assert json.loads(batch["stamp"].item())=={k:v for k,v in meta.items() if k!="results"}
                for key,a in (("rec",r),("direct",d)):
                    assert a.shape==(20,257) and a.dtype==np.float64 and np.isfinite(a).all()
                    np.testing.assert_array_equal(a[4*j:4*j+4],batch[key])
        for z,t in enumerate(TOLS):
            def first(curve):
                hit=np.flatnonzero(curve<=t)
                return int(hit[0]) if hit.size else -1
            v=d.mean(0)
            k,h=first(r.mean(0)),first(v)
            assert k==meta["results"][str(t)]["curve"] and h==meta["results"][str(t)]["direct_curve"]
            if h>=0:
                assert h>0 and v[h]<=t<v[:h].min()
            steps=[s if s>=0 else "256步内未达标" for s in (k,h)]
            row=["Notay" if i==0 else "L2",t,TABLE3[N][i][z],*steps,v[h-1] if h>=0 else "",
                 v[h] if h>=0 else "",v.min(),int((d.min(1)<=t).sum()),meta["weights_sha256"]]
            print(row[:-1])
            rows.append(row)
    with (OUT/"表3_原生JAX配对复核.csv").open("w",encoding="utf-8-sig",newline="") as f:
        out=csv.writer(f)
        out.writerow(header)
        out.writerows(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("label",choices=("SNO","L2","audit"))
    label=p.parse_args().label
    if label=="audit":
        audit()
    else:
        restore(label)
