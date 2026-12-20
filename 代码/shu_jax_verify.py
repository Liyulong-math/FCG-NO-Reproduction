"""在本机对照 JAX 原生训练与 CUDA 训练的 64² 初值、抽样次序和网络参数。"""
import hashlib
import json
import sys
from pathlib import Path

from run_author_cuda import OUTPUT, torch, np, weights, jax_layers
from pipelines import pipeline_poisson_diff_grids_SNO as api

PACK=OUTPUT/"test1217"/"Transfer64.pt"
INIT=PACK.with_name("init64.npz")
TRAIN=OUTPUT/"JAX_N64_Transfer_lr001"
BASE=OUTPUT/"CUDA_N64_Transfer_lr001"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def export_initial():
    assert sha(PACK)==read(BASE/"config.json")["pack_hash"]
    pack=torch.load(PACK,map_location="cpu",weights_only=True)
    net,spec=api.get_SNO(api.random.PRNGKey(40),api.jnp.zeros((1,64,64)),64)
    tensors=weights(jax_layers(net["model"]))
    assert len(tensors)==len(pack["net"])==36
    init={}
    for i,(x,y) in enumerate(zip(tensors,pack["net"].values(),strict=True)):
        init[f"p{i}"]=y.numpy().reshape(x.shape)
        np.testing.assert_array_equal(x,init[f"p{i}"])
    for field,k in (("analysis","a"),("synthesis","s")):
        init[field]=pack[k].numpy()
        np.testing.assert_array_equal(init[field],spec[field][0])
    if INIT.exists():
        with np.load(INIT,allow_pickle=False) as z:
            for name in init:
                np.testing.assert_array_equal(init[name],z[name])
    else:
        with INIT.open("xb") as f:
            np.savez(f,**init)
    print("初值与谱基逐项相同",sha(INIT))


def restore():
    ref=read(BASE/"config.json")
    cfg=read(TRAIN/"config.json")
    for k in ("grid","width","batch","samples","epochs","lr","weight_decay","precision",
              "label","train_seed","model_seed","test_seed",
              "pairs_sha256","source_sha256","jax"):
        assert cfg[k]==ref[k],k
    # 从两种平台整数位宽独立还原抽样序列，核对 150 轮。
    for dtype,expected in [(api.jnp.int32,ref["batch_indices_sha256"]),
                           (api.jnp.int64,cfg["batch_indices_sha256"])]:
        h=hashlib.sha256()
        for i in range(150):
            idx=api.random.randint(api.random.PRNGKey(i),(312,32),0,10000,dtype=dtype)
            h.update(np.asarray(idx,dtype=np.int64).tobytes())
        assert h.hexdigest()==expected
    assert cfg["observed_indices_sha256"]==cfg["batch_indices_sha256"]
    assert cfg["initial_sha256"]==sha(INIT)
    assert cfg["trainer"]==sha(Path(__file__).with_name("shu_jax_transfer64.py"))
    assert cfg["weights_sha256"]==sha(TRAIN/"weights.npz")
    assert cfg["history_sha256"]==sha(TRAIN/"history.npy")
    history=np.load(TRAIN/"history.npy",allow_pickle=False)
    assert history.shape==(150,312) and history.dtype==np.float64 and np.isfinite(history).all()
    logs=np.loadtxt(TRAIN/"epochs.csv",delimiter=",",skiprows=1)
    np.testing.assert_allclose(logs[:,1],history.mean(1),rtol=1e-13)
    np.testing.assert_array_equal(logs[:,3],.001*.5**(np.arange(150)//50))
    box,_=api.get_SNO(api.random.PRNGKey(40),api.jnp.zeros((1,64,64)),64)
    leaf=lambda model:weights(jax_layers(model))
    with np.load(TRAIN/"weights.npz",allow_pickle=False) as z:
        arrays=[api.jnp.asarray(z[f"p{i}"]) for i in range(36)]
        for a,x in zip(arrays,leaf(box["model"]),strict=True):
            assert a.shape==x.shape and a.dtype==np.float64 and np.isfinite(a).all()
    net=api.eqx.tree_at(leaf,box["model"],replace=arrays)
    out=TRAIN/"Transfer_N64_model"
    if not out.exists():
        with out.open("xb") as f:
            api.cloudpickle.dump(net,f)
    with out.open("rb") as f:
        model=api.cloudpickle.load(f)
    for a,x in zip(arrays,leaf(model),strict=True):
        assert np.asarray(a).tobytes()==np.asarray(x).tobytes()
    print("150轮、36个张量已核验",sha(out))


if __name__=="__main__":
    {"initial":export_initial,"restore":restore}[sys.argv[1]]()
