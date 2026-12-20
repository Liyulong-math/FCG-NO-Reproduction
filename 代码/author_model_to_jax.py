"""将双精度训练检查点逐参数放回作者的 Equinox SNO。已有模型只核对，不覆盖。"""
import argparse
import json
from run_author_cuda import OUTPUT, paper, np, torch, weights, jax_layers


def restore(n, label, code_default=False):
    root = OUTPUT / (f"CUDA_N{n}" + ("" if label=="SNO" else "_"+label))
    if code_default:
        assert n in (32,64,128) and label == "Transfer"
        root = OUTPUT/f"CUDA_N{n}_Transfer_lr001"
    cfg = json.loads((root/"config.json").read_text(encoding="utf8"))
    checkpoint=root/"checkpoint.pt"
    if "resume_epoch" in cfg:
        assert n==128 and label=="SNO"
        import hashlib
        checkpoint=OUTPUT/"test1217"/f"CUDA_N128_SNO_e{cfg['resume_epoch']}"/"checkpoint.pt"
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==cfg["checkpoint_sha256"]
    state = torch.load(checkpoint,map_location="cpu",weights_only=True)
    samples = 100 if label=="Transfer" else n
    width, batch = (32 if code_default else 80,8) if n==128 else (32,32)
    assert cfg["precision"]=="float64" and cfg["batch_indices_sha256"]==state["draws"]
    lr = 1e-3 if code_default else 5e-4
    assert cfg["lr"]==lr and bool(cfg.get("diagnostic"))==code_default
    assert state["config"]==[n,width,batch,150,100,lr] and state.get("label","SNO")==label
    assert state["history"].shape==(150,samples*100//batch)
    assert torch.isfinite(state["history"]).all()
    modules = (["lift", "back"] + [f"local.{i}" for i in range(4)] +
               [f"spec.{i}.{j}" for i in range(4) for j in range(3)])
    names = [f"{m}.{part}" for m in modules for part in ("weight","bias")]
    assert set(names)==set(state["net"])
    arrays = [state["net"][key].numpy() for key in names]
    assert all(a.dtype==np.float64 and np.isfinite(a).all() for a in arrays)
    api = paper
    if code_default:
        from pipelines import pipeline_poisson_diff_grids_SNO as api
    ref,_ = api.get_SNO(paper.random.PRNGKey(40),paper.jnp.zeros((1,n,n)),n)
    net = ref["model"]
    leaf = lambda m:weights(jax_layers(m))
    replacement = [paper.jnp.asarray(a.reshape(b.shape)) for a,b in zip(arrays,leaf(net),strict=True)]
    net = paper.eqx.tree_at(leaf, net, replace=replacement)
    name = f"SNO_FCG_{n}_1_100_20_model" if label=="SNO" else f"{label}_N{n}_model"
    out = root / name
    existing = out.exists()
    if existing:
        with out.open("rb") as f:
            restored = paper.cloudpickle.load(f)
    else:
        blob = paper.cloudpickle.dumps(net)
        restored = paper.cloudpickle.loads(blob)
    for a,b in zip(arrays,leaf(restored),strict=True):
        assert b.dtype==np.float64 and a.tobytes()==np.asarray(b).tobytes()
    if not existing:
        with out.open("xb") as f:
            f.write(blob)
    print(n,label,"已核对原文件" if existing else "已导出",len(arrays),"个张量",
          sum(a.size for a in arrays),"个双精度参数逐位一致")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--grid",type=int,nargs="+",required=True,choices=(32,64,128))
    p.add_argument("--label",choices=("SNO","L2","Transfer"),default="SNO")
    p.add_argument("--code-default",action="store_true",help="只读入作者跨网格脚本默认学习率的迁移组")
    args=p.parse_args()
    for grid in args.grid:
        restore(grid,args.label,args.code_default)
