"""双精度小网格复现：本地用作者 JAX 准备数据与基准，单卡独立训练。"""
import sys
import os
from pathlib import Path
if sys.argv[1] == "prepare":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import hashlib
import json
from time import perf_counter
import torch
import numpy as np
from shu_sno_probe import Probe, step, fingerprint, mat

torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare(n, label):
    from author_training_sets import krylov_pairs
    from run_author_cuda import (paper, jax, OUTPUT, SOURCE, weights, jax_layers,
        PaperSNO, flat, check_first, mat as real_mat)
    samples = n if label == "L2" else 100
    sub = OUTPUT / "test1217"
    path = sub / f"{label}{n}.pt"
    if path.exists():
        raise FileExistsError(path)
    key = paper.random.PRNGKey
    A, f = paper.dataset(n, samples, key(2))
    x, y = krylov_pairs(n, samples, A, f)
    model, spec = paper.get_SNO(key(40), paper.jnp.zeros((1,n,n)), n)
    assert (spec['batch_size'], spec['learning_rate'], spec['N_epochs']) == (32, .0005, 150)
    initial = PaperSNO(n, 32, nonlinear=True).double()
    with torch.no_grad():
        for p, v in zip(initial.parameters(), weights(jax_layers(model["model"])), strict=True):
            p.copy_(torch.tensor(np.asarray(v)).reshape_as(p))
    a = torch.tensor(np.asarray(spec["analysis"][0]))
    s = torch.tensor(np.asarray(spec["synthesis"][0]))
    initial.a, initial.s = a, s
    ids = paper.jnp.linspace(0, len(x)-1, len(x), dtype=paper.jnp.int64)
    draws = np.stack([np.asarray(paper.random.choice(key(epoch), ids,
                      shape=(len(x)//32,32))) for epoch in range(150)])
    fp = digest(draws)
    if label == "L2":
        base = json.loads((OUTPUT/f"CUDA_N{n}"/"config.json").read_text(encoding="utf8"))
        assert fp == base["batch_indices_sha256"]
    ix = draws[0,0]
    pair = torch.from_numpy(np.stack([x[ix], y[ix].reshape(32,n,n)],axis=1))
    cfg = dict(grid=n, label=label, samples=samples, epochs=150, width=32, batch=32,
               train_seed=2, model_seed=40, test_seed=12, precision="float64",
               batch_indices_sha256=fp, lr=.0005, weight_decay=.01, jax=jax.__version__,
               source_sha256=digest(SOURCE.read_bytes()), pairs_sha256=digest(np.load(OUTPUT / f"Krylov_N{n}_samples{samples}.npy", mmap_mode="r",allow_pickle=False)))
    pack = dict(cfg=cfg, a=a, s=s, draws=torch.from_numpy(draws),
                net={k:t.clone() for k,t in initial.state_dict().items()})
    opt = torch.optim.AdamW(initial.parameters(),lr=.0005,weight_decay=.01,foreach=True,fused=False)
    pred = initial(pair[:,0].contiguous()).detach().numpy()
    first = step(initial,opt,pair,label,"cpu",real_mat)
    grads = flat([p.grad.detach().numpy() for p in initial.parameters()])
    audit = check_first(model["model"],A,x,y,paper.jnp.asarray(ix),spec,grads,pred,
                        float(first),list(initial.parameters()),label)
    pack["reference"] = fingerprint(first,initial)
    cfg["first_batch"] = audit
    torch.save(pack,path)
    print("已核验", path, fp, cfg["pairs_sha256"], digest(path.read_bytes()),flush=True)


def train(n, label):
    root = Path(__file__).resolve().parents[1] / "data"
    start = perf_counter()
    pack = torch.load(root/f"{label}{n}.pt", map_location="cpu", weights_only=True)
    cfg = pack["cfg"]
    assert cfg["grid"]==n and cfg["label"]==label
    assert cfg["precision"]=="float64" and cfg["lr"]==5e-4
    samples = cfg["samples"]
    raw = np.load(root/f"Krylov_N{n}_samples{samples}.npy", mmap_mode="r", allow_pickle=False)
    assert raw.shape==(samples*100,2,n*n) and raw.dtype==np.float64
    assert digest(raw)==cfg["pairs_sha256"]
    assert digest(pack["draws"].numpy())==cfg["batch_indices_sha256"]
    assert torch.cuda.device_count()==1
    cfg.update(device=torch.cuda.get_device_name(0), torch=str(torch.__version__),
               cuda=torch.version.cuda, slurm=os.environ["SLURM_JOB_ID"],
               uuid=str(torch.cuda.get_device_properties(0).uuid),
               trainer=digest(Path(__file__).read_bytes()),
               layers=digest(Path(__file__).with_name("shu_sno_probe.py").read_bytes()))
    assert "4090" in cfg["device"]
    x = torch.tensor(raw[:,0].reshape(-1,n,n),device="cuda")
    y = torch.tensor(raw[:,1].reshape(-1,n,n),device="cuda")
    net = Probe(pack["a"],pack["s"]).double().cuda()
    net.load_state_dict(pack["net"],strict=True)
    opt = torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.01,foreach=True,fused=False)
    assert all(v.dtype==torch.float64 and v.is_cuda for v in net.state_dict().values())
    dest = root / f"CUDA_N{n}_{label}"
    dest.mkdir(exist_ok=False)
    hist = []
    log = dest/"epochs.csv"
    print(cfg,flush=True)
    with log.open("x",encoding="utf8") as f:
        print("epoch,loss,seconds,lr",file=f,flush=True)
        for i, batch in enumerate(pack["draws"]):
            lr = 5e-4*.5**(i//50)
            opt.param_groups[0]["lr"]=lr
            idx = batch.cuda()
            losses = torch.empty(len(batch),device="cuda",dtype=torch.float64)
            torch.cuda.synchronize()
            t = perf_counter()
            for j in range(len(batch)):
                loss = step(net,opt,(x[idx[j]],y[idx[j]]),label,"cuda")
                losses[j] = loss
                if i==0 and j==0:
                    ref = pack["reference"]
                    cur = fingerprint(loss,net)
                    gap = float((cur-ref).norm()/ref.norm())
                    cfg["cuda_first_rel"] = gap
                    print("首步对照",float(loss),gap,flush=True)
                    assert gap<1e-10 and float(abs(cur[0]/ref[0]-1))<1e-10
            values=losses.cpu()
            elapsed=perf_counter()-t
            assert torch.isfinite(values).all()
            hist.append(values)
            line=f"{i+1},{values.mean():.15g},{elapsed:.5f},{lr}"
            print(line,file=f,flush=True)
            if i<2 or (i+1)%10==0:
                print(line,flush=True)
            tmp=dest/"checkpoint.partial"
            torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),
                draws=digest(pack["draws"][:i+1].numpy()),samples=samples,label=label,
                history=torch.stack(hist),audit=cfg["first_batch"],config=[n,32,32,150,100,.0005]),tmp)
            tmp.replace(dest/"checkpoint.pt")
    cfg.update(peak_mib=torch.cuda.max_memory_allocated()/2**20,wall_s=perf_counter()-start,
               checkpoint_sha256=digest((dest/"checkpoint.pt").read_bytes()))
    (dest/"config.json").write_text(json.dumps(cfg,indent=2),encoding="utf8")
    print("完成",n,label,cfg["wall_s"],cfg["checkpoint_sha256"],flush=True)


if __name__=="__main__":
    mode, number, tag=sys.argv[1:]
    assert number in ("32","64") and tag in ("L2","Transfer")
    assert mode in ("prepare","train")
    (prepare if mode=="prepare" else train)(int(number),tag)
