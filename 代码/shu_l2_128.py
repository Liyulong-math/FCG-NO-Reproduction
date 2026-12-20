"""表 3：128² 相对二范数训练。复用 Notay 组的样本、初值和抽样顺序。"""
import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
if sys.argv[1] == "prepare":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
import shu_sno_probe as layers

N, WIDTH, BATCH, EPOCHS, REPEATS, LR = 128, 80, 8, 150, 100, 5e-4
PARAMS = [N, WIDTH, BATCH, EPOCHS, REPEATS, LR]
PAIRS = "Krylov_N128_samples128.npy"
STEPS = N*REPEATS//BATCH
layers.WIDTH = WIDTH
torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8*1024**2), b""):
            h.update(block)
    return h.hexdigest()


def optimizer(net):
    return torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=.01, foreach=True, fused=False)


def prepare():
    from run_author_cuda import (OUTPUT, SOURCE, paper, jax, jax_layers, weights,
                                 check_first, flat)
    dest = OUTPUT/"test1217"/"L2128.pt"
    if dest.exists():
        raise FileExistsError(dest)
    z = np.load(OUTPUT/PAIRS, mmap_mode="r", allow_pickle=False)
    assert z.shape == (N*REPEATS, 2, N*N) and z.dtype == np.float64
    x, y = z[:, 0].reshape(-1,N,N), z[:, 1]
    key = paper.random.PRNGKey
    model, spec = paper.get_SNO(key(40), paper.jnp.zeros((1,N,N)), N)
    assert (spec["batch_size"],spec["N_epochs"],spec["learning_rate"]) == (BATCH,EPOCHS,LR)
    ids = paper.jnp.linspace(0,len(x)-1,len(x),dtype=paper.jnp.int64)
    draws = np.stack([np.asarray(paper.random.choice(key(i),ids,shape=(STEPS,BATCH)))
                      for i in range(EPOCHS)])
    ref = torch.load(OUTPUT/"CUDA_N128"/"checkpoint.pt", map_location="cpu", weights_only=True)
    assert ref["config"] == PARAMS and ref.get("label","SNO") == "SNO"
    prior = len(ref["history"])
    assert 0 < prior <= EPOCHS and ref["history"].shape[1] == STEPS
    assert hashlib.sha256(draws[:prior]).hexdigest() == ref["draws"]
    print("与 Notay 组抽样顺序相同，已核对轮数",prior,flush=True)
    a,s = (torch.tensor(np.asarray(spec[k][0])) for k in ("analysis","synthesis"))
    net = layers.Probe(a,s)
    with torch.no_grad():
        for p,w in zip(net.parameters(),weights(jax_layers(model["model"])),strict=True):
            p.copy_(torch.tensor(np.asarray(w)).reshape_as(p))
    pack = dict(a=a,s=s,draws=torch.from_numpy(draws),
                net={k:v.clone() for k,v in net.state_dict().items()})
    ix = draws[0,0]
    pair = torch.from_numpy(z[ix].reshape(BATCH,2,N,N))
    pred = net(pair[:,0].contiguous()).detach().numpy()
    loss = layers.step(net,optimizer(net),pair,"L2","cpu")
    grad = flat([p.grad.detach().numpy() for p in net.parameters()])
    audit = check_first(model["model"],None,x,y,paper.jnp.asarray(ix),spec,grad,
                        pred,float(loss),list(net.parameters()),"L2")
    pack["reference"] = layers.fingerprint(loss,net)
    pack["cfg"] = dict(grid=N,label="L2",samples=N,epochs=EPOCHS,width=WIDTH,batch=BATCH,
                       train_seed=2,model_seed=40,test_seed=12,precision="float64",
                       batch_indices_sha256=hashlib.sha256(draws).hexdigest(),lr=LR,
                       weight_decay=.01,jax=jax.__version__,source_sha256=file_hash(SOURCE),
                       pairs_file_sha256=file_hash(OUTPUT/PAIRS),first_batch=audit,
                       matched_notay_epochs=prior,layers=file_hash(Path(layers.__file__)))
    with dest.open("xb") as f:
        torch.save(pack,f)
    print("输入已就绪",file_hash(dest),pack["cfg"]["pairs_file_sha256"],flush=True)


def train():
    root = Path(__file__).resolve().parents[1]/"data"
    dst = root/"CUDA_N128_L2"
    ck = dst/"checkpoint.pt"
    if (dst/"config.json").exists():
        raise FileExistsError("128² 相对二范数组已完成")
    start = perf_counter()
    pack = torch.load(root/"L2128.pt",map_location="cpu",weights_only=True)
    cfg = pack["cfg"]
    assert [cfg[k] for k in ("grid","width","batch","epochs","lr")] == [N,WIDTH,BATCH,EPOCHS,LR]
    assert (cfg["samples"],cfg["label"],cfg["precision"]) == (N,"L2","float64")
    assert (cfg["train_seed"],cfg["model_seed"],cfg["test_seed"]) == (2,40,12)
    assert max(cfg["first_batch"].values()) < 1e-10 and cfg["weight_decay"] == .01
    assert cfg["layers"] == file_hash(Path(layers.__file__))
    assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name()
    cfg.update(device=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
               slurm=os.environ["SLURM_JOB_ID"],uuid=str(torch.cuda.get_device_properties(0).uuid),
               trainer=file_hash(Path(__file__)),input_sha256=file_hash(root/"L2128.pt"))
    print(cfg,flush=True)
    assert cfg["pairs_file_sha256"] == file_hash(root/PAIRS)
    z = np.load(root/PAIRS,mmap_mode="r",allow_pickle=False)
    assert z.shape==(N*REPEATS,2,N*N) and z.dtype==np.float64
    draws = pack["draws"]
    assert draws.shape==(EPOCHS,STEPS,BATCH) and draws.dtype == torch.int64
    assert cfg["batch_indices_sha256"] == hashlib.sha256(draws.numpy()).hexdigest()
    net = layers.Probe(pack["a"],pack["s"]).double().cuda()
    net.load_state_dict(pack["net"],strict=True)
    assert all(v.is_cuda and v.dtype==torch.float64 for v in net.state_dict().values())
    opt = optimizer(net)
    hist = []
    if ck.exists():
        old = torch.load(ck,map_location="cpu",weights_only=True)
        hist = list(old["history"].unbind())
        assert old["config"]==PARAMS and old["label"]=="L2"
        assert old["input_sha256"]==cfg["input_sha256"]
        assert old["draws"]==hashlib.sha256(draws[:len(hist)].numpy()).hexdigest()
        net.load_state_dict(old["net"],strict=True)
        opt.load_state_dict(old["opt"])
        assert {int(v["step"]) for v in opt.state.values()}=={len(hist)*STEPS}
        cfg["cuda_first_rel"]=old["cuda_first_rel"]
        print("接续轮数",len(hist),flush=True)
    else:
        dst.mkdir(exist_ok=False)
    x,y = (torch.tensor(z[:,i].reshape(-1,N,N),device="cuda") for i in range(2))
    assert x.dtype==y.dtype==torch.float64
    log = dst/"epochs.csv"
    if hist:
        assert len(log.read_text().splitlines())==len(hist)+1
    with log.open("a" if hist else "x",encoding="utf8") as f:
        if not hist:
            print("epoch,loss,seconds,lr",file=f,flush=True)
        for epoch in range(len(hist),EPOCHS):
            opt.param_groups[0]["lr"]=lr=LR*.5**(epoch//50)
            idx = draws[epoch].cuda()
            losses = torch.empty(STEPS,device="cuda",dtype=torch.float64)
            torch.cuda.synchronize()
            t = perf_counter()
            for j in range(STEPS):
                loss = layers.step(net,opt,(x[idx[j]],y[idx[j]]),"L2","cuda")
                losses[j] = loss
                if epoch==0 and j==0:
                    ref=pack["reference"]
                    check=layers.fingerprint(loss,net)
                    cfg["cuda_first_rel"]=float((check-ref).norm()/ref.norm())
                    print("首批损失及更新相对差",float(loss),cfg["cuda_first_rel"],flush=True)
                    assert cfg["cuda_first_rel"]<1e-10 and float(abs(check[0]/ref[0]-1))<1e-10
                    assert all(v["exp_avg"].dtype==v["exp_avg_sq"].dtype==torch.float64
                               for v in opt.state.values())
                if epoch==0 and j+1 in (10,100,400,800,1200):
                    torch.cuda.synchronize()
                    print("首轮进度",j+1,STEPS,perf_counter()-t,flush=True)
            values = losses.cpu()
            elapsed = perf_counter()-t
            assert torch.isfinite(values).all()
            hist.append(values)
            line=f"{epoch+1},{values.mean():.15g},{elapsed:.5f},{lr}"
            tmp=ck.with_suffix(".partial")
            torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),config=PARAMS,label="L2",samples=N,
                            input_sha256=cfg["input_sha256"],cuda_first_rel=cfg["cuda_first_rel"],
                            draws=hashlib.sha256(draws[:epoch+1].numpy()).hexdigest(),
                            history=torch.stack(hist),audit=cfg["first_batch"]),tmp)
            tmp.replace(ck)
            print(line,file=f,flush=True)
            print(line,flush=True)
    cfg.update(peak_mib=torch.cuda.max_memory_allocated()/2**20,wall_s=perf_counter()-start,
               checkpoint_sha256=file_hash(ck))
    with (dst/"config.json").open("x",encoding="utf8") as f:
        json.dump(cfg,f,indent=2)
    print("完成",N,"L2",cfg["wall_s"],cfg["checkpoint_sha256"],flush=True)


if __name__=="__main__":
    {"prepare":prepare,"train":train}[sys.argv[1]]()
