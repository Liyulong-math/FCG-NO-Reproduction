"""表 4：用作者跨网格程序的参数训练 128² 谱神经算子。"""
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

N, WIDTH, BATCH, EPOCHS, REPEATS, LR = 128, 32, 8, 150, 100, .001
PARAMS = [N, WIDTH, BATCH, EPOCHS, REPEATS, LR]
SAMPLES = 100
SOURCE_HASH = "7ed321fe419b0ed18b0ec6c5f6ff05b055df63966e6fc78c626e0e0c5c97032e"
PAIRS = "Krylov_N128_samples100.npy"
STEPS = SAMPLES*REPEATS//BATCH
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
    from run_author_cuda import OUTPUT, jax, jax_layers, weights, check_first, flat
    from pipelines import pipeline_poisson_diff_grids_SNO as paper
    from author_training_sets import krylov_pairs
    assert file_hash(Path(paper.__file__))==SOURCE_HASH and paper.config.x64_enabled
    dest = OUTPUT/"test1217"/"Transfer128.pt"
    if dest.exists():
        raise FileExistsError(dest)
    key = paper.random.PRNGKey
    A,b = paper.dataset(N,SAMPLES,key(2))
    x,y = krylov_pairs(N,SAMPLES,A,b)
    del b
    paper.clear_caches()
    z = np.load(OUTPUT/PAIRS, mmap_mode="r", allow_pickle=False)
    assert z.shape == (SAMPLES*REPEATS,2,N*N) and z.dtype == np.float64
    model, spec = paper.get_SNO(key(40), paper.jnp.zeros((1,N,N)), N)
    assert (spec["batch_size"],spec["N_epochs"],spec["learning_rate"]) == (BATCH,EPOCHS,LR)
    ids = paper.jnp.linspace(0,len(x)-1,len(x),dtype=paper.jnp.int64)
    draws = np.stack([np.asarray(paper.random.choice(key(i),ids,shape=(STEPS,BATCH)))
                      for i in range(EPOCHS)])
    a,s = (torch.tensor(np.asarray(spec[k][0])) for k in ("analysis","synthesis"))
    for key_name,arr in (("analysis",a),("synthesis",s)):
        np.testing.assert_array_equal(arr.numpy(),np.asarray(spec[key_name][1]))
    net = layers.Probe(a,s)
    with torch.no_grad():
        for p,w in zip(net.parameters(),weights(jax_layers(model["model"])),strict=True):
            p.copy_(torch.tensor(np.asarray(w)).reshape_as(p))
    pack = dict(a=a,s=s,draws=torch.from_numpy(draws),
                net={k:v.clone() for k,v in net.state_dict().items()})
    ix = draws[0,0]
    pair = torch.from_numpy(z[ix].reshape(BATCH,2,N,N))
    pred = net(pair[:,0].contiguous()).detach().numpy()
    loss = layers.step(net,optimizer(net),pair,"Transfer","cpu")
    grad = flat([p.grad.detach().numpy() for p in net.parameters()])
    audit = check_first(model["model"],A,x,y,paper.jnp.asarray(ix),spec,grad,
                        pred,float(loss),list(net.parameters()),"Transfer")
    pack["reference"] = layers.fingerprint(loss,net)
    pack["cfg"] = dict(grid=N,label="Transfer",samples=SAMPLES,epochs=EPOCHS,width=WIDTH,batch=BATCH,
                       train_seed=2,model_seed=40,test_seed=12,precision="float64",
                       batch_indices_sha256=hashlib.sha256(draws).hexdigest(),lr=LR,
                       weight_decay=.01,jax=jax.__version__,source_sha256=SOURCE_HASH,
                       pairs_file_sha256=file_hash(OUTPUT/PAIRS),first_batch=audit,
                       diagnostic=True,pairs_sha256=hashlib.sha256(z).hexdigest(),layers=file_hash(Path(layers.__file__)))
    with dest.open("xb") as f:
        torch.save(pack,f)
    print("输入已就绪",file_hash(dest),pack["cfg"]["pairs_file_sha256"],flush=True)


def train():
    root = Path(__file__).resolve().parents[1]/"data"
    dst = root/"CUDA_N128_Transfer_lr001"
    ck = dst/"checkpoint.pt"
    if (dst/"config.json").exists():
        raise FileExistsError("128² 跨网格训练已完成")
    start = perf_counter()
    pack = torch.load(root/"Transfer128.pt",map_location="cpu",weights_only=True)
    cfg = pack["cfg"]
    assert [cfg[k] for k in ("grid","width","batch","epochs","lr")] == [N,WIDTH,BATCH,EPOCHS,LR]
    assert (cfg["samples"],cfg["label"],cfg["precision"]) == (SAMPLES,"Transfer","float64")
    assert cfg["source_sha256"]==SOURCE_HASH and cfg["diagnostic"]
    assert (cfg["train_seed"],cfg["model_seed"],cfg["test_seed"]) == (2,40,12)
    assert max(cfg["first_batch"].values()) < 1e-10 and cfg["weight_decay"] == .01
    assert cfg["layers"] == file_hash(Path(layers.__file__))
    assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name()
    cfg.update(device=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
               slurm=os.environ["SLURM_JOB_ID"],uuid=str(torch.cuda.get_device_properties(0).uuid),
               trainer=file_hash(Path(__file__)),pack_hash=file_hash(root/"Transfer128.pt"))
    print(cfg,flush=True)
    assert cfg["pairs_file_sha256"] == file_hash(root/PAIRS)
    z = np.load(root/PAIRS,mmap_mode="r",allow_pickle=False)
    assert z.shape==(SAMPLES*REPEATS,2,N*N) and z.dtype==np.float64
    assert hashlib.sha256(z).hexdigest()==cfg["pairs_sha256"]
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
        assert old["config"]==PARAMS and old["label"]=="Transfer"
        assert old["pack_hash"]==cfg["pack_hash"]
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
                loss = layers.step(net,opt,(x[idx[j]],y[idx[j]]),"Transfer","cuda")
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
            torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),config=PARAMS,label="Transfer",samples=SAMPLES,
                            pack_hash=cfg["pack_hash"],cuda_first_rel=cfg["cuda_first_rel"],
                            draws=hashlib.sha256(draws[:epoch+1].numpy()).hexdigest(),
                            history=torch.stack(hist),audit=cfg["first_batch"]),tmp)
            tmp.replace(ck)
            print(line,file=f,flush=True)
            print(line,flush=True)
    cfg.update(peak_mib=torch.cuda.max_memory_allocated()/2**20,wall_s=perf_counter()-start,
               checkpoint_sha256=file_hash(ck))
    with (dst/"config.json").open("x",encoding="utf8") as f:
        json.dump(cfg,f,indent=2)
    print("完成",N,"Transfer",cfg["wall_s"],cfg["checkpoint_sha256"],flush=True)


if __name__=="__main__":
    {"prepare":prepare,"train":train}[sys.argv[1]]()
