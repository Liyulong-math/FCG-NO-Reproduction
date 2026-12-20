"""用作者跨网格脚本的学习率和谱基复核同一训练包，另存独立的迁移权重。"""
import hashlib
import json
from pathlib import Path
from time import perf_counter
import argparse
from shu_sno_train import torch, np, Probe, step, fingerprint, digest


def inputs(n):
    assert n in (32,64)
    return f"Transfer{n}.pt", f"Krylov_N{n}_samples100.npy", f"Transfer{n}_ref.pt"
LR = .001
SRC = "7ed321fe419b0ed18b0ec6c5f6ff05b055df63966e6fc78c626e0e0c5c97032e"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def initial(folder,device,n):
    pack_name,_,_ = inputs(n)
    pack = torch.load(folder/pack_name,map_location="cpu",weights_only=True)
    cfg = pack["cfg"]
    assert [cfg[k] for k in ("grid","width","batch","samples","epochs","lr","label")]==[n,32,32,100,150,.0005,"Transfer"]
    assert cfg["precision"]=="float64" and cfg["weight_decay"]==.01
    assert [cfg[k] for k in ("train_seed","model_seed","test_seed")]==[2,40,12]
    assert digest(pack["draws"].numpy())==cfg["batch_indices_sha256"]
    net=Probe(pack["a"],pack["s"]).double().to(device)
    net.load_state_dict(pack["net"],strict=True)
    opt=torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=.01,foreach=True,fused=False)
    return pack,net,opt


def prepare(n):
    pack_name,pairs_name,ref_name = inputs(n)
    from run_author_cuda import OUTPUT, weights, jax_layers, flat, check_first
    from pipelines import pipeline_poisson_diff_grids_SNO as api
    folder=OUTPUT/"test1217"
    assert sha(Path(api.__file__))==SRC
    pack,net,opt=initial(folder,"cpu",n)
    key=api.random.PRNGKey
    md,spec=api.get_SNO(key(40),api.jnp.zeros((1,n,n)),n)
    assert (spec["learning_rate"],spec["N_epochs"],spec["batch_size"])==(LR,150,32)
    for p,w in zip(net.parameters(),weights(jax_layers(md["model"])),strict=True):
        assert p.detach().numpy().tobytes()==np.asarray(w).tobytes()
    for k,v in (("analysis","a"),("synthesis","s")):
        for a in spec[k]:
            np.testing.assert_array_equal(pack[v].numpy(),np.asarray(a))
    z=np.load(OUTPUT/pairs_name,mmap_mode="r")
    assert digest(z)==pack["cfg"]["pairs_sha256"]
    A,_=api.dataset(n,100,key(2))
    ix=pack["draws"][0,0].numpy()
    pair=torch.from_numpy(z[ix].reshape(32,2,n,n))
    pred=net(pair[:,0].contiguous()).detach().numpy()
    l=step(net,opt,pair,"Transfer","cpu")
    grad=flat([p.grad.detach().numpy() for p in net.parameters()])
    audit=check_first(md["model"],A,z[:,0].reshape(-1,n,n),z[:,1],api.jnp.asarray(ix),
                      spec,grad,pred,float(l),list(net.parameters()),"Transfer")
    with (folder/ref_name).open("xb") as f:
        torch.save(dict(reference=fingerprint(l,net),lr=LR,audit=audit,
                        source=SRC,pack_hash=sha(folder/pack_name)),f)
    print("对照文件",sha(folder/ref_name),flush=True)


def train(n):
    pack_name,pairs_name,ref_name = inputs(n)
    root=Path(__file__).resolve().parents[1]/"data"
    assert torch.cuda.device_count()==1 and "4090" in torch.cuda.get_device_name()
    ref=torch.load(root/ref_name,map_location="cpu",weights_only=True)
    assert ref["lr"]==LR and ref["source"]==SRC and ref["pack_hash"]==sha(root/pack_name)
    pack,net,opt=initial(root,"cuda",n)
    cfg=pack["cfg"]
    z=np.load(root/pairs_name,mmap_mode="r")
    assert z.dtype==np.float64 and z.shape==(10000,2,n*n) and digest(z)==cfg["pairs_sha256"]
    assert all(v.is_cuda and v.dtype==torch.float64 for v in net.state_dict().values())
    x,y=(torch.tensor(z[:,i].reshape(-1,n,n),device="cuda") for i in (0,1))
    from os import environ
    cfg.update(lr=LR,first_batch=ref["audit"],source_sha256=SRC,diagnostic=True,
               slurm=environ["SLURM_JOB_ID"],device=torch.cuda.get_device_name(),
               uuid=str(torch.cuda.get_device_properties(0).uuid),torch=str(torch.__version__),
               trainer=sha(Path(__file__)),pack_hash=ref["pack_hash"],cuda=torch.version.cuda,
               layers=sha(Path(__file__).with_name("shu_sno_probe.py")))
    print(cfg,flush=True)
    dest=root/f"CUDA_N{n}_Transfer_lr001"
    dest.mkdir(exist_ok=False)
    hist=[]
    assert pack["draws"].shape==(150,312,32)
    with (dest/"epochs.csv").open("x",encoding="utf8") as f:
        print("epoch,loss,seconds,lr",file=f,flush=True)
        for i,batch in enumerate(pack["draws"]):
            opt.param_groups[0]["lr"]=lr=LR*.5**(i//50)
            idx=batch.cuda()
            losses=torch.empty(len(batch),device="cuda",dtype=torch.float64)
            torch.cuda.synchronize()
            t=perf_counter()
            for j in range(len(batch)):
                loss=step(net,opt,(x[idx[j]],y[idx[j]]),"Transfer","cuda")
                losses[j]=loss
                if i==j==0:
                    a=ref["reference"]
                    cfg["cuda_first_rel"]=float((fingerprint(loss,net)-a).norm()/a.norm())
                    print("首批",float(loss),cfg["cuda_first_rel"],flush=True)
                    assert cfg["cuda_first_rel"] < 1e-10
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
                            draws=digest(pack["draws"][:i+1].numpy()),samples=100,label="Transfer",
                            history=torch.stack(hist),audit=cfg["first_batch"],config=[n,32,32,150,100,LR]),tmp)
            tmp.replace(dest/"checkpoint.pt")
    cfg["checkpoint_sha256"]=sha(dest/"checkpoint.pt")
    with (dest/"config.json").open("x",encoding="utf8") as f:
        json.dump(cfg,f,indent=2)
    print("完成",cfg["checkpoint_sha256"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("prepare","train"))
    p.add_argument("grid",type=int,nargs="?",choices=(32,64),default=32)
    args=p.parse_args()
    {"prepare":prepare,"train":train}[args.action](args.grid)
