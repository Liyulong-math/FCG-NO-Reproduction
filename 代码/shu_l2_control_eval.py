"""表3的80通道独立对照。原版 FCG，前256步用论文口径，另存至300步。"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from author_jax_curves import batch_curves, verify_poisson
from run_author_jax_cpu import ON_CLUSTER, SOURCE, OUTPUT, paper, jax
import shu_jax_fixed128 as base

N=128
D=OUTPUT/"scale_diag"
STEPS=300


def load(label):
    original=OUTPUT/"JAX_N128_L2"
    src=original if label=="original" else D/f"L2_80_{label}"
    cfg=json.loads((src/"config.json").read_text())
    baseline=json.loads((original/"config.json").read_text())
    assert cfg["label"]==("L2" if label=="original" else label)
    for k in ("grid","width","batch","lr","weight_decay","precision","samples","epochs","model_seed",
              "train_seed","test_seed","jax","source_sha256","initial_sha256","batch_indices_sha256"):
        assert cfg[k]==baseline[k], k
    assert cfg["source_sha256"]==base.sha(SOURCE)==base.SOURCE
    assert cfg["initial_sha256"]==base.INIT and cfg["actual_sha256"]==base.DRAWS
    assert cfg["steps"]==240000 and cfg["samples"]==128 and cfg["width"]==80
    assert cfg["trainer"]==base.sha(Path(base.__file__).with_name(
        "shu_jax_fixed128.py" if label=="original" else "shu_l2_control128.py"))
    if label=="physical":
        assert cfg["pairs_file_sha256"]==json.loads((D/"Krylov_phys128.json").read_text())["sha"]
        assert cfg["objective"]=="relative_l2" and cfg["initial_scale"]=="g"
    else:
        assert cfg["pairs_file_sha256"]==base.PAIRS
        if label=="squared":
            assert cfg["objective"]=="squared_l2" and cfg["initial_scale"]=="g/N^2"
    assert base.sha(src/"history.npz")==cfg["history_sha256"]
    with np.load(src/"history.npz",allow_pickle=False) as archive:
        vals=archive["loss"]
        assert vals.shape==(150,1600) and vals.dtype==np.float64 and np.isfinite(vals).all()
        log=np.loadtxt(src/"epochs.csv",delimiter=",",skiprows=1)
        np.testing.assert_allclose(log[:,1],vals.mean(1),rtol=1e-13)
        np.testing.assert_equal(log[:,3],.0005*.5**(np.arange(150)//50))
    assert base.sha(src/"weights.npz")==cfg["weights_sha256"]
    box,spec=paper.get_SNO(paper.random.PRNGKey(40),paper.jnp.zeros((1,N,N)),N)
    with np.load(src/"weights.npz",allow_pickle=False) as z:
        weights=[z[f"p{k}"] for k in range(36)]
    for x,y in zip(base.params(box["model"]),weights,strict=True):
        assert x.shape==y.shape and x.dtype==y.dtype==np.float64 and np.isfinite(y).all()
    net=paper.eqx.tree_at(base.params,box["model"],replace=[paper.jnp.asarray(y) for y in weights])
    return net,spec,cfg


def run(label,test):
    assert label in ("physical","squared","original") and test in ("code","physical")
    assert ON_CLUSTER and jax.default_backend()=="cpu" and jax.config.x64_enabled
    assert jax.__version__=="0.4.35" and Path(paper.FCG.__code__.co_filename).resolve()==SOURCE
    j=int(os.environ["SLURM_ARRAY_TASK_ID"])
    assert 0<=j<5
    dst=D/f"control80_{label}_{test}_{j}.npz"
    assert not dst.exists()
    net,spec,cfg=load(label)
    A,b=paper.dataset(N,20,paper.random.PRNGKey(12))
    mat=coo_matrix((np.asarray(A.data[0]),tuple(np.asarray(A.indices[0]).T)),
                   shape=(N*N,N*N)).tocsr()
    verify_poisson(mat,N)
    assert A.dtype==b.dtype==np.float64
    if test=="physical":
        b=b/(N*N)
    rec,direct,_,_=batch_curves(paper,net,{"optimization_specification":spec},A,b,mat,j,STEPS)
    assert np.isfinite(rec).all() and np.isfinite(direct).all()
    np.testing.assert_allclose(rec,direct,atol=1.e-10,rtol=0)
    if label=="original" and test=="code" and os.uname().nodename==os.environ["FCG_CHECK_NODE"]:
        with np.load(OUTPUT/"JAX_N128_L2"/"author_JAX_CPU_L2.npz") as old:
            np.testing.assert_allclose(direct[:,:257],old["direct"][4*j:4*j+4],atol=1.e-10,rtol=0)
    stamp=dict(training=cfg,label=label,test=test,seed=12,j=j,m_max=20,steps=STEPS,
               host=os.uname().nodename,job=os.environ["SLURM_JOB_ID"],
               solver=base.sha(SOURCE),eval_script=base.sha(Path(__file__)))
    with dst.open("xb") as f:
        np.savez(f,rec=rec,direct=direct,meta=json.dumps(stamp))
    print(j,label,test,"256和300步平均回代残差",direct[:,[256,300]].mean(0),flush=True)


if __name__=="__main__":
    run(*sys.argv[1:])
