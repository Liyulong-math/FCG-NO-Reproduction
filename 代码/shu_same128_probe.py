"""固定原版 FCG、五点算子和测试集，交叉核验已有的另一组 128 阶网格权重。"""
import json
import os
import numpy as np
from scipy.sparse import coo_matrix
from author_jax_curves import batch_curves, verify_poisson
from run_author_jax_cpu import ON_CLUSTER, OUTPUT, SOURCE, jax, paper
from shu_cpu_test import prepare, sha

N = 128
STEPS = 256


def run():
    assert ON_CLUSTER and jax.default_backend() == "cpu" and jax.config.x64_enabled
    assert jax.__version__ == "0.4.35"
    j = int(os.environ["SLURM_ARRAY_TASK_ID"])
    assert j in range(5)
    src = prepare(N, "Transfer")
    cfg = json.loads((src / "config.json").read_text())
    old = OUTPUT / "JAX_N128_SNO"
    ref = json.loads((old / "author_JAX_CPU_SNO.json").read_text())
    assert ref["source_sha256"] == sha(SOURCE)
    assert (ref["test_seed"], ref["count"], ref["m_max"], ref["batch"]) == (12, 20, 20, 4)
    path = OUTPUT / "scale_diag" / f"transfer_same128_{j}.npz"
    assert not path.exists()
    weight = src / "Transfer_N128_model"
    net = paper.cloudpickle.loads(weight.read_bytes())
    _, spec = paper.get_SNO(paper.random.PRNGKey(40), paper.jnp.zeros((1, N, N)), N)
    from pipelines import pipeline_poisson_diff_grids_SNO as other
    analysis, synthesis = other.anal_synth(N)
    for a, b in zip((analysis, synthesis), (spec["analysis"], spec["synthesis"])):
        for x, y in zip(a, b, strict=True):
            np.testing.assert_allclose(np.asarray(x), np.asarray(y), atol=2e-13, rtol=2e-13)
    A, b = paper.dataset(N, 20, paper.random.PRNGKey(12))
    mat = coo_matrix((np.asarray(A.data[0]), tuple(np.asarray(A.indices[0]).T)),
                     shape=(N*N, N*N)).tocsr()
    verify_poisson(mat, N)
    assert A.dtype == b.dtype == np.float64
    assert np.all(np.asarray(A.data)==np.asarray(A.data[0]))
    assert np.all(np.asarray(A.indices)==np.asarray(A.indices[0]))
    stamp = dict(host=os.uname().nodename, job=os.environ["SLURM_JOB_ID"],
                 train=N, test=N, seed=12, batch=j, steps=STEPS, m_max=20,
                 precision="float64", source=sha(SOURCE), weight=sha(weight),
                 training=cfg, jax=jax.__version__)
    print(j, "开始核验", stamp, flush=True)
    rec, direct, _, _ = batch_curves(paper, net, {"optimization_specification":spec},
                                      A, b, mat, j, STEPS)
    assert np.isfinite(direct).all() and np.max(abs(rec-direct)) < 1e-10
    with path.open("xb") as f:
        np.savez(f, rec=rec, direct=direct, meta=json.dumps(stamp))
    print(j, "回代检查通过", direct[:, [20, 55, 128, 256]], flush=True)


if __name__ == "__main__":
    run()
