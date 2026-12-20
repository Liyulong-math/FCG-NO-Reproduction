"""表 3：核验两次训练的配对条件，按原版 FCG 测量相对二范数组的收敛步数。"""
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
    ref_path = prepare(N, "Transfer")
    src = OUTPUT / "scale_diag" / "L2_same128"
    original = json.loads((ref_path / "config.json").read_text())
    cfg = json.loads((src / "config.json").read_text())
    assert cfg["paired_job"] == original["slurm"] == os.environ["FCG_NOTAY_JOB_128"] and cfg["label"] == "L2"
    for k in ("grid", "width", "batch", "samples", "epochs", "lr", "weight_decay",
              "precision", "train_seed", "test_seed", "model_seed", "pairs_sha256",
              "observed_indices_sha256", "initial_sha256", "source_sha256", "jax"):
        assert original[k] == cfg[k], k
    assert sha(src / "history.npy") == cfg["history_sha256"]
    history = np.load(src / "history.npy", allow_pickle=False)
    assert history.shape == (150, 1250) and history.dtype == np.float64
    assert np.isfinite(history).all()
    epochs = np.loadtxt(src / "epochs.csv", delimiter=",", skiprows=1)
    np.testing.assert_equal(epochs[:, 0], np.arange(1, 151))
    np.testing.assert_allclose(epochs[:, 1], history.mean(1), rtol=1e-13)
    np.testing.assert_equal(epochs[:, 3], .001 * .5**(np.arange(150)//50))
    np.testing.assert_allclose(history[0, 0], cfg["first_batch"], rtol=1e-10)
    old = OUTPUT / "JAX_N128_SNO"
    ref = json.loads((old / "author_JAX_CPU_SNO.json").read_text())
    assert ref["source_sha256"] == sha(SOURCE)
    assert (ref["test_seed"], ref["count"], ref["m_max"], ref["batch"]) == (12, 20, 20, 4)
    path = OUTPUT / "scale_diag" / f"l2_same128_{j}.npz"
    assert not path.exists()
    weight = src / "weights.npz"
    assert sha(weight) == cfg["weights_sha256"]
    from shu_jax_transfer import parameters, api
    box, _ = api.get_SNO(api.random.PRNGKey(40), api.jnp.zeros((1, N, N)), N)
    with np.load(weight, allow_pickle=False) as pack:
        values = [pack[f"p{i}"] for i in range(36)]
    for x, y in zip(parameters(box["model"]), values, strict=True):
        assert x.shape == y.shape and x.dtype == y.dtype == np.float64 and np.isfinite(y).all()
    net = api.eqx.tree_at(parameters, box["model"], replace=[api.jnp.asarray(y) for y in values])
    for x, y in zip(parameters(net), values, strict=True):
        np.testing.assert_array_equal(x, y)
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
