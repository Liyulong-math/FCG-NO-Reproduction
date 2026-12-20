"""FCG-NO 固定网格 Poisson 复现：作者 5ffafaf 版本，Windows 本机 JAX CPU。"""

import argparse
import hashlib
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

CODE = Path(__file__).resolve().parent
REPO = CODE / ".fcg-ref" / "5ffafaf3bc841f15d4edb7d2701f1e7bcb9229e4"
OUTPUT = CODE.parent / "数据" / "Poisson" / "原作者JAX"
ON_CLUSTER = sys.platform=="linux" and (CODE/"fcg5ffafaf").is_dir()
if ON_CLUSTER:
    REPO=CODE/"fcg5ffafaf"
    OUTPUT=CODE.parent/"data"
sys.path[:0] = [str(CODE / ".jax-cpu"), str(REPO)]
SOURCE = REPO / "pipelines" / "pipeline_poisson_fixed_grid_SNO.py"
if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != (
    "711a1114ec1ae19b3c1900f83b81af53eb48efdd9efecf273a3a18166a20de9e"
):
    raise RuntimeError("作者入口校验失败")

from pipelines import pipeline_poisson_fixed_grid_SNO as paper
import jax
import numpy as np


def run(grid):
    if Path(paper.__file__).resolve() != SOURCE or not paper.config.x64_enabled:
        raise RuntimeError("原脚本路径或浮点精度错误")
    cpu = jax.devices("cpu")
    print("JAX", jax.__version__, cpu, "x64", paper.config.x64_enabled, flush=True)
    # 此版本仅在 main 中用 jax.devices 放置数组，训练集和标签也放在 CPU。
    paper.jax = SimpleNamespace(devices=lambda key: {"cpu": cpu, "gpu": cpu}[key])
    name = f"SNO_FCG_{grid}_1_100_20"
    log = OUTPUT / (name + ".csv")
    state = OUTPUT / (name + ".eqx")
    if (OUTPUT / (name + "_data.npz")).exists() or (OUTPUT / (name + "_model")).exists():
        raise FileExistsError("已存在该项作者输出，禁止覆盖")

    epoch_fn = paper.train_on_epoch
    history = []
    start_at = 0
    if state.exists():
        with state.open("rb") as f:
            past = np.load(f, allow_pickle=False)
        start_at = len(past)
        print("恢复已完成轮数", start_at, flush=True)

    def record(key, batch_size, A, model, x, error, opt_state, make_step, repeats):
        epoch = len(history) + 1
        if epoch == 1:
            assert (batch_size, repeats) == (8 if grid == 128 else 32, 100)
            assert x.shape == (grid * repeats, grid, grid)
            assert error.shape == (grid * repeats, grid**2)
            types = {a.dtype.name for a in jax.tree_util.tree_leaves(model) if hasattr(a, "dtype")}
            print("训练数据", x.shape, x.dtype, error.dtype, "矩阵", A.dtype, "网络", types, flush=True)
            assert types == {"float64"} and A.dtype == x.dtype == error.dtype == np.float64
        # 断点包含同一轮结束时的网络、AdamW 状态和各批损失；随机键仍由作者按轮生成。
        if epoch <= start_at:
            loss = past[epoch - 1]
            if epoch == start_at:
                with state.open("rb") as f:
                    np.load(f, allow_pickle=False)
                    model, opt_state = paper.eqx.tree_deserialise_leaves(f, (model, opt_state))
            history.append(loss)
            return paper.jnp.asarray(loss), model, opt_state

        t0 = perf_counter()
        loss, model, opt_state = epoch_fn(key, batch_size, A, model, x, error, opt_state, make_step, repeats)
        values = np.asarray(loss)
        elapsed = perf_counter() - t0
        if not np.isfinite(values).all() or values.dtype != np.float64:
            raise FloatingPointError(f"第 {epoch} 轮损失异常")
        history.append(values)
        line = f"{epoch},{values.mean():.12g},{elapsed:.3f}"
        print(line, flush=True)
        with log.open("a", encoding="utf-8") as f:
            if f.tell() == 0:
                f.write("轮次,平均Notay损失,本轮训练秒数\n")
            f.write(line + "\n")
        tmp = state.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.save(f, np.asarray(history), allow_pickle=False)
            paper.eqx.tree_serialise_leaves(f, (model, opt_state))
        tmp.replace(state)
        return loss, model, opt_state

    paper.train_on_epoch = record
    paper.main("SNO", "FCG", grid, 1, 100, 20, OUTPUT.as_posix() + "/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", type=int, choices=[32, 64, 128], required=True)
    run(parser.parse_args().grid)
