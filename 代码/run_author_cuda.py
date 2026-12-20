"""原作者固定网格 Poisson 流程。以 CUDA 双精度执行 SNO 的前向、求导和 AdamW。"""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from run_author_jax_cpu import OUTPUT, SOURCE, paper, jax, np
import torch
from poisson_ref import PaperSNO, check_supply
from core import mat


def jax_layers(model):
    return [*model.encoder.convolutions, *model.decoder.convolutions, *model.conv,
            *(layer for block in model.processor for layer in block.convolutions)]


def weights(layers):
    return [param for layer in layers for param in (layer.weight, layer.bias)]


def gpu(x):
    a = np.asarray(x)
    if a.dtype != np.float64:
        raise TypeError(a.dtype)
    return torch.tensor(a, device="cuda", dtype=torch.float64)


def rel(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    assert a.shape == b.shape and a.dtype == b.dtype == np.float64
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def flat(leaves):
    return np.concatenate([np.asarray(x).ravel() for x in leaves])


def check_first(model, A, x, y, indices, spec, grad_gpu, out_gpu, loss_gpu, params, label):
    """在作者的第一个实际批次上，独立计算 JAX 梯度和一步更新。"""
    a, b = spec["analysis"], spec["synthesis"]
    v, e = (paper.jnp.asarray(t[np.asarray(indices)]) for t in (x, y))
    prediction = paper.vmap(lambda t: model(t, a, b))(v[:, None])[:, 0]
    if label == "L2":
        # 论文式 (12) 是逐样本的相对二范数，不是注释中的平方误差。
        def relative_l2(net):
            pred = paper.vmap(lambda t: net(t, a, b))(v[:, None]).reshape(e.shape)
            norm = paper.jnp.linalg.norm
            return paper.jnp.mean(norm(pred-e, axis=1)/norm(e, axis=1))
        loss, grad = paper.eqx.filter_value_and_grad(relative_l2)(model)
    else:
        # 128 网格的逻辑稠密尺寸达到 2^31；避开 JAX 0.4 的稀疏 gather 重塑。
        rows = indices // 100
        assert A.n_batch == 1
        subset = paper.jsparse.BCOO((A.data[rows], A.indices[rows]),
                                    shape=(len(rows), *A.shape[1:]))
        if x.shape[-1] < 128:
            ref = A[rows]
            np.testing.assert_array_equal(subset.data, ref.data)
            np.testing.assert_array_equal(subset.indices, ref.indices)
        loss, grad = paper.compute_loss_and_grads(model, subset, v, e, a, b)
    opt = paper.optax.adamw(spec["learning_rate"], weight_decay=1e-2)
    p = paper.eqx.filter(model, paper.eqx.is_array)
    updates, _ = opt.update(grad, opt.init(p), p)
    new_model = paper.eqx.apply_updates(model, updates)
    err = {
        "forward": rel(out_gpu, prediction),
        "loss": rel(loss_gpu, loss),
        "gradient": rel(grad_gpu, flat(weights(jax_layers(grad)))),
        "weights_after_update": rel(flat([p.detach().cpu() for p in params]),
                                    flat(weights(jax_layers(new_model)))),
    }
    print("首批 CUDA 与 JAX 的相对偏差", err, flush=True)
    if not all(np.isfinite(v) and v < 1e-10 for v in err.values()):
        raise ValueError("首批双精度对照未通过")
    return err


def train_cuda(model, A, x, y, spec, repeats, dest, label="SNO"):
    grid = x.shape[-1]
    batch, epochs, lr = spec["batch_size"], spec["N_epochs"], spec["learning_rate"]
    assert (lr, epochs, repeats) == (5e-4, 150, 100)
    assert batch == (32 if grid <= 64 else 8)
    samples = 100 if label == "Transfer" else grid
    assert x.shape == (samples * repeats, grid, grid) and y.shape == (len(x), grid**2)
    assert A.shape[0] == samples
    assert A.dtype == x.dtype == y.dtype == np.float64
    count = len(x) // batch
    width = model.encoder.convolutions[0].weight.shape[0]
    assert width == (32 if grid <= 64 else 80)
    print("训练对", x.shape, x.dtype, "通道", width, "批量", batch, "每轮更新", count, flush=True)
    net = PaperSNO(grid, width, nonlinear=True).to(device="cuda", dtype=torch.float64)
    params = weights([net.lift, net.back, *net.local, *(c for block in net.spec for c in block)])
    original = weights(jax_layers(model))
    with torch.no_grad():
        for p, ref in zip(params, original, strict=True):
            p.copy_(gpu(ref).reshape_as(p))
        # 覆盖本地模型的默认基，直接使用作者的实傅里叶矩阵。
        net.a, net.s = gpu(spec["analysis"][0]), gpu(spec["synthesis"][0])
        for key, value in (("analysis", net.a), ("synthesis", net.s)):
            np.testing.assert_array_equal(value.cpu().numpy(), np.asarray(spec[key][1]))
    assert all(t.dtype == torch.float64 and t.is_cuda for t in net.state_dict().values())
    assert rel(flat([p.detach().cpu() for p in params]), flat(original)) == 0
    assert {id(p) for p in params} == {id(p) for p in net.parameters()}
    # 五点矩阵的公共因子在 Notay 损失分子与分母中相消。逐项核对矩阵。
    from core import matrix
    dense_stencil = matrix(grid) * ((grid + 1) / grid) ** 2
    test = np.asarray(x[0]).reshape(-1)
    assert rel(dense_stencil @ test, A[0] @ paper.jnp.asarray(test)) < 1e-12
    stream = grid == 128
    if not stream:
        gx = gpu(x)
        gy = gpu(y).reshape_as(gx)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2, betas=(0.9, 0.999),
                            eps=1e-8, foreach=True, fused=False)
    ids = paper.jnp.linspace(0, len(x)-1, len(x), dtype=paper.jnp.int64)
    history, audit = [], {}
    fingerprint = hashlib.sha256()
    log = dest / "epochs.csv"
    checkpoint = dest / "checkpoint.pt"
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        net.load_state_dict(saved["net"])
        opt.load_state_dict(saved["opt"])
        history = list(saved["history"].numpy())
        audit = saved["audit"]
        assert saved["config"] == [grid, width, batch, epochs, repeats, lr]
        assert saved.get("label", "SNO") == label and saved.get("samples",grid) == samples
        assert {int(s["step"]) for s in opt.state.values()} == {len(history) * count}
        print("恢复 CUDA 检查点", len(history), flush=True)
    for epoch in range(epochs):
        # 原始 JAX 采样：按轮次设键、有放回抽样，训练集按问题优先排列。
        draws = paper.random.choice(paper.random.PRNGKey(epoch), ids, shape=(count, batch))
        idx = np.asarray(draws)
        fingerprint.update(idx.tobytes())
        if epoch < len(history):
            if epoch + 1 == len(history):
                assert saved["draws"] == fingerprint.hexdigest()
            continue
        check_supply()
        opt.param_groups[0]["lr"] = lr * 0.5 ** (epoch // 50)
        batches = torch.tensor(idx, dtype=torch.long, device="cuda")
        losses = torch.empty(count, device="cuda", dtype=torch.float64)
        t = perf_counter()
        for j in range(count):
            if j % 100 == 0:
                check_supply()
            opt.zero_grad(set_to_none=True)
            if stream:
                rhs = gpu(x[idx[j]])
                target = gpu(y[idx[j]]).reshape_as(rhs)
            else:
                rhs, target = gx[batches[j]], gy[batches[j]]
            pred = net(rhs)
            diff = pred - target
            if label == "L2":
                norm = torch.linalg.vector_norm
                value = (norm(diff,dim=(1,2)) / norm(target,dim=(1,2))).mean()
            else:
                value = ((diff * mat(diff)).sum((1, 2)) / (target * mat(target)).sum((1, 2))).sqrt().mean()
            value.backward()
            opt.step()
            losses[j] = value.detach()
            if epoch == 0 and j == 0:
                assert all(s["exp_avg"].dtype == s["exp_avg_sq"].dtype == torch.float64
                           for s in opt.state.values())
                audit = check_first(model, A, x, y, draws[0], spec,
                                    flat([p.grad.detach().cpu() for p in params]),
                                    pred.detach().cpu().numpy(), value.detach().cpu().numpy(), params, label)
        loss = losses.cpu().numpy()
        if not np.isfinite(loss).all():
            raise FloatingPointError(epoch + 1)
        history.append(loss)
        line = f"{epoch+1},{loss.mean():.14g},{perf_counter()-t:.3f},{opt.param_groups[0]['lr']}"
        with log.open("a", encoding="utf-8") as f:
            if f.tell() == 0:
                f.write("轮次,平均损失,本轮秒数含首批校验,学习率\n")
            f.write(line + "\n")
        print(line, flush=True)
        tmp = dest / "checkpoint.partial"
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), draws=fingerprint.hexdigest(),
                        samples=samples, label=label,
                        history=torch.from_numpy(np.stack(history)), audit=audit,
                        config=[grid, width, batch, epochs, repeats, lr]), tmp)
        tmp.replace(checkpoint)
    # 将训练所得参数按原顺序放回作者的 Equinox 模型，由作者 FCG 原函数测试。
    replacement = [paper.jnp.asarray(p.detach().cpu().numpy()).reshape(ref.shape)
                   for p, ref in zip(params, original, strict=True)]
    trained = paper.eqx.tree_at(lambda m: weights(jax_layers(m)), model, replace=replacement)
    assert rel(flat(weights(jax_layers(trained))), flat(replacement)) == 0
    record = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  precision="float64", jax=jax.__version__, grid=grid, batch=batch, width=width,
                  epochs=epochs, train_seed=2, test_seed=12, model_seed=40, lr=lr, weight_decay=0.01,
                  samples=samples, label=label, peak_mib=torch.cuda.max_memory_allocated()/2**20,
                  batch_indices_sha256=fingerprint.hexdigest(), first_batch=audit,
                  source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest())
    (dest / "config.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return trained, history


def run(grid):
    check_supply()
    assert paper.config.x64_enabled and torch.cuda.is_available()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    print("CUDA", torch.cuda.get_device_name(), torch.__version__, torch.get_default_dtype(), flush=True)
    dest = OUTPUT / f"CUDA_N{grid}"
    dest.mkdir(exist_ok=True)
    if list(dest.glob("SNO*")):
        raise FileExistsError("已有测试结果，请先核验")
    # JAX 在 CPU 上生成训练对，CUDA 实际搬运由 train_cuda 完成。
    cpu = jax.devices("cpu")
    paper.jax = SimpleNamespace(devices=lambda key: {"cpu": cpu, "gpu": cpu}[key])
    paper.train_model = lambda *args: train_cuda(*args, dest)
    paper.main("SNO", "FCG", grid, 1, 100, 20, dest.as_posix() + "/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", type=int, required=True, choices=(32, 64, 128))
    run(parser.parse_args().grid)
