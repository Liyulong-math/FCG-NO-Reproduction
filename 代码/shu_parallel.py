"""把表 4 最后一组的五个独立批次分配给同一个 Slurm 作业内的 CPU 核。"""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import os


def solve(batch, cpus):
    os.sched_setaffinity(0,cpus)
    from author_jax_curves import evaluate
    print("测试批",batch,"核",sorted(os.sched_getaffinity(0)),flush=True)
    evaluate(128,256,"Transfer",True,True,batch_index=batch)


def main():
    cores=sorted(os.sched_getaffinity(0))
    workers=int(os.environ["SLURM_CPUS_PER_TASK"])//8
    assert 1<=workers<=5 and len(cores)==8*workers and os.environ["JAX_PLATFORMS"]=="cpu"
    os.sched_setaffinity(0,cores[:8])
    from shu_cpu_test import prepare, jax, paper, ON_CLUSTER
    assert ON_CLUSTER and jax.default_backend()=="cpu" and paper.config.x64_enabled
    assert jax.__version__=="0.4.35"
    root=prepare(128,"Transfer")
    dest=root/"author_JAX_CPU_Transfer_N256.json"
    if dest.exists():
        raise FileExistsError(dest)
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        tasks=[pool.submit(solve_group,j,workers,cores[8*j:8*j+8]) for j in range(workers)]
        for t in tasks:
            t.result()
    assert all(dest.with_name(dest.stem+f"_batch{j}.npz").exists() for j in range(5))
    # 五批均齐全后，原串行程序只读已有文件，按原编号核对签名并汇总。
    from author_jax_curves import evaluate
    evaluate(128,256,"Transfer",True,True)


def solve_group(j,workers,cpus):
    for batch in range(j,5,workers):
        solve(batch,cpus)


if __name__=="__main__":
    main()
