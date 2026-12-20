"""从逐例相对残差和三轮计时复算论文各行；不依赖网络权重或 GPU。"""
import argparse
from pathlib import Path
import re
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GRIDS = (32, 64, 128)
TOLS = (1e-3, 1e-6, 1e-12)
METHODS = ("Id", "Jacobi4", "GS1", "GS4", "ILU1", "ILU8", "SNO")
PAIRS = ((32, 64), (32, 128), (64, 128), (64, 256), (128, 256))


def first(v, tol):
    hits = np.flatnonzero(v <= tol)
    return int(hits[0]) if hits.size else f">{len(v)-1}"


def hit(pair, tol):
    # 两条轨迹先分别对方程取平均，再要求在同一步达标。
    assert pair.ndim == 3 and pair.shape[:2] == (2, 20)
    return first(pair.mean(axis=1).max(axis=0), tol)


def seconds(raw):
    assert raw.shape == (3,) and raw.min() > 0
    return float(np.median(raw))


def check(name, rows):
    text = (ROOT / "数据" / (name + ".tex")).read_text(encoding="utf-8")
    lines = [s.split("&") for s in text.splitlines() if "&" in s]
    assert len(rows) == len(lines), name
    for i, (row, line) in enumerate(zip(rows, lines), 1):
        actual = [str(x) for x in row]
        target = [re.sub(r"\\textbf\{([^{}]*)\}", r"\1", s.strip().removesuffix("\\\\").strip().strip("$"))
                  for s in line[-len(row):]]
        if target != actual:
            raise ValueError(f"{name} 第{i}行：复算 {actual}，稿件 {target}")
    print(f"{name}：{len(rows)} 行吻合")


def verify(z):
    if not __debug__:
        raise RuntimeError("请使用普通模式运行，保留断言检查。")
    assert all(v.dtype == np.float64 and np.isfinite(v).all() and v.min() >= 0 for v in z.values())
    one, two, loss, scales, cross, alt = [], [], [], [], [], []
    curves, costs = {}, {}
    for n in GRIDS:
        data = {m: z[f"n{n}_{m}"] for m in (*METHODS, "L2")}
        curves[n] = {m: data[m][0].mean(0) for m in METHODS}
        one.append([hit(data[m], 1e-6) for m in METHODS])
        loss.append([hit(data[m], t) for t in TOLS for m in ("SNO", "L2")])
        for j, t in enumerate(TOLS):
            c, s = [hit(data[m], t) for m in ("Id", "SNO")]
            a, b = [seconds(z[f"time{n}_{j}_{m}"]) for m in ("Id", "SNO")]
            two.append([c, s, f"{a:.2f}", f"{b:.2f}", f"{1000*a/c:.1f}",
                        f"{1000*b/s:.1f}", f"{100*(1-b/a):.1f}"])
        costs[n] = {}
        for m, q, sweeps in (("SNO", 1, 0), ("J1", 2, 1), ("WJ4", 2, 4)):
            key = f"alt{n}_{m}"
            rec, direct = z[key], z[key + "_final"]
            assert rec.shape[0] == 20 and direct.shape == (20,) and direct.mean() <= 1e-6
            k = first(rec.mean(0), 1e-6)
            assert k == rec.shape[1]-1
            np.testing.assert_allclose(rec[:, -1], direct, rtol=1e-7, atol=1e-13)
            calls = (k+q-1)//q
            extra = (k-calls)*max(0, sweeps-1)
            np.testing.assert_array_equal(z[key+"_counts"], [k, calls, extra])
            elapsed = seconds(z[key+"_time"])
            if m == "SNO":
                baseline = elapsed
                assert k == one[-1][-1]
            mantissa, exp = f"{direct.mean():.2e}".split("e")
            alt.append([k, calls, extra, mantissa+r"\times10^{%d}" % int(exp),
                        f"{elapsed:.3f}", f"{baseline/elapsed:.2f}"])
            costs[n][m] = dict(interval=q, calls=calls, residual=rec.mean(0))
    for test in ("code", "physical"):
        for train in ("original", "physical"):
            p = z[f"init_{train}_{test}"]
            scales.append([hit(p, t) for t in TOLS])
            if train == "physical" and test == "code":
                assert first(p.max(axis=(0, 1)), 1e-12) == 82
    for a, b in PAIRS:
        p = z[f"transfer{a}_{b}"]
        # 递推、原解回代、补偿累加解回代；表 4 取第一和第三条。
        cross.append([hit(p[[0, 2]], t) for t in TOLS])
    for name, rows in zip(("表1_迭代步数", "表2_计算时间", "表3_迭代步数",
                           "表3b_初值", "表4_迭代步数", "交替预条件表"),
                          (one, two, loss, scales, cross, alt)):
        check(name, rows)
    print("表 3(a) 128² 相对二范数组最低平均回代残差：%.5g" % z["n128_L2"][1].mean(0).min())
    print("表 3(b) 原测试初值、改变采样初值：平均 78 步，全部方程 82 步。")
    print("表 5 FCG-SNO/WJ 相对逐步调用的加速比：", [row[-1] for row in alt[2::3]])
    return curves, costs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true", help="在复绘目录生成图 1 和图 2")
    args = ap.parse_args()
    with np.load(ROOT/"数据"/"逐例残差与计时.npz", allow_pickle=False) as z:
        traces, rows = verify(z)
    if args.plot:
        from 复绘 import convergence, figure, plt
        plt.close(convergence(traces))
        figure(rows)
