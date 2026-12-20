# 基于神经算子的交替预条件方法：FCG-NO 的复现与改进

[论文 PDF](论文.pdf) · [对话节选](协作/对话节选.md) · [版本演进](协作/版本演进.md) · [论文润色 Skill](协作/paper-polish-zh/SKILL.md)

神经预条件器能减少迭代步数，但每一步都要做一次网络推理。本文复现 [Rudikov 等在 ICML 2024 发表的 FCG-NO](https://proceedings.mlr.press/v235/rudikov24a.html) 中的谱神经算子（SNO）算例，借鉴 [HINTS](https://doi.org/10.1038/s42256-024-00910-x) 的交替思想，将四次加权 Jacobi 扫描用于相邻网络步之间的预条件方向构造。三种策略共用已训练的网络权重。

## 主要结果

20 个测试方程，平均相对残差容差 10⁻⁶。下表摘自论文表 5，只计求解，包括加权 Jacobi 的额外矩阵向量积。

| 网格 | 迭代步数：逐步 → 交替 | 网络调用：逐步 → 交替 | 逐步调用/s | 交替修正/s | 加速比 |
|---|---:|---:|---:|---:|---:|
| 32² | 11 → 9 | 11 → 5 | 4.486 | 2.271 | 1.98 |
| 64² | 19 → 11 | 19 → 6 | 10.881 | 3.796 | 2.87 |
| 128² | 25 → 15 | 25 → 8 | 30.532 | 11.392 | 2.68 |

## 复核论文

在项目根目录，使用 Python 3.10。只复核表格需要 NumPy，复绘另需 Matplotlib。

```bash
python -m pip install -r requirements.txt
python 代码/复核表格.py
python 代码/复核表格.py --plot
```

第一条复核命令直接读取 [逐例残差与计时](数据/逐例残差与计时.npz)，重新计算六组表项并与排版数据逐行比较，无需训练。第二条还会在 `复绘` 中生成论文的两幅组图。编译论文时在装有中文字体和 CTeX 的环境中执行两次 `xelatex 论文.tex`。

| 问题 | 论文位置 | 对应实现 |
|---|---|---|
| 预条件器能减少多少步与时间？ | 表 1、表 2、图 1 | [传统方法](代码/author_jax_classical.py)、[计时](代码/author_jax_timing.py)、[128² 计时](代码/shu_pair128_time.py) |
| 怎样的训练样本与目标更有利于求解？ | 表 3(a)、3(b) | [配对训练](代码/shu_pair128_l2.py)、[改变采样初值](代码/shu_scale_pairs128.py)、[交叉测试](代码/shu_l2_control_eval.py) |
| 粗网格上训练的网络能否迁移？ | 表 4 | [跨网格训练](代码/shu_jax_transfer.py)、[解向量累加](代码/核查解向量累加.py) |
| 间隔步只作对角缩放是否足够？ | 表 5、图 2 | [交替方法](代码/author_alternating.py)、[128² 对照](代码/shu_pair128_alt.py) |

- **停止准则**：先按每例初始残差归一化，取递推残差与回代残差的两个均值第一次同时达到容差的步数。表 4 用补偿累加后的解作回代。表 5 记录递推轨迹和停止步逐例回代值。
- **时间**：表 2 的 CG 为作者 FCG 程序的恒等预条件分支，保留历史方向正交化。两组均逐步评价 Notay 损失。表 5 以每步调用网络的 FCG-SNO 为基准。两表均不含训练，采用 Intel Xeon Platinum 8573C 的 8 个核，每批 4 例，预热后交错测量 3 轮，取总时间的中位数。
- **初值**：表 3(a) 的 128² 配置为 32 通道。表 3(b) 在 80 通道下独立比较采样和测试初值。采样初值是生成训练样本时 CG 的起点，网络初始参数保持固定。两表之间不作单因素归因。

## 训练与求解源码

以上离线复核与从头训练是两条独立路径。训练和求解入口保留了原实验的批次校验，复跑需要 Linux、Slurm、NVIDIA GPU 与相应的 JAX、PyTorch 环境。原作者代码单独取得，使用 [5ffafaf 固定版本](https://github.com/arudikov/FCG-NO/tree/5ffafaf3bc841f15d4edb7d2701f1e7bcb9229e4)，放在 `代码/fcg5ffafaf`。JAX 版本为 0.4.35，作者工程依赖按该版本源码配置。训练与求解使用双精度，运行记录写入 `data`。

1. 用种子 2 生成训练源项，40 初始化网络，12 生成测试源项。每个训练方程取 100 组样本。AdamW 训练 150 轮，权重衰减 0.01，学习率每 50 轮减半。
2. 32²、64² 的同网格训练见 [样本生成](代码/author_training_sets.py)、[Notay 训练](代码/run_author_cuda.py)、[相对二范数训练](代码/shu_sno_train.py)及[权重转换](代码/author_model_to_jax.py)。使用 PyTorch，32 通道，批量 32，初始学习率 0.0005。
3. 跨网格训练先由 [小网格输入](代码/shu_sno_train.py) 的 `prepare` 分支形成 `Transfer32.pt` 与 `Transfer64.pt`。[迁移对照](代码/shu_transfer_reference.py)和 [128² 输入](代码/shu_transfer_128.py)生成训练批次。用 [初始化核对](代码/shu_jax_verify.py) 的 `initial` 分支导出 `init64.npz`。准备脚本输出在 `data/test1217` 的输入包需放到训练入口读取的 `data` 下。再用 [32²、128²](代码/shu_jax_transfer.py) 与 [64²](代码/shu_jax_transfer64.py) 的 JAX 入口。各取 100 个训练方程，32 通道，初始学习率 0.001。128² 的同网格 Notay 组直接使用该网格训练的权重，二范数组使用相同初始化和批次。
4. 表 3(b) 用 [Krylov 样本生成](代码/author_training_sets.py)构造 128 个方程的训练样本，见 [输入检查](代码/shu_l2_128.py)。分别运行[固定网格训练](代码/shu_jax_fixed128.py)的 `L2` 分支和[初值对照](代码/shu_l2_control128.py)的 `physical` 分支。两组均为 80 通道，批量 8，初始学习率 0.0005。分别用 `original`、`physical` 标记训练来源，用 `code`、`physical` 标记测试初值，交叉得到四组结果。
5. [CPU 求解入口](代码/shu_cpu_test.py)负责逐批计算。数组任务的批号为 0 至 4。公开副本把调度标识改为环境变量：`FCG_INPUT_JOB_32/64/128` 分别对应三次样本准备的作业号，`FCG_NOTAY_JOB_128` 为配对的 128² 训练作业号；`FCG_TIMING_NODE` 和 `FCG_CHECK_NODE` 分别指定计时与复核节点。重新训练需按新批次登记输入与权重校验值。

[协作记录](协作/对话节选.md)按问题摘编。[写作模板](协作/paper-polish-zh/references/写作模板.md)给出机器学习复现、数值分析和高性能计算三种写法。文件完整性可用 `sha256sum -c SHA256SUMS` 检查。
