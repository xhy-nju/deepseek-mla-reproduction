# DeepSeek-V2 多头潜在注意力复现

**项目进展**　课程项目已扩展至 DeepSeek-V3.2 的稀疏注意力（DSA）。下文记录已完成的 MLA 基线。索引器训练、稀疏解码与对照实验的实施步骤见 [DSA 设计与实验规划](docs/DSA-Design.md)。

自回归模型每生成一个 token，都需要访问本层此前位置的键和值。上下文越长，KV 缓存占用越大。DeepSeek-V2 提出的多头潜在注意力（Multi-head Latent Attention，MLA）让各个头共享一个低维表示，使解码时可以直接读取压缩后的历史。本项目用 PyTorch 实现单层因果 MLA，在相同权重和输入下比较两种缓存方式，测量逐位置输出误差、缓存字节数和单步解码延迟。[DeepSeek-V2 论文，第 2.1 节及图 3](https://arxiv.org/html/2405.04434v5#S2.SS1)

## 复现方法

输入形状为 `[B,T,D]`。查询和 KV 分支先做线性下投影与 RMSNorm。每个头的查询分为内容查询和位置查询，KV 分支另从输入生成所有头共享的位置键。位置查询和位置键在各自的绝对位置上应用 RoPE，旋转按相邻维度配对。

对某一头，令 $c_j$ 为位置 $j$ 的归一化 KV 潜向量，$U_K,U_V$ 为该头的键、值上投影。**显式路径**存储 $U_Kc_j$、$U_Vc_j$ 和共享位置键 $k^R_j$。对于 $j\le t$，内容点积与位置点积相加，经缩放和 softmax 得到注意力权重 $a_{tj}$。

$$
s_{tj}=\frac{(q^C_t)^\top U_Kc_j+(q^R_t)^\top k^R_j}{\sqrt{d_k+p}},
\qquad a_{tj}=\operatorname{softmax}_{j\le t}(s_{tj}).
$$

**潜向量路径**缓存 $c_j$ 和 $k^R_j$。根据矩阵乘法结合律，内容点积可以写成 $(U_K^\top q^C_t)^\top c_j$。同理，头输出可以写成 $U_V(\sum_{j\le t} a_{tj} c_j)$。这样，每次解码只转换当前查询与本次聚合结果，历史序列始终以潜向量表示。两条路径均按 $1/\sqrt{d_k+p}$ 缩放，最后拼接各头并应用同一个输出投影。

| 配置 | DeepSeek-V2 | 本实验 |
| --- | ---: | ---: |
| 层数 / 隐藏维度 / 头数 | 60 / 5120 / 128 | 1 / 256 / 8 |
| 每头内容键 / 值 / 位置维度 | 128 / 128 / 64 | 32 / 32 / 16 |
| 查询 / KV 潜向量维度 | 1536 / 512 | 64 / 64 |

原模型使用训练权重和 YaRN 长上下文扩展。本实验采用固定种子的随机权重、合成输入与基础 RoPE，把规模控制在单台 CPU 可重跑的范围。实验回答的是同一层的两种求值方式能否逐位置对齐，以及它们在这一实现上的开销。[原模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V2/blob/main/config.json)

论文公式（9）至（15）对应实现的 `_project`、`_expand_kv` 和旋转操作，公式（16）至（19）对应两项点积、因果 softmax、值聚合和输出投影。`forward_full(x)` 给出完整序列的显式参考。`forward_chunk(x, cache)` 在已有前缀后追加整段提示词或一个新 token，块内第 $i$ 个位置只能访问前缀和块内前 $i+1$ 个位置（$i$ 从零计）。[层实现](src/mla/layer.py) · [设计与验收协议](docs/MLA-Design.md)

## 环境与运行

在仓库根目录执行下列命令。项目固定 Python 3.13.5，以 uv 管理虚拟环境和锁文件。首次安装需要联网获取依赖，Windows x64 使用 PyTorch 官方 CPU wheel。运行实验无需模型下载或训练数据。[uv 安装说明](https://docs.astral.sh/uv/getting-started/installation/)

```shell
uv sync --frozen
uv run pytest -q -s tests/test_reference.py
uv run pytest -q
uv run python -m benchmarks.verify --device cpu --seed 0 --output-dir demo-results
```

单头、双 token 算例固定所有权重，在 FP64 下用标量循环独立求值。两个位置的输出分别约为 `(0.328266, 2.150143)` 与 `(−0.805911, 0.303714)`，张量实现与标量参考的最大绝对误差为 `1.110e-16`。因果性测试替换长度 17 的序列中最后 9 个 token，前 8 个位置的输出逐元素相同。完整测试还覆盖逐 token 追加、分块预填充、非零位置偏移、容量边界和重置复用。[独立参考算例](tests/test_reference.py) · [缓存测试](tests/test_cache.py)

以下命令重新生成完整误差表、缓存曲线和延迟记录。各脚本接受 `--output-dir` 指定结果目录，默认使用 `results/`。仅从已有 CSV 重画缓存或延迟图时，可为相应命令加上 `--plot-only`。

```shell
uv run python -m benchmarks.verify --device cpu
uv run python -m benchmarks.cache --device cpu
uv run python -m benchmarks.latency --device cpu
```

## 实验结果

实验在 Windows 11、Intel Core i9-14900HX 上运行，使用 Python 3.13.5、PyTorch 2.9.1+cpu 和 FP32。算子内与算子间线程数均固定为 1，模型处于推理模式。三份 CSV 均记录了实验配置和代码版本。[实验代码快照](https://github.com/xhy-nju/deepseek-mla-reproduction/tree/8eba5ed0a4901989511cae0e7426473d1d73b914)

### 逐位置数值误差

固定种子 0、1、42，批大小取 1 和 2。每组实验都比较输出投影后所有位置和特征，以完整序列的显式因果前向为参考。表中为各组最大绝对误差的最大值，84 组对照均满足逐元素容差 `rtol=1e-4, atol=1e-5`。[逐组误差与最大误差位置](results/verify.csv)

| 输入方式 | 序列长度 | 两种路径的对照总数 | 显式缓存 | 潜向量缓存 |
| --- | --- | ---: | ---: | ---: |
| 一次输入整段 | 1、17、128 | 36 | 0 | 4.17e-7 |
| 每次追加 1 个 token | 17、128 | 24 | 7.15e-7 | 7.15e-7 |
| 分块 5 + 7 + 5 | 17 | 12 | 2.68e-7 | 3.87e-7 |
| 分块 15 + 1 + 1 | 17 | 12 | 1.79e-7 | 3.58e-7 |

### 缓存占用

显式路径每层、每样本、每 token 存储 $8(32+32)+16=528$ 个元素，潜向量路径存储 $64+16=80$ 个。FP32 下对应 **2112 与 320 字节**。当 $B=1,T=128$ 且容量恰好写满时，实测为 **264 KiB 与 40 KiB**，节省 **84.85%**。计量范围是持久 KV 张量的底层存储，权重和临时注意力矩阵另属计算开销。

左图按实际长度分配，右图预留 1024 个位置再逐 token 写入。右图的实线是已用字节，虚线是已分配字节。批大小由 1 增至 4 时，两种缓存的斜率均增至四倍。所有记录点与理论值一致。[缓存字节记录](results/cache.csv)

![两种缓存随有效序列长度增长的已用和预留空间，单位 MiB](results/cache.png)

### 预填充与解码延迟

两条路径使用同一组权重、同一前缀和同一个追加 token，缓存均预留 $T+1$ 个位置。每轮先重置缓存，分别计时整段预填充与紧随其后的一步解码，轮流交换两种路径的测量顺序。各配置预热 10 轮后采样 50 轮。表中数值为**中位数 / P90**，单位 ms。一轮解码为批中每个样本各追加一个 token。[全部 2400 个原始计时样本](results/latency.csv)

| 批大小 | 前缀长度 | 显式预填充 | 潜向量预填充 | 显式解码 | 潜向量解码 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 1.591 / 1.781 | 1.760 / 1.968 | 0.380 / 0.433 | 0.391 / 0.531 |
| 1 | 1024 | 44.369 / 47.284 | 54.302 / 59.124 | 0.801 / 0.959 | 0.641 / 0.827 |
| 4 | 128 | 5.164 / 5.537 | 5.611 / 6.063 | 0.598 / 0.832 | 0.478 / 0.621 |
| 4 | 1024 | 304.048 / 453.102 | 357.429 / 442.752 | 2.799 / 4.174 | 1.139 / 2.910 |

![单线程 CPU 上两种缓存的预填充与解码延迟，点表示中位数，上误差棒表示 P90](results/latency.png)

缓存的节省比例由张量形状决定，延迟收益还取决于上下文和批大小。在 $B=1,T=128$ 时，两条路径单步解码的中位数只相差约 0.011 ms。在 $B=4,T=1024$ 时，潜向量路径的单步解码取得约 **2.46 倍**加速，但其整段预填充中位数由 304.048 ms 增至 357.429 ms。预填充仍需计算整段因果注意力，潜空间的点积和聚合宽度为 64，大于显式路径每头的 32。这些单层 CPU 测量用于比较两种运算顺序，不能直接外推到整模型服务吞吐。

## 来源与许可

- 算法依据为 DeepSeek-AI 的 *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*（2024），第 2.1 节与附录 C 给出 MLA 的推导和完整公式。作者仓库的代码采用 MIT 许可，模型权重另有许可条款。[论文](https://arxiv.org/html/2405.04434v5) · [作者仓库与许可说明](https://github.com/deepseek-ai/DeepSeek-V2#9-license)
- 实现按论文独立编写。运算顺序对照了作者在 DeepSeek-V3 推理示例中的 `naive` 和 `absorb` 分支。该示例的显式缓存按头重复存储位置键，本项目的两种缓存均只存一份，方便单独衡量内容压缩的收益。[上游实现，提交 9b4e978](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py#L393-L467) · [上游代码的 MIT 许可证](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/LICENSE-CODE)
- 数值计算使用 PyTorch（BSD 风格许可证），绘图使用 Matplotlib（基于 PSF 的许可证），测试使用 pytest（MIT）。本仓库的原创代码目前未单独授予开源许可证。[PyTorch 许可](https://github.com/pytorch/pytorch/blob/v2.9.1/LICENSE) · [Matplotlib 许可](https://matplotlib.org/3.10.8/project/license.html) · [pytest 许可](https://docs.pytest.org/en/stable/license.html)
