# DeepSeek-V2 多头潜在注意力复现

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

## 来源与许可

- 算法依据为 DeepSeek-AI 的 *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*（2024），第 2.1 节与附录 C 给出 MLA 的推导和完整公式。作者仓库的代码采用 MIT 许可，模型权重另有许可条款。[论文](https://arxiv.org/html/2405.04434v5) · [作者仓库与许可说明](https://github.com/deepseek-ai/DeepSeek-V2#9-license)
- 实现按论文独立编写。运算顺序对照了作者在 DeepSeek-V3 推理示例中的 `naive` 和 `absorb` 分支。该示例的显式缓存按头重复存储位置键，本项目的两种缓存均只存一份，方便单独衡量内容压缩的收益。[上游实现，提交 9b4e978](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py#L393-L467) · [上游代码的 MIT 许可证](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/LICENSE-CODE)
- 数值计算使用 PyTorch（BSD 风格许可证），绘图使用 Matplotlib（基于 PSF 的许可证），测试使用 pytest（MIT）。本仓库的原创代码目前未单独授予开源许可证。[PyTorch 许可](https://github.com/pytorch/pytorch/blob/v2.9.1/LICENSE) · [Matplotlib 许可](https://matplotlib.org/3.10.8/project/license.html) · [pytest 许可](https://docs.pytest.org/en/stable/license.html)
