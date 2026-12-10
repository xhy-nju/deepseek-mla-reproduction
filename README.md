# DeepSeek-V2 多头潜在注意力复现

本项目复现 DeepSeek-V2 的 Multi-head Latent Attention（MLA），比较显式 K/V 缓存与潜向量缓存的输出、存储开销和解码延迟。

当前版本提供[实现设计与实验方案](docs/MLA-Design.md)，包含计算公式、缓存接口、分阶段验收标准、测试矩阵与实验协议。实现和实验结果将在后续提交中加入。

[论文原文](https://arxiv.org/html/2405.04434) · [DeepSeek-V2 官方仓库](https://github.com/deepseek-ai/DeepSeek-V2)
