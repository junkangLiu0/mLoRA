# mLoRA 代码结构

按 [LoDA](https://github.com/HHHLF/LoDA_ICML2026) 的 learner → network → attention 分层整理。工厂注册、配置名、类名、模块导入路径与 checkpoint 参数键保持兼容。

| 模块 | 职责 |
| --- | --- |
| [methods/mlora.py](../methods/mlora.py) | 增量任务、训练、评估、分类器对齐及谱记录 |
| [models/network_mlora.py](../models/network_mlora.py) | ViT 封装、特征提取与任务分类器 |
| [models/decomposed_mlora.py](../models/decomposed_mlora.py) | A/B 因子、注意力、任务切换与合并 |
| [utils/mlora_initialization.py](../utils/mlora_initialization.py) | 历史白化、广义协方差与非白化初始化 |
| [utils/mlora_optim.py](../utils/mlora_optim.py) | SGD、Adam、SAM、Muon/MuonP 及学习率调度构建 |
| [tests/test_mlora_refactor.py](../tests/test_mlora_refactor.py) | 小型 CPU 网络的初始化、梯度、合并和两任务回归测试 |

## 训练生命周期

```text
incremental_train
  ├─ update_fc / 构建数据加载器
  ├─ _train
  │   ├─ _prepare_task：冻结参数 → 创建因子 → 采集当前统计 → 初始化 A
  │   ├─ build_optimizer → train_function
  │   ├─ _record_task_lora_spectrum：合并前记录
  │   └─ _merge_task：合并前统计 → 合并 → 合并后统计
  └─ 类别均值/协方差、可选统计迁移与分类器对齐

after_task：复制并冻结旧网络，更新已知类别数
```

## 保留的实验行为

- 默认配置 `use_slora=true, use_plora=false`：每个任务创建零 B，固定 A，仅训练 S 分支的 B；保留 P 容器及旧实验开关。
- 初始化优先级仍为：显式 `mlora_p_init` 的 generalized/非白化方案 → `RRS=false` 随机正交方案 → 历史白化方案。所有 A 保留原有的 `1/sqrt(3)` 尺度。
- `mlora_basis=whitened/mapped`、`mlora_init_ridge`、`sp40_*` 回退字段，以及 20 个非白化方案保持兼容。generalized 要求正 ridge；非白化允许 ridge 为 0。CLI 的 `mlora_init_ridge` 默认值为 0，使用 generalized 时需显式设置正值。
- `_energy_merge` 原来强制 `s_rank=0`，实际返回 `B @ A`。整理后显式写为相同的加法更新，没有启用能量滤波。默认合并为 `W += slora_gamma * B @ A`。
- 两次统计采集仍分别累加进历史矩阵，未改成按任务取均值；`_process_feature_mat2` 的均值方案仍保留为旧实验入口。
- 实际生效的 `_init_lora_weight2` 是最后定义的 rank-32 预训练主空间保护方案；保留此接口，移除同名且已被覆盖的前置定义。默认训练调用的是 `_init_lora_weight`。
- 首任务仍使用 `epochs` 和 `lrate`，没有切换到配置中的 `init_epoch/init_lr`。SGD/Adam 的逐任务余弦调度、Muon 的 `CosineSchedule` 与辅助优化器参数保持原样。
- SAM 保留旧构建路径；当前 PyTorch 下传入 `named_parameters()` 的 tuple 会报错。本次不修订此旧接口问题，CPU 两任务验证覆盖 SGD/Adam/Muon/MuonP。
- `mlora_legacy_weight_decay`、GAO、统计迁移、CA 审计和谱文件命名规则保持原样。

本发行目录只包含当前注册的 mLoRA 实现及其公共依赖，不包含其他方法的实验副本。

## 验证

在已配置的 PyTorch 环境中运行：

```bash
python -m unittest discover -s tests -p 'test_mlora_refactor.py'
```

固定随机种子的重构前后 CPU 对照验证覆盖 20 组配置（SGD/Adam/Muon/MuonP × RRS × GAO，以及 Muon 辅助 SGD、旧 weight decay、mapped、generalized），每组连续训练两个任务。对比全部网络权重、历史矩阵、推理输出与随机数状态，使用 `rtol=0, atol=0`。

本次新增 6 项测试全部通过；整理后全量 93 项测试的失败集合与基线一致，仍为 5 项失败、5 项报错。仓库原有的全量测试基线为 87 项，这些已有问题涉及 KeePLoRA 的 `initialize_task`、KPLoRA 的 PC 参数与梯度、MoE2LoRA CA+ 测试缺少 `total_sessions`，以及 KPLoRA 的 `ca_plus` 默认值。它们不属于本次整理范围。

验证使用小型 CPU 网络，没有启动 ImageNet-A 全量训练或 GPU 多卡训练，也未修改实验队列。

## 独立发行目录

目录结构参考 LoDA 的 `main.py / trainer.py / exps / methods / models / utils`。
入口和 factory 仅注册 mLoRA，训练循环保留当前 mLoRA 的评估、统计保存与可选早停流程。
附带的 CIFAR-100 配置按用户提供的附件原样复制，运行三组 seed；其他数据集配置沿用原文件。
以上 93 项全量测试的记录指原共享仓库；此独立目录只包含 mLoRA 聚焦测试。
