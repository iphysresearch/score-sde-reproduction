# Score-SDE 复现指南

## 项目概述

本项目复现 [Score-Based Generative Modeling through Stochastic Differential Equations](https://github.com/yang-song/score_sde)（Yang Song et al., ICLR 2021）的训练和采样流程。

原始代码基于 JAX + Flax 实现，使用 SDE（随机微分方程）框架统一了多种基于分数的生成模型（NCSN、DDPM 等），在 CIFAR-10 上达到 FID 2.20、IS 9.89 的 SOTA 结果。

## 目录结构

```
diffusion_denoising/
├── score_sde/              # 原始仓库（不修改）
├── compat_patch.py         # 兼容性补丁（适配现代 JAX/Flax）
├── run_train.py            # 训练/评估启动脚本
├── setup_env.sh            # 环境变量设置脚本
├── REPRODUCE_CN.md         # 本文档
├── CLAUDE.md               # 项目操作记录
└── exp/                    # 实验输出目录
```

## 环境要求

- GPU: NVIDIA GPU（建议 24GB+ 显存，如 RTX A6000）
- CUDA: 12.3+
- cuDNN: 9.1+（系统级安装）
- Python: 3.12

## 安装步骤

### 1. 安装 Python 依赖

```bash
# 基础依赖
pip install ml-collections absl-py optax

# JAX（使用系统 CUDA）
pip install "jax[cuda12_local]==0.4.30"

# Flax（兼容 JAX 0.4.30 的版本）
pip install "flax==0.8.5" "optax==0.2.2" "chex==0.1.86" "orbax-checkpoint==0.5.15"

# TensorFlow（仅用于数据加载和评估指标）
pip install tensorflow tensorflow-datasets tensorflow-gan tensorboard
```

### 2. cuDNN 版本说明

JAX 0.4.30 的 PJRT 插件编译时使用 cuDNN 9.1.1。如果系统 cuDNN 版本低于 9.1，需要升级：

```bash
# Ubuntu/Debian
apt-get install -y --allow-change-held-packages libcudnn9-cuda-12
```

### 3. 修复 tensorflow-gan 兼容性

TensorFlow 2.16+ 移除了 `tf.estimator`，导致 `tensorflow-gan` 无法导入。需要修改已安装的 `tensorflow_gan` 包：

编辑 `<python-site-packages>/tensorflow_gan/python/__init__.py`，将以下导入语句用 try/except 包裹：

```python
# 原始代码
from tensorflow_gan.python import estimator
from tensorflow_gan.python.train import *

# 修改为
try:
    from tensorflow_gan.python import estimator
except (ImportError, AttributeError):
    estimator = None

try:
    from tensorflow_gan.python.train import *
except (ImportError, AttributeError):
    pass
```

同样处理文件底部的 `train_symbols` 导入。

## 兼容性补丁说明

`compat_patch.py` 解决了以下 API 变更，无需修改原始代码：

| 问题 | 原始 API | 补丁方案 |
|------|----------|----------|
| JAX API 重命名 | `jax.host_id()` | 映射到 `jax.process_index()` |
| JAX API 重命名 | `jax.tree_multimap()` | 映射到 `jax.tree_map()` |
| Flax 优化器移除 | `flax.optim.Adam` | 用 optax 封装的兼容层 |
| Flax 返回值变更 | `model.init()` 返回 dict | 包装为 FrozenDict |
| Flax tensorboard 移除 | `flax.metrics.tensorboard` | 用 tf.summary 替代 |
| 序列化支持 | checkpoint save/restore | 注册自定义序列化处理 |

## 训练

### CIFAR-10 训练（VP-SDE + NCSN++）

```bash
python run_train.py \
  --config=score_sde/configs/vp/cifar10_ddpmpp_continuous.py \
  --workdir=./exp/vp_cifar10_ncsnpp \
  --mode=train
```

### CIFAR-10 训练（VP-SDE + DDPM）

```bash
python run_train.py \
  --config=score_sde/configs/vp/ddpm/cifar10_continuous.py \
  --workdir=./exp/vp_cifar10_ddpm \
  --mode=train
```

### CIFAR-10 训练（VE-SDE + NCSN++）

```bash
python run_train.py \
  --config=score_sde/configs/ve/cifar10_ncsnpp_continuous.py \
  --workdir=./exp/ve_cifar10_ncsnpp \
  --mode=train
```

### 可用配置一览

| SDE 类型 | 模型 | 配置文件 |
|----------|------|----------|
| VP | NCSN++ | `configs/vp/cifar10_ncsnpp_continuous.py` |
| VP | DDPM++ | `configs/vp/cifar10_ddpmpp_continuous.py` |
| VP | DDPM | `configs/vp/ddpm/cifar10_continuous.py` |
| VE | NCSN++ | `configs/ve/cifar10_ncsnpp_continuous.py` |
| subVP | NCSN++ | `configs/subvp/cifar10_ncsnpp_continuous.py` |
| subVP | DDPM++ | `configs/subvp/cifar10_ddpmpp_continuous.py` |

### 训练参数调整

通过命令行覆盖配置参数：

```bash
# 减小 batch size（显存不足时）
python run_train.py \
  --config=score_sde/configs/vp/cifar10_ddpmpp_continuous.py \
  --config.training.batch_size=64 \
  --workdir=./exp/test \
  --mode=train

# 减少训练步数（快速测试）
python run_train.py \
  --config=score_sde/configs/vp/cifar10_ddpmpp_continuous.py \
  --config.training.n_iters=10000 \
  --workdir=./exp/test \
  --mode=train
```

## 评估

训练完成后，运行评估生成样本并计算 FID/IS/KID：

```bash
python run_train.py \
  --config=score_sde/configs/vp/cifar10_ddpmpp_continuous.py \
  --workdir=./exp/vp_cifar10_ncsnpp \
  --mode=eval \
  --config.eval.begin_ckpt=2 \
  --config.eval.end_ckpt=2 \
  --config.eval.enable_sampling=True \
  --config.eval.enable_loss=False \
  --config.eval.enable_bpd=False \
  --config.eval.num_samples=50000
```

评估结果保存在 `workdir/eval/` 目录下。

## Loss 分析

训练过程中或训练后，使用 `plot_loss.py` 绘制 loss 曲线并分析过拟合情况：

```bash
python plot_loss.py --workdir=./exp/vp_cifar10_ncsnpp
```

输出:
- `{workdir}/loss_history.npz` — 完整 loss 数据（可用 numpy 加载）
- `{workdir}/loss_curve.png` — loss 曲线图（含过拟合分析标注）

脚本自动从 tensorboard 事件文件提取数据，计算 eval/train loss 比值判断过拟合状态。

## 预期结果（论文报告值）

| 模型 | SDE | FID ↓ | IS ↑ |
|------|-----|-------|------|
| NCSN++ (continuous) | VE | 2.20 | 9.89 |
| NCSN++ (continuous) | VP | 2.45 | 9.73 |
| DDPM++ (continuous) | VP | 2.55 | 9.58 |
| DDPM++ (continuous) | subVP | 2.41 | 9.68 |

完整复现需要约 1M 步训练（约数天，取决于 GPU）。

## 实际训练结果 (VP-SDE + DDPM++ continuous, 214k 步)

硬件: NVIDIA RTX A6000 (48GB), 训练速度 ~170 steps/min, 总时长 ~21 小时

### Loss 收敛情况

| Step | Train Loss | Eval Loss | 说明 |
|------|-----------|-----------|------|
| 0 | 1.000 | 1.000 | 初始 |
| 500 | 0.150 | 0.987 | 快速下降 |
| 5,000 | 0.036 | 0.468 | 收敛开始 |
| 50,000 | 0.027 | 0.029 | 稳定期 |
| ~87,000 | 0.022 | 0.021 | 最低点 |
| 214,000 | 0.029 | 0.029 | 最终 |

过拟合分析: Eval/Train 比值 1.013，**无过拟合**。Loss 在 step 87k 达到最低后保持稳定。

### 磁盘管理

每个 checkpoint 约 944MB。默认 `keep=np.inf` 会保留所有 checkpoint，容易耗尽磁盘。
`compat_patch.py` 中的补丁 7 将 `keep` 限制为 2，始终只保留最近 2 个 checkpoint (~1.9GB)。

### 离线 Inception 模型

无网络环境下无法下载 TFHub Inception 模型。解决方案:

```bash
# 构建本地 InceptionV3 (随机权重) 并计算 CIFAR-10 统计量
python compute_cifar10_stats.py
```

生成 `score_sde/assets/stats/cifar10_stats.npz`，供评估使用。
注意: 随机权重 FID/IS/KID 数值与论文不可直接比较，但可反映相对生成质量。

### 评估说明

由于使用随机权重 Inception 模型，完整评估（50k 样本）需要约 20 小时，且 FID/IS/KID 指标无法与论文比较。
本次复现中，基于以下考虑未完成完整评估：
- Loss 曲线已显示良好收敛（Eval/Train 比值 1.013，无过拟合）
- 已有 4 个训练阶段的样本图可视化生成质量
- 评估指标价值有限（随机权重模型无法与论文对比）

如需完整评估，可运行上述评估命令，预计耗时 20 小时。

## 常见问题

### cuDNN 版本不匹配
错误: `CUDNN_STATUS_EXECUTION_FAILED` 或 `Loaded runtime CuDNN library: 9.0.0 but source was compiled with: 9.1.1`

解决: 升级系统 cuDNN 到 9.1+。

### 磁盘空间不足
CIFAR-10 数据集约 170MB，训练 checkpoint 每个约 944MB。`compat_patch.py` 默认限制保留 2 个 checkpoint (~1.9GB)。
Inception 统计文件 `cifar10_stats.npz` 约 460MB。建议预留至少 5GB 可用空间。

### 显存不足
减小 `config.training.batch_size`（默认 128），或使用较小的模型（如 DDPM 替代 NCSN++）。
