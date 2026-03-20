# Score-SDE Reproduction with Modern JAX/Flax

This repository provides compatibility patches and reproduction scripts for training [Score-SDE](https://github.com/yang-song/score_sde) models with modern JAX/Flax versions (JAX 0.4.30, Flax 0.8.5, TensorFlow 2.21).

## Overview

The original Score-SDE codebase was developed with JAX 0.2.x and Flax 0.3.x. This reproduction addresses 9 API compatibility issues to enable training with current library versions:

1. `jax.host_id()` → `jax.process_index()`
2. `jax.tree_multimap()` → `jax.tree_map()`
3. `flax.optim.Adam` → optax-based compatibility layer
4. `model.init()` dict → FrozenDict handling
5. `flax.metrics.tensorboard` → tf.summary replacement
6. Custom optimizer checkpoint serialization
7. Checkpoint retention limit (prevent disk overflow)
8. Offline Inception model support (air-gapped environments)
9. CPU-only Inception evaluation (TF without GPU access)

## Quick Start

### Installation

```bash
# Clone with submodule
git clone --recurse-submodules https://github.com/iphysresearch/score-sde-reproduction.git
cd score-sde-reproduction

# Install dependencies
pip install jax[cuda12] flax optax tensorflow tensorflow-gan tensorflow-datasets ml-collections
```

### Training

```bash
# VP-SDE + DDPM++ continuous on CIFAR-10
python run_train.py \
  --config=score_sde/configs/vp/cifar10_ddpmpp_continuous.py \
  --workdir=./exp/vp_cifar10_ncsnpp \
  --mode=train
```

### Loss Analysis

```bash
# Generate loss curves and overfitting analysis
python plot_loss.py --workdir=./exp/vp_cifar10_ncsnpp
```

## Training Results

**Configuration**: VP-SDE + DDPM++ continuous, CIFAR-10, 214k steps
**Hardware**: NVIDIA RTX A6000 (48GB)
**Duration**: ~21 hours (~170 steps/min)

| Metric | Value |
|--------|-------|
| Min training loss | 0.0215 (step 86.5k) |
| Min eval loss | 0.0208 (step 87.7k) |
| Final eval/train ratio | 1.013 |
| Status | No overfitting |

![Loss Curve](exp/vp_cifar10_ncsnpp/loss_curve.png)

## Repository Structure

```
score-sde-reproduction/
├── README.md                     # This file
├── REPRODUCE_CN.md               # Detailed Chinese reproduction guide
├── score_sde/                    # Original repository (submodule)
├── compat_patch.py               # Compatibility patches
├── run_train.py                  # Training/evaluation entry
├── compute_cifar10_stats.py      # Inception statistics computation
├── plot_loss.py                  # Loss visualization tool
├── setup_env.sh                  # Environment setup script
└── exp/vp_cifar10_ncsnpp/        # Training results
    ├── loss_history.npz          # Loss data
    ├── loss_curve.png            # Loss visualization
    └── samples/                  # Generated samples
```

## Documentation

- **[REPRODUCE_CN.md](REPRODUCE_CN.md)**: Comprehensive Chinese reproduction guide with detailed setup instructions, troubleshooting, and results analysis

## Citation

Original paper:

```bibtex
@inproceedings{song2021scorebased,
  title={Score-Based Generative Modeling through Stochastic Differential Equations},
  author={Yang Song and Jascha Sohl-Dickstein and Diederik P Kingma and Abhishek Kumar and Stefano Ermon and Ben Poole},
  booktitle={International Conference on Learning Representations},
  year={2021},
  url={https://openreview.net/forum?id=PxTIG12RRHS}
}
```

Original repository: https://github.com/yang-song/score_sde

## License

This reproduction follows the original repository's license. See [score_sde/LICENSE](score_sde/LICENSE).
