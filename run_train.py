#!/usr/bin/env python3
"""
run_train.py - Score-SDE 训练启动脚本
不修改原始 score_sde 代码，通过 compat_patch 实现兼容性适配。

用法:
  python run_train.py --config=configs/vp/cifar10_ddpmpp_continuous.py --workdir=./exp/cifar10
  python run_train.py --config=configs/vp/ddpm/cifar10_continuous.py --workdir=./exp/ddpm_cifar10
"""

import os
import sys
import types

# === 环境设置 ===
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'

import tensorflow as tf
tf.config.experimental.set_visible_devices([], "GPU")

# === Patch tf.estimator (removed in TF 2.16+) ===
# Must happen BEFORE any import that touches tensorflow_gan
if not hasattr(tf, 'estimator'):
    _est = types.ModuleType('tensorflow.estimator')
    class _Hook:
        def begin(self): pass
        def after_create_session(self, s, c): pass
        def before_run(self, rc): return None
        def after_run(self, rc, rv): pass
        def end(self, s): pass
    class _Estimator:
        def __init__(self, *a, **kw): pass
    class _EstimatorSpec:
        def __init__(self, *a, **kw): pass
    class _ModeKeys:
        TRAIN = 'train'; EVAL = 'eval'; PREDICT = 'infer'
    class _RunConfig:
        def __init__(self, *a, **kw): pass
    _est.SessionRunHook = _Hook
    _est.SessionRunArgs = type('SessionRunArgs', (), {'__init__': lambda s, *a, **kw: None})
    _est.Estimator = _Estimator
    _est.EstimatorSpec = _EstimatorSpec
    _est.ModeKeys = _ModeKeys
    _est.EvalSpec = type('EvalSpec', (), {'__init__': lambda s, *a, **kw: None})
    _est.FinalOpsHook = type('FinalOpsHook', (_Hook,), {'__init__': lambda s, *a, **kw: None})
    _est.LoggingTensorHook = type('LoggingTensorHook', (_Hook,), {'__init__': lambda s, *a, **kw: None})
    _est.RunConfig = _RunConfig
    _tpu = types.ModuleType('tensorflow.estimator.tpu')
    _tpu.TPUEstimator = type('TPUEstimator', (), {'__init__': lambda s, *a, **kw: None})
    _tpu.TPUEstimatorSpec = type('TPUEstimatorSpec', (), {'__init__': lambda s, *a, **kw: None})
    _tpu.RunConfig = _RunConfig
    _est.tpu = _tpu
    _inp = types.ModuleType('tensorflow.estimator.inputs')
    _inp.numpy_input_fn = lambda *a, **kw: None
    _est.inputs = _inp
    tf.estimator = _est
    sys.modules['tensorflow.estimator'] = _est
    sys.modules['tensorflow_estimator'] = _est
    sys.modules['tensorflow_estimator.python'] = types.ModuleType('tensorflow_estimator.python')
    sys.modules['tensorflow_estimator.python.estimator'] = _est
    if hasattr(tf, 'compat') and hasattr(tf.compat, 'v1'):
        v1 = tf.compat.v1
        if hasattr(v1, '_tfmw_wrapped_module'):
            v1._tfmw_wrapped_module.estimator = _est
        else:
            v1.estimator = _est

# 加载兼容性补丁（必须在导入 score_sde 模块之前）
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)
import compat_patch

# 将 score_sde 加入路径
score_sde_dir = os.path.join(project_root, 'score_sde')
sys.path.insert(0, score_sde_dir)
# 不再 chdir，让 config 路径相对于 project_root 工作

# === 以下复用原始 main.py 的逻辑 ===
from absl import app, flags
import logging

import run_lib
# Apply deferred patches that need score_sde modules to be loaded
if hasattr(compat_patch, '_patch_inception_distributed_fn'):
    compat_patch._patch_inception_distributed_fn()
from ml_collections.config_flags import config_flags

FLAGS = flags.FLAGS

config_flags.DEFINE_config_file(
    "config", None, "Training configuration.", lock_config=True)
flags.DEFINE_string("workdir", None, "Work directory.")
flags.DEFINE_enum("mode", "train", ["train", "eval"], "Running mode: train or eval")
flags.DEFINE_string("eval_folder", "eval", "The folder name for storing evaluation results")
flags.mark_flags_as_required(["workdir", "config"])


def main(argv):
    if FLAGS.mode == "train":
        run_lib.train(FLAGS.config, FLAGS.workdir)
    elif FLAGS.mode == "eval":
        run_lib.evaluate(FLAGS.config, FLAGS.workdir, eval_folder=FLAGS.eval_folder)
    else:
        raise ValueError(f"Mode {FLAGS.mode} not recognized.")


if __name__ == "__main__":
    app.run(main)
