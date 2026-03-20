"""
Compatibility patch for score_sde to work with modern JAX/Flax versions.
This module monkey-patches deprecated APIs so the original code runs unmodified.

Usage: import this module BEFORE importing any score_sde modules.
"""

import types
import sys
import jax
import flax
import optax
import jax.numpy as jnp


# ============================================================
# 1. Patch jax.host_id -> jax.process_index
#    Patch jax.host_count -> jax.process_count
# ============================================================
if not hasattr(jax, 'host_id'):
    jax.host_id = jax.process_index
if not hasattr(jax, 'host_count'):
    jax.host_count = jax.process_count


# ============================================================
# 2. Patch jax.tree_multimap -> jax.tree_map
# ============================================================
if not hasattr(jax, 'tree_multimap'):
    jax.tree_multimap = jax.tree_map


# ============================================================
# 2b. Patch jax.ops.index_update and jax.ops.index (removed in JAX 0.4+)
# ============================================================
if not hasattr(jax.ops, 'index_update'):
    def _index_update(x, idx, y):
        return x.at[idx].set(y)
    jax.ops.index_update = _index_update

if not hasattr(jax.ops, 'index'):
    jax.ops.index = jnp.index_exp


# ============================================================
# 2c. Patch PIL.Image.fromarray to accept JAX arrays
#     In older JAX, array.copy() returned numpy; now it returns JAX array
# ============================================================
try:
    from PIL import Image
    _original_fromarray = Image.fromarray

    def _patched_fromarray(obj, mode=None):
        import numpy as np
        if hasattr(obj, 'devices') and not isinstance(obj, np.ndarray):
            obj = np.asarray(obj)
        return _original_fromarray(obj, mode)

    Image.fromarray = _patched_fromarray
except ImportError:
    pass


# ============================================================
# 3. Patch flax.optim (removed in modern Flax)
#    Provide a minimal flax.optim.Adam / flax.optim.Optimizer
#    that wraps optax under the hood.
# ============================================================

class _OptaxOptimizer:
    """Minimal shim for the old flax.optim.Optimizer interface."""

    def __init__(self, optax_opt, target):
        self._optax_opt = optax_opt
        self.target = target
        self.state = optax_opt.init(target)

    def apply_gradient(self, grads, learning_rate=None):
        """Apply gradients and return a new optimizer with updated params."""
        updates, new_state = self._optax_opt.update(grads, self.state, self.target)
        if learning_rate is not None:
            updates = jax.tree_map(lambda u: u * learning_rate, updates)
        new_target = optax.apply_updates(self.target, updates)
        new_opt = _OptaxOptimizer.__new__(_OptaxOptimizer)
        new_opt._optax_opt = self._optax_opt
        new_opt.target = new_target
        new_opt.state = new_state
        return new_opt


class _AdamFactory:
    """Factory that mimics flax.optim.Adam(...)."""

    def __init__(self, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
        # Use lr=1.0 because the old code passes lr dynamically in apply_gradient
        self._optax_opt = optax.adam(learning_rate=1.0, b1=beta1, b2=beta2, eps=eps)
        self._weight_decay = weight_decay

    def create(self, target):
        """Create an Optimizer from initial parameters."""
        return _OptaxOptimizer(self._optax_opt, target)


_optim_module = types.ModuleType('flax.optim')
_optim_module.Adam = _AdamFactory
_optim_module.Optimizer = _OptaxOptimizer
flax.optim = _optim_module
sys.modules['flax.optim'] = _optim_module


# Register _OptaxOptimizer as a JAX pytree node so it can be
# replicated, device_put, etc. The optax_opt definition is static;
# target and state are the dynamic leaves.
def _optimizer_tree_flatten(opt):
    children = (opt.target, opt.state)
    aux_data = opt._optax_opt
    return children, aux_data

def _optimizer_tree_unflatten(aux_data, children):
    target, state = children
    opt = _OptaxOptimizer.__new__(_OptaxOptimizer)
    opt._optax_opt = aux_data
    opt.target = target
    opt.state = state
    return opt

jax.tree_util.register_pytree_node(
    _OptaxOptimizer,
    _optimizer_tree_flatten,
    _optimizer_tree_unflatten,
)


# ============================================================
# 4. Patch model.init() return value
#    Old Flax: returns FrozenDict where .pop('params') -> (rest, params)
#    New Flax: returns plain dict where .pop('params') -> params
#    Fix: wrap the return value in a FrozenDict
# ============================================================

from flax.core import freeze, FrozenDict

_original_module_init = flax.linen.Module.init

def _patched_init(self, *args, **kwargs):
    variables = _original_module_init(self, *args, **kwargs)
    if isinstance(variables, dict) and not isinstance(variables, FrozenDict):
        variables = freeze(variables)
    return variables

flax.linen.Module.init = _patched_init

# Also patch Module.apply to ensure mutable state returns as FrozenDict
_original_module_apply = flax.linen.Module.apply

def _patched_apply(self, *args, mutable=False, **kwargs):
    result = _original_module_apply(self, *args, mutable=mutable, **kwargs)
    if mutable is not False:
        # result is (output, mutable_state_dict)
        output, mut_state = result
        if isinstance(mut_state, dict) and not isinstance(mut_state, FrozenDict):
            mut_state = freeze(mut_state)
        return output, mut_state
    return result

flax.linen.Module.apply = _patched_apply


# ============================================================
# 5. Patch flax.metrics.tensorboard if missing
# ============================================================
try:
    from flax.metrics import tensorboard as _tb
except (ImportError, AttributeError, ModuleNotFoundError):
    _metrics_module = types.ModuleType('flax.metrics')
    _tb_module = types.ModuleType('flax.metrics.tensorboard')

    class _SummaryWriter:
        def __init__(self, log_dir):
            self._use_tf = False
            self._writer = None
            try:
                import tensorflow as tf
                self._tf_writer = tf.summary.create_file_writer(log_dir)
                self._use_tf = True
            except Exception:
                pass

        def scalar(self, tag, value, step):
            if self._use_tf:
                import tensorflow as tf
                with self._tf_writer.as_default():
                    tf.summary.scalar(tag, float(value), step=step)

        def flush(self):
            if self._use_tf:
                self._tf_writer.flush()

        def close(self):
            if self._use_tf:
                self._tf_writer.close()

    _tb_module.SummaryWriter = _SummaryWriter
    _metrics_module.tensorboard = _tb_module

    if not hasattr(flax, 'metrics'):
        flax.metrics = _metrics_module
    else:
        flax.metrics.tensorboard = _tb_module

    sys.modules['flax.metrics'] = _metrics_module
    sys.modules['flax.metrics.tensorboard'] = _tb_module


# ============================================================
# 6. Register serialization for _OptaxOptimizer
#    (needed for checkpoint save/restore)
# ============================================================

from flax import serialization

def _optimizer_to_state_dict(opt):
    return {
        'target': serialization.to_state_dict(opt.target),
        'state': serialization.to_state_dict(opt.state),
    }

def _optimizer_from_state_dict(opt, state_dict):
    new_target = serialization.from_state_dict(opt.target, state_dict['target'])
    new_state = serialization.from_state_dict(opt.state, state_dict['state'])
    new_opt = _OptaxOptimizer.__new__(_OptaxOptimizer)
    new_opt._optax_opt = opt._optax_opt
    new_opt.target = new_target
    new_opt.state = new_state
    return new_opt

serialization.register_serialization_state(
    _OptaxOptimizer,
    _optimizer_to_state_dict,
    _optimizer_from_state_dict,
)


# ============================================================
# 7. Patch checkpoint save to cap keep=np.inf → keep=2
#    run_lib.py:194 uses keep=np.inf which retains ALL checkpoints.
#    With ~944MB per checkpoint this quickly exhausts disk.
# ============================================================

from flax.training import checkpoints as _flax_checkpoints

_original_save_checkpoint = _flax_checkpoints.save_checkpoint

def _capped_save_checkpoint(*args, **kwargs):
    import math
    keep = kwargs.get('keep', None)
    if keep is not None and (keep == float('inf') or (isinstance(keep, (int, float)) and keep > 100)):
        kwargs['keep'] = 2
    return _original_save_checkpoint(*args, **kwargs)

_flax_checkpoints.save_checkpoint = _capped_save_checkpoint


# ============================================================
# 8. Patch tfhub.load to use local Inception SavedModel
#    No internet access → can't download from TFHub.
#    We build a local InceptionV3 SavedModel (see compute_cifar10_stats.py)
#    and redirect tfhub.load to use it.
# ============================================================

try:
    import tensorflow_hub as _tfhub

    _LOCAL_INCEPTION_DIR = '/tmp/tfhub_modules/inception_local'
    _original_tfhub_load = _tfhub.load

    class _ResizingInceptionWrapper:
        """Wraps local Inception SavedModel to auto-resize inputs to 299x299
        and flatten pool_3 from (N,1,1,2048) to (N,2048) if needed."""
        def __init__(self, model):
            self._model = model
        def __call__(self, images):
            import tensorflow as _tf
            # Resize to 299x299 if not already
            shape = _tf.shape(images)
            if images.shape[1] != 299 or images.shape[2] != 299:
                images = _tf.image.resize(images, [299, 299])
            result = self._model(images)
            # Flatten pool_3 if needed (N,1,1,2048) -> (N,2048)
            p3 = result['pool_3']
            if len(p3.shape) > 2:
                p3 = _tf.reshape(p3, [_tf.shape(p3)[0], -1])
            return {'pool_3': p3, 'logits': result['logits']}

    def _patched_tfhub_load(handle, **kwargs):
        import os
        import tensorflow as _tf
        if isinstance(handle, str) and 'inception' in handle.lower():
            if os.path.exists(os.path.join(_LOCAL_INCEPTION_DIR, 'saved_model.pb')):
                print(f"[compat_patch] Loading local Inception from {_LOCAL_INCEPTION_DIR}")
                raw = _tf.saved_model.load(_LOCAL_INCEPTION_DIR)
                return _ResizingInceptionWrapper(raw)
            else:
                print(f"[compat_patch] WARNING: Local Inception not found at {_LOCAL_INCEPTION_DIR}")
                print("[compat_patch] Run: python compute_cifar10_stats.py first")
        return _original_tfhub_load(handle, **kwargs)

    _tfhub.load = _patched_tfhub_load
except ImportError:
    pass


# ============================================================
# 9. Patch evaluation.run_inception_distributed for CPU-only TF
#    Original code tries /GPU:N device placement but TF has no GPU.
#    Replace with a simple CPU-based version.
# ============================================================

def _patch_inception_distributed():
    """Deferred patch — applied after score_sde modules are imported."""
    try:
        import evaluation as _eval_mod
        import tensorflow as _tf

        @_tf.function
        def _run_inception_cpu(input_tensor, inception_model,
                               num_batches=1, inceptionv3=False):
            if not inceptionv3:
                inputs = (_tf.cast(input_tensor, _tf.float32) - 127.5) / 127.5
            else:
                inputs = _tf.cast(input_tensor, _tf.float32) / 255.
            with _tf.device('/CPU:0'):
                result = inception_model(inputs)
            pool3 = result['pool_3']
            logits = result.get('logits', None)
            if pool3.shape.rank and pool3.shape.rank > 2:
                pool3 = _tf.reshape(pool3, [_tf.shape(pool3)[0], -1])
            return {'pool_3': pool3, 'logits': logits}

        _eval_mod.run_inception_distributed = _run_inception_cpu
        _eval_mod.run_inception_jit = _run_inception_cpu
        print("[compat_patch] Patched evaluation.run_inception_distributed for CPU")
    except Exception as e:
        print(f"[compat_patch] Could not patch run_inception_distributed: {e}")

# Store for deferred application after score_sde imports
import atexit as _atexit
_patch_inception_distributed_fn = _patch_inception_distributed


print("[compat_patch] All compatibility patches applied successfully.")
