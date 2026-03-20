#!/usr/bin/env python3
"""Build a local Inception SavedModel compatible with the TFHub tfgan/eval/inception/1 interface.

Since we have no internet access, we create an InceptionV3 with random weights
and export it as a SavedModel that matches the TFHub signature:
  Input: images (batch, 299, 299, 3) float32
  Output: dict with 'pool_3' (batch, 2048) and 'logits' (batch, 1008)

Then compute CIFAR-10 train set statistics using this model.

NOTE: Random weights mean FID/IS/KID won't match published numbers,
but they'll be internally consistent (same model for stats + eval).
"""

import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds

SAVED_MODEL_DIR = '/tmp/tfhub_modules/inception_local'
STATS_OUTPUT = 'score_sde/assets/stats/cifar10_stats.npz'
BATCH_SIZE = 100


def build_inception_saved_model():
    """Build and save an Inception model matching TFHub interface."""
    if os.path.exists(os.path.join(SAVED_MODEL_DIR, 'saved_model.pb')):
        print(f"SavedModel already exists at {SAVED_MODEL_DIR}")
        return

    print("Building InceptionV3 model (random weights)...")
    base = tf.keras.applications.InceptionV3(
        include_top=True, weights=None, input_shape=(299, 299, 3), classes=1008
    )

    # Get pool_3 output (before the final Dense layer)
    # In InceptionV3, the global average pooling is 'avg_pool' but we need
    # the output before predictions. The layer before 'predictions' is the pooling.
    pool_output = base.get_layer('predictions').input  # (batch, 2048)
    logits_output = base.output  # (batch, 1008)

    # Create a model with both outputs
    multi_model = tf.keras.Model(
        inputs=base.input,
        outputs={'pool_3': pool_output, 'logits': logits_output}
    )

    # Wrap as a TF module for SavedModel export
    class InceptionModule(tf.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        @tf.function(input_signature=[tf.TensorSpec(shape=[None, 299, 299, 3], dtype=tf.float32)])
        def __call__(self, images):
            return self.model(images, training=False)

    module = InceptionModule(multi_model)

    print(f"Saving to {SAVED_MODEL_DIR}...")
    os.makedirs(SAVED_MODEL_DIR, exist_ok=True)
    tf.saved_model.save(module, SAVED_MODEL_DIR)
    print("SavedModel saved.")
    return module


def compute_stats():
    """Compute Inception statistics for CIFAR-10 train set."""
    print("Loading SavedModel...")
    model = tf.saved_model.load(SAVED_MODEL_DIR)

    print("Loading CIFAR-10 train set...")
    ds = tfds.load('cifar10', split='train', as_supervised=True)

    all_pools = []
    all_logits = []
    count = 0

    ds_batched = ds.batch(BATCH_SIZE)

    @tf.function
    def run_inception(images):
        # Resize to 299x299 and normalize to [-1, 1]
        images = tf.image.resize(images, [299, 299])
        images = (tf.cast(images, tf.float32) - 127.5) / 127.5
        return model(images)

    for batch in ds_batched:
        images, _ = batch
        result = run_inception(images)
        pool3 = result['pool_3'].numpy()
        logits = result['logits'].numpy()

        # Flatten pool_3 if needed
        if pool3.ndim > 2:
            pool3 = pool3.reshape(pool3.shape[0], -1)

        all_pools.append(pool3)
        all_logits.append(logits)
        count += images.shape[0]
        if count % 5000 == 0:
            print(f"  Processed {count}/50000 images")

    all_pools = np.concatenate(all_pools, axis=0)
    all_logits = np.concatenate(all_logits, axis=0)

    print(f"pool_3 shape: {all_pools.shape}")
    print(f"logits shape: {all_logits.shape}")

    # Compute mu and sigma for FID
    mu = np.mean(all_pools, axis=0)
    sigma = np.cov(all_pools, rowvar=False)

    os.makedirs(os.path.dirname(STATS_OUTPUT), exist_ok=True)
    np.savez_compressed(STATS_OUTPUT,
                        pool_3=all_pools,
                        logits=all_logits,
                        mu=mu,
                        sigma=sigma)
    size_mb = os.path.getsize(STATS_OUTPUT) / 1024 / 1024
    print(f"Saved to {STATS_OUTPUT} ({size_mb:.1f} MB)")


if __name__ == '__main__':
    build_inception_saved_model()
    compute_stats()
