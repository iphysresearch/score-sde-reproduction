#!/usr/bin/env python3
"""
plot_loss.py - 从 tensorboard 事件文件提取 loss 并绘制曲线

用法:
  python plot_loss.py --workdir=./exp/vp_cifar10_ncsnpp

输出:
  {workdir}/loss_history.npz  - 完整 loss 数据 (train_steps, train_losses, eval_steps, eval_losses)
  {workdir}/loss_curve.png    - loss 曲线图 (含过拟合分析)
"""

import os
import sys
import glob
import argparse
import numpy as np

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'


def extract_losses(workdir):
    """Extract training_loss and eval_loss from tensorboard event files."""
    import tensorflow as tf

    tb_dir = os.path.join(workdir, 'tensorboard')
    events_files = sorted(glob.glob(os.path.join(tb_dir, 'events.out.tfevents.*')))
    if not events_files:
        print(f"Error: No tensorboard event files found in {tb_dir}")
        sys.exit(1)

    train_losses = []
    eval_losses = []

    for ef in events_files:
        for event in tf.compat.v1.train.summary_iterator(ef):
            for v in event.summary.value:
                try:
                    val = float(tf.make_ndarray(v.tensor))
                except Exception:
                    val = v.simple_value
                if v.tag == 'training_loss':
                    train_losses.append((event.step, val))
                elif v.tag == 'eval_loss':
                    eval_losses.append((event.step, val))

    return train_losses, eval_losses


def analyze_and_plot(workdir, train_losses, eval_losses):
    """Plot loss curves and analyze overfitting."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    train_steps = np.array([s for s, _ in train_losses])
    train_vals = np.array([l for _, l in train_losses])
    eval_steps = np.array([s for s, _ in eval_losses])
    eval_vals = np.array([l for _, l in eval_losses])

    # 保存原始数据
    npz_path = os.path.join(workdir, 'loss_history.npz')
    np.savez(npz_path,
             train_steps=train_steps, train_losses=train_vals,
             eval_steps=eval_steps, eval_losses=eval_vals)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    window = 20

    # 左图: 全局 loss (log scale)
    ax = axes[0]
    ax.plot(train_steps, train_vals, alpha=0.3, color='blue', linewidth=0.5, label='Train (raw)')
    if len(train_vals) > window:
        sm = np.convolve(train_vals, np.ones(window) / window, mode='valid')
        ax.plot(train_steps[window - 1:], sm, color='blue', linewidth=1.5, label=f'Train (MA-{window})')
    ax.plot(eval_steps, eval_vals, color='red', linewidth=1.5, label='Eval')
    ax.set_xlabel('Step')
    ax.set_ylabel('Loss')
    ax.set_title('Training Loss (Full, Log Scale)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

    # 右图: 收敛阶段 (step 5k+)
    ax = axes[1]
    mt = train_steps >= 5000
    me = eval_steps >= 5000
    ax.plot(train_steps[mt], train_vals[mt], alpha=0.3, color='blue', linewidth=0.5, label='Train (raw)')
    if np.sum(mt) > window:
        sm = np.convolve(train_vals[mt], np.ones(window) / window, mode='valid')
        ax.plot(train_steps[mt][window - 1:], sm, color='blue', linewidth=1.5, label=f'Train (MA-{window})')
    ax.plot(eval_steps[me], eval_vals[me], color='red', linewidth=1.5, label='Eval')
    ax.set_xlabel('Step')
    ax.set_ylabel('Loss')
    ax.set_title('Training Loss (Step 5k+, Zoomed)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

    # 自动调整纵轴范围以放大收敛区域
    if len(eval_vals[me]) > 0:
        min_loss = min(np.min(train_vals[mt]), np.min(eval_vals[me]))
        max_loss = max(np.max(train_vals[mt]), np.max(eval_vals[me]))
        margin = (max_loss - min_loss) * 0.1
        ax.set_ylim(max(0.01, min_loss - margin), max_loss + margin)

    # Overfitting analysis
    train_recent = np.mean(train_vals[-20:]) if len(train_vals) >= 20 else np.mean(train_vals)
    eval_recent = np.mean(eval_vals[-10:]) if len(eval_vals) >= 10 else np.mean(eval_vals)
    ratio = eval_recent / train_recent if train_recent > 0 else 0
    if ratio < 1.2:
        status = "No overfitting"
    elif ratio < 1.5:
        status = "Mild overfitting"
    else:
        status = "Overfitting"

    ax.text(0.02, 0.98,
            f'Recent train: {train_recent:.4f}\nRecent eval: {eval_recent:.4f}\nRatio: {ratio:.2f} ({status})',
            transform=ax.transAxes, verticalalignment='top', fontsize=10,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    plt.tight_layout()
    png_path = os.path.join(workdir, 'loss_curve.png')
    plt.savefig(png_path, dpi=150)
    plt.close()

    # Print summary
    print(f'\n{"=" * 50}')
    print(f'Loss Analysis Report')
    print(f'{"=" * 50}')
    print(f'Total training loss entries: {len(train_losses)}')
    print(f'Total eval loss entries: {len(eval_losses)}')
    print(f'Current step: {int(train_steps[-1])}')
    print(f'Min training loss: {np.min(train_vals):.6f} (step {int(train_steps[np.argmin(train_vals)])})')
    print(f'Min eval loss: {np.min(eval_vals):.6f} (step {int(eval_steps[np.argmin(eval_vals)])})')
    print(f'\nRecent avg training loss: {train_recent:.6f}')
    print(f'Recent avg eval loss: {eval_recent:.6f}')
    print(f'Eval/Train ratio: {ratio:.3f}')
    print(f'Status: {status}')
    print(f'\nOutput files:')
    print(f'  {npz_path}')
    print(f'  {png_path}')


def main():
    parser = argparse.ArgumentParser(description='Plot training loss curves')
    parser.add_argument('--workdir', required=True, help='Training work directory')
    args = parser.parse_args()

    print(f'Extracting loss data from {args.workdir}/tensorboard/ ...')
    train_losses, eval_losses = extract_losses(args.workdir)

    if not train_losses:
        print('Error: No loss data found')
        sys.exit(1)

    analyze_and_plot(args.workdir, train_losses, eval_losses)


if __name__ == '__main__':
    main()
