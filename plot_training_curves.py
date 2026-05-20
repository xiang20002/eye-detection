#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从训练日志解析并绘制损失与IoU曲线。"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

BATCH_LOSS_RE = re.compile(r"Epoch:(\d+)\s*\[\d+/\d+\],\s*Loss:\s*([0-9]*\.?[0-9]+)")
TRAIN_IOU_RE = re.compile(r"Epoch:(\d+),\s*Train\s*IoU:\s*\[([^\]]+)\]")
VALID_RE = re.compile(r"Epoch:(\d+),\s*Valid\s*Loss:\s*([0-9]*\.?[0-9]+),\s*mIoU:\s*([0-9]*\.?[0-9]+)")
FLOAT_TOKEN_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def _fix_prob_like_number(token: str, value: float) -> float:
    """修复类似'0715085'这类缺失小数点的IoU数字。"""
    t = token.strip()
    if "." in t or "e" in t.lower() or not t.isdigit():
        return value

    if value <= 1.0:
        return value

    stripped = t.lstrip("0")
    if stripped == "":
        return 0.0

    return float(f"0.{stripped}")


def _parse_iou_triplet(text: str) -> Tuple[float, float, float] | None:
    tokens = FLOAT_TOKEN_RE.findall(text)
    if len(tokens) < 3:
        return None

    values: List[float] = []
    for token in tokens[:3]:
        raw = float(token)
        values.append(_fix_prob_like_number(token, raw))

    return values[0], values[1], values[2]


def parse_log(log_path: Path):
    batch_losses: Dict[int, List[float]] = {}
    train_iou: Dict[int, Tuple[float, float, float]] = {}
    valid_loss: Dict[int, float] = {}
    miou: Dict[int, float] = {}

    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = BATCH_LOSS_RE.search(line)
        if m:
            epoch = int(m.group(1))
            loss = float(m.group(2))
            batch_losses.setdefault(epoch, []).append(loss)
            continue

        m = TRAIN_IOU_RE.search(line)
        if m:
            epoch = int(m.group(1))
            triplet = _parse_iou_triplet(m.group(2))
            if triplet is not None:
                train_iou[epoch] = triplet
            continue

        m = VALID_RE.search(line)
        if m:
            epoch = int(m.group(1))
            valid_loss[epoch] = float(m.group(2))
            miou[epoch] = float(m.group(3))
            continue

    train_loss_epoch = {ep: float(np.mean(vals)) for ep, vals in batch_losses.items() if vals}

    all_epochs = sorted(set(train_loss_epoch) | set(train_iou) | set(valid_loss) | set(miou))

    return all_epochs, train_loss_epoch, train_iou, valid_loss, miou


def _series_from_dict(epochs: List[int], data: Dict[int, float]) -> List[float]:
    return [data.get(ep, np.nan) for ep in epochs]


def plot_curves(log_path: Path, out_path: Path, show: bool = False):
    epochs, train_loss_epoch, train_iou, valid_loss, miou = parse_log(log_path)

    if not epochs:
        raise ValueError(f"未从日志中解析到有效训练数据: {log_path}")

    iou_bg = {ep: vals[0] for ep, vals in train_iou.items()}
    iou_iris = {ep: vals[1] for ep, vals in train_iou.items()}
    iou_pupil = {ep: vals[2] for ep, vals in train_iou.items()}

    x = np.array(epochs)

    fig, axes = plt.subplots(3, 1, figsize=(12, 14), sharex=True)

    axes[0].plot(x, _series_from_dict(epochs, train_loss_epoch), marker="o", label="Train Loss (avg)")
    axes[0].plot(x, _series_from_dict(epochs, valid_loss), marker="s", label="Valid Loss")
    axes[0].set_title("Loss Curve")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(x, _series_from_dict(epochs, iou_bg), marker="o", label="IoU-Background")
    axes[1].plot(x, _series_from_dict(epochs, iou_iris), marker="o", label="IoU-Iris")
    axes[1].plot(x, _series_from_dict(epochs, iou_pupil), marker="o", label="IoU-Pupil")
    axes[1].set_title("Train IoU Curve")
    axes[1].set_ylabel("IoU")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    axes[2].plot(x, _series_from_dict(epochs, miou), marker="d", color="tab:red", label="mIoU (Valid)")
    axes[2].set_title("Valid mIoU Curve")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("mIoU")
    axes[2].set_ylim(0.0, 1.05)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    print(f"曲线图已保存: {out_path}")

    if show:
        plt.show()

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="根据logs文件绘制训练曲线")
    parser.add_argument("--log", default="logs.log", help="日志文件路径")
    parser.add_argument("--out", default="training_curves.png", help="输出图片路径")
    parser.add_argument("--show", action="store_true", help="绘图后弹窗显示")
    args = parser.parse_args()

    log_path = Path(args.log)
    out_path = Path(args.out)

    if not log_path.exists():
        raise FileNotFoundError(f"日志文件不存在: {log_path}")

    plot_curves(log_path, out_path, show=args.show) 


if __name__ == "__main__":
    main()
