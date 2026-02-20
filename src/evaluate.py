import sys
import os
from pathlib import Path

import numpy as np
import tensorflow as tf

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from label_map import CLASS_NAMES
from train import load_datasets, MODEL_PATH


def evaluate():
    """
    加载已训练模型，对验证集进行评估：
    - 输出整体 Loss 和 Accuracy
    - 输出混淆矩阵
    - 输出每类召回率（按真实标签统计）
    """
    model_path = Path(__file__).resolve().parent.joinpath(MODEL_PATH)
    if not model_path.exists():
        print("[ERROR] 未找到模型，请先运行 train.py 训练模型")
        return

    # 以 compile=False 方式加载旧模型，避免历史版本中 metrics 结构不兼容
    model = tf.keras.models.load_model(model_path, compile=False)
    # 使用当前统一的配置重新编译
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    _, val_ds = load_datasets()

    print("[INFO] 开始评估...")
    loss, acc = model.evaluate(val_ds, verbose=0)
    print(f"[RESULT] 验证集 Loss: {loss:.4f}, Acc: {acc:.4f}")

    # 计算混淆矩阵
    print("[INFO] 计算混淆矩阵...")
    all_labels = []
    all_preds = []

    for batch_images, batch_labels in val_ds:
        # 真实标签：one-hot -> index
        true_idx = np.argmax(batch_labels.numpy(), axis=1)
        # 预测标签
        logits = model.predict(batch_images, verbose=0)
        pred_idx = np.argmax(logits, axis=1)

        all_labels.extend(true_idx.tolist())
        all_preds.extend(pred_idx.tolist())

    num_classes = len(CLASS_NAMES)
    conf_mat = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(all_labels, all_preds):
        conf_mat[t, p] += 1

    print("\n[RESULT] 混淆矩阵（行 = 真实类别，列 = 预测类别）：")
    header = "        " + " ".join(f"{name[:4]:>6}" for name in CLASS_NAMES)
    print(header)
    for i, row in enumerate(conf_mat):
        row_str = " ".join(f"{n:6d}" for n in row)
        print(f"{CLASS_NAMES[i][:4]:>6} {row_str}")

    print("\n[RESULT] 每类召回率（按真实标签）：")
    for i, name in enumerate(CLASS_NAMES):
        row_sum = conf_mat[i].sum()
        recall = conf_mat[i, i] / row_sum if row_sum > 0 else 0.0
        print(f"  {name:10s} recall={recall:.3f}  (支持样本 {row_sum})")


if __name__ == "__main__":
    evaluate()

