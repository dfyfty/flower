# src/predict.py
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sys
from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow as tf

from label_map import CLASS_NAMES, EN2ZH_LABEL
from train import IMG_SIZE, MODEL_PATH


def load_model():
    model_path = Path(__file__).resolve().parent.joinpath(MODEL_PATH)
    if not model_path.exists():
        raise FileNotFoundError("未找到训练好的模型，请先运行 train.py")
    return tf.keras.models.load_model(model_path)


def preprocess_image(img_path):
    """
    读取单张图片，缩放到训练尺寸并归一化，返回 shape = [1, H, W, 3] 的数组。
    """
    img = Image.open(img_path).convert("RGB")
    img = img.resize(IMG_SIZE)
    img_array = np.array(img).astype("float32")
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def predict_image(img_path):
    model = load_model()
    img_array = preprocess_image(img_path)
    preds = model.predict(img_array)
    prob = float(np.max(preds))
    idx = int(np.argmax(preds))
    en_label = CLASS_NAMES[idx]
    zh_label = EN2ZH_LABEL.get(en_label, en_label)
    return en_label, zh_label, prob


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python predict.py 图片路径")
        sys.exit(1)

    img_path = Path(sys.argv[1])
    if not img_path.exists():
        print("图片不存在:", img_path)
        sys.exit(1)

    en, zh, p = predict_image(img_path)
    print(f"预测结果: {zh} ({en}), 置信度: {p:.2%}")
